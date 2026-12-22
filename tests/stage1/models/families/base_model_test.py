from __future__ import annotations

import unittest
from typing import cast

import torch

from stepcovnet.stage1.models.families import base_model


class BaseModelTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in base_model.__all__))
        for sym in base_model.__all__:
            self.assertTrue(hasattr(base_model, sym), sym)

    def test_base_contract_helpers(self) -> None:
        self.assertTrue(
            callable(base_model.BaseStage1PlacementModel.build_self_cond_draft_probs)
        )
        logits = torch.randn(1, 2, 48)
        inputs = {
            "audio": torch.randn(1, 2, 8, 8),
            "beat_mask": torch.ones(1, 2),
        }
        draft, _ = base_model.BaseStage1PlacementModel.build_self_cond_draft_probs(
            logits, inputs, dropout_p=0.0, mask_top_ratio=0.0
        )
        self.assertEqual(tuple(draft.shape), (1, 2, 48))

    def test_eval_self_cond_forward_reuses_audio_prefix_once(self) -> None:
        from stepcovnet.stage1 import constants
        from stepcovnet.stage1.models import families as arch_families

        torch.manual_seed(11)
        model = cast(
            arch_families.Stage1DeltaConformer,
            arch_families.build_arch_model(
                arch_families.ARCH_DELTANET_CONFORMER,
                d_model=16,
                n_heads=2,
                n_layers=2,
                cnn_hidden=4,
                dropout_rate=0.0,
                drop_path_rate=0.0,
                cond_dim=8,
                d_skip=8,
                conformer_interval=2,
                gla_chunk_size=4,
                feature_dim=16,
                self_cond_prob=1.0,
                self_cond_dropout=0.0,
                use_audio_context=False,
            ),
        )
        with torch.no_grad():
            assert model.draft_proj is not None
            model.draft_proj.weight.normal_(0.0, 0.2)
        model.eval()
        inputs = {
            "audio": torch.randn(1, 8, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[8.0]]),
            "beat_mask": torch.ones(1, 8, dtype=torch.bool),
        }
        with torch.no_grad():
            pref_ref = model.encode_audio_prefix(inputs)
            logits_ref, _ = model.forward_from_audio_prefix(
                pref_ref, bpm=inputs["bpm"], difficulty=inputs["difficulty"]
            )

        calls = 0
        orig_encode = model.encode_audio_prefix

        def _counting_encode(
            inp: dict[str, torch.Tensor],
        ) -> dict[str, torch.Tensor | None]:
            nonlocal calls
            calls += 1
            return orig_encode(inp)

        model.encode_audio_prefix = _counting_encode  # type: ignore[method-assign]
        with torch.no_grad():
            logits_eval, _ = model.forward_with_aux(inputs)
        self.assertEqual(calls, 1)
        self.assertTrue(torch.allclose(logits_eval, logits_ref, atol=1e-6))

    def test_fp32_autocast_heads_default_preserves_legacy_and_opt_in_runs_fp32(
        self,
    ) -> None:
        from torch.nn import functional as nn_func

        from stepcovnet.stage1 import config, constants
        from stepcovnet.stage1.models import families as arch_families
        from stepcovnet.stage1.models.baselines import encoders, itgpt
        from stepcovnet.stage1.trainers import model_builder

        torch.manual_seed(7)
        enc_default = encoders.ItgptBeatMertEncoder(
            feature_dim=16,
            d_model=16,
            dropout_rate=0.0,
            n_mert_layers=4,
            use_frame_ssl_attention=True,
        ).eval()
        with torch.no_grad():
            assert enc_default.layer_gate is not None
            enc_default.layer_gate.weight.normal_(0.0, 0.5)
            enc_default.layer_gate.bias.normal_(0.0, 0.2)

        enc_fp32 = encoders.ItgptBeatMertEncoder(
            feature_dim=16,
            d_model=16,
            dropout_rate=0.0,
            n_mert_layers=4,
            use_frame_ssl_attention=True,
            fp32_autocast_heads=True,
        ).eval()
        enc_fp32.load_state_dict(enc_default.state_dict())

        x = torch.randn(2, 6, 4, 16, dtype=torch.float32)
        with torch.no_grad():
            ref = enc_default._reduce_ssl_layers(x)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                out_default = enc_default._reduce_ssl_layers(x)
                out_opt_in = enc_fp32._reduce_ssl_layers(x)
                # Explicit legacy reference under bf16 autocast.
                assert (
                    enc_default.layer_norm is not None
                    and enc_default.layer_gate is not None
                    and enc_default.layer_logits is not None
                )
                normed = enc_default.layer_norm(x.mean(dim=-2).float())
                legacy_gate = nn_func.linear(
                    normed,
                    enc_default.layer_gate.weight.float(),
                    enc_default.layer_gate.bias.float(),
                )
                legacy_attn = torch.softmax(
                    enc_default.layer_logits.float().view(1, 1, 4) + legacy_gate, dim=-1
                )
                legacy_out = torch.sum(
                    x * legacy_attn.to(x.dtype).unsqueeze(-1), dim=-2
                )
        self.assertTrue(torch.equal(out_default, legacy_out))
        self.assertLess(float((out_opt_in - ref).abs().max().item()), 1e-6)

        torch.manual_seed(9)
        base_default = itgpt.build_itgpt_placement_model(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            max_beats=constants.CHUNK_ALIGN,
            subslot_offset_head=True,
        ).eval()
        base_fp32 = itgpt.build_itgpt_placement_model(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            max_beats=constants.CHUNK_ALIGN,
            subslot_offset_head=True,
            fp32_autocast_heads=True,
        ).eval()
        base_fp32.load_state_dict(base_default.state_dict())
        self.assertNotIn("fp32_autocast_heads", base_default.model_config())
        self.assertTrue(base_fp32.model_config()["fp32_autocast_heads"])

        audio_lm = torch.randn(
            1,
            constants.CHUNK_ALIGN,
            constants.N_FRAMES_PER_BEAT,
            constants.N_MELS,
            constants.N_CHANNELS,
        )
        inp_lm = {
            "audio": audio_lm,
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[8.0]]),
        }
        with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
            logits_def, aux_def = base_default.forward_with_aux(inp_lm)
            logits_fp32, aux_fp32 = base_fp32.forward_with_aux(inp_lm)
        self.assertEqual(logits_def.dtype, torch.bfloat16)
        assert aux_def is not None and aux_fp32 is not None
        self.assertEqual(aux_def["subslot_offset"].dtype, torch.bfloat16)
        self.assertEqual(logits_fp32.dtype, torch.float32)
        self.assertEqual(aux_fp32["subslot_offset"].dtype, torch.float32)

        default_exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="idx.json"),
        )
        self.assertFalse(default_exp.model.fp32_autocast_heads)
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type="mert",
                n_frames_per_beat=constants.CNN_FRAMES_OUT,
            ),
            model=config.ItgptModelConfig(
                model_arch=constants.MODEL_ARCH_CONFORMER,
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                dropout_rate=0.0,
                subbeat_skip_dim=8,
                use_frame_ssl_attention=True,
                fp32_autocast_heads=True,
            ),
        )
        built = model_builder.build_model(exp, feature_dim=16, n_mert_layers=4)
        self.assertTrue(getattr(built, "fp32_autocast_heads", False))
        assert getattr(built, "beat_mert", None) is not None
        self.assertTrue(built.beat_mert.fp32_autocast_heads)  # type: ignore[union-attr]
        cfg = built.model_config()  # type: ignore[operator]
        self.assertTrue(cfg["fp32_autocast_heads"])
        rebuilt = arch_families.build_arch_model(**cfg)
        self.assertTrue(rebuilt.fp32_autocast_heads)

    def test_base_model_validation_errors_and_not_implemented(self) -> None:
        from stepcovnet.stage1.models import families as arch_families

        m = base_model.BaseStage1PlacementModel()
        with self.assertRaises(NotImplementedError):
            m.model_config()
        with self.assertRaises(NotImplementedError):
            m._forward_with_draft({}, None)

        base_kw: dict[str, object] = {
            "d_model": 16,
            "n_heads": 2,
            "n_layers": 1,
            "d_skip": 8,
            "feature_dim": 16,
        }
        bad_cases = [
            {"secondary_feature_dim": -1},
            {"tertiary_feature_dim": -1},
            {"tertiary_feature_dim": 2},
            {"secondary_feature_dim": 16},
            {"hold_active_head": True},
            {"jump_event_head": True},
            {"beat_vocab_size": -1},
        ]
        for bad in bad_cases:
            with self.assertRaises(ValueError):
                arch_families.build_arch_model("conformer", **{**base_kw, **bad})

        mdl = arch_families.build_arch_model("conformer", **base_kw)
        with self.assertRaises(RuntimeError):
            mdl.set_beat_vocab_patterns(torch.zeros(2, 48))

        mdl_v = arch_families.build_arch_model(
            "conformer", **{**base_kw, "beat_vocab_size": 2}
        )
        with self.assertRaises(ValueError):
            mdl_v.set_beat_vocab_patterns(torch.zeros(5, 48))

        mdl_sb = arch_families.build_arch_model(
            "conformer", **{**base_kw, "use_struct_bar": True}
        )
        with self.assertRaises(ValueError):
            mdl_sb.forward_with_aux(
                {
                    "audio": torch.zeros(1, 4, 24, 16),
                    "bpm": torch.tensor([[120.0]]),
                    "difficulty": torch.tensor([[8.0]]),
                }
            )
        # use_hold_duration_head=True, missing beat_mert/beat_cnn, _compiled_extract_audio_context
        mdl_hd = arch_families.build_arch_model(
            "conformer",
            **{
                **base_kw,
                "hold_event_head": True,
                "use_hold_duration_head": True,
                "use_audio_context": True,
                "use_acoustic_novelty": False,
                "use_beat_this_activations": True,
                "beat_this_channels": "beat",
            },
        )
        from stepcovnet.stage1 import audio_context

        mdl_hd._compiled_extract_audio_context = lambda a, bm: (
            torch.zeros(a.shape[0], a.shape[1], audio_context.BEAT_CONTEXT_DIM),
            torch.zeros(
                a.shape[0], a.shape[1], a.shape[2], audio_context.SUBBEAT_CONTEXT_DIM
            ),
        )
        out_hd, aux_hd = mdl_hd.forward_with_aux(
            {
                "audio": torch.ones(1, 4, 24, 16),
                "bpm": torch.tensor([[120.0]]),
                "difficulty": torch.tensor([[8.0]]),
                "beat_act": torch.zeros(1, 4, 24, 2),
            }
        )
        self.assertEqual(out_hd.shape, (1, 4, 48))
        assert aux_hd is not None and "hold_dur_logits" in aux_hd
        self.assertTrue(mdl_hd.model_config()["use_hold_duration_head"])
        # Pre-sliced 1-ch beat_act covers shape[-1] != 2 branch
        out_hd1, _ = mdl_hd.forward_with_aux(
            {
                "audio": torch.ones(1, 4, 24, 16),
                "bpm": torch.tensor([[120.0]]),
                "difficulty": torch.tensor([[8.0]]),
                "beat_act": torch.zeros(1, 4, 24, 1),
            }
        )
        self.assertEqual(out_hd1.shape, (1, 4, 48))
        mdl_no_mert = arch_families.build_arch_model("conformer", **base_kw)
        mdl_no_mert.beat_mert = None
        with self.assertRaises(RuntimeError):
            mdl_no_mert.forward_with_aux(
                {
                    "audio": torch.zeros(1, 4, 24, 16),
                    "bpm": torch.tensor([[120.0]]),
                    "difficulty": torch.tensor([[8.0]]),
                }
            )
        mdl_no_cnn = arch_families.build_arch_model(
            "conformer",
            d_model=16,
            n_heads=2,
            n_layers=1,
            d_skip=8,
            audio_feature_type="logmel",
        )
        mdl_no_cnn.beat_cnn = None
        with self.assertRaises(RuntimeError):
            mdl_no_cnn.forward_with_aux(
                {
                    "audio": torch.zeros(1, 4, 24, 16, 1),
                    "bpm": torch.tensor([[120.0]]),
                    "difficulty": torch.tensor([[8.0]]),
                }
            )


if __name__ == "__main__":
    unittest.main()
