from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet.generator import selection_audio, sm_format
from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    hold_losses,
    hold_state,
    models,
    trainers_step,
)
from stepcovnet.stage2.datasets import aux_disk_cache
from stepcovnet.stage2.evaluation import roll_predict
from stepcovnet.stage2.models.families import gla as gla_model


def _make_synthetic_chart(
    codes: list[int],
    roll_targets: np.ndarray | None = None,
) -> datasets.SelectionChart:
    n = len(codes)
    codes_arr = np.asarray(codes, dtype=np.int64)
    times = np.arange(n, dtype=np.float64) * 0.5
    beats = np.arange(n, dtype=np.float64)
    delta_prev = np.full((n,), 1.0, dtype=np.float32)
    delta_prev[0] = 0.0
    delta_next = np.full((n,), 1.0, dtype=np.float32)
    delta_next[-1] = 0.0
    beat_phase = np.mod(beats, 1.0).astype(np.float32)
    h_states = hold_state.compute_causal_hold_states(codes_arr)
    rec = hold_state.compute_causal_panel_recency(codes_arr, beats)
    fs = hold_state.compute_causal_foot_stance(codes_arr, beats, times)
    return datasets.SelectionChart(
        song_key="pack/song",
        difficulty="challenge",
        meter=10,
        bpm=120.0,
        density=2.0,
        times_sec=times,
        beats=beats,
        arrow_codes=codes_arr,
        delta_beat_prev=delta_prev,
        delta_beat_next=delta_next,
        beat_phase=beat_phase,
        hold_states=h_states,
        audio_path="",
        panel_recency=rec,
        foot_stance=fs,
        roll_targets=roll_targets,
    )


class RollHeadTests(unittest.TestCase):
    """Tests for K4-equivariant roll head, masked BCE loss, models, and SM output."""

    def test_k4_equivariant_panel_roll_head_exact_symmetry(self) -> None:
        torch.manual_seed(0)
        head = gla_model.K4EquivariantPanelRollHead(16)
        head.eval()
        h = torch.randn(2, 5, 4, 16)
        base_out = head(h)
        self.assertEqual(tuple(base_out.shape), (2, 5, 4))

        for g in range(4):
            stream_perm = [g ^ s for s in range(4)]
            panel_perm = list(constants.MIRROR_PANEL_PERMS[g])
            h_g = h[:, :, stream_perm, :]
            out_g = head(h_g)
            expected = base_out[:, :, panel_perm]
            max_diff = float((out_g - expected).abs().max().item())
            self.assertLess(max_diff, 1e-5, msg=f"K4 equivariance broken for g={g}")

    def test_selection_roll_bce_loss_masks_strictly_to_sustain_heads(self) -> None:
        # Step 0: 2002 (code 130) -> panels 0 & 3 are '2' (roll=1 on panel 0, hold=0 on panel 3).
        # Step 1: 3003 (code 195) -> tails only, zero sustain starts.
        # Step 2: 1000 (code 64)  -> tap only, zero sustain starts.
        # Step 3: -100            -> padded ignore_index.
        targets = torch.tensor([[130, 195, 64, -100]], dtype=torch.long)
        roll_targets = torch.tensor(
            [
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0, 1.0],
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0, 1.0],
                ]
            ],
            dtype=torch.float32,
        )
        roll_logits = torch.zeros((1, 4, 4), dtype=torch.float32, requires_grad=True)
        loss = hold_losses.selection_roll_bce_loss(
            roll_logits, targets, roll_targets, pos_weight=4.0
        )
        loss.backward()
        assert roll_logits.grad is not None
        grad = roll_logits.grad[0]
        # Only step 0 panels 0 & 3 should receive non-zero gradient.
        self.assertNotEqual(float(grad[0, 0].item()), 0.0)
        self.assertEqual(float(grad[0, 1].item()), 0.0)
        self.assertEqual(float(grad[0, 2].item()), 0.0)
        self.assertNotEqual(float(grad[0, 3].item()), 0.0)
        # Positive weight 4x gives 4x gradient magnitude vs negative at logit=0.
        self.assertAlmostEqual(
            abs(float(grad[0, 0].item())), 4.0 * abs(float(grad[0, 3].item())), places=5
        )
        self.assertEqual(float(grad[1:].abs().max().item()), 0.0)

    def test_models_forward_step_train_loss_and_checkpoint_roundtrip(self) -> None:
        codes = [128, 192, 64, 130, 195, 16]  # 2000, 3000, 1000, 2002, 3003, 0100
        rolls = np.zeros((len(codes), 4), dtype=np.float32)
        rolls[0, 0] = 1.0
        rolls[3, 3] = 1.0
        chart = _make_synthetic_chart(codes, roll_targets=rolls)

        for model_type in (
            constants.MODEL_TYPE_K4_ITGPT,
            constants.MODEL_TYPE_K4_GLA,
            constants.MODEL_TYPE_K4_DELTANET,
        ):
            ds = config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=8,
                batch_size=2,
                use_motif_input=False,
                use_mert_accent_input=False,
                use_sustain_to_next_input=False,
                use_foot_stance_input=True,
                mirror_augment=True,
                mirror_modes=(0, 1, 2, 3),
            )
            mc = config.SelectionModelConfig(
                model_type=model_type,
                d_model=64,
                n_heads=4,
                n_layers=2,
                n_pre_cross_layers=1,
                n_cross_layers=0,
                n_post_cross_layers=1,
                use_rvq=False,
                use_roll_head=True,
            )
            run_cfg = config.SelectionRunConfig(
                rdrop_kl_weight=0.5,
                k4_rdrop=True,
                fuse_rdrop_batch=True,
                roll_loss_weight=0.1,
                roll_pos_weight=4.0,
            )
            exp = config.SelectionExperimentConfig(dataset=ds, model=mc, run=run_cfg)
            mdl = models.build_selection_model(exp)
            self.assertTrue(roll_predict.model_has_roll_head(mdl))

            rng = np.random.default_rng(7)
            batch = datasets.sample_sequence_batch(
                [chart], ds, rng, batch_size=2, include_roll_targets=True
            )
            self.assertIn("roll_targets", batch)
            self.assertEqual(batch["roll_targets"].shape, (2, 8, 4))

            prev_t = torch.from_numpy(batch["prev_tokens"])
            aux_t = torch.from_numpy(batch["aux"])
            targets_t = torch.from_numpy(batch["targets"])
            valid_t = torch.from_numpy(batch["valid_mask"])
            roll_t = torch.from_numpy(batch["roll_targets"])

            out = mdl(prev_t, aux_t, step_aux=aux_t, valid_mask=valid_t)
            self.assertIn("roll_logits", out)
            self.assertEqual(tuple(out["roll_logits"].shape), (2, 8, 4))

            # Verify fused K4-RDrop training step backpropagates into roll_head.
            k4_mirror = trainers_step.K4BatchMirror(ds, torch.device("cpu"))
            loss, _ce = trainers_step.compute_batch_losses(
                mdl,
                is_ddcl=False,
                is_itgpt=True,
                prev_t=prev_t,
                aux_t=aux_t,
                step_aux_t=aux_t,
                targets_t=targets_t,
                ddcl_kwargs={},
                valid_t=valid_t,
                aud_t=None,
                teacher_probs_t=None,
                motif_cand_kwargs={},
                future_targets_t=None,
                logit_bias_t=None,
                mc_cfg=mc,
                run_cfg=run_cfg,
                global_step=1,
                total_opt_steps=10,
                loss_tail_fn=trainers_step.compute_loss_tail,
                rdrop_tail_fn=trainers_step.compute_rdrop_tail,
                rdrop_w=0.5,
                k4_mirror=k4_mirror,
                rdrop_rng=np.random.default_rng(11),
                roll_targets_t=roll_t,
            )
            loss.backward()
            roll_grads = [
                p.grad
                for p in mdl.roll_head.parameters()
                if p.grad is not None  # type: ignore[union-attr]
            ]
            self.assertTrue(
                any(float(g.abs().sum().item()) > 0.0 for g in roll_grads),
                msg=f"{model_type}: roll_head received zero gradient",
            )

            # Verify freerun step emits roll_logits and checkpoint roundtrips.
            mdl.eval()
            with torch.no_grad():
                cache = mdl.init_freerun_cache(aux_t[:1])
                step_out, _ = mdl.forward_step(
                    prev_t[:1, :1], aux_t[:1, :1], cache, step_idx=0
                )
                self.assertIn("roll_logits", step_out)
                self.assertEqual(tuple(step_out["roll_logits"].shape), (1, 1, 4))

            with tempfile.TemporaryDirectory() as tmp:
                ckpt_path = pathlib.Path(tmp) / f"{model_type}.pt"
                models.save_selection_checkpoint(mdl, exp, ckpt_path)
                mdl2, exp2, _ = models.load_selection_checkpoint(
                    ckpt_path, device=torch.device("cpu")
                )
                self.assertTrue(exp2.model.use_roll_head)
                self.assertTrue(roll_predict.model_has_roll_head(mdl2))

                # Verify post-decode parallel roll probability prediction (including n > ctx sliding windows).
                long_codes = codes * 3  # 18 > ctx=8
                long_chart = _make_synthetic_chart(long_codes)
                # Empty codes returns None cleanly (roll_predict.py:80)
                self.assertIsNone(
                    roll_predict.predict_chart_roll_probs(
                        [(mdl2, exp2)],
                        [long_chart],
                        [1.0],
                        np.zeros(0, dtype=np.int64),
                        device=torch.device("cpu"),
                        precision="fp32",
                    )
                )
                probs = roll_predict.predict_chart_roll_probs(
                    [(mdl2, exp2)],
                    [long_chart],
                    [1.0],
                    np.asarray(long_codes, dtype=np.int64),
                    device=torch.device("cpu"),
                    precision="fp32",
                )
                self.assertIsNotNone(probs)
                assert probs is not None
                self.assertEqual(probs.shape, (len(long_codes), 4))
                self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_codes_to_note_rows_and_sm_output_emit_valid_roll_4_notes(self) -> None:
        times = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        # 2000 (128), 3000 (192), 2002 (130), 3003 (195), 1000 (64)
        codes = np.array([128, 192, 130, 195, 64], dtype=np.int64)
        roll_probs = np.array(
            [
                [0.9, 0.9, 0.9, 0.9],  # panel 0 is '2' -> '4', others stay '0'
                [0.9, 0.9, 0.9, 0.9],  # panel 0 is '3' -> stays '3'
                [0.2, 0.9, 0.9, 0.8],  # panel 0 stays '2', panel 3 becomes '4'
                [0.9, 0.9, 0.9, 0.9],  # tails stay '3'
                [0.9, 0.9, 0.9, 0.9],  # tap stays '1'
            ],
            dtype=np.float32,
        )
        rows = selection_audio.codes_to_note_rows(
            times, codes, roll_probs=roll_probs, roll_threshold=0.5
        )
        self.assertEqual(
            [arrow for _t, arrow in rows],
            ["4000", "3000", "2004", "3003", "1000"],
        )

        # Threshold > 1.0 disables rolls cleanly.
        rows_off = selection_audio.codes_to_note_rows(
            times, codes, roll_probs=roll_probs, roll_threshold=1.5
        )
        self.assertEqual(
            [arrow for _t, arrow in rows_off],
            ["2000", "3000", "2002", "3003", "1000"],
        )

        # OutputData.generate_sm_output writes '4000' and '2004' intact into #NOTES.
        sm_text = sm_format.OutputData(
            title="Roll SM Test",
            bpm=120,
            notes={"Challenge": rows},
        ).generate_sm_output(music_filename="song.ogg")
        self.assertIn("4000", sm_text)
        self.assertIn("2004", sm_text)
        self.assertIn("3003", sm_text)

    def test_aux_disk_cache_streaming_pooled_npy_parity(self) -> None:
        parts = [
            np.arange(12, dtype=np.float16).reshape(3, 2, 2),
            np.arange(12, 20, dtype=np.float16).reshape(2, 2, 2),
        ]
        charts = [_make_synthetic_chart([64, 16, 4]), _make_synthetic_chart([1, 64])]
        for c, arr in zip(charts, parts, strict=True):
            c._ddcl_mert_pooled_cache = (7, arr)
        ds = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=7,
            use_motif_input=False,
            use_mert_accent_input=False,
            use_sustain_to_next_input=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = pathlib.Path(tmp)
            # Bypass free-space floor on tiny tmpfs if needed by checking actual save.
            _core_saved, pooled_saved = aux_disk_cache.save_cached_aux(
                cache_dir,
                "unit_stream_key",
                charts,
                ds,
                motif_k=0,
                need_pooled=True,
            )
            pooled_path = cache_dir / "unit_stream_key.pooled.npy"
            if pooled_saved:
                loaded = np.load(pooled_path, mmap_mode="r")
                np.testing.assert_array_equal(loaded, np.concatenate(parts, axis=0))

    def test_compute_roll_metrics_and_ui_roll_threshold_validation(self) -> None:
        from stepcovnet.generator import ui_runner  # noqa: PLC0415

        y_true = np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        y_prob = np.array([0.85, 0.65, 0.35, 0.15, 0.05], dtype=np.float64)
        rep = roll_predict.compute_roll_metrics(y_true, y_prob)
        self.assertEqual(rep["n_sustain_panels"], 5)
        self.assertEqual(rep["n_roll_panels"], 2)
        self.assertAlmostEqual(rep["pr_auc"], 1.0, places=6)
        self.assertAlmostEqual(rep["roc_auc"], 1.0, places=6)
        self.assertAlmostEqual(rep["best_f1"], 1.0, places=6)
        self.assertAlmostEqual(rep["at_0_5"]["f1"], 1.0, places=6)

        self.assertEqual(ui_runner.validate_roll_threshold(""), (True, 0.5))
        self.assertEqual(ui_runner.validate_roll_threshold("0.65"), (True, 0.65))
        self.assertEqual(ui_runner.validate_roll_threshold("1.5"), (True, 1.5))
        self.assertFalse(ui_runner.validate_roll_threshold("-0.1")[0])
        self.assertFalse(ui_runner.validate_roll_threshold("abc")[0])

    def test_evaluate_roll_head_ensemble_skips_non_roll_and_blends_weighted(
        self,
    ) -> None:
        from unittest import mock  # noqa: PLC0415

        from stepcovnet.stacking.ensemble import cli as ensemble_cli  # noqa: PLC0415

        ch = _make_synthetic_chart([128, 192, 130, 195, 64])
        ch.roll_targets = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        ds = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=8,
            batch_size=2,
            use_motif_input=False,
            use_mert_accent_input=False,
            use_sustain_to_next_input=False,
            use_foot_stance_input=True,
        )
        mc_roll = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=64,
            n_heads=4,
            n_layers=2,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
            use_rvq=False,
            use_roll_head=True,
        )
        mc_plain = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=64,
            n_heads=4,
            n_layers=2,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
            use_rvq=False,
            use_roll_head=False,
        )
        exp_roll = config.SelectionExperimentConfig(
            dataset=ds, model=mc_roll, run=config.SelectionRunConfig()
        )
        exp_plain = config.SelectionExperimentConfig(
            dataset=ds, model=mc_plain, run=config.SelectionRunConfig()
        )
        m1 = models.build_selection_model(exp_roll).eval()
        m2 = models.build_selection_model(exp_roll).eval()
        m_plain = models.build_selection_model(exp_plain).eval()

        with tempfile.TemporaryDirectory() as tmp:
            p1 = pathlib.Path(tmp) / "m1.pt"
            p2 = pathlib.Path(tmp) / "m2.pt"
            p3 = pathlib.Path(tmp) / "m_plain.pt"
            out_json = pathlib.Path(tmp) / "roll_ens.json"
            models.save_selection_checkpoint(m1, exp_roll, p1)
            models.save_selection_checkpoint(m2, exp_roll, p2)
            models.save_selection_checkpoint(m_plain, exp_plain, p3)

            with mock.patch.object(
                datasets, "load_selection_split", return_value=[ch], autospec=True
            ):
                rc = ensemble_cli.main(
                    [
                        "--checkpoints",
                        str(p1),
                        str(p2),
                        str(p3),
                        "--weights",
                        "0.3",
                        "0.7",
                        "0.5",
                        "--device",
                        "cpu",
                        "--roll_head_only",
                        "--output_json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["n_roll_members"], 2)
            self.assertEqual(rep["ensemble"]["n_sustain_panels"], 3)
            self.assertEqual(rep["ensemble"]["n_roll_panels"], 2)
            self.assertAlmostEqual(
                rep["members"][0]["normalized_weight"], 0.3, places=6
            )
            self.assertAlmostEqual(
                rep["members"][1]["normalized_weight"], 0.7, places=6
            )

            # evaluate_roll_head: no roll head, empty chart, no sustain steps
            self.assertIsNone(
                roll_predict.evaluate_roll_head(
                    m_plain, [ch], exp_plain, device=torch.device("cpu")
                )
            )
            no_sus = _make_synthetic_chart([64, 16])
            empty_ch = datasets.SelectionChart(
                song_key="empty",
                difficulty="Challenge",
                meter=10,
                bpm=120.0,
                density=0.0,
                times_sec=np.zeros((0,), dtype=np.float64),
                beats=np.zeros((0,), dtype=np.float64),
                arrow_codes=np.zeros((0,), dtype=np.int64),
                delta_beat_prev=np.zeros((0,), dtype=np.float32),
                delta_beat_next=np.zeros((0,), dtype=np.float32),
                beat_phase=np.zeros((0,), dtype=np.float32),
                hold_states=np.zeros((0, 4), dtype=np.float32),
                audio_path="",
            )
            rep_empty = roll_predict.evaluate_roll_head(
                m1, [empty_ch, no_sus], exp_roll, device=torch.device("cpu")
            )
            assert rep_empty is not None
            self.assertEqual(rep_empty["n_sustain_panels"], 0)
            rep_real = roll_predict.evaluate_roll_head(
                m1, [ch], exp_roll, device=torch.device("cpu")
            )
            assert rep_real is not None
            self.assertEqual(rep_real["n_sustain_panels"], 3)

            # Edge cases for roll_predict: empty/mismatch/ties/train-mode/audio/v3/None-logits
            self.assertIsNone(
                roll_predict.predict_chart_roll_probs(
                    [(m1, exp_roll)],
                    [ch],
                    [1.0],
                    np.zeros((0,), dtype=np.int64),
                    device=torch.device("cpu"),
                )
            )
            self.assertIsNone(
                roll_predict.predict_chart_roll_probs(
                    [(m1, exp_roll)],
                    [no_sus],
                    [1.0],
                    no_sus.arrow_codes,
                    device=torch.device("cpu"),
                )
            )
            self.assertIsNone(
                roll_predict.predict_chart_roll_probs(
                    [(m_plain, exp_plain)],
                    [ch],
                    [1.0],
                    ch.arrow_codes,
                    device=torch.device("cpu"),
                )
            )
            self.assertEqual(
                roll_predict.apply_rolls_to_arrow_rows(["2000"], None), ["2000"]
            )
            with self.assertRaises(ValueError):
                roll_predict.apply_rolls_to_arrow_rows(
                    ["2000"], np.zeros((2, 4), dtype=np.float32)
                )
            tied = roll_predict.compute_roll_metrics(
                np.array([1.0, 0.0, 1.0]), np.array([0.5, 0.5, 0.2])
            )
            self.assertTrue(np.isfinite(tied["roc_auc"]))
            all_pos = roll_predict.compute_roll_metrics(
                np.array([1.0, 1.0]), np.array([0.5, 0.7])
            )
            self.assertTrue(np.isnan(all_pos["roc_auc"]))
            empty_m = roll_predict.compute_roll_metrics(np.zeros((0,)), np.zeros((0,)))
            self.assertTrue(np.isnan(empty_m["pr_auc"]))

            # Train mode restore + model returning None roll_logits
            class _RollNoneModel(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.roll_head = torch.nn.Linear(1, 1)

                def forward(self, *_a: object, **_kw: object) -> dict[str, object]:
                    return {"roll_logits": None}

            m_none = _RollNoneModel().train()
            self.assertIsNone(
                roll_predict.predict_chart_roll_probs(
                    [(m_none, exp_roll)],
                    [ch],
                    [1.0],
                    ch.arrow_codes,
                    device=torch.device("cpu"),
                )
            )
            self.assertTrue(m_none.training)
            rep_none_prob = roll_predict.evaluate_roll_head(
                m_none, [ch], exp_roll, device=torch.device("cpu")
            )
            assert rep_none_prob is not None
            self.assertEqual(rep_none_prob["n_sustain_panels"], 0)

            # Audio + motif_v3 candidate branch in _predict_single_model_roll_probs
            class _RollCaptureModel(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.roll_head = torch.nn.Linear(1, 1)
                    self.seen_kw: dict[str, object] = {}

                def forward(
                    self, prev_t: torch.Tensor, _aux: torch.Tensor, **kw: object
                ) -> dict[str, torch.Tensor]:
                    self.seen_kw = kw
                    return {
                        "roll_logits": torch.zeros(
                            (prev_t.shape[0], prev_t.shape[1], 4)
                        )
                    }

            m_cap = _RollCaptureModel().eval()
            ds_av3 = config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                context_len=8,
                use_motif_input=True,
                motif_version=3,
            )
            exp_av3 = config.SelectionExperimentConfig(
                dataset=ds_av3, model=mc_roll, run=config.SelectionRunConfig()
            )
            ch_av3 = _make_synthetic_chart([128, 192, 130])
            ch_av3._song_audio_loader = lambda: np.zeros((20, 4), dtype=np.float32)
            with (
                mock.patch.object(
                    roll_predict.eval_common,
                    "gather_itgpt_step_audio",
                    return_value=np.zeros((3, 1, 4), dtype=np.float32),
                    autospec=True,
                ),
                mock.patch.object(
                    datasets.SelectionChart,
                    "get_motif_v3_candidates",
                    return_value=(
                        np.zeros((3, 2, 4), dtype=np.float32),
                        np.zeros((3, 2, 4), dtype=np.int64),
                        np.zeros((3, 2), dtype=bool),
                    ),
                    autospec=True,
                ),
            ):
                p_av3 = roll_predict.predict_chart_roll_probs(
                    [(m_cap, exp_av3)],
                    [ch_av3],
                    [1.0],
                    ch_av3.arrow_codes,
                    device=torch.device("cpu"),
                )
            assert p_av3 is not None and "step_audio" in m_cap.seen_kw
            assert "motif_cand_feats" in m_cap.seen_kw

            # evaluate_roll_head_ensemble & CLI edge cases
            with self.assertRaises(ValueError):
                roll_predict.evaluate_roll_head_ensemble([])
            with self.assertRaises(ValueError):
                roll_predict.evaluate_roll_head_ensemble([p1], weights=[0.5, 0.5])
            with mock.patch.object(
                datasets,
                "load_selection_split",
                return_value=[empty_ch, no_sus, ch],
                autospec=True,
            ):
                rep_max = roll_predict.evaluate_roll_head_ensemble(
                    [p1], max_charts=2, device="cpu"
                )
            self.assertEqual(rep_max["n_charts"], 2)
            self.assertEqual(rep_max["ensemble"]["n_sustain_panels"], 0)

            with (
                mock.patch.object(
                    datasets, "load_selection_split", return_value=[ch], autospec=True
                ),
                mock.patch.object(
                    roll_predict,
                    "predict_chart_roll_probs",
                    return_value=None,
                    autospec=True,
                ),
            ):
                rep_skip = roll_predict.evaluate_roll_head_ensemble([p1], device="cpu")
            self.assertEqual(rep_skip["ensemble"]["n_sustain_panels"], 0)

            # Target count mismatch across two checkpoints
            ch_other = _make_synthetic_chart([128, 192])
            with (
                mock.patch.object(
                    datasets,
                    "load_selection_split",
                    side_effect=[[ch], [ch_other]],
                    autospec=True,
                ),
                self.assertRaises(ValueError),
            ):
                roll_predict.evaluate_roll_head_ensemble([p1, p2], device="cpu")

            # No roll members + CLI with ensemble=None and output_json=""
            rep_no_roll = roll_predict.run_roll_head_ensemble_cli(
                [p3], device="cpu", output_json=""
            )
            self.assertIsNone(rep_no_roll["ensemble"])

            # CUDA empty_cache path in finally
            with (
                mock.patch.object(
                    models,
                    "load_selection_checkpoint",
                    return_value=(m_plain, exp_plain, {}),
                    autospec=True,
                ),
                mock.patch.object(
                    torch.cuda, "is_available", return_value=True, autospec=True
                ),
                mock.patch.object(
                    torch.cuda, "empty_cache", autospec=True
                ) as mock_empty,
            ):
                roll_predict.evaluate_roll_head_ensemble(
                    [p3], device=torch.device("cuda")
                )
            mock_empty.assert_called_once()


if __name__ == "__main__":
    unittest.main()
