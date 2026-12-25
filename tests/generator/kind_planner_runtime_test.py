from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from stepcovnet import beat_tracking, generator
from stepcovnet.generator import (
    arrow_models,
    cli,
    kind_planner_runtime,
    pack_decode,
    preset_loading,
    presets,
    selection_audio,
)
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import datasets as selection_datasets
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2 import kind_planner


def _make_exp(
    *,
    audio_feature_type: str = "none",
    mert_suffix: str = ".muq.npy",
) -> selection_config.SelectionExperimentConfig:
    return selection_config.SelectionExperimentConfig(
        dataset=selection_config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type=audio_feature_type,
            mert_file_suffix=mert_suffix,
        ),
        model=selection_config.SelectionModelConfig(),
        run=selection_config.SelectionRunConfig(),
    )


def _make_grid() -> beat_tracking.BeatGrid:
    return beat_tracking.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )


def _make_fake_s2a_outputs(
    n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    probs = np.tile(
        np.array([[0.70, 0.10, 0.15, 0.05]], dtype=np.float32),
        (n, 1),
    )
    log_p = np.log(probs).astype(np.float32)
    ha = np.full((n, 1), -0.5, dtype=np.float32)
    post = np.concatenate([log_p, ha], axis=-1)
    p_hs = probs[:, 2].copy()
    p_he = probs[:, 3].copy()
    p_jmp = probs[:, 1].copy()
    return p_hs, p_he, p_jmp, post


class _FakeOnset(nn.Module):
    audio_feature_type = "mert"
    n_enc_layers = 1

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return x


class KindPlannerPresetAndCliTest(unittest.TestCase):
    def test_preset_validation_and_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pdir = root / "configs" / "generation"
            s1_ck = root / "s1.pt"
            s2_ck = root / "s2.pt"
            kp_ck = root / "s2a.pt"
            for f in (s1_ck, s2_ck, kp_ck):
                f.write_bytes(b"ok")

            manifest = {
                "schema_version": 1,
                "name": "p1",
                "stage1": {"models": [{"path": "s1.pt"}]},
                "stage2": {
                    "models": [{"path": "s2.pt"}],
                    "decoding": {
                        "selection_kind_planner_path": " s2a.pt ",
                        "selection_kind_planner_pool_weight": 0.4,
                        "selection_kind_planner_pool_mode": "LINEAR",
                        "selection_kind_planner_logodds_beta": 0.2,
                        "selection_kind_planner_keep_s1_priors": True,
                        "selection_extreme_twist_penalty": 1.5,
                    },
                },
            }
            mpath = pdir / "p1.json"
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text(json.dumps(manifest), encoding="utf-8")

            loaded = presets.load_preset("p1", presets_dir=pdir)
            self.assertEqual(
                loaded.stage2.decoding["selection_kind_planner_path"], "s2a.pt"
            )
            self.assertEqual(
                loaded.stage2.decoding["selection_kind_planner_pool_mode"], "linear"
            )
            self.assertAlmostEqual(
                float(loaded.stage2.decoding["selection_extreme_twist_penalty"]), 1.5
            )
            self.assertTrue(
                preset_loading.preset_checkpoints_available(
                    "p1", presets_dir=pdir, base_dir=root
                )
            )
            cli_defs = preset_loading.preset_cli_defaults(loaded, base_dir=root)
            self.assertEqual(
                cli_defs["selection_kind_planner_path"], str(kp_ck.resolve())
            )

            kp_ck.unlink()
            self.assertFalse(
                preset_loading.preset_checkpoints_available(
                    "p1", presets_dir=pdir, base_dir=root
                )
            )

            bad_cases = [
                ({"selection_kind_planner_pool_mode": "harmonic"}, "pool_mode"),
                ({"selection_extreme_twist_penalty": -0.1}, "extreme_twist_penalty"),
                ({"selection_extreme_twist_penalty": float("nan")}, "extreme_twist"),
                ({"selection_kind_planner_pool_weight": 1.5}, "s2a_kind_pool_weight"),
                ({"selection_kind_planner_logodds_beta": -0.2}, "s2a_logodds_beta"),
            ]
            for dec_ovr, pattern in bad_cases:
                bad_m = dict(manifest)
                bad_m["stage2"] = {
                    "models": [{"path": "s2.pt"}],
                    "decoding": dict(dec_ovr),
                }
                bad_p = pdir / "bad.json"
                bad_p.write_text(json.dumps(bad_m), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    presets.load_preset(bad_p)

    def test_cli_parsing_and_forwarding(self) -> None:
        args = cli.PARSER.parse_args(
            [
                "--audio_path",
                "song.ogg",
                "--output_file",
                "out.sm",
                "--selection_rate_control_bands",
                "s2a_adaptive",
            ]
        )
        self.assertIsNone(args.selection_kind_planner_path)
        self.assertEqual(args.selection_kind_planner_pool_weight, 0.0)
        self.assertEqual(args.selection_kind_planner_pool_mode, "geo")
        self.assertEqual(args.selection_kind_planner_logodds_beta, 0.0)
        self.assertFalse(args.selection_kind_planner_keep_s1_priors)
        self.assertEqual(args.selection_extreme_twist_penalty, 0.0)
        self.assertEqual(args.selection_rate_control_bands, "s2a_adaptive")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            out_sm = tmp_p / "out.sm"
            s1_ck = tmp_p / "s1.pt"
            s2_ck = tmp_p / "s2.pt"
            s2a_ck = tmp_p / "s2a.pt"
            for ck in (s1_ck, s2_ck, s2a_ck):
                ck.write_bytes(b"ok")
            fake_out = generator.OutputData(
                title="Toy", bpm=120, notes={"Challenge": [("0.5", "0001")]}
            )
            with (
                mock.patch.object(
                    stage1_inference,
                    "load_onset_model_auto",
                    return_value=object(),
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "load_arrow_model_auto",
                    return_value=object(),
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "generate_output_data",
                    return_value=fake_out,
                    autospec=True,
                ) as mock_gen,
            ):
                rc = cli.main(
                    [
                        "--audio_path",
                        "song.ogg",
                        "--output_file",
                        str(out_sm),
                        "--onset_model_path",
                        str(s1_ck),
                        "--arrow_model_path",
                        str(s2_ck),
                        "--selection_kind_planner_path",
                        str(s2a_ck),
                        "--selection_kind_planner_pool_weight",
                        "0.35",
                        "--selection_kind_planner_pool_mode",
                        "linear",
                        "--selection_kind_planner_logodds_beta",
                        "0.15",
                        "--selection_kind_planner_keep_s1_priors",
                        "--selection_extreme_twist_penalty",
                        "2.5",
                        "--selection_rate_control_bands",
                        "s2a_adaptive",
                    ]
                )
            self.assertEqual(rc, 0)
            kw = mock_gen.call_args.kwargs
            self.assertEqual(kw["selection_kind_planner_path"], str(s2a_ck))
            self.assertAlmostEqual(
                float(kw["selection_kind_planner_pool_weight"]), 0.35
            )
            self.assertEqual(kw["selection_kind_planner_pool_mode"], "linear")
            self.assertAlmostEqual(
                float(kw["selection_kind_planner_logodds_beta"]), 0.15
            )
            self.assertTrue(kw["selection_kind_planner_keep_s1_priors"])
            self.assertAlmostEqual(float(kw["selection_extreme_twist_penalty"]), 2.5)
            self.assertEqual(kw["selection_rate_control_bands"], "s2a_adaptive")

        with self.assertRaises(SystemExit):
            cli.main(
                [
                    "--audio_path",
                    "song.ogg",
                    "--output_file",
                    "out.sm",
                    "--selection_extreme_twist_penalty",
                    "-1.0",
                ]
            )


class KindPlannerRuntimeHelperTest(unittest.TestCase):
    def test_keep_s1_priors_decoupling_and_merge(self) -> None:
        self.assertFalse(
            kind_planner_runtime.should_keep_s1_priors(
                keep_s1_priors=False, pool_weight=0.0, logodds_beta=0.0
            )
        )
        self.assertTrue(
            kind_planner_runtime.should_keep_s1_priors(
                keep_s1_priors=True, pool_weight=0.0, logodds_beta=0.0
            )
        )
        self.assertTrue(
            kind_planner_runtime.should_keep_s1_priors(
                keep_s1_priors=False, pool_weight=0.25, logodds_beta=0.0
            )
        )
        self.assertTrue(
            kind_planner_runtime.should_keep_s1_priors(
                keep_s1_priors=False, pool_weight=0.0, logodds_beta=0.1
            )
        )

        p_hs, p_he, p_jmp, post = _make_fake_s2a_outputs(2)
        s2a_out = kind_planner_runtime.Stage2APackOutputs(
            hold_start_probs_by_diff={"Challenge": p_hs},
            hold_end_probs_by_diff={"Challenge": p_he},
            jump_probs_by_diff={"Challenge": p_jmp},
            posteriors_by_diff={"Challenge": post},
            kind_probs_by_diff={"Challenge": np.exp(post[:, :4])},
        )
        s1_hs = {"Challenge": np.array([0.9, 0.1], dtype=np.float32)}
        s1_he = {"Challenge": np.array([0.2, 0.8], dtype=np.float32)}
        s1_jp = {"Challenge": np.array([0.05, 0.4], dtype=np.float32)}

        # Replaced when keep_s1_priors=False and weight=beta=0.
        m_hs, m_he, m_jp = kind_planner_runtime.merge_stage2a_priors(
            s2a_out,
            hold_probs_by_diff=s1_hs,
            hold_end_probs_by_diff=s1_he,
            jump_probs_by_diff=s1_jp,
            keep_s1_priors=False,
            pool_weight=0.0,
            logodds_beta=0.0,
        )
        np.testing.assert_allclose(m_hs["Challenge"], p_hs)
        np.testing.assert_allclose(m_he["Challenge"], p_he)
        np.testing.assert_allclose(m_jp["Challenge"], p_jmp)

        # Preserved when pool_weight > 0.
        k_hs, k_he, k_jp = kind_planner_runtime.merge_stage2a_priors(
            s2a_out,
            hold_probs_by_diff=s1_hs,
            hold_end_probs_by_diff=s1_he,
            jump_probs_by_diff=s1_jp,
            keep_s1_priors=False,
            pool_weight=0.5,
            logodds_beta=0.0,
        )
        np.testing.assert_allclose(k_hs["Challenge"], s1_hs["Challenge"])
        np.testing.assert_allclose(k_he["Challenge"], s1_he["Challenge"])
        np.testing.assert_allclose(k_jp["Challenge"], s1_jp["Challenge"])

    def test_optional_stage2_kwargs_forward_compat(self) -> None:
        def _old_fn(x: int) -> int:
            return x

        def _new_fn(
            x: int,
            *,
            s2a_kind_pool_mode: str = "geo",
            extreme_twist_penalty: float = 0.0,
        ) -> tuple[int, str, float]:
            return x, s2a_kind_pool_mode, extreme_twist_penalty

        self.assertEqual(kind_planner_runtime.optional_stage2_kwargs(_old_fn), {})
        with self.assertRaisesRegex(ValueError, "s2a_kind_pool_mode"):
            kind_planner_runtime.optional_stage2_kwargs(
                _old_fn, s2a_kind_pool_mode="linear"
            )
        with self.assertRaisesRegex(ValueError, "extreme_twist_penalty"):
            kind_planner_runtime.optional_stage2_kwargs(
                _old_fn, extreme_twist_penalty=1.0
            )
        self.assertEqual(
            kind_planner_runtime.optional_stage2_kwargs(
                _new_fn,
                s2a_kind_pool_mode="linear",
                extreme_twist_penalty=2.0,
            ),
            {"s2a_kind_pool_mode": "linear", "extreme_twist_penalty": 2.0},
        )

    def test_predict_pack_reuses_muq_and_loads_once(self) -> None:
        grid = _make_grid()
        muq = np.zeros((200, 1024), dtype=np.float32)
        exp = _make_exp(audio_feature_type="mert", mert_suffix=".muq.npy")
        pre = selection_audio.PreloadedSelectionAudio(
            sel_pair=(nn.Linear(4, 4), exp),
            sel_ens=None,
            song_audio=muq,
            song_audio_map=None,
        )
        p_hs, p_he, p_jmp, post = _make_fake_s2a_outputs(2)
        stems = np.zeros((4, 48, 36), dtype=np.float16)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "s2a.pt"
            ckpt.write_bytes(b"ckpt")
            with (
                mock.patch.object(
                    kind_planner, "load_kind_planner", return_value=None, autospec=True
                ) as mock_load,
                mock.patch.object(
                    kind_planner,
                    "kind_planner_requires_stems48",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    stage1_inference,
                    "resolve_beat_synced_stems48_44k",
                    return_value=stems,
                    autospec=True,
                ) as mock_stems,
                mock.patch.object(
                    stage1_inference,
                    "load_or_extract_mert_for_audio",
                    autospec=True,
                ) as mock_mert,
                mock.patch.object(
                    kind_planner,
                    "predict_chart_kind_priors_and_posteriors",
                    return_value=(p_hs, p_he, p_jmp, post),
                    autospec=True,
                ) as mock_pred,
            ):
                out = kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
                    ckpt,
                    chart_specs=[
                        ("Easy", np.array([0.5, 1.0], dtype=np.float64), 4, 1.0),
                        ("Challenge", np.array([0.5, 1.0], dtype=np.float64), 10, 2.0),
                    ],
                    beat_grid=grid,
                    audio_path="song.ogg",
                    preloaded=pre,
                    device="cpu",
                )
        self.assertEqual(mock_load.call_count, 1)
        self.assertEqual(mock_stems.call_count, 1)
        self.assertEqual(mock_mert.call_count, 0)
        self.assertEqual(mock_pred.call_count, 2)
        self.assertIs(mock_pred.call_args.kwargs["song_muq"], muq)
        self.assertIs(mock_pred.call_args.kwargs["stems48"], stems)
        self.assertEqual(out.kind_probs_by_diff["Challenge"].shape, (2, 4))
        np.testing.assert_allclose(
            np.sum(out.kind_probs_by_diff["Challenge"], axis=-1),
            np.ones((2,), dtype=np.float32),
            atol=1e-5,
        )

    def test_predict_pack_unmocked_uses_batched_planner_matching_solo(self) -> None:
        import dataclasses

        grid = _make_grid()
        muq = np.ones((200, 16), dtype=np.float32) * 0.25
        exp = _make_exp(audio_feature_type="mert", mert_suffix=".muq.npy")
        pre = selection_audio.PreloadedSelectionAudio(
            sel_pair=(nn.Linear(4, 4), exp),
            sel_ens=None,
            song_audio=muq,
            song_audio_map=None,
        )
        cfg = kind_planner.KindPlannerConfig(
            d_model=16,
            n_heads=2,
            n_layers=1,
            ffn_mult=2,
            conv_kernel=3,
            dropout=0.0,
            audio_dropout=0.0,
            use_stems48=False,
            muq_dim=32,
        )
        torch.manual_seed(0)
        mdl = kind_planner.BidirectionalNoteKindPlanner(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "tiny_s2a.pt"
            torch.save(
                {
                    "model_cfg": dataclasses.asdict(cfg),
                    "model_state_dict": mdl.state_dict(),
                },
                ckpt,
            )
            specs = [
                ("Easy", np.array([0.5, 1.0], dtype=np.float64), 4, 1.0),
                (
                    "Challenge",
                    np.array([0.25, 0.5, 1.0, 1.25], dtype=np.float64),
                    10,
                    2.0,
                ),
            ]
            from stepcovnet.stage2.kind_planner import batch as kind_planner_batch

            with mock.patch.object(
                kind_planner_batch,
                "predict_charts_kind_priors_and_posteriors_batched",
                wraps=kind_planner_batch.predict_charts_kind_priors_and_posteriors_batched,
                autospec=True,
            ) as batch_spy:
                out_batched = (
                    kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
                        ckpt,
                        chart_specs=specs,
                        beat_grid=grid,
                        audio_path="song.ogg",
                        preloaded=pre,
                        device="cpu",
                    )
                )
            self.assertEqual(batch_spy.call_count, 1)
            for diff_name, onsets, meter, td in specs:
                s_hs, s_he, s_jmp, s_post = (
                    kind_planner.predict_chart_kind_priors_and_posteriors(
                        ckpt,
                        times_sec=onsets,
                        beat_grid=grid,
                        audio_path="song.ogg",
                        difficulty=diff_name.lower(),
                        meter=meter,
                        target_density=td,
                        device="cpu",
                        song_muq=muq,
                    )
                )
                np.testing.assert_allclose(
                    out_batched.hold_start_probs_by_diff[diff_name], s_hs, atol=1e-5
                )
                np.testing.assert_allclose(
                    out_batched.hold_end_probs_by_diff[diff_name], s_he, atol=1e-5
                )
                np.testing.assert_allclose(
                    out_batched.jump_probs_by_diff[diff_name], s_jmp, atol=1e-5
                )
                np.testing.assert_allclose(
                    out_batched.posteriors_by_diff[diff_name], s_post, atol=1e-5
                )


class KindPlannerForwardingTest(unittest.TestCase):
    def test_pack_decode_and_solo_forward_stage2a(self) -> None:
        exp = _make_exp()
        wrap = arrow_models.SelectionArrowModelWrapper(
            model=nn.Linear(4, 4), experiment=exp
        )
        pre = selection_audio.PreloadedSelectionAudio(
            sel_pair=(wrap.model, exp),
            sel_ens=None,
            song_audio=None,
            song_audio_map=None,
        )
        grid = _make_grid()
        _, _, _, post = _make_fake_s2a_outputs(2)
        post[0, 0] = -0.1
        post[1, 0] = -0.9

        captured: dict[str, object] = {}

        def _capture_batch(
            _m: object, charts: list[object], _e: object, **kw: object
        ) -> list[np.ndarray]:
            captured["charts"] = charts
            captured["kw"] = kw
            return [np.array([1, 4], dtype=np.int64)]

        with mock.patch.object(
            selection_eval,
            "generate_charts_autoregressive_batched",
            side_effect=_capture_batch,
            autospec=True,
        ):
            pack_decode.decode_pack_arrows_for_onsets(
                [(np.array([1.0, 0.5], dtype=np.float64), "challenge", 10, 1.0)],
                arrow_model=wrap,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=pre,
                stage2a_posteriors=[post],
                selection_kind_planner_logodds_beta=0.25,
                selection_kind_planner_pool_weight=0.45,
            )
        ch_list = captured["charts"]
        assert isinstance(ch_list, list)
        ch = ch_list[0]
        assert isinstance(ch, selection_datasets.SelectionChart)
        assert ch.stage2a_posteriors is not None
        np.testing.assert_allclose(ch.stage2a_posteriors[:, 0], np.array([-0.9, -0.1]))
        kw = captured["kw"]
        assert isinstance(kw, dict)
        self.assertAlmostEqual(float(kw["s2a_logodds_beta"]), 0.25)
        self.assertAlmostEqual(float(kw["s2a_kind_pool_weight"]), 0.45)

        solo_cap: dict[str, object] = {}

        def _capture_solo(
            _m: object, chart: object, _e: object, **kw: object
        ) -> np.ndarray:
            solo_cap["chart"] = chart
            solo_cap["kw"] = kw
            return np.array([1, 4], dtype=np.int64)

        with mock.patch.object(
            selection_eval,
            "generate_chart_autoregressive",
            side_effect=_capture_solo,
            autospec=True,
        ):
            pack_decode.decode_arrows_for_onsets(
                np.array([1.0, 0.5], dtype=np.float64),
                arrow_model=wrap,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                difficulty="challenge",
                meter=10,
                target_density=1.0,
                preloaded_audio=pre,
                stage2a_posteriors=post,
                selection_kind_planner_logodds_beta=0.1,
                selection_kind_planner_pool_weight=0.3,
            )
        solo_ch = solo_cap["chart"]
        assert isinstance(solo_ch, selection_datasets.SelectionChart)
        assert solo_ch.stage2a_posteriors is not None
        np.testing.assert_allclose(
            solo_ch.stage2a_posteriors[:, 0], np.array([-0.9, -0.1])
        )
        solo_kw = solo_cap["kw"]
        assert isinstance(solo_kw, dict)
        self.assertAlmostEqual(float(solo_kw["s2a_logodds_beta"]), 0.1)
        self.assertAlmostEqual(float(solo_kw["s2a_kind_pool_weight"]), 0.3)

        # Shared align_stage2a_posteriors rejects malformed <4-col Stage-2A arrays.
        with self.assertRaisesRegex(ValueError, "stage2a_posteriors\\[0\\] shape"):
            pack_decode.decode_pack_arrows_for_onsets(
                [(np.array([1.0, 0.5], dtype=np.float64), "challenge", 10, 1.0)],
                arrow_model=wrap,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=pre,
                stage2a_posteriors=[np.zeros((2, 3), dtype=np.float32)],
            )

    def test_pipeline_single_and_pack_keep_s1_priors_with_pool(self) -> None:
        exp = _make_exp()
        wrap = arrow_models.SelectionArrowModelWrapper(
            model=nn.Linear(4, 4), experiment=exp
        )
        grid = _make_grid()
        p_hs, p_he, p_jmp, post = _make_fake_s2a_outputs(2)
        s2a_out = kind_planner_runtime.Stage2APackOutputs(
            hold_start_probs_by_diff={"Challenge": p_hs, "challenge": p_hs},
            hold_end_probs_by_diff={"Challenge": p_he, "challenge": p_he},
            jump_probs_by_diff={"Challenge": p_jmp, "challenge": p_jmp},
            posteriors_by_diff={"Challenge": post, "challenge": post},
            kind_probs_by_diff={
                "Challenge": np.exp(post[:, :4]),
                "challenge": np.exp(post[:, :4]),
            },
        )
        s1_hs = np.array([0.88, 0.12], dtype=np.float32)

        def _fake_pack_onsets(*_a: object, **kw: object) -> tuple[dict, object]:
            out_hp = kw.get("out_hold_probs")
            if isinstance(out_hp, dict):
                out_hp["Challenge"] = s1_hs
            return {"Challenge": np.array([0.5, 1.0], dtype=np.float64)}, grid

        pack_cap: dict[str, object] = {}

        def _fake_gen_batch(
            _m: object, charts: list[object], _e: object, **kw: object
        ) -> list[np.ndarray]:
            pack_cap["charts"] = charts
            pack_cap["kw"] = kw
            return [np.array([1, 4], dtype=np.int64)]

        with (
            mock.patch.object(
                generator.stage1_inference,
                "onset_model_supports_hold_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_pack_onsets,
                autospec=True,
            ),
            mock.patch.object(
                kind_planner_runtime,
                "predict_pack_stage2a_priors_and_posteriors",
                return_value=s2a_out,
                autospec=True,
            ),
            mock.patch.object(
                selection_eval,
                "generate_charts_autoregressive_batched",
                side_effect=_fake_gen_batch,
                autospec=True,
            ),
        ):
            generator.generate_output_data(
                audio_path="song.ogg",
                song_title="Toy",
                onset_model=_FakeOnset(),
                arrow_model=wrap,
                difficulties=[
                    stage1_inference.DifficultyPreset(
                        name="Challenge", meter=10, target_density=2.0
                    )
                ],
                selection_kind_planner_path="s2a.pt",
                selection_kind_planner_pool_weight=0.5,
                selection_kind_planner_keep_s1_priors=False,
            )
        ch_pack = pack_cap["charts"]
        assert isinstance(ch_pack, list)
        ch0 = ch_pack[0]
        assert isinstance(ch0, selection_datasets.SelectionChart)
        assert ch0.s1_hold_start_probs is not None
        # pool_weight=0.5 MUST preserve Stage-1 HoldAct priors even when keep_s1_priors=False.
        np.testing.assert_allclose(ch0.s1_hold_start_probs, s1_hs)
        assert ch0.stage2a_posteriors is not None
        np.testing.assert_allclose(ch0.stage2a_posteriors, post)
        kw_pack = pack_cap["kw"]
        assert isinstance(kw_pack, dict)
        self.assertAlmostEqual(float(kw_pack["s2a_kind_pool_weight"]), 0.5)

        # Single-chart path with keep_s1_priors=False, pool=0, beta=0 replaces Stage-1 priors.
        def _fake_single_onsets(*_a: object, **kw: object) -> tuple[np.ndarray, object]:
            out_hp = kw.get("out_hold_probs")
            if isinstance(out_hp, dict):
                out_hp["hold_start_probs"] = s1_hs
            return np.array([0.5, 1.0], dtype=np.float64), grid

        single_cap: dict[str, object] = {}

        def _fake_gen_single(
            _m: object, chart: object, _e: object, **kw: object
        ) -> np.ndarray:
            single_cap["chart"] = chart
            single_cap["kw"] = kw
            return np.array([1, 4], dtype=np.int64)

        with (
            mock.patch.object(
                generator.stage1_inference,
                "onset_model_supports_hold_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_onsets_from_audio",
                side_effect=_fake_single_onsets,
                autospec=True,
            ),
            mock.patch.object(
                kind_planner_runtime,
                "predict_pack_stage2a_priors_and_posteriors",
                return_value=s2a_out,
                autospec=True,
            ),
            mock.patch.object(
                selection_eval,
                "generate_chart_autoregressive",
                side_effect=_fake_gen_single,
                autospec=True,
            ),
        ):
            generator.generate_output_data(
                audio_path="song.ogg",
                song_title="Toy",
                onset_model=_FakeOnset(),
                arrow_model=wrap,
                selection_kind_planner_path="s2a.pt",
                selection_kind_planner_pool_weight=0.0,
                selection_kind_planner_logodds_beta=0.0,
                selection_kind_planner_keep_s1_priors=False,
            )
        ch_single = single_cap["chart"]
        assert isinstance(ch_single, selection_datasets.SelectionChart)
        assert ch_single.s1_hold_start_probs is not None
        np.testing.assert_allclose(ch_single.s1_hold_start_probs, p_hs)
        assert ch_single.stage2a_posteriors is not None
        np.testing.assert_allclose(ch_single.stage2a_posteriors, post)

    def test_pipeline_pack_sorts_slot_probs_and_stage2a_posteriors(self) -> None:
        exp = _make_exp()
        wrap = arrow_models.SelectionArrowModelWrapper(
            model=nn.Linear(4, 4), experiment=exp
        )
        grid = _make_grid()
        p_hs, p_he, p_jmp, post = _make_fake_s2a_outputs(2)
        post[0, 0] = -0.15
        post[1, 0] = -0.85
        s2a_out = kind_planner_runtime.Stage2APackOutputs(
            hold_start_probs_by_diff={"Challenge": p_hs},
            hold_end_probs_by_diff={"Challenge": p_he},
            jump_probs_by_diff={"Challenge": p_jmp},
            posteriors_by_diff={"Challenge": post},
            kind_probs_by_diff={"Challenge": np.exp(post[:, :4])},
        )

        def _fake_unsorted_pack(*_a: object, **kw: object) -> tuple[dict, object]:
            out_sp = kw.get("out_slot_probs")
            if isinstance(out_sp, dict):
                out_sp["Challenge"] = np.array([0.9, 0.2], dtype=np.float32)
            return {"Challenge": np.array([1.0, 0.5], dtype=np.float64)}, grid

        pack_cap: dict[str, object] = {}

        def _fake_gen_batch(
            _m: object, charts: list[object], _e: object, **_kw: object
        ) -> list[np.ndarray]:
            pack_cap["charts"] = charts
            return [np.array([1, 4], dtype=np.int64)]

        with (
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_unsorted_pack,
                autospec=True,
            ),
            mock.patch.object(
                kind_planner_runtime,
                "predict_pack_stage2a_priors_and_posteriors",
                return_value=s2a_out,
                autospec=True,
            ),
            mock.patch.object(
                selection_eval,
                "generate_charts_autoregressive_batched",
                side_effect=_fake_gen_batch,
                autospec=True,
            ),
        ):
            generator.generate_output_data(
                audio_path="song.ogg",
                song_title="Toy",
                onset_model=_FakeOnset(),
                arrow_model=wrap,
                difficulties=[
                    stage1_inference.DifficultyPreset(
                        name="Challenge", meter=10, target_density=2.0
                    )
                ],
                selection_s1_slot_prob_gate=0.5,
                selection_kind_planner_path="s2a.pt",
            )
        ch_pack = pack_cap["charts"]
        assert isinstance(ch_pack, list)
        ch0 = ch_pack[0]
        assert isinstance(ch0, selection_datasets.SelectionChart)
        np.testing.assert_allclose(ch0.times_sec, np.array([0.5, 1.0]))
        assert ch0.s1_slot_probs is not None
        np.testing.assert_allclose(
            ch0.s1_slot_probs, np.array([0.2, 0.9], dtype=np.float32)
        )
        assert ch0.stage2a_posteriors is not None
        np.testing.assert_allclose(
            ch0.stage2a_posteriors[:, 0], np.array([-0.85, -0.15], dtype=np.float32)
        )
