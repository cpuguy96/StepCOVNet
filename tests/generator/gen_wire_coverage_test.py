from __future__ import annotations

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
    pack_decode_solo,
    pipeline,
    preset_loading,
    presets,
    selection_audio,
    selection_decode,
)
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2 import kind_planner
from stepcovnet.stage2.kind_planner import features as kp_feat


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


def _make_s2a_out(
    n: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    kind_planner_runtime.Stage2APackOutputs,
]:
    probs = np.tile(np.array([[0.7, 0.1, 0.15, 0.05]], dtype=np.float32), (n, 1))
    log_p = np.log(probs).astype(np.float32)
    post = np.concatenate([log_p, np.zeros((n, 1), dtype=np.float32)], axis=-1)
    p_hs = probs[:, 2].copy()
    p_he = probs[:, 3].copy()
    p_jmp = probs[:, 1].copy()
    out = kind_planner_runtime.Stage2APackOutputs(
        hold_start_probs_by_diff={"Challenge": p_hs, "Easy": p_hs, "challenge": p_hs},
        hold_end_probs_by_diff={"Challenge": p_he, "Easy": p_he, "challenge": p_he},
        jump_probs_by_diff={"Challenge": p_jmp, "Easy": p_jmp, "challenge": p_jmp},
        posteriors_by_diff={"Challenge": post, "Easy": post, "challenge": post},
        kind_probs_by_diff={
            "Challenge": probs,
            "Easy": probs,
            "challenge": probs,
        },
    )
    return p_hs, p_he, p_jmp, post, out


class _FakeOnset(nn.Module):
    audio_feature_type = "mert"
    n_enc_layers = 1

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _FakeRollModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class GenWireRuntimeBranchesTest(unittest.TestCase):
    def test_runtime_helper_edge_branches(self) -> None:
        choices = kind_planner_runtime.rate_control_band_choices()
        self.assertIn("s2a_adaptive", choices)

        # Uninspectable callable (signature raises ValueError) handles defaults cleanly.
        with mock.patch.object(
            kind_planner_runtime.inspect,
            "signature",
            side_effect=ValueError("no sig"),
            autospec=True,
        ):
            self.assertEqual(kind_planner_runtime.optional_stage2_kwargs(object()), {})

        # resolve_kind_planner_path handles None, blank, and real path.
        self.assertIsNone(kind_planner_runtime.resolve_kind_planner_path(None))
        self.assertIsNone(kind_planner_runtime.resolve_kind_planner_path("   "))
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "kp.pt"
            ckpt.write_bytes(b"ok")
            self.assertEqual(
                kind_planner_runtime.resolve_kind_planner_path(str(ckpt)),
                str(ckpt.resolve()),
            )

        # resolve_song_muq: song_audio_map hit, map None miss, sel_pair non-muq miss,
        # sibling file hit, and offline extraction hit.
        muq_arr = np.zeros((10, 16), dtype=np.float32)
        pre_map = selection_audio.PreloadedSelectionAudio(
            sel_pair=None,
            sel_ens=None,
            song_audio=None,
            song_audio_map={("mert", ".muq.npy"): muq_arr},
        )
        self.assertIs(
            kind_planner_runtime.resolve_song_muq(pre_map, "song.ogg"), muq_arr
        )
        pre_map_none = selection_audio.PreloadedSelectionAudio(
            sel_pair=None,
            sel_ens=None,
            song_audio=None,
            song_audio_map={("mert", ".muq.npy"): None},
        )
        with mock.patch.object(
            kp_feat,
            "resolve_muq_path",
            return_value=pathlib.Path("song.muq.npy"),
            autospec=True,
        ):
            self.assertIsNone(
                kind_planner_runtime.resolve_song_muq(pre_map_none, "song.ogg")
            )
            pre_non_muq = selection_audio.PreloadedSelectionAudio(
                sel_pair=(nn.Linear(4, 4), _make_exp(audio_feature_type="none")),
                sel_ens=None,
                song_audio=muq_arr,
                song_audio_map=None,
            )
            self.assertIsNone(
                kind_planner_runtime.resolve_song_muq(pre_non_muq, "song.ogg")
            )
            self.assertIsNone(kind_planner_runtime.resolve_song_muq(None, "song.ogg"))
        with (
            mock.patch.object(
                kp_feat, "resolve_muq_path", return_value=None, autospec=True
            ),
            mock.patch.object(
                stage1_inference,
                "load_or_extract_mert_for_audio",
                return_value=muq_arr,
                autospec=True,
            ) as mock_mert,
        ):
            got = kind_planner_runtime.resolve_song_muq(
                None, "song.ogg", device="cpu", use_mert_cache=False
            )
            assert got is not None
            np.testing.assert_allclose(got, muq_arr)
            self.assertEqual(mock_mert.call_count, 1)

        # Explicit stems48 skips resolve_beat_synced_stems48_44k.
        grid = _make_grid()
        p_hs, p_he, p_jmp, post, _ = _make_s2a_out(2)
        stems = np.zeros((4, 48, 36), dtype=np.float16)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "kp.pt"
            ckpt.write_bytes(b"ok")
            with (
                mock.patch.object(
                    kind_planner, "load_kind_planner", return_value=None, autospec=True
                ),
                mock.patch.object(
                    kind_planner,
                    "kind_planner_requires_stems48",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    stage1_inference,
                    "resolve_beat_synced_stems48_44k",
                    autospec=True,
                ) as mock_stems,
                mock.patch.object(
                    kp_feat,
                    "resolve_muq_path",
                    return_value=pathlib.Path("song.muq.npy"),
                    autospec=True,
                ),
                mock.patch.object(
                    kind_planner,
                    "predict_chart_kind_priors_and_posteriors",
                    return_value=(p_hs, p_he, p_jmp, post),
                    autospec=True,
                ),
            ):
                out = kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
                    ckpt,
                    chart_specs=[
                        ("Challenge", np.array([0.5, 1.0], dtype=np.float64), 10, 2.0)
                    ],
                    beat_grid=grid,
                    audio_path="song.ogg",
                    stems48=stems,
                    device="cpu",
                )
            self.assertEqual(mock_stems.call_count, 0)
            self.assertIn("Challenge", out.posteriors_by_diff)

    def test_preset_loading_null_kind_planner_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "s1.pt").write_bytes(b"s1")
            (root / "s2.pt").write_bytes(b"s2")
            preset = presets.GenerationPreset(
                schema_version=presets.SCHEMA_VERSION,
                name="null_kp",
                version="1.0",
                description="null kp",
                stage1=presets.Stage1Spec(models=(presets.ModelSpec(path="s1.pt"),)),
                stage2=presets.Stage2Spec(
                    models=(presets.ModelSpec(path="s2.pt"),),
                    decoding={"selection_kind_planner_path": None},
                ),
            )
            cli_defs = preset_loading.preset_cli_defaults(preset, base_dir=root)
            self.assertIsNone(cli_defs["selection_kind_planner_path"])

    def test_cli_validation_error_branches(self) -> None:
        base = ["--audio_path", "song.ogg", "--output_file", "out.sm"]
        error_cases = [
            [
                *base,
                "--onset_model_path",
                "a.pt",
                "--onset_model_paths",
                "b.pt",
                "c.pt",
            ],
            [*base, "--onset_weights", "1.0"],
            [*base, "--onset_hold_weights", "1.0"],
            [
                *base,
                "--onset_model_paths",
                "a.pt",
                "b.pt",
                "--onset_hold_weights",
                "1.0",
            ],
            [
                *base,
                "--arrow_model_path",
                "a.pt",
                "--arrow_model_paths",
                "b.pt",
                "c.pt",
            ],
            [*base, "--arrow_meta_stacker_path", "ms.pt"],
            [*base, "--selection_note_kind_temperature", "0.0"],
            [*base, "--selection_s1_slot_prob_gate", "1.5"],
            [*base, "--s1_beat_vocab_blend_weight", "-0.1"],
            [*base, "--s1_beat_hmm_alpha", "1.5"],
            [*base, "--s1_beat_card_weight", "-0.5"],
        ]
        for argv in error_cases:
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                cli.main(argv)


class GenWireDecodeAndPipelineBranchesTest(unittest.TestCase):
    def test_decode_arrows_ensemble_and_pack_solo_none_s2a(self) -> None:
        exp = _make_exp()
        m1 = _FakeRollModel()
        m2 = _FakeRollModel()
        ens = arrow_models.SelectionEnsembleArrowModelWrapper(
            members=(
                arrow_models.SelectionArrowModelWrapper(model=m1, experiment=exp),
                arrow_models.SelectionArrowModelWrapper(model=m2, experiment=exp),
            ),
            weights=(0.5, 0.5),
            blend_mode="probs",
        )
        grid = _make_grid()
        _, _, _, post, _ = _make_s2a_out(2)
        pre_ens = selection_audio.PreloadedSelectionAudio(
            sel_pair=None,
            sel_ens=ens,
            song_audio=None,
            song_audio_map={selection_audio.selection_audio_cache_key(exp): None},
        )
        # Ensemble path through decode_arrows_for_onsets + s1_jump_probs + stage2a_posteriors.
        with mock.patch.object(
            selection_eval,
            "generate_chart_ensemble_autoregressive",
            return_value=np.array([1, 4], dtype=np.int64),
            autospec=True,
        ):
            t_out, c_out = pack_decode.decode_arrows_for_onsets(
                np.array([1.0, 0.5], dtype=np.float64),
                arrow_model=ens,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                difficulty="challenge",
                meter=10,
                target_density=1.0,
                preloaded_audio=pre_ens,
                s1_jump_probs=np.array([0.3, 0.1], dtype=np.float32),
                stage2a_posteriors=post,
            )
            self.assertEqual(t_out.size, 2)
            self.assertEqual(c_out.tolist(), [1, 4])

            # Also cover selection_decode.predict_selection_ensemble_arrows_for_onsets
            # when s1_jump_probs/stage2a_posteriors are None and roll_threshold > 1.0.
            rows = selection_decode.predict_selection_ensemble_arrows_for_onsets(
                np.array([0.5, 1.0], dtype=np.float64),
                ensemble=ens,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                difficulty="challenge",
                meter=10,
                target_density=1.0,
                song_audio_map={selection_audio.selection_audio_cache_key(exp): None},
                greedy=True,
                temperature=1.0,
                top_p=0.95,
                kind_preserving_top_p=True,
                hold_start_bias=0.0,
                repetition_penalty_base=1.0,
                note_kind_rate_control=False,
                roll_threshold=2.0,
                seed=42,
            )
            self.assertEqual(len(rows), 2)

            # Pipeline predict_notes_for_onsets ensemble branch.
            p_rows = pipeline.predict_notes_for_onsets(
                np.array([0.5, 1.0], dtype=np.float64),
                sel_pair=None,
                sel_ens=ens,
                selection_song_audio=None,
                selection_song_audio_map={
                    selection_audio.selection_audio_cache_key(exp): None
                },
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                difficulty="challenge",
                meter=10,
                target_density=1.0,
                selection_greedy=True,
                selection_temperature=1.0,
                selection_top_p=0.95,
                selection_kind_preserving_top_p=True,
                selection_hold_bias=0.0,
                selection_rep_penalty=1.0,
                selection_rate_control=False,
                seed=42,
            )
            self.assertEqual(len(p_rows), 2)

        # pack_decode per_chart_decoding validates s2a_kind_pool_mode & extreme_twist_penalty.
        wrap = arrow_models.SelectionArrowModelWrapper(model=m1, experiment=exp)
        pre_solo = selection_audio.PreloadedSelectionAudio(
            sel_pair=(m1, exp),
            sel_ens=None,
            song_audio=None,
            song_audio_map=None,
        )
        with mock.patch.object(
            selection_eval,
            "generate_charts_autoregressive_batched",
            return_value=[np.array([1, 4], dtype=np.int64)],
            autospec=True,
        ):
            pack_decode.decode_pack_arrows_for_onsets(
                [(np.array([0.5, 1.0], dtype=np.float64), "challenge", 10, 1.0)],
                arrow_model=wrap,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=pre_solo,
                per_chart_decoding=[
                    {"s2a_kind_pool_mode": "geo", "extreme_twist_penalty": 0.0}
                ],
            )

        # pack_decode_solo with norm_s2a_posteriors=None on both coalesced & grouped paths.
        with mock.patch.object(
            selection_eval,
            "generate_charts_ensemble_autoregressive_batched",
            return_value=[
                np.array([1, 4], dtype=np.int64),
                np.array([2, 8], dtype=np.int64),
            ],
            autospec=True,
        ):
            pack_decode_solo.decode_pack_solo_chunks(
                loaded=pre_solo,
                norm_specs=[
                    (np.array([0.5, 1.0], dtype=np.float64), "challenge", 10, 1.0),
                    (np.array([0.5, 1.0], dtype=np.float64), "easy", 4, 0.5),
                ],
                non_empty_indices=[0, 1],
                resolved_bands=["v4", "v4"],
                resolved_per_chart=[{"temperature": 0.9}, {"temperature": 1.1}],
                cal_s1_holds=[None, None],
                norm_s1_hold_ends=[None, None],
                norm_s1_slots=[None, None],
                norm_s2a_posteriors=None,
                audio_path="song.ogg",
                audio_paths=None,
                preloaded_audios=None,
                bpm_per_idx=[120, 120],
                grid_per_idx=[grid, grid],
                seed_per_idx=[42, 43],
                eff_chunk_size=4,
                results=[
                    (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)),
                    (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)),
                ],
                selection_precision=None,
                compile_selection_step=False,
                selection_greedy=False,
                selection_temperature=1.0,
                selection_top_p=0.95,
                selection_kind_preserving_top_p=True,
                selection_hold_bias=0.0,
                selection_rep_penalty=1.0,
                selection_crossover_penalty=0.0,
                selection_crossover_deadband=0.0,
                selection_doublestep_penalty=0.0,
                selection_hold_chain_penalty=0.0,
                selection_streak_penalty=0.0,
                selection_hold_dur_decode_weight=0.0,
                selection_s1_hold_prior_alpha=0.0,
                selection_s1_hold_prior_center=0.5,
                default_jump_guard="none",
                s1_hold_end_alpha=0.0,
                s1_hold_end_center=0.5,
                selection_s1_hold_rate_control=0.0,
                selection_s1_hold_rc_gate=0.0,
                selection_rate_control=False,
                selection_note_kind_temperature=1.0,
                selection_weight_int8=False,
                h_la=0,
                k_la=1,
                mode_la="mbr",
                margin_la=0.0,
            )

        with mock.patch.object(
            selection_eval,
            "generate_charts_autoregressive_batched",
            return_value=[np.array([1, 4], dtype=np.int64)],
            autospec=True,
        ):
            pack_decode_solo.decode_pack_solo_chunks(
                loaded=pre_solo,
                norm_specs=[
                    (np.array([0.5, 1.0], dtype=np.float64), "challenge", 10, 1.0)
                ],
                non_empty_indices=[0],
                resolved_bands=["v4"],
                resolved_per_chart=None,
                cal_s1_holds=[None],
                norm_s1_hold_ends=[None],
                norm_s1_slots=[None],
                norm_s2a_posteriors=None,
                audio_path="song.ogg",
                audio_paths=None,
                preloaded_audios=None,
                bpm_per_idx=[120],
                grid_per_idx=[grid],
                seed_per_idx=[42],
                eff_chunk_size=4,
                results=[(np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64))],
                selection_precision=None,
                compile_selection_step=False,
                selection_greedy=False,
                selection_temperature=1.0,
                selection_top_p=0.95,
                selection_kind_preserving_top_p=True,
                selection_hold_bias=0.0,
                selection_rep_penalty=1.0,
                selection_crossover_penalty=0.0,
                selection_crossover_deadband=0.0,
                selection_doublestep_penalty=0.0,
                selection_hold_chain_penalty=0.0,
                selection_streak_penalty=0.0,
                selection_hold_dur_decode_weight=0.0,
                selection_s1_hold_prior_alpha=0.0,
                selection_s1_hold_prior_center=0.5,
                default_jump_guard="none",
                s1_hold_end_alpha=0.0,
                s1_hold_end_center=0.5,
                selection_s1_hold_rate_control=0.0,
                selection_s1_hold_rc_gate=0.0,
                selection_rate_control=False,
                selection_note_kind_temperature=1.0,
                selection_weight_int8=False,
                h_la=0,
                k_la=1,
                mode_la="mbr",
                margin_la=0.0,
            )

        # Compiled CUDA solo model with forward_step routes via ensemble CUDA Graph path
        # even when resolved_per_chart is None (single-arm fast preset).
        class _CudaStepModel:
            def forward_step(self, *_args: object, **_kwargs: object) -> object:
                return None

        assert pre_solo.sel_pair is not None
        pre_cuda_solo = selection_audio.PreloadedSelectionAudio(
            sel_pair=(_CudaStepModel(), pre_solo.sel_pair[1]),  # type: ignore[arg-type]
            sel_ens=None,
            song_audio=pre_solo.song_audio,
            song_audio_map={},
        )
        with (
            mock.patch.object(
                pack_decode_solo.arrow_models,
                "model_device",
                return_value=torch.device("cuda"),
                autospec=True,
            ),
            mock.patch.object(
                selection_eval,
                "generate_charts_ensemble_autoregressive_batched",
                return_value=[np.array([1, 4], dtype=np.int64)],
                autospec=True,
            ) as mock_ens_solo,
        ):
            pack_decode_solo.decode_pack_solo_chunks(
                loaded=pre_cuda_solo,
                norm_specs=[
                    (np.array([0.5, 1.0], dtype=np.float64), "challenge", 10, 1.0)
                ],
                non_empty_indices=[0],
                resolved_bands=["v4"],
                resolved_per_chart=None,
                cal_s1_holds=[None],
                norm_s1_hold_ends=[None],
                norm_s1_slots=[None],
                norm_s2a_posteriors=None,
                audio_path="song.ogg",
                audio_paths=None,
                preloaded_audios=None,
                bpm_per_idx=[120],
                grid_per_idx=[grid],
                seed_per_idx=[42],
                eff_chunk_size=4,
                results=[(np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64))],
                selection_precision=None,
                compile_selection_step=True,
                selection_greedy=False,
                selection_temperature=1.0,
                selection_top_p=0.95,
                selection_kind_preserving_top_p=True,
                selection_hold_bias=0.0,
                selection_rep_penalty=1.0,
                selection_crossover_penalty=0.0,
                selection_crossover_deadband=0.0,
                selection_doublestep_penalty=0.0,
                selection_hold_chain_penalty=0.0,
                selection_streak_penalty=0.0,
                selection_hold_dur_decode_weight=0.0,
                selection_s1_hold_prior_alpha=0.0,
                selection_s1_hold_prior_center=0.5,
                default_jump_guard="none",
                s1_hold_end_alpha=0.0,
                s1_hold_end_center=0.5,
                selection_s1_hold_rate_control=0.0,
                selection_s1_hold_rc_gate=0.0,
                selection_rate_control=False,
                selection_note_kind_temperature=1.0,
                selection_weight_int8=False,
                h_la=0,
                k_la=1,
                mode_la="mbr",
                margin_la=0.0,
            )
        assert mock_ens_solo.call_count == 1
        assert mock_ens_solo.call_args.kwargs["per_chart_decoding"] is None
        assert mock_ens_solo.call_args.kwargs["compile_step"] is True

    def test_pipeline_single_and_pack_extra_branches(self) -> None:
        exp = _make_exp()
        m1 = _FakeRollModel()
        m2 = _FakeRollModel()
        wrap = arrow_models.SelectionArrowModelWrapper(model=m1, experiment=exp)
        ens = arrow_models.SelectionEnsembleArrowModelWrapper(
            members=(
                arrow_models.SelectionArrowModelWrapper(model=m1, experiment=exp),
                arrow_models.SelectionArrowModelWrapper(model=m2, experiment=exp),
            ),
            weights=(0.5, 0.5),
            blend_mode="probs",
        )
        grid = _make_grid()
        _, _, _, _, s2a_out = _make_s2a_out(2)
        presets_pair = [
            stage1_inference.DifficultyPreset(name="Easy", meter=4, target_density=1.0),
            stage1_inference.DifficultyPreset(
                name="Challenge", meter=10, target_density=2.0
            ),
        ]

        # Invalid onset_model / arrow_model.
        with self.assertRaisesRegex(ValueError, "ITGPT placement"):
            generator.generate_output_data(
                audio_path="song.ogg", onset_model=object(), arrow_model=wrap
            )
        with self.assertRaisesRegex(ValueError, "Stage-2 selection"):
            generator.generate_output_data(
                audio_path="song.ogg", onset_model=_FakeOnset(), arrow_model=object()
            )

        # Single-chart empty onsets raises ValueError.
        with (
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_onsets_from_audio",
                return_value=(np.zeros((0,), dtype=np.float64), grid),
                autospec=True,
            ),
            self.assertRaisesRegex(ValueError, "Failed to predict any onsets"),
        ):
            generator.generate_output_data(
                audio_path="song.ogg", onset_model=_FakeOnset(), arrow_model=wrap
            )

        # Single-chart forwards all Stage-1 extra kwargs with hmm_params=None.
        with (
            mock.patch.object(
                generator.stage1_inference,
                "resolve_stage1_beat_hmm_params",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_onsets_from_audio",
                return_value=(np.array([0.5, 1.0], dtype=np.float64), grid),
                autospec=True,
            ) as mock_s1,
            mock.patch.object(
                selection_eval,
                "generate_chart_autoregressive",
                return_value=np.array([1, 4], dtype=np.int64),
                autospec=True,
            ),
        ):
            generator.generate_output_data(
                audio_path="song.ogg",
                onset_model=_FakeOnset(),
                arrow_model=wrap,
                s1_bar_phase_tta=True,
                s1_intro_preroll_beats=16,
                s1_intro_threshold=0.7,
                subslot_offset_scale=0.5,
                s1_beat_vocab_blend_weight=0.2,
                s1_beat_hmm_alpha=0.3,
                s1_density_clamp_band=0.05,
                s1_gap4_nms_prob_cap=0.7,
                s1_quiet_rel_db=-18.0,
            )
            kw = mock_s1.call_args.kwargs
            self.assertTrue(kw["s1_bar_phase_tta"])
            self.assertEqual(kw["s1_intro_preroll_beats"], 16)
            self.assertAlmostEqual(float(kw["s1_intro_threshold"]), 0.7)
            self.assertAlmostEqual(float(kw["subslot_offset_scale"]), 0.5)
            self.assertNotIn("beat_hmm_params", kw)
            self.assertEqual(kw["s1_quiet_rel_db"], -18.0)

        # Pack mode: slot_probs length mismatch raises ValueError.
        def _bad_slot_pack(*_a: object, **kw: object) -> tuple[dict, object]:
            out_sp = kw.get("out_slot_probs")
            if isinstance(out_sp, dict):
                out_sp["Challenge"] = np.array([0.5], dtype=np.float32)
            return {"Challenge": np.array([0.5, 1.0], dtype=np.float64)}, grid

        with (
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_bad_slot_pack,
                autospec=True,
            ),
            self.assertRaisesRegex(ValueError, "s1_slot_probs\\[Challenge\\] length"),
        ):
            generator.generate_output_data(
                audio_path="song.ogg",
                onset_model=_FakeOnset(),
                arrow_model=wrap,
                difficulties=presets_pair[1:],
                selection_s1_slot_prob_gate=0.5,
            )

        # Pack mode: ensemble + Stage-2A + all Stage-1 extra kwargs (hmm_params=None).
        def _good_pack(*_a: object, **_kw: object) -> tuple[dict, object]:
            return {
                "Easy": np.array([0.5, 1.0], dtype=np.float64),
                "Challenge": np.array([0.5, 1.0], dtype=np.float64),
            }, grid

        with (
            mock.patch.object(
                generator.stage1_inference,
                "resolve_stage1_beat_hmm_params",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_good_pack,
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
                "generate_charts_ensemble_autoregressive_batched",
                return_value=[
                    np.array([1, 4], dtype=np.int64),
                    np.array([2, 8], dtype=np.int64),
                ],
                autospec=True,
            ) as mock_ens_b,
        ):
            generator.generate_output_data(
                audio_path="song.ogg",
                onset_model=_FakeOnset(),
                arrow_model=ens,
                difficulties=presets_pair,
                s1_bar_phase_tta=True,
                s1_intro_preroll_beats=16,
                s1_intro_threshold=0.7,
                subslot_offset_scale=0.5,
                s1_beat_vocab_blend_weight=0.2,
                s1_beat_hmm_alpha=0.3,
                s1_density_clamp_band=0.05,
                s1_gap4_nms_prob_cap=0.7,
                s1_quiet_rel_db=-18.0,
                selection_kind_planner_path="s2a.pt",
                selection_kind_planner_pool_weight=0.4,
            )
            self.assertAlmostEqual(
                float(mock_ens_b.call_args.kwargs["s2a_kind_pool_weight"]), 0.4
            )

            # Solo pack mode with lookahead + Stage-2A.
            generator.generate_output_data(
                audio_path="song.ogg",
                onset_model=_FakeOnset(),
                arrow_model=wrap,
                difficulties=presets_pair,
                selection_hold_lookahead=2,
                selection_mbr_beam=2,
                selection_kind_planner_path="s2a.pt",
                selection_kind_planner_pool_weight=0.4,
            )

        # Solo pack mode with per_diff=True + Stage-2A.
        with (
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_good_pack,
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
                side_effect=lambda _m, chs, _e, **_kw: [
                    np.array([1, 4], dtype=np.int64) for _ in chs
                ],
                autospec=True,
            ) as mock_solo_b,
        ):
            generator.generate_output_data(
                audio_path="song.ogg",
                onset_model=_FakeOnset(),
                arrow_model=wrap,
                difficulties=presets_pair,
                selection_s1_hold_prior_per_diff=True,
                selection_kind_planner_path="s2a.pt",
                selection_kind_planner_pool_weight=0.4,
            )
            self.assertAlmostEqual(
                float(mock_solo_b.call_args.kwargs["s2a_kind_pool_weight"]), 0.4
            )
            # Solo pack mode without Stage-2A (covers default False branches).
            generator.generate_output_data(
                audio_path="song.ogg",
                onset_model=_FakeOnset(),
                arrow_model=wrap,
                difficulties=presets_pair,
            )
