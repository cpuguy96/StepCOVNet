from __future__ import annotations

import pathlib
import wave
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking, generator
from stepcovnet.core import audio_metadata
from stepcovnet.generator import (
    arrow_models,
    best_of_n_bridge,
    pack_decode,
    pipeline_pack,
    selection_audio,
)
from stepcovnet.generator import best_of_n_rerank as musicality_rerank
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import constants, models
from stepcovnet.stage2.evaluation import hold_lookahead_biomech


def _code(row: str) -> int:
    mapping = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 2}
    return sum(mapping[ch] * (4 ** (3 - idx)) for idx, ch in enumerate(row))


def _build_tiny_itgpt_model() -> tuple[
    torch.nn.Module, selection_config.SelectionExperimentConfig
]:
    torch.manual_seed(0)
    exp = selection_config.SelectionExperimentConfig(
        dataset=selection_config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="none",
            context_len=32,
        ),
        model=selection_config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=16,
            n_heads=2,
            n_layers=1,
            dropout_rate=0.0,
        ),
        run=selection_config.SelectionRunConfig(),
    )
    mdl = models.build_selection_model(exp).eval()
    return mdl, exp


def test_generate_output_data_best_of_n_single_and_pack_unmocked(
    tmp_path: pathlib.Path,
) -> None:
    """Unmocked integration test of generator.generate_output_data with selection_best_of_n."""

    class _FakeOnset(torch.nn.Module):
        audio_feature_type = "mert"
        n_enc_layers = 1

        def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
            return x

    mdl, exp = _build_tiny_itgpt_model()
    wrap = arrow_models.SelectionArrowModelWrapper(model=mdl, experiment=exp)
    ens = arrow_models.SelectionEnsembleArrowModelWrapper(
        members=(wrap,), weights=(1.0,), blend_mode="probs", meta_stacker=None
    )
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 8.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0, 2.0, 4.0, 6.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    wav_path = tmp_path / "unit.wav"
    sr = 22050
    t_sig = np.arange(sr * 4, dtype=np.float32) / float(sr)
    pcm = (0.3 * np.sin(2.0 * np.pi * 440.0 * t_sig) * 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    onsets = np.arange(8, dtype=np.float64) * 0.25 + 0.5
    unsorted_onsets = onsets[::-1].copy()
    diffs = [
        stage1_inference.DifficultyPreset(name="Easy", meter=4, target_density=1.0),
        stage1_inference.DifficultyPreset(
            name="Challenge", meter=10, target_density=2.0
        ),
    ]

    # N=1 and greedy=True match baseline bit-exact and emit 0 BoN diagnostics.
    with (
        mock.patch.object(
            generator.stage1_inference,
            "predict_itgpt_onsets_from_audio",
            return_value=(onsets, grid),
            autospec=True,
        ),
        musicality_rerank.best_of_n_diagnostics_scope() as n1_diags,
    ):
        base_n1 = generator.generate_output_data(
            audio_path="",
            song_title="Parity",
            onset_model=_FakeOnset(),
            arrow_model=wrap,
            selection_best_of_n=1,
            compile_selection_step=False,
            seed=42,
        )
        greedy_n2 = generator.generate_output_data(
            audio_path="",
            song_title="Parity",
            onset_model=_FakeOnset(),
            arrow_model=wrap,
            selection_greedy=True,
            selection_best_of_n=2,
            compile_selection_step=False,
            seed=42,
        )
        greedy_n1 = generator.generate_output_data(
            audio_path="",
            song_title="Parity",
            onset_model=_FakeOnset(),
            arrow_model=wrap,
            selection_greedy=True,
            selection_best_of_n=1,
            compile_selection_step=False,
            seed=42,
        )
    assert len(n1_diags) == 0
    assert len(base_n1.notes["Challenge"]) == 8
    assert greedy_n2.notes["Challenge"] == greedy_n1.notes["Challenge"]

    # Single-chart BoN with real WAV audio, unsorted onsets, per_diff & rate_control_bands.
    with (
        mock.patch.object(
            generator.stage1_inference,
            "predict_itgpt_onsets_from_audio",
            return_value=(unsorted_onsets, grid),
            autospec=True,
        ),
        musicality_rerank.best_of_n_diagnostics_scope() as single_diags,
    ):
        out_single = generator.generate_output_data(
            audio_path=str(wav_path),
            song_title="UnitSong",
            onset_model=_FakeOnset(),
            arrow_model=wrap,
            selection_best_of_n=2,
            selection_s1_hold_prior_per_diff=True,
            selection_rate_control_bands="cp0_hihold2",
            compile_selection_step=False,
            seed=42,
        )
    assert len(out_single.notes["Challenge"]) == 8
    assert len(single_diags) == 1
    assert single_diags[0].n_candidates == 2

    # Ensemble pack BoN unmocked.
    with (
        mock.patch.object(
            generator.stage1_inference,
            "predict_itgpt_pack_from_audio",
            return_value=(
                {"Easy": unsorted_onsets[:6], "Challenge": unsorted_onsets},
                grid,
            ),
            autospec=True,
        ),
        musicality_rerank.best_of_n_diagnostics_scope() as pack_diags,
    ):
        out_pack = generator.generate_output_data(
            audio_path=str(wav_path),
            song_title="UnitPack",
            onset_model=_FakeOnset(),
            arrow_model=ens,
            difficulties=diffs,
            selection_best_of_n=2,
            selection_s1_hold_prior_per_diff=True,
            selection_rate_control_bands="cp0_hihold2",
            compile_selection_step=False,
            seed=42,
        )
    assert len(out_pack.notes["Easy"]) == 6
    assert len(out_pack.notes["Challenge"]) == 8
    assert len(pack_diags) == 2
    assert all(d.n_candidates == 2 for d in pack_diags)

    # Custom 14-field LookaheadBeamConfig forwards verbatim through best_of_n_bridge -> pack_decode.
    custom_beam = hold_lookahead_biomech.LookaheadBeamConfig(
        biomech_weight=0.5,
        lambda_doublestep=2.25,
        jump_trigger_lo=0.15,
    )
    pre_solo = selection_audio.PreloadedSelectionAudio(
        sel_pair=(mdl, exp), sel_ens=None, song_audio=None, song_audio_map=None
    )
    dummy_stems = np.zeros((1, 48, 4), dtype=np.float32)
    with mock.patch.object(
        pack_decode,
        "decode_pack_arrows_for_onsets",
        wraps=pack_decode.decode_pack_arrows_for_onsets,
        autospec=True,
    ) as wrap_spy:
        best_of_n_bridge.decode_best_of_n_notes_for_charts(
            [(onsets, "Challenge", 10, 2.0)],
            best_of_n=2,
            arrow_model=wrap,
            preloaded=pre_solo,
            audio_path="",
            bpm=120,
            beat_grid=grid,
            s1_hold_start_probs=[None],
            s1_hold_end_probs=[None],
            s1_jump_probs=[None],
            s1_slot_probs=[None],
            stage2a_posteriors=None,
            selection_greedy=False,
            selection_temperature=1.0,
            selection_top_p=0.95,
            selection_kind_preserving_top_p=True,
            selection_hold_bias=0.0,
            selection_rep_penalty=1.07,
            selection_rate_control=True,
            selection_crossover_penalty=0.0,
            selection_crossover_deadband=0.0,
            selection_doublestep_penalty=3.0,
            selection_s1_hold_prior_alpha=0.0,
            selection_s1_hold_prior_center=0.5,
            selection_s1_hold_prior_per_diff=False,
            selection_s1_hold_prior_jump_guard="none",
            s1_hold_end_alpha=0.0,
            s1_hold_end_center=0.85,
            selection_s1_jump_prior_alpha=0.0,
            selection_s1_jump_prior_center=0.25,
            selection_s1_slot_prob_gate=0.0,
            selection_s1_slot_prob_gate_width=0.15,
            selection_rate_control_bands="v4",
            selection_s1_hold_rate_control=0.0,
            selection_s1_hold_rc_gate=0.0,
            selection_note_kind_temperature=1.0,
            selection_precision=None,
            compile_selection_step=False,
            selection_hold_lookahead=0,
            selection_mbr_beam=4,
            selection_mbr_mode="mbr",
            selection_hold_lookahead_margin=0.0,
            selection_hold_lookahead_diverse_hold_states=False,
            beam_config=custom_beam,
            selection_motif_alpha=0.0,
            selection_roll_threshold=2.0,
            stems48_44k=dummy_stems,
            disallow_sibling_stems48=True,
            seed=42,
        )
    assert (
        wrap_spy.call_args.kwargs["selection_hold_lookahead_beam_config"] == custom_beam
    )
    assert len(wrap_spy.call_args.kwargs["stems48_44k_list"]) == 2
    assert wrap_spy.call_args.kwargs["disallow_sibling_stems48_list"] == [True, True]

    # _predict_optional_roll_probs handles solo + ensemble roll_head, blank-filtered subset, and NaN/disabled thresholds.
    exp_r = selection_config.SelectionExperimentConfig(
        dataset=selection_config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="none",
            context_len=32,
        ),
        model=selection_config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=16,
            n_heads=2,
            n_layers=1,
            dropout_rate=0.0,
            use_roll_head=True,
        ),
        run=selection_config.SelectionRunConfig(),
    )
    mdl_r = models.build_selection_model(exp_r).eval()
    assert getattr(mdl_r, "roll_head", None) is not None
    wrap_r = arrow_models.SelectionArrowModelWrapper(model=mdl_r, experiment=exp_r)
    ens_r = arrow_models.SelectionEnsembleArrowModelWrapper(
        members=(wrap_r,), weights=(1.0,), blend_mode="probs", meta_stacker=None
    )
    pre_r_solo = selection_audio.PreloadedSelectionAudio(
        sel_pair=(mdl_r, exp_r), sel_ens=None, song_audio=None, song_audio_map=None
    )
    pre_r_ens = selection_audio.PreloadedSelectionAudio(
        sel_pair=None,
        sel_ens=ens_r,
        song_audio=None,
        song_audio_map={selection_audio.selection_audio_cache_key(exp_r): None},
    )
    sub_times = onsets[1:7]  # simulates 2 filtered blank rows
    sub_codes = np.array(
        [
            _code("2000"),
            _code("3000"),
            _code("1000"),
            _code("2000"),
            _code("3000"),
            _code("0001"),
        ],
        dtype=np.int64,
    )
    for pre_obj in (pre_r_solo, pre_r_ens):
        rp = best_of_n_bridge._predict_optional_roll_probs(
            raw_onsets=unsorted_onsets,
            times_sec=sub_times,
            codes=sub_codes,
            difficulty="Challenge",
            meter=10,
            target_density=2.0,
            audio_path="",
            bpm=120,
            beat_grid=grid,
            preloaded=pre_obj,
            raw_hold_start_probs=np.full(onsets.size, 0.4, dtype=np.float32),
            hold_end_probs=np.full(onsets.size, 0.2, dtype=np.float32),
            jump_probs=np.full(onsets.size, 0.1, dtype=np.float32),
            slot_probs=np.full(onsets.size, 0.9, dtype=np.float32),
            selection_s1_slot_prob_gate=0.5,
            selection_s1_slot_prob_gate_width=0.15,
            motif_alpha=0.0,
            selection_precision=None,
            compile_selection_step=False,
            selection_roll_threshold=0.5,
        )
        assert (
            rp is not None
            and rp.shape == (6, 4)
            and bool(np.all(np.isfinite(rp)))
            and bool(np.all((rp >= 0.0) & (rp <= 1.0)))
        )
        # Disabled (>1.0) and NaN thresholds return None without running roll_head.
        for dis_thr in (1.5, float("nan")):
            assert (
                best_of_n_bridge._predict_optional_roll_probs(
                    raw_onsets=unsorted_onsets,
                    times_sec=sub_times,
                    codes=sub_codes,
                    difficulty="Challenge",
                    meter=10,
                    target_density=2.0,
                    audio_path="",
                    bpm=120,
                    beat_grid=grid,
                    preloaded=pre_obj,
                    raw_hold_start_probs=None,
                    hold_end_probs=None,
                    jump_probs=None,
                    slot_probs=None,
                    selection_s1_slot_prob_gate=0.0,
                    selection_s1_slot_prob_gate_width=0.15,
                    motif_alpha=0.0,
                    selection_precision=None,
                    compile_selection_step=False,
                    selection_roll_threshold=dis_thr,
                )
                is None
            )

    # Invalid selection_best_of_n raises ValueError across pipeline, pipeline_pack, and bridge.
    for bad_n in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="selection_best_of_n"):
            generator.generate_output_data(
                audio_path="",
                onset_model=_FakeOnset(),
                arrow_model=wrap,
                selection_best_of_n=bad_n,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="selection_best_of_n"):
            best_of_n_bridge.decode_best_of_n_notes_for_charts(
                [(onsets, "Challenge", 10, 2.0)],
                best_of_n=bad_n,  # type: ignore[arg-type]
                arrow_model=wrap,
                preloaded=pre_solo,
                audio_path="",
                bpm=120,
                beat_grid=grid,
                s1_hold_start_probs=None,
                s1_hold_end_probs=None,
                s1_jump_probs=None,
                s1_slot_probs=None,
                stage2a_posteriors=None,
                selection_greedy=False,
                selection_temperature=1.0,
                selection_top_p=0.95,
                selection_kind_preserving_top_p=True,
                selection_hold_bias=0.0,
                selection_rep_penalty=1.07,
                selection_rate_control=True,
                selection_crossover_penalty=0.0,
                selection_crossover_deadband=0.0,
                selection_doublestep_penalty=3.0,
                selection_s1_hold_prior_alpha=0.0,
                selection_s1_hold_prior_center=0.5,
                selection_s1_hold_prior_per_diff=False,
                selection_s1_hold_prior_jump_guard="none",
                s1_hold_end_alpha=0.0,
                s1_hold_end_center=0.85,
                selection_s1_jump_prior_alpha=0.0,
                selection_s1_jump_prior_center=0.25,
                selection_s1_slot_prob_gate=0.0,
                selection_s1_slot_prob_gate_width=0.15,
                selection_rate_control_bands="v4",
                selection_s1_hold_rate_control=0.0,
                selection_s1_hold_rc_gate=0.0,
                selection_note_kind_temperature=1.0,
                selection_precision=None,
                compile_selection_step=False,
                selection_hold_lookahead=0,
                selection_mbr_beam=4,
                selection_mbr_mode="mbr",
                selection_hold_lookahead_margin=0.0,
                selection_hold_lookahead_diverse_hold_states=False,
                beam_config=None,
                selection_motif_alpha=0.0,
                selection_roll_threshold=2.0,
                seed=42,
            )
    with pytest.raises(ValueError, match="selection_best_of_n"):
        pipeline_pack.generate_pack_output_data(
            audio_path="",
            resolved_title="T",
            meta=audio_metadata.AudioMetadata(),
            bpm=120,
            onset_model=_FakeOnset(),
            arrow_model=wrap,
            s1_mod=generator.stage1_inference,
            preload_fn=generator.preload_selection_audio_for_song,
            sample_preview_fn=generator.safe_estimate_sample_preview,
            difficulties=diffs,
            beat_tracker="auto",
            snap_beats=False,
            threshold=0.5,
            use_mert_cache=False,
            s1_bar_phase_tta=False,
            s1_blend_w=0.0,
            s1_hmm_a=0.0,
            hmm_params=None,
            s1_card_w=0.0,
            s1_clamp_band=0.0,
            s1_clamp_max_shift=0.8,
            s1_gap4_cap=0.0,
            quiet_rel_db=None,
            quiet_win=0.25,
            s1_riff_boost=0.0,
            s1_vocal_boost=0.0,
            selection_greedy=False,
            selection_temperature=1.0,
            selection_top_p=0.95,
            selection_kind_preserving_top_p=True,
            selection_hold_bias=0.0,
            selection_rep_penalty=1.07,
            selection_rate_control=True,
            selection_crossover_penalty=0.0,
            selection_crossover_deadband=0.0,
            selection_doublestep_penalty=3.0,
            selection_s1_hold_prior_alpha=0.0,
            selection_s1_hold_prior_center=0.5,
            selection_s1_hold_prior_per_diff=False,
            selection_s1_hold_prior_jump_guard="none",
            s1_hold_end_alpha=0.0,
            s1_hold_end_center=0.85,
            selection_s1_jump_prior_alpha=0.0,
            selection_s1_jump_prior_center=0.25,
            selection_s1_slot_prob_gate=0.0,
            selection_s1_slot_prob_gate_width=0.15,
            band_mode="v4",
            s1_rc_strength=0.0,
            s1_rc_gate=0.0,
            selection_note_kind_temperature=1.0,
            selection_precision=None,
            compile_selection_step=False,
            h_la=0,
            k_la=4,
            mode_la="mbr",
            margin_la=0.0,
            selection_hold_lookahead_diverse_hold_states=False,
            intro_holds=False,
            intro_notes=False,
            selection_motif_alpha=0.0,
            selection_roll_threshold=2.0,
            seed=42,
            selection_best_of_n=True,  # type: ignore[arg-type]
        )

    # Verify _subset_aligned_prob defensive branches, _predict_optional_roll_probs length mismatch,
    # and default stems48_44k=None / disallow_sibling_stems48=False forwarding.
    raw_sorted = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    ord_arr = np.array([0, 1, 2], dtype=np.int64)
    assert (
        best_of_n_bridge._subset_aligned_prob(
            None, sorted_raw=raw_sorted, order=ord_arr, target_times=raw_sorted
        )
        is None
    )
    assert (
        best_of_n_bridge._subset_aligned_prob(
            np.array([0.1, 0.2], dtype=np.float32),
            sorted_raw=raw_sorted,
            order=ord_arr,
            target_times=raw_sorted,
        )
        is None
    )
    exact_vals = best_of_n_bridge._subset_aligned_prob(
        np.array([0.1, 0.2, 0.3], dtype=np.float32),
        sorted_raw=raw_sorted,
        order=ord_arr,
        target_times=raw_sorted,
    )
    assert exact_vals is not None and exact_vals.size == 3
    assert (
        best_of_n_bridge._subset_aligned_prob(
            np.array([0.1, 0.2, 0.3], dtype=np.float32),
            sorted_raw=raw_sorted,
            order=ord_arr,
            target_times=np.array([0.0, 9.9], dtype=np.float64),
        )
        is None
    )
    assert (
        best_of_n_bridge._subset_aligned_prob(
            np.array([0.1, 0.2, 0.3], dtype=np.float32),
            sorted_raw=raw_sorted,
            order=ord_arr,
            target_times=np.array([0.25, 0.5], dtype=np.float64),
        )
        is None
    )
    for pre_obj in (pre_r_solo, pre_r_ens):
        assert (
            best_of_n_bridge._predict_optional_roll_probs(
                raw_onsets=unsorted_onsets,
                times_sec=sub_times,
                codes=sub_codes[:-1],
                difficulty="Challenge",
                meter=10,
                target_density=2.0,
                audio_path="",
                bpm=120,
                beat_grid=grid,
                preloaded=pre_obj,
                raw_hold_start_probs=None,
                hold_end_probs=None,
                jump_probs=None,
                slot_probs=None,
                selection_s1_slot_prob_gate=0.0,
                selection_s1_slot_prob_gate_width=0.15,
                motif_alpha=0.0,
                selection_precision=None,
                compile_selection_step=False,
                selection_roll_threshold=0.5,
            )
            is None
        )
    no_stems_rows = best_of_n_bridge.decode_best_of_n_notes_for_charts(
        [(onsets, "Challenge", 10, 2.0)],
        best_of_n=2,
        arrow_model=wrap,
        preloaded=pre_solo,
        audio_path="",
        bpm=120,
        beat_grid=grid,
        s1_hold_start_probs=[None],
        s1_hold_end_probs=[None],
        s1_jump_probs=[None],
        s1_slot_probs=[None],
        stage2a_posteriors=None,
        selection_greedy=False,
        selection_temperature=1.0,
        selection_top_p=0.95,
        selection_kind_preserving_top_p=True,
        selection_hold_bias=0.0,
        selection_rep_penalty=1.07,
        selection_rate_control=True,
        selection_crossover_penalty=0.0,
        selection_crossover_deadband=0.0,
        selection_doublestep_penalty=3.0,
        selection_s1_hold_prior_alpha=0.0,
        selection_s1_hold_prior_center=0.5,
        selection_s1_hold_prior_per_diff=False,
        selection_s1_hold_prior_jump_guard="none",
        s1_hold_end_alpha=0.0,
        s1_hold_end_center=0.85,
        selection_s1_jump_prior_alpha=0.0,
        selection_s1_jump_prior_center=0.25,
        selection_s1_slot_prob_gate=0.0,
        selection_s1_slot_prob_gate_width=0.15,
        selection_rate_control_bands="v4",
        selection_s1_hold_rate_control=0.0,
        selection_s1_hold_rc_gate=0.0,
        selection_note_kind_temperature=1.0,
        selection_precision=None,
        compile_selection_step=False,
        selection_hold_lookahead=0,
        selection_mbr_beam=4,
        selection_mbr_mode="mbr",
        selection_hold_lookahead_margin=0.0,
        selection_hold_lookahead_diverse_hold_states=False,
        beam_config=None,
        selection_motif_alpha=0.0,
        selection_roll_threshold=2.0,
        seed=42,
    )
    assert len(no_stems_rows) == 1


def test_best_of_n_bridge_xdg_musicality_cache_and_inductor_forwarding(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unmocked XDG musicality_audio disk cache persists .npz, respects use_mert_cache/outer scope, and forwards inductor."""
    from stepcovnet.e2e_eval import scoring

    xdg_dir = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))

    mdl, exp = _build_tiny_itgpt_model()
    wrap = arrow_models.SelectionArrowModelWrapper(model=mdl, experiment=exp)
    pre_solo = selection_audio.PreloadedSelectionAudio(
        sel_pair=(mdl, exp), sel_ens=None, song_audio=None, song_audio_map=None
    )
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 8.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0, 2.0, 4.0, 6.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    wav_path = tmp_path / "cache_test.wav"
    sr = 22050
    t_sig = np.arange(sr * 3, dtype=np.float32) / float(sr)
    pcm = (0.3 * np.sin(2.0 * np.pi * 440.0 * t_sig) * 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    onsets = np.arange(8, dtype=np.float64) * 0.25 + 0.5

    def _call_bridge(
        *, use_mert_cache: bool = True, compile_step_inductor: bool = False
    ) -> list[list[tuple[str, str]]]:
        return best_of_n_bridge.decode_best_of_n_notes_for_charts(
            [(onsets, "Challenge", 10, 2.0)],
            best_of_n=2,
            arrow_model=wrap,
            preloaded=pre_solo,
            audio_path=str(wav_path),
            bpm=120,
            beat_grid=grid,
            s1_hold_start_probs=[None],
            s1_hold_end_probs=[None],
            s1_jump_probs=[None],
            s1_slot_probs=[None],
            stage2a_posteriors=None,
            selection_greedy=False,
            selection_temperature=1.0,
            selection_top_p=0.95,
            selection_kind_preserving_top_p=True,
            selection_hold_bias=0.0,
            selection_rep_penalty=1.07,
            selection_rate_control=True,
            selection_crossover_penalty=0.0,
            selection_crossover_deadband=0.0,
            selection_doublestep_penalty=3.0,
            selection_s1_hold_prior_alpha=0.0,
            selection_s1_hold_prior_center=0.5,
            selection_s1_hold_prior_per_diff=False,
            selection_s1_hold_prior_jump_guard="none",
            s1_hold_end_alpha=0.0,
            s1_hold_end_center=0.85,
            selection_s1_jump_prior_alpha=0.0,
            selection_s1_jump_prior_center=0.25,
            selection_s1_slot_prob_gate=0.0,
            selection_s1_slot_prob_gate_width=0.15,
            selection_rate_control_bands="v4",
            selection_s1_hold_rate_control=0.0,
            selection_s1_hold_rc_gate=0.0,
            selection_note_kind_temperature=1.0,
            selection_precision=None,
            compile_selection_step=False,
            compile_step_inductor=compile_step_inductor,
            use_mert_cache=use_mert_cache,
            selection_hold_lookahead=0,
            selection_mbr_beam=4,
            selection_mbr_mode="mbr",
            selection_hold_lookahead_margin=0.0,
            selection_hold_lookahead_diverse_hold_states=False,
            beam_config=None,
            selection_motif_alpha=0.0,
            selection_roll_threshold=2.0,
            seed=42,
        )

    # use_mert_cache=False writes zero files under XDG cache.
    _call_bridge(use_mert_cache=False)
    cache_subdir = xdg_dir / "stepcovnet" / "musicality_audio"
    assert not list(cache_subdir.glob("*.npz"))

    # use_mert_cache=True persists .npz to XDG cache and forwards compile_step_inductor.
    with mock.patch.object(
        pack_decode,
        "decode_pack_arrows_for_onsets",
        wraps=pack_decode.decode_pack_arrows_for_onsets,
        autospec=True,
    ) as spy:
        rows1 = _call_bridge(use_mert_cache=True, compile_step_inductor=True)
    assert bool(spy.call_args.kwargs["compile_step_inductor"]) is True
    cached_files = list(cache_subdir.glob("*.npz"))
    assert len(cached_files) == 1

    # Second call hits disk cache cleanly without recomputing librosa STFT.
    import librosa

    with mock.patch.object(
        librosa,
        "stft",
        side_effect=AssertionError("expected disk cache hit"),
        autospec=True,
    ):
        rows2 = _call_bridge(use_mert_cache=True)
    assert rows1 == rows2

    # Active outer musicality_audio_cache_scope is reused rather than replaced.
    outer_dir = tmp_path / "outer_cache"
    with scoring.musicality_audio_cache_scope(cache_dir=outer_dir) as outer_map:
        _call_bridge(use_mert_cache=True)
        assert len(outer_map) == 1
        assert len(list((outer_dir / "musicality_audio").glob("*.npz"))) == 1


def test_bridge_preloads_and_forwards_learned_verifier_once(
    tmp_path: pathlib.Path,
) -> None:
    from stepcovnet.musicality import bt_verifier

    mdl, exp = _build_tiny_itgpt_model()
    wrap = arrow_models.SelectionArrowModelWrapper(model=mdl, experiment=exp)
    preloaded = selection_audio.PreloadedSelectionAudio(
        sel_pair=(mdl, exp), sel_ens=None, song_audio=None, song_audio_map=None
    )
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 6.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0, 2.0, 4.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    onsets = np.arange(6, dtype=np.float64) * 0.5 + 0.5
    ens = bt_verifier.BTVerifierEnsemble(n_members=2, hidden_dim=8, dropout=0.0)
    ckpt = tmp_path / "bt_bridge.pt"
    bt_verifier.save_bt_verifier(ens, ckpt)
    bt_verifier.clear_bt_verifier_cache()

    def _run(
        *,
        best_of_n: int = 2,
        selection_greedy: bool = False,
        selection_learned_verifier_blend: float = 0.5,
    ) -> list[list[tuple[str, str]]]:
        return best_of_n_bridge.decode_best_of_n_notes_for_charts(
            [(onsets, "challenge", 10, 2.0)],
            best_of_n=best_of_n,
            arrow_model=wrap,
            preloaded=preloaded,
            audio_path="",
            bpm=120,
            beat_grid=grid,
            s1_hold_start_probs=None,
            s1_hold_end_probs=None,
            s1_jump_probs=None,
            s1_slot_probs=None,
            stage2a_posteriors=None,
            selection_greedy=selection_greedy,
            selection_temperature=1.0,
            selection_top_p=0.95,
            selection_kind_preserving_top_p=True,
            selection_hold_bias=0.0,
            selection_rep_penalty=1.07,
            selection_rate_control=True,
            selection_crossover_penalty=0.0,
            selection_crossover_deadband=0.0,
            selection_doublestep_penalty=3.0,
            selection_s1_hold_prior_alpha=0.0,
            selection_s1_hold_prior_center=0.25,
            selection_s1_hold_prior_per_diff=False,
            selection_s1_hold_prior_jump_guard="none",
            s1_hold_end_alpha=0.0,
            s1_hold_end_center=0.85,
            selection_s1_jump_prior_alpha=0.0,
            selection_s1_jump_prior_center=0.25,
            selection_s1_slot_prob_gate=0.0,
            selection_s1_slot_prob_gate_width=0.15,
            selection_rate_control_bands="v4",
            selection_s1_hold_rate_control=0.0,
            selection_s1_hold_rc_gate=0.0,
            selection_note_kind_temperature=1.0,
            selection_precision=None,
            compile_selection_step=False,
            use_mert_cache=False,
            selection_hold_lookahead=0,
            selection_mbr_beam=4,
            selection_mbr_mode="mbr",
            selection_hold_lookahead_margin=0.0,
            selection_hold_lookahead_diverse_hold_states=False,
            beam_config=None,
            selection_motif_alpha=0.0,
            selection_roll_threshold=2.0,
            selection_learned_verifier_path=str(ckpt),
            selection_learned_verifier_mode="wco",
            selection_learned_verifier_blend=selection_learned_verifier_blend,
            seed=42,
        )

    with (
        mock.patch.object(
            bt_verifier,
            "load_bt_verifier",
            wraps=bt_verifier.load_bt_verifier,
            autospec=True,
        ) as spy_load,
        mock.patch.object(
            musicality_rerank,
            "decode_pack_with_best_of_n",
            wraps=musicality_rerank.decode_pack_with_best_of_n,
            autospec=True,
        ) as spy_rerank,
    ):
        # N=1, greedy=True, and blend=0.0 must NOT load BT verifier from disk.
        _run(best_of_n=1)
        _run(selection_greedy=True)
        _run(selection_learned_verifier_blend=0.0)
        assert spy_load.call_count == 0
        assert all(
            c.kwargs["learned_verifier"] is None for c in spy_rerank.call_args_list
        )
        spy_rerank.reset_mock()
        _run()
        _run()
        assert spy_load.call_count == 1
        assert spy_rerank.call_count == 2
        for call in spy_rerank.call_args_list:
            v_cfg = call.kwargs["verifier_config"]
            assert v_cfg.learned_verifier_mode == "wco"
            assert v_cfg.learned_verifier_blend == 0.5
            assert call.kwargs["learned_verifier"] is not None
    bt_verifier.clear_bt_verifier_cache()
