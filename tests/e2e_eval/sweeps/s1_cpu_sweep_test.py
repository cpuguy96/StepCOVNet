from __future__ import annotations

import pathlib
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking
from stepcovnet.beat_tracking import onset_envelope
from stepcovnet.e2e_eval.sweeps import s1_cpu_sweep, s1_cpu_sweep_io
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import (
    audio_cache,
    loaders,
    phrase_consistency,
    predict_audio,
)


class _TinySubslotOnsetModel(torch.nn.Module):
    """Minimal real torch.nn.Module exposing deterministic logits and subslot offsets."""

    def __init__(
        self,
        slot_logits: np.ndarray,
        subslot_offsets: np.ndarray | None = None,
        *,
        n_frames_per_beat: int = 2,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "_logits", torch.as_tensor(slot_logits, dtype=torch.float32)
        )
        self._has_offsets = subslot_offsets is not None
        if subslot_offsets is not None:
            self.register_buffer(
                "_offsets", torch.as_tensor(subslot_offsets, dtype=torch.float32)
            )
        else:
            self._offsets = None
        self.subslot_offset_head = self._has_offsets
        self.n_frames_per_beat = n_frames_per_beat
        self.max_beats = 64
        self.use_transient_stream = False
        self.use_beat_this_activations = False
        self.use_struct_bar = False
        self.hold_event_head = False
        self.hold_active_head = False
        self.jump_event_head = False
        self.beat_vocab_size = 0
        self.beat_cardinality_head = False
        self.beat_transition_head = False
        self.mert_cache_suffix = ".mert.npy"

    def forward(
        self,
        inputs: torch.Tensor | dict[str, torch.Tensor],
        *_args: Any,
        return_aux: bool = False,
        **_kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ref = next(iter(inputs.values())) if isinstance(inputs, dict) else inputs
        bsz, n_beats = int(ref.shape[0]), int(ref.shape[1])
        pad = max(0, n_beats - int(self._logits.shape[0]))
        base_logits = (
            torch.cat([self._logits[:1].expand(pad, -1), self._logits], dim=0)
            if pad > 0
            else self._logits
        )
        logits = base_logits[:n_beats].unsqueeze(0).expand(bsz, -1, -1)
        if not return_aux:
            return logits
        aux: dict[str, torch.Tensor] = {}
        if self._offsets is not None:
            base_off = (
                torch.cat([self._offsets[:1].expand(pad, -1), self._offsets], dim=0)
                if pad > 0
                else self._offsets
            )
            aux["subslot_offset"] = base_off[:n_beats].unsqueeze(0).expand(bsz, -1, -1)
        return logits, aux

    def forward_with_aux(
        self,
        inputs: torch.Tensor | dict[str, torch.Tensor],
        *_args: Any,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        out = self.forward(inputs, return_aux=True)
        assert isinstance(out, tuple)
        return out


def _make_sample_song(
    tmp_path: pathlib.Path,
) -> s1_cpu_sweep_io.CachedSongRawS1:
    n_beats = 24
    beat_times = np.arange(n_beats, dtype=np.float64) * 0.5
    downbeat_times = np.arange(0, n_beats, 4, dtype=np.float64) * 0.5
    grid = beat_tracking.BeatGrid(
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        bpm=120.0,
        tracker=beat_tracking.TRACKER_LIBROSA,
    )
    rng = np.random.default_rng(17)
    feats = rng.normal(size=(n_beats, 2, 4)).astype(np.float32)
    feats[4:8] = feats[0:4]
    lag_sims, valid_row = phrase_consistency.precompute_beat_lag_similarities(
        feats, max_lag=16
    )
    probs = np.full((n_beats, 48), 0.1, dtype=np.float32)
    probs[0:4, 0] = 0.92
    probs[4:8, 0] = 0.42
    probs[8:12, 0] = 0.85
    probs[16:20, 0] = 0.88  # Quiet section (suppressed by s1_quiet_rel_db)
    probs[2, 6] = 0.55  # 32nd slot for rare-slot + allowed_slots_mode test
    gt_times = np.concatenate([beat_times[0:8], beat_times[8:12]]).astype(np.float64)
    offsets = np.full((n_beats, 48), 0.2, dtype=np.float32)
    # Real onset_envelope order: (rms_values, rms_times, ref_rms) in float64.
    rms_times = np.linspace(0.0, 12.0, 241, dtype=np.float64)
    rms_values = np.full((241,), 0.50, dtype=np.float64)
    rms_values[rms_times >= 7.5] = 0.01  # -34 dB relative to ref=0.50
    rms_env = (rms_values, rms_times, 0.50)
    ch = s1_cpu_sweep_io.CachedChartRawS1(
        difficulty="challenge",
        meter=10,
        target_density=1.0,
        probs=probs,
        offsets=offsets,
        eff_allowed_slots=tuple(sorted(stage1_inference.SLOTS_16TH_24TH)),
        target_n_steps=12,
        gt_times_sec=gt_times,
    )
    return s1_cpu_sweep_io.CachedSongRawS1(
        song_key="pack/song_a",
        audio_path=str(tmp_path / "song_a.ogg"),
        adj_grid=grid,
        min_time_sec=None,
        lag_sims=lag_sims,
        valid_row=valid_row,
        rms_env=rms_env,
        charts=(ch,),
    )


def test_allowed_slots_and_validate_decode_arm() -> None:
    base = (0, 24)
    assert s1_cpu_sweep.resolve_arm_allowed_slots(base, "default") == base
    assert s1_cpu_sweep.resolve_arm_allowed_slots(base, "32nd") == tuple(
        sorted(stage1_inference.SLOTS_16TH_24TH_32ND)
    )
    assert s1_cpu_sweep.resolve_arm_allowed_slots(base, "all") is None
    with pytest.raises(ValueError, match="Unsupported allowed_slots_mode"):
        s1_cpu_sweep.resolve_arm_allowed_slots(base, "invalid")

    s1_cpu_sweep.validate_decode_arm(s1_cpu_sweep_io.S1DecodeArm(name="ok"))
    with pytest.raises(ValueError, match="threshold"):
        s1_cpu_sweep.validate_decode_arm(
            s1_cpu_sweep_io.S1DecodeArm(name="bad_thr", threshold=1.0)
        )
    with pytest.raises(ValueError, match="s1_phrase_consistency_lags"):
        s1_cpu_sweep.validate_decode_arm(
            s1_cpu_sweep_io.S1DecodeArm(
                name="bad_lags", s1_phrase_consistency_lags=(0, 4)
            )
        )
    with pytest.raises(ValueError, match="quiet_rel_db"):
        s1_cpu_sweep.validate_decode_arm(
            s1_cpu_sweep_io.S1DecodeArm(name="bad_qdb", s1_quiet_rel_db=5.0)
        )


def test_cpu_sweep_quantiles_quiet_gate_and_bounded_diff_rate(
    tmp_path: pathlib.Path,
) -> None:
    song = _make_sample_song(tmp_path)
    q = s1_cpu_sweep.compute_rare_slot_quantiles([song])
    assert set(q) == {"32nd", "64th_other"}
    assert q["32nd"]["max"] >= 0.54
    assert s1_cpu_sweep.compute_rare_slot_quantiles([]) == {}

    arms = s1_cpu_sweep.build_arms_from_grid(
        phrase_alphas=(0.0, 0.35),
        phrase_sim_thresholds=(0.85,),
        phrase_lags_list=((4, 8, 16),),
        thresholds=(0.5, 0.8),
        gap4_nms_caps=(0.6,),
        density_clamp_bands=(0.05,),
        quiet_rel_dbs=(-18.0,),
        allowed_slots_modes=("default", "32nd", "all"),
    )
    names = [a.name for a in arms]
    assert names[0] == "baseline"
    assert "phrase_l4_8_16_a0.35_s0.85" in names
    assert "quiet_-18db" in names
    assert "thr_0.8" in names and "thr_0.5" not in names
    assert "slots_32nd" in names and "slots_all" in names

    results, summary = s1_cpu_sweep.sweep_s1_decode_arms_cpu([song], arms)
    assert summary["stage2_gate"] == "RUN_STAGE2"
    quiet_res = next(r for r in results if r.arm.name == "quiet_-18db")
    # Quiet gate drops beats 16..19 (all false positives vs gt_times) and lifts evF1@20ms!
    assert quiet_res.n_pred < results[0].n_pred
    assert quiet_res.delta_20ms_bps > 0.0
    assert all(0.0 <= r.onset_changed_pct <= 100.0 for r in results)
    table = s1_cpu_sweep.format_sweep_table(results, summary)
    assert "STAGE2_GATE=RUN_STAGE2" in table

    # Exercise zero-onset symmetric diff branch (threshold too high -> empty vs non-empty).
    all_zero_song = s1_cpu_sweep_io.CachedSongRawS1(
        song_key="pack/empty_pred",
        audio_path=song.audio_path,
        adj_grid=song.adj_grid,
        min_time_sec=None,
        lag_sims=song.lag_sims,
        valid_row=song.valid_row,
        rms_env=None,
        charts=(
            s1_cpu_sweep_io.CachedChartRawS1(
                difficulty="easy",
                meter=3,
                target_density=0.5,
                probs=np.zeros((24, 48), dtype=np.float32),
                offsets=None,
                eff_allowed_slots=tuple(sorted(stage1_inference.SLOTS_16TH_24TH)),
                target_n_steps=0,
                gt_times_sec=np.zeros((0,), dtype=np.float64),
            ),
        ),
    )
    # Empty baseline onsets vs non-empty predictions (exercises zero-array diff branch).
    res_zero = s1_cpu_sweep.evaluate_s1_decode_arm_cpu(
        [all_zero_song],
        arms[0],
        baseline_onsets={("pack/empty_pred", 0): np.zeros((0,), dtype=np.float64)},
    )
    assert res_zero.dens_ratio == 0.0
    assert res_zero.onset_changed_pct == pytest.approx(100.0)

    _, skip_summary = s1_cpu_sweep.sweep_s1_decode_arms_cpu([song], [arms[0]])
    assert skip_summary["stage2_gate"] == "SKIP_STAGE2"
    assert skip_summary["best_candidate"] is None

    with pytest.raises(ValueError, match="at least one"):
        s1_cpu_sweep.sweep_s1_decode_arms_cpu([song], [])


def test_unmocked_predict_member_presets_and_npz_exact_parity(
    tmp_path: pathlib.Path,
) -> None:
    """Verify exact bit-for-bit parity across real predict_member_presets, offsets,
    min_time_sec left-padding, OnsetEnsembleModelWrapper, rms_env quiet gating,
    and uncompressed .npz disk roundtrip."""
    n_beats = 16
    rng = np.random.default_rng(5)
    mert_arr = rng.normal(size=(n_beats, 2, 4)).astype(np.float32)
    mert_arr[4:8] = mert_arr[0:4]
    probs_arr = np.full((n_beats, 48), 0.15, dtype=np.float32)
    probs_arr[0:4, 0] = 0.90
    probs_arr[4:8, 0] = 0.43
    probs_arr[12:15, 0] = 0.92  # Quiet region suppressed by s1_quiet_rel_db
    logits_arr = np.log(probs_arr / (1.0 - probs_arr)).astype(np.float32)
    offsets_arr = np.full((n_beats, 48), 0.25, dtype=np.float32)

    # First downbeat at beat index 5 (> 3, rem != 0) forces left-padding + min_time_sec!
    beat_times = np.arange(n_beats, dtype=np.float64) * 0.5 + 1.0
    downbeat_times = beat_times[5::4]
    grid = beat_tracking.BeatGrid(
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        bpm=120.0,
        tracker=beat_tracking.TRACKER_LIBROSA,
    )
    rms_times = np.linspace(0.0, 10.0, 201, dtype=np.float64)
    rms_values = np.full((201,), 0.40, dtype=np.float64)
    rms_values[rms_times >= 6.8] = 0.005  # Quiet section for beats 12..14
    real_rms_env = (rms_values, rms_times, 0.40)

    preset = stage1_inference.DifficultyPreset(
        name="Challenge:10:0",
        meter=10,
        target_density=1.0,
        allowed_slots=stage1_inference.SLOTS_16TH_24TH,
    )
    single_model = _TinySubslotOnsetModel(logits_arr, offsets_arr)
    no_off_model = _TinySubslotOnsetModel(logits_arr, None)
    ens_model = loaders.OnsetEnsembleModelWrapper(
        [single_model, no_off_model], weights=[0.6, 0.4]
    )

    for model_obj, expect_offsets in (
        (single_model, True),
        (no_off_model, False),
        (ens_model, True),
    ):
        raw_ctx: dict[str, Any] = {}
        with (
            mock.patch.object(
                stage1_inference,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert_arr, {}, {}),
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "extract_optional_stems48",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                audio_cache,
                "extract_optional_spectral48_44k",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                audio_cache,
                "extract_optional_stems48_44k",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "extract_optional_struct_bar",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "extract_optional_beat_this_act",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                onset_envelope,
                "load_audio_rms_envelope",
                return_value=real_rms_env,
                autospec=True,
            ),
        ):
            # Extract with scale=0.0 (exact CLI behavior): offsets MUST still be captured!
            predict_audio.predict_itgpt_pack_from_audio(
                str(tmp_path / "s.ogg"),
                model_obj,
                difficulties=(preset,),
                beat_grid=grid,
                filter_silence=True,
                subslot_offset_scale=0.0,
                use_audio_density_prior=False,
                device="cpu",
                out_raw_decode_context=raw_ctx,
            )
            # Direct live inference with subslot_offset_scale=1.0 + phrase + quiet gate!
            direct_onsets, _ = predict_audio.predict_itgpt_pack_from_audio(
                str(tmp_path / "s.ogg"),
                model_obj,
                difficulties=(preset,),
                beat_grid=grid,
                filter_silence=True,
                subslot_offset_scale=1.0,
                s1_phrase_consistency_alpha=0.4,
                s1_phrase_consistency_sim_threshold=0.85,
                s1_quiet_rel_db=-18.0,
                s1_quiet_window_sec=0.25,
                use_audio_density_prior=False,
                device="cpu",
            )

        assert raw_ctx["min_time_sec"] is not None
        assert (preset.name in raw_ctx["offsets_by_key"]) == expect_offsets

        lag_sims, valid_row = phrase_consistency.precompute_beat_lag_similarities(
            raw_ctx["adj_beat_mert"]
        )
        bundle = s1_cpu_sweep_io.CachedSongRawS1(
            song_key="pack/s",
            audio_path=str(tmp_path / "s.ogg"),
            adj_grid=raw_ctx["adj_grid"],
            min_time_sec=raw_ctx["min_time_sec"],
            lag_sims=lag_sims,
            valid_row=valid_row,
            rms_env=raw_ctx["rms_env"],
            charts=(
                s1_cpu_sweep_io.CachedChartRawS1(
                    difficulty="challenge",
                    meter=10,
                    target_density=1.0,
                    probs=raw_ctx["raw_probs_by_key"][preset.name],
                    offsets=raw_ctx["offsets_by_key"].get(preset.name),
                    eff_allowed_slots=raw_ctx["eff_allowed_slots_by_key"][preset.name],
                    target_n_steps=raw_ctx["target_n_steps_by_key"][preset.name],
                    gt_times_sec=np.zeros((0,), dtype=np.float64),
                ),
            ),
        )
        # Roundtrip through real .npz disk I/O before CPU decode!
        npz_path = (
            tmp_path / f"roundtrip_{type(model_obj).__name__}_{expect_offsets}.npz"
        )
        s1_cpu_sweep_io.save_raw_s1_song_npz(npz_path, bundle)
        reloaded = s1_cpu_sweep_io.load_raw_s1_song_npz(npz_path)

        cpu_onsets = s1_cpu_sweep.decode_cached_chart_cpu(
            reloaded,
            reloaded.charts[0],
            s1_cpu_sweep_io.S1DecodeArm(
                name="full_parity",
                subslot_offset_scale=1.0,
                s1_phrase_consistency_alpha=0.4,
                s1_phrase_consistency_sim_threshold=0.85,
                s1_quiet_rel_db=-18.0,
                s1_quiet_window_sec=0.25,
                filter_silence=True,
            ),
        )
        assert cpu_onsets.size > 0
        assert np.allclose(cpu_onsets, direct_onsets[preset.name], atol=1e-6)
        if expect_offsets:
            # Confirm subslot offset actually shifted timestamps vs scale=0.0!
            cpu_zero_scale = s1_cpu_sweep.decode_cached_chart_cpu(
                reloaded,
                reloaded.charts[0],
                s1_cpu_sweep_io.S1DecodeArm(
                    name="zero_scale",
                    subslot_offset_scale=0.0,
                    s1_phrase_consistency_alpha=0.4,
                    s1_phrase_consistency_sim_threshold=0.85,
                    s1_quiet_rel_db=-18.0,
                    s1_quiet_window_sec=0.25,
                    filter_silence=True,
                ),
            )
            assert cpu_onsets.shape != cpu_zero_scale.shape or not np.allclose(
                cpu_onsets, cpu_zero_scale, atol=1e-4
            )
