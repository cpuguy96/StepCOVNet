from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np
import pytest
import torch

from stepcovnet.beat_tracking import beat_grid
from stepcovnet.e2e_eval import (
    eval_cli_helpers,
    forensic_miner_io,
    s1_cpu_sweep_io,
    stage1_cache,
)
from stepcovnet.generator import presets as gen_presets
from stepcovnet.stage1 import inference as s1i
from stepcovnet.stage1.inference import decoding, ensemble, member_cache


class _ShiftAwareDummyStage1(torch.nn.Module):
    """Minimal real nn.Module whose beat-0..7 output depends on absolute tensor index."""

    def __init__(self, max_beats: int = 32) -> None:
        super().__init__()
        self.max_beats = int(max_beats)
        self.n_frames_per_beat = 2
        self.hold_event_head = True
        self.subslot_offset_head = True
        self.beat_cardinality_head = True
        self.beat_transition_head = True
        self.jump_event_head = True
        self.difficulty_source = "density"
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))
        self.seen_lengths: list[int] = []
        self.seen_difficulties: list[float] = []

    def forward_with_aux(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        audio = inputs["audio"]
        mask = inputs["beat_mask"]
        bsz, seq_len = int(audio.shape[0]), int(audio.shape[1])
        self.seen_lengths.extend(int(mask[b].sum().item()) for b in range(bsz))
        self.seen_difficulties.extend(
            float(inputs["difficulty"][b, 0].item()) for b in range(bsz)
        )
        # Emit high logit on non-zero beats ONLY when beat index >= 12
        # (reproducing left-edge suppression on beats 0..11).
        beat_energy = audio.abs().amax(dim=(2, 3))  # (B, T)
        t_idx = torch.arange(seq_len, device=audio.device)[None, :]
        active = (beat_energy > 0.0) & (t_idx >= 12)
        logits = torch.full((bsz, seq_len, 48), -6.0, device=audio.device)
        logits[:, :, 0] = torch.where(active, 4.0, -6.0)
        hs_logits = torch.full((bsz, seq_len, 48), -2.0, device=audio.device)
        hs_logits[:, :, 0] = torch.where(active, 3.0, -2.0)
        he_logits = torch.full((bsz, seq_len, 48), -2.0, device=audio.device)
        jump_logits = torch.where(active.unsqueeze(-1).expand(-1, -1, 48), 2.0, -2.0)
        aux = {
            "hold_start_logits": hs_logits,
            "hold_end_logits": he_logits,
            "subslot_offset": torch.zeros((bsz, seq_len, 48), device=audio.device),
            "beat_card_logits": torch.zeros((bsz, seq_len, 5), device=audio.device),
            "beat_transition_logits": torch.zeros((bsz, seq_len), device=audio.device),
            "jump_logits": jump_logits,
        }
        return logits, aux

    def forward_with_hold_probs(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, aux = self.forward_with_aux(inputs)
        return (
            logits,
            torch.sigmoid(aux["hold_start_logits"]),
            torch.sigmoid(aux["hold_end_logits"]),
        )

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        logits, _ = self.forward_with_aux(inputs)
        return logits


def test_validate_s1_intro_preroll_beats() -> None:
    assert decoding.validate_s1_intro_preroll_beats(0) == 0
    assert decoding.validate_s1_intro_preroll_beats(4) == 4
    assert decoding.validate_s1_intro_preroll_beats(16) == 16
    assert decoding.validate_s1_intro_preroll_beats(np.int64(24)) == 24
    assert (
        decoding.validate_s1_intro_preroll_beats(decoding.MAX_S1_INTRO_PREROLL_BEATS)
        == decoding.MAX_S1_INTRO_PREROLL_BEATS
    )
    for bad in (
        True,
        False,
        -4,
        1,
        3,
        10,
        decoding.MAX_S1_INTRO_PREROLL_BEATS + 4,
        16.0,
        "16",
    ):
        with pytest.raises(ValueError, match="s1_intro_preroll_beats"):
            decoding.validate_s1_intro_preroll_beats(bad)  # type: ignore[arg-type]


def test_pad_dummy_slots_left_preserves_density_and_edge_cases() -> None:
    slots = np.zeros((16, 48), dtype=np.float32)
    slots.reshape(-1)[:32] = 1.0  # exact target density 2.0 steps/beat
    # left_pad == 0 returns original
    assert decoding._pad_dummy_slots_left(slots, 0, preserve_density=True) is slots
    # preserve_density=False zero-pads
    zero_pad = decoding._pad_dummy_slots_left(slots, 16, preserve_density=False)
    assert zero_pad.shape == (32, 48)
    assert float(zero_pad.sum()) == 32.0
    # preserve_density=True rescales ones to keep sum/n_beats == 2.0
    dens_pad = decoding._pad_dummy_slots_left(slots, 16, preserve_density=True)
    assert dens_pad.shape == (32, 48)
    assert float(dens_pad.sum()) / 32.0 == pytest.approx(2.0, abs=1e-6)
    # All-zero dummy slots stay zero
    zeros = np.zeros((8, 48), dtype=np.float32)
    z_pad = decoding._pad_dummy_slots_left(zeros, 8, preserve_density=True)
    assert z_pad.shape == (16, 48) and float(z_pad.sum()) == 0.0
    # Empty dummy slots (orig_nb == 0)
    empty = np.zeros((0, 48), dtype=np.float32)
    e_pad = decoding._pad_dummy_slots_left(empty, 4, preserve_density=True)
    assert e_pad.shape == (4, 48) and float(e_pad.sum()) == 0.0


def test_predict_member_presets_preroll_lifts_intro_and_slices_aux() -> None:
    n_beats = 20
    model = _ShiftAwareDummyStage1(max_beats=20)
    mert = np.ones((n_beats, 2, 4), dtype=np.float32)
    stream = np.tile(np.array([[10.0, 140.0]], dtype=np.float32), (n_beats, 1))
    dummy_slots = np.zeros((n_beats, 48), dtype=np.float32)
    dummy_slots.reshape(-1)[:40] = 1.0  # 2.0 steps/beat
    specs = [("ch", 10, stream, dummy_slots)]

    # K=0: beats 0..11 suppressed
    probs0, hs0, he0, off0 = ensemble.predict_member_presets(
        model,
        song_key="s",
        preset_specs=specs,
        member_mert=mert,
        member_transient=None,
        max_beats=20,
        device=torch.device("cpu"),
        amp_dtype=None,
        out_hold_probs={},
        scale=0.1,
        s1_shift_tta=False,
        s1_bar_phase_tta=False,
        s1_intro_preroll_beats=0,
        blend_w=0.0,
        hmm_alpha=0.0,
        beat_hmm_params=None,
        use_pack_batch_for_module=True,
    )
    assert probs0[0].shape == (n_beats, 48)
    assert float(probs0[0][:12, 0].max()) < 0.1
    assert float(probs0[0][12:, 0].min()) > 0.9

    # K=16: shifts beat 0 to index 16 -> beats 0..19 all active, exact length & density preserved
    model.seen_lengths.clear()
    model.seen_difficulties.clear()
    out_aux: dict[str, list[np.ndarray]] = {}
    probs16, hs16, he16, off16 = ensemble.predict_member_presets(
        model,
        song_key="s",
        preset_specs=specs,
        member_mert=mert,
        member_transient=None,
        max_beats=20,
        device=torch.device("cpu"),
        amp_dtype=None,
        out_hold_probs={},
        scale=0.1,
        s1_shift_tta=False,
        s1_bar_phase_tta=False,
        s1_intro_preroll_beats=16,
        blend_w=0.0,
        hmm_alpha=0.0,
        beat_hmm_params=None,
        use_pack_batch_for_module=True,
        card_w=0.5,
        want_card_flag=True,
        want_trans_flag=True,
        want_jump_flag=True,
        out_hmm_aux=out_aux,
    )
    assert model.seen_lengths == [n_beats, n_beats + 16]
    assert model.seen_difficulties == pytest.approx([2.0, 2.0], abs=1e-5)
    assert probs16[0].shape == (n_beats, 48)
    assert float(probs16[0][:, 0].min()) > 0.9
    # Body (beats >= 16) is bit-exact with K=0 (zero body drift)
    np.testing.assert_array_equal(probs16[0][16:], probs0[0][16:])
    assert hs16 is not None and hs16[0].shape == (n_beats, 48)
    assert he16 is not None and he16[0].shape == (n_beats, 48)
    assert off16 is not None and off16[0].shape == (n_beats, 48)
    assert out_aux["beat_card_logits"][0].shape == (n_beats, 5)
    assert out_aux["beat_transition_probs"][0].shape == (n_beats,)
    assert out_aux["jump_probs"][0].shape == (n_beats, 48)
    assert float(out_aux["jump_probs"][0][0, 0]) > 0.85

    # Combined with s1_bar_phase_tta=True + s1_shift_tta=True also preserves shape
    probs_both, _, _, _ = ensemble.predict_member_presets(
        model,
        song_key="s",
        preset_specs=specs,
        member_mert=mert,
        member_transient=None,
        max_beats=20,
        device=torch.device("cpu"),
        amp_dtype=None,
        out_hold_probs=None,
        scale=0.0,
        s1_shift_tta=True,
        s1_bar_phase_tta=True,
        s1_intro_preroll_beats=12,
        blend_w=0.0,
        hmm_alpha=0.0,
        beat_hmm_params=None,
        use_pack_batch_for_module=True,
    )
    assert probs_both[0].shape == (n_beats, 48)
    assert float(probs_both[0][:, 0].min()) > 0.9


def test_predict_onsets_for_mert_forwards_preroll_end_to_end() -> None:
    n_beats = 20
    model = _ShiftAwareDummyStage1(max_beats=20)
    mert = np.ones((n_beats, 2, 4), dtype=np.float32)
    bt = np.arange(n_beats, dtype=np.float64) * 0.5
    grid = beat_grid.BeatGrid(
        beat_times=bt,
        downbeat_times=bt[::4],
        bpm=120.0,
        tracker=beat_grid.TRACKER_LIBROSA,
    )
    on0 = s1i.predict_itgpt_onsets_for_mert(
        "song",
        mert,
        grid,
        model,
        difficulty="Challenge",
        target_density=2.0,
        meter=10,
        threshold=0.5,
        max_beats=20,
        device=torch.device("cpu"),
        s1_intro_preroll_beats=0,
    )
    on16 = s1i.predict_itgpt_onsets_for_mert(
        "song",
        mert,
        grid,
        model,
        difficulty="Challenge",
        target_density=2.0,
        meter=10,
        threshold=0.5,
        max_beats=20,
        device=torch.device("cpu"),
        s1_intro_preroll_beats=16,
    )
    assert float(on0[0]) >= 6.0  # beat 12 -> 6.0s
    assert float(on16[0]) == pytest.approx(0.0, abs=1e-6)
    assert len(on16) == n_beats


def test_cache_fingerprints_and_preset_validation_for_intro_preroll(
    tmp_path: pathlib.Path,
) -> None:
    ckpt = tmp_path / "m.pt"
    ckpt.write_bytes(b"ckpt")
    bt = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    bpm = np.full((4,), 120.0, dtype=np.float32)
    kw: dict[str, Any] = {
        "checkpoint_path": ckpt,
        "audio_path": "a.ogg",
        "adj_beat_times_with_end": bt,
        "per_beat_bpm": bpm,
        "orig_n_beats": 4,
        "n_beats": 4,
        "preset_sig": [(10, 8)],
        "max_beats": 128,
        "amp_dtype": None,
        "s1_shift_tta": False,
        "s1_bar_phase_tta": False,
        "eff_blend_w": 0.0,
        "eff_hmm_alpha": 0.0,
        "eff_card_w": 0.0,
        "eff_hmm_params": None,
        "mert_layers": (4, 5),
        "mert_cache_suffix": ".mert.npy",
        "grid_tracker": "beat_this",
        "use_mert_cache": True,
    }
    k_default = member_cache.build_member_pack_cache_key(**kw)
    k_zero = member_cache.build_member_pack_cache_key(**kw, s1_intro_preroll_beats=0)
    k_16 = member_cache.build_member_pack_cache_key(**kw, s1_intro_preroll_beats=16)
    assert k_default == k_zero
    assert k_16 != k_zero

    # E2eStage1Cache & eval_cli_helpers & s1_cpu_sweep_io fingerprints
    assert stage1_cache.extend_onset_fingerprint("fp", s1_intro_preroll_beats=0) == "fp"
    assert (
        stage1_cache.extend_onset_fingerprint("fp", s1_intro_preroll_beats=16) != "fp"
    )
    fp0 = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=[str(ckpt)],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        s1_intro_preroll_beats=0,
    )
    fp16 = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=[str(ckpt)],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        s1_intro_preroll_beats=16,
    )
    assert fp16 != fp0
    raw0 = s1_cpu_sweep_io.compute_raw_s1_fingerprint(
        onset_paths=[str(ckpt)],
        onset_weights=None,
        beat_tracker="auto",
        snap_beats=True,
        mode="e2e",
        s1_intro_preroll_beats=0,
    )
    raw16 = s1_cpu_sweep_io.compute_raw_s1_fingerprint(
        onset_paths=[str(ckpt)],
        onset_weights=None,
        beat_tracker="auto",
        snap_beats=True,
        mode="e2e",
        s1_intro_preroll_beats=16,
    )
    assert raw16 != raw0
    assert (
        forensic_miner_io._s1_decode_kwargs({"s1_intro_preroll_beats": 16})[
            "s1_intro_preroll_beats"
        ]
        == 16
    )

    # Preset JSON schema accepts valid multiple-of-4 and rejects non-multiple
    p_ok = tmp_path / "ok.json"
    p_ok.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "ok",
                "stage1": {
                    "models": [{"path": str(ckpt), "weight": 1.0}],
                    "extra_kwargs": {"s1_intro_preroll_beats": 16},
                },
                "stage2": {"models": [{"path": str(ckpt), "weight": 1.0}]},
            }
        ),
        encoding="utf-8",
    )
    loaded = gen_presets.load_preset(p_ok)
    assert loaded.stage1.extra_kwargs["s1_intro_preroll_beats"] == 16

    p_bad = tmp_path / "bad.json"
    p_bad.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "bad",
                "stage1": {
                    "models": [{"path": str(ckpt), "weight": 1.0}],
                    "extra_kwargs": {"s1_intro_preroll_beats": 7},
                },
                "stage2": {"models": [{"path": str(ckpt), "weight": 1.0}]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="s1_intro_preroll_beats"):
        gen_presets.load_preset(p_bad)


def test_s1_intro_threshold_validation_decoding_and_fingerprints(
    tmp_path: pathlib.Path,
) -> None:
    assert decoding.validate_s1_intro_threshold(None) is None
    assert decoding.validate_s1_intro_threshold(0.0) == 0.0
    assert decoding.validate_s1_intro_threshold(0.7) == pytest.approx(0.7)
    assert decoding.validate_s1_intro_threshold(1.0) == 1.0
    for bad in (True, False, -0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="s1_intro_threshold"):
            decoding.validate_s1_intro_threshold(bad)  # type: ignore[arg-type]

    # Decoding: beats 0..15 honor s1_intro_threshold (both stricter > thr and looser < thr),
    # while beats >= 16 stay on base threshold; min_time_sec shifts b0 past left-padding.
    n_beats = 24
    bt = np.arange(n_beats, dtype=np.float64) * 0.5
    grid = beat_grid.BeatGrid(
        beat_times=bt,
        downbeat_times=bt[::4],
        bpm=120.0,
        tracker=beat_grid.TRACKER_LIBROSA,
    )
    probs = np.zeros((n_beats, 48), dtype=np.float32)
    probs[2, 0] = (
        0.62  # real beat 0 when min_time_sec=1.0 -> filtered by 0.70, kept by 0.50
    )
    probs[4, 0] = 0.80  # kept by 0.70
    probs[6, 0] = 0.42  # kept only when s1_intro_threshold=0.40
    probs[20, 0] = 0.62  # beat >= 16: always kept by base threshold=0.50
    on_base = decoding.decode_probs_with_fallback(
        probs,
        grid,
        threshold=0.5,
        allowed_slots={0},
        min_time_sec=1.0,
        fallback_top_k=False,
        target_n_steps=4,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_intro_threshold=None,
    )
    np.testing.assert_allclose(on_base, np.array([1.0, 2.0, 10.0]))
    on_strict = decoding.decode_probs_with_fallback(
        probs,
        grid,
        threshold=0.5,
        allowed_slots={0},
        min_time_sec=1.0,
        fallback_top_k=False,
        target_n_steps=4,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_intro_threshold=0.70,
    )
    np.testing.assert_allclose(on_strict, np.array([2.0, 10.0]))
    on_loose = decoding.decode_probs_with_fallback(
        probs,
        grid,
        threshold=0.5,
        allowed_slots={0},
        min_time_sec=1.0,
        fallback_top_k=False,
        target_n_steps=4,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_intro_threshold=0.40,
    )
    np.testing.assert_allclose(on_loose, np.array([1.0, 2.0, 3.0, 10.0]))
    # min_time_sec past all beats (b1 <= b0) safely leaves decode_probs intact
    on_past = decoding.decode_probs_with_fallback(
        probs,
        grid,
        threshold=0.5,
        allowed_slots={0},
        min_time_sec=999.0,
        fallback_top_k=False,
        target_n_steps=4,
        subslot_offsets=None,
        subslot_offset_scale=0.0,
        s1_intro_threshold=0.70,
    )
    assert on_past.size == 0

    # Cache fingerprints & preset schema validation
    assert stage1_cache.extend_onset_fingerprint("fp", s1_intro_threshold=None) == "fp"
    assert stage1_cache.extend_onset_fingerprint("fp", s1_intro_threshold=0.7) != "fp"
    ckpt = tmp_path / "m.pt"
    ckpt.write_bytes(b"ckpt")
    fp_none = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=[str(ckpt)],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        s1_intro_threshold=None,
    )
    fp_07 = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=[str(ckpt)],
        onset_weights=None,
        threshold=0.5,
        beat_tracker="auto",
        snap_beats=True,
        s1_intro_threshold=0.7,
    )
    assert fp_07 != fp_none
    p_ok = tmp_path / "ok_thr.json"
    p_ok.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "ok_thr",
                "stage1": {
                    "models": [{"path": str(ckpt), "weight": 1.0}],
                    "extra_kwargs": {"s1_intro_threshold": 0.7},
                },
                "stage2": {"models": [{"path": str(ckpt), "weight": 1.0}]},
            }
        ),
        encoding="utf-8",
    )
    assert gen_presets.load_preset(p_ok).stage1.extra_kwargs[
        "s1_intro_threshold"
    ] == pytest.approx(0.7)
    p_bad = tmp_path / "bad_thr.json"
    p_bad.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "bad_thr",
                "stage1": {
                    "models": [{"path": str(ckpt), "weight": 1.0}],
                    "extra_kwargs": {"s1_intro_threshold": 1.5},
                },
                "stage2": {"models": [{"path": str(ckpt), "weight": 1.0}]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="s1_intro_threshold"):
        gen_presets.load_preset(p_bad)


def test_precomputed_base_skips_k0_pass_and_reuses_member_cache(
    tmp_path: pathlib.Path,
) -> None:
    """Cached K=0 member outputs are reused as base_probs when K>0 runs (1 pass, bit-exact)."""
    n_beats = 20
    bt = np.arange(n_beats, dtype=np.float64) * 0.5
    grid = beat_grid.BeatGrid(
        beat_times=bt,
        downbeat_times=bt[::4],
        bpm=120.0,
        tracker=beat_grid.TRACKER_LIBROSA,
    )
    mert = np.ones((n_beats, 2, 4), dtype=np.float32)
    stream = np.tile(np.array([[10.0, 140.0]], dtype=np.float32), (n_beats, 1))
    dummy_slots = np.zeros((n_beats, 48), dtype=np.float32)
    dummy_slots.reshape(-1)[:40] = 1.0
    specs = [("ch", 10, stream, dummy_slots)]

    # Direct predict_member_presets with precomputed_base skips K=0 pass and matches bit-for-bit
    m_direct = _ShiftAwareDummyStage1(max_beats=20)
    p0, hs0, he0, off0 = ensemble.predict_member_presets(
        m_direct,
        song_key="s",
        preset_specs=specs,
        member_mert=mert,
        member_transient=None,
        max_beats=20,
        device=torch.device("cpu"),
        amp_dtype=None,
        out_hold_probs={},
        scale=0.1,
        s1_shift_tta=False,
        s1_bar_phase_tta=False,
        s1_intro_preroll_beats=0,
        blend_w=0.0,
        hmm_alpha=0.0,
        beat_hmm_params=None,
        use_pack_batch_for_module=True,
    )
    m_direct.seen_lengths.clear()
    p_full, hs_full, he_full, off_full = ensemble.predict_member_presets(
        m_direct,
        song_key="s",
        preset_specs=specs,
        member_mert=mert,
        member_transient=None,
        max_beats=20,
        device=torch.device("cpu"),
        amp_dtype=None,
        out_hold_probs={},
        scale=0.1,
        s1_shift_tta=False,
        s1_bar_phase_tta=False,
        s1_intro_preroll_beats=16,
        blend_w=0.0,
        hmm_alpha=0.0,
        beat_hmm_params=None,
        use_pack_batch_for_module=True,
    )
    assert m_direct.seen_lengths == [n_beats, n_beats + 16]
    m_direct.seen_lengths.clear()
    p_fast, hs_fast, he_fast, off_fast = ensemble.predict_member_presets(
        m_direct,
        song_key="s",
        preset_specs=specs,
        member_mert=mert,
        member_transient=None,
        max_beats=20,
        device=torch.device("cpu"),
        amp_dtype=None,
        out_hold_probs={},
        scale=0.1,
        s1_shift_tta=False,
        s1_bar_phase_tta=False,
        s1_intro_preroll_beats=16,
        blend_w=0.0,
        hmm_alpha=0.0,
        beat_hmm_params=None,
        use_pack_batch_for_module=True,
        precomputed_base=(p0, hs0, he0, off0),
    )
    assert m_direct.seen_lengths == [n_beats + 16]
    np.testing.assert_array_equal(p_fast[0], p_full[0])
    assert hs_fast is not None and hs_full is not None
    np.testing.assert_array_equal(hs_fast[0], hs_full[0])
    assert he_fast is not None and he_full is not None
    np.testing.assert_array_equal(he_fast[0], he_full[0])
    assert off_fast is not None and off_full is not None
    np.testing.assert_array_equal(off_fast[0], off_full[0])

    # End-to-end predict_itgpt_pack_from_audio with active member_cache (single + ensemble)
    audio_file = tmp_path / "song.ogg"
    audio_file.write_bytes(b"fake-audio")
    ckpt_a = tmp_path / "a.pt"
    ckpt_b = tmp_path / "b.pt"
    ckpt_a.write_bytes(b"a")
    ckpt_b.write_bytes(b"b")
    diff_pack = (
        s1i.DifficultyPreset(
            name="Challenge",
            meter=10,
            target_density=2.0,
            allowed_slots=s1i.SLOTS_16TH_24TH,
        ),
    )

    def _stub_ssl(
        *_args: Any, **_kwargs: Any
    ) -> tuple[np.ndarray, dict[int, np.ndarray], dict[tuple[str, int], np.ndarray]]:
        return mert, {2: mert}, {}

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(s1i, "prepare_beat_ssl_for_onset_model", _stub_ssl)
        mp.setattr(s1i, "extract_optional_spectral48", lambda *_a, **_kw: None)
        mp.setattr(s1i, "extract_optional_stems48", lambda *_a, **_kw: None)
        mp.setattr(s1i, "extract_optional_struct_bar", lambda *_a, **_kw: None)
        mp.setattr(s1i, "extract_optional_beat_this_act", lambda *_a, **_kw: None)

        # Single model: populate K=0 cache, then run K=16 -> only 1 pass (n_beats+16)!
        m_single = _ShiftAwareDummyStage1(max_beats=20)
        m_single.checkpoint_path = str(ckpt_a)
        cache_single = tmp_path / "cache_single"
        with member_cache.member_cache_scope(cache_single):
            s1i.predict_itgpt_pack_from_audio(
                str(audio_file),
                m_single,
                beat_grid=grid,
                difficulties=diff_pack,
                max_beats=20,
                device="cpu",
                filter_silence=False,
                out_hold_probs={},
                out_jump_probs={},
                s1_intro_preroll_beats=0,
            )
            m_single.seen_lengths.clear()
            pack_single, _ = s1i.predict_itgpt_pack_from_audio(
                str(audio_file),
                m_single,
                beat_grid=grid,
                difficulties=diff_pack,
                max_beats=20,
                device="cpu",
                filter_silence=False,
                out_hold_probs={},
                out_jump_probs={},
                s1_intro_preroll_beats=16,
            )
        assert m_single.seen_lengths == [n_beats + 16]
        assert float(pack_single["Challenge"][0]) == pytest.approx(0.0, abs=1e-6)

        # Ensemble: populate K=0 cache, then run K=16 -> each member runs ONLY 1 pass!
        m1 = _ShiftAwareDummyStage1(max_beats=20)
        m2 = _ShiftAwareDummyStage1(max_beats=20)
        m1.checkpoint_path = str(ckpt_a)
        m2.checkpoint_path = str(ckpt_b)
        ens = s1i.OnsetEnsembleModelWrapper(
            models=(m1, m2),
            weights=(0.6, 0.4),
            hold_weights=(0.5, 0.5),
            jump_weights=(0.5, 0.5),
            checkpoint_paths=(str(ckpt_a), str(ckpt_b)),
        )
        cache_ens = tmp_path / "cache_ens"
        with member_cache.member_cache_scope(cache_ens):
            s1i.predict_itgpt_pack_from_audio(
                str(audio_file),
                ens,
                beat_grid=grid,
                difficulties=diff_pack,
                max_beats=20,
                device="cpu",
                filter_silence=False,
                out_hold_probs={},
                out_jump_probs={},
                s1_intro_preroll_beats=0,
            )
            m1.seen_lengths.clear()
            m2.seen_lengths.clear()
            pack_ens, _ = s1i.predict_itgpt_pack_from_audio(
                str(audio_file),
                ens,
                beat_grid=grid,
                difficulties=diff_pack,
                max_beats=20,
                device="cpu",
                filter_silence=False,
                out_hold_probs={},
                out_jump_probs={},
                s1_intro_preroll_beats=16,
            )
        assert m1.seen_lengths == [n_beats + 16]
        assert m2.seen_lengths == [n_beats + 16]
        assert float(pack_ens["Challenge"][0]) == pytest.approx(0.0, abs=1e-6)
    finally:
        mp.undo()
