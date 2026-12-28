from __future__ import annotations

import math
import random
from typing import Any

import pytest
import torch

from stepcovnet.stage1 import config, losses
from stepcovnet.stage1.trainers import drumless_aug, loss_step, step_exec


def _make_transient(
    batch_size: int,
    n_beats: int,
    n_frames: int,
    dim: int,
    *,
    rms_val: float = 0.5,
    drum_ratio: float = 0.5,
    fill_val: float = 0.25,
) -> torch.Tensor:
    tr = torch.full((batch_size, n_beats, n_frames, dim), fill_val, dtype=torch.float32)
    if dim in (84, 88):
        tr[:, :, :, 44] = rms_val
        tr[:, :, :, 53] = drum_ratio
    elif dim == 56:
        tr[:, :, :, 28] = rms_val
        tr[:, :, :, 37] = drum_ratio
    return tr


class TestComputeDrumlessBeatWeights:
    """Unit tests for ``compute_drumless_beat_weights``."""

    @pytest.mark.parametrize("dim", [56, 84, 88])
    def test_upweights_only_valid_audible_drumless_beats(self, dim: int) -> None:
        tr = _make_transient(2, 6, 48, dim, rms_val=0.4, drum_ratio=0.5)
        rms_ch = 28 if dim == 56 else 44
        dr_ch = 37 if dim == 56 else 53
        # Beat 0: loud drumless -> upweighted
        tr[0, 0, :, dr_ch] = 0.05
        # Beat 1: loud drum-heavy -> 1.0
        tr[0, 1, :, dr_ch] = 0.35
        # Beat 2: silent drumless -> 1.0 (below -18 dB threshold)
        tr[0, 2, :, rms_ch] = 0.01
        tr[0, 2, :, dr_ch] = 0.0
        # Beat 3: loud drumless, padded -> 1.0
        tr[0, 3, :, dr_ch] = 0.02
        # Row 1 beat 4: exact binary boundary drum_ratio == 0.25 -> 1.0 (strict <)
        tr[1, 4, :, dr_ch] = 0.25
        # Row 1 beat 5: loud drumless valid -> upweighted
        tr[1, 5, :, dr_ch] = 0.24

        mask = torch.tensor(
            [[1.0, 1.0, 1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]]
        )
        out = drumless_aug.compute_drumless_beat_weights(
            {"transient": tr},
            mask,
            weight=2.25,
            max_drum_ratio=0.25,
            rel_db=-18.0,
        )
        assert out is not None
        assert out.dtype == torch.float32
        expected = torch.tensor(
            [[2.25, 1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0, 2.25]]
        )
        assert torch.allclose(out, expected)

    def test_disabled_or_unsupported_returns_none(self) -> None:
        mask = torch.ones((2, 4))
        tr88 = _make_transient(2, 4, 48, 88, drum_ratio=0.05)
        assert (
            drumless_aug.compute_drumless_beat_weights(
                {"transient": tr88}, mask, weight=1.0
            )
            is None
        )
        assert drumless_aug.compute_drumless_beat_weights({}, mask, weight=2.0) is None
        # Non-stems transient (32 / 48) and wrong ndim safely return None.
        assert (
            drumless_aug.compute_drumless_beat_weights(
                {"transient": torch.ones((2, 4, 48, 48))}, mask, weight=2.0
            )
            is None
        )
        assert (
            drumless_aug.compute_drumless_beat_weights(
                {"transient": torch.ones((2, 4, 88))}, mask, weight=2.0
            )
            is None
        )
        # Empty batch / zero beats.
        assert (
            drumless_aug.compute_drumless_beat_weights(
                {"transient": torch.zeros((0, 4, 48, 88))},
                torch.zeros((0, 4)),
                weight=2.0,
            )
            is None
        )
        assert (
            drumless_aug.compute_drumless_beat_weights(
                {"transient": torch.zeros((2, 0, 48, 88))},
                torch.zeros((2, 0)),
                weight=2.0,
            )
            is None
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"weight": 0.9},
            {"weight": math.nan},
            {"max_drum_ratio": 0.0},
            {"max_drum_ratio": 1.1},
            {"max_drum_ratio": math.inf},
            {"rel_db": 1.0},
            {"rel_db": -math.inf},
        ],
    )
    def test_invalid_arguments_raise(self, kwargs: dict[str, Any]) -> None:
        mask = torch.ones((1, 4))
        with pytest.raises(ValueError):
            drumless_aug.compute_drumless_beat_weights({}, mask, **kwargs)


class TestApplyStemsDrumDropoutAug:
    """Unit tests for ``apply_stems_drum_dropout_aug``."""

    @pytest.mark.parametrize("dim", [56, 84, 88])
    def test_zeros_only_drum_channels_and_preserves_other_stems_and_caller(
        self, dim: int
    ) -> None:
        tr = _make_transient(2, 24, 48, dim, rms_val=0.6, drum_ratio=0.4, fill_val=0.7)
        tr_orig = tr.clone()
        mask = torch.ones((2, 24))
        mask[1, 20:] = 0.0
        gen = torch.Generator().manual_seed(123)
        out = drumless_aug.apply_stems_drum_dropout_aug(
            {"audio": torch.ones((2, 24, 48, 4)), "transient": tr},
            mask,
            prob=1.0,
            training=True,
            min_span_beats=4,
            max_span_beats=8,
            generator=gen,
        )
        # Caller tensor is never mutated in place.
        assert torch.equal(tr, tr_orig)
        tr_new = out["transient"]
        assert torch.equal(out["audio"], torch.ones((2, 24, 48, 4)))

        drum_cols = (
            set(range(32, 38)) if dim == 56 else set(range(48, 54)) | set(range(72, 84))
        )
        keep_cols = sorted(set(range(dim)) - drum_cols)
        # Every non-drum channel (spectral48, bass, other, vocals, accomp_hpss48) is untouched.
        assert torch.equal(tr_new[:, :, :, keep_cols], tr_orig[:, :, :, keep_cols])
        # Padded beats on row 1 remain untouched.
        assert torch.equal(tr_new[1, 20:], tr_orig[1, 20:])
        # At least one beat in each row had all drum channels zeroed.
        drum_cols_sorted = sorted(drum_cols)
        for b in range(2):
            zero_beats = (
                tr_new[b, :20, :, drum_cols_sorted].abs().amax(dim=(1, 2)) == 0.0
            )
            assert int(zero_beats.sum().item()) >= 4

    def test_covers_both_full_chart_and_contiguous_span_modes_and_zero_valid(
        self,
    ) -> None:
        tr = _make_transient(6, 24, 48, 88, fill_val=0.5)
        mask = torch.ones((6, 24))
        mask[0, :] = 0.0  # 0 valid beats -> skipped
        mask[1, 4:] = 0.0  # n_real <= min_span_beats -> full-chart branch
        gen = torch.Generator().manual_seed(7)
        out = drumless_aug.apply_stems_drum_dropout_aug(
            {"transient": tr},
            mask,
            prob=1.0,
            training=True,
            min_span_beats=8,
            max_span_beats=12,
            generator=gen,
        )
        tr_new = out["transient"]
        # Row 0 untouched (0 valid beats).
        assert torch.equal(tr_new[0], tr[0])
        # Row 1 beats 0..3 zeroed on drums, beats 4..23 untouched.
        assert float(tr_new[1, :4, :, 48:54].abs().max().item()) == 0.0
        assert float(tr_new[1, :4, :, 72:84].abs().max().item()) == 0.0
        assert torch.equal(tr_new[1, 4:], tr[1, 4:])
        # Across rows 2..5, verify both full-chart (24 zeroed) and partial-span (<24 zeroed).
        counts = [
            int((tr_new[b, :, :, 48:54].abs().amax(dim=(1, 2)) == 0.0).sum().item())
            for b in range(2, 6)
        ]
        assert any(c == 24 for c in counts)
        assert any(8 <= c <= 12 for c in counts)

    def test_noop_paths_and_validation(self) -> None:
        tr = _make_transient(2, 8, 48, 88)
        mask = torch.ones((2, 8))
        inp = {"transient": tr}
        assert drumless_aug.apply_stems_drum_dropout_aug(inp, mask, prob=0.0) is inp
        assert (
            drumless_aug.apply_stems_drum_dropout_aug(
                inp, mask, prob=1.0, training=False
            )
            is inp
        )
        no_tr: dict[str, torch.Tensor] = {"audio": torch.ones((2, 8, 48, 4))}
        assert drumless_aug.apply_stems_drum_dropout_aug(no_tr, mask, prob=1.0) is no_tr
        empty_inp = {"transient": torch.zeros((0, 8, 48, 88))}
        assert (
            drumless_aug.apply_stems_drum_dropout_aug(
                empty_inp, torch.zeros((0, 8)), prob=1.0
            )
            is empty_inp
        )
        # Extremely tiny prob with fixed seed triggers the `not selected` fast-path.
        gen = torch.Generator().manual_seed(0)
        assert (
            drumless_aug.apply_stems_drum_dropout_aug(
                inp, mask, prob=1e-9, generator=gen
            )
            is inp
        )
        for bad_kw in (
            {"prob": -0.1},
            {"prob": 1.1},
            {"prob": math.nan},
            {"min_span_beats": 0},
            {"min_span_beats": 10, "max_span_beats": 8},
        ):
            with pytest.raises(ValueError):
                drumless_aug.apply_stems_drum_dropout_aug(inp, mask, **bad_kw)


class TestConfigAndStepExecOrderingInvariant:
    """Integration tests for config validation and compute_batch_loss ordering."""

    def test_config_validation_and_loss_flags_roundtrip(self) -> None:
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json", data_root="dummy"
            ),
            run=config.ItgptRunConfig(
                drumless_beat_loss_weight=2.0,
                drumless_max_drum_ratio=0.15,
                drumless_rel_db=-18.0,
                stems_drum_dropout_prob=0.15,
            ),
        )
        flags = loss_step.compute_loss_flags(exp)
        assert flags.drumless_beat_loss_weight == pytest.approx(2.0)
        assert flags.drumless_max_drum_ratio == pytest.approx(0.15)
        assert flags.drumless_rel_db == pytest.approx(-18.0)
        assert flags.stems_drum_dropout_prob == pytest.approx(0.15)

        for bad_kw in (
            {"drumless_beat_loss_weight": 0.5},
            {"drumless_beat_loss_weight": math.nan},
            {"drumless_max_drum_ratio": 0.0},
            {"drumless_max_drum_ratio": 1.5},
            {"drumless_rel_db": 0.5},
            {"drumless_rel_db": math.nan},
            {"stems_drum_dropout_prob": -0.1},
            {"stems_drum_dropout_prob": 1.2},
            {"stems_drum_dropout_prob": math.inf},
        ):
            with pytest.raises(ValueError):
                config.ItgptRunConfig(**bad_kw)

    def test_drum_dropout_runs_after_drumless_weight_computation(self) -> None:
        """Dropped-drum beats must NOT be misclassified as naturally drumless."""
        captured: dict[str, Any] = {}

        def _fake_forward(step_inputs: dict[str, torch.Tensor]) -> torch.Tensor:
            captured["transient_seen_by_model"] = step_inputs["transient"].clone()
            b, t = step_inputs["transient"].shape[:2]
            return torch.zeros((b, t, 48), dtype=torch.float32, requires_grad=True)

        def _fake_loss(
            logits: torch.Tensor,
            aux: Any,
            slots: torch.Tensor,
            mask: torch.Tensor,
            hold_slots: Any,
            teacher_probs: Any,
            teacher_mask: Any,
            beat_lw: torch.Tensor | None,
            **kwargs: Any,
        ) -> torch.Tensor:
            del aux, slots, mask, hold_slots, teacher_probs, teacher_mask, kwargs
            captured["beat_lw"] = None if beat_lw is None else beat_lw.clone()
            return logits.sum() * 0.0

        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="dummy.json", data_root="dummy"
            ),
            run=config.ItgptRunConfig(
                drumless_beat_loss_weight=2.5,
                drumless_max_drum_ratio=0.15,
                drumless_rel_db=-18.0,
                stems_drum_dropout_prob=1.0,
            ),
        )
        flags = loss_step.compute_loss_flags(exp)
        criterion = losses.ItgptPlacementLoss()
        callables = loss_step.CompiledStepCallables(
            eval_model=torch.nn.Identity(),
            forward_logits_fn=_fake_forward,
            forward_aux_fn=_fake_forward,
            forward_hold_fn=None,
            loss_from_outputs_fn=_fake_loss,
            rdrop_tail_fn=None,
            forward_and_loss_fn=None,
            self_cond_step_fn=None,
            val_criterion_fn=criterion,
        )
        # Beat 0 is naturally drumless; beats 1..7 are naturally drum-heavy.
        tr = _make_transient(1, 8, 48, 88, rms_val=0.5, drum_ratio=0.6, fill_val=0.4)
        tr[0, 0, :, 53] = 0.05
        mask = torch.ones((1, 8))
        slots = torch.zeros((1, 8, 48))

        step_exec.compute_batch_loss(
            inputs={"audio": torch.zeros((1, 8, 48, 4)), "transient": tr},
            slots=slots,
            mask=mask,
            hold_slots=None,
            teacher_probs=None,
            teacher_mask=None,
            flags=flags,
            callables=callables,
            buffers={"grid_w_3d_buf": criterion._grid_weights_3d},
            target_device=torch.device("cpu"),
            is_tpu=False,
            amp_dtype=None,
            self_cond_rng=random.Random(0),
            forward_and_loss_holder=[None],
            training=True,
        )
        # Model saw dropped drum channels on ALL 8 beats (prob=1.0, n_real=8 <= min_span=8).
        seen_tr = captured["transient_seen_by_model"]
        assert float(seen_tr[0, :, :, 48:54].abs().max().item()) == 0.0
        assert float(seen_tr[0, :, :, 72:84].abs().max().item()) == 0.0
        # Yet beat_lw ONLY upweighted beat 0 (the naturally drumless beat!), NOT beats 1..7!
        beat_lw = captured["beat_lw"]
        assert beat_lw is not None
        expected_lw = torch.tensor([[2.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
        assert torch.allclose(beat_lw, expected_lw)

        # Also exercise the is_tpu=True / no-transient branch cleanly.
        captured.clear()
        step_exec.compute_batch_loss(
            inputs={"audio": torch.zeros((1, 8, 48, 4)), "transient": tr},
            slots=slots,
            mask=mask,
            hold_slots=None,
            teacher_probs=None,
            teacher_mask=None,
            flags=flags,
            callables=callables,
            buffers={"grid_w_3d_buf": criterion._grid_weights_3d},
            target_device=torch.device("cpu"),
            is_tpu=True,
            amp_dtype=None,
            self_cond_rng=random.Random(0),
            forward_and_loss_holder=[None],
            training=True,
        )
        assert captured["beat_lw"] is not None
