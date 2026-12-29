from __future__ import annotations

import math
import pathlib
import tempfile

import numpy as np
import pytest
import torch

from stepcovnet.stage1 import (
    audio_context,
    config,
    constants,
    teacher_cache_blend,
)
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.families import aux_heads
from stepcovnet.stage1.trainers import checkpoints, intro_aug, loss_step, model_builder


def test_neutral_and_dropout_song_progress_contract() -> None:
    beat_mask = torch.zeros((4, 16), dtype=torch.bool)
    beat_mask[0, :12] = True
    beat_mask[1, :8] = True
    beat_mask[2, :16] = True
    beat_mask[3, :10] = True

    neutral = audio_context.neutral_song_progress(beat_mask)
    assert neutral.shape == (4, 16, 2)
    assert torch.allclose(neutral[0, :12], torch.full((12, 2), 0.5))
    assert float(neutral[0, 12:].abs().max().item()) == 0.0
    # Neutral [0.5, 0.5] preserves resolve_beat_mask_with_hint exact validity!
    audio = torch.zeros((4, 16, 4, 8), dtype=torch.float32)
    resolved, hint = audio_context.resolve_beat_mask_with_hint(
        {"audio": audio, "song_progress": neutral}, audio
    )
    assert not hint
    assert torch.equal(resolved, beat_mask)

    base = audio_context.masked_song_progress(beat_mask)
    # prob=0.0 returns exact same tensor object (bit-exact default).
    assert (
        audio_context.apply_song_progress_dropout(
            base, beat_mask, prob=0.0, training=True
        )
        is base
    )
    # Eval mode without neutralize_all returns exact same tensor object.
    assert (
        audio_context.apply_song_progress_dropout(
            base, beat_mask, prob=1.0, training=False
        )
        is base
    )
    # neutralize_all overrides even eval mode.
    all_n = audio_context.apply_song_progress_dropout(
        base, beat_mask, prob=0.0, training=False, neutralize_all=True
    )
    assert torch.equal(all_n, neutral)
    # prob=1.0 during training neutralizes all valid beats and zeros pad.
    full_d = audio_context.apply_song_progress_dropout(
        base, beat_mask, prob=1.0, training=True
    )
    assert torch.equal(full_d, neutral)
    # Empty tensors pass through untouched.
    empty_sp = torch.zeros((0, 0, 2))
    empty_m = torch.zeros((0, 0), dtype=torch.bool)
    assert (
        audio_context.apply_song_progress_dropout(
            empty_sp, empty_m, prob=0.5, training=True
        )
        is empty_sp
    )
    # Stochastic per-sample dropout keeps or neutralizes entire song rows cleanly.
    gen = torch.Generator().manual_seed(0)
    mixed = audio_context.apply_song_progress_dropout(
        base, beat_mask, prob=0.5, training=True, generator=gen
    )
    # Also exercise generator=None branch.
    mixed_no_gen = audio_context.apply_song_progress_dropout(
        base, beat_mask, prob=0.5, training=True, generator=None
    )
    assert mixed_no_gen.shape == base.shape
    n_neutral = 0
    for b_idx in range(4):
        if torch.equal(mixed[b_idx], neutral[b_idx]):
            n_neutral += 1
        else:
            assert torch.equal(mixed[b_idx], base[b_idx])
    assert 0 < n_neutral < 4

    for bad in (-0.01, 1.01, math.nan, math.inf):
        with pytest.raises(ValueError, match="song_progress_dropout_prob"):
            audio_context.apply_song_progress_dropout(
                base, beat_mask, prob=bad, training=True
            )


def test_aux_heads_add_song_progress_dropout_and_eval_neutral_bit_exact() -> None:
    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.song_progress_proj = torch.nn.Linear(2, 4, bias=False)
            with torch.no_grad():
                self.song_progress_proj.weight.copy_(
                    torch.tensor(
                        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]],
                        dtype=torch.float32,
                    )
                )

    m = _DummyModel()
    beat_mask = torch.zeros((2, 10), dtype=torch.bool)
    beat_mask[0, :10] = True
    beat_mask[1, :6] = True
    h = torch.zeros((2, 10, 4), dtype=torch.float32)

    # Default (no attributes) is bit-exact with masked_song_progress.
    m.train()
    ref_out = aux_heads.add_song_progress(m, h, {}, beat_mask)
    expected_p = audio_context.masked_song_progress(beat_mask)
    assert torch.equal(
        ref_out, m.song_progress_proj(expected_p) * beat_mask.unsqueeze(-1)
    )

    # Train-only prob=1.0 neutralizes to [0.5, 0.5] on valid beats and zeros pad.
    m.song_progress_dropout_prob = 1.0  # type: ignore[attr-defined]
    train_neutral = aux_heads.add_song_progress(m, h, {}, beat_mask)
    expected_n = audio_context.neutral_song_progress(beat_mask)
    assert torch.equal(
        train_neutral, m.song_progress_proj(expected_n) * beat_mask.unsqueeze(-1)
    )
    assert float(train_neutral[1, 6:].abs().max().item()) == 0.0

    # Eval mode with eval_neutral_song_progress=False restores deterministic [frac, 1-frac].
    m.eval()
    eval_normal = aux_heads.add_song_progress(m, h, {}, beat_mask)
    assert torch.equal(eval_normal, ref_out)

    # Eval mode with eval_neutral_song_progress=True deterministically uses [0.5, 0.5].
    m.eval_neutral_song_progress = True  # type: ignore[attr-defined]
    eval_neutral = aux_heads.add_song_progress(m, h, {}, beat_mask)
    assert torch.equal(eval_neutral, train_neutral)


def test_config_model_builder_and_checkpoint_roundtrip() -> None:
    for bad in (-0.1, 1.5, math.nan, math.inf):
        with pytest.raises(ValueError, match="song_progress_dropout_prob"):
            config.ItgptRunConfig(song_progress_dropout_prob=bad)

    # Fail loud on legacy itgpt model_arch (never silent no-op).
    legacy_exp = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(training_index_path="dummy.json"),
        model=config.ItgptModelConfig(model_arch=constants.MODEL_ARCH_ITGPT),
        run=config.ItgptRunConfig(song_progress_dropout_prob=0.5),
    )
    with pytest.raises(ValueError, match="not supported for legacy model_arch='itgpt'"):
        model_builder.build_model(legacy_exp)

    # Arch-family model receives flags and persists eval_neutral_song_progress cleanly.
    exp = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            n_frames_per_beat=24,
        ),
        model=config.ItgptModelConfig(
            model_arch=constants.MODEL_ARCH_CONFORMER,
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            use_song_progress=True,
        ),
        run=config.ItgptRunConfig(
            song_progress_dropout_prob=0.5,
            eval_neutral_song_progress=True,
        ),
    )
    flags = loss_step.compute_loss_flags(exp)
    assert flags.song_progress_dropout_prob == pytest.approx(0.5)
    assert flags.eval_neutral_song_progress is True

    built = model_builder.build_model(exp, feature_dim=8)
    assert built.song_progress_dropout_prob == pytest.approx(0.5)
    assert built.eval_neutral_song_progress is True

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = pathlib.Path(tmpdir) / "test.pt"
        checkpoints.save_checkpoint(built, ckpt_path)
        loaded = checkpoints.load_placement_model(ckpt_path, device="cpu")
        assert getattr(loaded, "eval_neutral_song_progress", False) is True

    # Default model omits eval_neutral_song_progress extra & remains clean.
    default_model = arch_families.build_arch_model(
        constants.MODEL_ARCH_CONFORMER,
        d_model=16,
        n_heads=2,
        n_layers=1,
        audio_feature_type="mert",
        n_frames_per_beat=24,
        feature_dim=8,
        use_song_progress=True,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = pathlib.Path(tmpdir) / "default.pt"
        checkpoints.save_checkpoint(default_model, ckpt_path)
        loaded_default = checkpoints.load_placement_model(ckpt_path, device="cpu")
        assert getattr(loaded_default, "eval_neutral_song_progress", False) is False


def test_intro_crop_recomputes_song_progress_without_precrop_leak() -> None:
    audio = torch.arange(80, dtype=torch.float32).view(1, 80, 1, 1)
    slots = torch.zeros((1, 80, 48), dtype=torch.float32)
    slots[0, 16:, 0] = 1.0
    mask = torch.ones((1, 80), dtype=torch.float32)
    beat_mask = torch.ones((1, 80), dtype=torch.bool)
    sp = audio_context.masked_song_progress(beat_mask)
    inputs = {
        "audio": audio,
        "beat_mask": beat_mask,
        "song_progress": sp,
        "bpm": torch.tensor([[150.0]]),
        "difficulty": torch.tensor([[1.0]]),
    }
    cropped_in, _, cropped_mask, *_ = intro_aug.apply_intro_crop_aug(
        inputs, slots, mask, crop_shifts=[16]
    )
    expected_sp = audio_context.masked_song_progress(cropped_mask > 0.5)
    assert torch.equal(cropped_in["song_progress"], expected_sp)
    assert float(cropped_in["song_progress"][0, 0, 0]) == pytest.approx(0.0)
    assert float(cropped_in["song_progress"][0, 63, 0]) == pytest.approx(1.0)
    assert float(cropped_in["song_progress"][0, 64:, :].abs().max().item()) == 0.0
    # resolve_beat_mask matches cropped beat_mask exactly.
    assert torch.equal(
        audio_context.resolve_beat_mask(cropped_in, cropped_in["audio"]),
        cropped_mask > 0.5,
    )


def test_blend_cross_family_logits_uniform_and_per_beat() -> None:
    base = [np.array([[0.2, 0.8], [0.1, 0.9]], dtype=np.float32)]
    aux = [np.array([[0.8, 0.2], [0.9, 0.1]], dtype=np.float32)]
    # 50/50 logit blend of symmetric probabilities yields exact 0.5.
    out_half = teacher_cache_blend.blend_cross_family_logits(base, aux, aux_weight=0.5)
    np.testing.assert_allclose(out_half[0], np.full((2, 2), 0.5), atol=1e-6)
    # aux_weight=0.0 matches base exactly (up to _LOGIT_EPS clipping).
    out_zero = teacher_cache_blend.blend_cross_family_logits(base, aux, aux_weight=0.0)
    np.testing.assert_allclose(out_zero[0], base[0], atol=1e-5)
    # Per-beat override: beat 0 uses 100% aux, beat 1 uses 0% aux (1D & 2D forms).
    out_bw1 = teacher_cache_blend.blend_cross_family_logits(
        base, aux, aux_weight=0.2, beat_aux_weights=[np.array([1.0, 0.0])]
    )
    np.testing.assert_allclose(out_bw1[0][0], aux[0][0], atol=1e-5)
    np.testing.assert_allclose(out_bw1[0][1], base[0][1], atol=1e-5)
    out_bw2 = teacher_cache_blend.blend_cross_family_logits(
        base, aux, aux_weight=0.2, beat_aux_weights=[np.array([[1.0], [0.0]])]
    )
    np.testing.assert_allclose(out_bw2[0], out_bw1[0], atol=1e-6)
    # None entry falls back to aux_weight.
    out_none = teacher_cache_blend.blend_cross_family_logits(
        base, aux, aux_weight=0.5, beat_aux_weights=[None]
    )
    np.testing.assert_allclose(out_none[0], out_half[0], atol=1e-6)

    # Validation guards fail loud.
    with pytest.raises(ValueError, match="non-empty"):
        teacher_cache_blend.blend_cross_family_logits([], [])
    with pytest.raises(ValueError, match="matching lengths"):
        teacher_cache_blend.blend_cross_family_logits(base, base + aux)
    with pytest.raises(ValueError, match="beat_aux_weights"):
        teacher_cache_blend.blend_cross_family_logits(
            base, aux, beat_aux_weights=[np.array([0.5]), np.array([0.5])]
        )
    with pytest.raises(ValueError, match="aux_weight"):
        teacher_cache_blend.blend_cross_family_logits(base, aux, aux_weight=1.2)
    with pytest.raises(ValueError, match="shape mismatch"):
        teacher_cache_blend.blend_cross_family_logits(
            base, [np.array([[0.5]], dtype=np.float32)]
        )
    with pytest.raises(ValueError, match="non-finite"):
        teacher_cache_blend.blend_cross_family_logits(
            base, [np.array([[np.nan, 0.5], [0.5, 0.5]], dtype=np.float32)]
        )
    with pytest.raises(ValueError, match="length"):
        teacher_cache_blend.blend_cross_family_logits(
            base, aux, beat_aux_weights=[np.array([0.5])]
        )
    with pytest.raises(ValueError, match="shape"):
        teacher_cache_blend.blend_cross_family_logits(
            base, aux, beat_aux_weights=[np.ones((2, 2))]
        )
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        teacher_cache_blend.blend_cross_family_logits(
            base, aux, beat_aux_weights=[np.array([0.5, 1.5])]
        )


def test_new_shift_invariant_configs_load_and_preserve_invariants() -> None:
    expected = [
        (
            "configs/stage1/s1_axial2d_omar_muq_192d6l_44k_hpss88_abp015_oct10_intro25_spdrop50_holdact_kdv10_padexp_l4.json",
            "stage1_axial_2d",
            True,
            True,
        ),
        (
            "configs/stage1/s1_axial2d_omar_muq_192d6l_44k_hpss88_abp015_oct10_intro25_spdrop50_sc_multigenre_l4.json",
            "stage1_axial_2d",
            False,
            False,
        ),
        (
            "configs/stage1/s1_unet_deltanet_omar_muq_256d8l_44k_hpss88_abp015_oct10_intro25_spdrop50_holdact_kdv10_padexp_l4.json",
            "unet_deltanet",
            True,
            True,
        ),
    ]
    for cfg_path, arch, hold_act, has_kd in expected:
        exp = config.ItgptExperimentConfig.from_json(cfg_path)
        assert exp.model.model_arch == arch
        assert exp.model.beat_grid_jitter_max_frames == 0
        assert exp.model.transient_dim == 88
        assert exp.dataset.accomp_hpss_cache_suffix == ".accomp_hpss48.npy"
        assert exp.model.hold_active_head is hold_act
        assert exp.run.jit_compile is True
        assert exp.run.intro_crop_prob == pytest.approx(0.25)
        assert exp.run.audible_intro_neg_weight == pytest.approx(0.35)
        assert exp.run.audible_intro_rel_db == pytest.approx(-18.0)
        assert exp.run.song_progress_dropout_prob == pytest.approx(0.5)
        assert exp.run.eval_neutral_song_progress is False
        assert exp.run.stems_drum_dropout_prob == pytest.approx(0.0)
        assert (exp.run.kd_loss_weight > 0.0) is has_kd
        flags = loss_step.compute_loss_flags(exp)
        assert flags.song_progress_dropout_prob == pytest.approx(0.5)
        assert flags.intro_crop_prob == pytest.approx(0.25)
        assert flags.audible_intro_neg_weight == pytest.approx(0.35)
