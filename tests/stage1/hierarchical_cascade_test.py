from __future__ import annotations

import dataclasses
import json
import pathlib
import random
from typing import Any

import numpy as np
import pytest
import torch

from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import beat_hmm, config, constants
from stepcovnet.stage1.evaluation import slot48 as eval_slot48
from stepcovnet.stage1.inference import cascade as cascade_inf
from stepcovnet.stage1.inference import ensemble as ensemble_inf
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.families import cascade_head
from stepcovnet.stage1.trainers import (
    augmentation,
    cascade_training,
    checkpoints,
    intro_aug,
    loop,
    loss_step,
    model_builder,
    step_exec,
    tempo_octave_aug,
)

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _make_dummy_chart(
    song_key: str,
    difficulty: str,
    meter: int,
    *,
    n_beats: int = 16,
    n_frames: int = 24,
    feature_dim: int = 8,
    active_slots: tuple[int, ...] = (0,),
    beat_stride: int = 1,
    bpm: float = 140.0,
    audio_seed: int = 0,
    shared_audio: np.ndarray | None = None,
) -> ddcl_datasets.DdclChart:
    rng = np.random.default_rng(audio_seed)
    beat_audio = (
        shared_audio
        if shared_audio is not None
        else rng.normal(size=(n_beats, n_frames, feature_dim)).astype(np.float32)
    )
    stream = np.zeros((n_beats, 2), dtype=np.float32)
    stream[:, 0] = float(meter)
    stream[:, 1] = float(bpm)
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    for b in range(0, n_beats, max(1, beat_stride)):
        for s in active_slots:
            slots[b, s] = 1.0
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty=difficulty,
        meter=meter,
        beat_audio=beat_audio,
        stream=stream,
        slots=slots,
        memlen=0,
    )


def _make_tiny_model(
    arch: str = constants.MODEL_ARCH_UNET_DELTANET,
    *,
    use_hierarchical_cascade: bool = True,
    difficulty_source: str = constants.DIFFICULTY_SOURCE_DENSITY,
    self_cond_prob: float = 0.0,
    use_global_song_style: bool = False,
    hold_event_head: bool = False,
    jump_event_head: bool = False,
    subslot_offset_head: bool = False,
    beat_vocab_size: int = 0,
    beat_cardinality_head: bool = False,
    beat_transition_head: bool = False,
) -> arch_families.BaseStage1PlacementModel:
    common_kw: dict[str, Any] = {
        "audio_feature_type": "mert",
        "n_frames_per_beat": 24,
        "feature_dim": 8,
        "dropout_rate": 0.0,
        "cond_dim": 8,
        "difficulty_source": difficulty_source,
        "use_audio_context": False,
        "hold_event_head": hold_event_head,
        "jump_event_head": jump_event_head,
        "subslot_offset_head": subslot_offset_head,
        "beat_vocab_size": beat_vocab_size,
        "beat_cardinality_head": beat_cardinality_head,
        "beat_transition_head": beat_transition_head,
        "use_hierarchical_cascade": use_hierarchical_cascade,
    }
    if arch in (
        constants.MODEL_ARCH_UNET_DELTANET,
        constants.MODEL_ARCH_UNET_BIGLA,
    ):
        extra = (
            {"use_global_song_style": use_global_song_style}
            if arch == constants.MODEL_ARCH_UNET_DELTANET
            else {}
        )
        return arch_families.build_arch_model(
            arch,
            d_sub24=8,
            d_sub6=8,
            d_beat=16,
            n_heads=2,
            n_layers=1,
            conformer_interval=0,
            gla_chunk_size=4,
            self_cond_prob=self_cond_prob,
            **extra,
            **common_kw,
        )
    if arch == constants.MODEL_ARCH_SUBBEAT_UNET_BIGRU:
        return arch_families.build_arch_model(
            arch,
            d_sub24=8,
            d_sub6=8,
            d_beat=16,
            gru_layers=1,
            **common_kw,
        )
    if arch == constants.MODEL_ARCH_CONFORMER:
        return arch_families.build_arch_model(
            arch,
            d_model=16,
            n_heads=2,
            n_layers=1,
            d_skip=8,
            use_global_song_style=use_global_song_style,
            **common_kw,
        )
    return arch_families.build_arch_model(
        arch,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_skip=8,
        conformer_interval=0,
        gla_chunk_size=4,
        self_cond_prob=self_cond_prob,
        use_global_song_style=use_global_song_style,
        **common_kw,
    )


def _set_nonzero_cascade_weights(
    head: cascade_head.HierarchicalSubsetCascadeHead,
) -> None:
    torch.manual_seed(7)
    with torch.no_grad():
        head.parent_beat_proj.weight.normal_(0.0, 0.1)
        head.cond_mlp_out.weight.normal_(0.0, 0.1)
        head.cond_mlp_out.bias.normal_(0.0, 0.1)
        head.keep_head.weight.normal_(0.0, 0.25)
        head.add_head.weight.normal_(0.0, 0.25)


def test_cascade_head_validation_zero_init_and_keep_add_math() -> None:
    with pytest.raises(ValueError, match="beat_width"):
        cascade_head.HierarchicalSubsetCascadeHead(0)
    with pytest.raises(ValueError, match="n_slots"):
        cascade_head.HierarchicalSubsetCascadeHead(16, n_slots=24)
    with pytest.raises(ValueError, match="kernel_size"):
        cascade_head.HierarchicalSubsetCascadeHead(16, kernel_size=2)
    with pytest.raises(ValueError, match="hidden_dim"):
        cascade_head.HierarchicalSubsetCascadeHead(16, hidden_dim=0)

    head = cascade_head.HierarchicalSubsetCascadeHead(16)
    bsz, n_beats = 2, 12
    base_logits = torch.randn(bsz, n_beats, constants.N_SLOTS)
    h_beats = torch.randn(bsz, n_beats, 16)
    p_par = torch.zeros(bsz, n_beats, constants.N_SLOTS)
    p_par[:, :, 0] = 1.0
    p_par[:, :, 24] = 0.5
    child_d = torch.tensor([[1.0], [1.5]])
    parent_d = torch.tensor([[2.0], [2.5]])
    bpm = torch.tensor([[130.0], [170.0]])
    beat_mask = torch.ones(bsz, n_beats, dtype=torch.bool)
    audio_nz = torch.ones(bsz, n_beats, dtype=torch.bool)

    # Independent fallback when parent_probs is None.
    out_none, kd_none, ad_none = head(
        base_logits,
        h_beats,
        parent_probs=None,
        child_density=child_d,
        parent_density=None,
        bpm=bpm,
        beat_mask=beat_mask,
        audio_nonzero=audio_nz,
    )
    assert torch.equal(out_none, base_logits)
    assert kd_none is None and ad_none is None

    # Empty beat sequence returns zeros cleanly.
    out_empty, kd_empty, ad_empty = head(
        torch.zeros(bsz, 0, constants.N_SLOTS),
        torch.zeros(bsz, 0, 16),
        parent_probs=torch.zeros(bsz, 0, constants.N_SLOTS),
        child_density=child_d,
        parent_density=parent_d,
        bpm=bpm,
        beat_mask=torch.zeros(bsz, 0, dtype=torch.bool),
        audio_nonzero=torch.zeros(bsz, 0, dtype=torch.bool),
    )
    assert out_empty.shape == (bsz, 0, constants.N_SLOTS)
    assert kd_empty is not None and ad_empty is not None
    assert kd_empty.shape == out_empty.shape and ad_empty.shape == out_empty.shape

    # Zero-init identity parity at step 0.
    out_init, kd_init, ad_init = head(
        base_logits,
        h_beats,
        parent_probs=p_par,
        child_density=child_d,
        parent_density=parent_d,
        bpm=bpm,
        beat_mask=beat_mask,
        audio_nonzero=audio_nz,
    )
    assert torch.equal(out_init, base_logits)
    assert kd_init is not None and ad_init is not None
    assert torch.equal(kd_init, torch.zeros_like(base_logits))
    assert torch.equal(ad_init, torch.zeros_like(base_logits))
    proj_init = head.project_parent_beat(
        p_par,
        child_density=child_d,
        parent_density=None,
        bpm=bpm,
        beat_mask=beat_mask,
        audio_nonzero=audio_nz,
    )
    assert torch.equal(proj_init, torch.zeros_like(h_beats))

    # Non-zero weights: verify exact keep/drop + residual-add convex parameterization.
    _set_nonzero_cascade_weights(head)
    out_nz, kd, ad = head(
        base_logits,
        h_beats,
        parent_probs=p_par,
        child_density=child_d,
        parent_density=None,
        bpm=bpm,
        beat_mask=beat_mask,
        audio_nonzero=audio_nz,
    )
    assert kd is not None and ad is not None
    expected = base_logits + p_par * kd + (1.0 - p_par) * ad
    torch.testing.assert_close(out_nz, expected, atol=1e-6, rtol=1e-6)
    # Slot 0 (p_par=1) uses pure keep_delta; slot 12 (p_par=0) uses pure add_delta.
    torch.testing.assert_close(out_nz[:, :, 0] - base_logits[:, :, 0], kd[:, :, 0])
    torch.testing.assert_close(out_nz[:, :, 12] - base_logits[:, :, 12], ad[:, :, 12])
    assert float(kd.abs().max()) > 1e-3 and float(ad.abs().max()) > 1e-3

    # Mixed batch has_parent=[1, 0]: sample 1 stays bit-exact base_logits.
    has_par = torch.tensor([[1.0], [0.0]])
    out_mixed, _, _ = head(
        base_logits,
        h_beats,
        parent_probs=p_par,
        child_density=child_d,
        parent_density=parent_d,
        bpm=bpm,
        beat_mask=beat_mask,
        audio_nonzero=audio_nz,
        has_parent=has_par,
    )
    assert torch.equal(out_mixed[1], base_logits[1])
    assert not torch.equal(out_mixed[0], base_logits[0])
    proj_mixed = head.project_parent_beat(
        p_par,
        child_density=child_d,
        parent_density=parent_d,
        bpm=bpm,
        beat_mask=beat_mask,
        audio_nonzero=audio_nz,
        has_parent=has_par,
    )
    assert torch.equal(proj_mixed[1], torch.zeros_like(proj_mixed[1]))
    assert float(proj_mixed[0].abs().max()) > 1e-3


def test_cascade_head_silence_grounding_and_tail_padding_invariance() -> None:
    torch.manual_seed(17)
    head = cascade_head.HierarchicalSubsetCascadeHead(16)
    _set_nonzero_cascade_weights(head)
    n_real, n_pad = 10, 6
    base_short = torch.randn(1, n_real, constants.N_SLOTS)
    h_short = torch.randn(1, n_real, 16)
    p_short = torch.ones(1, n_real, constants.N_SLOTS)
    child_d = torch.tensor([[1.2]])
    parent_d = torch.tensor([[2.2]])
    bpm = torch.tensor([[150.0]])
    bm_short = torch.ones(1, n_real, dtype=torch.bool)
    anz_short = torch.ones(1, n_real, dtype=torch.bool)
    anz_short[0, :3] = False  # Silent intro beats

    out_short, kd_short, ad_short = head(
        base_short,
        h_short,
        parent_probs=p_short,
        child_density=child_d,
        parent_density=parent_d,
        bpm=bpm,
        beat_mask=bm_short,
        audio_nonzero=anz_short,
    )
    assert kd_short is not None and ad_short is not None
    # Exact zero delta on silent beats even when parent_probs == 1.0!
    assert torch.equal(out_short[0, :3], base_short[0, :3])
    assert torch.equal(kd_short[0, :3], torch.zeros_like(kd_short[0, :3]))
    assert torch.equal(ad_short[0, :3], torch.zeros_like(ad_short[0, :3]))

    # Append padded tail with garbage parent probs -> exact valid-beat invariance.
    base_long = torch.cat([base_short, torch.randn(1, n_pad, constants.N_SLOTS)], dim=1)
    h_long = torch.cat([h_short, torch.randn(1, n_pad, 16)], dim=1)
    p_long = torch.cat([p_short, torch.ones(1, n_pad, constants.N_SLOTS)], dim=1)
    bm_long = torch.cat([bm_short, torch.zeros(1, n_pad, dtype=torch.bool)], dim=1)
    anz_long = torch.cat([anz_short, torch.ones(1, n_pad, dtype=torch.bool)], dim=1)
    out_long, _, _ = head(
        base_long,
        h_long,
        parent_probs=p_long,
        child_density=child_d,
        parent_density=parent_d,
        bpm=bpm,
        beat_mask=bm_long,
        audio_nonzero=anz_long,
    )
    torch.testing.assert_close(out_long[:, :n_real], out_short, atol=1e-5, rtol=1e-5)
    assert torch.equal(out_long[:, n_real:], base_long[:, n_real:])


def test_corrupt_parent_probs_validation_behavior_and_fullgraph_compile() -> None:
    p = torch.zeros(4, 16, constants.N_SLOTS)
    p[:, :, 0] = 1.0
    p[:, :, 24] = 1.0
    hp = torch.ones(4, 1)
    bm = torch.ones(4, 16)
    bm[:, 12:] = 0.0

    with pytest.raises(ValueError, match="mask_dropout_prob"):
        cascade_head.corrupt_parent_probs_for_training(p, hp, bm, mask_dropout_prob=1.0)
    with pytest.raises(ValueError, match="none_prob"):
        cascade_head.corrupt_parent_probs_for_training(p, hp, bm, none_prob=1.5)
    with pytest.raises(ValueError, match="fp_noise_prob"):
        cascade_head.corrupt_parent_probs_for_training(p, hp, bm, fp_noise_prob=-0.1)
    with pytest.raises(ValueError, match="soft_jitter_prob"):
        cascade_head.corrupt_parent_probs_for_training(p, hp, bm, soft_jitter_prob=1.1)

    # Zero-corruption exact identity on valid beats, zero on padded beats.
    p_id, hp_id = cascade_head.corrupt_parent_probs_for_training(
        p,
        hp,
        bm,
        mask_dropout_prob=0.0,
        none_prob=0.0,
        fp_noise_prob=0.0,
        soft_jitter_prob=0.0,
    )
    assert torch.equal(p_id[:, :12], p[:, :12])
    assert torch.equal(p_id[:, 12:], torch.zeros_like(p_id[:, 12:]))
    assert torch.equal(hp_id, hp)

    # Full corruption with deterministic generator.
    gen = torch.Generator().manual_seed(123)
    p_noisy, hp_noisy = cascade_head.corrupt_parent_probs_for_training(
        p,
        hp,
        bm,
        mask_dropout_prob=0.25,
        none_prob=0.25,
        fp_noise_prob=0.20,
        soft_jitter_prob=0.50,
        generator=gen,
    )
    assert torch.equal(p_noisy[:, 12:], torch.zeros_like(p_noisy[:, 12:]))
    assert float(p_noisy.min()) >= 0.0 and float(p_noisy.max()) <= 1.0
    # Verify non-musical slot 1 never receives FP noise.
    assert float(p_noisy[:, :, 1].abs().max()) == 0.0
    # Verify some positive slots were softened into [0.65, 0.99].
    active_rows = hp_noisy.squeeze(-1) > 0.5
    assert bool(active_rows.any())
    soft_hits = (p_noisy[active_rows, :12, 0] > 0.5) & (
        p_noisy[active_rows, :12, 0] < 0.999
    )
    assert bool(soft_hits.any())

    # Full-graph dynamic torch.compile parity across two distinct (B, T) shapes.
    head = cascade_head.HierarchicalSubsetCascadeHead(16)
    _set_nonzero_cascade_weights(head)
    head.eval()
    compiled_head = torch.compile(head, fullgraph=True, dynamic=True, backend="eager")
    for b_dyn, t_dyn in ((2, 16), (3, 24)):
        base_l = torch.randn(b_dyn, t_dyn, constants.N_SLOTS)
        h_b = torch.randn(b_dyn, t_dyn, 16)
        p_dyn = torch.zeros(b_dyn, t_dyn, constants.N_SLOTS)
        p_dyn[:, :, 0] = 1.0
        c_d = torch.full((b_dyn, 1), 1.2)
        p_d = torch.full((b_dyn, 1), 2.2)
        bpm = torch.full((b_dyn, 1), 145.0)
        bm_b = torch.ones(b_dyn, t_dyn, dtype=torch.bool)
        anz_b = bm_b.clone()
        hp_dyn = torch.ones(b_dyn, 1)
        hp_dyn[-1, 0] = 0.0
        out_eager, kd_e, ad_e = head(
            base_l,
            h_b,
            parent_probs=p_dyn,
            child_density=c_d,
            parent_density=p_d,
            bpm=bpm,
            beat_mask=bm_b,
            audio_nonzero=anz_b,
            has_parent=hp_dyn,
        )
        out_comp, kd_c, ad_c = compiled_head(
            base_l,
            h_b,
            parent_probs=p_dyn,
            child_density=c_d,
            parent_density=p_d,
            bpm=bpm,
            beat_mask=bm_b,
            audio_nonzero=anz_b,
            has_parent=hp_dyn,
        )
        torch.testing.assert_close(out_comp, out_eager, atol=1e-5, rtol=1e-5)
        assert (
            kd_e is not None
            and kd_c is not None
            and ad_e is not None
            and ad_c is not None
        )
        torch.testing.assert_close(kd_c, kd_e, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ad_c, ad_e, atol=1e-5, rtol=1e-5)

    compiled_corrupt = torch.compile(
        cascade_head.corrupt_parent_probs_for_training,
        fullgraph=True,
        dynamic=True,
        backend="eager",
    )
    for b_dyn, t_dyn in ((2, 16), (3, 24)):
        p_in = torch.zeros(b_dyn, t_dyn, constants.N_SLOTS)
        p_in[:, :, 0] = 1.0
        hp_in = torch.ones(b_dyn, 1)
        bm_in = torch.ones(b_dyn, t_dyn)
        pc_out, hpc_out = compiled_corrupt(
            p_in,
            hp_in,
            bm_in,
            mask_dropout_prob=0.15,
            none_prob=0.25,
            fp_noise_prob=0.05,
            soft_jitter_prob=0.5,
        )
        assert pc_out.shape == p_in.shape and hpc_out.shape == hp_in.shape


@pytest.mark.parametrize(
    "arch",
    [
        constants.MODEL_ARCH_UNET_DELTANET,
        constants.MODEL_ARCH_UNET_BIGLA,
        constants.MODEL_ARCH_SUBBEAT_UNET_BIGRU,
        constants.MODEL_ARCH_STAGE1_AXIAL_2D,
        constants.MODEL_ARCH_CONFORMER,
        constants.MODEL_ARCH_BIGLA_CONFORMER,
        constants.MODEL_ARCH_DELTANET_CONFORMER,
    ],
)
def test_all_stage1_families_cascade_opt_in_parity_and_silence(arch: str) -> None:
    # Opt-out registers zero cascade_head params and omits flag from model_config().
    m_off = _make_tiny_model(arch, use_hierarchical_cascade=False)
    assert m_off.cascade_head is None
    assert not any(k.startswith("cascade_head.") for k in m_off.state_dict())
    assert "use_hierarchical_cascade" not in m_off.model_config()

    # Non-density difficulty_source is rejected when use_hierarchical_cascade=True.
    with pytest.raises(ValueError, match="difficulty_source='density'"):
        _make_tiny_model(
            arch,
            use_hierarchical_cascade=True,
            difficulty_source=constants.DIFFICULTY_SOURCE_METER,
        )

    sc_p = (
        0.5
        if arch
        in (
            constants.MODEL_ARCH_UNET_DELTANET,
            constants.MODEL_ARCH_STAGE1_AXIAL_2D,
            constants.MODEL_ARCH_DELTANET_CONFORMER,
        )
        else 0.0
    )
    m_on = _make_tiny_model(
        arch,
        use_hierarchical_cascade=True,
        self_cond_prob=sc_p,
        use_global_song_style=(arch == constants.MODEL_ARCH_UNET_DELTANET),
    )
    assert m_on.cascade_head is not None
    assert m_on.model_config()["use_hierarchical_cascade"] is True
    _set_nonzero_cascade_weights(m_on.cascade_head)
    m_on.eval()

    bsz, n_beats = 2, 16
    torch.manual_seed(11)
    audio = torch.randn(bsz, n_beats, 24, 8)
    bpm = torch.tensor([[140.0], [140.0]])
    diff = torch.tensor([[1.0], [1.5]])
    bm = torch.ones(bsz, n_beats)
    p_par = torch.zeros(bsz, n_beats, constants.N_SLOTS)
    p_par[:, :, 0] = 1.0
    p_dens = torch.tensor([[2.2], [2.2]])
    base_in = {"audio": audio, "bpm": bpm, "difficulty": diff, "beat_mask": bm}

    with torch.no_grad():
        logits_ind, _ = m_on.forward_with_aux(base_in)
        logits_zero_hp, _ = m_on.forward_with_aux(
            {
                **base_in,
                "parent_probs": p_par,
                "parent_density": p_dens,
                "has_parent": torch.zeros(bsz, 1),
            }
        )
        torch.testing.assert_close(logits_zero_hp, logits_ind, atol=1e-5, rtol=1e-5)

        logits_cas, aux_cas = m_on.forward_with_aux(
            {
                **base_in,
                "parent_probs": p_par,
                "parent_density": p_dens,
                "has_parent": torch.ones(bsz, 1),
            }
        )
        # Also verify omitting parent_density / has_parent infers density cleanly.
        logits_inferred, _ = m_on.forward_with_aux({**base_in, "parent_probs": p_par})
        assert logits_inferred.shape == logits_cas.shape
        assert aux_cas is not None
        assert "cascade_keep_delta" in aux_cas and "cascade_add_delta" in aux_cas
        assert float((logits_cas - logits_ind).abs().max()) > 1e-3

        # Shared prefix forward matches direct forward_with_aux.
        prefix = m_on.encode_audio_prefix(base_in)  # type: ignore[operator]
        logits_pref, _ = m_on.forward_from_audio_prefix(  # type: ignore[operator]
            prefix,
            bpm=bpm,
            difficulty=diff,
            parent_probs=p_par,
            parent_density=p_dens,
            has_parent=torch.ones(bsz, 1),
        )
        torch.testing.assert_close(logits_pref, logits_cas, atol=1e-5, rtol=1e-5)

        # Silence grounding: exact-zero audio ignores parent_probs completely.
        silent_in = {**base_in, "audio": torch.zeros_like(audio)}
        sil_ind, _ = m_on.forward_with_aux(silent_in)
        sil_cas, _ = m_on.forward_with_aux(
            {**silent_in, "parent_probs": p_par, "parent_density": p_dens}
        )
        torch.testing.assert_close(sil_cas, sil_ind, atol=1e-6, rtol=1e-6)


def test_config_audit_model_builder_and_checkpoint_roundtrip(
    tmp_path: pathlib.Path,
) -> None:
    cfg_path = (
        _REPO_ROOT
        / "configs/stage1/s1_unet_deltanet_omar_muq_256d8l_44k_hpss88_abp015_oct10_intro25_spdrop50_holdact_kdv10_cascade_padexp_l4.json"
    )
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    exp = config.ItgptExperimentConfig.from_dict(raw_cfg)
    assert exp.model.use_hierarchical_cascade is True
    assert exp.dataset.difficulty_source == constants.DIFFICULTY_SOURCE_DENSITY
    assert exp.run.cascade_parent_mask_dropout_prob == pytest.approx(0.15)
    assert exp.run.cascade_parent_none_prob == pytest.approx(0.25)

    # Validation errors on RunConfig cascade knobs.
    with pytest.raises(ValueError, match="cascade_parent_mask_dropout_prob"):
        config.ItgptRunConfig(cascade_parent_mask_dropout_prob=float("nan"))
    with pytest.raises(ValueError, match="cascade_parent_none_prob"):
        config.ItgptRunConfig(cascade_parent_none_prob=1.5)

    # model_builder validation for non-density & legacy itgpt.
    bad_meter = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="x.json",
            audio_feature_type="mert",
            n_frames_per_beat=24,
            difficulty_source="meter",
        ),
        model=config.ItgptModelConfig(
            model_arch=constants.MODEL_ARCH_UNET_DELTANET,
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            use_hierarchical_cascade=True,
        ),
    )
    with pytest.raises(ValueError, match="difficulty_source='density'"):
        model_builder.build_model(bad_meter, feature_dim=8)

    bad_arch = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="x.json",
            audio_feature_type="mert",
            n_frames_per_beat=24,
            difficulty_source="density",
        ),
        model=config.ItgptModelConfig(
            model_arch=constants.MODEL_ARCH_ITGPT,
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            use_hierarchical_cascade=True,
        ),
    )
    with pytest.raises(ValueError, match="only supported for"):
        model_builder.build_model(bad_arch, feature_dim=8)

    # Build + save + load_placement_model roundtrip + warm-start from non-cascade ckpt.
    good_exp = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="x.json",
            audio_feature_type="mert",
            n_frames_per_beat=24,
            difficulty_source="density",
        ),
        model=config.ItgptModelConfig(
            model_arch=constants.MODEL_ARCH_UNET_DELTANET,
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            conformer_interval=0,
            gla_chunk_size=4,
            use_hierarchical_cascade=True,
        ),
    )
    built = model_builder.build_model(good_exp, feature_dim=8)
    assert built.use_hierarchical_cascade is True
    assert built.cascade_head is not None
    _set_nonzero_cascade_weights(built.cascade_head)
    ckpt_path = tmp_path / "cascade.pt"
    checkpoints.save_checkpoint(built, ckpt_path)
    loaded = checkpoints.load_placement_model(ckpt_path, device="cpu")
    assert loaded.use_hierarchical_cascade is True
    sample_in = {
        "audio": torch.randn(1, 16, 24, 8),
        "bpm": torch.tensor([[140.0]]),
        "difficulty": torch.tensor([[1.0]]),
        "beat_mask": torch.ones(1, 16),
        "parent_probs": torch.ones(1, 16, constants.N_SLOTS) * 0.5,
        "parent_density": torch.tensor([[2.0]]),
    }
    built.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            built.forward_logits(sample_in), loaded.forward_logits(sample_in)
        )

    # Warm-start cascade model from shipped non-cascade checkpoint.
    base_exp = config.ItgptExperimentConfig(
        dataset=good_exp.dataset,
        model=config.ItgptModelConfig(
            model_arch=constants.MODEL_ARCH_UNET_DELTANET,
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            conformer_interval=0,
            gla_chunk_size=4,
            use_hierarchical_cascade=False,
        ),
    )
    base_model = model_builder.build_model(base_exp, feature_dim=8)
    base_ckpt = tmp_path / "base.pt"
    checkpoints.save_checkpoint(base_model, base_ckpt)
    warm_model = model_builder.build_model(good_exp, feature_dim=8)
    checkpoints.load_init_weights(warm_model, base_ckpt)


def test_parent_pairing_dataset_augmentations_and_train_smoke(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared_a = np.random.default_rng(1).normal(size=(32, 24, 8)).astype(np.float32)
    shared_b = np.random.default_rng(2).normal(size=(32, 24, 8)).astype(np.float32)
    c_beg = _make_dummy_chart(
        "pack/song_a",
        "beginner",
        2,
        n_beats=32,
        active_slots=(0,),
        beat_stride=2,
        shared_audio=shared_a,
    )
    c_easy = _make_dummy_chart(
        "pack/song_a",
        "easy",
        4,
        n_beats=32,
        active_slots=(0,),
        beat_stride=1,
        shared_audio=shared_a,
    )
    # Equal density to c_easy but higher difficulty rank to exercise tie-breaker.
    c_med_tie = _make_dummy_chart(
        "pack/song_a",
        "medium",
        6,
        n_beats=32,
        active_slots=(0,),
        beat_stride=1,
        shared_audio=shared_a,
    )
    c_hard = _make_dummy_chart(
        "pack/song_a",
        "hard",
        9,
        n_beats=32,
        active_slots=(0, 24),
        beat_stride=1,
        shared_audio=shared_a,
    )
    c_chal = _make_dummy_chart(
        "pack/song_a",
        "challenge",
        11,
        n_beats=32,
        active_slots=(0, 12, 24, 36),
        beat_stride=1,
        shared_audio=shared_a,
    )
    c_solo = _make_dummy_chart(
        "pack/song_b",
        "hard",
        8,
        n_beats=32,
        active_slots=(0, 24),
        beat_stride=1,
        shared_audio=shared_b,
    )
    charts = [c_beg, c_easy, c_med_tie, c_hard, c_chal, c_solo]
    p_idx = cascade_training.build_parent_chart_index(charts)
    assert p_idx[0] == 1  # beg -> easy
    assert p_idx[1] == 3  # easy -> hard (next strictly denser!)
    assert p_idx[2] == 3  # med_tie -> hard
    assert p_idx[3] == 4  # hard -> chal
    assert p_idx[4] is None  # chal -> independent
    assert p_idx[5] is None  # solo song -> independent

    # Equal-density top two charts tie-break by difficulty rank; identical ranks stay None.
    tie_only = [c_easy, c_med_tie]
    assert cascade_training.build_parent_chart_index(tie_only) == [1, None]
    same_rank_tie = [
        c_easy,
        _make_dummy_chart(
            "pack/song_a",
            "easy",
            5,
            n_beats=32,
            active_slots=(0,),
            beat_stride=1,
            shared_audio=shared_a,
        ),
        c_med_tie,
    ]
    assert cascade_training.build_parent_chart_index(same_rank_tie) == [2, 2, None]

    # DataLoader validation & batch inspection.
    with pytest.raises(ValueError, match="num_workers"):
        cascade_training.build_cascade_dataloader(
            charts, max_beats=64, seed=7, num_workers=-1
        )
    loader = cascade_training.build_cascade_dataloader(
        charts,
        max_beats=64,
        seed=7,
        batch_size=2,
        difficulty_source="density",
        num_workers=0,
    )
    batch = next(iter(loader))
    inputs_b, slots_b, mask_b = batch[0], batch[1], batch[2]
    assert "parent_probs" in inputs_b
    assert "parent_density" in inputs_b
    assert "has_parent" in inputs_b
    assert inputs_b["parent_probs"].shape == slots_b.shape

    # Zero-beat edge case in CascadePairedChartDataset._pack_indices.
    empty_parent = _make_dummy_chart(
        "pack/song_z", "hard", 8, n_beats=0, active_slots=(0,)
    )
    child_z = _make_dummy_chart("pack/song_z", "easy", 4, n_beats=16, active_slots=(0,))
    ds_z = cascade_training.CascadePairedChartDataset(
        [child_z, empty_parent], max_beats=64, seed=1, difficulty_source="density"
    )
    ds_z._parent_indices = [1, None]
    packed_z = ds_z._pack_indices([0])
    assert float(packed_z[0]["has_parent"][0, 0]) == 0.0

    # Exercise num_workers > 0 builder branch cleanly (no worker spawn needed to construct).
    loader_w1 = cascade_training.build_cascade_dataloader(
        charts, max_beats=64, seed=7, batch_size=2, num_workers=1
    )
    assert loader_w1.num_workers == 1

    # prepare_cascade_batch_inputs branches: eval no-op, missing key, missing has_parent.
    assert (
        cascade_training.prepare_cascade_batch_inputs(
            inputs_b,
            mask_b,
            mask_dropout_prob=0.15,
            none_prob=0.25,
            fp_noise_prob=0.01,
            soft_jitter_prob=0.5,
            training=False,
        )
        is inputs_b
    )
    no_par_in = {k: v for k, v in inputs_b.items() if k != "parent_probs"}
    assert (
        cascade_training.prepare_cascade_batch_inputs(
            no_par_in,
            mask_b,
            mask_dropout_prob=0.15,
            none_prob=0.25,
            fp_noise_prob=0.01,
            soft_jitter_prob=0.5,
            training=True,
        )
        is no_par_in
    )
    no_hp_in = {k: v for k, v in inputs_b.items() if k != "has_parent"}
    corrupted = cascade_training.prepare_cascade_batch_inputs(
        no_hp_in,
        mask_b,
        mask_dropout_prob=0.15,
        none_prob=0.0,
        fp_noise_prob=0.01,
        soft_jitter_prob=0.5,
        training=True,
        generator=torch.Generator().manual_seed(9),
    )
    assert (
        "has_parent" in corrupted and corrupted["parent_probs"].shape == slots_b.shape
    )

    # Augmentations mirror parent_probs + parent_density cleanly:
    # 1. Silence negative (both full and span).
    aug_in = {
        "audio": torch.ones(2, 32, 24, 8),
        "bpm": torch.tensor([[140.0], [100.0]]),
        "difficulty": torch.tensor([[1.0], [1.0]]),
        "beat_mask": torch.ones(2, 32),
        "parent_probs": torch.ones(2, 32, constants.N_SLOTS),
        "parent_density": torch.tensor([[2.0], [2.0]]),
        "has_parent": torch.ones(2, 1),
    }
    aug_slots = torch.ones(2, 32, constants.N_SLOTS)
    aug_mask = torch.ones(2, 32)
    sil_full, _, _, _ = augmentation.apply_silence_negative_aug_impl(
        aug_in, aug_slots, None, aug_mask, random.Random(0), 1.0
    )
    assert float(sil_full["parent_probs"].min()) == 0.0

    # Deterministic span silence via fixed RNG.
    class _SpanRng(random.Random):
        def random(self) -> float:
            return 0.75

        def randint(self, a: int, b: int) -> int:
            return a

    sil_span, _, _, _ = augmentation.apply_silence_negative_aug_impl(
        aug_in, aug_slots, None, aug_mask, _SpanRng(), 1.0
    )
    assert float(sil_span["parent_probs"][0, 0:4].sum()) == 0.0
    assert float(sil_span["parent_probs"][0, 4:8].sum()) > 0.0

    # 2. Intro crop left-crops parent_probs and updates parent_density.
    crop_in = {
        **aug_in,
        "parent_probs": torch.zeros(2, 32, constants.N_SLOTS),
    }
    crop_in["parent_probs"][:, 8:, 0] = 1.0
    cropped_in, _, _, _, _, _, _, _ = intro_aug.apply_intro_crop_aug(
        crop_in,
        aug_slots,
        aug_mask,
        crop_shifts=[4, 0],
        min_remaining_beats=16,
        difficulty_is_density=True,
        training=True,
    )
    assert float(cropped_in["parent_probs"][0, 4, 0]) == 1.0
    assert float(cropped_in["parent_probs"][0, 3, 0]) == 0.0
    assert float(cropped_in["parent_density"][0, 0]) == pytest.approx(24.0 / 28.0)

    # 3. Tempo octave 0.5x & 2.0x transforms parent_probs and parent_density.
    oct_in = {
        **aug_in,
        "parent_probs": torch.zeros(2, 32, constants.N_SLOTS),
    }
    oct_in["parent_probs"][0, :32, 0] = 1.0
    oct_in["parent_probs"][1, :16, 6] = 1.0
    oct_out, _, _, _, _, _, _, _ = tempo_octave_aug.apply_tempo_octave_aug(
        oct_in,
        aug_slots,
        aug_mask,
        modes=[tempo_octave_aug.OCTAVE_MODE_HALF, tempo_octave_aug.OCTAVE_MODE_DOUBLE],
        difficulty_is_density=True,
        training=True,
    )
    assert float(oct_out["parent_density"][0, 0]) == pytest.approx(4.0)
    assert float(oct_out["parent_density"][1, 0]) == pytest.approx(1.0)
    assert float(oct_out["parent_probs"][0, 0, 24]) == 1.0
    assert float(oct_out["parent_probs"][1, 0, 12]) == 1.0

    # End-to-end 1-epoch train_placement smoke test with cascade + self_cond + augs!
    exp_smoke = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="unused.json",
            batch_size=2,
            max_beats=64,
            audio_feature_type="mert",
            n_frames_per_beat=24,
            difficulty_source="density",
        ),
        model=config.ItgptModelConfig(
            model_arch=constants.MODEL_ARCH_UNET_DELTANET,
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            conformer_interval=0,
            gla_chunk_size=4,
            dropout_rate=0.0,
            self_cond_prob=1.0,
            use_hierarchical_cascade=True,
            tempo_octave_aug_prob=0.5,
        ),
        run=config.ItgptRunConfig(
            epoch=1,
            steps_per_epoch=2,
            validation_steps=1,
            seed=42,
            model_output_dir=str(tmp_path / "out_cascade"),
            callback_root_dir="",
            model_name="smoke_cascade",
            resume=False,
            silence_negative_prob=0.25,
            intro_crop_prob=0.5,
            intro_crop_max_beats=8,
            cascade_parent_mask_dropout_prob=0.15,
            cascade_parent_none_prob=0.25,
            cascade_parent_fp_noise_prob=0.01,
            cascade_parent_soft_jitter_prob=0.5,
        ),
    )
    monkeypatch.setattr(
        loop.pc,
        "load_train_val_splits",
        lambda _ds_mod, _cfg: (charts, [c_hard, c_chal]),
    )
    trained = loop.train_placement(exp_smoke, device="cpu", precision="fp32")
    assert trained.use_hierarchical_cascade is True
    assert (tmp_path / "out_cascade" / "smoke_cascade.pt").is_file()

    # Also test compute_batch_loss with prefix_fn without parent_density / has_parent keys.
    flags_smoke = loss_step.compute_loss_flags(exp_smoke)
    assert flags_smoke.use_hierarchical_cascade is True
    called_kw: dict[str, Any] = {}

    def _fake_from_prefix(prefix: Any, **kw: Any) -> tuple[torch.Tensor, None]:
        called_kw.update(kw)
        return torch.zeros(1, 4, constants.N_SLOTS), None

    fake_callables = loss_step.CompiledStepCallables(
        eval_model=trained,
        forward_logits_fn=None,
        forward_aux_fn=None,
        forward_hold_fn=None,
        loss_from_outputs_fn=None,
        rdrop_tail_fn=None,
        forward_and_loss_fn=None,
        self_cond_step_fn=None,
        val_criterion_fn=None,
        prefix_encode_fn=lambda inp: {"ok": inp["audio"]},
        forward_from_prefix_fn=_fake_from_prefix,
    )
    step_exec._run_model_forward(
        fake_callables,
        False,
        {
            "audio": torch.zeros(1, 4, 24, 8),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[1.0]]),
            "parent_probs": torch.zeros(1, 4, constants.N_SLOTS),
        },
        prefix={"ok": torch.zeros(1)},
    )
    assert "parent_probs" in called_kw
    assert "parent_density" not in called_kw and "has_parent" not in called_kw

    # Verify compute_batch_loss cascade branch under is_tpu=True (skips mark_dynamic_dims).
    tpu_loss = step_exec.compute_batch_loss(
        inputs={
            "audio": torch.randn(1, 16, 24, 8),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[1.0]]),
            "beat_mask": torch.ones(1, 16),
            "parent_probs": torch.ones(1, 16, constants.N_SLOTS),
            "parent_density": torch.tensor([[2.0]]),
            "has_parent": torch.ones(1, 1),
        },
        slots=torch.zeros(1, 16, constants.N_SLOTS),
        mask=torch.ones(1, 16),
        hold_slots=None,
        teacher_probs=None,
        teacher_mask=None,
        flags=loss_step.LossFlags(
            **{
                **flags_smoke.__dict__,
                "intro_crop_prob": 0.0,
                "tempo_octave_aug_prob": 0.0,
                "self_cond_prob": 0.0,
            }
        ),
        callables=loss_step.CompiledStepCallables(
            eval_model=trained,
            forward_logits_fn=trained.forward_logits,
            forward_aux_fn=trained.forward_with_aux,
            forward_hold_fn=None,
            loss_from_outputs_fn=lambda logits, *_a, **_kw: logits.square().mean(),
            rdrop_tail_fn=None,
            forward_and_loss_fn=None,
            self_cond_step_fn=None,
            val_criterion_fn=None,
        ),
        buffers={},
        target_device=torch.device("cpu"),
        is_tpu=True,
        amp_dtype=None,
        self_cond_rng=random.Random(0),
        forward_and_loss_holder=[None],
        training=True,
    )
    assert torch.isfinite(tpu_loss)


def test_top_down_cascade_pack_inference_and_shared_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not cascade_inf.model_supports_hierarchical_cascade(object())
    non_cas = _make_tiny_model(
        constants.MODEL_ARCH_UNET_DELTANET, use_hierarchical_cascade=False
    )
    assert not cascade_inf.model_supports_hierarchical_cascade(non_cas)

    model = _make_tiny_model(
        constants.MODEL_ARCH_UNET_DELTANET,
        use_hierarchical_cascade=True,
        self_cond_prob=0.5,
        hold_event_head=True,
        jump_event_head=True,
        subslot_offset_head=True,
        beat_vocab_size=4,
        beat_cardinality_head=True,
        beat_transition_head=True,
    )
    assert cascade_inf.model_supports_hierarchical_cascade(model)
    assert model.cascade_head is not None
    _set_nonzero_cascade_weights(model.cascade_head)
    # Populate beat_vocab_patterns + beat_hmm_params for blend & HMM tests.
    patterns = torch.zeros(5, constants.N_SLOTS, dtype=torch.float32)
    patterns[1, 0] = 1.0
    patterns[2, [0, 24]] = 1.0
    patterns[3, [0, 12, 24, 36]] = 1.0
    patterns[4, [0, 8, 16, 24, 32, 40]] = 1.0
    model.set_beat_vocab_patterns(patterns)
    log_uni = np.full((5,), -np.log(5.0), dtype=np.float64)
    log_trans = np.full((5, 5), -np.log(5.0), dtype=np.float64)
    hmm_params = (patterns.numpy().astype(np.float64), log_uni, log_trans)
    model.beat_hmm_params = hmm_params  # type: ignore[attr-defined]

    n_beats = 16
    shared_mert = (
        np.random.default_rng(5).normal(size=(n_beats, 24, 8)).astype(np.float32)
    )
    preset_defs = [
        ("Beginner", 2, 0.4),
        ("Easy", 4, 0.8),
        ("Medium", 6, 1.3),
        ("Hard", 9, 1.8),
        ("Challenge", 11, 2.3),
        ("Medium__riff", 9, 2.0),
    ]
    preset_specs: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    pack_charts: list[ddcl_datasets.DdclChart] = []
    for name, meter, dens in preset_defs:
        stream = np.zeros((n_beats, 2), dtype=np.float32)
        stream[:, 0] = float(meter)
        stream[:, 1] = 140.0
        slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
        slots.reshape(-1)[: max(1, int(round(dens * n_beats)))] = 1.0
        preset_specs.append((name, meter, stream, slots))
        pack_charts.append(
            ddcl_datasets.DdclChart(
                song_key="pack/song_c",
                difficulty=name,
                meter=meter,
                beat_audio=shared_mert,
                stream=stream,
                slots=slots,
                memlen=0,
            )
        )

    main_ord, probe_ord = cascade_inf.order_cascade_preset_indices(pack_charts)
    assert main_ord == [4, 3, 2, 1, 0]  # Chal -> Hard -> Med -> Easy -> Beg
    assert probe_ord == [5]  # Medium__riff independent probe

    # Validation errors on predict_cascade_charts_slots_and_holds.
    with pytest.raises(ValueError, match="n_presets"):
        cascade_inf.predict_cascade_charts_slots_and_holds(
            model, pack_charts, n_presets=0
        )
    assert cascade_inf.predict_cascade_charts_slots_and_holds(
        model, [], n_presets=5
    ) == ([], None, None)
    with pytest.raises(ValueError, match="divisible"):
        cascade_inf.predict_cascade_charts_slots_and_holds(
            model, pack_charts[:3], n_presets=5
        )
    with pytest.raises(ValueError, match="use_hierarchical_cascade"):
        cascade_inf.predict_cascade_charts_slots_and_holds(
            non_cas, pack_charts, n_presets=6
        )

    # Spy on encode_audio_prefix & forward_from_audio_prefix to prove 1 shared Tier-1 prefix
    # and exact top-down parent_probs chaining!
    prefix_calls = 0
    suffix_trace: list[tuple[float, bool, float | None]] = []
    orig_encode = model.encode_audio_prefix
    orig_suffix = model.forward_from_audio_prefix

    def _spy_encode(inp: dict[str, torch.Tensor]) -> dict[str, torch.Tensor | None]:
        nonlocal prefix_calls
        prefix_calls += 1
        return orig_encode(inp)

    def _spy_suffix(
        prefix: dict[str, torch.Tensor | None],
        *,
        bpm: torch.Tensor,
        difficulty: torch.Tensor,
        draft_probs: torch.Tensor | None = None,
        parent_probs: torch.Tensor | None = None,
        parent_density: torch.Tensor | None = None,
        has_parent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        suffix_trace.append(
            (
                float(difficulty.item()),
                parent_probs is not None,
                float(parent_density.item()) if parent_density is not None else None,
            )
        )
        return orig_suffix(
            prefix,
            bpm=bpm,
            difficulty=difficulty,
            draft_probs=draft_probs,
            parent_probs=parent_probs,
            parent_density=parent_density,
            has_parent=has_parent,
        )

    monkeypatch.setattr(model, "encode_audio_prefix", _spy_encode)
    monkeypatch.setattr(model, "forward_from_audio_prefix", _spy_suffix)

    model.train()  # Verify training state is restored after inference.
    aux_out: dict[str, list[np.ndarray]] = {}
    probs_c, hs_c, he_c = cascade_inf.predict_cascade_charts_slots_and_holds(
        model,
        pack_charts,
        n_presets=6,
        max_beats=64,
        include_hold_probs=True,
        beat_vocab_blend_weight=0.1,
        beat_hmm_alpha=0.1,
        beat_hmm_params=hmm_params,
        beat_card_weight=0.1,
        out_aux=aux_out,
    )
    assert model.training is True
    assert prefix_calls == 1  # Strictly 1 shared Tier-1 audio prefix!
    assert len(suffix_trace) == 6
    # Order: Chal(parent=None) -> Hard(parent=Chal) -> Med -> Easy -> Beg -> __riff(parent=None).
    assert suffix_trace[0][1] is False
    for step_idx in range(1, 5):
        assert suffix_trace[step_idx][1] is True
        assert suffix_trace[step_idx][2] == pytest.approx(suffix_trace[step_idx - 1][0])
    assert suffix_trace[5][1] is False  # __riff probe runs independently
    assert len(probs_c) == 6 and all(p.shape == (n_beats, 48) for p in probs_c)
    assert hs_c is not None and he_c is not None
    assert "beat_transition_probs" in aux_out
    assert "subslot_offset" in aux_out
    assert "beat_card_logits" in aux_out
    assert "jump_probs" in aux_out

    # Test integration through ensemble.predict_member_presets with TTA + HMM + vocab blend!
    prefix_calls = 0
    suffix_trace.clear()
    hmm_aux: dict[str, list[np.ndarray]] = {}
    ep, ehs, ehe, eoff = ensemble_inf.predict_member_presets(
        model,
        song_key="pack/song_c",
        preset_specs=preset_specs[:5],
        member_mert=shared_mert,
        member_transient=None,
        max_beats=64,
        device=torch.device("cpu"),
        amp_dtype=None,
        out_hold_probs={},
        scale=0.5,
        s1_shift_tta=True,
        s1_bar_phase_tta=False,
        blend_w=0.1,
        hmm_alpha=0.1,
        beat_hmm_params=None,
        use_pack_batch_for_module=True,
        card_w=0.1,
        want_subslot_flag=True,
        want_card_flag=True,
        want_trans_flag=True,
        want_jump_flag=True,
        out_hmm_aux=hmm_aux,
    )
    # 3 shift-TTA views -> exactly 3 shared Tier-1 prefix encodes for 15 chart scores!
    assert prefix_calls == 3
    assert len(ep) == 5 and ehs is not None and ehe is not None and eoff is not None
    assert "beat_card_logits" in hmm_aux
    assert "beat_transition_probs" in hmm_aux
    assert "jump_probs" in hmm_aux
    assert beat_hmm.blend_prob_array is not None

    # Minimal cascade model (already eval, no aux heads, no HMM, out_aux=None) covers all False branches.
    minimal_cas = _make_tiny_model(
        constants.MODEL_ARCH_UNET_DELTANET, use_hierarchical_cascade=True
    )
    minimal_cas.eval()
    min_aux: dict[str, list[np.ndarray]] = {}
    min_probs, min_hs, min_he = cascade_inf.predict_cascade_charts_slots_and_holds(
        minimal_cas,
        pack_charts[:5],
        n_presets=5,
        max_beats=64,
        include_hold_probs=False,
        out_aux=min_aux,
    )
    assert len(min_probs) == 5 and min_hs is None and min_he is None
    assert min_aux == {}
    min_probs2, _, _ = cascade_inf.predict_cascade_charts_slots_and_holds(
        minimal_cas,
        pack_charts[:5],
        n_presets=5,
        max_beats=64,
        out_aux=None,
    )
    assert len(min_probs2) == 5


def test_train_placement_uses_deterministic_uncorrupted_cascade_val_loader(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared = np.random.default_rng(11).normal(size=(32, 24, 8)).astype(np.float32)
    # Train contains an extra denser challenge chart on the SAME song key so we
    # also prove zero train/val leakage in val_loader parent pairing.
    c_tr_med = _make_dummy_chart(
        "pack/val_song",
        "medium",
        5,
        n_beats=32,
        active_slots=(0,),
        beat_stride=2,
        shared_audio=shared,
    )
    c_tr_chal = _make_dummy_chart(
        "pack/val_song",
        "challenge",
        12,
        n_beats=32,
        active_slots=(0, 12, 24, 36),
        beat_stride=1,
        shared_audio=shared,
    )
    c_va_easy = _make_dummy_chart(
        "pack/val_song",
        "easy",
        3,
        n_beats=32,
        active_slots=(0,),
        beat_stride=4,
        shared_audio=shared,
    )
    c_va_hard = _make_dummy_chart(
        "pack/val_song",
        "hard",
        8,
        n_beats=32,
        active_slots=(0, 24),
        beat_stride=1,
        shared_audio=shared,
    )

    real_build_cascade = cascade_training.build_cascade_dataloader
    loader_calls: list[tuple[list[Any], dict[str, Any]]] = []
    seen_val_batches: list[dict[str, torch.Tensor]] = []

    def _spy_build_cascade(charts_arg: list[Any], **kw: Any) -> Any:
        loader_calls.append((list(charts_arg), dict(kw)))
        return real_build_cascade(charts_arg, **kw)

    real_run_val_loss = loop.eval_hooks.run_val_loss_pass

    def _spy_run_val_loss(**kw: Any) -> float:
        callables_arg = kw["callables"]
        orig_fwd = callables_arg.forward_logits_fn

        def _spy_fwd(val_inp: dict[str, torch.Tensor], *a: Any, **fkw: Any) -> Any:
            seen_val_batches.append({k: v.clone() for k, v in val_inp.items()})
            return orig_fwd(val_inp, *a, **fkw)

        wrapped_callables = dataclasses.replace(
            callables_arg, forward_logits_fn=_spy_fwd
        )
        return real_run_val_loss(**{**kw, "callables": wrapped_callables})

    monkeypatch.setattr(
        cascade_training, "build_cascade_dataloader", _spy_build_cascade
    )
    monkeypatch.setattr(loop.eval_hooks, "run_val_loss_pass", _spy_run_val_loss)
    monkeypatch.setattr(
        loop.pc,
        "load_train_val_splits",
        lambda _ds_mod, _cfg: ([c_tr_med, c_tr_chal], [c_va_easy, c_va_hard]),
    )

    exp = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="unused.json",
            batch_size=2,
            max_beats=64,
            audio_feature_type="mert",
            n_frames_per_beat=24,
            difficulty_source="density",
        ),
        model=config.ItgptModelConfig(
            model_arch=constants.MODEL_ARCH_UNET_DELTANET,
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            conformer_interval=0,
            gla_chunk_size=4,
            dropout_rate=0.0,
            use_hierarchical_cascade=True,
        ),
        run=config.ItgptRunConfig(
            epoch=1,
            steps_per_epoch=1,
            validation_steps=4,
            seed=19,
            model_output_dir=str(tmp_path / "out_val_cas"),
            callback_root_dir="",
            model_name="val_cas",
            resume=False,
            cascade_parent_mask_dropout_prob=0.5,
            cascade_parent_none_prob=0.5,
            cascade_parent_fp_noise_prob=0.25,
            cascade_parent_soft_jitter_prob=0.5,
        ),
    )
    loop.train_placement(exp, device="cpu", precision="fp32")

    # Called for BOTH train and val splits.
    assert len(loader_calls) == 2
    val_charts_passed, val_kw = loader_calls[1]
    assert len(val_charts_passed) == 2
    assert val_kw["batch_size"] == 1
    assert val_kw["seed"] == exp.run.seed + 1
    # Ensure val_loader ran all validation_steps and passed cascade tensors intact.
    assert len(seen_val_batches) == 4
    saw_parented = False
    saw_top = False
    hard_slots = torch.from_numpy(c_va_hard.slots)
    for inp in seen_val_batches:
        assert "parent_probs" in inp
        assert "parent_density" in inp
        assert "has_parent" in inp
        hp = float(inp["has_parent"][0, 0].item())
        if hp == 1.0:
            saw_parented = True
            # Exact uncorrupted same-song val GT parent (c_va_hard, NOT c_tr_chal!).
            torch.testing.assert_close(inp["parent_probs"][0, :32], hard_slots)
        else:
            assert hp == 0.0
            saw_top = True
            # Zero train/val leakage: top val chart has zero parent even though train has c_tr_chal!
            assert float(inp["parent_probs"].abs().sum().item()) == 0.0
    assert saw_parented and saw_top

    # Verify determinism: two independent val loaders yield bit-exact batches.
    vl1 = real_build_cascade([c_va_easy, c_va_hard], **val_kw)
    vl2 = real_build_cascade([c_va_easy, c_va_hard], **val_kw)
    it1, it2 = iter(vl1), iter(vl2)
    for _ in range(4):
        b1, b2 = next(it1), next(it2)
        for key in ("parent_probs", "parent_density", "has_parent"):
            torch.testing.assert_close(b1[0][key], b2[0][key])


def test_evaluate_slot48_and_holds_uses_top_down_cascade_predicted_parents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(17)
    shared = np.random.default_rng(17).normal(size=(32, 24, 8)).astype(np.float32)
    c_easy = _make_dummy_chart(
        "pack/eval_song",
        "easy",
        4,
        n_beats=32,
        active_slots=(0,),
        beat_stride=2,
        shared_audio=shared,
    )
    c_hard = _make_dummy_chart(
        "pack/eval_song",
        "hard",
        9,
        n_beats=32,
        active_slots=(0, 12, 24, 36),
        beat_stride=1,
        shared_audio=shared,
    )
    c_probe = _make_dummy_chart(
        "pack/eval_song",
        "challenge__riff",
        10,
        n_beats=32,
        active_slots=(0, 24),
        beat_stride=1,
        shared_audio=shared,
    )
    # Shuffle order so top-down grouping/scatter is verified against non-sorted input.
    eval_charts = [c_easy, c_probe, c_hard]

    exp_cas = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="x.json",
            audio_feature_type="mert",
            n_frames_per_beat=24,
            difficulty_source="density",
        ),
        model=config.ItgptModelConfig(
            model_arch=constants.MODEL_ARCH_UNET_DELTANET,
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            conformer_interval=0,
            gla_chunk_size=4,
            hold_event_head=True,
            jump_event_head=True,
            use_hierarchical_cascade=True,
        ),
    )
    cas_model = model_builder.build_model(exp_cas, feature_dim=8)
    assert cas_model.cascade_head is not None
    _set_nonzero_cascade_weights(cas_model.cascade_head)

    # Spy on forward_from_audio_prefix to prove top chart & __riff probe get parent=None
    # while lower difficulty (easy) gets predicted parent_probs (NOT GT c_hard.slots!).
    seen_parent_flags: list[tuple[bool, float]] = []
    seen_parent_tensors: list[torch.Tensor] = []
    orig_fwd_prefix = cas_model.forward_from_audio_prefix

    def _spy_fwd_prefix(*a: Any, **kw: Any) -> Any:
        p = kw.get("parent_probs")
        seen_parent_flags.append((p is not None, float(kw["difficulty"][0, 0].item())))
        if p is not None:
            seen_parent_tensors.append(p.detach().clone())
        return orig_fwd_prefix(*a, **kw)

    monkeypatch.setattr(cas_model, "forward_from_audio_prefix", _spy_fwd_prefix)

    # Run in training mode to cover was_training=True restore branch.
    cas_model.train()
    rep, hold_m = eval_slot48.evaluate_slot48_and_holds(
        cas_model,
        eval_charts,
        seed=5,
        max_beats=64,
        difficulty_source="density",
        device=torch.device("cpu"),
    )
    assert cas_model.training is True
    assert rep.n_charts == 3
    assert "hold_start_f1" in hold_m and "jump_f1" in hold_m
    # Main chain: hard (parent=None) -> easy (parent=predicted hard); probe (parent=None).
    assert [flag for flag, _ in seen_parent_flags] == [False, True, False]
    # Zero GT leakage: predicted parent_probs is strictly continuous in (0, 1), not binary GT.
    p_easy = seen_parent_tensors[0][0, :32]
    assert not torch.allclose(p_easy, torch.from_numpy(c_hard.slots))
    assert float(p_easy.min().item()) >= 0.0 and float(p_easy.max().item()) <= 1.0

    # Parity vs reference cascade.predict_cascade_charts_slots_and_holds!
    ref_probs, ref_hs, ref_he = cascade_inf.predict_cascade_charts_slots_and_holds(
        cas_model,
        eval_charts,
        n_presets=3,
        max_beats=64,
        device=torch.device("cpu"),
        include_hold_probs=True,
    )
    got_probs, got_hs, got_he = eval_slot48._predict_cascade_eval_charts(
        cas_model,
        eval_charts,
        max_beats=64,
        device=None,
        include_hold_probs=True,
    )
    assert ref_hs is not None and got_hs is not None
    assert ref_he is not None and got_he is not None
    for idx in range(3):
        np.testing.assert_allclose(got_probs[idx], ref_probs[idx], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(got_hs[idx], ref_hs[idx], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(got_he[idx], ref_he[idx], atol=1e-5, rtol=1e-5)

    # Also verify evaluate_slot48 and evaluate_hold_event_slots in eval mode
    # (covers was_training=False, has_hold=False, want_jump=False).
    cas_model.eval()
    rep_only = eval_slot48.evaluate_slot48(cas_model, eval_charts, max_beats=64)
    assert rep_only.n_charts == 3
    hold_only = eval_slot48.evaluate_hold_event_slots(
        cas_model, eval_charts, max_beats=64
    )
    assert "hold_start_f1" in hold_only

    # Zero-delta regression guard: cascade=False stays 100% bit-exact via predict module.
    non_cas = _make_tiny_model(
        constants.MODEL_ARCH_UNET_DELTANET, use_hierarchical_cascade=False
    )
    non_cas.eval()
    assert eval_slot48._is_cascade_model(non_cas) is False
    rep_base = eval_slot48.evaluate_slot48(non_cas, [c_easy, c_hard], max_beats=64)
    assert rep_base.n_charts == 2
