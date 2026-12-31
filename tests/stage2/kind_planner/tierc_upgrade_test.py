from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from torch.nn import functional as fn

from stepcovnet.core import hold_duration
from stepcovnet.stage2 import kind_planner as kp
from stepcovnet.stage2.kind_planner import aug as kpa
from stepcovnet.stage2.kind_planner import backbones
from stepcovnet.stage2.kind_planner import features as kpf
from stepcovnet.stage2.kind_planner import train_cli as cli
from stepcovnet.stage2.kind_planner import training_extras as kpe


def _make_rhythm(n: int, dt_beat: float = 0.5, dt_sec: float = 0.25) -> np.ndarray:
    r = np.zeros((n, kpf.RHYTHM_FEATURE_DIM), dtype=np.float32)
    r[:, kpa.COL_DT_PREV_B] = dt_beat / kpa.DT_BEAT_CLIP
    r[:, kpa.COL_DT_NEXT_B] = dt_beat / kpa.DT_BEAT_CLIP
    log_b = float(np.log1p(dt_beat * kpa.DT_BEAT_LOG_SCALE) / kpa.DT_LOG_DIV)
    log_s = float(np.log1p(dt_sec * kpa.DT_SEC_LOG_SCALE) / kpa.DT_LOG_DIV)
    r[:, kpa.COL_LOG_DT_PREV_B] = log_b
    r[:, kpa.COL_LOG_DT_NEXT_B] = log_b
    r[:, kpa.COL_LOG_DT_PREV_S] = log_s
    r[:, kpa.COL_LOG_DT_NEXT_S] = log_s
    return r


def _make_synthetic_pool(
    lengths: list[int],
    audio_paths: list[str] | None = None,
    *,
    suites: list[str] | None = None,
    with_stems: bool = False,
) -> SimpleNamespace:
    offsets: list[int] = []
    cur = 0
    for ln in lengths:
        offsets.append(cur)
        cur += ln
    total = cur
    rng = np.random.default_rng(123)
    rhythm = _make_rhythm(total, dt_beat=0.5, dt_sec=0.25)
    muq = rng.standard_normal((total, kpf.MUQ_POOLED_DIM)).astype(np.float16)
    stems = (
        rng.standard_normal((total, kpf.STEMS_POOLED_DIM)).astype(np.float16)
        if with_stems
        else np.zeros((total, kpf.STEMS_POOLED_DIM), dtype=np.float16)
    )
    kind = np.zeros((total,), dtype=np.int64)
    hact = np.zeros((total,), dtype=np.float32)
    is_jmp = np.zeros((total,), dtype=np.float32)
    charts: list[kpf.ChartMeta] = []
    for i, ln in enumerate(lengths):
        off = offsets[i]
        if ln >= 4:
            kind[off + 1] = 2
            hact[off + 1] = 1.0
            kind[off + 3] = 3
        if ln >= 2:
            is_jmp[off] = 1.0
            kind[off] = 1
        ap = (
            audio_paths[i]
            if audio_paths is not None
            else f"/tmp/data/final_data/song_{i}/a.ogg"
        )
        suite = suites[i] if suites is not None else "allpad"
        charts.append(
            kpf.ChartMeta(
                offset=off,
                length=ln,
                audio_path=ap,
                difficulty="hard",
                suite=suite,
            )
        )
    pool = SimpleNamespace(
        charts=charts,
        rhythm=rhythm,
        muq_unique=muq,
        muq_row_idx=np.arange(total, dtype=np.int32),
        stems=stems,
        accomp_hpss=None,
        spectral=None,
        kind=kind,
        hold_active=hact,
        is_jump=is_jmp,
    )
    pool.__len__ = lambda: len(charts)
    return pool


class _LenPool:
    def __init__(self, inner: SimpleNamespace) -> None:
        self.charts: list[kpf.ChartMeta] = inner.charts
        self.rhythm: np.ndarray = inner.rhythm
        self.muq_unique: np.ndarray = inner.muq_unique
        self.muq_row_idx: np.ndarray = inner.muq_row_idx
        self.stems: np.ndarray = inner.stems
        self.accomp_hpss: np.ndarray | None = inner.accomp_hpss
        self.spectral: np.ndarray | None = inner.spectral
        self.kind: np.ndarray = inner.kind
        self.hold_active: np.ndarray = inner.hold_active
        self.is_jump: np.ndarray = inner.is_jump

    def __len__(self) -> int:
        return len(self.charts)


def _as_pool(p: _LenPool) -> kpf.Stage2AChartPool:
    return cast(kpf.Stage2AChartPool, p)


def _tiny_cfg(**overrides: Any) -> kp.KindPlannerConfig:
    kw: dict[str, Any] = {
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 2,
        "ffn_mult": 2,
        "conv_kernel": 3,
        "dropout": 0.0,
        "audio_dropout": 0.0,
    }
    kw.update(overrides)
    return kp.KindPlannerConfig(**kw)


def test_legacy_conformer_state_dict_backward_compat(tmp_path: pathlib.Path) -> None:
    cfg = _tiny_cfg()
    model = kp.BidirectionalNoteKindPlanner(cfg).eval()
    keys = set(model.state_dict().keys())
    assert not any(k.startswith("style_film.") for k in keys)
    assert not any(k.startswith("hold_dur_head.") for k in keys)
    assert not any(k.startswith("bideltanet_stack.") for k in keys)
    assert any(k.startswith("blocks.") for k in keys)

    legacy_cfg = {
        k: v
        for k, v in vars(cfg).items()
        if k
        not in (
            "arch",
            "use_style_film",
            "style_cond_dropout_prob",
            "use_hold_dur_head",
            "hold_dur_num_buckets",
        )
    }
    ckpt_path = tmp_path / "legacy_conformer.pt"
    torch.save(
        {"model_cfg": legacy_cfg, "model_state_dict": model.state_dict()}, ckpt_path
    )
    kp.release_cached_kind_planners()
    loaded = kp.load_kind_planner(ckpt_path, device="cpu")
    assert loaded.cfg.arch == "conformer"
    assert not loaded.cfg.use_style_film
    assert not loaded.cfg.use_hold_dur_head

    r = torch.randn(1, 6, kpf.RHYTHM_FEATURE_DIM)
    m = torch.randn(1, 6, kpf.MUQ_POOLED_DIM)
    vm = torch.ones(1, 6, dtype=torch.bool)
    with torch.no_grad():
        out_ref = model(r, m, valid_mask=vm)
        out_ld = loaded(r, m, valid_mask=vm)
    assert set(out_ld.keys()) == {
        "kind_logits",
        "hold_active_logits",
        "is_jump_logits",
    }
    torch.testing.assert_close(out_ref["kind_logits"], out_ld["kind_logits"])
    kp.release_cached_kind_planners()


def test_backbone_validation_and_bideltanet_padding_invariance(
    tmp_path: pathlib.Path,
) -> None:
    assert backbones.validate_arch("Bi_DeltaNet") == "bi_deltanet"
    assert backbones.validate_arch(" conformer ") == "conformer"
    with pytest.raises(ValueError, match="Unsupported Stage-2A arch"):
        backbones.validate_arch("mamba")
    with pytest.raises(ValueError, match="arch='bi_deltanet' requires causal=False"):
        kp.BidirectionalNoteKindPlanner(_tiny_cfg(arch="bi_deltanet", causal=True))

    torch.manual_seed(7)
    cfg = _tiny_cfg(
        arch="bi_deltanet",
        use_style_film=True,
        style_cond_dropout_prob=0.5,
        use_hold_dur_head=True,
    )
    model = kp.BidirectionalNoteKindPlanner(cfg).eval()
    keys = set(model.state_dict().keys())
    assert any(k.startswith("bideltanet_stack.") for k in keys)
    assert any(k.startswith("style_film.") for k in keys)
    assert any(k.startswith("hold_dur_head.") for k in keys)
    assert not any(k.startswith("blocks.") for k in keys)

    # Exact tail-padding invariance with garbage values in padded tail + all-masked row
    r_full = torch.randn(3, 12, kpf.RHYTHM_FEATURE_DIM)
    m_full = torch.randn(3, 12, kpf.MUQ_POOLED_DIM)
    vm_full = torch.zeros(3, 12, dtype=torch.bool)
    vm_full[0, :5] = True
    vm_full[1, :9] = True
    # Row 2 is all-masked (length == 0)
    r_pad_garbage = r_full.clone()
    m_pad_garbage = m_full.clone()
    r_pad_garbage[0, 5:] = 999.0
    m_pad_garbage[0, 5:] = -777.0
    r_pad_garbage[1, 9:] = 1234.0
    m_pad_garbage[1, 9:] = -4321.0
    style = torch.tensor([[0.15, 0.08], [0.02, 0.25], [0.0, 0.0]])

    with torch.no_grad():
        out_unpad0 = model(
            r_full[0:1, :5],
            m_full[0:1, :5],
            valid_mask=torch.ones(1, 5, dtype=torch.bool),
            style_cond=style[0:1],
        )
        out_unpad1 = model(
            r_full[1:2, :9],
            m_full[1:2, :9],
            valid_mask=torch.ones(1, 9, dtype=torch.bool),
            style_cond=style[1:2],
        )
        out_batched = model(
            r_pad_garbage,
            m_pad_garbage,
            valid_mask=vm_full,
            style_cond=style,
        )
    for k in ("kind_logits", "hold_active_logits", "is_jump_logits", "hold_dur_logits"):
        assert torch.all(torch.isfinite(out_batched[k]))
        torch.testing.assert_close(
            out_batched[k][0, :5], out_unpad0[k][0], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            out_batched[k][1, :9], out_unpad1[k][0], atol=1e-5, rtol=1e-5
        )

    # Checkpoint save & load round-trip
    ckpt_path = tmp_path / "bideltanet.pt"
    torch.save(
        {"model_cfg": vars(cfg), "model_state_dict": model.state_dict()}, ckpt_path
    )
    kp.release_cached_kind_planners()
    reloaded = kp.load_kind_planner(ckpt_path, device="cpu")
    with torch.no_grad():
        out_rel = reloaded(
            r_full[0:1, :5],
            m_full[0:1, :5],
            valid_mask=torch.ones(1, 5, dtype=torch.bool),
        )
    assert out_rel["hold_dur_logits"].shape == (
        1,
        5,
        hold_duration.HOLD_DUR_NUM_BUCKETS,
    )
    kp.release_cached_kind_planners()


def test_style_film_dropout_and_unconditioned_eval() -> None:
    assert backbones.validate_style_cond_dropout_prob(0.0) == 0.0
    assert backbones.validate_style_cond_dropout_prob(0.5) == 0.5
    for bad in (-0.01, 1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="style_cond_dropout_prob"):
            backbones.validate_style_cond_dropout_prob(bad)

    kind = torch.tensor([[0, 2, 3, -100, 9], [0, 0, 0, 0, 0]], dtype=torch.int64)
    is_jmp = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    vm = torch.tensor([[True, True, True, False, False], [False] * 5])
    sc = backbones.compute_batch_style_cond(kind, is_jmp, vm)
    torch.testing.assert_close(sc[0], torch.tensor([1.0 / 3.0, 1.0 / 3.0]))
    torch.testing.assert_close(sc[1], torch.tensor([0.0, 0.0]))

    film = backbones.StyleFiLM(d_model=16)
    with torch.no_grad():
        film.fc2.weight.fill_(0.5)
    x = torch.randn(4, 6, 16)
    vm4 = torch.ones(4, 6, dtype=torch.bool)
    vm4[:, -2:] = False
    sc4 = torch.full((4, 2), 0.25)

    # Unconditioned (None) and zero-vector must both equal exact masked identity
    film.eval()
    out_none = film(x, vm4, None, dropout_prob=0.5)
    out_zero = film(x, vm4, torch.zeros_like(sc4), dropout_prob=0.5)
    expected_id = x * vm4.unsqueeze(-1).to(x.dtype)
    torch.testing.assert_close(out_none, expected_id)
    torch.testing.assert_close(out_zero, expected_id)

    # Conditioned eval changes valid positions
    out_cond = film(x, vm4, sc4, dropout_prob=0.5)
    assert not torch.allclose(out_cond[:, :4], expected_id[:, :4])
    assert torch.all(out_cond[:, 4:] == 0.0)

    # Training with dropout_prob=0.5 drops some rows to identity and keeps others
    film.train()
    torch.manual_seed(0)
    x_big = torch.randn(64, 3, 16)
    vm_big = torch.ones(64, 3, dtype=torch.bool)
    sc_big = torch.full((64, 2), 0.3)
    out_drop = film(x_big, vm_big, sc_big, dropout_prob=0.5)
    is_dropped = (out_drop - x_big).abs().amax(dim=(1, 2)) == 0.0
    assert 0 < int(is_dropped.sum().item()) < 64

    # Training with dropout_prob=0.0 never drops
    out_nodrop = film(x_big, vm_big, sc_big, dropout_prob=0.0)
    assert int(((out_nodrop - x_big).abs().amax(dim=(1, 2)) == 0.0).sum().item()) == 0

    # evaluate_pool stays unconditioned even with non-zero FiLM weights
    pool = _LenPool(_make_synthetic_pool([5, 6]))
    model = kp.BidirectionalNoteKindPlanner(
        _tiny_cfg(use_style_film=True, style_cond_dropout_prob=0.5)
    ).eval()
    with torch.no_grad():
        assert model.style_film is not None
        model.style_film.fc2.weight.fill_(2.0)
    m_orig = cli.evaluate_pool(
        model,
        _as_pool(pool),
        device=torch.device("cpu"),
        use_stems48=False,
        amp_dtype=torch.float32,
    )
    pool.kind[:] = 2
    m_changed = cli.evaluate_pool(
        model,
        _as_pool(pool),
        device=torch.device("cpu"),
        use_stems48=False,
        amp_dtype=torch.float32,
    )
    assert np.isfinite(m_orig["all"]["nll"])
    assert np.isfinite(m_changed["all"]["nll"])
    assert m_orig["all"]["pred_hs_rate"] == pytest.approx(
        m_changed["all"]["pred_hs_rate"]
    )
    assert m_orig["all"]["pred_jmp_rate"] == pytest.approx(
        m_changed["all"]["pred_jmp_rate"]
    )
    # Verify logits are independent of pool kind/is_jump
    with torch.no_grad():
        r0 = torch.from_numpy(pool.rhythm[:5])[None]
        muq0 = torch.from_numpy(pool.muq_unique[:5].astype(np.float32))[None]
        v0 = torch.ones(1, 5, dtype=torch.bool)
        torch.testing.assert_close(
            model(r0, muq0, valid_mask=v0)["kind_logits"],
            model(r0, muq0, valid_mask=v0, style_cond=torch.zeros(1, 2))["kind_logits"],
        )


def test_torch_compile_fullgraph_tierc_models() -> None:
    for arch in ("conformer", "bi_deltanet"):
        model = kp.BidirectionalNoteKindPlanner(
            _tiny_cfg(
                arch=arch,
                use_style_film=True,
                style_cond_dropout_prob=0.5,
                use_hold_dur_head=True,
            )
        )
        compiled = torch.compile(model, fullgraph=True, dynamic=True, backend="eager")
        seq_lens = (64, 96) if arch == "bi_deltanet" else (8,)
        for seq_len in seq_lens:
            r = torch.randn(2, seq_len, kpf.RHYTHM_FEATURE_DIM)
            m = torch.randn(2, seq_len, kpf.MUQ_POOLED_DIM)
            vm = torch.ones(2, seq_len, dtype=torch.bool)
            vm[0, seq_len - 3 :] = False
            sc = torch.tensor([[0.1, 0.05], [0.2, 0.1]])

            model.eval()
            out_eager = model(r, m, valid_mask=vm, style_cond=sc)
            out_comp = compiled(r, m, valid_mask=vm, style_cond=sc)
            for k in (
                "kind_logits",
                "hold_active_logits",
                "is_jump_logits",
                "hold_dur_logits",
            ):
                torch.testing.assert_close(
                    out_comp[k], out_eager[k], atol=1e-5, rtol=1e-5
                )

        model.train()
        out_tr = compiled(r, m, valid_mask=vm, style_cond=sc)
        loss = (
            out_tr["kind_logits"].sum()
            + out_tr["hold_active_logits"].sum()
            + out_tr["is_jump_logits"].sum()
            + out_tr["hold_dur_logits"].sum()
        )
        loss.backward()


def test_source_max_weight_frac_waterfilling_and_validation() -> None:
    assert (
        kpe.extract_source_name("/abs/data/repo/data/multigenre_v2/s1/a.ogg")
        == "multigenre_v2"
    )
    assert (
        kpe.extract_source_name(r"C:\work\data\pad_expansion\s1\a.ogg")
        == "pad_expansion"
    )
    assert (
        kpe.extract_source_name("/tmp/no_marker/a.ogg", fallback_suite="allpad")
        == "allpad"
    )

    assert kpe.validate_source_max_weight_frac({}) == {}
    assert kpe.parse_source_max_weight_frac_arg("") == {}
    assert kpe.parse_source_max_weight_frac_arg({"multigenre_v2": 0.3}) == {
        "multigenre_v2": 0.3
    }
    assert kpe.parse_source_max_weight_frac_arg('{"multigenre_v2": 0.3}') == {
        "multigenre_v2": 0.3
    }

    with pytest.raises(ValueError, match="mapping"):
        kpe.validate_source_max_weight_frac("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        kpe.validate_source_max_weight_frac({" ": 0.5})
    with pytest.raises(ValueError, match="float"):
        kpe.validate_source_max_weight_frac({"mg": True})
    for bad in (0.0, -0.2, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            kpe.validate_source_max_weight_frac({"mg": bad})
    with pytest.raises(ValueError, match="object mapping"):
        kpe.parse_source_max_weight_frac_arg("[0.3]")

    charts = (
        [
            SimpleNamespace(
                audio_path=f"/x/data/multigenre_v2/s{i}/a.ogg", suite="id_mg"
            )
            for i in range(7)
        ]
        + [
            SimpleNamespace(audio_path=f"/x/data/multigenre/s{i}/a.ogg", suite="id_mg")
            for i in range(2)
        ]
        + [SimpleNamespace(audio_path="/x/data/final_data/s0/a.ogg", suite="allpad")]
    )
    w_uncapped = kpe.compute_source_max_weight_caps(charts, {})
    assert np.allclose(w_uncapped, 1.0)

    w_cap = kpe.compute_source_max_weight_caps(charts, {"multigenre_v2": 0.30})
    assert np.isclose(w_cap.sum(), len(charts))
    assert np.isclose(w_cap[:7].sum() / w_cap.sum(), 0.30)
    # Uncapped corpora keep their exact 2:1 ratio
    assert np.isclose(w_cap[7:9].sum() / w_cap[9:].sum(), 2.0)

    # Iterative multi-cap freezing (second corpus hits cap only after first freezes)
    w_multi = kpe.compute_source_max_weight_caps(
        charts, {"multigenre_v2": 0.30, "multigenre": 0.40}
    )
    assert np.isclose(w_multi[:7].sum() / w_multi.sum(), 0.30)
    assert np.isclose(w_multi[7:9].sum() / w_multi.sum(), 0.40)
    assert np.isclose(w_multi[9:].sum() / w_multi.sum(), 0.30)

    # All corpora capped with feasible sum >= 1.0 (covers early loop exit too)
    w_all = kpe.compute_source_max_weight_caps(
        charts, {"multigenre_v2": 0.50, "multigenre": 0.50, "final_data": 0.50}
    )
    assert np.isclose(w_all[:7].sum() / w_all.sum(), 0.50)
    assert np.isclose(w_all.sum(), len(charts))

    # Custom base_weights preserve within-corpus ratios
    base = np.arange(1.0, len(charts) + 1.0)
    w_bw = kpe.compute_source_max_weight_caps(
        charts, {"multigenre_v2": 0.30}, base_weights=base
    )
    assert np.isclose(w_bw.sum(), base.sum())
    assert np.isclose(w_bw[1] / w_bw[0], base[1] / base[0])

    # Validation errors
    with pytest.raises(ValueError, match="non-empty"):
        kpe.compute_source_max_weight_caps([], {"multigenre_v2": 0.3})
    with pytest.raises(ValueError, match="1D"):
        kpe.compute_source_max_weight_caps(charts, {}, base_weights=np.ones(2))
    with pytest.raises(ValueError, match="non-negative"):
        kpe.compute_source_max_weight_caps(
            charts, {}, base_weights=np.full(len(charts), -1.0)
        )
    with pytest.raises(ValueError, match="positive sum"):
        kpe.compute_source_max_weight_caps(
            charts, {}, base_weights=np.zeros(len(charts))
        )
    with pytest.raises(ValueError, match="Infeasible"):
        kpe.compute_source_max_weight_caps(
            charts, {"multigenre_v2": 0.2, "multigenre": 0.2, "final_data": 0.2}
        )

    # Sampling respects capped distribution and works in global & sharded batch builders
    rng = np.random.default_rng(42)
    draws = np.concatenate(
        [kpe.sample_weighted_chart_indices(w_cap, rng) for _ in range(400)]
    )
    mv2_frac = float(np.mean(draws < 7))
    assert 0.26 <= mv2_frac <= 0.34

    pool = _LenPool(
        _make_synthetic_pool(
            [6] * 10,
            audio_paths=[c.audio_path for c in charts],
            suites=[c.suite for c in charts],
        )
    )
    b_global = cli._build_length_sorted_batches(
        _as_pool(pool), 4, np.random.default_rng(0), sample_weights=w_cap
    )
    assert sum(len(b) for b in b_global) == len(pool)
    b_sharded = cli._build_length_sorted_batches(
        _as_pool(pool),
        2,
        np.random.default_rng(0),
        max_shard_bytes=100,
        pool_bytes=500,
        sample_weights=w_cap,
    )
    assert sum(len(b) for b in b_sharded) == len(pool)


def test_hold_dur_targets_and_hold_boundary_weights() -> None:
    assert kpe.compute_hold_dur_targets_from_kind_and_rhythm(
        np.zeros(0, dtype=np.int64),
        np.zeros((0, kpf.RHYTHM_FEATURE_DIM), dtype=np.float32),
    ).shape == (0,)

    assert (
        kpe.compute_hold_dur_targets_from_kind_and_rhythm(
            np.array([2], dtype=np.int64), _make_rhythm(1)
        )[0]
        == -100
    )
    # Single paired hold (1.0 beat), overlapping FIFO holds (1.0 & 1.5 beats), dangling hs, orphan he
    kind = np.array([3, 2, 0, 3, 2, 2, 3, 3, 2], dtype=np.int64)
    rhythm = _make_rhythm(len(kind), dt_beat=0.5, dt_sec=0.25)
    hd = kpe.compute_hold_dur_targets_from_kind_and_rhythm(kind, rhythm)
    assert hd[0] == -100  # orphan he
    assert hd[1] == hold_duration.encode_hold_duration_bucket(1.0)
    assert hd[2] == -100
    assert hd[3] == -100
    assert hd[4] == hold_duration.encode_hold_duration_bucket(1.0)
    assert hd[5] == hold_duration.encode_hold_duration_bucket(1.0)
    assert hd[8] == -100  # dangling hs

    # Hold-active-aware reset prevents chained/shared-end/dangling desync
    with pytest.raises(ValueError, match="hold_active length"):
        kpe.compute_hold_dur_targets_from_kind_and_rhythm(
            kind, rhythm, hold_active=np.zeros(2, dtype=np.float32)
        )
    # Chained hold [2, 2, 3] followed by clean single hold [2, 3]
    k_chain = np.array([2, 2, 3, 0, 0, 2, 3], dtype=np.int64)
    h_chain = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    r_chain = _make_rhythm(len(k_chain), dt_beat=0.5, dt_sec=0.25)
    hd_chain = kpe.compute_hold_dur_targets_from_kind_and_rhythm(
        k_chain, r_chain, hold_active=h_chain
    )
    assert hd_chain[0] == -100
    assert hd_chain[1] == -100
    assert hd_chain[5] == hold_duration.encode_hold_duration_bucket(0.5)

    # Staggered overlapping double hold [2, 2, 3, 3] resets at ha==0
    k_ov = np.array([2, 2, 3, 3, 0, 2, 0, 3], dtype=np.int64)
    h_ov = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float32)
    hd_ov = kpe.compute_hold_dur_targets_from_kind_and_rhythm(
        k_ov, _make_rhythm(len(k_ov), dt_beat=0.5, dt_sec=0.25), hold_active=h_ov
    )
    assert hd_ov[0] == -100 and hd_ov[1] == -100
    assert hd_ov[5] == hold_duration.encode_hold_duration_bucket(1.0)

    # Dangling start before hold-free gap never pairs with a later hold
    k_dang = np.array([2, 0, 0, 2, 3], dtype=np.int64)
    h_dang = np.array([1.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    hd_dang = kpe.compute_hold_dur_targets_from_kind_and_rhythm(
        k_dang, _make_rhythm(len(k_dang), dt_beat=0.5, dt_sec=0.25), hold_active=h_dang
    )
    assert hd_dang[0] == -100
    assert hd_dang[3] == hold_duration.encode_hold_duration_bucket(0.5)

    kpa.validate_hold_loss_weights(
        hold_start_weight=2.0, hold_end_weight=1.5, hold_active_weight=1.2
    )
    with pytest.raises(ValueError, match="hold_start_weight"):
        kpa.validate_hold_loss_weights(hold_start_weight=-0.1)
    with pytest.raises(ValueError, match="hold_end_weight"):
        kpa.validate_hold_loss_weights(hold_end_weight=float("nan"))
    with pytest.raises(ValueError, match="hold_active_weight"):
        kpa.validate_hold_loss_weights(hold_active_weight=float("inf"))

    k_t = torch.tensor([[0, 2, 0, 3, 2]])
    h_t = torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0]])
    hw = kpa.compute_hold_boundary_weights(
        k_t, h_t, hold_start_weight=3.0, hold_end_weight=2.0, hold_active_weight=1.5
    )
    torch.testing.assert_close(hw, torch.tensor([[1.0, 3.0, 1.5, 2.0, 3.0]]))


def test_kd_loading_loss_and_s1_grid_aug_alignment(tmp_path: pathlib.Path) -> None:
    kpe.validate_kd_params(
        kd_teacher_probs_path="", kd_loss_weight=0.0, kd_temperature=1.0
    )
    kpe.validate_kd_params(
        kd_teacher_probs_path="x.npz", kd_loss_weight=0.5, kd_temperature=2.0
    )
    with pytest.raises(ValueError, match="kd_loss_weight"):
        kpe.validate_kd_params(
            kd_teacher_probs_path="", kd_loss_weight=-1.0, kd_temperature=1.0
        )
    with pytest.raises(ValueError, match="kd_temperature"):
        kpe.validate_kd_params(
            kd_teacher_probs_path="", kd_loss_weight=0.0, kd_temperature=0.0
        )
    with pytest.raises(ValueError, match="kd_teacher_probs_path is required"):
        kpe.validate_kd_params(
            kd_teacher_probs_path="", kd_loss_weight=0.2, kd_temperature=1.0
        )

    probs = np.array(
        [[0.7, 0.1, 0.1, 0.1], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    vm = np.array([True, False, True], dtype=np.bool_)
    npz_p = tmp_path / "kd_probs.npz"
    np.savez(npz_p, probs=probs, valid_mask=vm)
    kd_p = kpe.load_kd_teacher_targets(npz_p, expected_steps=3)
    assert not kd_p.is_logits
    assert np.allclose(kd_p.values[2], [0.5, 0.5, 0.0, 0.0])
    assert not kd_p.valid_mask[1]

    npz_l = tmp_path / "kd_logits.npz"
    logits = np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]], dtype=np.float32)
    np.savez(npz_l, logits=logits)
    kd_l = kpe.load_kd_teacher_targets(npz_l, expected_steps=2)
    assert kd_l.is_logits
    assert np.all(kd_l.valid_mask)

    pt_p = tmp_path / "kd_probs.pt"
    torch.save({"probs": torch.from_numpy(probs[[0, 2]]), "extra": [1, 2]}, pt_p)
    kd_pt = kpe.load_kd_teacher_targets(pt_p, expected_steps=2)
    assert not kd_pt.is_logits

    # Error paths
    with pytest.raises(FileNotFoundError):
        kpe.load_kd_teacher_targets(tmp_path / "missing.npz", expected_steps=2)
    bad_ext = tmp_path / "kd.json"
    bad_ext.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported KD teacher format"):
        kpe.load_kd_teacher_targets(bad_ext, expected_steps=2)
    bad_pt = tmp_path / "bad.pt"
    torch.save([1, 2, 3], bad_pt)
    with pytest.raises(ValueError, match="must hold a dict"):
        kpe.load_kd_teacher_targets(bad_pt, expected_steps=2)
    nokey = tmp_path / "nokey.npz"
    np.savez(nokey, foo=np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="probs.*logits"):
        kpe.load_kd_teacher_targets(nokey, expected_steps=2)
    badshape = tmp_path / "badshape.npz"
    np.savez(badshape, probs=np.ones((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        kpe.load_kd_teacher_targets(badshape, expected_steps=2)
    nan_f = tmp_path / "nan.npz"
    np.savez(nan_f, probs=np.full((2, 4), float("nan"), dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        kpe.load_kd_teacher_targets(nan_f, expected_steps=2)
    bad_vm = tmp_path / "badvm.npz"
    np.savez(
        bad_vm,
        probs=np.ones((2, 4), dtype=np.float32),
        valid_mask=np.ones(3, dtype=bool),
    )
    with pytest.raises(ValueError, match="valid_mask shape"):
        kpe.load_kd_teacher_targets(bad_vm, expected_steps=2)
    neg_p = tmp_path / "neg.npz"
    np.savez(neg_p, probs=np.array([[-1.0, 1.0, 1.0, 1.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="non-negative"):
        kpe.load_kd_teacher_targets(neg_p, expected_steps=1)
    zsum = tmp_path / "zsum.npz"
    np.savez(zsum, probs=np.zeros((1, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="zero-sum"):
        kpe.load_kd_teacher_targets(zsum, expected_steps=1)

    # Pool chart-ID / offsets / lengths alignment and safe reordering
    c0 = SimpleNamespace(offset=0, length=2, audio_path="/a/s0.ogg", difficulty="hard")
    c1 = SimpleNamespace(offset=2, length=3, audio_path="/a/s1.ogg", difficulty="easy")
    pool_charts = [c0, c1]
    k0 = kpe.chart_pool_key(c0)
    k1 = kpe.chart_pool_key(c1)
    p_c0 = np.tile(np.array([[0.8, 0.1, 0.05, 0.05]], dtype=np.float32), (2, 1))
    p_c1 = np.tile(np.array([[0.1, 0.7, 0.1, 0.1]], dtype=np.float32), (3, 1))

    # Exact-order keyed KD passes
    kd_exact = tmp_path / "kd_exact.npz"
    np.savez(
        kd_exact,
        probs=np.concatenate([p_c0, p_c1], axis=0),
        n_charts=np.array([2]),
        chart_keys=np.array([k0, k1]),
        offsets=np.array([0, 2]),
        lengths=np.array([2, 3]),
    )
    res_ex = kpe.load_kd_teacher_targets(
        kd_exact, expected_steps=5, pool_charts=pool_charts
    )
    assert np.allclose(res_ex.values[:2], p_c0)
    assert np.allclose(res_ex.values[2:], p_c1)

    # Reordered keyed KD with offsets+lengths realigns cleanly to pool_charts
    kd_reord = tmp_path / "kd_reord.npz"
    np.savez(
        kd_reord,
        probs=np.concatenate([p_c1, p_c0], axis=0),
        valid_mask=np.array([True, False, True, True, True]),
        chart_keys=np.array([k1, k0]),
        offsets=np.array([0, 3]),
        lengths=np.array([3, 2]),
    )
    res_re = kpe.load_kd_teacher_targets(
        kd_reord, expected_steps=5, pool_charts=pool_charts
    )
    assert np.allclose(res_re.values[:2], p_c0)
    assert np.allclose(res_re.values[2:], p_c1)
    assert res_re.valid_mask.tolist() == [True, True, True, False, True]

    # Fail-loud checks for pool alignment errors
    kd_bad_n = tmp_path / "kd_bad_n.npz"
    np.savez(kd_bad_n, probs=np.concatenate([p_c0, p_c1]), n_charts=np.array([3]))
    with pytest.raises(ValueError, match="n_charts"):
        kpe.load_kd_teacher_targets(kd_bad_n, expected_steps=5, pool_charts=pool_charts)

    kd_bad_kl = tmp_path / "kd_bad_kl.npz"
    np.savez(kd_bad_kl, probs=np.concatenate([p_c0, p_c1]), chart_keys=np.array([k0]))
    with pytest.raises(ValueError, match="chart_keys length"):
        kpe.load_kd_teacher_targets(
            kd_bad_kl, expected_steps=5, pool_charts=pool_charts
        )

    kd_no_off = tmp_path / "kd_no_off.npz"
    np.savez(
        kd_no_off,
        probs=np.concatenate([p_c1, p_c0]),
        chart_keys=np.array([k1, k0]),
    )
    with pytest.raises(ValueError, match="offsets/lengths"):
        kpe.load_kd_teacher_targets(
            kd_no_off, expected_steps=5, pool_charts=pool_charts
        )

    kd_bad_oc = tmp_path / "kd_bad_oc.npz"
    np.savez(
        kd_bad_oc,
        probs=np.concatenate([p_c1, p_c0]),
        chart_keys=np.array([k1, k0]),
        offsets=np.array([0]),
        lengths=np.array([3, 2]),
    )
    with pytest.raises(ValueError, match="offsets/lengths count"):
        kpe.load_kd_teacher_targets(
            kd_bad_oc, expected_steps=5, pool_charts=pool_charts
        )

    kd_dup = tmp_path / "kd_dup.npz"
    np.savez(
        kd_dup,
        probs=np.concatenate([p_c0, p_c1]),
        chart_keys=np.array([k0, k0]),
        offsets=np.array([0, 2]),
        lengths=np.array([2, 3]),
    )
    with pytest.raises(ValueError, match="Duplicate"):
        kpe.load_kd_teacher_targets(kd_dup, expected_steps=5, pool_charts=pool_charts)

    kd_miss = tmp_path / "kd_miss.npz"
    np.savez(
        kd_miss,
        probs=np.concatenate([p_c0, p_c1]),
        chart_keys=np.array([k0, "/other/x.ogg|easy|3"]),
        offsets=np.array([0, 2]),
        lengths=np.array([2, 3]),
    )
    with pytest.raises(ValueError, match="missing from KD"):
        kpe.load_kd_teacher_targets(kd_miss, expected_steps=5, pool_charts=pool_charts)

    kd_bad_rl = tmp_path / "kd_bad_rl.npz"
    np.savez(
        kd_bad_rl,
        probs=np.concatenate([p_c1, p_c0]),
        chart_keys=np.array([k1, k0]),
        offsets=np.array([0, 2]),
        lengths=np.array([2, 3]),
    )
    with pytest.raises(ValueError, match="length 3 != pool length 2"):
        kpe.load_kd_teacher_targets(
            kd_bad_rl, expected_steps=5, pool_charts=pool_charts
        )

    kd_bad_len = tmp_path / "kd_bad_len.npz"
    np.savez(kd_bad_len, probs=np.concatenate([p_c0, p_c1]), lengths=np.array([3, 2]))
    with pytest.raises(ValueError, match="chart lengths"):
        kpe.load_kd_teacher_targets(
            kd_bad_len, expected_steps=5, pool_charts=pool_charts
        )

    kd_bad_off = tmp_path / "kd_bad_off.npz"
    np.savez(kd_bad_off, probs=np.concatenate([p_c0, p_c1]), offsets=np.array([0, 3]))
    with pytest.raises(ValueError, match="chart offsets"):
        kpe.load_kd_teacher_targets(
            kd_bad_off, expected_steps=5, pool_charts=pool_charts
        )

    # KD KL loss checks (T=1 probs, T=2 probs, T=2 logits)
    s_logits = torch.tensor(
        [[[2.0, 0.0, 0.0, 0.0], [0.0, 1.0, -1.0, 0.0]]], requires_grad=True
    )
    t_probs = fn.softmax(s_logits.detach(), dim=-1)
    mask = torch.tensor([[True, False]])
    kl_zero = kpe.compute_kd_kl_loss(
        s_logits, t_probs, mask, temperature=1.0, teacher_is_logits=False, denom=1.0
    )
    torch.testing.assert_close(kl_zero, torch.tensor(0.0), atol=1e-6, rtol=1e-6)
    kl_t2 = kpe.compute_kd_kl_loss(
        s_logits, t_probs, mask, temperature=2.0, teacher_is_logits=False, denom=1.0
    )
    t_diff = torch.tensor([[[0.1, 0.7, 0.1, 0.1], [0.25, 0.25, 0.25, 0.25]]])
    kl_t2_diff = kpe.compute_kd_kl_loss(
        s_logits, t_diff, mask, temperature=2.0, teacher_is_logits=False, denom=1.0
    )
    kl_logits = kpe.compute_kd_kl_loss(
        s_logits,
        s_logits.detach(),
        mask,
        temperature=2.0,
        teacher_is_logits=True,
        denom=1.0,
    )
    torch.testing.assert_close(kl_t2, torch.tensor(0.0), atol=1e-5, rtol=1e-5)
    assert float(kl_t2_diff.item()) > 0.0
    torch.testing.assert_close(kl_logits, torch.tensor(0.0), atol=1e-5, rtol=1e-5)

    # S1-grid aug keeps KD aligned and marks inserted FP steps invalid
    r = _make_rhythm(5)
    m = np.ones((5, kpf.MUQ_POOLED_DIM), dtype=np.float16)
    k = np.array([0, 2, 0, 3, 0], dtype=np.int64)
    h = np.array([0.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    j = np.zeros(5, dtype=np.float32)
    kd_v = np.tile(np.array([[0.7, 0.1, 0.1, 0.1]], dtype=np.float32), (5, 1))
    kd_m = np.ones(5, dtype=np.bool_)

    # Drop with no KD/stems path already covered; test with KD drop + insert
    out_drop = kpa.apply_s1_grid_aug_with_kd(
        r,
        m,
        k,
        h,
        j,
        stems=None,
        kd_values=kd_v,
        kd_valid=kd_m,
        max_len=12,
        rng=np.random.default_rng(1),
        drop_prob=0.99,
        insert_prob=0.0,
    )
    assert out_drop[6].shape[0] == out_drop[0].shape[0]
    assert np.all(out_drop[7])

    out_ins = kpa.apply_s1_grid_aug_with_kd(
        r,
        m,
        k,
        h,
        j,
        stems=None,
        kd_values=kd_v,
        kd_valid=kd_m,
        max_len=12,
        rng=np.random.default_rng(1),
        drop_prob=0.0,
        insert_prob=0.99,
    )
    assert out_ins[0].shape[0] > 5
    assert int(np.sum(~out_ins[7])) == out_ins[0].shape[0] - 5
    assert np.allclose(out_ins[6][~out_ins[7]], 0.0)


def test_compute_batch_loss_tierc_standard_rdrop_and_accum() -> None:
    pool = _LenPool(_make_synthetic_pool([6, 8], with_stems=False))
    total_steps = int(pool.kind.shape[0])
    kd_targets = kpe.TeacherKDTargets(
        values=np.full((total_steps, 4), 0.25, dtype=np.float32),
        valid_mask=np.ones((total_steps,), dtype=np.bool_),
        is_logits=False,
    )
    batch = cli._collate_charts(
        _as_pool(pool),
        [0, 1],
        use_stems48=False,
        training=True,
        rng=np.random.default_rng(3),
        s1_grid_insert_prob=0.5,
        include_hold_dur=True,
        kd_targets=kd_targets,
    )
    assert "hold_dur" in batch and "kd_targets" in batch and "kd_valid" in batch

    model = kp.BidirectionalNoteKindPlanner(
        _tiny_cfg(
            arch="bi_deltanet",
            use_style_film=True,
            style_cond_dropout_prob=0.0,
            use_hold_dur_head=True,
        )
    )
    # Standard + R-Drop with ALL Tier-C losses enabled
    for rdrop_w in (0.0, 0.2):
        for sw, ew, aw, sew in (
            (2.0, 1.5, 1.2, 0.0),
            (1.0, 1.0, 1.0, 1.0),
            (2.0, 1.5, 1.2, 1.0),
        ):
            loss, ce = cli._compute_batch_loss(
                model,
                batch,
                device=torch.device("cpu"),
                use_stems48=False,
                amp_dtype=torch.float32,
                rdrop_weight=rdrop_w,
                hact_weight=0.4,
                jump_weight=0.2,
                stream_entry_jump_weight=sew,
                hold_start_weight=sw,
                hold_end_weight=ew,
                hold_active_weight=aw,
                kd_loss_weight=0.3,
                kd_temperature=2.0,
                kd_teacher_is_logits=False,
                hold_dur_loss_weight=0.25,
                use_style_film=True,
            )
            assert torch.isfinite(loss) and torch.isfinite(ce)

    # All -100 hold_dur batch must produce finite zero-contribution loss
    batch_no_hd = dict(batch)
    batch_no_hd["hold_dur"] = torch.full_like(batch["hold_dur"], -100)
    loss_no_hd, _ = cli._compute_batch_loss(
        model,
        batch_no_hd,
        device=torch.device("cpu"),
        use_stems48=False,
        amp_dtype=torch.float32,
        rdrop_weight=0.0,
        hact_weight=0.4,
        jump_weight=0.2,
        hold_dur_loss_weight=0.5,
    )
    assert torch.isfinite(loss_no_hd)

    # Micro-batch gradient accumulation exact parity with combined hold + jump weights
    model.zero_grad(set_to_none=True)
    full_loss, _ = cli._compute_batch_loss(
        model,
        batch,
        device=torch.device("cpu"),
        use_stems48=False,
        amp_dtype=torch.float32,
        rdrop_weight=0.0,
        hact_weight=0.4,
        jump_weight=0.2,
        downbeat_jump_weight=1.0,
        hold_start_weight=2.0,
        hold_end_weight=1.5,
        hold_active_weight=1.2,
        kd_loss_weight=0.3,
        hold_dur_loss_weight=0.25,
        use_style_film=True,
    )
    full_loss.backward()
    grads_full = [p.grad.clone() for p in model.parameters() if p.grad is not None]

    model.zero_grad(set_to_none=True)
    norms, tok_w_all = cli._prepare_batch_loss_norms(
        batch,
        stream_entry_jump_weight=0.0,
        downbeat_jump_weight=1.0,
        hold_start_weight=2.0,
        hold_end_weight=1.5,
        hold_active_weight=1.2,
    )
    assert tok_w_all is not None
    acc_loss = 0.0
    for i in range(2):
        mb = {k: v[i : i + 1] for k, v in batch.items()}
        ml, _ = cli._compute_batch_loss(
            model,
            mb,
            device=torch.device("cpu"),
            use_stems48=False,
            amp_dtype=torch.float32,
            rdrop_weight=0.0,
            hact_weight=0.4,
            jump_weight=0.2,
            downbeat_jump_weight=1.0,
            hold_start_weight=2.0,
            hold_end_weight=1.5,
            hold_active_weight=1.2,
            kd_loss_weight=0.3,
            hold_dur_loss_weight=0.25,
            use_style_film=True,
            loss_norms=norms,
            tok_w_override=tok_w_all[i : i + 1],
        )
        ml.backward()
        acc_loss += float(ml.item())
    assert abs(acc_loss - float(full_loss.item())) < 1e-5
    grads_acc = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    for gf, ga in zip(grads_full, grads_acc, strict=True):
        torch.testing.assert_close(gf, ga, atol=1e-5, rtol=1e-5)


def test_train_cli_main_tierc_smoke_and_errors(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool_tr = _LenPool(
        _make_synthetic_pool(
            [6, 6, 8, 8],
            audio_paths=[
                "/x/data/multigenre_v2/s0/a.ogg",
                "/x/data/multigenre_v2/s1/a.ogg",
                "/x/data/multigenre_v2/s2/a.ogg",
                "/x/data/final_data/s3/a.ogg",
            ],
            suites=["id_mg", "id_mg", "id_mg", "allpad"],
        )
    )
    pool_val = _LenPool(
        _make_synthetic_pool(
            [6, 6],
            audio_paths=[
                "/x/data/multigenre/s0/a.ogg",
                "/x/data/final_data/s1/a.ogg",
            ],
            suites=["id_mg", "allpad"],
        )
    )
    kd_path = tmp_path / "teacher.npz"
    np.savez(
        kd_path,
        probs=np.full((int(pool_tr.kind.shape[0]), 4), 0.25, dtype=np.float32),
    )

    monkeypatch.setattr(cli.s2_loader, "load_selection_split", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        cli.s2_cfg.SelectionExperimentConfig,
        "from_dict",
        lambda _d: SimpleNamespace(
            dataset=SimpleNamespace(extra_sources=(), exclude_normalized_ids=())
        ),
    )

    def _fake_pool(_charts: Any, *, split_tag: str, **_kw: Any) -> _LenPool:
        return pool_tr if "train" in split_tag else pool_val

    monkeypatch.setattr(cli.kpf, "build_or_load_chart_pool", _fake_pool)
    base_cfg = tmp_path / "base.json"
    base_cfg.write_text("{}", encoding="utf-8")

    # Validation errors
    with pytest.raises(ValueError, match="arch='bi_deltanet' requires causal=False"):
        cli.main(
            [
                "--base_config",
                str(base_cfg),
                "--output_dir",
                str(tmp_path / "bad1"),
                "--arch",
                "bi_deltanet",
                "--causal",
            ]
        )
    with pytest.raises(ValueError, match="hold_dur_loss_weight"):
        cli.main(
            [
                "--base_config",
                str(base_cfg),
                "--output_dir",
                str(tmp_path / "bad2"),
                "--hold_dur_loss_weight",
                "-0.5",
            ]
        )

    out_dir = tmp_path / "run_tierc"
    rc = cli.main(
        [
            "--base_config",
            str(base_cfg),
            "--output_dir",
            str(out_dir),
            "--device",
            "cpu",
            "--arch",
            "bi_deltanet",
            "--d_model",
            "32",
            "--n_heads",
            "4",
            "--n_layers",
            "2",
            "--epochs",
            "2",
            "--batch_size",
            "2",
            "--warmup_epochs",
            "1",
            "--source_max_weight_frac",
            json.dumps({"multigenre_v2": 0.30}),
            "--kd_teacher_probs_path",
            str(kd_path),
            "--kd_loss_weight",
            "0.25",
            "--kd_temperature",
            "2.0",
            "--hold_start_weight",
            "2.0",
            "--hold_end_weight",
            "1.5",
            "--hold_active_weight",
            "1.2",
            "--style_cond_dropout_prob",
            "0.5",
            "--hold_dur_loss_weight",
            "0.2",
        ]
    )
    assert rc == 0
    assert (out_dir / "best_ema.pt").exists()
    metrics = json.loads((out_dir / "val_metrics.json").read_text(encoding="utf-8"))
    assert np.isfinite(metrics["best_val_nll"])
    kp.release_cached_kind_planners()
    reloaded = kp.load_kind_planner(out_dir / "best_ema.pt", device="cpu")
    assert reloaded.cfg.arch == "bi_deltanet"
    assert reloaded.cfg.use_style_film
    assert reloaded.cfg.use_hold_dur_head
    kp.release_cached_kind_planners()
