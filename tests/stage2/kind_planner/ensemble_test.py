from __future__ import annotations

import dataclasses
import json
import pathlib
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking
from stepcovnet.core import preset_validators
from stepcovnet.stage2 import kind_planner as kp
from stepcovnet.stage2.kind_planner import batch as kp_batch
from stepcovnet.stage2.kind_planner import features as kpf


def _make_grid(n_beats: int = 8) -> beat_tracking.BeatGrid:
    beat_times = np.arange(n_beats, dtype=np.float64) * 0.5
    return beat_tracking.BeatGrid(
        beat_times=beat_times,
        downbeat_times=beat_times[::4],
        bpm=120.0,
        tracker="beat_this",
    )


def _save_kp_ckpt(
    path: pathlib.Path,
    *,
    seed: int = 0,
    use_stems48: bool = False,
    use_accomp_hpss48: bool = False,
    use_spectral48_44k: bool = False,
    use_chart_rate_head: bool = False,
    use_pack_invariant_rhythm: bool = False,
) -> pathlib.Path:
    torch.manual_seed(seed)
    cfg = kp.KindPlannerConfig(
        d_model=16,
        n_heads=2,
        n_layers=1,
        ffn_mult=2,
        conv_kernel=3,
        dropout=0.0,
        audio_dropout=0.0,
        use_stems48=use_stems48,
        use_accomp_hpss48=use_accomp_hpss48,
        use_spectral48_44k=use_spectral48_44k,
        use_chart_rate_head=use_chart_rate_head,
        use_pack_invariant_rhythm=use_pack_invariant_rhythm,
        rhythm_dim=(
            kpf.RHYTHM_PACK_INVARIANT_FEATURE_DIM
            if use_pack_invariant_rhythm
            else kpf.RHYTHM_FEATURE_DIM
        ),
        muq_dim=32,
        stems_dim=kpf.STEMS_POOLED_DIM,
        accomp_hpss_dim=kpf.ACCOMP_HPSS_POOLED_DIM,
        spectral_dim=kpf.SPECTRAL48_44K_POOLED_DIM,
    )
    model = kp.BidirectionalNoteKindPlanner(cfg)
    torch.save(
        {
            "model_cfg": dataclasses.asdict(cfg),
            "model_state_dict": model.state_dict(),
        },
        path,
    )
    return path


def _make_sidecars(
    audio_path: pathlib.Path, n_beats: int = 8, *, write_disk: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    muq = rng.standard_normal((250, 16)).astype(np.float16)
    stems = rng.standard_normal((n_beats, 48, kpf.STEMS48_44K_DIM)).astype(np.float16)
    hpss = rng.standard_normal((n_beats, 48, kpf.ACCOMP_HPSS48_DIM)).astype(np.float16)
    spec = rng.standard_normal((n_beats, 48, kpf.SPECTRAL48_44K_DIM)).astype(np.float16)
    if write_disk:
        np.save(audio_path.with_suffix(".muq.npy"), muq)
        np.save(audio_path.with_suffix(".stems48_44k.npy"), stems)
        np.save(audio_path.with_suffix(".accomp_hpss48.npy"), hpss)
        np.save(audio_path.with_suffix(".spectral48_44k.npy"), spec)
    return muq, stems, hpss, spec


def test_resolve_kind_planner_spec_validation() -> None:
    assert preset_validators.resolve_kind_planner_spec(None) == ((), ())
    assert preset_validators.resolve_kind_planner_spec("   ", ()) == ((), ())
    assert kp.resolve_kind_planner_spec("a.pt") == (("a.pt",), (1.0,))
    assert kp.resolve_kind_planner_spec("ignored.pt", ["m1.pt", "m2.pt"]) == (
        ("m1.pt", "m2.pt"),
        (0.5, 0.5),
    )
    paths, weights = kp.resolve_kind_planner_spec(None, ["m1.pt", "m2.pt"], [3.0, 1.0])
    assert paths == ("m1.pt", "m2.pt")
    assert weights == pytest.approx((0.75, 0.25))
    assert sum(weights) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="not a string"):
        kp.resolve_kind_planner_spec(None, "m1.pt")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty path"):
        kp.resolve_kind_planner_spec(None, ["m1.pt", "  "])
    with pytest.raises(ValueError, match="requires at least one"):
        kp.resolve_kind_planner_spec(None, None, [1.0])
    with pytest.raises(ValueError, match="sequence of positive floats"):
        kp.resolve_kind_planner_spec("m1.pt", None, "1.0")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length"):
        kp.resolve_kind_planner_spec(None, ["m1.pt", "m2.pt"], [1.0])
    with pytest.raises(ValueError, match="positive finite float"):
        kp.resolve_kind_planner_spec("m1.pt", None, [True])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="finite and > 0.0"):
        kp.resolve_kind_planner_spec("m1.pt", None, [0.0])
    with pytest.raises(ValueError, match="finite and > 0.0"):
        kp.resolve_kind_planner_spec(None, ["m1.pt", "m2.pt"], [1.0, float("nan")])


def test_blend_kind_planner_outputs_math_and_empty() -> None:
    empty_hs, empty_he, empty_jp, empty_post, empty_cr = (
        kp.model._blend_kind_planner_outputs(
            [
                (
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    None,
                )
            ],
            [1.0],
        )
    )
    assert empty_hs.size == 0
    assert empty_he.size == 0
    assert empty_jp.size == 0
    assert empty_post.shape == (0, kp.STAGE2A_POSTERIOR_DIM)
    assert empty_cr is None

    lp1 = np.log(np.array([[0.7, 0.1, 0.1, 0.1]], dtype=np.float64)).astype(np.float32)
    lp2 = np.log(np.array([[0.1, 0.3, 0.5, 0.1]], dtype=np.float64)).astype(np.float32)
    ha1 = np.array([-1.0], dtype=np.float32)
    ha2 = np.array([2.0], dtype=np.float32)
    lj1 = np.array([-2.0], dtype=np.float32)
    lj2 = np.array([1.0], dtype=np.float32)
    p_hs, p_he, p_jmp, post, cr = kp.model._blend_kind_planner_outputs(
        [(lp1, ha1, lj1, None), (lp2, ha2, lj2, (0.2, 0.4))],
        (0.25, 0.75),
    )
    expected_p4 = 0.25 * np.exp(lp1) + 0.75 * np.exp(lp2)
    expected_ha_p = 0.25 * (1.0 / (1.0 + np.exp(1.0))) + 0.75 * (
        1.0 / (1.0 + np.exp(-2.0))
    )
    expected_ha_logit = np.log(expected_ha_p / (1.0 - expected_ha_p))
    expected_jmp_p = 0.25 * (1.0 / (1.0 + np.exp(2.0))) + 0.75 * (
        1.0 / (1.0 + np.exp(-1.0))
    )
    assert p_hs == pytest.approx(expected_p4[:, 2], abs=1e-6)
    assert p_he == pytest.approx(expected_p4[:, 3], abs=1e-6)
    assert p_jmp == pytest.approx([expected_jmp_p], abs=1e-6)
    assert post[:, :4] == pytest.approx(np.log(expected_p4), abs=1e-6)
    assert post[:, 4] == pytest.approx([expected_ha_logit], abs=1e-6)
    assert cr == pytest.approx((0.2, 0.4), abs=1e-6)


def test_heterogeneous_feature_flags_and_ensemble_inference(
    tmp_path: pathlib.Path,
) -> None:
    kp.release_cached_kind_planners()
    m1 = _save_kp_ckpt(tmp_path / "m1_stems.pt", seed=1, use_stems48=True)
    m2 = _save_kp_ckpt(
        tmp_path / "m2_hpss.pt",
        seed=2,
        use_accomp_hpss48=True,
        use_spectral48_44k=True,
        use_chart_rate_head=True,
        use_pack_invariant_rhythm=True,
    )
    default_flags = kp.kind_planner_feature_flags(None)
    assert not any(default_flags.values())
    assert kp.kind_planner_feature_flags(()) == default_flags
    assert kp.kind_planner_requires_stems48([m1, m2]) is True
    assert kp.kind_planner_requires_accomp_hpss48([m1, m2]) is True
    assert kp.kind_planner_requires_spectral48_44k([m1, m2]) is True
    union_flags = kp.kind_planner_feature_flags((m1, m2))
    assert union_flags["use_stems48"] is True
    assert union_flags["use_accomp_hpss48"] is True
    assert union_flags["use_spectral48_44k"] is True
    assert union_flags["use_chart_rate_head"] is True
    assert union_flags["use_pack_invariant_rhythm"] is True

    audio_p = tmp_path / "song.wav"
    audio_p.write_bytes(b"")
    grid = _make_grid(8)
    times = np.array([0.25, 0.75, 1.25, 1.75], dtype=np.float64)
    muq, stems, hpss, spec = _make_sidecars(audio_p, 8, write_disk=True)

    with pytest.raises(ValueError, match="at least one"):
        kp.predict_chart_kind_priors_and_posteriors(
            (),
            times_sec=times,
            beat_grid=grid,
            audio_path=audio_p,
            difficulty="challenge",
            meter=12,
            target_density=2.0,
        )
    with pytest.raises(ValueError, match="at least one"):
        kp.predict_chart_kind_posteriors_for_gt_chart(
            (),
            times_sec=times,
            beats=times * 2.0,
            bpm=120.0,
            audio_path=audio_p,
            difficulty="challenge",
            meter=12,
            target_density=2.0,
        )
    with pytest.raises(ValueError, match="at least one"):
        kp_batch.predict_charts_kind_outputs_batched((), [])

    for missing_kw in (
        {"stems48": None, "accomp_hpss48": hpss, "spectral48_44k": spec},
        {"stems48": stems, "accomp_hpss48": None, "spectral48_44k": spec},
        {"stems48": stems, "accomp_hpss48": hpss, "spectral48_44k": None},
    ):
        with pytest.raises(ValueError, match="requires"):
            kp.predict_chart_kind_priors_and_posteriors(
                (m1, m2),
                times_sec=times,
                beat_grid=grid,
                audio_path=audio_p,
                difficulty="challenge",
                meter=12,
                target_density=2.0,
                device="cpu",
                song_muq=muq,
                **missing_kw,
            )

    s_hs, s_he, s_jp, s_post = kp.predict_chart_kind_priors_and_posteriors(
        m2,
        times_sec=times,
        beat_grid=grid,
        audio_path=audio_p,
        difficulty="challenge",
        meter=12,
        target_density=2.0,
        device="cpu",
        accomp_hpss48=hpss,
        spectral48_44k=spec,
        song_muq=muq,
    )
    chart_in = kp_batch.KindPlannerChartInput(
        times_sec=times,
        beat_grid=grid,
        audio_path=audio_p,
        difficulty="challenge",
        meter=12,
        target_density=2.0,
        stems48=stems,
        accomp_hpss48=hpss,
        spectral48_44k=spec,
        song_muq=None,
    )
    b_single = kp_batch.predict_charts_kind_outputs_batched(
        m2, [chart_in], device="cpu"
    )
    assert np.allclose(s_hs, b_single[0].p_hs, atol=1e-6)
    assert np.allclose(s_he, b_single[0].p_he, atol=1e-6)
    assert np.allclose(s_jp, b_single[0].p_jump, atol=1e-6)
    assert np.allclose(s_post, b_single[0].posteriors, atol=1e-6)
    assert b_single[0].predicted_chart_rates is not None

    orig_load = np.load
    muq_loads = 0

    def _counting_load(p, *a, **kw):
        nonlocal muq_loads
        if str(p).endswith(".muq.npy"):
            muq_loads += 1
        return orig_load(p, *a, **kw)

    with mock.patch("numpy.load", side_effect=_counting_load, autospec=True):
        b_ens = kp_batch.predict_charts_kind_outputs_batched(
            (m1, m2), [chart_in], device="cpu", weights=(0.3, 0.7)
        )
    assert muq_loads == 1
    assert b_ens[0].predicted_chart_rates == pytest.approx(
        b_single[0].predicted_chart_rates, abs=1e-6
    )

    e_hs, e_he, e_jp, e_post = kp.predict_chart_kind_priors_and_posteriors(
        (m1, m2),
        times_sec=times,
        beat_grid=grid,
        audio_path=audio_p,
        difficulty="challenge",
        meter=12,
        target_density=2.0,
        device="cpu",
        stems48=stems,
        accomp_hpss48=hpss,
        spectral48_44k=spec,
        song_muq=muq,
        weights=(0.3, 0.7),
    )
    assert np.allclose(e_hs, b_ens[0].p_hs, atol=1e-6)
    assert np.allclose(e_he, b_ens[0].p_he, atol=1e-6)
    assert np.allclose(e_jp, b_ens[0].p_jump, atol=1e-6)
    assert np.allclose(e_post, b_ens[0].posteriors, atol=1e-6)

    b_tup = kp_batch.predict_charts_kind_priors_and_posteriors_batched(
        (m1, m2), [chart_in], device="cpu", weights=(0.3, 0.7)
    )
    assert np.allclose(b_tup[0][3], e_post, atol=1e-6)
    post_only = kp.predict_chart_kind_posteriors(
        (m1, m2),
        times_sec=times,
        beat_grid=grid,
        audio_path=audio_p,
        difficulty="challenge",
        meter=12,
        target_density=2.0,
        device="cpu",
        stems48=stems,
        accomp_hpss48=hpss,
        spectral48_44k=spec,
        song_muq=muq,
        weights=(0.3, 0.7),
    )
    assert np.allclose(post_only, e_post, atol=1e-6)
    p_hs2, p_he2, p_jp2 = kp.predict_chart_kind_priors(
        (m1, m2),
        times_sec=times,
        beat_grid=grid,
        audio_path=audio_p,
        difficulty="challenge",
        meter=12,
        target_density=2.0,
        device="cpu",
        stems48=stems,
        accomp_hpss48=hpss,
        spectral48_44k=spec,
        song_muq=muq,
        weights=(0.3, 0.7),
    )
    assert np.allclose(p_hs2, e_hs, atol=1e-6)
    assert np.allclose(p_he2, e_he, atol=1e-6)
    assert np.allclose(p_jp2, e_jp, atol=1e-6)

    gt_post_ens = kp.predict_chart_kind_posteriors_for_gt_chart(
        (m1, m2),
        times_sec=times,
        beats=times * 2.0,
        bpm=120.0,
        audio_path=audio_p,
        difficulty="challenge",
        meter=12,
        target_density=2.0,
        device="cpu",
        weights=(0.3, 0.7),
    )
    assert gt_post_ens.shape == (4, kp.STAGE2A_POSTERIOR_DIM)
    assert np.all(np.isfinite(gt_post_ens))

    emp_hs, emp_he, emp_jp, emp_post = kp.predict_chart_kind_priors_and_posteriors(
        (m1, m2),
        times_sec=np.zeros((0,), dtype=np.float64),
        beat_grid=grid,
        audio_path=audio_p,
        difficulty="challenge",
        meter=12,
        target_density=2.0,
        device="cpu",
    )
    assert (
        emp_hs.size == 0
        and emp_he.size == 0
        and emp_jp.size == 0
        and emp_post.shape == (0, kp.STAGE2A_POSTERIOR_DIM)
    )
    kp.release_cached_kind_planners()


def test_lever2_tpu_conformer_config_loads_cleanly() -> None:
    cfg_path = pathlib.Path(
        "configs/stage1/"
        "s1_conformer_omar_muq_192d6l_44k_hpss88_kdv11_samebeat_intro_mv2_tpu.json"
    )
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert data["dataset"]["source_max_weight_frac"] == {"multigenre_v2": 0.3}
    m = data["model"]
    assert m["model_arch"] == "conformer"
    assert m["d_model"] == 192
    assert m["n_heads"] == 6
    assert m["n_enc_layers"] == 6
    assert m["drop_path_rate"] == 0.14
    assert m["self_cond_prob"] == 0.5
    assert m["self_cond_dropout"] == 0.4
    assert m["self_cond_mask_top_ratio"] == 0.4
    assert "conformer_interval" not in m
    assert "gla_chunk_size" not in m
    r = data["run"]
    assert r["self_cond_masked_loss_weight"] == 1.5
    assert r["samebeat_subdiv_kl_weight"] == 0.15
    assert r["intro_drumless_pos_weight"] == 1.8
    assert r["intro_uncharted_neg_weight"] == 1.5
    assert r["intro_max_beats"] == 16
    assert r["steps_per_epoch"] == 1400
    assert r["epoch"] == 30
    assert r["seed"] == 4104
    assert r["model_name"] == cfg_path.stem
    assert r["model_output_dir"] == f"experiments/colab/{cfg_path.stem}"
