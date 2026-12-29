from __future__ import annotations

import dataclasses
import json
import pathlib
import types
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

from stepcovnet import beat_tracking
from stepcovnet.generator import kind_planner_runtime, selection_audio
from stepcovnet.slot48 import spectral48
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import config as s2_cfg
from stepcovnet.stage2 import constants
from stepcovnet.stage2 import kind_planner as kp
from stepcovnet.stage2.datasets import loader as s2_loader
from stepcovnet.stage2.evaluation.sampling import rate_control
from stepcovnet.stage2.kind_planner import aug as kpa
from stepcovnet.stage2.kind_planner import batch as kp_batch
from stepcovnet.stage2.kind_planner import features as kpf
from stepcovnet.stage2.kind_planner import train_cli as kp_cli

_SHIPPED_RELEASE_DIR = pathlib.Path("/home/cpuguy/StepCOVNet/models/release/stage2a")


def _make_grid(n_beats: int = 4) -> beat_tracking.BeatGrid:
    return beat_tracking.BeatGrid(
        beat_times=np.arange(n_beats, dtype=np.float64) * 0.5,
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="pred",
    )


def _make_exp() -> s2_cfg.SelectionExperimentConfig:
    return s2_cfg.SelectionExperimentConfig(
        dataset=s2_cfg.SelectionDatasetConfig(
            training_index_path="data/final_data/training_index.json",
            data_root="data/final_data",
            audio_feature_type="mert",
            mert_file_suffix=".muq.npy",
        ),
        model=s2_cfg.SelectionModelConfig(model_type=constants.MODEL_TYPE_K4_ITGPT),
        run=s2_cfg.SelectionRunConfig(),
    )


def test_hpss_spectral_resolvers_pooling_and_missing_sidecar_pool(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "song.ogg"
    audio.write_bytes(b"")
    assert kpf.resolve_accomp_hpss48_path(audio) is None
    assert kpf.resolve_spectral48_44k_path(audio) is None

    hpss_arr = np.full((4, 48, kpf.ACCOMP_HPSS48_DIM), 0.25, dtype=np.float16)
    spec_arr = np.full((4, 48, kpf.SPECTRAL48_44K_DIM), 0.5, dtype=np.float16)
    np.save(tmp_path / "song.accomp_hpss48.npy", hpss_arr)
    np.save(tmp_path / "song.spectral48_44k.npy", spec_arr)
    np.save(tmp_path / "song.muq.npy", np.zeros((120, kpf.MUQ_DIM), dtype=np.float16))
    assert kpf.resolve_accomp_hpss48_path(audio) == tmp_path / "song.accomp_hpss48.npy"
    assert (
        kpf.resolve_spectral48_44k_path(audio) == tmp_path / "song.spectral48_44k.npy"
    )

    beats = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    hp_feat = kpf.extract_accomp_hpss48_step_features(hpss_arr, beats)
    sp_feat = kpf.extract_spectral48_44k_step_features(spec_arr, beats)
    assert hp_feat.shape == (3, kpf.ACCOMP_HPSS_POOLED_DIM)
    assert sp_feat.shape == (3, kpf.SPECTRAL48_44K_POOLED_DIM)
    assert float(hp_feat[1, 0]) == pytest.approx(0.25)
    assert float(sp_feat[1, 0]) == pytest.approx(0.5)

    with pytest.raises(ValueError, match="accomp_hpss48"):
        kpf.extract_accomp_hpss48_step_features(np.zeros((2, 48, 3)), beats)
    with pytest.raises(ValueError, match="spectral48_44k"):
        kpf.extract_spectral48_44k_step_features(np.zeros((2, 48, 12)), beats)

    # Second song lacks accomp_hpss48 and spectral48_44k sidecars -> graceful zero fill.
    ns_dir = tmp_path / "missing_sidecars"
    ns_dir.mkdir()
    audio_ns = ns_dir / "ns.ogg"
    audio_ns.write_bytes(b"")
    np.save(ns_dir / "ns.muq.npy", np.zeros((120, kpf.MUQ_DIM), dtype=np.float16))

    charts = [
        types.SimpleNamespace(
            audio_path=str(audio),
            difficulty="hard",
            meter=9,
            bpm=120.0,
            density=2.0,
            n_steps=3,
            beats=beats,
            times_sec=np.array([0.0, 0.25, 0.5], dtype=np.float64),
            arrow_codes=np.array([1, 5, 128], dtype=np.int64),
            hold_states=np.zeros((3, 4), dtype=np.float32),
        ),
        types.SimpleNamespace(
            audio_path=str(audio_ns),
            difficulty="easy",
            meter=4,
            bpm=120.0,
            density=1.0,
            n_steps=2,
            beats=np.array([0.0, 0.5], dtype=np.float64),
            times_sec=np.array([0.0, 0.25], dtype=np.float64),
            arrow_codes=np.array([1, 4], dtype=np.int64),
            hold_states=np.zeros((2, 4), dtype=np.float32),
        ),
    ]
    pool_v2 = kpf.build_or_load_chart_pool(
        charts, cache_root=tmp_path / "pool", split_tag="train"
    )
    with pytest.raises(FileNotFoundError, match="accomp_hpss48"):
        kpf.build_or_load_chart_pool(
            charts,
            cache_root=tmp_path / "pool",
            split_tag="train",
            include_accomp_hpss48=True,
            include_spectral48_44k=True,
            drop_raw_meter=True,
            use_pack_invariant_rhythm=True,
        )
    # No DONE/meta.json written when validation fails.
    assert (
        not list((tmp_path / "pool").glob("*/DONE"))
        or len(list((tmp_path / "pool").glob("*/DONE"))) == 1
    )
    assert len(list((tmp_path / "pool").glob("*/meta.json"))) == 1

    monkeypatch.setenv("STEPCOVNET_ALLOW_MISSING_S2A_SIDECARS", "1")
    pool_v3 = kpf.build_or_load_chart_pool(
        charts,
        cache_root=tmp_path / "pool",
        split_tag="train",
        include_accomp_hpss48=True,
        include_spectral48_44k=True,
        drop_raw_meter=True,
        use_pack_invariant_rhythm=True,
    )
    assert pool_v2.pool_dir != pool_v3.pool_dir
    assert pool_v2.accomp_hpss is None and pool_v2.spectral is None
    assert pool_v2.rhythm.shape == (5, kpf.RHYTHM_FEATURE_DIM)
    assert pool_v3.rhythm.shape == (5, kpf.RHYTHM_PACK_INVARIANT_FEATURE_DIM)
    assert pool_v3.accomp_hpss is not None and pool_v3.spectral is not None
    assert float(np.abs(pool_v3.rhythm[:, kpf.COL_METER]).max()) == 0.0
    assert float(np.abs(pool_v3.accomp_hpss[:3]).max()) > 0.0
    assert float(np.abs(pool_v3.accomp_hpss[3:]).max()) == 0.0
    assert float(np.abs(pool_v3.spectral[:3]).max()) > 0.0
    assert float(np.abs(pool_v3.spectral[3:]).max()) == 0.0
    meta = json.loads((pool_v3.pool_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["missing_accomp_hpss_songs"] == 1
    assert meta["missing_spectral_songs"] == 1


def test_pool_signature_sidecar_invalidation_and_missing_threshold(
    tmp_path: pathlib.Path,
) -> None:
    song_dir = tmp_path / "s0"
    song_dir.mkdir()
    audio = song_dir / "s0.ogg"
    audio.write_bytes(b"")
    np.save(song_dir / "s0.muq.npy", np.zeros((100, kpf.MUQ_DIM), dtype=np.float16))
    chart = types.SimpleNamespace(
        audio_path=str(audio),
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        n_steps=2,
        beats=np.array([0.0, 0.5], dtype=np.float64),
        times_sec=np.array([0.0, 0.25], dtype=np.float64),
        arrow_codes=np.array([1, 4], dtype=np.int64),
        hold_states=np.zeros((2, 4), dtype=np.float32),
    )

    # 100% missing fails loud for spectral48_44k and accomp_hpss48 individually.
    with pytest.raises(FileNotFoundError, match="accomp_hpss48"):
        kpf.build_or_load_chart_pool(
            [chart],
            cache_root=tmp_path / "pool_hp",
            split_tag="val",
            include_accomp_hpss48=True,
        )
    assert not (tmp_path / "pool_hp").exists()
    with pytest.raises(FileNotFoundError, match="spectral48_44k"):
        kpf.build_or_load_chart_pool(
            [chart],
            cache_root=tmp_path / "pool_sp",
            split_tag="val",
            include_spectral48_44k=True,
        )
    assert not (tmp_path / "pool_sp").exists()

    # Signature changes when each enabled sidecar appears or changes size.
    sig_base = kpf._pool_signature(
        [chart],
        "train",
        include_stems48=True,
        include_accomp_hpss48=True,
        include_spectral48_44k=True,
    )
    np.save(
        song_dir / "s0.stems48_44k.npy",
        np.zeros((2, 48, kpf.STEMS48_44K_DIM), dtype=np.float16),
    )
    sig_stems = kpf._pool_signature(
        [chart],
        "train",
        include_stems48=True,
        include_accomp_hpss48=True,
        include_spectral48_44k=True,
    )
    assert sig_stems != sig_base

    np.save(
        song_dir / "s0.accomp_hpss48.npy",
        np.zeros((2, 48, kpf.ACCOMP_HPSS48_DIM), dtype=np.float16),
    )
    sig_hpss = kpf._pool_signature(
        [chart],
        "train",
        include_stems48=True,
        include_accomp_hpss48=True,
        include_spectral48_44k=True,
    )
    assert sig_hpss != sig_stems

    np.save(
        song_dir / "s0.spectral48_44k.npy",
        np.zeros((2, 48, kpf.SPECTRAL48_44K_DIM), dtype=np.float16),
    )
    sig_spec = kpf._pool_signature(
        [chart],
        "train",
        include_stems48=True,
        include_accomp_hpss48=True,
        include_spectral48_44k=True,
    )
    assert sig_spec != sig_hpss

    # Unpacking sidecar later (resizing/updating) invalidates cached pool automatically.
    np.save(
        song_dir / "s0.accomp_hpss48.npy",
        np.zeros((4, 48, kpf.ACCOMP_HPSS48_DIM), dtype=np.float16),
    )
    sig_hpss_v2 = kpf._pool_signature(
        [chart],
        "train",
        include_stems48=True,
        include_accomp_hpss48=True,
        include_spectral48_44k=True,
    )
    assert sig_hpss_v2 != sig_spec

    # Exact 5% missing (1/20 songs) succeeds cleanly without override env var.
    many_charts = []
    for i in range(20):
        sd = tmp_path / f"m{i}"
        sd.mkdir()
        au = sd / f"m{i}.ogg"
        au.write_bytes(b"")
        np.save(sd / f"m{i}.muq.npy", np.zeros((100, kpf.MUQ_DIM), dtype=np.float16))
        if i > 0:
            np.save(
                sd / f"m{i}.accomp_hpss48.npy",
                np.zeros((2, 48, kpf.ACCOMP_HPSS48_DIM), dtype=np.float16),
            )
            np.save(
                sd / f"m{i}.spectral48_44k.npy",
                np.zeros((2, 48, kpf.SPECTRAL48_44K_DIM), dtype=np.float16),
            )
        many_charts.append(
            types.SimpleNamespace(
                audio_path=str(au),
                difficulty="hard",
                meter=8,
                bpm=120.0,
                density=2.0,
                n_steps=2,
                beats=np.array([0.0, 0.5], dtype=np.float64),
                times_sec=np.array([0.0, 0.25], dtype=np.float64),
                arrow_codes=np.array([1, 4], dtype=np.int64),
                hold_states=np.zeros((2, 4), dtype=np.float32),
            )
        )
    pool_ok = kpf.build_or_load_chart_pool(
        many_charts,
        cache_root=tmp_path / "pool_5pct",
        split_tag="train",
        include_accomp_hpss48=True,
        include_spectral48_44k=True,
    )
    meta_ok = json.loads((pool_ok.pool_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta_ok["missing_accomp_hpss_songs"] == 1
    assert meta_ok["missing_spectral_songs"] == 1

    # Cover include_stems48=False, duplicate song in _pool_signature, and OSError in stat.
    sig_no_stems = kpf._pool_signature(
        [chart, chart],
        "train",
        include_stems48=False,
        include_accomp_hpss48=False,
        include_spectral48_44k=False,
    )
    assert isinstance(sig_no_stems, str) and len(sig_no_stems) == 16
    assert kpf._sidecar_stat_token(None) == "0:0:0"
    with mock.patch.object(
        pathlib.Path, "stat", side_effect=OSError("gone"), autospec=True
    ):
        assert kpf._sidecar_stat_token(audio) == "0:0:0"

    # Cover zero-length & empty-dt branches in pack-invariant rhythm helpers.
    assert kpf.extract_pack_invariant_from_dt_beats(
        np.zeros(0), n_steps=0, log_bpm_norm=0.5
    ).shape == (0, kpf.PACK_INVARIANT_RHYTHM_DIM)
    empty_dt = kpf.extract_pack_invariant_from_dt_beats(
        np.array([float("nan")]), n_steps=2, log_bpm_norm=0.5
    )
    assert empty_dt.shape == (2, kpf.PACK_INVARIANT_RHYTHM_DIM)
    assert float(empty_dt[0, 1:].max()) == 0.0
    assert kpf.extract_pack_invariant_rhythm_features(np.zeros(0), bpm=120.0).shape == (
        0,
        kpf.PACK_INVARIANT_RHYTHM_DIM,
    )

    # Cover 0-missing path in build_or_load_chart_pool (many_charts[1:] all have sidecars).
    kpf.build_or_load_chart_pool(
        many_charts[1:],
        cache_root=tmp_path / "pool_0miss",
        split_tag="train",
        include_accomp_hpss48=True,
        include_spectral48_44k=True,
    )


def test_pack_invariant_rhythm_and_aug_consistency() -> None:
    beats = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.5], dtype=np.float64)
    times = beats * 0.5
    muq = np.ones((200, 16), dtype=np.float32) * 0.1
    r_keep = kpf.build_step_rhythm_matrix(
        beats,
        times,
        muq,
        difficulty="medium",
        meter=12,
        bpm=120.0,
        density=2.5,
        drop_raw_meter=False,
        use_pack_invariant_rhythm=True,
    )
    r_drop = kpf.build_step_rhythm_matrix(
        beats,
        times,
        muq,
        difficulty="medium",
        meter=12,
        bpm=120.0,
        density=2.5,
        drop_raw_meter=True,
        use_pack_invariant_rhythm=True,
    )
    assert r_keep.shape == (6, kpf.RHYTHM_PACK_INVARIANT_FEATURE_DIM)
    assert float(r_keep[0, kpf.COL_METER]) == pytest.approx(12.0 / 30.0)
    assert float(r_drop[0, kpf.COL_METER]) == 0.0
    # fast (<=0.25b): 2/5=0.40; eighth (0.25..0.5b]: 2/5=0.40
    assert float(r_keep[0, -2]) == pytest.approx(0.40, abs=1e-5)
    assert float(r_keep[0, -1]) == pytest.approx(0.40, abs=1e-5)

    # Zero-prob aug is a no-op; active aug keeps pack-invariant cols synced and finite.
    r_aug, *_ = kpa.apply_s1_grid_augmentation(
        r_drop,
        np.zeros((6, 32), dtype=np.float16),
        np.zeros(6, dtype=np.int8),
        np.zeros(6, dtype=np.uint8),
        np.zeros(6, dtype=np.uint8),
        stems=np.ones((6, 20), dtype=np.float16),
        max_len=16,
        rng=np.random.default_rng(7),
        drop_prob=0.25,
        insert_prob=0.25,
        dt_jitter_sec=0.01,
    )
    assert r_aug.shape[1] == kpf.RHYTHM_PACK_INVARIANT_FEATURE_DIM
    assert bool(np.all(np.isfinite(r_aug)))
    assert float(r_aug[0, kpf.RHYTHM_FEATURE_DIM]) == pytest.approx(
        float(r_drop[0, kpf.RHYTHM_FEATURE_DIM])
    )


def test_chart_rate_head_padding_invariance_and_train_cli_config(
    tmp_path: pathlib.Path,
) -> None:
    cfg = kp.KindPlannerConfig(
        d_model=16,
        n_heads=2,
        n_layers=1,
        ffn_mult=2,
        conv_kernel=3,
        dropout=0.0,
        audio_dropout=0.0,
        use_stems48=True,
        use_accomp_hpss48=True,
        use_spectral48_44k=True,
        use_chart_rate_head=True,
        drop_raw_meter=False,
        use_pack_invariant_rhythm=True,
        rhythm_dim=kpf.RHYTHM_PACK_INVARIANT_FEATURE_DIM,
        muq_dim=32,
    )
    torch.manual_seed(0)
    model = kp.BidirectionalNoteKindPlanner(cfg).eval()
    r = torch.randn(1, 5, kpf.RHYTHM_PACK_INVARIANT_FEATURE_DIM)
    m = torch.randn(1, 5, 32)
    st = torch.randn(1, 5, kpf.STEMS_POOLED_DIM)
    hp = torch.randn(1, 5, kpf.ACCOMP_HPSS_POOLED_DIM)
    sp = torch.randn(1, 5, kpf.SPECTRAL48_44K_POOLED_DIM)
    out_exact = model(
        r,
        m,
        valid_mask=torch.ones(1, 5, dtype=torch.bool),
        stems=st,
        accomp_hpss=hp,
        spectral=sp,
    )
    out_pad = model(
        torch.cat([r, torch.randn(1, 3, r.shape[-1])], dim=1),
        torch.cat([m, torch.randn(1, 3, m.shape[-1])], dim=1),
        valid_mask=torch.tensor([[True] * 5 + [False] * 3]),
        stems=torch.cat([st, torch.randn(1, 3, st.shape[-1])], dim=1),
        accomp_hpss=torch.cat([hp, torch.randn(1, 3, hp.shape[-1])], dim=1),
        spectral=torch.cat([sp, torch.randn(1, 3, sp.shape[-1])], dim=1),
    )
    assert out_exact["chart_rate_logits"].shape == (1, 2)
    torch.testing.assert_close(
        out_exact["chart_rate_logits"],
        out_pad["chart_rate_logits"],
        atol=1e-5,
        rtol=1e-5,
    )
    with pytest.raises(ValueError, match="accomp_hpss"):
        model(
            r,
            m,
            valid_mask=torch.ones(1, 5, dtype=torch.bool),
            stems=st,
            spectral=sp,
        )
    with pytest.raises(ValueError, match="spectral"):
        model(
            r,
            m,
            valid_mask=torch.ones(1, 5, dtype=torch.bool),
            stems=st,
            accomp_hpss=hp,
        )

    # Validate the audited Stage-2A JSON config maps cleanly onto train_cli parser.
    cfg_path = pathlib.Path(
        "configs/stage2a/stage2a_bi_conformer_muq_stems48_hpss88_s1grid_s42.json"
    )
    blob = json.loads(cfg_path.read_text(encoding="utf-8"))
    ns = kp_cli.build_parser().parse_args(["--output_dir", str(tmp_path / "out")])
    unknown = [k for k in blob if not hasattr(ns, k)]
    assert unknown == [], f"Unknown config keys: {unknown}"
    assert blob["use_accomp_hpss48"] is True
    assert blob["use_spectral48_44k"] is True
    assert blob["use_pack_invariant_rhythm"] is True
    assert blob["drop_raw_meter"] is False
    assert blob["use_chart_rate_head"] is True

    # End-to-end tiny train_cli run exercising all new heads + metrics.
    pool_dir = tmp_path / "tiny_pool"
    pool_dir.mkdir()
    total = 16
    (pool_dir / "meta.json").write_text(
        json.dumps(
            {
                "charts": [
                    {
                        "offset": 0,
                        "length": 8,
                        "audio_path": "a.ogg",
                        "difficulty": "easy",
                        "suite": "allpad",
                    },
                    {
                        "offset": 8,
                        "length": 8,
                        "audio_path": "b.ogg",
                        "difficulty": "hard",
                        "suite": "id_mg",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    np.save(
        pool_dir / "rhythm.npy",
        np.zeros((total, kpf.RHYTHM_PACK_INVARIANT_FEATURE_DIM), dtype=np.float32),
    )
    np.save(
        pool_dir / "muq_unique.npy",
        np.zeros((total, kpf.MUQ_POOLED_DIM), dtype=np.float16),
    )
    np.save(pool_dir / "muq_row_idx.npy", np.arange(total, dtype=np.int32))
    np.save(
        pool_dir / "stems.npy",
        np.zeros((total, kpf.STEMS_POOLED_DIM), dtype=np.float16),
    )
    np.save(
        pool_dir / "accomp_hpss.npy",
        np.zeros((total, kpf.ACCOMP_HPSS_POOLED_DIM), dtype=np.float16),
    )
    np.save(
        pool_dir / "spectral.npy",
        np.zeros((total, kpf.SPECTRAL48_44K_POOLED_DIM), dtype=np.float16),
    )
    kind_arr = np.zeros(total, dtype=np.int8)
    kind_arr[2] = 2
    kind_arr[3] = 3
    kind_arr[9] = 1
    np.save(pool_dir / "kind.npy", kind_arr)
    np.save(pool_dir / "hold_active.npy", np.zeros(total, dtype=np.uint8))
    jmp_arr = np.zeros(total, dtype=np.uint8)
    jmp_arr[9] = 1
    np.save(pool_dir / "is_jump.npy", jmp_arr)
    pool = kpf.Stage2AChartPool(pool_dir)

    base_cfg = tmp_path / "base.json"
    base_cfg.write_text(json.dumps(_make_exp().as_dict()), encoding="utf-8")
    out_dir = tmp_path / "train_out"
    with (
        mock.patch.object(
            s2_loader, "load_selection_split", return_value=[], autospec=True
        ),
        mock.patch.object(
            kpf, "build_or_load_chart_pool", return_value=pool, autospec=True
        ),
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
    ):
        rc = kp_cli.main(
            [
                "--base_config",
                str(base_cfg),
                "--output_dir",
                str(out_dir),
                "--use_stems48",
                "--use_accomp_hpss48",
                "--use_spectral48_44k",
                "--use_pack_invariant_rhythm",
                "--use_chart_rate_head",
                "--chart_rate_weight",
                "0.25",
                "--s1_grid_drop_prob",
                "0.1",
                "--d_model",
                "16",
                "--n_heads",
                "4",
                "--n_layers",
                "1",
                "--epochs",
                "1",
                "--batch_size",
                "2",
                "--device",
                "cpu",
            ]
        )
    assert rc == 0
    metrics = json.loads((out_dir / "val_metrics.json").read_text(encoding="utf-8"))
    assert "chart_jmp_rate_mae" in metrics["final_228v"]["all"]
    assert "chart_hs_rate_r" in metrics["final_228v"]["all"]


def test_runtime_muq_only_vs_hpss88_and_batched_solo_parity(
    tmp_path: pathlib.Path,
) -> None:
    grid = _make_grid(n_beats=4)
    muq = np.ones((200, 16), dtype=np.float32) * 0.2
    pre = selection_audio.PreloadedSelectionAudio(
        sel_pair=(nn.Linear(4, 4), _make_exp()),
        sel_ens=None,
        song_audio=muq,
        song_audio_map=None,
    )
    specs = [
        ("Easy", np.array([0.25, 0.5, 1.0], dtype=np.float64), 4, 1.0),
        ("Hard", np.array([0.25, 0.5, 0.75, 1.0], dtype=np.float64), 8, 2.0),
    ]

    # 1. MuQ-only checkpoint never resolves stems48/accomp_hpss48/spectral48_44k.
    cfg_muq = kp.KindPlannerConfig(
        d_model=16, n_heads=2, n_layers=1, ffn_mult=2, conv_kernel=3, muq_dim=32
    )
    ckpt_muq = tmp_path / "muq_only.pt"
    torch.save(
        {
            "model_cfg": dataclasses.asdict(cfg_muq),
            "model_state_dict": kp.BidirectionalNoteKindPlanner(cfg_muq).state_dict(),
        },
        ckpt_muq,
    )
    with (
        mock.patch.object(
            stage1_inference, "resolve_beat_synced_stems48_44k", autospec=True
        ) as m_st,
        mock.patch.object(
            stage1_inference, "resolve_beat_synced_accomp_hpss48", autospec=True
        ) as m_hp,
        mock.patch.object(
            spectral48, "compute_beat_synced_spectral48_44k_features", autospec=True
        ) as m_sp,
    ):
        out_muq = kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
            ckpt_muq,
            chart_specs=specs,
            beat_grid=grid,
            audio_path="missing_sidecars.ogg",
            preloaded=pre,
            device="cpu",
        )
    assert m_st.call_count == 0
    assert m_hp.call_count == 0
    assert m_sp.call_count == 0
    assert out_muq.chart_rates_by_diff is None

    # 2. Full hpss88 + chart_rate_head resolves each sidecar once and matches solo exactly.
    cfg_full = kp.KindPlannerConfig(
        d_model=16,
        n_heads=2,
        n_layers=1,
        ffn_mult=2,
        conv_kernel=3,
        dropout=0.0,
        audio_dropout=0.0,
        use_stems48=True,
        use_accomp_hpss48=True,
        use_spectral48_44k=True,
        use_pack_invariant_rhythm=True,
        use_chart_rate_head=True,
        rhythm_dim=kpf.RHYTHM_PACK_INVARIANT_FEATURE_DIM,
        muq_dim=32,
    )
    torch.manual_seed(3)
    ckpt_full = tmp_path / "full_hpss88.pt"
    torch.save(
        {
            "model_cfg": dataclasses.asdict(cfg_full),
            "model_state_dict": kp.BidirectionalNoteKindPlanner(cfg_full).state_dict(),
        },
        ckpt_full,
    )
    stems = np.full((4, 48, kpf.STEMS48_44K_DIM), 0.1, dtype=np.float16)
    hpss = np.full((4, 48, kpf.ACCOMP_HPSS48_DIM), 0.2, dtype=np.float16)
    spec = np.full((4, 48, kpf.SPECTRAL48_44K_DIM), 0.3, dtype=np.float16)

    with pytest.raises(ValueError, match="accomp_hpss48"):
        kp.predict_chart_kind_priors_and_posteriors(
            ckpt_full,
            times_sec=specs[0][1],
            beat_grid=grid,
            audio_path="song.ogg",
            difficulty="easy",
            meter=4,
            target_density=1.0,
            device="cpu",
            stems48=stems,
            song_muq=muq,
        )

    with (
        mock.patch.object(
            stage1_inference,
            "resolve_beat_synced_stems48_44k",
            return_value=stems,
            autospec=True,
        ) as m_st2,
        mock.patch.object(
            stage1_inference,
            "resolve_beat_synced_accomp_hpss48",
            return_value=hpss,
            autospec=True,
        ) as m_hp2,
        mock.patch.object(
            spectral48,
            "compute_beat_synced_spectral48_44k_features",
            return_value=spec,
            autospec=True,
        ) as m_sp2,
    ):
        out_full = kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
            ckpt_full,
            chart_specs=specs,
            beat_grid=grid,
            audio_path="song.ogg",
            preloaded=pre,
            device="cpu",
        )
    assert m_st2.call_count == 1
    assert m_hp2.call_count == 1
    assert m_sp2.call_count == 1
    assert out_full.chart_rates_by_diff is not None
    assert set(out_full.chart_rates_by_diff.keys()) == {"Easy", "Hard"}
    # Single-chart call with use_chart_rate_head=True must also populate chart_rates_by_diff.
    out_single = kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
        ckpt_full,
        chart_specs=[specs[0]],
        beat_grid=grid,
        audio_path="song.ogg",
        preloaded=pre,
        device="cpu",
        stems48=stems,
        accomp_hpss48=hpss,
        spectral48_44k=spec,
    )
    assert out_single.chart_rates_by_diff is not None
    np.testing.assert_allclose(
        out_single.chart_rates_by_diff["Easy"],
        out_full.chart_rates_by_diff["Easy"],
        atol=1e-5,
    )
    np.testing.assert_allclose(
        out_single.posteriors_by_diff["Easy"],
        out_full.posteriors_by_diff["Easy"],
        atol=1e-5,
    )
    for dname, onsets, meter, td in specs:
        cr = out_full.chart_rates_by_diff[dname]
        assert 0.0 < cr[0] < 1.0 and 0.0 < cr[1] < 1.0
        s_hs, s_he, s_jmp, s_post = kp.predict_chart_kind_priors_and_posteriors(
            ckpt_full,
            times_sec=onsets,
            beat_grid=grid,
            audio_path="song.ogg",
            difficulty=dname.lower(),
            meter=meter,
            target_density=td,
            device="cpu",
            stems48=stems,
            accomp_hpss48=hpss,
            spectral48_44k=spec,
            song_muq=muq,
        )
        np.testing.assert_allclose(
            out_full.hold_start_probs_by_diff[dname], s_hs, atol=1e-5
        )
        np.testing.assert_allclose(
            out_full.hold_end_probs_by_diff[dname], s_he, atol=1e-5
        )
        np.testing.assert_allclose(out_full.jump_probs_by_diff[dname], s_jmp, atol=1e-5)
        np.testing.assert_allclose(
            out_full.posteriors_by_diff[dname], s_post, atol=1e-5
        )

    # Batched helper exposes empty-chart cleanly.
    empty_res = kp_batch.predict_charts_kind_outputs_batched(
        ckpt_full,
        [
            kp_batch.KindPlannerChartInput(
                times_sec=np.zeros(0, dtype=np.float64),
                beat_grid=grid,
                audio_path="song.ogg",
                difficulty="easy",
                meter=4,
                target_density=1.0,
            )
        ],
        device="cpu",
    )
    assert empty_res[0].predicted_chart_rates is None


def test_rate_control_chart_rate_hook_and_backward_compat() -> None:
    base_h, base_j = rate_control.CP0_HIHOLD2_PAD_NOTE_KIND_BANDS["medium"]
    post = np.tile(np.log(np.array([[0.75, 0.05, 0.15, 0.05]])), (8, 1))
    assert rate_control.resolve_s2a_jump_adaptive_bands(
        "medium", post
    ) == rate_control.resolve_s2a_jump_adaptive_bands(
        "medium", post, predicted_chart_rates=None
    )
    h_out, j_out = rate_control.resolve_s2a_jump_adaptive_bands(
        "medium", post, predicted_chart_rates=(0.12, 0.18)
    )
    assert h_out == base_h
    assert j_out[0] == base_j[0]
    assert j_out[1] == pytest.approx(0.14)  # medium jump_max ceiling

    h_ad, j_ad = rate_control.resolve_s2a_chart_rate_adaptive_bands(
        "easy", (0.06, 0.10), stage2a_posteriors=post
    )
    assert h_ad == pytest.approx((0.07, 0.13))
    assert j_ad == pytest.approx((0.04, 0.08))
    assert rate_control.resolve_s2a_chart_rate_adaptive_bands(
        "easy", (float("nan"), 0.10), stage2a_posteriors=post
    ) == rate_control.resolve_s2a_adaptive_bands("easy", post)

    with rate_control.rate_control_bands_scope("cp0_hihold2_s2ajmp"):
        ctrl = rate_control.NoteKindRateController.for_difficulty(
            "medium", stage2a_posteriors=post, predicted_chart_rates=(0.12, 0.18)
        )
    assert ctrl.jump_max == pytest.approx(0.14)
    assert ctrl.hold_max == pytest.approx(base_h[1])


@pytest.mark.parametrize(
    ("name", "expected_stems"),
    [
        ("stage2a_bi_conformer_muq_stems48_s1grid_s42", True),
        ("stage2a_bi_conformer_muq_s42", False),
    ],
)
def test_shipped_release_stage2a_checkpoints_load_strict_and_infer(
    name: str, expected_stems: bool
) -> None:
    ckpt_path = _SHIPPED_RELEASE_DIR / name / "best_ema.pt"
    if not ckpt_path.is_file():
        pytest.skip(f"Shipped checkpoint not present: {ckpt_path}")
    flags = kp.kind_planner_feature_flags(ckpt_path)
    assert flags["use_stems48"] is expected_stems
    assert flags["use_accomp_hpss48"] is False
    assert flags["use_spectral48_44k"] is False
    assert flags["use_chart_rate_head"] is False
    assert flags["drop_raw_meter"] is False
    assert flags["use_pack_invariant_rhythm"] is False

    model = kp.load_kind_planner(ckpt_path, "cpu")
    assert model.accomp_hpss_proj is None
    assert model.spectral_proj is None
    assert model.chart_rate_head is None
    grid = _make_grid(n_beats=4)
    muq = np.zeros((200, kpf.MUQ_DIM), dtype=np.float32)
    stems = (
        np.zeros((4, 48, kpf.STEMS48_44K_DIM), dtype=np.float16)
        if expected_stems
        else None
    )
    p_hs, p_he, p_jmp, post = kp.predict_chart_kind_priors_and_posteriors(
        ckpt_path,
        times_sec=np.array([0.25, 0.5, 1.0], dtype=np.float64),
        beat_grid=grid,
        audio_path="dummy.ogg",
        difficulty="challenge",
        meter=10,
        target_density=2.0,
        device="cpu",
        stems48=stems,
        song_muq=muq,
    )
    assert p_hs.shape == (3,) and p_he.shape == (3,) and p_jmp.shape == (3,)
    assert post.shape == (3, kp.STAGE2A_POSTERIOR_DIM)
    assert bool(np.all(np.isfinite(post)))


def test_hpss88_remaining_runtime_batch_model_and_rate_control_branches(
    tmp_path: pathlib.Path,
) -> None:
    # 1. kind_planner_runtime.resolve_beat_synced_spectral48_44k with real audio file
    #    (both active phase1 cache miss+hit and phase1_cache=None).
    wav_path = tmp_path / "tone.wav"
    wav_path.write_bytes(b"fake")
    grid = _make_grid(n_beats=4)
    fake_y = np.zeros(44100, dtype=np.float32)
    fake_frames = (
        np.zeros((10, kpf.SPECTRAL48_44K_DIM), dtype=np.float32),
        np.linspace(0.0, 1.0, 10, dtype=np.float64),
    )
    fake_aligned = np.zeros((4, 48, kpf.SPECTRAL48_44K_DIM), dtype=np.float32)
    p1_cache: dict[str, object] = {}
    with (
        mock.patch.object(
            kind_planner_runtime.beat_grid_mod,
            "load_mono_audio_cached",
            return_value=(fake_y, 44100),
            autospec=True,
        ) as m_load,
        mock.patch.object(
            spectral48,
            "extract_spectral48_44k_frame_features",
            return_value=fake_frames,
            autospec=True,
        ) as m_ext,
        mock.patch.object(
            spectral48,
            "align_spectral48_features_to_beats",
            return_value=fake_aligned,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "get_active_phase1_audio_cache",
            return_value=p1_cache,
            autospec=True,
        ),
    ):
        r1 = kind_planner_runtime.resolve_beat_synced_spectral48_44k(
            str(wav_path), grid
        )
        r2 = kind_planner_runtime.resolve_beat_synced_spectral48_44k(
            str(wav_path), grid
        )
        assert r1.dtype == np.float16 and r2.dtype == np.float16
        assert m_load.call_count == 1 and m_ext.call_count == 1
    with (
        mock.patch.object(
            kind_planner_runtime.beat_grid_mod,
            "load_mono_audio_cached",
            return_value=(fake_y, 44100),
            autospec=True,
        ) as m_load2,
        mock.patch.object(
            stage1_inference,
            "get_active_phase1_audio_cache",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            spectral48,
            "compute_beat_synced_spectral48_features",
            return_value=fake_aligned,
            autospec=True,
        ) as m_comp2,
    ):
        r3 = kind_planner_runtime.resolve_beat_synced_spectral48_44k(
            str(wav_path), grid
        )
        assert r3.dtype == np.float16
        assert m_load2.call_count == 1 and m_comp2.call_count == 1

    # 2. model flags helpers + missing spectral48_44k / accomp_hpss48 guards in
    #    batch.py, predict_chart_kind_priors_and_posteriors, and GT-chart helper.
    cfg_full = kp.KindPlannerConfig(
        d_model=16,
        n_heads=2,
        n_layers=1,
        ffn_mult=2,
        conv_kernel=3,
        dropout=0.0,
        audio_dropout=0.0,
        use_stems48=True,
        use_accomp_hpss48=True,
        use_spectral48_44k=True,
        muq_dim=32,
    )
    ckpt_full = tmp_path / "full_flags.pt"
    torch.save(
        {
            "model_cfg": dataclasses.asdict(cfg_full),
            "model_state_dict": kp.BidirectionalNoteKindPlanner(cfg_full).state_dict(),
        },
        ckpt_full,
    )
    assert kp.kind_planner_requires_accomp_hpss48(ckpt_full) is True
    assert kp.kind_planner_requires_spectral48_44k(ckpt_full) is True

    stems = np.full((4, 48, kpf.STEMS48_44K_DIM), 0.1, dtype=np.float16)
    hpss = np.full((4, 48, kpf.ACCOMP_HPSS48_DIM), 0.2, dtype=np.float16)
    spec = np.full((4, 48, kpf.SPECTRAL48_44K_DIM), 0.3, dtype=np.float16)
    muq = np.ones((200, 16), dtype=np.float32) * 0.2
    times = np.array([0.25, 0.5, 1.0], dtype=np.float64)
    beats = grid.times_to_beats(times)

    with pytest.raises(ValueError, match="accomp_hpss48"):
        kp_batch.predict_charts_kind_priors_and_posteriors_batched(
            ckpt_full,
            [
                kp_batch.KindPlannerChartInput(
                    times_sec=times,
                    beat_grid=grid,
                    audio_path="song.ogg",
                    difficulty="easy",
                    meter=4,
                    target_density=1.0,
                    stems48=stems,
                    spectral48_44k=spec,
                    song_muq=muq,
                )
            ],
            device="cpu",
        )
    with pytest.raises(ValueError, match="spectral48_44k"):
        kp_batch.predict_charts_kind_priors_and_posteriors_batched(
            ckpt_full,
            [
                kp_batch.KindPlannerChartInput(
                    times_sec=times,
                    beat_grid=grid,
                    audio_path="song.ogg",
                    difficulty="easy",
                    meter=4,
                    target_density=1.0,
                    stems48=stems,
                    accomp_hpss48=hpss,
                    song_muq=muq,
                )
            ],
            device="cpu",
        )
    with pytest.raises(ValueError, match="spectral48_44k"):
        kp.predict_chart_kind_priors_and_posteriors(
            ckpt_full,
            times_sec=times,
            beat_grid=grid,
            audio_path="song.ogg",
            difficulty="easy",
            meter=4,
            target_density=1.0,
            device="cpu",
            stems48=stems,
            accomp_hpss48=hpss,
            song_muq=muq,
        )

    # Non-batched runtime fallback passing accomp_hpss48 + spectral48_44k kwargs (348, 350),
    # and omitting them for a MuQ-only checkpoint (347->349, 349->351).
    seen_kw: dict[str, object] = {}

    def _custom_pred(*_a: object, **kw: object) -> tuple[np.ndarray, ...]:
        seen_kw.clear()
        seen_kw.update(kw)
        z = np.zeros(len(times), dtype=np.float32)
        return (
            z,
            z,
            z,
            np.zeros((len(times), kp.STAGE2A_POSTERIOR_DIM), dtype=np.float32),
        )

    pre = selection_audio.PreloadedSelectionAudio(
        sel_pair=(nn.Linear(4, 4), _make_exp()),
        sel_ens=None,
        song_audio=muq,
        song_audio_map=None,
    )
    with mock.patch.object(
        kp,
        "predict_chart_kind_priors_and_posteriors",
        side_effect=_custom_pred,
        autospec=True,
    ):
        kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
            ckpt_full,
            chart_specs=[("Easy", times, 4, 1.0)],
            beat_grid=grid,
            audio_path="song.ogg",
            preloaded=pre,
            device="cpu",
            stems48=stems,
            accomp_hpss48=hpss,
            spectral48_44k=spec,
        )
    assert "accomp_hpss48" in seen_kw and "spectral48_44k" in seen_kw

    cfg_muq = kp.KindPlannerConfig(
        d_model=16, n_heads=2, n_layers=1, ffn_mult=2, conv_kernel=3, muq_dim=32
    )
    ckpt_muq = tmp_path / "muq_only_fb.pt"
    torch.save(
        {
            "model_cfg": dataclasses.asdict(cfg_muq),
            "model_state_dict": kp.BidirectionalNoteKindPlanner(cfg_muq).state_dict(),
        },
        ckpt_muq,
    )
    with mock.patch.object(
        kp,
        "predict_chart_kind_priors_and_posteriors",
        side_effect=_custom_pred,
        autospec=True,
    ):
        kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
            ckpt_muq,
            chart_specs=[("Easy", times, 4, 1.0)],
            beat_grid=grid,
            audio_path="song.ogg",
            preloaded=pre,
            device="cpu",
        )
    assert "accomp_hpss48" not in seen_kw and "spectral48_44k" not in seen_kw

    # GT-chart helper: missing/present .accomp_hpss48.npy & .spectral48_44k.npy (1106-1115).
    gt_audio = tmp_path / "gt_song.ogg"
    gt_audio.write_bytes(b"fake")
    np.save(tmp_path / "gt_song.stems48_44k.npy", stems)
    with pytest.raises(FileNotFoundError, match="accomp_hpss48"):
        kp.predict_chart_kind_posteriors_for_gt_chart(
            ckpt_full,
            times_sec=times,
            beats=beats,
            bpm=120.0,
            audio_path=gt_audio,
            difficulty="easy",
            meter=4.0,
            target_density=1.0,
            device="cpu",
            song_muq=muq,
        )
    np.save(tmp_path / "gt_song.accomp_hpss48.npy", hpss)
    with pytest.raises(FileNotFoundError, match="spectral48_44k"):
        kp.predict_chart_kind_posteriors_for_gt_chart(
            ckpt_full,
            times_sec=times,
            beats=beats,
            bpm=120.0,
            audio_path=gt_audio,
            difficulty="easy",
            meter=4.0,
            target_density=1.0,
            device="cpu",
            song_muq=muq,
        )
    np.save(tmp_path / "gt_song.spectral48_44k.npy", spec)
    gt_post = kp.predict_chart_kind_posteriors_for_gt_chart(
        ckpt_full,
        times_sec=times,
        beats=beats,
        bpm=120.0,
        audio_path=gt_audio,
        difficulty="easy",
        meter=4.0,
        target_density=1.0,
        device="cpu",
        song_muq=muq,
    )
    assert gt_post.shape == (len(times), kp.STAGE2A_POSTERIOR_DIM)

    # 3. rate_control branches: 439, 487->489, 531.
    post = np.tile(np.log(np.array([[0.75, 0.05, 0.15, 0.05]])), (8, 1))
    assert rate_control.resolve_s2a_chart_rate_adaptive_bands(
        "easy", None, stage2a_posteriors=post
    ) == rate_control.resolve_s2a_adaptive_bands("easy", post)
    assert rate_control.resolve_s2a_jump_adaptive_bands(
        "medium", post, predicted_chart_rates=(float("nan"), 0.1)
    ) == rate_control.resolve_s2a_jump_adaptive_bands("medium", post)
    with rate_control.rate_control_bands_scope(rate_control.S2A_ADAPTIVE_BANDS_NAME):
        h_s, j_s, _ = rate_control.resolve_pad_rate_control_spec(
            "easy", stage2a_posteriors=post, predicted_chart_rates=(0.06, 0.10)
        )
    assert (h_s, j_s) == rate_control.resolve_s2a_chart_rate_adaptive_bands(
        "easy", (0.06, 0.10), stage2a_posteriors=post
    )
