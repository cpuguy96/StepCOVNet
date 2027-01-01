from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import pathlib
import types as py_types
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking
from stepcovnet.desktop import models as desktop_models
from stepcovnet.desktop import updates as desktop_updates
from stepcovnet.e2e_eval import (
    bt_verifier_mining,
    eval_cli,
    eval_cli_helpers,
    multi_suite,
    partial_resume,
    runner,
    superbatch,
)
from stepcovnet.e2e_eval import (
    cli as e2e_cli,
)
from stepcovnet.e2e_eval import (
    types as e2e_types,
)
from stepcovnet.e2e_eval.sweeps import superbatch_sweep
from stepcovnet.generator import (
    cli as gen_cli,
)
from stepcovnet.generator import (
    kind_planner_runtime,
    pipeline,
    pipeline_pack,
    preset_downloads,
    preset_loading,
    presets,
)
from stepcovnet.stage2 import kind_planner as kp
from stepcovnet.stage2.kind_planner import features as kpf


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        rhythm_dim=kpf.RHYTHM_FEATURE_DIM,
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
    audio_path: pathlib.Path, n_beats: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    muq = rng.standard_normal((250, 16)).astype(np.float16)
    stems = rng.standard_normal((n_beats, 48, kpf.STEMS48_44K_DIM)).astype(np.float16)
    hpss = rng.standard_normal((n_beats, 48, kpf.ACCOMP_HPSS48_DIM)).astype(np.float16)
    spec = rng.standard_normal((n_beats, 48, kpf.SPECTRAL48_44K_DIM)).astype(np.float16)
    np.save(audio_path.with_suffix(".muq.npy"), muq)
    np.save(audio_path.with_suffix(".stems48_44k.npy"), stems)
    np.save(audio_path.with_suffix(".accomp_hpss48.npy"), hpss)
    np.save(audio_path.with_suffix(".spectral48_44k.npy"), spec)
    return muq, stems, hpss, spec


def _make_song(audio_path: pathlib.Path, grid: beat_tracking.BeatGrid):
    gt_times = np.array([0.25, 0.75, 1.25, 1.75], dtype=np.float64)
    chart = e2e_types.E2eChartGroundTruth(
        song_key="pack/song",
        normalized_id="song",
        difficulty="challenge",
        meter=12,
        target_density=2.0,
        n_gt_beats=int(grid.n_beats),
        gt_times_sec=gt_times,
        gt_beats=np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float64),
        gt_arrow_codes=np.array([1, 2, 4, 8], dtype=np.int64),
    )
    return e2e_types.E2eSongGroup(
        song_key="pack/song",
        normalized_id="song",
        audio_path=str(audio_path),
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )


def _write_preset_json(
    path: pathlib.Path,
    *,
    s1_rel: str,
    s2_rel: str,
    kp_rels: list[str],
    kp_weights: list[float] | None = None,
    kp_shas: list[str] | None = None,
    single_kp_rel: str | None = None,
    single_kp_sha: str = "",
) -> pathlib.Path:
    decoding: dict[str, object] = {}
    if single_kp_rel is not None:
        decoding["selection_kind_planner_path"] = single_kp_rel
    if kp_rels:
        decoding["selection_kind_planner_paths"] = kp_rels
    if kp_weights is not None:
        decoding["selection_kind_planner_weights"] = kp_weights
    stage2: dict[str, object] = {
        "models": [{"path": s2_rel, "weight": 1.0}],
        "blend_mode": "probs",
        "meta_stacker_path": None,
        "decoding": decoding,
    }
    if single_kp_sha:
        stage2["kind_planner_sha256"] = single_kp_sha
    if kp_shas is not None:
        stage2["kind_planner_sha256s"] = kp_shas
    payload = {
        "schema_version": presets.SCHEMA_VERSION,
        "name": path.stem,
        "version": "2026.12.31-test",
        "description": "Stage-2A ensemble test preset",
        "stage1": {"models": [{"path": s1_rel, "weight": 1.0}], "threshold": 0.5},
        "stage2": stage2,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _sig_kwargs(decoding: e2e_types.E2eDecodingConfig) -> dict[str, object]:
    return {
        "suite": multi_suite.SuiteSpec(name="s", training_index_paths=("dummy.json",)),
        "split": "val",
        "exclude_normalized_ids": (),
        "exclude_bundles": (),
        "exclude_difficulties": (),
        "max_songs": 0,
        "difficulties": None,
        "modes": ("e2e",),
        "seeds": (42,),
        "check_silence_fp": False,
        "onset_paths": (),
        "onset_weights": None,
        "onset_hold_weights": None,
        "onset_jump_weights": None,
        "onset_intro_weights": None,
        "arrow_paths": (),
        "arrow_weights": None,
        "arrow_blend_mode": "probs",
        "arrow_meta_stacker_path": None,
        "selection_weight_int8": False,
        "decoding": decoding,
        "sweep_cfgs": None,
        "run_name": "r",
    }


def _fp_kwargs(decoding: e2e_types.E2eDecodingConfig) -> dict[str, object]:
    return {
        "training_index_paths": ("dummy.json",),
        "preset": None,
        "split": "val",
        "exclude_normalized_ids": (),
        "exclude_bundles": (),
        "exclude_difficulties": (),
        "max_songs": 0,
        "difficulties": None,
        "modes": ("e2e",),
        "seeds": (42,),
        "check_silence_fp": False,
        "onset_paths": (),
        "onset_weights": None,
        "onset_hold_weights": None,
        "onset_jump_weights": None,
        "onset_intro_weights": None,
        "onset_combiner_path": None,
        "arrow_paths": (),
        "arrow_weights": None,
        "arrow_blend_mode": "probs",
        "arrow_meta_stacker_path": None,
        "selection_weight_int8": False,
        "decoding": decoding,
    }


def test_e2e_eval_cli_sweep_signatures_and_runtime(tmp_path: pathlib.Path) -> None:
    kp.release_cached_kind_planners()
    m1 = _save_kp_ckpt(tmp_path / "m1.pt", seed=11, use_stems48=True)
    m2 = _save_kp_ckpt(
        tmp_path / "m2.pt",
        seed=12,
        use_accomp_hpss48=True,
        use_spectral48_44k=True,
        use_chart_rate_head=True,
    )
    parser = eval_cli.build_parser()
    args = parser.parse_args(
        [
            "--training_index_paths",
            "dummy.json",
            "--selection_kind_planner_paths",
            str(m1),
            str(m2),
            "--selection_kind_planner_weights",
            "0.4",
            "0.6",
        ]
    )
    eval_cli_helpers.validate_cli_args(parser, args)
    cfg = e2e_cli._build_decoding_from_args(args)
    assert cfg.selection_kind_planner_paths == (str(m1), str(m2))
    assert cfg.selection_kind_planner_weights == (0.4, 0.6)
    assert cfg.kind_planner_spec() == ((str(m1), str(m2)), (0.4, 0.6))

    bad_args = parser.parse_args(
        [
            "--training_index_paths",
            "dummy.json",
            "--selection_kind_planner_weights",
            "0.5",
        ]
    )
    with pytest.raises(SystemExit):
        eval_cli_helpers.validate_cli_args(parser, bad_args)

    sweep_p = tmp_path / "sweep.json"
    sweep_p.write_text(
        json.dumps(
            [
                {
                    "selection_kind_planner_paths": [str(m1), str(m2)],
                    "selection_kind_planner_weights": [0.2, 0.8],
                },
                {
                    "selection_kind_planner_paths": [str(m1), str(m2)],
                    "selection_kind_planner_weights": [0.8, 0.2],
                },
            ]
        ),
        encoding="utf-8",
    )
    sweep_cfgs = eval_cli_helpers.load_sweep_configs(str(sweep_p), cfg)
    assert sweep_cfgs[0].selection_kind_planner_weights == (0.2, 0.8)
    assert sweep_cfgs[1].selection_kind_planner_weights == (0.8, 0.2)

    bad_sweep_1 = tmp_path / "bad_sweep_1.json"
    bad_sweep_1.write_text(
        json.dumps([{"selection_kind_planner_paths": str(m1)}]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="must be a list of path strings"):
        eval_cli_helpers.load_sweep_configs(str(bad_sweep_1), cfg)

    for bad_item in (None, 123, "   "):
        bad_sweep_entry = tmp_path / "bad_sweep_entry.json"
        bad_sweep_entry.write_text(
            json.dumps([{"selection_kind_planner_paths": [str(m1), bad_item]}]),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="must be a non-empty string"):
            eval_cli_helpers.load_sweep_configs(str(bad_sweep_entry), cfg)

    bad_sweep_2 = tmp_path / "bad_sweep_2.json"
    bad_sweep_2.write_text(
        json.dumps([{"selection_kind_planner_weights": "bad"}]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="must be a list of positive floats"):
        eval_cli_helpers.load_sweep_configs(str(bad_sweep_2), cfg)

    sig_a = multi_suite.compute_suite_run_signature(**_sig_kwargs(sweep_cfgs[0]))
    sig_b = multi_suite.compute_suite_run_signature(**_sig_kwargs(sweep_cfgs[1]))
    sig_sw = multi_suite.compute_suite_run_signature(
        **{**_sig_kwargs(cfg), "sweep_cfgs": sweep_cfgs}
    )
    assert sig_a != sig_b and sig_sw != sig_a

    fp_a = partial_resume.compute_eval_config_fingerprint(**_fp_kwargs(sweep_cfgs[0]))
    fp_b = partial_resume.compute_eval_config_fingerprint(**_fp_kwargs(sweep_cfgs[1]))
    assert fp_a != fp_b

    audio_p = tmp_path / "song.wav"
    audio_p.write_bytes(b"")
    grid = _make_grid(8)
    muq, stems, hpss, spec = _make_sidecars(audio_p, 8)
    song = _make_song(audio_p, grid)
    fake_pre = py_types.SimpleNamespace(
        song_audio_map={("mert", ".muq.npy"): muq},
        sel_ens=None,
        sel_pair=(torch.nn.Linear(1, 1), py_types.SimpleNamespace()),
        song_audio=None,
    )
    timings = {
        "audio_load_s": 0.0,
        "beat_track_s": 0.0,
        "stage1_s": 0.0,
        "stage2_s": 0.0,
        "scoring_s": 0.0,
        "mode_elapsed:e2e": 0.0,
    }
    records: dict[str, list[dict[str, object]]] = {"e2e": []}
    counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
        "e2e": collections.defaultdict(list)
    }

    seen_posteriors: list[np.ndarray] = []

    def _fake_decode(specs, **kw):
        raw_posts = kw.get("stage2a_posteriors")
        if raw_posts is not None:
            for p in raw_posts:
                if p is not None:
                    seen_posteriors.append(np.asarray(p, dtype=np.float32).copy())
        return [(np.asarray(s[0]), np.ones(len(s[0]), dtype=np.int64)) for s in specs]

    with (
        mock.patch(
            "stepcovnet.generator.decode_pack_arrows_for_onsets",
            side_effect=_fake_decode,
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.e2e_eval.scoring.score_generated_chart",
            return_value={"n_pred_steps": 4, "ev_f1_20ms": 1.0},
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.musicality.audio.extract_audio_features_for_musicality",
            return_value=None,
            autospec=True,
        ),
    ):
        superbatch.evaluate_superbatch_with_decoding(
            [
                (song, {"e2e": grid}, {"e2e": [song.charts[0].gt_times_sec]}),
                (song, {"e2e": grid}, {"e2e": [song.charts[0].gt_times_sec]}),
            ],
            modes=("e2e",),
            cfg=cfg,
            seed_list=(42,),
            preloaded_per_song=(fake_pre, fake_pre),
            arrow_model=object(),
            max_batch_size=8,
            timings=timings,
            records_by_mode=records,
            counts_by_mode=counts,
            stems48_44k_by_song={"pack/song": {"e2e": stems}},
            accomp_hpss48_by_song={"pack/song": {"e2e": hpss}},
            spectral48_44k_by_song={"pack/song": {"e2e": spec}},
        )
        assert len(records["e2e"]) == 2
        seen_posteriors.clear()

        t_list = [dict(timings), dict(timings)]
        r_list = [{"e2e": []}, {"e2e": []}]
        c_list = [
            {"e2e": collections.defaultdict(list)},
            {"e2e": collections.defaultdict(list)},
        ]
        with mock.patch(
            "stepcovnet.e2e_eval.sweeps.superbatch_sweep_rerank.decode_sweep_pack_with_best_of_n",
            side_effect=_fake_decode,
            autospec=True,
        ):
            superbatch_sweep.evaluate_sweep_superbatch_impl(
                [(song, {"e2e": grid}, {"e2e": [song.charts[0].gt_times_sec]})],
                modes=("e2e",),
                decoding_configs=sweep_cfgs,
                seeds_per_cand=((42,), (42,)),
                preloaded_per_song=(fake_pre,),
                arrow_model=object(),
                max_batch_size=8,
                timings_list=t_list,
                records_list=r_list,
                counts_list=c_list,
                stems48_44k_by_song={"pack/song": {"e2e": stems}},
                accomp_hpss48_by_song={"pack/song": {"e2e": hpss}},
                spectral48_44k_by_song={"pack/song": {"e2e": spec}},
                score_fn=superbatch.score_decoded_chart_batch,
            )
        assert len(r_list[0]["e2e"]) == 1 and len(r_list[1]["e2e"]) == 1
        assert len(seen_posteriors) == 2
        assert not np.allclose(seen_posteriors[0], seen_posteriors[1])

    with pytest.raises(ValueError, match="at least one"):
        kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
            (), chart_specs=[], beat_grid=grid, audio_path=str(audio_p)
        )
    assert kind_planner_runtime.resolve_kind_planner_spec_paths(None) == ((), ())
    resolved_kp, resolved_w = kind_planner_runtime.resolve_kind_planner_spec_paths(
        None, [m1, m2], [0.4, 0.6]
    )
    assert len(resolved_kp) == 2 and resolved_w == pytest.approx((0.4, 0.6))

    s2a_pack = kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
        resolved_kp,
        chart_specs=[("challenge", song.charts[0].gt_times_sec, 12, 2.0)],
        beat_grid=grid,
        audio_path=str(audio_p),
        preloaded=fake_pre,
        device="cpu",
        stems48=stems,
        accomp_hpss48=hpss,
        spectral48_44k=spec,
        weights=resolved_w,
    )
    assert "challenge" in s2a_pack.posteriors_by_diff
    assert s2a_pack.chart_rates_by_diff is not None

    with mock.patch.object(
        kind_planner_runtime,
        "predict_pack_stage2a_priors_and_posteriors",
        return_value=s2a_pack,
        autospec=True,
    ) as m_pack:
        bt_out = bt_verifier_mining._resolve_song_stage2a_posteriors(
            resolved_kp, song, [0], fake_pre, "cpu", kp_weights=resolved_w
        )
        assert bt_out is not None and len(bt_out) == 1
        assert m_pack.call_args.kwargs["weights"] == resolved_w

    seen_phase1_flags: dict[str, bool] = {}

    def _capture_phase1(_songs, **_kw):
        seen_phase1_flags["stems"] = "out_stems48_44k_by_song" in _kw
        seen_phase1_flags["hpss"] = "out_accomp_hpss48_by_song" in _kw
        seen_phase1_flags["spec"] = "out_spectral48_44k_by_song" in _kw
        return [(song, {"e2e": grid}, {"e2e": [song.charts[0].gt_times_sec]})]

    with (
        mock.patch(
            "stepcovnet.e2e_eval.stage_helpers.resolve_phase1_for_songs",
            side_effect=_capture_phase1,
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.e2e_eval.sweeps.phase2_loop.preload_superbatch_audio",
            return_value=[fake_pre],
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.e2e_eval.superbatch.evaluate_superbatch_with_decoding",
            return_value=(0.01, 1, 4, 1, 0.0),
            autospec=True,
        ),
    ):
        runner.evaluate_e2e_pipeline(
            [song],
            onset_model=object(),
            arrow_model=object(),
            modes=("e2e",),
            decoding=cfg,
            device="cpu",
        )
    assert seen_phase1_flags == {"stems": True, "hpss": True, "spec": True}

    fake_cli_defs = {
        "arrow_model_path": "s2.pt",
        "selection_kind_planner_paths": [str(m1), str(m2)],
        "selection_kind_planner_weights": [0.4, 0.6],
    }
    synth_index = tmp_path / "training_index.json"
    synth_index.write_text(
        json.dumps(
            {
                "output_dir": str(tmp_path),
                "entries": [
                    {
                        "normalized_bundle": "id_pack_0",
                        "audio_relpath": audio_p.name,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with (
        mock.patch.object(
            bt_verifier_mining.e2e_dataset,
            "load_e2e_song_groups",
            return_value=[song],
            autospec=True,
        ),
        mock.patch.object(
            bt_verifier_mining.mining_guards,
            "check_resolved_bundle_allowed",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            bt_verifier_mining.mining_scoring,
            "validate_pairs_out_path",
            autospec=True,
        ),
        mock.patch.object(
            bt_verifier_mining.presets,
            "load_preset",
            return_value=py_types.SimpleNamespace(),
            autospec=True,
        ),
        mock.patch.object(
            bt_verifier_mining.preset_loading,
            "preset_cli_defaults",
            return_value=fake_cli_defs,
            autospec=True,
        ),
        mock.patch.object(
            bt_verifier_mining.preset_loading,
            "preset_generate_kwargs",
            return_value={},
            autospec=True,
        ),
        mock.patch.object(
            bt_verifier_mining.arrow_models,
            "load_arrow_models_auto",
            return_value=object(),
            autospec=True,
        ),
        mock.patch.object(
            bt_verifier_mining,
            "mine_song_group_pairs",
            return_value=([], 0, 0),
            autospec=True,
        ) as m_mine_song,
        mock.patch.object(
            bt_verifier_mining,
            "validate_and_write_pairs_json",
            return_value=tmp_path / "pairs.json",
            autospec=True,
        ),
    ):
        bt_verifier_mining.mine_bt_verifier_pairs(
            bt_verifier_mining.MiningConfig(
                preset="fast", index_paths=(str(synth_index),)
            ),
            tmp_path / "pairs.json",
        )
    assert m_mine_song.call_args.kwargs["kind_planner_path"] == (
        str(m1.resolve()),
        str(m2.resolve()),
    )
    assert m_mine_song.call_args.kwargs["kind_planner_weights"] == pytest.approx(
        (0.4, 0.6)
    )
    kp.release_cached_kind_planners()


def test_presets_downloads_pipeline_and_desktop_wiring(tmp_path: pathlib.Path) -> None:
    models_dir = tmp_path / "models" / "release"
    models_dir.mkdir(parents=True)
    s1 = models_dir / "s1.pt"
    s2 = models_dir / "s2.pt"
    kp1 = models_dir / "kp1_stems48.pt"
    kp2 = models_dir / "kp2_hpss88.pt"
    stale = models_dir / "old_unused.pt"
    for p, content in (
        (s1, b"s1"),
        (s2, b"s2"),
        (kp1, b"kp1"),
        (kp2, b"kp2"),
        (stale, b"stale"),
    ):
        p.write_bytes(content)

    presets_dir = tmp_path / "configs" / "generation"
    preset_path = _write_preset_json(
        presets_dir / "ens_test.json",
        s1_rel="models/release/s1.pt",
        s2_rel="models/release/s2.pt",
        kp_rels=["models/release/kp1_stems48.pt", "models/release/kp2_hpss88.pt"],
        kp_weights=[0.4, 0.6],
        kp_shas=[_sha256(kp1), _sha256(kp2)],
    )
    loaded = presets.load_preset(preset_path)
    assert loaded.stage2.kind_planner_sha256s == [_sha256(kp1), _sha256(kp2)]
    as_dict = presets.preset_to_dict(loaded)
    assert as_dict["stage2"]["kind_planner_sha256s"] == [_sha256(kp1), _sha256(kp2)]
    caps = presets.infer_preset_capabilities(loaded)
    assert {"stage2a", "stems48_44k", "accomp_hpss48"}.issubset(set(caps))

    assert preset_loading.preset_checkpoints_available(
        "ens_test", presets_dir=presets_dir, base_dir=tmp_path
    )
    cli_defs = preset_loading.preset_cli_defaults(loaded, base_dir=tmp_path)
    assert len(cli_defs["selection_kind_planner_paths"]) == 2
    assert cli_defs["selection_kind_planner_weights"] == [0.4, 0.6]
    preset_loading.verify_preset_hashes(loaded, base_dir=tmp_path)

    loaded_s2_calls: list[tuple[str, object]] = []
    fake_gen = py_types.SimpleNamespace(
        load_arrow_model_auto=lambda path, device: loaded_s2_calls.append(
            (str(path), device)
        ),
        load_arrow_models_auto=lambda *_a, **_kw: None,
    )
    preset_loading.load_preset_stage2_model(
        loaded,
        device="cpu",
        generator_mod=fake_gen,
        base_dir=tmp_path,
        verify_sha256=True,
    )
    assert len(loaded_s2_calls) == 1

    entries = dict(preset_downloads.iter_manifest_entries(loaded))
    assert entries["models/release/kp1_stems48.pt"] == _sha256(kp1)
    assert entries["models/release/kp2_hpss88.pt"] == _sha256(kp2)

    with mock.patch.object(
        presets, "get_default_presets_dir", return_value=presets_dir, autospec=True
    ):
        resolved_files = desktop_models._preset_resolved_paths(
            "ens_test", app_root=tmp_path
        )
        assert kp1.resolve() in resolved_files and kp2.resolve() in resolved_files
        ready, ready_n, total_n, *_ = desktop_models._preset_file_stats(
            "ens_test", app_root=tmp_path
        )
        assert ready is True and ready_n == 4 and total_n == 4
        sha_map, _ = desktop_models._collect_known_manifest_targets(app_root=tmp_path)
        assert sha_map[_sha256(kp1)] == "models/release/kp1_stems48.pt"
        assert sha_map[_sha256(kp2)] == "models/release/kp2_hpss88.pt"
        removed, _freed = desktop_updates.prune_superseded_release_checkpoints(
            tmp_path, only_if_portable=False
        )
        assert removed == 1
        assert kp1.is_file() and kp2.is_file() and not stale.exists()

    bad_p = presets_dir / "bad1.json"
    _write_preset_json(
        bad_p,
        s1_rel="models/release/s1.pt",
        s2_rel="models/release/s2.pt",
        kp_rels=[],
        single_kp_rel="models/release/kp1_stems48.pt",
        kp_shas=["abc"],
    )
    with pytest.raises(ValueError, match="without"):
        presets.load_preset(bad_p)

    bad_p2 = presets_dir / "bad2.json"
    _write_preset_json(
        bad_p2,
        s1_rel="models/release/s1.pt",
        s2_rel="models/release/s2.pt",
        kp_rels=["models/release/kp1_stems48.pt", "models/release/kp2_hpss88.pt"],
        kp_shas=["only_one"],
    )
    with pytest.raises(ValueError, match="length"):
        presets.load_preset(bad_p2)

    bad_raw = json.loads(preset_path.read_text(encoding="utf-8"))
    bad_raw["stage2"]["decoding"]["selection_kind_planner_paths"] = "not_a_list"
    bad_p3 = presets_dir / "bad3.json"
    bad_p3.write_text(json.dumps(bad_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a list or null"):
        presets.load_preset(bad_p3)

    bad_raw["stage2"]["decoding"]["selection_kind_planner_paths"] = [""]
    bad_p4 = presets_dir / "bad4.json"
    bad_p4.write_text(json.dumps(bad_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty string"):
        presets.load_preset(bad_p4)

    bad_raw["stage2"]["decoding"]["selection_kind_planner_paths"] = [
        "models/release/kp1_stems48.pt"
    ]
    bad_raw["stage2"]["decoding"]["selection_kind_planner_weights"] = "bad"
    bad_p5 = presets_dir / "bad5.json"
    bad_p5.write_text(json.dumps(bad_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a list or null"):
        presets.load_preset(bad_p5)

    bad_raw["stage2"]["decoding"]["selection_kind_planner_weights"] = None
    bad_raw["stage2"]["kind_planner_sha256s"] = 123
    bad_p6 = presets_dir / "bad6.json"
    bad_p6.write_text(json.dumps(bad_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a list of strings or null"):
        presets.load_preset(bad_p6)

    gen_args = gen_cli.PARSER.parse_args(
        ["--audio_path", "song.wav", "--selection_kind_planner_path", str(kp1)]
    )
    preset_loading.apply_preset_to_cli_args(
        gen_args,
        loaded,
        parser=gen_cli.PARSER,
        argv=["--audio_path", "song.wav", "--selection_kind_planner_path", str(kp1)],
        base_dir=tmp_path,
    )
    assert gen_args.selection_kind_planner_path == str(kp1)
    assert gen_args.selection_kind_planner_paths is None

    fake_s2a = kind_planner_runtime.Stage2APackOutputs(
        hold_start_probs_by_diff={"challenge": np.full(4, 0.1, dtype=np.float32)},
        hold_end_probs_by_diff={"challenge": np.full(4, 0.1, dtype=np.float32)},
        jump_probs_by_diff={"challenge": np.full(4, 0.1, dtype=np.float32)},
        posteriors_by_diff={
            "challenge": np.zeros((4, kp.STAGE2A_POSTERIOR_DIM), dtype=np.float32)
        },
        kind_probs_by_diff={"challenge": np.full((4, 4), 0.25, dtype=np.float32)},
    )
    grid = _make_grid(8)
    fake_s1 = py_types.SimpleNamespace(
        onset_model_supports_hold_probs=lambda _m: False,
        onset_model_supports_hold_end_probs=lambda _m: False,
        onset_model_supports_jump_probs=lambda _m: False,
        predict_itgpt_onsets_from_audio=lambda *_a, **_kw: (
            np.array([0.25, 0.75, 1.25, 1.75]),
            grid,
        ),
        predict_itgpt_pack_from_audio=lambda *_a, difficulties=(), **_kw: (
            {d.name: np.array([0.25, 0.75, 1.25, 1.75]) for d in difficulties},
            grid,
        ),
    )
    fake_pre = py_types.SimpleNamespace(
        sel_ens=None,
        sel_pair=(torch.nn.Linear(1, 1), py_types.SimpleNamespace()),
        song_audio=None,
        song_audio_map=None,
    )
    with (
        mock.patch.object(
            pipeline.arrow_models,
            "is_itgpt_placement_model",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            pipeline.arrow_models,
            "unpack_selection_arrow_ensemble",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            pipeline.arrow_models,
            "unpack_selection_arrow_model",
            return_value=fake_pre.sel_pair,
            autospec=True,
        ),
        mock.patch.object(
            pipeline.arrow_models,
            "resolve_facade_attr",
            return_value=fake_s1,
            autospec=True,
        ),
        mock.patch.object(
            pipeline.arrow_models,
            "resolve_facade_hook",
            side_effect=lambda name, default, **_kw: (
                (lambda *_a, **_kw2: fake_pre)
                if name == "preload_selection_audio_for_song"
                else (lambda *_a, **_kw2: (0.0, 15.0))
            ),
            autospec=True,
        ),
        mock.patch.object(
            pipeline.kind_planner_runtime,
            "predict_pack_stage2a_priors_and_posteriors",
            return_value=fake_s2a,
            autospec=True,
        ) as m_s2a,
        mock.patch.object(
            pipeline,
            "predict_notes_for_onsets",
            return_value=[("0.000", "1000")] * 4,
            autospec=True,
        ),
        mock.patch.object(
            pipeline_pack.selection_audio,
            "arrow_model_requires_stems48",
            return_value=False,
            autospec=True,
        ),
    ):
        pipeline.generate_output_data(
            audio_path="fake.wav",
            onset_model=object(),
            arrow_model=object(),
            selection_kind_planner_paths=(str(kp1), str(kp2)),
            selection_kind_planner_weights=(0.4, 0.6),
        )
        assert m_s2a.call_args.args[0] == (str(kp1), str(kp2))
        assert m_s2a.call_args.kwargs["weights"] == pytest.approx((0.4, 0.6))

        m_s2a.reset_mock()
        with (
            mock.patch.object(
                pipeline_pack.selection_audio,
                "build_selection_chart_for_onsets",
                return_value=py_types.SimpleNamespace(
                    times_sec=np.array([0.25, 0.75, 1.25, 1.75])
                ),
                autospec=True,
            ),
            mock.patch.object(
                pipeline_pack.selection_eval,
                "generate_charts_autoregressive_batched",
                side_effect=lambda _model, charts, *_a, **_kw: [
                    np.zeros(4, dtype=np.int64) for _ in charts
                ],
                autospec=True,
            ),
            mock.patch.object(
                pipeline_pack.selection_audio,
                "codes_to_note_rows",
                return_value=[("0.000", "1000")] * 4,
                autospec=True,
            ),
        ):
            pipeline.generate_output_data(
                audio_path="fake.wav",
                onset_model=object(),
                arrow_model=object(),
                all_difficulties=True,
                selection_roll_threshold=2.0,
                selection_kind_planner_paths=(str(kp1), str(kp2)),
                selection_kind_planner_weights=(0.4, 0.6),
            )
        assert m_s2a.call_args.args[0] == (str(kp1), str(kp2))
        assert m_s2a.call_args.kwargs["weights"] == pytest.approx((0.4, 0.6))
