import pathlib
import tempfile
import time
import warnings
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking, e2e_eval, generator
from stepcovnet.stage1 import inference as stage1_inference
from tests.e2e_eval._e2e_eval_helpers import (
    _healthy_summary,
    _tiny_arrow_wrapper,
    _write_temp_manifest,
)


def test_sm_quantization_perf_profile_multiseed_silence_and_sweep() -> None:
    grid = beat_tracking.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    clean_sm = e2e_eval.compute_sm_quantization_stats(
        np.array([0.0, 0.5, 1.0], dtype=np.float64), grid
    )
    assert clean_sm["sm_tick_collisions"] == 0
    assert clean_sm["sm_quant_mae_ms"] == pytest.approx(0.0)

    collide_sm = e2e_eval.compute_sm_quantization_stats(
        np.array([0.500, 0.501], dtype=np.float64), grid
    )
    assert collide_sm["sm_tick_collisions"] == 1
    assert (
        "sm_collisions"
        in e2e_eval.compute_e2e_score({**_healthy_summary(), "sm_tick_collisions": 1})[
            "guardrail_failures"
        ]
    )

    warn_prof = e2e_eval.build_perf_profile(
        total_eval_s=320.0,
        audio_load_s=120.0,
        beat_track_s=50.0,
        stage1_s=50.0,
        stage2_s=80.0,
        scoring_s=20.0,
        cache_hits=3,
        cache_misses=1,
    )
    assert warn_prof["status"] == "WARN"
    assert len(warn_prof["warnings"]) == 2
    assert warn_prof["cache_hit_pct"] == pytest.approx(75.0)

    with (
        mock.patch.object(
            stage1_inference,
            "predict_itgpt_onsets_for_mert",
            return_value=np.array([0.5], dtype=np.float64),
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "needs_spectral48_transient",
            return_value=False,
            autospec=True,
        ),
    ):
        sil = e2e_eval.check_stage1_silence_fp(object(), threshold=0.5, device="cpu")
        assert sil["checked"] is True
        assert sil["silence_n_pred"] == 1
        assert sil["passed"] is False

    # Silence grounding with real use_beat_this_activations=True model passes zeroed beat_act.
    from stepcovnet.stage1.models.baselines import itgpt as itgpt_models

    act_model = itgpt_models.build_itgpt_placement_model(
        d_model=16,
        n_heads=2,
        n_enc_layers=1,
        dropout_rate=0.0,
        max_beats=16,
        audio_feature_type="mert",
        n_frames_per_beat=24,
        feature_dim=8,
        use_beat_this_activations=True,
    ).eval()
    assert act_model.beat_act_proj is not None
    with torch.no_grad():
        # Non-zero weight must still produce zero delta on zeroed silence beat_act.
        act_model.beat_act_proj.weight.fill_(2.0)
        act_model.beat_act_proj.bias.zero_()
        act_model.onset_head.bias.fill_(-6.0)
    captured_beat_act: list[np.ndarray | None] = []
    orig_pred = stage1_inference.predict_itgpt_onsets_for_mert

    def _spy_silence_pred(*args, **kwargs):
        by_nf_act = kwargs.get("beat_act_by_n_frames") or {}
        captured_beat_act.append(by_nf_act.get(24))
        return orig_pred(*args, **kwargs)

    with mock.patch.object(
        stage1_inference,
        "predict_itgpt_onsets_for_mert",
        side_effect=_spy_silence_pred,
        autospec=True,
    ):
        sil_act = e2e_eval.check_stage1_silence_fp(
            act_model, threshold=0.5, device="cpu"
        )
    assert len(captured_beat_act) == 1
    assert captured_beat_act[0] is not None
    assert captured_beat_act[0].shape == (16, 24, 2)
    assert float(np.abs(captured_beat_act[0]).sum()) == 0.0
    assert sil_act["checked"] is True
    assert sil_act["silence_n_pred"] == 0
    assert sil_act["passed"] is True

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        idx = _write_temp_manifest(
            root,
            manifest_name="idx.json",
            songs=[
                (
                    "pack_a",
                    "song_alpha",
                    [
                        (
                            "challenge",
                            10,
                            [0.5, 1.0, 1.5, 2.0],
                            ["1000", "0100", "0010", "0001"],
                        )
                    ],
                )
            ],
        )
        groups = e2e_eval.load_e2e_song_groups([idx], split="val")
        arrow_model = _tiny_arrow_wrapper()

        def _seed_decode_pack(
            chart_specs: list[tuple[np.ndarray, str, int, float]],
            *,
            selection_temperature: float = 1.0,
            selection_doublestep_penalty: float = 3.0,
            **_kwargs: object,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            assert selection_doublestep_penalty == pytest.approx(3.0)
            out: list[tuple[np.ndarray, np.ndarray]] = []
            for onsets, *_ in chart_specs:
                times = np.asarray(onsets, dtype=np.float64)
                codes = (
                    np.array([64, 16, 4, 1], dtype=np.int64)
                    if selection_temperature < 0.9
                    else np.array([1, 4, 16, 64], dtype=np.int64)
                )
                out.append((times, codes[: times.size]))
            return out

        with (
            mock.patch.object(
                beat_tracking, "estimate_beats", return_value=grid, autospec=True
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                return_value=({"challenge:10:0": np.array([0.5, 1.0, 1.5, 2.0])}, grid),
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_seed_decode_pack,
                autospec=True,
            ) as mock_decode,
        ):
            multi = e2e_eval.evaluate_e2e_pipeline(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                modes=("e2e",),
                seeds=(42, 123),
                check_silence_fp=False,
                cache_dir=root / "cache",
            )
            assert multi["modes"]["e2e"]["n_seeds"] == 2
            assert multi["modes"]["e2e"]["seeds"] == [42, 123]
            assert mock_decode.call_count == 1
            assert mock_decode.call_args.kwargs["seeds"] == [42, 123]
            assert len(mock_decode.call_args.args[0]) == 2

            sweep_reports = e2e_eval.evaluate_e2e_decoding_sweep(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                decoding_configs=[
                    e2e_eval.E2eDecodingConfig(selection_temperature=0.7),
                    e2e_eval.E2eDecodingConfig(selection_temperature=1.1),
                ],
                cache_dir=root / "cache",
                run_name_prefix="post",
            )
            assert len(sweep_reports) == 2
            assert [r["run_name"] for r in sweep_reports] == ["post_0", "post_1"]


def test_build_perf_profile_warns_on_slow_per_song_generation() -> None:
    prof = e2e_eval.build_perf_profile(
        total_eval_s=145.0,
        audio_load_s=2.0,
        beat_track_s=1.0,
        stage1_s=10.0,
        stage2_s=130.0,
        scoring_s=2.0,
        cache_hits=4,
        cache_misses=0,
        n_songs=4,
    )
    assert prof["status"] == "WARN"
    assert prof["gen_sec_per_song"] == pytest.approx(35.0)
    assert any("gen_sec_per_song>15s" in w for w in prof["warnings"])

    multi_pass = e2e_eval.build_perf_profile(
        total_eval_s=100.0,
        audio_load_s=2.0,
        beat_track_s=2.0,
        stage1_s=20.0,
        stage2_s=75.0,
        scoring_s=1.0,
        cache_hits=0,
        cache_misses=8,
        n_songs=4,
        n_stage1_passes=2,
        n_stage2_passes=3,
    )
    assert multi_pass["gen_sec_per_song"] == pytest.approx((10.0 + 25.0) / 4.0)
    assert multi_pass["status"] == "PASS"


def test_evaluate_e2e_two_phase_and_bucket_sort_ordering() -> None:
    """Both E2E evaluators finish all Stage-1 before Stage-2 and sort Phase 2 by bucket_len."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        long_times = [round(0.2 * (i + 1), 3) for i in range(1100)]
        long_rows = [["1000", "0100", "0010", "0001"][i % 4] for i in range(1100)]
        short_times = [0.5, 1.0, 1.5, 2.0]
        short_rows = ["1000", "0100", "0010", "0001"]
        idx = _write_temp_manifest(
            root,
            manifest_name="idx_order.json",
            songs=[
                ("pack_a", "song_long", [("challenge", 12, long_times, long_rows)]),
                ("pack_a", "song_short", [("challenge", 8, short_times, short_rows)]),
            ],
        )
        groups = e2e_eval.load_e2e_song_groups([idx], split="val")
        assert [g.song_key for g in groups] == ["pack_a/song_long", "pack_a/song_short"]

        arrow_model = _tiny_arrow_wrapper()
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 250.0, 0.5, dtype=np.float64),
            downbeat_times=np.arange(0.0, 250.0, 2.0, dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )
        events: list[tuple[str, str]] = []
        s2_temps: list[list[float]] = []

        def _fake_s1(
            audio_path: str, *_args: object, **_kwargs: object
        ) -> tuple[dict[str, np.ndarray], beat_tracking.BeatGrid]:
            sid = pathlib.Path(audio_path).stem
            events.append(("s1", sid))
            if sid == "song_long":
                return {
                    "challenge:12:0": np.asarray(long_times, dtype=np.float64)
                }, grid
            return {"challenge:8:0": np.asarray(short_times, dtype=np.float64)}, grid

        def _fake_s2(
            chart_specs: list[tuple[np.ndarray, str, int, float]],
            *,
            audio_path: str,
            **kwargs: object,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            sid = pathlib.Path(audio_path).stem
            events.append(("s2", sid))
            pcd = kwargs.get("per_chart_decoding")
            if isinstance(pcd, list):
                s2_temps.append([float(d["temperature"]) for d in pcd])
            out: list[tuple[np.ndarray, np.ndarray]] = []
            for onsets, *_ in chart_specs:
                arr = np.asarray(onsets, dtype=np.float64)
                codes = np.array([1, 4, 16, 64] * ((arr.size + 3) // 4), dtype=np.int64)
                out.append((arr, codes[: arr.size]))
            return out

        with (
            warnings.catch_warnings(record=True) as caught_warnings,
            mock.patch.object(
                beat_tracking, "estimate_beats", return_value=grid, autospec=True
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_s1,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_fake_s2,
                autospec=True,
            ),
        ):
            warnings.simplefilter("always", FutureWarning)
            report = e2e_eval.evaluate_e2e_pipeline(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                modes=("e2e",),
                seeds=(42,),
                check_silence_fp=False,
                cache_dir=None,
            )
            assert not [
                w for w in caught_warnings if issubclass(w.category, FutureWarning)
            ]
            assert report["n_songs"] == 2
            assert events == [
                ("s1", "song_long"),
                ("s1", "song_short"),
                ("s2", "song_short"),
                ("s2", "song_long"),
            ]

            events.clear()
            reports = e2e_eval.evaluate_e2e_decoding_sweep(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                decoding_configs=[
                    e2e_eval.E2eDecodingConfig(selection_temperature=0.8),
                    e2e_eval.E2eDecodingConfig(selection_temperature=1.0),
                ],
                modes=("e2e",),
                cache_dir=None,
                run_name_prefix="ord",
            )
            assert len(reports) == 2
            assert events[:2] == [("s1", "song_long"), ("s1", "song_short")]
            assert [sid for stage, sid in events[2:] if stage == "s2"] == [
                "song_short",
                "song_long",
            ]
            assert s2_temps == [[0.8, 1.0], [0.8, 1.0]]


def test_evaluate_e2e_live_telemetry_spike_quality_and_fail_fast(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Live watchdog streams phase lines, flags >3x spikes & collapse, and supports fail-fast."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        times30 = [round(0.15 * (i + 1), 3) for i in range(30)]
        rows30 = [["1000", "0100", "0010", "0001"][i % 4] for i in range(30)]
        idx = _write_temp_manifest(
            root,
            manifest_name="idx_tele.json",
            songs=[
                ("pack_a", "song_1", [("challenge", 8, times30, rows30)]),
                ("pack_a", "song_2", [("challenge", 8, times30, rows30)]),
                ("pack_a", "song_3", [("challenge", 8, times30, rows30)]),
            ],
        )
        groups = e2e_eval.load_e2e_song_groups([idx], split="val")
        arrow_model = _tiny_arrow_wrapper()
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 20.0, 0.5, dtype=np.float64),
            downbeat_times=np.arange(0.0, 20.0, 2.0, dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )
        base_clock = {"t": 0.0}

        def _fake_mono() -> float:
            base_clock["t"] += 0.01
            return base_clock["t"]

        def _fake_s1(
            _audio_path: str, *_args: object, **_kwargs: object
        ) -> tuple[dict[str, np.ndarray], beat_tracking.BeatGrid]:
            return {"challenge:8:0": np.asarray(times30, dtype=np.float64)}, grid

        def _fake_s2(
            chart_specs: list[tuple[np.ndarray, str, int, float]],
            *,
            audio_path: str,
            **_kwargs: object,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            if "song_3" in audio_path:
                # 5.0s for 30 steps = 166.7ms/step >> max(25ms, 3 * warm_med)
                base_clock["t"] += 5.0
                bad_codes = np.full((30,), 64, dtype=np.int64)
                return [
                    (np.asarray(onsets, dtype=np.float64), bad_codes[: len(onsets)])
                    for onsets, *_ in chart_specs
                ]
            good_codes = np.array([1, 4, 16, 64] * 8, dtype=np.int64)
            return [
                (np.asarray(onsets, dtype=np.float64), good_codes[: len(onsets)])
                for onsets, *_ in chart_specs
            ]

        with (
            mock.patch.object(time, "monotonic", side_effect=_fake_mono, autospec=True),
            mock.patch.object(
                beat_tracking, "estimate_beats", return_value=grid, autospec=True
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_s1,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_fake_s2,
                autospec=True,
            ),
        ):
            report = e2e_eval.evaluate_e2e_pipeline(
                groups,
                onset_model=object(),
                arrow_model=arrow_model,
                modes=("e2e",),
                seeds=(42,),
                check_silence_fp=False,
                cache_dir=None,
                progress=True,
                stage2_batch_size=1,
            )
            out = capsys.readouterr().out
            assert "[e2e phase1 1/3]" in out
            assert "[e2e phase2 3/3]" in out
            assert "[PERF WARNING] Phase2 rate spike on pack_a/song_3" in out
            assert "[QUALITY WARNING] Phase2 anomaly on pack_a/song_3" in out
            wd = report["perf_profile"]["live_watchdog"]
            assert wd["slow_events"] == 1
            assert wd["quality_events"] == 1

            with pytest.raises(RuntimeError, match="E2E fail-fast aborted"):
                e2e_eval.evaluate_e2e_pipeline(
                    groups,
                    onset_model=object(),
                    arrow_model=arrow_model,
                    modes=("e2e",),
                    seeds=(42,),
                    check_silence_fp=False,
                    cache_dir=None,
                    progress=True,
                    stage2_batch_size=1,
                    max_sec_per_song=1.0,
                )


def test_evaluate_e2e_superbatch_cross_song_and_onset_offload() -> None:
    """Cross-song super-batching packs same-bucket songs & matches batch_size=1 parity."""
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        t8 = [round(0.4 * (i + 1), 3) for i in range(8)]
        r8 = ["1000", "0100", "0010", "0001"] * 2
        idx = _write_temp_manifest(
            root,
            manifest_name="idx_sb.json",
            songs=[
                ("pack_a", "sb_1", [("challenge", 8, t8, r8)]),
                ("pack_a", "sb_2", [("challenge", 8, t8, r8)]),
                ("pack_a", "sb_3", [("challenge", 8, t8, r8)]),
            ],
        )
        groups = e2e_eval.load_e2e_song_groups([idx], split="val")
        arrow_model = _tiny_arrow_wrapper()
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 20.0, 0.5, dtype=np.float64),
            downbeat_times=np.arange(0.0, 20.0, 2.0, dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )

        # Verify OnsetEnsembleModelWrapper device helper moves all member modules cleanly.
        m0 = torch.nn.Linear(2, 2)
        m1 = torch.nn.Linear(2, 2)
        ens_wrap = stage1_inference.OnsetEnsembleModelWrapper(
            models=(m0, m1), weights=(0.5, 0.5)
        )
        e2e_eval._set_onset_model_device(ens_wrap, "cpu")
        assert m0.weight.device.type == "cpu" and m1.weight.device.type == "cpu"

        seen_calls: list[dict[str, object]] = []

        def _fake_s1(
            _audio_path: str, *_args: object, **_kwargs: object
        ) -> tuple[dict[str, np.ndarray], beat_tracking.BeatGrid]:
            return {"challenge:8:0": np.asarray(t8, dtype=np.float64)}, grid

        def _fake_s2(
            chart_specs: list[tuple[np.ndarray, str, int, float]],
            *,
            audio_paths: list[str] | None = None,
            preloaded_audios: list[object] | None = None,
            seeds: list[int] | None = None,
            **_kwargs: object,
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            seen_calls.append(
                {
                    "n": len(chart_specs),
                    "audio_paths": list(audio_paths)
                    if audio_paths is not None
                    else None,
                    "preloaded_len": (
                        len(preloaded_audios) if preloaded_audios is not None else None
                    ),
                    "seeds": list(seeds) if seeds is not None else None,
                }
            )
            codes = np.array([1, 4, 16, 64] * 2, dtype=np.int64)
            return [
                (np.asarray(onsets, dtype=np.float64), codes[: len(onsets)])
                for onsets, *_ in chart_specs
            ]

        with (
            mock.patch.object(
                beat_tracking, "estimate_beats", return_value=grid, autospec=True
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_s1,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_fake_s2,
                autospec=True,
            ),
        ):
            rep_sb = e2e_eval.evaluate_e2e_pipeline(
                groups,
                onset_model=ens_wrap,
                arrow_model=arrow_model,
                modes=("e2e",),
                seeds=(42,),
                check_silence_fp=False,
                cache_dir=None,
                stage2_batch_size=32,
            )
            assert len(seen_calls) == 1
            assert seen_calls[0]["n"] == 3
            assert len(seen_calls[0]["audio_paths"]) == 3  # type: ignore[arg-type]
            assert seen_calls[0]["preloaded_len"] == 3
            assert seen_calls[0]["seeds"] == [42, 42, 42]

            seen_calls.clear()
            rep_single = e2e_eval.evaluate_e2e_pipeline(
                groups,
                onset_model=ens_wrap,
                arrow_model=arrow_model,
                modes=("e2e",),
                seeds=(42,),
                check_silence_fp=False,
                cache_dir=None,
                stage2_batch_size=1,
            )
            assert len(seen_calls) == 3
            assert rep_sb["modes"]["e2e"]["e2e_score"] == pytest.approx(
                rep_single["modes"]["e2e"]["e2e_score"]
            )


def test_resolve_grid_target_density_scales_across_tempo_octaves() -> None:
    """Target density stays exact on matched grids and scales on octave mismatches."""
    bt_280 = np.arange(0.0, 20.0, 60.0 / 280.0, dtype=np.float64)
    bt_140 = np.arange(0.0, 20.0, 60.0 / 140.0, dtype=np.float64)
    ora_280 = beat_tracking.BeatGrid(
        beat_times=bt_280, downbeat_times=bt_280[::4], bpm=280.0, tracker="oracle"
    )
    act_140 = beat_tracking.BeatGrid(
        beat_times=bt_140, downbeat_times=bt_140[::4], bpm=140.0, tracker="beat_this"
    )
    # Matched grid leaves target_density untouched.
    assert e2e_eval._resolve_grid_target_density(
        1.15, oracle_grid=ora_280, active_grid=ora_280
    ) == pytest.approx(1.15)
    # Half-tempo active grid (140 vs 280 oracle) doubles target steps per active beat.
    assert e2e_eval._resolve_grid_target_density(
        1.15, oracle_grid=ora_280, active_grid=act_140
    ) == pytest.approx(2.30)
    # Double-tempo active grid halves target steps per active beat, clamped at [0.05, 4.0].
    assert e2e_eval._resolve_grid_target_density(
        2.0, oracle_grid=act_140, active_grid=ora_280
    ) == pytest.approx(1.0)


def test_group_phase2_superbatches_bfd_and_l2048_cap() -> None:
    """Best-Fit Decreasing packs non-adjacent small songs & caps L=2048 at B=32."""

    def _mk_item(
        key: str, n_charts: int, n_onsets: int
    ) -> tuple[
        e2e_eval.E2eSongGroup,
        dict[str, beat_tracking.BeatGrid],
        dict[str, list[np.ndarray]],
    ]:
        t_seq = np.linspace(1.0, 20.0, n_onsets, dtype=np.float64)
        bt = np.arange(0.0, 21.0, 0.5, dtype=np.float64)
        grid = beat_tracking.BeatGrid(
            beat_times=bt, downbeat_times=bt[::4], bpm=120.0, tracker="oracle"
        )
        charts = tuple(
            e2e_eval.E2eChartGroundTruth(
                song_key=key,
                normalized_id=key,
                difficulty=f"d{i}",
                meter=5 + i,
                gt_times_sec=t_seq,
                gt_arrow_codes=np.ones(n_onsets, dtype=np.int64),
                n_gt_beats=max(1, int(bt.size - 1)),
                target_density=float(n_onsets) / float(max(1, int(bt.size - 1))),
                gt_beats=np.zeros(n_onsets, dtype=np.float64),
            )
            for i in range(n_charts)
        )
        song = e2e_eval.E2eSongGroup(
            song_key=key,
            normalized_id=key,
            audio_path=f"{key}.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=charts,
        )
        return (song, {"e2e": grid}, {"e2e": [t_seq for _ in charts]})

    # Non-adjacent small songs interleaved with 30-chart songs must pack tightly,
    # and L=2048 gets cap=32 on >= 7.5 GiB CUDA (vs cap=16 for > 2048).
    items = [
        _mk_item("s30_a", 5, 100),  # 5 * 3 * 2 = 30
        _mk_item("s06_a", 1, 200),  # 1 * 3 * 2 = 6
        _mk_item("s30_b", 5, 300),  # 30
        _mk_item("s06_b", 1, 400),  # 6
        _mk_item("s12_a", 2, 500),  # 12
        _mk_item("s_l1536", 5, 1200),  # 30 at L=1536
        _mk_item("s_l2048", 5, 1600),  # 30 at L=2048
        _mk_item("s_l2560", 5, 2200),  # 30 at L=2560
    ]
    sorted_items = sorted(
        items, key=lambda it: e2e_eval._song_stage2_sort_key(it[0], it[2])
    )
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "mem_get_info",
            return_value=(7 * 1024**3, 8 * 1024**3),
            autospec=True,
        ),
    ):
        groups = e2e_eval._group_phase2_superbatches(
            sorted_items,
            modes=("e2e", "oracle_grid", "oracle_onsets"),
            n_seeds=2,
            stage2_batch_size=0,
            device="cuda",
        )
    summary = [(bl, cap, sorted(s[0].song_key for s in sb)) for bl, cap, sb in groups]
    assert summary == [
        (1024, 32, ["s30_a"]),
        (1024, 32, ["s30_b"]),
        (1024, 32, ["s06_a", "s06_b", "s12_a"]),
        (1536, 32, ["s_l1536"]),
        (2048, 32, ["s_l2048"]),
        (2560, 16, ["s_l2560"]),
    ]
