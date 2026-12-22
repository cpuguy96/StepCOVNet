from __future__ import annotations

import concurrent.futures
import multiprocessing.context
import pathlib

import pytest

from stepcovnet.dataset_prep import spectral48_extract_cli


class _ImmediateFuture:
    def __init__(self, value: object) -> None:
        self._value = value

    def result(self) -> object:
        return self._value


def test_spectral48_cli_parallel_uses_spawn_and_as_completed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    song1 = tmp_path / "pack" / "ok_song" / "ok_song.ogg"
    song2 = tmp_path / "pack" / "bad_song" / "bad_song.ogg"
    jobs = [
        (str(song1), str(song1.with_suffix(".chart.json"))),
        (str(song2), str(song2.with_suffix(".chart.json"))),
    ]

    monkeypatch.setattr(
        spectral48_extract_cli,
        "_collect_song_jobs",
        lambda **_kwargs: (jobs, str(tmp_path)),
    )

    def _fake_process(
        job: tuple[str, str, str, int, int, int, bool],
    ) -> tuple[str, tuple[int, ...] | None, float, str | None, bool]:
        audio_path = job[0]
        if "bad_song" in audio_path:
            return audio_path, None, 0.05, "corrupt audio", True
        return audio_path, (4, 48, 32), 0.12, None, False

    monkeypatch.setattr(spectral48_extract_cli, "_process_one_song", _fake_process)

    recorded: dict[str, object] = {}

    class _FakePool:
        def __init__(
            self,
            *,
            max_workers: int,
            mp_context: multiprocessing.context.BaseContext,
        ) -> None:
            recorded["max_workers"] = max_workers
            recorded["start_method"] = mp_context.get_start_method()

        def __enter__(self) -> _FakePool:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def submit(
            self,
            fn: object,
            job: tuple[str, str, str, int, int, int, bool],
        ) -> _ImmediateFuture:
            assert callable(fn)
            return _ImmediateFuture(fn(job))

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _FakePool)
    monkeypatch.setattr(
        concurrent.futures,
        "as_completed",
        lambda futs: reversed(list(futs.keys())),
    )

    rc = spectral48_extract_cli.main(["--data_dir", str(tmp_path), "--workers", "2"])
    assert rc == 0
    assert recorded == {"max_workers": 2, "start_method": "spawn"}

    out = capsys.readouterr().out
    assert "[1/2] SKIP pack/bad_song/bad_song.ogg: corrupt audio" in out
    assert "[2/2] ok pack/ok_song/ok_song.ogg shape=(4, 48, 32)" in out
    assert "1/2 extracted, 0 existing skipped, 1 invalid/corrupt skipped." in out


def test_spectral48_cli_single_worker_skips_pool(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    song1 = tmp_path / "pack" / "one" / "one.ogg"
    jobs = [(str(song1), str(song1.with_suffix(".chart.json")))]
    monkeypatch.setattr(
        spectral48_extract_cli,
        "_collect_song_jobs",
        lambda **_kwargs: (jobs, str(tmp_path)),
    )
    monkeypatch.setattr(
        spectral48_extract_cli,
        "_process_one_song",
        lambda job: (job[0], (8, 48, 32), 0.25, None, False),
    )

    def _forbid_pool(**_kwargs: object) -> None:
        raise AssertionError(
            "ProcessPoolExecutor must not be constructed for workers=1"
        )

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _forbid_pool)

    rc = spectral48_extract_cli.main(["--data_dir", str(tmp_path), "--workers", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[1/1] ok pack/one/one.ogg shape=(8, 48, 32)" in out
    assert "1/1 extracted, 0 existing skipped, 0 invalid/corrupt skipped." in out


def test_spectral48_cli_jobs_processing_and_edge_cases(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import numpy as np

    from stepcovnet.dataset_prep import constants, models, training_index

    def _write_pack(
        song_id: str,
        *,
        bundle: str = "b",
        bpm: float = 120.0,
        times: list[float] | None = None,
        with_audio: bool = True,
    ) -> tuple[pathlib.Path, pathlib.Path]:
        sdir = tmp_path / bundle / song_id
        sdir.mkdir(parents=True, exist_ok=True)
        audio_p = sdir / f"{song_id}.ogg"
        if with_audio:
            audio_p.write_bytes(b"audio")
        t_list = [0.5, 1.0] if times is None else times
        pack = models.ParsedSongPack(
            schema_version=constants.SCHEMA_VERSION,
            normalized_bundle=bundle,
            normalized_id=song_id,
            source_pack_relpath=f"{bundle}/{song_id}",
            source_simfile=f"{song_id}.ssc",
            metadata=models.SimfileMetadata(
                title=song_id,
                artist="A",
                subtitle="",
                music_filename=audio_p.name,
                offset_sec=0.0,
                initial_bpm=bpm,
                bpm_segments=[models.BpmSegment(0.0, bpm)],
                selectable=True,
                timing_segments=[models.TimingSegment(0.0, 0.0, bpm)]
                if bpm > 0
                else [],
            ),
            charts=[
                models.ParsedChart(
                    summary=models.ChartSummary(
                        "dance-single", "hard", "standard", 8, "", "", len(t_list)
                    ),
                    times_sec=t_list,
                    arrow_rows=["1000"] * len(t_list),
                    column_codes=[64] * len(t_list),
                )
            ],
            default_chart_index=0,
            available_charts=[],
            audio_filename=audio_p.name,
            audio_source="music_tag",
            audio_resolved_relpath=audio_p.name,
            warnings=[],
        )
        cp = models.chart_json_path(tmp_path, bundle, song_id)
        cp.write_text(json.dumps(pack.as_dict()), encoding="utf-8")
        return audio_p, cp

    # Validation errors in _collect_song_jobs and main exit.
    with pytest.raises(SystemExit):
        spectral48_extract_cli.main([])
    with pytest.raises(ValueError, match="training_index.json"):
        spectral48_extract_cli._collect_song_jobs(
            training_index_path=str(tmp_path / "missing"), data_dir="", split="all"
        )
    with pytest.raises(ValueError, match="No .chart.json"):
        spectral48_extract_cli._collect_song_jobs(
            training_index_path="", data_dir=str(tmp_path), split="all"
        )

    # Corrupt chart skipped, no-audio skipped, valid song collected.
    corrupt_cp = tmp_path / "b" / "corrupt" / "corrupt.chart.json"
    corrupt_cp.parent.mkdir(parents=True, exist_ok=True)
    corrupt_cp.write_text("{bad", encoding="utf-8")
    _write_pack("no_audio", with_audio=False)
    a_ok, c_ok = _write_pack("ok_song")
    a_empty, c_empty = _write_pack("empty_song", times=[])
    a_bad_bpm, c_bad_bpm = _write_pack("bad_bpm", bpm=0.0)
    a_miss, c_miss = _write_pack("missing_audio_file", with_audio=False)

    jobs, root_s = spectral48_extract_cli._collect_song_jobs(
        training_index_path="", data_dir=str(tmp_path), split="all"
    )
    assert root_s == str(tmp_path)
    assert len(jobs) == 3

    # Also test training_index_path + split filter.
    entries = [
        training_index.TrainingIndexEntry(
            split="train",
            normalized_bundle="b",
            normalized_id="ok_song",
            chart_index=0,
            output_relpath="b/ok_song",
            difficulty="hard",
            meter=8,
            num_steps=2,
            audio_relpath="b/ok_song/ok_song.ogg",
            chart_relpath="b/ok_song/ok_song.chart.json",
        ),
        training_index.TrainingIndexEntry(
            split="val",
            normalized_bundle="b",
            normalized_id="empty_song",
            chart_index=0,
            output_relpath="b/empty_song",
            difficulty="hard",
            meter=8,
            num_steps=0,
            audio_relpath="b/empty_song/empty_song.ogg",
            chart_relpath="b/empty_song/empty_song.chart.json",
        ),
    ]
    idx = training_index.TrainingIndex(
        schema_version=constants.SCHEMA_VERSION,
        output_dir=str(tmp_path),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=1,
        val_fraction=0.5,
        created_at="2026-12-14T00:00:00Z",
        counts=training_index.counts_from_entries(entries),
        entries=entries,
    )
    idx_p = tmp_path / "training_index.json"
    training_index.save_training_index(idx, idx_p)
    jobs_train, _ = spectral48_extract_cli._collect_song_jobs(
        training_index_path=str(idx_p), data_dir="", split="train"
    )
    assert len(jobs_train) == 1

    # _process_one_song branches: invalid BPM, missing audio, empty beat times, normal, fullband, exception.
    out_empty = tmp_path / "out_empty.npy"
    assert (
        spectral48_extract_cli._process_one_song(
            (str(a_bad_bpm), str(c_bad_bpm), str(out_empty), 4, 22050, 64, False)
        )[4]
        is True
    )
    assert (
        spectral48_extract_cli._process_one_song(
            (str(a_miss), str(c_miss), str(out_empty), 4, 22050, 64, False)
        )[4]
        is True
    )
    res_empty = spectral48_extract_cli._process_one_song(
        (str(a_empty), str(c_empty), str(out_empty), 4, 22050, 64, False)
    )
    assert res_empty[4] is False and out_empty.is_file()

    monkeypatch.setattr(
        spectral48_extract_cli,
        "compute_beat_synced_spectral48_features",
        lambda *_a, **_k: np.zeros((2, 4, 32), dtype=np.float16),
    )
    monkeypatch.setattr(
        spectral48_extract_cli.spectral48,
        "compute_beat_synced_spectral48_44k_features",
        lambda *_a, **_k: np.zeros((2, 4, 48), dtype=np.float16),
    )
    res_std = spectral48_extract_cli._process_one_song(
        (str(a_ok), str(c_ok), str(tmp_path / "std.npy"), 4, 22050, 64, False)
    )
    res_fb = spectral48_extract_cli._process_one_song(
        (str(a_ok), str(c_ok), str(tmp_path / "fb.npy"), 4, 44100, 128, True)
    )
    assert res_std[1] == (2, 4, 32)
    assert res_fb[1] == (2, 4, 48)
    assert (
        spectral48_extract_cli._process_one_song(
            (str(a_ok), str(corrupt_cp), str(tmp_path / "err.npy"), 4, 22050, 64, False)
        )[4]
        is True
    )

    # skip_existing + limit + no-pending early exit + fullband_44k CLI flags + relpath ValueError.
    assert (
        spectral48_extract_cli.main(
            [
                "--training_index_path",
                str(idx_p),
                "--fullband_44k",
                "--limit",
                "1",
                "--workers",
                "1",
            ]
        )
        == 0
    )
    assert (
        spectral48_extract_cli.main(
            [
                "--training_index_path",
                str(idx_p),
                "--fullband_44k",
                "--skip_existing",
                "--workers",
                "1",
            ]
        )
        == 0
    )
    # Remove only one sidecar and test skip_existing skips the existing one.
    a_empty.with_suffix(".spectral48_44k.npy").write_bytes(b"existing")
    assert (
        spectral48_extract_cli.main(
            [
                "--training_index_path",
                str(idx_p),
                "--fullband_44k",
                "--skip_existing",
                "--workers",
                "1",
            ]
        )
        == 0
    )

    # relpath ValueError fallback when audio path is on another root/drive.
    monkeypatch.setattr(
        spectral48_extract_cli.os.path,
        "relpath",
        lambda *_a: (_ for _ in ()).throw(ValueError("cross drive")),
    )
    assert (
        spectral48_extract_cli.main(
            [
                "--training_index_path",
                str(idx_p),
                "--fullband_44k",
                "--limit",
                "1",
                "--workers",
                "1",
            ]
        )
        == 0
    )

    # _resolve_song_beat_times ValueError and non-finite beat times.
    bad_pack = models.ParsedSongPack.from_dict(
        json.loads(c_ok.read_text(encoding="utf-8"))
    )
    monkeypatch.setattr(
        spectral48_extract_cli.slots,
        "times_to_slot_matrix",
        lambda *_a, **_k: (_ for _ in ()).throw(ValueError("bad timing")),
    )
    assert spectral48_extract_cli._resolve_song_beat_times(bad_pack)[1] is not None
    monkeypatch.undo()
    monkeypatch.setattr(
        spectral48_extract_cli.slots,
        "beat_times_sec",
        lambda *_a, **_k: np.array([0.0, float("inf")]),
    )
    assert (
        spectral48_extract_cli._resolve_song_beat_times(bad_pack)[1]
        == "non-finite beat timestamps"
    )
    # Empty BPM segments returns False cleanly; shorter second chart does not shrink max_n_beats.
    empty_bpm_pack = models.ParsedSongPack.from_dict(
        json.loads(c_ok.read_text(encoding="utf-8"))
    )
    empty_bpm_pack.metadata.bpm_segments = []
    empty_bpm_pack.metadata.timing_segments = []
    assert spectral48_extract_cli._has_valid_bpm_segments(empty_bpm_pack) is False
    two_chart = models.ParsedSongPack.from_dict(
        json.loads(c_ok.read_text(encoding="utf-8"))
    )
    two_chart.charts.append(
        models.ParsedChart(
            summary=models.ChartSummary(
                "dance-single", "easy", "standard", 3, "", "", 1
            ),
            times_sec=[0.25],
            arrow_rows=["1000"],
            column_codes=[64],
        )
    )
    monkeypatch.undo()
    bt, err = spectral48_extract_cli._resolve_song_beat_times(two_chart)
    assert err is None and bt is not None
