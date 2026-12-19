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
