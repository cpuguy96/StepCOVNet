from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import struct_bar_extract_cli
from stepcovnet.slot48 import structure


def _write_song(
    root: pathlib.Path,
    song_id: str,
    *,
    with_inputs: bool = True,
    n_steps: int = 8,
    bpm: float = 120.0,
) -> tuple[str, str]:
    audio_p = root / f"{song_id}.ogg"
    chart_p = root / f"{song_id}.chart.json"
    audio_p.write_bytes(b"")
    times = [float(i) * 0.5 for i in range(n_steps)]
    pack = prep_models.ParsedSongPack(
        schema_version=prep_constants.SCHEMA_VERSION,
        normalized_bundle="b",
        normalized_id=song_id,
        source_pack_relpath=f"b/{song_id}",
        source_simfile=f"{song_id}.sm",
        metadata=prep_models.SimfileMetadata(
            title=song_id,
            artist="Artist",
            subtitle="",
            music_filename=audio_p.name,
            offset_sec=0.0,
            initial_bpm=bpm,
            bpm_segments=[prep_models.BpmSegment(0.0, bpm)],
            selectable=True,
        ),
        charts=[
            prep_models.ParsedChart(
                summary=prep_models.ChartSummary(
                    stepstype="dance-single",
                    difficulty="Challenge",
                    difficulty_kind="standard",
                    meter=10,
                    chart_name="",
                    credit="",
                    num_steps=n_steps,
                ),
                times_sec=times,
                arrow_rows=["1000"] * n_steps,
                column_codes=[64] * n_steps,
            )
        ],
        default_chart_index=0,
        available_charts=[],
        audio_filename=audio_p.name,
        audio_source="local",
        audio_resolved_relpath=audio_p.name,
        warnings=[],
    )
    chart_p.write_text(json.dumps(pack.as_dict()), encoding="utf-8")
    if with_inputs:
        np.save(
            audio_p.with_suffix(".muq.npy"),
            np.ones((400, 8), dtype=np.float16),
        )
        np.save(
            audio_p.with_suffix(".stems48_44k.npy"),
            np.ones((max(1, n_steps), 48, 19), dtype=np.float16),
        )
    return str(audio_p), str(chart_p)


def test_struct_bar_helpers_and_validation() -> None:
    assert struct_bar_extract_cli.resolve_output_path(
        "/a/b/song.ogg", ".struct_bar.npy", ""
    ) == pathlib.Path("/a/b/song.struct_bar.npy")
    assert struct_bar_extract_cli.resolve_output_path(
        "/a/b/song.ogg", ".struct_bar.npy", "/out"
    ) == pathlib.Path("/out/song.struct_bar.npy")
    assert struct_bar_extract_cli.resolve_num_workers(4, 1) == 1
    assert struct_bar_extract_cli.resolve_num_workers(2, 5) == 2
    assert struct_bar_extract_cli.resolve_num_workers(0, 3) >= 1
    with pytest.raises(ValueError, match="--workers"):
        struct_bar_extract_cli.resolve_num_workers(-1, 3)
    with pytest.raises(ValueError, match="MERT"):
        struct_bar_extract_cli.main(["--muq_suffix", ".mert.npy"])
    with pytest.raises(ValueError, match="equal length"):
        struct_bar_extract_cli.main(["--audio_paths", "a.ogg"])


def test_struct_bar_cli_serial_parallel_skip_and_fail(tmp_path: pathlib.Path) -> None:
    a0, c0 = _write_song(tmp_path, "s0", with_inputs=True)
    a1, c1 = _write_song(tmp_path, "s1", with_inputs=True)
    a_miss, c_miss = _write_song(tmp_path, "s_miss", with_inputs=False)
    out_dir = tmp_path / "out"

    # Serial run writes one due to --limit 1.
    rc_lim = struct_bar_extract_cli.main(
        [
            "--audio_paths",
            a0,
            a1,
            a_miss,
            "--chart_paths",
            c0,
            c1,
            c_miss,
            "--out_dir",
            str(out_dir),
            "--workers",
            "1",
            "--limit",
            "1",
        ]
    )
    assert rc_lim == 0
    assert (out_dir / "s0.struct_bar.npy").is_file()
    assert not (out_dir / "s1.struct_bar.npy").exists()

    # Parallel run skips existing s0, writes s1, skips missing s_miss.
    rc_par = struct_bar_extract_cli.main(
        [
            "--audio_paths",
            a0,
            a1,
            a_miss,
            "--chart_paths",
            c0,
            c1,
            c_miss,
            "--out_dir",
            str(out_dir),
            "--workers",
            "2",
            "--skip_existing",
            "--skip_missing_inputs",
        ]
    )
    assert rc_par == 0
    arr = np.load(out_dir / "s1.struct_bar.npy")
    assert arr.shape == (9, structure.STRUCT_BAR_DIM)
    assert arr.dtype == np.float16

    # Missing inputs without --skip_missing_inputs records failure (exit 1).
    rc_fail = struct_bar_extract_cli.main(
        [
            "--audio_paths",
            a_miss,
            "--chart_paths",
            c_miss,
            "--out_dir",
            str(out_dir),
            "--workers",
            "1",
        ]
    )
    assert rc_fail == 1

    # No-steps chart triggers the skip_reason branch.
    a_empty, c_empty = _write_song(tmp_path, "s_empty", with_inputs=True, n_steps=0)
    rc_empty = struct_bar_extract_cli.main(
        [
            "--audio_paths",
            a_empty,
            "--chart_paths",
            c_empty,
            "--out_dir",
            str(out_dir),
            "--workers",
            "1",
        ]
    )
    assert rc_empty in (0, 1)

    # Serial run with --skip_missing_inputs on present inputs and default sibling out_dir.
    rc_sib = struct_bar_extract_cli.main(
        [
            "--audio_paths",
            a0,
            "--chart_paths",
            c0,
            "--workers",
            "1",
            "--skip_missing_inputs",
        ]
    )
    assert rc_sib == 0
    assert pathlib.Path(a0).with_suffix(".struct_bar.npy").is_file()

    # Delegate path via real --data_dir scan when no direct lists are given.
    rc_coll = struct_bar_extract_cli.main(
        [
            "--data_dir",
            str(tmp_path),
            "--out_dir",
            str(out_dir),
            "--skip_existing",
            "--skip_missing_inputs",
        ]
    )
    assert rc_coll == 0
