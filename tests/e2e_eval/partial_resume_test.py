from __future__ import annotations

import json
import pathlib
from unittest import mock

import numpy as np
import pytest

from stepcovnet.e2e_eval import (
    cli as e2e_cli,
)
from stepcovnet.e2e_eval import (
    eval_cli,
    multi_suite,
    partial_resume,
    runner,
    superbatch,
    types,
)
from tests.e2e_eval import _e2e_eval_helpers


def _make_two_song_groups(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, list[types.E2eSongGroup]]:
    manifest = _e2e_eval_helpers._write_temp_manifest(
        tmp_path,
        manifest_name="training_index.json",
        songs=[
            (
                "b",
                "song_a",
                [
                    (
                        "challenge",
                        8,
                        [0.5, 1.0, 1.5, 2.0],
                        ["1000", "0100", "0010", "0001"],
                    )
                ],
            ),
            (
                "b",
                "song_b",
                [
                    (
                        "challenge",
                        9,
                        [0.5, 1.0, 1.5, 2.0],
                        ["0001", "0010", "0100", "1000"],
                    )
                ],
            ),
            (
                "b",
                "song_c",
                [
                    (
                        "challenge",
                        7,
                        [0.5, 1.0, 1.5, 2.0],
                        ["1000", "0010", "0100", "0001"],
                    )
                ],
            ),
        ],
    )
    from stepcovnet.e2e_eval import dataset as e2e_dataset

    groups = e2e_dataset.load_e2e_song_groups([str(manifest)], split="val")
    return manifest, groups


def _make_dummy_wrappers() -> tuple[object, object]:
    return (
        mock.Mock(spec=[]),
        _e2e_eval_helpers._tiny_arrow_wrapper(),
    )


def test_partial_resume_codec_and_store_guards(tmp_path: pathlib.Path) -> None:
    arr = np.array([[1, 2], [3, 4]], dtype=np.int64)
    raw = {
        "arr": arr,
        "scalar": np.float32(2.5),
        "tup": (1, np.int32(3)),
        "nested": {"k": "v"},
    }
    enc = partial_resume.encode_json_value(raw)
    dec = partial_resume.decode_json_value(enc)
    assert isinstance(dec["arr"], np.ndarray)
    assert dec["arr"].dtype == np.int64
    np.testing.assert_array_equal(dec["arr"], arr)
    assert dec["scalar"] == 2.5
    assert dec["tup"] == [1, 3]
    assert dec["nested"] == {"k": "v"}

    ckpt = tmp_path / "m.pt"
    ckpt.write_bytes(b"1234")
    dec_cfg = types.E2eDecodingConfig(selection_greedy=True)
    fp1 = partial_resume.compute_eval_config_fingerprint(
        training_index_paths=[str(ckpt)],
        preset="default",
        split="val",
        exclude_normalized_ids=(),
        exclude_bundles=(),
        exclude_difficulties=(),
        max_songs=0,
        difficulties=None,
        modes=("oracle_onsets",),
        seeds=(42,),
        check_silence_fp=False,
        onset_paths=[str(ckpt)],
        onset_weights=None,
        onset_hold_weights=None,
        onset_jump_weights=None,
        onset_intro_weights=None,
        onset_combiner_path=None,
        arrow_paths=[str(tmp_path / "missing.pt")],
        arrow_weights=None,
        arrow_blend_mode="probs",
        arrow_meta_stacker_path=None,
        selection_weight_int8=False,
        decoding=dec_cfg,
    )
    fp2 = partial_resume.compute_eval_config_fingerprint(
        training_index_paths=[str(ckpt)],
        preset="champion",
        split="val",
        exclude_normalized_ids=(),
        exclude_bundles=(),
        exclude_difficulties=(),
        max_songs=0,
        difficulties=None,
        modes=("oracle_onsets",),
        seeds=(42,),
        check_silence_fp=False,
        onset_paths=[str(ckpt)],
        onset_weights=None,
        onset_hold_weights=None,
        onset_jump_weights=None,
        onset_intro_weights=None,
        onset_combiner_path=None,
        arrow_paths=[str(tmp_path / "missing.pt")],
        arrow_weights=None,
        arrow_blend_mode="probs",
        arrow_meta_stacker_path=None,
        selection_weight_int8=False,
        decoding=dec_cfg,
    )
    assert fp1 != fp2
    fp3 = partial_resume.compute_eval_config_fingerprint(
        training_index_paths=[str(ckpt)],
        preset="default",
        split="val",
        exclude_normalized_ids=(),
        exclude_bundles=(),
        exclude_difficulties=(),
        max_songs=0,
        difficulties=None,
        modes=("oracle_onsets",),
        seeds=(42,),
        check_silence_fp=False,
        onset_paths=[str(ckpt)],
        onset_weights=None,
        onset_hold_weights=None,
        onset_jump_weights=None,
        onset_intro_weights=None,
        onset_combiner_path=None,
        arrow_paths=[str(tmp_path / "missing.pt")],
        arrow_weights=None,
        arrow_blend_mode="probs",
        arrow_meta_stacker_path=None,
        selection_weight_int8=False,
        decoding=dec_cfg,
        onset_fingerprint="s1_fp_a",
        song_manifest=[("b/song_a", 1)],
    )
    assert fp3 != fp1

    p_path = partial_resume.partial_jsonl_path(tmp_path / "suite.json")
    assert p_path.name == "suite.json.partial.jsonl"
    store = partial_resume.PartialEvalStore(
        p_path, config_fingerprint=fp1, modes=("oracle_onsets",)
    )
    assert store.load() == 0

    entry = partial_resume.PartialSongEntry(
        song_key="b/song_a",
        config_fingerprint=fp1,
        records_by_mode={"oracle_onsets": [{"song_key": "b/song_a", "val": arr}]},
        counts_by_mode={"oracle_onsets": [(8, 2.0, 4)]},
        timings={"stage2_s": 0.5},
    )
    store.record_songs([])
    assert not p_path.exists()
    store.record_songs([entry])
    assert p_path.is_file()

    # Append corrupt, non-dict, stale-fp, missing-fields, bad-mode, bad-counts, bad-timings lines.
    bad_lines = [
        "",
        "{truncated",
        "[]",
        json.dumps({"schema": "wrong", "config_fingerprint": fp1}),
        json.dumps(
            {"schema": partial_resume.PARTIAL_RESUME_SCHEMA, "config_fingerprint": fp2}
        ),
        json.dumps(
            {
                "schema": partial_resume.PARTIAL_RESUME_SCHEMA,
                "config_fingerprint": fp1,
                "song_key": "",
            }
        ),
        json.dumps(
            {
                "schema": partial_resume.PARTIAL_RESUME_SCHEMA,
                "config_fingerprint": fp1,
                "song_key": "b/x",
                "records_by_mode": {},
                "counts_by_mode": {},
                "timings": {},
            }
        ),
        json.dumps(
            {
                "schema": partial_resume.PARTIAL_RESUME_SCHEMA,
                "config_fingerprint": fp1,
                "song_key": "b/x2",
                "records_by_mode": {"oracle_onsets": ["not_dict"]},
                "counts_by_mode": {"oracle_onsets": [[8, 2.0, 4]]},
                "timings": {},
            }
        ),
        json.dumps(
            {
                "schema": partial_resume.PARTIAL_RESUME_SCHEMA,
                "config_fingerprint": fp1,
                "song_key": "b/x3",
                "records_by_mode": {"oracle_onsets": [{}]},
                "counts_by_mode": {"oracle_onsets": [["bad"]]},
                "timings": {},
            }
        ),
        json.dumps(
            {
                "schema": partial_resume.PARTIAL_RESUME_SCHEMA,
                "config_fingerprint": fp1,
                "song_key": "b/x4",
                "records_by_mode": {"oracle_onsets": [{}]},
                "counts_by_mode": {"oracle_onsets": [[8, 2.0, 4]]},
                "timings": {"stage2_s": "oops"},
            }
        ),
        json.dumps(
            {
                "schema": partial_resume.PARTIAL_RESUME_SCHEMA,
                "config_fingerprint": fp1,
                "song_key": "b/x5",
                "records_by_mode": {
                    "oracle_onsets": [
                        {"__stepcovnet_ndarray__": True, "dtype": "float32"}
                    ]
                },
                "counts_by_mode": {"oracle_onsets": [[8, 2.0, 4]]},
                "timings": {},
            }
        ),
    ]
    p_path.write_text(
        p_path.read_text(encoding="utf-8") + "\n".join(bad_lines) + "\n",
        encoding="utf-8",
    )
    reloaded = partial_resume.PartialEvalStore(
        p_path, config_fingerprint=fp1, modes=("oracle_onsets",)
    )
    assert reloaded.load() == 1
    assert "b/song_a" in reloaded.entries

    # Atomic replace failure cleans temp file.
    with (
        mock.patch.object(
            pathlib.Path, "replace", side_effect=OSError("disk"), autospec=True
        ),
        pytest.raises(OSError, match="disk"),
    ):
        reloaded._flush_atomic()
    assert not list(tmp_path.glob("*.tmp"))

    # OSError during load returns 0.
    with mock.patch.object(
        pathlib.Path, "read_text", side_effect=OSError("io"), autospec=True
    ):
        assert reloaded.load() == 0

    reloaded.clear()
    assert not p_path.exists()


def test_runner_partial_resume_crash_parity_and_stale_guard(
    tmp_path: pathlib.Path,
) -> None:
    _manifest, groups = _make_two_song_groups(tmp_path)
    onset_w, arrow_w = _make_dummy_wrappers()
    cfg = types.E2eDecodingConfig(selection_greedy=True, seed=7)
    partial_p = tmp_path / "run.json.partial.jsonl"

    # Uninterrupted baseline.
    base_rep = runner.evaluate_e2e_pipeline(
        groups,
        onset_w,
        arrow_w,
        modes=(types.MODE_ORACLE_ONSETS,),
        decoding=cfg,
        device="cpu",
        cache_dir=None,
        stage2_batch_size=1,
    )

    # Crash after the first superbatch (1 song persisted).
    orig_eval_sb = superbatch.evaluate_superbatch_with_decoding
    call_count = {"n": 0}

    def _crash_on_second(*args: object, **kwargs: object) -> object:
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise RuntimeError("simulated mid-run crash")
        return orig_eval_sb(*args, **kwargs)  # type: ignore[arg-type]

    with (
        mock.patch.object(
            superbatch,
            "evaluate_superbatch_with_decoding",
            side_effect=_crash_on_second,
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="simulated mid-run crash"),
    ):
        runner.evaluate_e2e_pipeline(
            groups,
            onset_w,
            arrow_w,
            modes=(types.MODE_ORACLE_ONSETS,),
            decoding=cfg,
            device="cpu",
            cache_dir=None,
            stage2_batch_size=1,
            partial_output_path=partial_p,
            config_fingerprint="fp_match",
        )
    assert partial_p.is_file()

    # Add an unrelated song entry and an unknown timing key on a valid entry to
    # cover both ignore branches during restore.
    reloaded_p = partial_resume.PartialEvalStore(
        partial_p,
        config_fingerprint="fp_match",
        modes=(types.MODE_ORACLE_ONSETS,),
    )
    assert reloaded_p.load() == 1
    first_valid_key = next(iter(reloaded_p.entries))
    reloaded_p.entries[first_valid_key].timings["nonexistent_timing"] = 1.0
    extra = partial_resume.PartialSongEntry(
        song_key="b/unrelated_song",
        config_fingerprint="fp_match",
        records_by_mode={types.MODE_ORACLE_ONSETS: []},
        counts_by_mode={types.MODE_ORACLE_ONSETS: []},
        timings={"stage2_s": 0.0},
    )
    reloaded_p.record_songs([extra])

    # A partial store containing ONLY unrelated song keys restores 0 songs and runs all 3.
    unrelated_only_p = tmp_path / "unrelated.json.partial.jsonl"
    partial_resume.PartialEvalStore(
        unrelated_only_p,
        config_fingerprint="fp_match",
        modes=(types.MODE_ORACLE_ONSETS,),
    ).record_songs([extra])
    unrel_calls = {"n": 0}

    def _count_unrel(*args: object, **kwargs: object) -> object:
        unrel_calls["n"] += 1
        return orig_eval_sb(*args, **kwargs)  # type: ignore[arg-type]

    with mock.patch.object(
        superbatch,
        "evaluate_superbatch_with_decoding",
        side_effect=_count_unrel,
        autospec=True,
    ):
        runner.evaluate_e2e_pipeline(
            groups,
            onset_w,
            arrow_w,
            modes=(types.MODE_ORACLE_ONSETS,),
            decoding=cfg,
            device="cpu",
            cache_dir=None,
            stage2_batch_size=1,
            partial_output_path=unrelated_only_p,
            resume_partial=True,
            config_fingerprint="fp_match",
        )
    assert unrel_calls["n"] == 3

    # Incomplete super-batch output (missing records for song) is not flushed as complete.
    incomplete_p = tmp_path / "incomplete.json.partial.jsonl"
    with mock.patch.object(
        superbatch,
        "evaluate_superbatch_with_decoding",
        return_value=(0.0, 0, 0, 0, 0.0),
        autospec=True,
    ):
        runner.evaluate_e2e_pipeline(
            groups,
            onset_w,
            arrow_w,
            modes=(types.MODE_ORACLE_ONSETS,),
            decoding=cfg,
            device="cpu",
            cache_dir=None,
            stage2_batch_size=1,
            partial_output_path=incomplete_p,
            resume_partial=False,
            config_fingerprint="fp_inc",
        )
    assert not incomplete_p.exists()

    # Resume with matching fingerprint: only remaining 2 songs run!
    resumed_calls = {"n": 0}

    def _count_sb(*args: object, **kwargs: object) -> object:
        resumed_calls["n"] += 1
        return orig_eval_sb(*args, **kwargs)  # type: ignore[arg-type]

    with mock.patch.object(
        superbatch,
        "evaluate_superbatch_with_decoding",
        side_effect=_count_sb,
        autospec=True,
    ):
        resumed_rep = runner.evaluate_e2e_pipeline(
            groups,
            onset_w,
            arrow_w,
            modes=(types.MODE_ORACLE_ONSETS,),
            decoding=cfg,
            device="cpu",
            cache_dir=None,
            stage2_batch_size=1,
            partial_output_path=partial_p,
            resume_partial=True,
            config_fingerprint="fp_match",
            progress=True,
        )
    assert resumed_calls["n"] == 2
    assert resumed_rep["modes"][types.MODE_ORACLE_ONSETS]["e2e_score"] == pytest.approx(
        base_rep["modes"][types.MODE_ORACLE_ONSETS]["e2e_score"]
    )
    assert resumed_rep["modes"][types.MODE_ORACLE_ONSETS][
        "ev_f1_20ms"
    ] == pytest.approx(base_rep["modes"][types.MODE_ORACLE_ONSETS]["ev_f1_20ms"])
    assert resumed_rep["n_songs"] == base_rep["n_songs"]
    assert resumed_rep["n_charts"] == base_rep["n_charts"]

    # Second resume with ALL songs already persisted skips Phase 1 & 2 completely,
    # and still offloads/restores devices when check_silence_fp=True on CUDA.
    fake_cuda = mock.Mock(spec=["type"])
    fake_cuda.type = "cuda"
    with (
        mock.patch.object(
            superbatch,
            "evaluate_superbatch_with_decoding",
            side_effect=AssertionError("should not run Phase 2"),
            autospec=True,
        ),
        mock.patch.object(
            runner.runtime,
            "resolve_device",
            return_value=fake_cuda,
            autospec=True,
        ),
        mock.patch.object(
            runner.stage_helpers,
            "offload_stage2_for_phase1",
            return_value=True,
            autospec=True,
        ) as mock_offload,
        mock.patch.object(
            runner.stage_helpers,
            "set_onset_model_device",
            autospec=True,
        ) as mock_set_onset,
        mock.patch.object(
            runner.stage_helpers,
            "set_arrow_model_device",
            autospec=True,
        ) as mock_set_arrow,
        mock.patch.object(
            runner.diagnostics,
            "check_stage1_silence_fp",
            return_value={"checked": True, "silence_n_pred": 0, "passed": True},
            autospec=True,
        ),
    ):
        all_cached_rep = runner.evaluate_e2e_pipeline(
            groups,
            onset_w,
            arrow_w,
            modes=(types.MODE_ORACLE_ONSETS,),
            decoding=cfg,
            device="cuda",
            cache_dir=None,
            stage2_batch_size=1,
            partial_output_path=partial_p,
            resume_partial=True,
            config_fingerprint="fp_match",
            check_silence_fp=True,
        )
    assert mock_offload.call_count == 1
    assert mock_set_onset.call_count == 2
    assert mock_set_arrow.call_count == 1
    # Same all-cached silence-check path on CPU (no CUDA offload/restore).
    with (
        mock.patch.object(
            superbatch,
            "evaluate_superbatch_with_decoding",
            side_effect=AssertionError("should not run Phase 2"),
            autospec=True,
        ),
        mock.patch.object(
            runner.diagnostics,
            "check_stage1_silence_fp",
            return_value={"checked": True, "silence_n_pred": 0, "passed": True},
            autospec=True,
        ),
    ):
        runner.evaluate_e2e_pipeline(
            groups,
            onset_w,
            arrow_w,
            modes=(types.MODE_ORACLE_ONSETS,),
            decoding=cfg,
            device="cpu",
            cache_dir=None,
            stage2_batch_size=1,
            partial_output_path=partial_p,
            resume_partial=True,
            config_fingerprint="fp_match",
            check_silence_fp=True,
        )
    assert all_cached_rep["modes"][types.MODE_ORACLE_ONSETS][
        "e2e_score"
    ] == pytest.approx(base_rep["modes"][types.MODE_ORACLE_ONSETS]["e2e_score"])

    # Stale fingerprint ignores partial records and recomputes all 3 songs.
    stale_calls = {"n": 0}

    def _count_stale(*args: object, **kwargs: object) -> object:
        stale_calls["n"] += 1
        return orig_eval_sb(*args, **kwargs)  # type: ignore[arg-type]

    with mock.patch.object(
        superbatch,
        "evaluate_superbatch_with_decoding",
        side_effect=_count_stale,
        autospec=True,
    ):
        runner.evaluate_e2e_pipeline(
            groups,
            onset_w,
            arrow_w,
            modes=(types.MODE_ORACLE_ONSETS,),
            decoding=cfg,
            device="cpu",
            cache_dir=None,
            stage2_batch_size=1,
            partial_output_path=partial_p,
            resume_partial=True,
            config_fingerprint="fp_different",
        )
    assert stale_calls["n"] == 3

    # resume_partial=False clears existing partial file before running.
    no_res_calls = {"n": 0}

    def _count_no_res(*args: object, **kwargs: object) -> object:
        no_res_calls["n"] += 1
        return orig_eval_sb(*args, **kwargs)  # type: ignore[arg-type]

    with mock.patch.object(
        superbatch,
        "evaluate_superbatch_with_decoding",
        side_effect=_count_no_res,
        autospec=True,
    ):
        runner.evaluate_e2e_pipeline(
            groups,
            onset_w,
            arrow_w,
            modes=(types.MODE_ORACLE_ONSETS,),
            decoding=cfg,
            device="cpu",
            cache_dir=None,
            stage2_batch_size=1,
            partial_output_path=partial_p,
            resume_partial=False,
        )
    assert no_res_calls["n"] == 3


def test_cli_resume_partial_flag_and_unlink_only_after_final_write(
    tmp_path: pathlib.Path,
) -> None:
    manifest, _groups = _make_two_song_groups(tmp_path)
    onset_w, arrow_w = _make_dummy_wrappers()
    out_json = tmp_path / "suite.json"
    partial_p = partial_resume.partial_jsonl_path(out_json)

    parser = eval_cli.build_parser()
    args_default = parser.parse_args(
        ["--training_index_paths", str(manifest), "--output", str(out_json)]
    )
    assert args_default.resume_partial is True
    args_off = parser.parse_args(
        [
            "--training_index_paths",
            str(manifest),
            "--output",
            str(out_json),
            "--no-resume_partial",
        ]
    )
    assert args_off.resume_partial is False

    onset_pt = tmp_path / "s1.pt"
    arrow_pt = tmp_path / "s2.pt"
    onset_pt.write_bytes(b"")
    arrow_pt.write_bytes(b"")

    # Failure in atomic_write_json MUST preserve partial file.
    with (
        mock.patch.object(
            e2e_cli.stage1_inference,
            "load_onset_model_auto",
            return_value=onset_w,
            autospec=True,
        ),
        mock.patch.object(
            e2e_cli.generator,
            "load_arrow_model_auto",
            return_value=arrow_w,
            autospec=True,
        ),
        mock.patch.object(
            multi_suite,
            "atomic_write_json",
            side_effect=OSError("write failed"),
            autospec=True,
        ),
        pytest.raises(OSError, match="write failed"),
    ):
        e2e_cli.main(
            [
                "--training_index_paths",
                str(manifest),
                "--onset_model_path",
                str(onset_pt),
                "--arrow_model_path",
                str(arrow_pt),
                "--modes",
                "oracle_onsets",
                "--selection_greedy",
                "--device",
                "cpu",
                "--cache_dir",
                "none",
                "--stage2_batch_size",
                "1",
                "--output",
                str(out_json),
            ]
        )
    assert partial_p.is_file()
    assert not out_json.exists()

    # Subsequent run succeeds, writes final JSON atomically, and unlinks partial.
    with (
        mock.patch.object(
            e2e_cli.stage1_inference,
            "load_onset_model_auto",
            return_value=onset_w,
            autospec=True,
        ),
        mock.patch.object(
            e2e_cli.generator,
            "load_arrow_model_auto",
            return_value=arrow_w,
            autospec=True,
        ),
    ):
        rc = e2e_cli.main(
            [
                "--training_index_paths",
                str(manifest),
                "--onset_model_path",
                str(onset_pt),
                "--arrow_model_path",
                str(arrow_pt),
                "--modes",
                "oracle_onsets",
                "--selection_greedy",
                "--device",
                "cpu",
                "--cache_dir",
                "none",
                "--stage2_batch_size",
                "1",
                "--output",
                str(out_json),
            ]
        )
    assert rc == 0
    assert out_json.is_file()
    assert not partial_p.exists()
