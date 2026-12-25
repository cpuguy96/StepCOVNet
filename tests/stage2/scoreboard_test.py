from __future__ import annotations

import contextlib
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock

from tools.research import selection_scoreboard


def _write_selection_run(
    root: pathlib.Path,
    name: str,
    *,
    eval_filename: str = "eval_val_best.json",
    ckpt_name: str = "best.pt",
    micro_top1: float = 0.52,
    macro_top1: float = 0.50,
    loss: float = 1.60,
    ppl: float = 4.95,
    hold_acc: float | None = 0.62,
    jump_acc: float | None = 0.44,
    shuf_top1_drop: float | None = -0.11,
    shuf_hold_drop: float | None = -0.07,
    fr_viol: float | None = 3.0,
    dist_match: float | None = 0.91,
    kind_match: float | None = 0.95,
    started_utc: str = "",
    model_type: str = "itgpt_transformer",
    audio_feature_type: str = "mert",
    epoch: int = 24,
) -> pathlib.Path:
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    micro: dict[str, object] = {
        "n_charts": 45,
        "n_steps": 17868,
        "loss": loss,
        "ppl": ppl,
        "top1_acc": micro_top1,
        "jump_acc": jump_acc,
        "arrow_dist_match": 0.90,
        "note_kind_dist_match": 0.94,
    }
    if hold_acc is not None:
        micro["hold_acc"] = hold_acc
    payload: dict[str, object] = {
        "checkpoint": f"/content/runs/{name}/{ckpt_name}",
        "model_type": model_type,
        "audio_feature_type": audio_feature_type,
        "split": "val",
        "checkpoint_extra": {"epoch": epoch},
        "eval": {
            "micro": micro,
            "macro": {"top1_acc": macro_top1, "loss": loss + 0.05},
        },
    }
    if shuf_top1_drop is not None or shuf_hold_drop is not None:
        payload["grounding"] = {
            "deltas": {
                "top1_drop_shuffle": shuf_top1_drop,
                "hold_acc_drop_shuffle": shuf_hold_drop,
            }
        }
    if fr_viol is not None:
        payload["freerun_unconstrained"] = {
            "n_violations": fr_viol,
            "arrow_dist_match": dist_match,
            "note_kind_dist_match": kind_match,
        }
    (run_dir / eval_filename).write_text(json.dumps(payload), encoding="utf-8")
    if started_utc:
        (run_dir / "run_meta.json").write_text(
            json.dumps({"gpu": "NVIDIA L4", "started_utc": started_utc}),
            encoding="utf-8",
        )
    return run_dir


class SelectionScoreboardTest(unittest.TestCase):
    def test_scan_filter_sort_and_markdown_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            colab = root / "experiments" / "colab"
            _write_selection_run(
                colab,
                "ddcl_mert_fraxtil_a",
                eval_filename="eval_val_best.json",
                ckpt_name="best.pt",
                micro_top1=0.5610,
                macro_top1=0.5420,
                loss=1.4500,
                ppl=4.26,
                hold_acc=0.6800,
                jump_acc=0.4900,
                shuf_top1_drop=-0.120,
                shuf_hold_drop=-0.080,
                fr_viol=2.0,
                dist_match=0.923,
                kind_match=0.961,
                started_utc="2026-11-29T01:00:00+00:00",
            )
            _write_selection_run(
                colab,
                "ddcl_mert_fraxtil_a",
                eval_filename="eval_val_best_acc.json",
                ckpt_name="best_acc.pt",
                micro_top1=0.5720,
                macro_top1=0.5510,
                loss=1.4900,
                ppl=4.44,
                hold_acc=0.6750,
                jump_acc=0.5050,
                fr_viol=5.0,
                started_utc="2026-11-29T01:00:00+00:00",
            )
            _write_selection_run(
                colab,
                "itgpt_mert_fraxtil_b",
                eval_filename="eval_val_best.json",
                ckpt_name="best.pt",
                micro_top1=0.5300,
                macro_top1=0.5200,
                loss=1.5500,
                ppl=4.71,
                hold_acc=0.7100,
                jump_acc=0.4100,
                shuf_top1_drop=None,
                shuf_hold_drop=None,
                fr_viol=0.0,
                dist_match=0.950,
                kind_match=0.970,
                started_utc="2026-11-29T02:00:00+00:00",
            )
            _write_selection_run(
                colab,
                "ddc_300t_other",
                micro_top1=0.4100,
                loss=2.1000,
                ppl=8.17,
            )
            # Stage-1 onset JSON and broken JSON must be ignored gracefully.
            onset_dir = colab / "itgpt_fraxtil_onset"
            onset_dir.mkdir(parents=True)
            (onset_dir / "eval_val_slot48.json").write_text(
                json.dumps({"f1_at_05": 0.77, "f1_max": 0.78}), encoding="utf-8"
            )
            (onset_dir / "eval_val_broken.json").write_text("{bad", encoding="utf-8")

            rows = selection_scoreboard.scan_runs([colab], name_filter="fraxtil")
            self.assertEqual(len(rows), 3)

            by_top1 = selection_scoreboard.rank_rows(rows, sort_by="micro_top1")
            self.assertEqual(by_top1[0].ckpt, "best_acc")
            self.assertEqual(by_top1[0].run_name, "ddcl_mert_fraxtil_a")

            by_loss = selection_scoreboard.rank_rows(rows, sort_by="loss")
            self.assertEqual(by_loss[0].ckpt, "best")
            self.assertEqual(by_loss[0].run_name, "ddcl_mert_fraxtil_a")

            by_hold = selection_scoreboard.rank_rows(rows, sort_by="hold_acc")
            self.assertEqual(by_hold[0].run_name, "itgpt_mert_fraxtil_b")

            by_viol = selection_scoreboard.rank_rows(rows, sort_by="fr_viol")
            self.assertEqual(by_viol[0].run_name, "itgpt_mert_fraxtil_b")
            self.assertEqual(by_viol[0].fr_viol, 0)

            by_time = selection_scoreboard.rank_rows(rows, sort_by="started_utc")
            self.assertEqual(by_time[0].run_name, "itgpt_mert_fraxtil_b")

            by_name = selection_scoreboard.rank_rows(rows, sort_by="run_name")
            self.assertEqual(by_name[-1].run_name, "itgpt_mert_fraxtil_b")

            by_jump = selection_scoreboard.rank_rows(rows, sort_by="jump_acc")
            self.assertEqual(by_jump[0].ckpt, "best_acc")

            by_macro = selection_scoreboard.rank_rows(rows, sort_by="macro_top1")
            self.assertEqual(by_macro[0].ckpt, "best_acc")

            by_ppl = selection_scoreboard.rank_rows(rows, sort_by="ppl")
            self.assertEqual(by_ppl[0].ckpt, "best")

            md = selection_scoreboard.format_markdown_table(by_top1)
            for col in (
                "Run",
                "Ckpt",
                "Micro Top-1",
                "Macro Top-1",
                "Loss/PPL",
                "HoldAcc",
                "JumpAcc",
                "Δshuf Top-1/Hold",
                "FR viol",
                "dist/kind",
            ):
                self.assertIn(col, md)
            self.assertIn("0.5720", md)
            self.assertIn("-0.120/-0.080", md)
            self.assertIn("0.923/0.961", md)

    def test_plateau_alert_triggers_and_resets_on_top1_or_hold_peak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            colab = pathlib.Path(tmp) / "experiments" / "colab"
            # Peak run 0: Micro Top-1 = 0.60, HoldAcc = 0.70.
            _write_selection_run(
                colab,
                "run_0",
                micro_top1=0.6000,
                hold_acc=0.7000,
                started_utc="2026-11-29T00:00:00+00:00",
            )
            # 5 subsequent timestamped runs (each with 2 checkpoints -> still 5 runs).
            for idx in range(1, 6):
                _write_selection_run(
                    colab,
                    f"run_{idx}",
                    eval_filename="eval_val_best.json",
                    micro_top1=0.5900,
                    hold_acc=0.6900,
                    started_utc=f"2026-11-29T0{idx}:00:00+00:00",
                )
                _write_selection_run(
                    colab,
                    f"run_{idx}",
                    eval_filename="eval_val_best_acc.json",
                    ckpt_name="best_acc.pt",
                    micro_top1=0.5950,
                    hold_acc=0.6850,
                    started_utc=f"2026-11-29T0{idx}:00:00+00:00",
                )

            rows = selection_scoreboard.scan_runs([colab])
            self.assertTrue(selection_scoreboard.detect_plateau(rows, window=5))
            md = selection_scoreboard.format_markdown_table(
                selection_scoreboard.rank_rows(rows)
            )
            self.assertIn("Plateau alert", md)

            # A run beating HoldAcc peak alone clears the plateau alert.
            _write_selection_run(
                colab,
                "run_6_hold_breakout",
                micro_top1=0.5980,
                hold_acc=0.7200,
                started_utc="2026-11-29T08:00:00+00:00",
            )
            rows_hold_break = selection_scoreboard.scan_runs([colab])
            self.assertFalse(
                selection_scoreboard.detect_plateau(rows_hold_break, window=5)
            )

            # Replace hold breakout with Micro Top-1 breakout -> also clears alert.
            _write_selection_run(
                colab,
                "run_6_hold_breakout",
                micro_top1=0.6100,
                hold_acc=0.6900,
                started_utc="2026-11-29T08:00:00+00:00",
            )
            rows_top1_break = selection_scoreboard.scan_runs([colab])
            self.assertFalse(
                selection_scoreboard.detect_plateau(rows_top1_break, window=5)
            )

    def test_cli_formats_output_and_invalid_sort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            colab = root / "experiments" / "colab"
            _write_selection_run(
                colab,
                "itgpt_mert_fraxtil_1",
                micro_top1=0.55,
                started_utc="2026-11-29T01:00:00+00:00",
            )
            out_path = root / "out" / "board.json"
            with mock.patch.object(selection_scoreboard, "REPO", root):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = selection_scoreboard.main(
                        [
                            "--filter",
                            "fraxtil",
                            "--ckpt",
                            "best",
                            "--sort",
                            "micro_top1",
                            "--format",
                            "json",
                            "--top",
                            "1",
                            "--output",
                            str(out_path),
                        ]
                    )
                self.assertEqual(rc, 0)
                parsed = json.loads(buf.getvalue())
                self.assertEqual(len(parsed["runs"]), 1)
                self.assertFalse(parsed["plateau"]["plateau"])
                self.assertTrue(out_path.is_file())

                buf_jsonl = io.StringIO()
                with contextlib.redirect_stdout(buf_jsonl):
                    rc2 = selection_scoreboard.main(["--format", "jsonl"])
                self.assertEqual(rc2, 0)
                self.assertEqual(len(buf_jsonl.getvalue().strip().splitlines()), 1)

                buf_empty = io.StringIO()
                with contextlib.redirect_stdout(buf_empty):
                    rc3 = selection_scoreboard.main(["--filter", "nonexistent"])
                self.assertEqual(rc3, 0)
                self.assertIn("No matching", buf_empty.getvalue())

        with self.assertRaises(ValueError):
            selection_scoreboard.rank_rows([], sort_by="invalid_key")

    def test_main_reconfigures_stdout_for_utf8_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _write_selection_run(
                root / "experiments" / "colab",
                "run_utf8",
                micro_top1=0.55,
                started_utc="2026-11-29T01:00:00+00:00",
            )
            raw_bytes = io.BytesIO()
            cp1252_stream = io.TextIOWrapper(
                raw_bytes, encoding="cp1252", errors="strict"
            )
            with (
                mock.patch.object(selection_scoreboard, "REPO", root),
                contextlib.redirect_stdout(cp1252_stream),
            ):
                rc = selection_scoreboard.main(["--format", "markdown"])
                cp1252_stream.flush()
            self.assertEqual(rc, 0)
            decoded = raw_bytes.getvalue().decode("utf-8")
            self.assertIn("Δshuf", decoded)

    def test_stage2_scoreboard_edge_cases(self) -> None:
        from stepcovnet.stage2 import scoreboard as sb

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Non-existent root is skipped gracefully.
            self.assertEqual(sb.scan_runs([root / "missing"]), [])

            # Run dir with empty run_meta timestamps and diverse eval JSON edge cases.
            run_a = root / "run_a"
            run_a.mkdir()
            (run_a / "run_meta.json").write_text(
                json.dumps({"started_utc": "", "finished_utc": "", "timestamp": ""}),
                encoding="utf-8",
            )
            # Invalid micro (not dict).
            (run_a / "eval_val_badmicro.json").write_text(
                json.dumps({"eval": {"micro": "bad"}}), encoding="utf-8"
            )
            # Missing/non-finite top1_acc or bool.
            (run_a / "eval_val_badtop1.json").write_text(
                json.dumps({"eval": {"micro": {"top1_acc": True, "loss": 1.0}}}),
                encoding="utf-8",
            )
            # Valid minimal row: no checkpoint, no macro, no ppl, grounding without deltas,
            # freerun_constrained fallback, hold_acc=None, arrow_dist_match fallback from micro.
            (run_a / "eval_val_minimal.json").write_text(
                json.dumps(
                    {
                        "eval": {
                            "micro": {
                                "top1_acc": 0.5,
                                "loss": 1.0,
                                "arrow_dist_match": 0.8,
                                "note_kind_dist_match": 0.9,
                            }
                        },
                        "grounding": {"deltas": "bad"},
                        "freerun_constrained": {"n_violations": 2.0},
                    }
                ),
                encoding="utf-8",
            )
            # Valid row with empty checkpoint and stem not starting with eval_val_.
            (run_a / "eval_val_.json").write_text(
                json.dumps(
                    {
                        "checkpoint": "/",
                        "eval": {
                            "micro": {
                                "top1_acc": 0.4,
                                "loss": 1.2,
                                "n_charts": 1,
                            },
                            "macro": {"top1_acc": 0.3},
                        },
                    }
                ),
                encoding="utf-8",
            )

            rows = sb.scan_runs([root])
            self.assertEqual(len(rows), 2)
            # ckpt_filter skips non-matching rows.
            self.assertEqual(len(sb.scan_runs([root], ckpt_filter="minimal")), 1)
            # Format markdown covers _fmt_opt(None).
            md = sb.format_markdown_table(rows)
            self.assertIn("—", md)
            # Untimed rows skipped in plateau_summary.
            self.assertEqual(sb.plateau_summary(rows, window=1)["n_timed_runs"], 0)

            # Duplicate run entries with hold_acc=None and non-None.
            timed_rows = [
                sb.SelectionScoreboardRow(
                    run_name="r1",
                    run_dir="r1",
                    eval_file="a.json",
                    ckpt="a",
                    model_type="m",
                    audio_feature_type="none",
                    epoch=1,
                    micro_top1=0.5,
                    macro_top1=0.5,
                    loss=1.0,
                    ppl=2.7,
                    hold_acc=None,
                    started_utc="2026-01-01T00:00:00Z",
                ),
                sb.SelectionScoreboardRow(
                    run_name="r1",
                    run_dir="r1",
                    eval_file="b.json",
                    ckpt="b",
                    model_type="m",
                    audio_feature_type="none",
                    epoch=2,
                    micro_top1=0.6,
                    macro_top1=0.5,
                    loss=0.9,
                    ppl=2.5,
                    hold_acc=0.7,
                    started_utc="2026-01-01T00:00:00Z",
                ),
                sb.SelectionScoreboardRow(
                    run_name="r1",
                    run_dir="r1",
                    eval_file="c.json",
                    ckpt="c",
                    model_type="m",
                    audio_feature_type="none",
                    epoch=3,
                    micro_top1=0.55,
                    macro_top1=0.5,
                    loss=0.95,
                    ppl=2.6,
                    hold_acc=None,
                    started_utc="2026-01-01T00:00:00Z",
                ),
            ]
            ps = sb.plateau_summary(timed_rows, window=1)
            self.assertEqual(ps["n_timed_runs"], 1)
            self.assertEqual(sb._as_int_like(2.6), 3)
            self.assertIsNone(sb._as_int_like("x"))
            self.assertIsNone(sb._as_float(float("nan")))


if __name__ == "__main__":
    unittest.main()
