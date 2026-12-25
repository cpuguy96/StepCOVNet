from __future__ import annotations

import json
import pathlib
import tempfile

from tools.research import selection_scoreboard


def test_selection_scoreboard_cli_formats_and_output_file(capsys) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        run_dir = root / "runs" / "exp_a"
        run_dir.mkdir(parents=True)
        (run_dir / "eval_val_best.json").write_text(
            json.dumps(
                {
                    "eval": {
                        "micro": {
                            "loss": 0.5,
                            "top1_acc": 0.8,
                            "hold_acc": 0.7,
                            "jump_acc": 0.6,
                            "n_charts": 1,
                            "n_steps": 10,
                        },
                        "macro": {"loss": 0.5, "top1_acc": 0.8, "hold_acc": 0.7},
                    }
                }
            ),
            encoding="utf-8",
        )
        out_md = root / "out" / "board.md"
        assert (
            selection_scoreboard.main(
                ["--roots", str(root / "runs"), "--output", str(out_md)]
            )
            == 0
        )
        assert out_md.is_file()
        assert "exp_a" in capsys.readouterr().out

        assert (
            selection_scoreboard.main(
                ["--roots", str(root / "runs"), "--format", "json", "--top", "1"]
            )
            == 0
        )
        payload = json.loads(capsys.readouterr().out)
        assert len(payload["runs"]) == 1

        assert (
            selection_scoreboard.main(
                ["--roots", str(root / "runs"), "--format", "jsonl"]
            )
            == 0
        )
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        assert len(lines) == 1

        # Also cover stdout without a callable reconfigure method.
        import io
        import sys
        from unittest import mock

        with mock.patch.object(sys, "stdout", new=io.StringIO()):
            assert (
                selection_scoreboard.main(
                    ["--roots", str(root / "runs"), "--format", "jsonl"]
                )
                == 0
            )
