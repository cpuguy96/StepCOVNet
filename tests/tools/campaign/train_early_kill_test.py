from __future__ import annotations

import json
import pathlib
import tempfile

import pytest

from tools.campaign import train_early_kill


def _write_log(path: pathlib.Path, lines: list[str]) -> pathlib.Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _ep_line(ep: int, total: int, loss: float, vl: float, lr: float = 2e-4) -> str:
    return (
        f"[ep {ep:03d}/{total:03d}] loss={loss:.5f} val_loss={vl:.5f} "
        f"lr={lr:.2e} (10.0s data=0.1s gpu=9.0s val=0.9s)"
    )


def _f1_line(ep: int, f1: float, hs: float, he: float = 0.1) -> str:
    return (
        f"Epoch {ep}: val_slot_f1_at_05 improved from 0.80000 to {f1:.5f} "
        f"(f1_max={f1 + 0.002:.5f} @ 0.40 hs_f1={hs:.4f}({hs:.4f}) "
        f"he_f1={he:.4f}({he:.4f})), saving model"
    )


def test_parse_and_merge_resumed_logs() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        p1 = _write_log(
            root / "part1.log",
            [
                _ep_line(3, 30, 0.90, 0.140),
                _f1_line(4, 0.830, 0.300),
                _ep_line(5, 30, 0.80, 0.130),
            ],
        )
        p2 = _write_log(
            root / "part2.log",
            [
                _ep_line(5, 30, 0.79, 0.128),
                _ep_line(6, 30, 0.76, 0.125),
                _f1_line(10, 0.845, 0.355),
                _ep_line(12, 30, 0.69, 0.122),
            ],
        )
        parsed = train_early_kill.parse_stage1_logs([p1, p2])
        assert parsed["epochs"][5]["loss"] == pytest.approx(0.79)
        assert parsed["hs_f1"][4] == pytest.approx(0.300)
        assert parsed["hs_f1"][10] == pytest.approx(0.355)
        assert parsed["best_f1"] == pytest.approx(0.845)
        assert parsed["max_epoch"] == 12


@pytest.mark.parametrize(
    ("mode", "lines", "expected_verdict", "expected_code"),
    [
        (
            "ep5",
            [
                _ep_line(3, 30, 1.40, 0.25),
                _f1_line(4, 0.77, 0.0029),
                _ep_line(5, 30, 1.26, 0.183),
            ],
            "KILL",
            2,
        ),
        (
            "ep5",
            [
                _ep_line(3, 30, 0.86, 0.137),
                _f1_line(4, 0.835, 0.2776),
                _ep_line(5, 30, 0.748, 0.130),
            ],
            "KILL",
            2,
        ),
        (
            "ep5",
            [
                _ep_line(3, 30, 0.86, 0.139),
                _f1_line(4, 0.832, 0.2933),
                _ep_line(5, 30, 0.762, 0.136),
            ],
            "CONTINUE",
            0,
        ),
        (
            "2stage",
            [
                _ep_line(3, 30, 0.86, 0.137),
                _f1_line(4, 0.835, 0.2776),
                _ep_line(5, 30, 0.748, 0.130),
            ],
            "WARN",
            0,
        ),
        (
            "2stage",
            [
                _ep_line(3, 30, 0.86, 0.137),
                _f1_line(4, 0.835, 0.2776),
                _ep_line(5, 30, 0.748, 0.130),
                _ep_line(6, 30, 0.670, 0.135),
                _f1_line(10, 0.842, 0.3356),
                _ep_line(12, 30, 0.581, 0.126),
            ],
            "KILL",
            2,
        ),
        (
            "2stage",
            [
                _ep_line(3, 30, 0.86, 0.139),
                _f1_line(4, 0.832, 0.2933),
                _ep_line(5, 30, 0.762, 0.136),
                _ep_line(6, 30, 0.720, 0.134),
                _f1_line(10, 0.842, 0.3509),
                _ep_line(12, 30, 0.626, 0.127),
            ],
            "CONTINUE",
            0,
        ),
    ],
)
def test_evaluate_early_kill_modes(
    mode: str, lines: list[str], expected_verdict: str, expected_code: int
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log = _write_log(pathlib.Path(tmp) / "train.log", lines)
        parsed = train_early_kill.parse_stage1_logs([log])
        res = train_early_kill.evaluate_early_kill(parsed, mode=mode, run_name="test")
        assert res["schema_version"] == 1
        assert res["verdict"] == expected_verdict
        assert res["exit_code"] == expected_code


def test_2stage_overfit_drop_and_collapse12_and_resumed_ep9() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        drop_log = _write_log(
            root / "drop.log",
            [
                _ep_line(3, 30, 0.88, 0.140),
                _f1_line(4, 0.81, 0.275),
                _ep_line(5, 30, 0.838, 0.133),
                _ep_line(6, 30, 0.710, 0.130),
                _f1_line(10, 0.815, 0.325),
                _ep_line(12, 30, 0.617, 0.121),
            ],
        )
        res_drop = train_early_kill.evaluate_early_kill(
            train_early_kill.parse_stage1_logs([drop_log]), mode="2stage"
        )
        assert res_drop["verdict"] == "KILL"
        assert "overfit_drop" in res_drop["reasons"]

        # Slot #4 style resumed log (no ep 5, passes ep 12)
        resumed = _write_log(
            root / "resumed.log",
            [
                _f1_line(10, 0.848, 0.3454),
                _ep_line(12, 30, 0.6695, 0.1319),
            ],
        )
        res_resumed = train_early_kill.evaluate_early_kill(
            train_early_kill.parse_stage1_logs([resumed]), mode="2stage"
        )
        assert res_resumed["verdict"] == "CONTINUE"
        assert res_resumed["stage"] == "ep12"


def test_cli_json_and_backtest_and_errors(capsys: pytest.CaptureFixture[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        run_dir = root / "experiments" / "colab" / "s1_good_run"
        run_dir.mkdir(parents=True)
        log = _write_log(
            run_dir / "train.log",
            [
                _ep_line(3, 30, 0.90, 0.135),
                _f1_line(4, 0.84, 0.33),
                _ep_line(5, 30, 0.82, 0.128),
            ],
        )
        rc = train_early_kill.main(["--log", str(log), "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["schema_version"] == 1
        assert payload["verdict"] == "CONTINUE"

        rc_bt = train_early_kill.main(
            ["--backtest", "--repo-root", str(root), "--json"]
        )
        assert rc_bt == 0
        bt = json.loads(capsys.readouterr().out)
        assert bt["total_runs"] == 1
        assert bt["killed_count"] == 0

        assert train_early_kill.main([]) == 1
        assert train_early_kill.main(["--log", str(root / "missing.log")]) == 1
        with pytest.raises(ValueError, match="Unsupported mode"):
            train_early_kill.evaluate_early_kill(
                train_early_kill.parse_stage1_logs([log]), mode="invalid"
            )

        # Cover missing_ep5, ep5_collapse, collapse12, missing_ep5_and_ep12, text backtest & text CLI.
        empty_log = _write_log(root / "empty.log", [])
        assert train_early_kill.main(["--log", str(empty_log), "--mode", "ep5"]) == 0
        assert train_early_kill.main(["--log", str(empty_log), "--mode", "2stage"]) == 0
        c5_path = root / "experiments" / "colab" / "s1_collapse5" / "train.log"
        c5_path.parent.mkdir(parents=True, exist_ok=True)
        c5_log = _write_log(
            c5_path,
            [_ep_line(3, 30, 1.0, 0.25), _ep_line(5, 30, 1.0, 0.25)],
        )
        assert train_early_kill.main(["--log", str(c5_log), "--mode", "2stage"]) == 2
        c12_log = _write_log(root / "c12.log", [_ep_line(12, 30, 0.7, 0.25)])
        assert train_early_kill.main(["--log", str(c12_log), "--mode", "2stage"]) == 2
        assert train_early_kill.main(["--backtest", "--repo-root", str(root)]) == 0
        out_bt = capsys.readouterr().out
        assert "KILL" in out_bt
