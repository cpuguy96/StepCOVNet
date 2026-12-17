"""Run a preset-driven E2E benchmark job on Colab GPU and write JSON reports."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from stepcovnet.e2e_eval import eval_cli  # noqa: E402


def _ensure_remote_paths(spec: dict[str, Any]) -> None:
    """Create configured symlinks (e.g. from unpacked --datasets archives)."""
    for item in spec.get("symlinks", []):
        src = pathlib.Path(str(item["src"])).resolve()
        dst = pathlib.Path(str(item["dst"]))
        if dst.is_dir() and not dst.is_symlink() and not any(dst.iterdir()):
            dst.rmdir()
        if dst.exists() or dst.is_symlink():
            print(f"[e2e-job] Path already present: {dst}", flush=True)
            continue
        if not src.exists():
            raise FileNotFoundError(f"Symlink source missing: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src, target_is_directory=src.is_dir())
        print(f"[e2e-job] Linked {dst} -> {src}", flush=True)


def _build_eval_cmd(
    preset: dict[str, Any],
    suite: dict[str, Any],
    output_path: pathlib.Path,
    device: str,
) -> list[str]:
    parser = eval_cli.build_parser()
    known_opts: dict[str, argparse.Action] = {}
    for act in parser._actions:
        for opt in act.option_strings:
            known_opts[opt] = act

    cmd: list[str] = [
        sys.executable,
        "scripts/eval_e2e_charts.py",
        "--training_index_paths",
        *[str(p) for p in suite["training_index_paths"]],
        "--split",
        str(suite.get("split", "val")),
        "--device",
        device,
        "--run_name",
        str(suite["name"]),
        "--output",
        str(output_path),
        "--modes",
        *[str(m) for m in suite.get("modes", ["e2e", "oracle_grid", "oracle_onsets"])],
    ]
    if suite.get("exclude_bundles"):
        cmd += ["--exclude_bundles", *[str(x) for x in suite["exclude_bundles"]]]
    if suite.get("exclude_difficulties"):
        cmd += [
            "--exclude_difficulties",
            *[str(x) for x in suite["exclude_difficulties"]],
        ]
    if suite.get("exclude_normalized_ids"):
        cmd += [
            "--exclude_normalized_ids",
            *[str(x) for x in suite["exclude_normalized_ids"]],
        ]
    if suite.get("cache_dir"):
        cmd += ["--cache_dir", str(suite["cache_dir"])]
    extra_args = [str(x) for x in suite.get("extra_args", [])]
    has_seeds_override = any(
        a == "--seeds" or a.startswith("--seeds=") for a in extra_args
    )
    raw_seeds = suite.get("seeds")
    if raw_seeds is not None and not has_seeds_override:
        if isinstance(raw_seeds, (str, bytes, bool)):
            raise ValueError(
                f"suite['seeds'] must be a list/tuple of ints or an int, got {type(raw_seeds).__name__}"
            )
        seeds_list = [raw_seeds] if isinstance(raw_seeds, int) else list(raw_seeds)
        if seeds_list:
            cmd += ["--seeds", *[str(int(s)) for s in seeds_list]]

    s1 = preset["stage1"]
    s1_models = s1["models"]
    cmd += ["--onset_model_paths", *[str(m["path"]) for m in s1_models]]
    cmd += ["--onset_weights", *[str(m["weight"]) for m in s1_models]]
    if any(float(m.get("hold_weight", 0.0)) > 0.0 for m in s1_models):
        cmd += [
            "--onset_hold_weights",
            *[str(m.get("hold_weight", 0.0)) for m in s1_models],
        ]
    if "threshold" in s1:
        cmd += ["--threshold", str(s1["threshold"])]
    for key in ("s1_quiet_rel_db", "s1_quiet_window_sec"):
        if key in s1:
            cmd += [f"--{key}", str(s1[key])]

    s2 = preset["stage2"]
    s2_models = s2["models"]
    cmd += ["--arrow_model_paths", *[str(m["path"]) for m in s2_models]]
    cmd += ["--arrow_weights", *[str(m["weight"]) for m in s2_models]]
    if s2.get("blend_mode"):
        cmd += ["--arrow_blend_mode", str(s2["blend_mode"])]
    if s2.get("meta_stacker_path"):
        cmd += ["--arrow_meta_stacker_path", str(s2["meta_stacker_path"])]

    flat_knobs: dict[str, Any] = {}
    flat_knobs.update(s1.get("extra_kwargs", {}))
    flat_knobs.update(s2.get("decoding", {}))
    flat_knobs.update(suite.get("extra_knobs", {}))

    for key, val in flat_knobs.items():
        opt = f"--{key}"
        act = known_opts.get(opt)
        if act is None:
            print(f"[e2e-job] Skipping non-CLI preset key: {key}={val!r}", flush=True)
            continue
        if isinstance(val, bool):
            if isinstance(act, argparse.BooleanOptionalAction):
                cmd.append(opt if val else f"--no-{key}")
            elif val:
                cmd.append(opt)
        else:
            cmd += [opt, str(val)]

    for extra in extra_args:
        cmd.append(extra)
    return cmd


def _deep_merge_dict(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge nested dict overrides without clobbering sibling keys."""
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_merge_dict(base[key], val)
        else:
            base[key] = val
    return base


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, help="Path to E2E eval job spec JSON."
    )
    parser.add_argument("--model_output_dir", required=True, help="Output directory.")
    parser.add_argument("--device", default="cuda", help="Target device (cuda/cpu).")
    args, _ = parser.parse_known_args()

    spec = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
    out_dir = pathlib.Path(args.model_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"src:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["PYTHONUNBUFFERED"] = "1"
    sys.path.insert(0, str(pathlib.Path("src").resolve()))

    _ensure_remote_paths(spec)

    preset_path = pathlib.Path(str(spec["preset_path"]))
    preset = json.loads(preset_path.read_text(encoding="utf-8"))
    if spec.get("preset_overrides"):
        _deep_merge_dict(preset, spec["preset_overrides"])

    summary: dict[str, Any] = {"preset": str(preset_path), "suites": {}}
    for suite in spec["suites"]:
        name = str(suite["name"])
        out_json = out_dir / f"eval_e2e_{name}.json"
        cmd = _build_eval_cmd(preset, suite, out_json, args.device)
        print(f"[e2e-job] Running suite {name}: {' '.join(cmd)}", flush=True)
        t0 = time.monotonic()
        res = subprocess.run(cmd, env=env, check=False)
        elapsed = time.monotonic() - t0
        if res.returncode != 0:
            print(
                f"[e2e-job] FAILED suite {name} (rc={res.returncode}, {elapsed:.1f}s)",
                flush=True,
            )
            return int(res.returncode)
        print(f"[e2e-job] Completed suite {name} in {elapsed:.1f}s", flush=True)
        if out_json.is_file():
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            summary["suites"][name] = {
                "elapsed_s": round(elapsed, 1),
                "modes": {
                    m: {
                        k: v
                        for k, v in (rep.get("modes", {}).get(m, {}) or {}).items()
                        if k
                        in (
                            "joint_score",
                            "onset_f1_50",
                            "arrow_acc",
                            "hold_f1",
                            "hold_end_f1",
                            "doublestep_rate",
                            "same_hand_violations",
                            "sm_collisions",
                            "mono_rate",
                            "zero_step_charts",
                            "n_charts",
                        )
                    }
                    for m in ("e2e", "oracle_grid", "oracle_onsets")
                    if m in rep.get("modes", {})
                },
            }

    (out_dir / "e2e_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[e2e-job] Summary: {json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
