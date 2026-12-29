from __future__ import annotations

import math
import os
import pathlib
import shutil
import subprocess
import sys
import unittest

from stepcovnet.core import disk_cache

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "colab_run_remote.sh"


class ColabRunRemoteAuxCacheMaxGibTests(unittest.TestCase):
    def test_script_forwards_and_validates_aux_cache_max_gib(self) -> None:
        text = _SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertEqual(
            text.count(
                '--env "STEPCOVNET_AUX_CACHE_MAX_GIB=${STEPCOVNET_AUX_CACHE_MAX_GIB:-64}"'
            ),
            2,
        )
        self.assertEqual(
            text.count('--env "STEPCOVNET_POOLED_MMAP=${STEPCOVNET_POOLED_MMAP:-}"'),
            2,
        )
        self.assertEqual(
            text.count(
                '--env "STEPCOVNET_POOLED_RAM_HEADROOM_GIB=${STEPCOVNET_POOLED_RAM_HEADROOM_GIB:-}"'
            ),
            2,
        )
        self.assertIn("import datetime, json, math, os, pathlib,", text)
        self.assertIn(
            '_aux_max_raw = env.get("STEPCOVNET_AUX_CACHE_MAX_GIB", "").strip()',
            text,
        )
        self.assertIn(
            "if not (math.isfinite(_aux_max_val) and _aux_max_val > 0.0):", text
        )

        # Execute the real _runner.py snippet across valid, blank, and invalid inputs.
        start = text.index("aux_cache_dir = pathlib.Path(")
        end = text.index("\nif os.environ.get(", start)
        snippet = text[start:end].replace("{str(work)!r}", repr("/tmp/fake_work"))
        cases = (
            ({}, "64"),
            ({"STEPCOVNET_AUX_CACHE_MAX_GIB": "   "}, "64"),
            ({"STEPCOVNET_AUX_CACHE_MAX_GIB": "0"}, "64"),
            ({"STEPCOVNET_AUX_CACHE_MAX_GIB": "-5"}, "64"),
            ({"STEPCOVNET_AUX_CACHE_MAX_GIB": "abc"}, "64"),
            ({"STEPCOVNET_AUX_CACHE_MAX_GIB": "nan"}, "64"),
            ({"STEPCOVNET_AUX_CACHE_MAX_GIB": "inf"}, "64"),
            ({"STEPCOVNET_AUX_CACHE_MAX_GIB": "-inf"}, "64"),
            ({"STEPCOVNET_AUX_CACHE_MAX_GIB": "96"}, "96"),
            ({"STEPCOVNET_AUX_CACHE_MAX_GIB": "48.5"}, "48.5"),
        )
        prev = os.environ.pop("STEPCOVNET_AUX_CACHE_MAX_GIB", None)
        try:
            for incoming, expected in cases:
                env = dict(incoming)
                exec(
                    compile(snippet, "<runner_aux_env>", "exec"),
                    {"env": env, "math": math, "os": os, "pathlib": pathlib},
                )
                self.assertEqual(env["STEPCOVNET_AUX_CACHE_MAX_GIB"], expected)
                os.environ["STEPCOVNET_AUX_CACHE_MAX_GIB"] = env[
                    "STEPCOVNET_AUX_CACHE_MAX_GIB"
                ]
                self.assertEqual(
                    disk_cache.resolve_cache_max_bytes(
                        disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR,
                        disk_cache.DEFAULT_AUX_CACHE_MAX_GIB,
                    ),
                    int(float(expected) * (1024**3)),
                )
        finally:
            os.environ.pop("STEPCOVNET_AUX_CACHE_MAX_GIB", None)
            if prev is not None:
                os.environ["STEPCOVNET_AUX_CACHE_MAX_GIB"] = prev

    @unittest.skipIf(
        sys.platform == "win32" or shutil.which("bash") is None,
        "POSIX bash required",
    )
    def test_bash_expansion_defaults_to_64_and_preserves_override(self) -> None:
        expr = 'printf "%s" "${STEPCOVNET_AUX_CACHE_MAX_GIB:-64}"'
        base_env = {
            k: v for k, v in os.environ.items() if k != "STEPCOVNET_AUX_CACHE_MAX_GIB"
        }
        unset = subprocess.run(
            ["bash", "-c", expr],
            env=base_env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(unset.stdout, "64")
        empty = subprocess.run(
            ["bash", "-c", expr],
            env={**base_env, "STEPCOVNET_AUX_CACHE_MAX_GIB": ""},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(empty.stdout, "64")
        override = subprocess.run(
            ["bash", "-c", expr],
            env={**base_env, "STEPCOVNET_AUX_CACHE_MAX_GIB": "32"},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(override.stdout, "32")

        # Verify STEPCOVNET_POOLED_MMAP and STEPCOVNET_POOLED_RAM_HEADROOM_GIB
        # bash expansions preserve unset/empty as "" and forward explicit overrides.
        for var, sample in (
            ("STEPCOVNET_POOLED_MMAP", "0"),
            ("STEPCOVNET_POOLED_RAM_HEADROOM_GIB", "8"),
        ):
            v_expr = f'printf "%s" "${{{var}:-}}"'
            v_base = {k: v for k, v in os.environ.items() if k != var}
            for env_in, exp_out in (
                (v_base, ""),
                ({**v_base, var: ""}, ""),
                ({**v_base, var: sample}, sample),
            ):
                res = subprocess.run(
                    ["bash", "-c", v_expr],
                    env=env_in,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(res.stdout, exp_out)
