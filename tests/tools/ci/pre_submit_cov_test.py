from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pre_submit
from tools.ci import pre_submit_cov


class PreSubmitCovTest(unittest.TestCase):
    def test_public_all_and_rules_loading(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in pre_submit_cov.__all__))
        for sym in pre_submit_cov.__all__:
            self.assertTrue(hasattr(pre_submit_cov, sym), sym)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            prefixes, excluded = pre_submit_cov.load_locked_cov_rules(root)
            self.assertEqual(prefixes, pre_submit_cov.DEFAULT_LOCKED_PREFIXES)
            self.assertEqual(excluded, frozenset())

            cfg = root / "configs" / "ci" / "coverage_ratchet.json"
            cfg.parent.mkdir(parents=True)
            cfg.write_text(
                json.dumps(
                    {
                        "locked_100_prefixes": ["src/stepcovnet/", "tools\\"],
                        "excluded_files": ["./tools/exempt.py"],
                    }
                ),
                encoding="utf-8",
            )
            prefixes2, excluded2 = pre_submit_cov.load_locked_cov_rules(root)
            self.assertEqual(prefixes2, ("src/stepcovnet", "tools"))
            self.assertEqual(excluded2, frozenset({"tools/exempt.py"}))

            # Empty locked_100_prefixes falls back cleanly to defaults.
            cfg.write_text(json.dumps({"locked_100_prefixes": []}), encoding="utf-8")
            prefixes3, _ = pre_submit_cov.load_locked_cov_rules(root)
            self.assertEqual(prefixes3, pre_submit_cov.DEFAULT_LOCKED_PREFIXES)

    def test_find_locked_changed_paths_includes_tools_and_respects_exclusions(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cfg = root / "configs" / "ci" / "coverage_ratchet.json"
            cfg.parent.mkdir(parents=True)
            cfg.write_text(
                json.dumps(
                    {
                        "locked_100_prefixes": ["src/stepcovnet", "tools"],
                        "excluded_files": ["tools/skip_me.py"],
                    }
                ),
                encoding="utf-8",
            )
            for rel in (
                "src/stepcovnet/pkg/a.py",
                "tools/helper.py",
                "tools/skip_me.py",
                "scripts/cli.py",
            ):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("x = 1\n", encoding="utf-8")

            found = pre_submit_cov.find_locked_changed_paths(
                [
                    "src/stepcovnet/pkg/a.py",
                    "tools\\helper.py",
                    "tools/skip_me.py",
                    "tools/missing.py",
                    "scripts/cli.py",
                    "tools/data.json",
                ],
                root=root,
            )
            self.assertEqual(found, ["src/stepcovnet/pkg/a.py", "tools/helper.py"])

    def test_expand_with_reverse_importers_handles_facades_rel_imports_and_edges(
        self,
    ) -> None:
        self.assertEqual(
            pre_submit_cov.expand_with_reverse_importers([], root=REPO_ROOT), []
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cfg = root / "configs" / "ci" / "coverage_ratchet.json"
            cfg.parent.mkdir(parents=True)
            cfg.write_text(
                json.dumps(
                    {
                        "locked_100_prefixes": [
                            "src/stepcovnet",
                            "tools",
                            "solo_mod.py",
                            "solo_target.py",
                            "missing_dir",
                        ],
                        "excluded_files": ["tools/excluded.py"],
                    }
                ),
                encoding="utf-8",
            )
            files = {
                "src/stepcovnet/__init__.py": "",
                "src/stepcovnet/core/__init__.py": (
                    "from . import grid\nfrom .grid import *\n"
                ),
                "src/stepcovnet/core/grid.py": "def anchor(x: int) -> int:\n    return x\n",
                "src/stepcovnet/core/sub/__init__.py": (
                    "from .. import grid\nfrom ... import nonexistent\n"
                ),
                "src/stepcovnet/core/sub/deep.py": (
                    "from ..grid import anchor\nfrom .... import overflow_rel\n"
                ),
                "src/stepcovnet/consumer/__init__.py": (
                    "from stepcovnet import core\n"
                ),
                "src/stepcovnet/consumer/app.py": (
                    "import stepcovnet.consumer\nimport os\n"
                ),
                "src/stepcovnet/consumer/direct_import.py": (
                    "import stepcovnet.core.grid\n"
                ),
                "src/stepcovnet/consumer/unrelated.py": "x = 1\n",
                "src/stepcovnet/consumer/broken_syntax.py": "def broken(:\n",
                "src/stepcovnet/consumer/__pycache__/ignored.py": (
                    "from stepcovnet import core\n"
                ),
                "tools/excluded.py": "from stepcovnet import core\n",
                "tools/cli_helper.py": "from stepcovnet.core import anchor\n",
                "solo_target.py": "VAL = 1\n",
                "solo_mod.py": "from . import solo_target\n",
            }
            for rel, content in files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")

            expanded = pre_submit_cov.expand_with_reverse_importers(
                ["src/stepcovnet/core/grid.py"], root=root
            )
            self.assertEqual(
                expanded,
                [
                    "src/stepcovnet/consumer/__init__.py",
                    "src/stepcovnet/consumer/app.py",
                    "src/stepcovnet/consumer/direct_import.py",
                    "src/stepcovnet/core/__init__.py",
                    "src/stepcovnet/core/grid.py",
                    "src/stepcovnet/core/sub/__init__.py",
                    "src/stepcovnet/core/sub/deep.py",
                    "tools/cli_helper.py",
                ],
            )
            # Single-file top-level locked prefix and empty cur_pkg relative import.
            self.assertEqual(
                pre_submit_cov.expand_with_reverse_importers(
                    ["solo_target.py"], root=root
                ),
                ["solo_mod.py", "solo_target.py"],
            )
            # Direct import inside tools/.
            (root / "tools" / "top.py").write_text("VAL = 1\n", encoding="utf-8")
            (root / "tools" / "top_user.py").write_text(
                "from tools import top\n", encoding="utf-8"
            )
            self.assertIn(
                "tools/top_user.py",
                pre_submit_cov.expand_with_reverse_importers(
                    ["tools/top.py"], root=root
                ),
            )

    def test_repo_beat_grid_expansion_includes_intro_holds_and_unmocked_subprocess(
        self,
    ) -> None:
        # Regression check on the real repository graph: modifying beat_grid.py
        # must expand targeted coverage to include generator/intro_holds.py, and
        # modifying stage2/hold_state.py must cover same-subpackage stage2 siblings
        # (playability.py, motif.py, motif_v3_batch.py) whose incidental coverage
        # can shift when decoding changes.
        expanded_real = pre_submit_cov.expand_with_reverse_importers(
            ["src/stepcovnet/beat_tracking/beat_grid.py"], root=REPO_ROOT
        )
        self.assertIn("src/stepcovnet/generator/intro_holds.py", expanded_real)
        expanded_s2 = pre_submit_cov.expand_with_reverse_importers(
            ["src/stepcovnet/stage2/hold_state.py"], root=REPO_ROOT
        )
        for sibling in (
            "src/stepcovnet/stage2/playability.py",
            "src/stepcovnet/stage2/motif.py",
            "src/stepcovnet/stage2/motif_v3_batch.py",
        ):
            self.assertIn(sibling, expanded_s2)

        # Unmocked end-to-end subprocess check: changing pkg_a/core.py catches an
        # uncovered branch in unchanged consumer pkg_b/consumer.py via pkg_a facade.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cfg = root / "configs" / "ci" / "coverage_ratchet.json"
            cfg.parent.mkdir(parents=True)
            cfg.write_text(
                json.dumps({"locked_100_prefixes": ["src/pkg_a", "src/pkg_b"]}),
                encoding="utf-8",
            )
            for rel, content in {
                "src/pkg_a/__init__.py": "from pkg_a.core import clamp_anchor\n",
                "src/pkg_a/core.py": (
                    "def clamp_anchor(x: float) -> float:\n"
                    "    return 0.0 if abs(x) > 0.2 else x\n"
                ),
                "src/pkg_b/__init__.py": "",
                "src/pkg_b/consumer.py": (
                    "import pkg_a\n"
                    "def shift(x: float) -> float:\n"
                    "    val = pkg_a.clamp_anchor(x)\n"
                    "    if val < 0.0:\n"
                    "        return val - 1.0\n"
                    "    return val + 1.0\n"
                ),
            }.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")

            test_file = root / "consumer_test.py"
            # Value -1.0 is clamped to 0.0 by pkg_a, leaving `val < 0.0` uncovered!
            test_file.write_text(
                "from pkg_b.consumer import shift\n"
                "def test_clamped_only():\n"
                "    assert shift(-1.0) == 1.0\n"
                "    assert shift(0.1) == 1.1\n",
                encoding="utf-8",
            )
            targets = pre_submit_cov.expand_with_reverse_importers(
                ["src/pkg_a/core.py"], root=root
            )
            self.assertIn("src/pkg_b/consumer.py", targets)
            cov_cfg = pre_submit._write_changed_cov_config(root, targets)
            cov_dirs = pre_submit._changed_cov_dirs(targets)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(root / "src")
            env["CUDA_VISIBLE_DEVICES"] = ""

            cmd = [
                sys.executable,
                "-m",
                "pytest",
                "-o",
                "addopts=-q",
                f"--cov-config={cov_cfg}",
                *[f"--cov={d}" for d in cov_dirs],
                "--cov-branch",
                "--cov-report=term-missing",
                "--cov-fail-under=100",
                str(test_file),
            ]
            fail_proc = subprocess.run(
                cmd, cwd=root, env=env, capture_output=True, text=True, check=False
            )
            self.assertNotEqual(fail_proc.returncode, 0)
            self.assertIn("consumer.py", fail_proc.stdout)

            # Updating the test with an in-tolerance negative value (-0.1) restores 100%.
            test_file.write_text(
                "from pkg_b.consumer import shift\n"
                "def test_full_coverage():\n"
                "    assert shift(-1.0) == 1.0\n"
                "    assert shift(-0.1) == -1.1\n"
                "    assert shift(0.1) == 1.1\n",
                encoding="utf-8",
            )
            pass_proc = subprocess.run(
                cmd, cwd=root, env=env, capture_output=True, text=True, check=False
            )
            self.assertEqual(
                pass_proc.returncode, 0, pass_proc.stdout + pass_proc.stderr
            )
            self.assertIn("100.00%", pass_proc.stdout)


if __name__ == "__main__":
    unittest.main()
