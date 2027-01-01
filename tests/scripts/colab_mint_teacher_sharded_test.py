from __future__ import annotations

import os
import pathlib
import subprocess
import tempfile
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_MINT_SCRIPT = _REPO_ROOT / "scripts" / "colab_mint_teacher_sharded.sh"
_REMOTE_SCRIPT = _REPO_ROOT / "scripts" / "colab_run_remote.sh"


class ColabMintTeacherShardedTests(unittest.TestCase):
    """Contract checks for sharded KD minting flags and concurrent archive streaming."""

    def test_bash_syntax_and_keep_reuse_flags_supported(self) -> None:
        with tempfile.TemporaryDirectory() as empty_home:
            # Mirror CI runners where neither colab nor rclone is installed.
            clean_env = {
                "PATH": "/usr/bin:/bin",
                "HOME": empty_home,
                "LC_ALL": os.environ.get("LC_ALL", "C"),
            }
            for script_path in (_MINT_SCRIPT, _REMOTE_SCRIPT):
                syntax = subprocess.run(
                    ["bash", "-n", str(script_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(syntax.returncode, 0, msg=syntax.stderr)

                help_proc = subprocess.run(
                    ["bash", str(script_path), "--help"],
                    capture_output=True,
                    text=True,
                    env=clean_env,
                    check=False,
                )
                self.assertEqual(
                    help_proc.returncode,
                    0,
                    msg=f"{script_path.name}: {help_proc.stderr}",
                )
                self.assertIn("--keep", help_proc.stdout, msg=script_path.name)
                self.assertIn("--reuse-session", help_proc.stdout, msg=script_path.name)

    def test_both_colab_scripts_stream_non_meta_archives_concurrently_before_meta(
        self,
    ) -> None:
        for script_path in (_MINT_SCRIPT, _REMOTE_SCRIPT):
            text = script_path.read_text(encoding="utf-8")
            self.assertIn('COLAB_ARCHIVE_WORKERS", "3"', text, msg=str(script_path))
            self.assertIn("wave_non_meta", text, msg=str(script_path))
            self.assertIn("wave_meta", text, msg=str(script_path))
            # Verify .unpacked_<stem> marker compatibility between mint and train scripts.
            self.assertIn(".unpacked_", text, msg=str(script_path))
            self.assertIn("def _archive_sig", text, msg=str(script_path))

    def test_mint_script_supports_v5e1_tpu_lane_with_rnn_guard(self) -> None:
        text = _MINT_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('"V5E1"', text)
        self.assertIn("def _is_rnn_ckpt", text)
        self.assertIn("cannot be routed to TPU V5E1", text)


if __name__ == "__main__":
    unittest.main()
