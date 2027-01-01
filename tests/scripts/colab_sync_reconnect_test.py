from __future__ import annotations

import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SYNC_SCRIPT = _REPO_ROOT / "scripts" / "colab_sync.sh"
_RUN_REMOTE_SCRIPT = _REPO_ROOT / "scripts" / "colab_run_remote.sh"
_SKILL_DOC = _REPO_ROOT / ".agents" / "skills" / "colab-gpu-stepcovnet" / "SKILL.md"
_SAMPLE_CONFIG = (
    "configs/stage1/itgpt_mert_placement_fraxtil_orig_cosine64_l2_6_10_16_ema.json"
)


def _write_executable(path: pathlib.Path, content: str) -> None:
    """Write an executable script file.

    Args:
        path: Destination path for the executable script.
        content: Script contents to write.
    """
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _make_fake_rclone(bin_dir: pathlib.Path, state_dir: pathlib.Path) -> None:
    """Create a mocked rclone executable backed by a local ephemeral HTTP server."""
    script = f"""#!{sys.executable}
import http.server
import os
import pathlib
import sys
import threading
import urllib.parse

state_dir = pathlib.Path({str(state_dir)!r})
args = sys.argv[1:]

if args[:1] == ["listremotes"]:
    print("gdrive:")
    raise SystemExit(0)

if args[:1] == ["version"]:
    print("rclone v1.76.0")
    raise SystemExit(0)

if args[:2] == ["help", "flags"]:
    if os.environ.get("MOCK_NO_AUTO_CONFIRM", "0") != "1":
        print("      --auto-confirm   If enabled, do not request console confirmation")
    raise SystemExit(0)

if args[:1] == ["about"]:
    (state_dir / "about_called.txt").write_text(" ".join(args), encoding="utf-8")
    print("Total:   15 GiB")
    raise SystemExit(0)

if args[:2] == ["config", "reconnect"]:
    (state_dir / "reconnect_args.txt").write_text(" ".join(args), encoding="utf-8")
    if os.environ.get("MOCK_NO_AUTO_CONFIRM", "0") == "1":
        stdin_text = sys.stdin.read()
        (state_dir / "reconnect_stdin.txt").write_text(stdin_text, encoding="utf-8")
        if stdin_text.count("y") < 2:
            print("ERROR: expected y/y confirmation", file=sys.stderr, flush=True)
            raise SystemExit(2)

    if os.environ.get("MOCK_FAIL_NO_URL", "0") == "1":
        print("ERROR: simulated startup failure", file=sys.stderr, flush=True)
        raise SystemExit(3)

    done_event = threading.Event()
    mode = os.environ.get("MOCK_RECONNECT_MODE", "manual")

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *msg_args: object) -> None:
            return

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            port = self.server.server_port
            if parsed.path == "/auth":
                state = qs.get("state", [""])[0]
                redirect_uri = urllib.parse.quote(f"http://127.0.0.1:{{port}}/", safe="")
                google_url = (
                    "https://accounts.google.com/o/oauth2/auth"
                    f"?client_id=test-client&redirect_uri={{redirect_uri}}&state={{state}}"
                )
                self.send_response(307)
                self.send_header("Location", google_url)
                self.end_headers()
                if mode == "auto":
                    threading.Timer(0.15, done_event.set).start()
                return

            if parsed.path == "/":
                code = qs.get("code", [""])[0]
                (state_dir / "callback_code.txt").write_text(code, encoding="utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"Success!")
                done_event.set()
                return

            self.send_response(404)
            self.end_headers()

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(
        target=server.serve_forever, kwargs={{"poll_interval": 0.01}}, daemon=True
    )
    thread.start()

    print(
        f"NOTICE: If your browser doesn't open automatically go to the following link: "
        f"http://127.0.0.1:{{port}}/auth?state=mockstate123",
        flush=True,
    )
    print("NOTICE: Waiting for code...", flush=True)

    if not done_event.wait(timeout=10):
        server.shutdown()
        server.server_close()
        raise SystemExit(4)

    server.shutdown()
    server.server_close()
    print("NOTICE: Got code", flush=True)
    if os.environ.get("MOCK_POST_OAUTH_PROMPT", "0") == "1":
        # rclone v1.76+ prompts for post-auth options (e.g. Shared Drive) even with --auto-confirm.
        if sys.stdin.readline() == "":
            print(
                "CRITICAL: Failed to read line: EOF", file=sys.stderr, flush=True
            )
            raise SystemExit(1)
    raise SystemExit(0)

raise SystemExit(f"unexpected mock rclone call: {{args}}")
"""
    _write_executable(bin_dir / "rclone", script)


def _make_mock_windows_tools(bin_dir: pathlib.Path, state_dir: pathlib.Path) -> None:
    """Create mock powershell.exe, cmd.exe, and clip.exe in bin_dir."""
    _write_executable(
        bin_dir / "powershell.exe",
        f"#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" > '{state_dir}/powershell.txt'\n",
    )
    _write_executable(
        bin_dir / "cmd.exe",
        f"#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" > '{state_dir}/cmd.txt'\n",
    )
    _write_executable(
        bin_dir / "clip.exe",
        f"#!/usr/bin/env bash\ncat > '{state_dir}/clip.txt'\n",
    )


class ColabSyncReconnectTests(unittest.TestCase):
    """Unit tests for the WSL-friendly rclone reconnect command and diagnostics."""

    def test_usage_and_skill_doc_mention_reconnect(self) -> None:
        """Verify usage output and SKILL.md document ``colab_sync.sh reconnect``."""
        skill_text = _SKILL_DOC.read_text(encoding="utf-8")
        self.assertIn("bash scripts/colab_sync.sh reconnect", skill_text)

        if shutil.which("bash") is None:
            return
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_dir = pathlib.Path(tmpdir) / "bin"
            bin_dir.mkdir()
            _write_executable(bin_dir / "rclone", "#!/usr/bin/env bash\nexit 0\n")
            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            proc = subprocess.run(
                ["bash", str(_SYNC_SCRIPT), "--help"],
                cwd=_REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("reconnect", proc.stdout)

    @unittest.skipIf(
        sys.platform == "win32"
        or shutil.which("bash") is None
        or shutil.which("curl") is None,
        "POSIX bash and curl required",
    )
    def test_reconnect_pasted_redirect_url_flow(self) -> None:
        """Extract Google URL, launch Windows browser/clipboard, deliver pasted callback."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            state_dir = tmp / "state"
            bin_dir.mkdir()
            state_dir.mkdir()
            _make_fake_rclone(bin_dir, state_dir)
            _make_mock_windows_tools(bin_dir, state_dir)

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"

            proc = subprocess.Popen(
                ["bash", str(_SYNC_SCRIPT), "reconnect"],
                cwd=_REPO_ROOT,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            assert proc.stdin is not None
            assert proc.stdout is not None

            captured_lines: list[str] = []
            redirect_port = ""
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                captured_lines.append(line)
                match = re.search(
                    r"https://accounts\.google\.com/o/oauth2/auth\?[^ \n]+", line
                )
                if match:
                    oauth_url = match.group(0)
                    port_match = re.search(
                        r"redirect_uri=http%3A%2F%2F127\.0\.0\.1%3A([0-9]+)%2F",
                        oauth_url,
                    )
                    self.assertIsNotNone(port_match, msg=oauth_url)
                    assert port_match is not None
                    redirect_port = port_match.group(1)
                    proc.stdin.write(
                        f"http://127.0.0.1:{redirect_port}/?state=mockstate123&code=mock_code_42\n"
                    )
                    proc.stdin.flush()
                    proc.stdin.close()
                    break

            rest = proc.stdout.read()
            proc.wait(timeout=15)
            output = "".join(captured_lines) + rest

            self.assertEqual(proc.returncode, 0, msg=output)
            self.assertIn(
                "--auto-confirm", (state_dir / "reconnect_args.txt").read_text()
            )
            self.assertEqual(
                (state_dir / "callback_code.txt").read_text(encoding="utf-8"),
                "mock_code_42",
            )
            self.assertIn(
                "Start-Process 'https://accounts.google.com/o/oauth2/auth?",
                (state_dir / "powershell.txt").read_text(encoding="utf-8"),
            )
            self.assertIn(
                "https://accounts.google.com/o/oauth2/auth?",
                (state_dir / "clip.txt").read_text(encoding="utf-8"),
            )
            self.assertEqual(
                (state_dir / "about_called.txt").read_text(encoding="utf-8"),
                "about gdrive:",
            )
            self.assertIn("OK: remote 'gdrive:' is ready", output)

    @unittest.skipIf(
        sys.platform == "win32"
        or shutil.which("bash") is None
        or shutil.which("curl") is None,
        "POSIX bash and curl required",
    )
    def test_reconnect_auto_redirect_mirrored_mode(self) -> None:
        """Finish automatically without stdin when rclone receives mirrored callback."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            state_dir = tmp / "state"
            bin_dir.mkdir()
            state_dir.mkdir()
            _make_fake_rclone(bin_dir, state_dir)
            _make_mock_windows_tools(bin_dir, state_dir)

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["MOCK_RECONNECT_MODE"] = "auto"

            proc = subprocess.run(
                ["bash", str(_SYNC_SCRIPT), "reconnect"],
                cwd=_REPO_ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertEqual(
                (state_dir / "about_called.txt").read_text(encoding="utf-8"),
                "about gdrive:",
            )
            self.assertIn("OK: remote 'gdrive:' is ready", proc.stdout)

    @unittest.skipIf(
        sys.platform == "win32"
        or shutil.which("bash") is None
        or shutil.which("curl") is None,
        "POSIX bash and curl required",
    )
    def test_reconnect_fallback_without_auto_confirm_and_failure_exit(self) -> None:
        """Pipe y/y when --auto-confirm is absent and surface startup errors."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            state_dir = tmp / "state"
            bin_dir.mkdir()
            state_dir.mkdir()
            _make_fake_rclone(bin_dir, state_dir)
            _make_mock_windows_tools(bin_dir, state_dir)

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["MOCK_NO_AUTO_CONFIRM"] = "1"
            env["MOCK_RECONNECT_MODE"] = "auto"

            ok_proc = subprocess.run(
                ["bash", str(_SYNC_SCRIPT), "reconnect"],
                cwd=_REPO_ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stdout + ok_proc.stderr)
            self.assertNotIn(
                "--auto-confirm", (state_dir / "reconnect_args.txt").read_text()
            )
            self.assertIn("y\ny", (state_dir / "reconnect_stdin.txt").read_text())

            fail_env = env.copy()
            fail_env["MOCK_FAIL_NO_URL"] = "1"
            fail_proc = subprocess.run(
                ["bash", str(_SYNC_SCRIPT), "reconnect"],
                cwd=_REPO_ROOT,
                env=fail_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertNotEqual(fail_proc.returncode, 0)
            self.assertIn("simulated startup failure", fail_proc.stderr)

    @unittest.skipIf(
        sys.platform == "win32"
        or shutil.which("bash") is None
        or shutil.which("timeout") is None,
        "POSIX bash and timeout required",
    )
    def test_colab_run_remote_invalid_grant_hint(self) -> None:
        """Print colab_sync.sh reconnect hint when rclone lsjson hits invalid_grant."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()

            _write_executable(
                bin_dir / "colab",
                "#!/usr/bin/env bash\n"
                "while [[ $# -gt 0 ]]; do\n"
                '  case "$1" in\n'
                "    --auth|--config) shift 2 ;;\n"
                "    *) break ;;\n"
                "  esac\n"
                "done\n"
                'cmd="${1:-}"\n'
                'case "$cmd" in\n'
                '  status) echo "test-s RUNNING"; exit 0 ;;\n'
                "  stop|upload|exec) exit 0 ;;\n"
                "  *) exit 0 ;;\n"
                "esac\n",
            )
            _write_executable(
                bin_dir / "rclone",
                "#!/usr/bin/env bash\n"
                'if [[ "${1:-}" == "lsjson" ]]; then\n'
                '  echo "ERROR : couldn\'t fetch token: oauth2: \\"invalid_grant\\": Token has been expired or revoked." >&2\n'
                "  exit 1\n"
                "fi\n"
                "exit 0\n",
            )

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"

            proc = subprocess.run(
                [
                    "bash",
                    str(_RUN_REMOTE_SCRIPT),
                    "--session",
                    "test-s",
                    "--run-name",
                    "test-r",
                    "--config",
                    _SAMPLE_CONFIG,
                    "--datasets",
                    "literature_fraxtil_orig__meta",
                    "--reuse-session",
                ],
                cwd=_REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1, msg=proc.stdout + proc.stderr)
            self.assertIn("invalid_grant", proc.stderr)
            self.assertIn("bash scripts/colab_sync.sh reconnect", proc.stderr)

    @unittest.skipIf(
        sys.platform == "win32"
        or shutil.which("bash") is None
        or shutil.which("curl") is None,
        "POSIX bash and curl required",
    )
    def test_reconnect_feeds_default_newlines_for_post_oauth_prompts(self) -> None:
        """Feed default newlines so post-OAuth prompts do not fail with EOF."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            state_dir = tmp / "state"
            bin_dir.mkdir()
            state_dir.mkdir()
            _make_fake_rclone(bin_dir, state_dir)
            _make_mock_windows_tools(bin_dir, state_dir)

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["MOCK_RECONNECT_MODE"] = "auto"
            env["MOCK_POST_OAUTH_PROMPT"] = "1"

            proc = subprocess.run(
                ["bash", str(_SYNC_SCRIPT), "reconnect"],
                cwd=_REPO_ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertIn("OK: remote 'gdrive:' is ready", proc.stdout)
