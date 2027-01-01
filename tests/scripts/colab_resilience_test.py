from __future__ import annotations

import contextlib
import hashlib
import http.server
import json
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import unittest

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_REMOTE_SCRIPT = _REPO_ROOT / "scripts" / "colab_run_remote.sh"
_MINT_SCRIPT = _REPO_ROOT / "scripts" / "colab_mint_teacher_sharded.sh"
_SAMPLE_CONFIG = (
    "configs/stage1/itgpt_mert_placement_fraxtil_orig_cosine64_l2_6_10_16_ema.json"
)


def _write_exec(path: pathlib.Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _make_valid_teacher_npz(
    path: pathlib.Path,
    *,
    keys: list[list[str]],
    top_k: int = 256,
    n_classes: int = 256,
) -> None:
    meta = {
        "format": "stepcovnet_teacher_kd_v1",
        "top_k": top_k,
        "n_classes": n_classes,
        "temperature": 1.0,
        "k4_tta": True,
        "blend_mode": "probs",
        "source_manifests": [],
        "keys": keys,
    }
    arrays: dict[str, object] = {"__meta__": np.array(json.dumps(meta))}
    for i in range(len(keys)):
        probs = np.full((2, top_k), 1.0 / float(top_k), dtype=np.float16)
        arrays[f"prob_{i}"] = probs
        if 0 < top_k < n_classes:
            arrays[f"idx_{i}"] = np.tile(
                np.arange(top_k, dtype=np.uint8)[None, :], (2, 1)
            )
    np.savez_compressed(path, **arrays)


def _make_rclone_conf(home: pathlib.Path, *, token: str = "tok-initial") -> None:
    conf_dir = home / ".config" / "rclone"
    conf_dir.mkdir(parents=True, exist_ok=True)
    tok = {
        "access_token": token,
        "token_type": "Bearer",
        "refresh_token": "ref-unused",
        "expiry": "2099-01-01T00:00:00Z",
    }
    (conf_dir / "rclone.conf").write_text(
        f"[gdrive]\ntype = drive\ntoken = {json.dumps(tok)}\n",
        encoding="utf-8",
    )


def _extract_heredoc(script_text: str, marker: str) -> str:
    idx = script_text.index(marker)
    start = script_text.index("\n", idx) + 1
    end = script_text.index("\nPYEOF\n", start)
    return script_text[start:end] + "\n"


def _can_run_bash() -> bool:
    return (
        sys.platform != "win32"
        and shutil.which("bash") is not None
        and shutil.which("timeout") is not None
    )


class ColabResilienceTests(unittest.TestCase):
    """Unmocked tests for Colab mid-run checkpoint sync, resume hydration, reaper dir, and sharded mint persistence."""

    def test_help_and_syntax_expose_new_resilience_flags(self) -> None:
        if not _can_run_bash():
            self.skipTest("bash/timeout required")
        for script_path, expected_flags in (
            (_REMOTE_SCRIPT, ("--sync-checkpoints-every", "--resume-from-drive")),
            (_MINT_SCRIPT, ("--shard-dir", "--resume", "--keep-shards")),
        ):
            syn = subprocess.run(
                ["bash", "-n", str(script_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(syn.returncode, 0, msg=syn.stderr)
            hlp = subprocess.run(
                ["bash", str(script_path), "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(hlp.returncode, 0, msg=hlp.stderr)
            for flag in expected_flags:
                self.assertIn(flag, hlp.stdout, msg=f"{script_path.name}: {flag}")

    def test_reaper_files_stored_under_colab_state_dir_not_tmp(self) -> None:
        if not _can_run_bash():
            self.skipTest("bash/timeout required")
        remote_text = _REMOTE_SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("/tmp/colab_idle_reaper_", remote_text)
        self.assertIn('REAPER_DIR="${COLAB_STATE_DIR_NORM}/reapers"', remote_text)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            home_dir = tmp / "home"
            home_dir.mkdir()
            state_dir = tmp / "custom_state"
            _make_rclone_conf(home_dir)
            _write_exec(
                bin_dir / "colab",
                "#!/usr/bin/env bash\n"
                "while [[ $# -gt 0 ]]; do\n"
                '  case "$1" in --auth|--config) shift 2 ;; *) break ;; esac\n'
                "done\n"
                'cmd="${1:-}"\n'
                'case "$cmd" in\n'
                '  status) echo "not found"; exit 0 ;;\n'
                "  new|upload|stop) exit 0 ;;\n"
                "  exec)\n"
                '    if [[ "$*" == *poll_train.py* ]]; then\n'
                '      printf \'__POLL_HEADER__{"state":"done","rc":0,"offset":0,"tb":0,"ckpts":{}}\\n\'\n'
                "    fi\n"
                "    exit 0 ;;\n"
                "  download)\n"
                '    out="${@: -1}"\n'
                '    mkdir -p "$(dirname "$out")"\n'
                '    python3 -c "import sys,tarfile; tf=tarfile.open(sys.argv[1],\'w:gz\'); tf.close()" "$out"\n'
                "    exit 0 ;;\n"
                "esac\n"
                "exit 0\n",
            )
            _write_exec(bin_dir / "rclone", "#!/usr/bin/env bash\nexit 0\n")

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["HOME"] = str(home_dir)
            env["COLAB_STATE_DIR"] = str(state_dir)
            env["COLAB_LOCAL_RUNS_DIR"] = str(tmp / "runs")
            env["COLAB_IDLE_TIMEOUT_MIN"] = "5"

            res = subprocess.run(
                [
                    "bash",
                    str(_REMOTE_SCRIPT),
                    "--session",
                    "reaper-test",
                    "--run-name",
                    "reaper_run",
                    "--config",
                    _SAMPLE_CONFIG,
                    "--allow-no-datasets",
                    "--archive-models",
                    "none",
                    "--poll-interval",
                    "0",
                    "--keep",
                    "--idle-timeout",
                    "5",
                ],
                cwd=str(_REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            reaper_dir = state_dir / "reapers"
            self.assertTrue(reaper_dir.is_dir())
            pids = list(reaper_dir.glob("colab_idle_reaper_reaper-test_*.pid"))
            tokens = list(reaper_dir.glob("colab_idle_reaper_reaper-test_*.token"))
            self.assertEqual(len(pids), 1, msg=str(list(reaper_dir.iterdir())))
            self.assertEqual(len(tokens), 1)
            # Clean up spawned background reaper immediately.
            pid_val = int(pids[0].read_text(encoding="utf-8").strip())
            with contextlib.suppress(OSError):
                os.kill(pid_val, 15)
            leaked_tmp = list(
                pathlib.Path("/tmp").glob("colab_idle_reaper_reaper-test_*")
            )
            self.assertEqual(leaked_tmp, [])

    def test_mid_run_checkpoint_sync_triggers_refreshes_401_and_is_non_fatal(
        self,
    ) -> None:
        if not _can_run_bash():
            self.skipTest("bash/timeout required")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            home_dir = tmp / "home"
            home_dir.mkdir()
            _make_rclone_conf(home_dir, token="tok-stale")
            poll_count = tmp / "poll_count.txt"
            poll_count.write_text("0", encoding="utf-8")
            upload_log = tmp / "upload_calls.log"
            rclone_log = tmp / "rclone_calls.log"

            _write_exec(
                bin_dir / "rclone",
                "#!/usr/bin/env bash\n"
                'printf "%s\\n" "$*" >> "$TEST_RCLONE_LOG"\n'
                'if [[ "$*" == *"lsjson --dirs-only"* ]]; then\n'
                '  printf \'[{"Name":"sync_run","ID":"folder-123"}]\\n\'\n'
                "  exit 0\n"
                "fi\n"
                'if [[ "$*" == *"--config"* && "$*" == *" lsd "* ]]; then\n'
                "  conf=''\n"
                "  prev=''\n"
                '  for arg in "$@"; do\n'
                '    if [[ "$prev" == "--config" ]]; then conf="$arg"; fi\n'
                '    prev="$arg"\n'
                "  done\n"
                "  python3 - \"$conf\" <<'PY'\n"
                "import configparser, json, sys\n"
                "c = configparser.ConfigParser(); c.read(sys.argv[1])\n"
                'tok = json.loads(c["gdrive"]["token"])\n'
                'tok["access_token"] = "tok-refreshed"\n'
                'tok["expiry"] = "2099-01-01T00:00:00Z"\n'
                'c["gdrive"]["token"] = json.dumps(tok)\n'
                'with open(sys.argv[1], "w") as f: c.write(f)\n'
                "PY\n"
                "  exit 0\n"
                "fi\n"
                "exit 0\n",
            )
            _write_exec(
                bin_dir / "colab",
                "#!/usr/bin/env bash\n"
                "while [[ $# -gt 0 ]]; do\n"
                '  case "$1" in --auth|--config) shift 2 ;; *) break ;; esac\n'
                "done\n"
                'cmd="${1:-}"\n'
                'case "$cmd" in\n'
                '  status) echo "not found"; exit 0 ;;\n'
                "  new|upload|stop) exit 0 ;;\n"
                "  exec)\n"
                '    if [[ "$*" == *poll_train.py* ]]; then\n'
                '      n="$(cat "$TEST_POLL_COUNT")"\n'
                "      n=$((n + 1))\n"
                '      printf "%s" "$n" > "$TEST_POLL_COUNT"\n'
                '      if [[ "$n" -eq 1 ]]; then\n'
                '        printf \'__POLL_HEADER__{"state":"running","rc":null,"offset":0,"tb":0,"ckpts":{"resume_state.pt":[100,10],"train.log":[100,5]}}\\n\'\n'
                '      elif [[ "$n" -eq 2 ]]; then\n'
                '        printf \'__POLL_HEADER__{"state":"running","rc":null,"offset":0,"tb":0,"ckpts":{"resume_state.pt":[200,12],"backup/resume.pt":[200,8],"train.log":[200,9]}}\\n\'\n'
                "      else\n"
                '        printf \'__POLL_HEADER__{"state":"done","rc":0,"offset":0,"tb":0,"ckpts":{"resume_state.pt":[200,12]}}\\n\'\n'
                "      fi\n"
                "      exit 0\n"
                "    fi\n"
                '    if [[ "$*" == *upload_drive.py* ]]; then\n'
                '      u="$(wc -l < "$TEST_UPLOAD_LOG" 2>/dev/null || echo 0)"\n'
                "      u=$((u + 1))\n"
                '      printf "%s: %s\\n" "$u" "$*" >> "$TEST_UPLOAD_LOG"\n'
                '      if [[ "$u" -eq 1 ]]; then\n'
                '        echo "[remote] ERROR: Drive OAuth token expired/unauthorized (HTTP 401)" >&2\n'
                "        exit 41\n"
                "      fi\n"
                '      if [[ "$u" -eq 3 ]]; then\n'
                '        echo "simulated transient Drive 503" >&2\n'
                "        exit 1\n"
                "      fi\n"
                "      exit 0\n"
                "    fi\n"
                "    exit 0 ;;\n"
                "  download)\n"
                '    out="${@: -1}"\n'
                '    mkdir -p "$(dirname "$out")"\n'
                '    python3 -c "import sys,tarfile; tf=tarfile.open(sys.argv[1],\'w:gz\'); tf.close()" "$out"\n'
                "    exit 0 ;;\n"
                "esac\n"
                "exit 0\n",
            )

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["HOME"] = str(home_dir)
            env["COLAB_STATE_DIR"] = str(tmp / "state")
            env["COLAB_LOCAL_RUNS_DIR"] = str(tmp / "runs")
            env["COLAB_SYNC_CHECKPOINTS_INTERVAL_S"] = "0"
            env["TEST_POLL_COUNT"] = str(poll_count)
            env["TEST_UPLOAD_LOG"] = str(upload_log)
            env["TEST_RCLONE_LOG"] = str(rclone_log)

            res = subprocess.run(
                [
                    "bash",
                    str(_REMOTE_SCRIPT),
                    "--session",
                    "sync-sess",
                    "--run-name",
                    "sync_run",
                    "--config",
                    _SAMPLE_CONFIG,
                    "--allow-no-datasets",
                    "--sync-checkpoints-every",
                    "1",
                    "--poll-interval",
                    "0",
                ],
                cwd=str(_REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            uploads = upload_log.read_text(encoding="utf-8").splitlines()
            # 1: mid-run 401 -> 2: refreshed retry ok -> 3: second mid-run transient fail (non-fatal) -> 4: final Step 6 archive
            self.assertEqual(len(uploads), 4, msg="\n".join(uploads))
            self.assertIn("STEPCOVNET_ARCHIVE_MODE=checkpoints", uploads[0])
            self.assertIn("tok-stale", uploads[0])
            self.assertIn("tok-refreshed", uploads[1])
            self.assertIn("backup/resume.pt", uploads[2])
            self.assertIn("STEPCOVNET_ARCHIVE_MODE=best", uploads[3])
            self.assertIn("refreshing token and retrying upload", res.stderr)
            self.assertIn("non-fatal; training continues", res.stderr)

            # Verify --sync-checkpoints-every 0 disables mid-run uploads completely.
            poll_count.write_text("0", encoding="utf-8")
            upload_log.write_text("", encoding="utf-8")
            res_off = subprocess.run(
                [
                    "bash",
                    str(_REMOTE_SCRIPT),
                    "--session",
                    "sync-off",
                    "--run-name",
                    "sync_run",
                    "--config",
                    _SAMPLE_CONFIG,
                    "--allow-no-datasets",
                    "--sync-checkpoints-every",
                    "0",
                    "--poll-interval",
                    "0",
                ],
                cwd=str(_REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_off.returncode, 0, msg=res_off.stderr + res_off.stdout)
            uploads_off = upload_log.read_text(encoding="utf-8").splitlines()
            # No mid-run checkpoints upload; Step 6 archive ran (stub returns 401 on call 1 -> refreshes to call 2).
            self.assertEqual(len(uploads_off), 2, msg="\n".join(uploads_off))
            self.assertTrue(
                all("STEPCOVNET_ARCHIVE_MODE=best" in ln for ln in uploads_off),
                msg="\n".join(uploads_off),
            )
            self.assertFalse(
                any("STEPCOVNET_ARCHIVE_MODE=checkpoints" in ln for ln in uploads_off),
                msg="\n".join(uploads_off),
            )
            self.assertIn("tok-refreshed", uploads_off[1])

    def test_upload_drive_helper_subfolder_filter_and_401(self) -> None:
        """Execute embedded upload_drive.py helper logic for backup/resume.pt filtering and HTTP 401 -> rc 41."""
        remote_text = _REMOTE_SCRIPT.read_text(encoding="utf-8")
        src = _extract_heredoc(remote_text, 'cat > "$TMPD/upload_drive.py"')
        # Verify nested backup/resume.pt support, temp file exclusion, and explicit 401 exit.
        self.assertIn("backup/resume.pt", src)
        self.assertIn('".tmp" in name_l', src)
        self.assertIn("raise SystemExit(41)", src)
        compile(src, "upload_drive.py", "exec")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            run_dir = tmp / "runs" / "r1"
            (run_dir / "backup").mkdir(parents=True)
            (run_dir / "resume_state.pt").write_bytes(b"rs")
            (run_dir / "best_ema.pt").write_bytes(b"be")
            (run_dir / "resume_state.pt.tmp").write_bytes(b"partial")
            (run_dir / "backup" / "resume.pt").write_bytes(b"bkp")
            (run_dir / "random.bin").write_bytes(b"skip")

            # Extract should_upload function cleanly and verify real path behavior.
            fn_match = re.search(
                r"(LOG_EXTS = .*?\n    return False\n)", src, re.DOTALL
            )
            self.assertIsNotNone(fn_match)
            assert fn_match is not None
            ns: dict[str, object] = {
                "pathlib": pathlib,
                "mode": "checkpoints",
                "only_files": None,
            }
            exec(fn_match.group(1), ns)
            should_upload = ns["should_upload"]
            assert callable(should_upload)
            self.assertTrue(
                should_upload(run_dir / "resume_state.pt", "resume_state.pt")
            )
            self.assertTrue(should_upload(run_dir / "best_ema.pt", "best_ema.pt"))
            self.assertTrue(
                should_upload(run_dir / "backup" / "resume.pt", "backup/resume.pt")
            )
            self.assertFalse(
                should_upload(run_dir / "resume_state.pt.tmp", "resume_state.pt.tmp")
            )
            self.assertFalse(should_upload(run_dir / "random.bin", "random.bin"))

            ns["only_files"] = {"backup/resume.pt"}
            self.assertTrue(
                should_upload(run_dir / "backup" / "resume.pt", "backup/resume.pt")
            )
            self.assertFalse(
                should_upload(run_dir / "resume_state.pt", "resume_state.pt")
            )

    def test_resume_from_drive_hydration_against_local_http_server(self) -> None:
        """Run embedded _hydrate_resume_from_drive against a real HTTP server + verify bash discovery."""
        remote_text = _REMOTE_SCRIPT.read_text(encoding="utf-8")
        match = re.search(
            r"(def _parse_rfc3339_epoch\(.*?\n    return hydrated\n)",
            remote_text,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        assert match is not None

        payloads = {
            "f_resume": b"STAGE2_RESUME_PAYLOAD",
            "f_bkp": b"STAGE1_BACKUP_PAYLOAD",
            "f_log": b"[ep 001/010] val_loss=1.23\n",
        }

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                auth = self.headers.get("Authorization", "")
                if auth != "Bearer good-tok":
                    self.send_response(401)
                    self.end_headers()
                    return
                fid = self.path.split("/")[-1].split("?")[0]
                if fid in payloads:
                    data = payloads[fid]
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        th = threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        th.start()
        try:
            # Rewrite only the Google Drive base URL to point to the local test HTTP server.
            fn_src = match.group(1).replace(
                "https://www.googleapis.com/drive/v3/files/{fid}?alt=media",
                f"http://127.0.0.1:{port}/files/{{fid}}?alt=media",
            )
            import urllib.error
            import urllib.request

            ns: dict[str, object] = {
                "datetime": __import__("datetime"),
                "os": os,
                "pathlib": pathlib,
                "re": re,
                "sys": sys,
                "time": __import__("time"),
                "urllib": __import__("urllib"),
            }
            _ = (urllib.error, urllib.request)
            exec(fn_src, ns)
            hydrate = ns["_hydrate_resume_from_drive"]
            assert callable(hydrate)

            with tempfile.TemporaryDirectory() as tmpdir:
                run_dir = pathlib.Path(tmpdir)
                items = [
                    {
                        "rel_path": "resume_state.pt",
                        "id": "f_resume",
                        "size": len(payloads["f_resume"]),
                    },
                    {
                        "rel_path": "backup/resume.pt",
                        "id": "f_bkp",
                        "size": len(payloads["f_bkp"]),
                    },
                    {
                        "rel_path": "train.log",
                        "id": "f_log",
                        "size": len(payloads["f_log"]),
                    },
                ]
                done = hydrate(items, run_dir, "good-tok")
                self.assertEqual(
                    done, ["resume_state.pt", "backup/resume.pt", "train.log"]
                )
                self.assertEqual(
                    (run_dir / "resume_state.pt").read_bytes(), payloads["f_resume"]
                )
                self.assertEqual(
                    (run_dir / "backup" / "resume.pt").read_bytes(), payloads["f_bkp"]
                )
                self.assertEqual(
                    (run_dir / "train.log").read_bytes(), payloads["f_log"]
                )
                # Second call skips already-present matching files cleanly.
                self.assertEqual(len(hydrate(items, run_dir, "good-tok")), 3)
                # Path traversal must fail loud.
                with self.assertRaises(RuntimeError):
                    hydrate(
                        [{"rel_path": "../escape.pt", "id": "f_resume", "size": 1}],
                        run_dir,
                        "good-tok",
                    )
                # HTTP 401 exits with code 41 for caller token refresh.
                with self.assertRaises(SystemExit) as ctx:
                    hydrate(
                        [
                            {
                                "rel_path": "other.pt",
                                "id": "f_resume",
                                "size": len(payloads["f_resume"]),
                            }
                        ],
                        run_dir,
                        "expired-tok",
                    )
                self.assertEqual(ctx.exception.code, 41)
        finally:
            srv.shutdown()
            srv.server_close()

        # Verify colab_run_remote.sh end-to-end discovery passes STEPCOVNET_RESUME_SPECS to bootstrap.
        if not _can_run_bash():
            return
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            home_dir = tmp / "home"
            home_dir.mkdir()
            _make_rclone_conf(home_dir)
            boot_log = tmp / "boot_env.txt"
            _write_exec(
                bin_dir / "rclone",
                "#!/usr/bin/env bash\n"
                'if [[ "$*" == *"lsjson --files-only -R"* ]]; then\n'
                '  printf \'[{"Path":"resume_state.pt","ID":"id1","Size":10,"ModTime":"t"},'
                '{"Path":"backup/resume.pt","ID":"id2","Size":12,"ModTime":"t"},'
                '{"Path":"best_ema.pt","ID":"id3","Size":14,"ModTime":"t"},'
                '{"Path":"best_ema.pt.tmp","ID":"id4","Size":5,"ModTime":"t"},'
                '{"Path":"../evil.pt","ID":"id5","Size":5,"ModTime":"t"},'
                '{"Path":"train.log","ID":"id6","Size":20,"ModTime":"t"}]\\n\'\n'
                "  exit 0\n"
                "fi\n"
                "exit 0\n",
            )
            _write_exec(
                bin_dir / "colab",
                "#!/usr/bin/env bash\n"
                "while [[ $# -gt 0 ]]; do\n"
                '  case "$1" in --auth|--config) shift 2 ;; *) break ;; esac\n'
                "done\n"
                'cmd="${1:-}"\n'
                'case "$cmd" in\n'
                '  status) echo "not found"; exit 0 ;;\n'
                "  new|upload|stop) exit 0 ;;\n"
                "  exec)\n"
                '    if [[ "$*" == *bootstrap_and_start.py* ]]; then\n'
                '      printf "%s\\n" "$*" > "$TEST_BOOT_LOG"\n'
                "      exit 0\n"
                "    fi\n"
                '    if [[ "$*" == *poll_train.py* ]]; then\n'
                '      printf \'__POLL_HEADER__{"state":"done","rc":0,"offset":0,"tb":0,"ckpts":{}}\\n\'\n'
                "    fi\n"
                "    exit 0 ;;\n"
                "  download)\n"
                '    out="${@: -1}"\n'
                '    mkdir -p "$(dirname "$out")"\n'
                '    python3 -c "import sys,tarfile; tf=tarfile.open(sys.argv[1],\'w:gz\'); tf.close()" "$out"\n'
                "    exit 0 ;;\n"
                "esac\n"
                "exit 0\n",
            )
            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["HOME"] = str(home_dir)
            env["COLAB_STATE_DIR"] = str(tmp / "state")
            env["COLAB_LOCAL_RUNS_DIR"] = str(tmp / "runs")
            env["TEST_BOOT_LOG"] = str(boot_log)

            res = subprocess.run(
                [
                    "bash",
                    str(_REMOTE_SCRIPT),
                    "--session",
                    "res-sess",
                    "--run-name",
                    "res_run",
                    "--config",
                    _SAMPLE_CONFIG,
                    "--allow-no-datasets",
                    "--archive-models",
                    "none",
                    "--resume-from-drive",
                    "--poll-interval",
                    "0",
                ],
                cwd=str(_REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            boot_args = boot_log.read_text(encoding="utf-8")
            self.assertIn("STEPCOVNET_RESUME_FROM_DRIVE=1", boot_args)
            self.assertIn("resume_state.pt", boot_args)
            self.assertIn("backup/resume.pt", boot_args)
            self.assertIn("best_ema.pt", boot_args)
            self.assertIn("train.log", boot_args)
            self.assertNotIn("best_ema.pt.tmp", boot_args)
            self.assertNotIn("evil.pt", boot_args)
            self.assertIn("GDRIVE_ACCESS_TOKEN=", boot_args)

    def test_sharded_mint_preserves_completed_shards_resumes_and_cleans_up(
        self,
    ) -> None:
        if not _can_run_bash():
            self.skipTest("bash/timeout required")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            home_dir = tmp / "home"
            home_dir.mkdir()
            _make_rclone_conf(home_dir)

            # Build a real valid teacher shard npz fixture to return from stubbed `colab download`.
            fixture_npz = tmp / "fixture_shard.npz"
            _make_valid_teacher_npz(
                fixture_npz, keys=[["song_a", "Challenge"]], top_k=256
            )
            fixture_json = tmp / "fixture_shard.json"
            fixture_json.write_text(
                json.dumps({"n_charts": 1, "ok": True}), encoding="utf-8"
            )

            manifest = tmp / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "dataset_config": _SAMPLE_CONFIG,
                        "archives": ["arch.tar"],
                        "checkpoints": [
                            {
                                "rel_path": "r1/best.pt",
                                "weight": 0.5,
                                "cost": 1.0,
                                "audio_radius": 7,
                            },
                            {
                                "rel_path": "r2/best.pt",
                                "weight": 0.5,
                                "cost": 1.0,
                                "audio_radius": 7,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            prov_log = tmp / "prov.log"
            fail_lane_file = tmp / "fail_lane.txt"
            fail_lane_file.write_text("t4", encoding="utf-8")

            _write_exec(
                bin_dir / "rclone",
                "#!/usr/bin/env bash\n"
                'if [[ "$*" == *"data_archives"* ]]; then\n'
                '  printf \'[{"Name":"arch.tar","ID":"a1","Size":10,"ModTime":"t"}]\\n\'\n'
                'elif [[ "$*" == *"runs"* ]]; then\n'
                '  printf \'[{"Path":"r1/best.pt","ID":"c1","Size":10},{"Path":"r2/best.pt","ID":"c2","Size":10}]\\n\'\n'
                "fi\n"
                "exit 0\n",
            )
            _write_exec(
                bin_dir / "sleep",
                "#!/usr/bin/env bash\nexit 0\n",
            )
            # Fake merge CLI via a python wrapper inside a temp repo copy? Wait — the real script
            # invokes $REPO_ROOT/scripts/cache_selection_teacher_logits.py directly, so we place
            # a minimal real-arg-accepting script in a temp copy? Better: point PATH's colab stub
            # to return valid shards and verify merge call by using a real 2-shard manifest with
            # a lightweight python wrapper only for the merge step? We can run the real script
            # with a tiny temp copy of scripts/colab_mint_teacher_sharded.sh? No — test the real
            # script directly with 1-shard AND 2-shard via real shard files + inspect stdout!
            _write_exec(
                bin_dir / "colab",
                "#!/usr/bin/env bash\n"
                "while [[ $# -gt 0 ]]; do\n"
                '  case "$1" in --auth|--config) shift 2 ;; *) break ;; esac\n'
                "done\n"
                'cmd="${1:-}"; shift || true\n'
                'sess=""\n'
                'prev=""\n'
                'for a in "$@"; do\n'
                '  if [[ "$prev" == "-s" ]]; then sess="$a"; fi\n'
                '  prev="$a"\n'
                "done\n"
                'fail_lane="$(cat "$TEST_FAIL_LANE" 2>/dev/null || true)"\n'
                'case "$cmd" in\n'
                "  new)\n"
                '    printf "%s\\n" "$sess" >> "$TEST_PROV_LOG"\n'
                '    if [[ -n "$fail_lane" && "$sess" == *"-${fail_lane}" ]]; then\n'
                '      echo "simulated GPU failure for $sess" >&2\n'
                "      exit 1\n"
                "    fi\n"
                "    exit 0 ;;\n"
                "  upload|stop|sessions) exit 0 ;;\n"
                "  exec)\n"
                '    if [[ "$*" == *poll_* ]]; then\n'
                '      printf "__STATUS__:DONE rc=0\\n"\n'
                "    fi\n"
                "    exit 0 ;;\n"
                "  download)\n"
                '    src="${@: -2:1}"\n'
                '    dst="${@: -1}"\n'
                '    if [[ "$src" == *".npz" ]]; then\n'
                '      cp "$TEST_FIXTURE_NPZ" "$dst"\n'
                "    else\n"
                '      cp "$TEST_FIXTURE_JSON" "$dst"\n'
                "    fi\n"
                "    exit 0 ;;\n"
                "esac\n"
                "exit 0\n",
            )

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["HOME"] = str(home_dir)
            env["COLAB_STATE_DIR"] = str(tmp / "state")
            env["COLAB_MINT_RETRY_SLEEP_S"] = "0"
            env["TEST_PROV_LOG"] = str(prov_log)
            env["TEST_FAIL_LANE"] = str(fail_lane_file)
            env["TEST_FIXTURE_NPZ"] = str(fixture_npz)
            env["TEST_FIXTURE_JSON"] = str(fixture_json)

            # Use a single-lane default-shard-dir run to test --keep-shards, cleanup, and corruption re-mint!
            out_single = tmp / "single_out.npz"
            default_shard_dir = tmp / "single_out_shards"

            # 1) 2-shard partial failure: L4 succeeds & downloads, T4 fails -> shard_0 preserved!
            out_dual = tmp / "dual_out.npz"
            custom_shard_dir = tmp / "my_shards"
            r_fail = subprocess.run(
                [
                    "bash",
                    str(_MINT_SCRIPT),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(out_dual),
                    "--lanes",
                    "L4,T4",
                    "--shard-dir",
                    str(custom_shard_dir),
                    "--session-prefix",
                    "reskd",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(r_fail.returncode, 0)
            self.assertIn("Preserved 1/2 completed shard(s)", r_fail.stderr)
            self.assertIn("--resume", r_fail.stderr)
            self.assertIn(str(custom_shard_dir), r_fail.stderr)
            self.assertTrue((custom_shard_dir / "shard_0.npz").is_file())
            self.assertTrue((custom_shard_dir / "shard_0.json").is_file())
            self.assertTrue((custom_shard_dir / "shard_0.meta.json").is_file())
            self.assertTrue((custom_shard_dir / "plan.json").is_file())
            self.assertFalse((custom_shard_dir / "shard_1.npz").exists())

            # 2) Relaunch with --resume (fail T4 again to assert L4 VM is NOT re-provisioned!).
            prov_log.write_text("", encoding="utf-8")
            r_resume_skip = subprocess.run(
                [
                    "bash",
                    str(_MINT_SCRIPT),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(out_dual),
                    "--lanes",
                    "L4,T4",
                    "--shard-dir",
                    str(custom_shard_dir),
                    "--session-prefix",
                    "reskd",
                    "--resume",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(r_resume_skip.returncode, 0)
            self.assertIn("skipping VM launch", r_resume_skip.stdout)
            provs = prov_log.read_text(encoding="utf-8").splitlines()
            self.assertNotIn("reskd-l4", provs)
            self.assertIn("reskd-t4", provs)

            # 3) Corrupt shard_0.npz -> verify validator detects corruption and re-mints shard_0!
            (custom_shard_dir / "shard_0.npz").write_bytes(b"corrupt-zip-bytes")
            prov_log.write_text("", encoding="utf-8")
            r_corrupt = subprocess.run(
                [
                    "bash",
                    str(_MINT_SCRIPT),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(out_dual),
                    "--lanes",
                    "L4,T4",
                    "--shard-dir",
                    str(custom_shard_dir),
                    "--session-prefix",
                    "reskd",
                    "--resume",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(r_corrupt.returncode, 0)
            self.assertIn("invalid", r_corrupt.stderr)
            self.assertIn("reskd-l4", prov_log.read_text(encoding="utf-8"))
            # Re-minted shard_0.npz is valid again.
            with np.load(custom_shard_dir / "shard_0.npz", allow_pickle=False) as z:
                self.assertIn("__meta__", z.files)

            # 4) Single-shard run with --keep-shards preserves default ${OUTPUT%.npz}_shards.
            fail_lane_file.write_text("", encoding="utf-8")
            r_keep = subprocess.run(
                [
                    "bash",
                    str(_MINT_SCRIPT),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(out_single),
                    "--output-json",
                    str(tmp / "single_out.json"),
                    "--lanes",
                    "L4",
                    "--session-prefix",
                    "reskds",
                    "--keep-shards",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_keep.returncode, 0, msg=r_keep.stderr + r_keep.stdout)
            self.assertTrue(out_single.is_file())
            self.assertTrue((tmp / "single_out.json").is_file())
            self.assertTrue(default_shard_dir.is_dir())
            self.assertTrue((default_shard_dir / "shard_0.npz").is_file())

            # 5) Re-running without --keep-shards reuses validated shard_0 and removes shard dir after success.
            prov_log.write_text("", encoding="utf-8")
            r_clean = subprocess.run(
                [
                    "bash",
                    str(_MINT_SCRIPT),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(out_single),
                    "--lanes",
                    "L4",
                    "--session-prefix",
                    "reskds",
                    "--resume",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_clean.returncode, 0, msg=r_clean.stderr + r_clean.stdout)
            self.assertIn("skipping VM launch", r_clean.stdout)
            self.assertEqual(prov_log.read_text(encoding="utf-8").strip(), "")
            self.assertFalse(default_shard_dir.exists())

            # 6) Also verify shard_hash mismatch triggers re-minting (plan hash check).
            meta_p = custom_shard_dir / "shard_0.meta.json"
            meta_data = json.loads(meta_p.read_text(encoding="utf-8"))
            meta_data["shard_hash"] = hashlib.sha256(b"different-plan").hexdigest()
            meta_p.write_text(json.dumps(meta_data), encoding="utf-8")
            fail_lane_file.write_text("t4", encoding="utf-8")
            prov_log.write_text("", encoding="utf-8")
            r_hash = subprocess.run(
                [
                    "bash",
                    str(_MINT_SCRIPT),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(out_dual),
                    "--lanes",
                    "L4,T4",
                    "--shard-dir",
                    str(custom_shard_dir),
                    "--session-prefix",
                    "reskd",
                    "--resume",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(r_hash.returncode, 0)
            self.assertIn("shard_hash mismatch", r_hash.stderr)
            self.assertIn("reskd-l4", prov_log.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
