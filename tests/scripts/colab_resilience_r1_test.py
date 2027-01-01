from __future__ import annotations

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
import time
import unittest
import urllib.error
import urllib.request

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


def _make_valid_teacher_npz(path: pathlib.Path) -> None:
    meta = {
        "format": "stepcovnet_teacher_kd_v1",
        "top_k": 256,
        "n_classes": 256,
        "temperature": 1.0,
        "k4_tta": True,
        "blend_mode": "probs",
        "source_manifests": [],
        "keys": [["song_a", "Challenge"]],
    }
    arrays: dict[str, object] = {
        "__meta__": np.array(json.dumps(meta)),
        "prob_0": np.full((2, 256), 1.0 / 256.0, dtype=np.float16),
    }
    np.savez_compressed(path, **arrays)


def _can_run_bash() -> bool:
    return (
        sys.platform != "win32"
        and shutil.which("bash") is not None
        and shutil.which("timeout") is not None
    )


class ColabResilienceR1Tests(unittest.TestCase):
    """Regression tests for R1 audit fixes across colab_run_remote.sh and colab_mint_teacher_sharded.sh."""

    def test_bootstrap_orders_live_pid_check_before_hydration_and_resume_flag_scope(
        self,
    ) -> None:
        text = _REMOTE_SCRIPT.read_text(encoding="utf-8")
        pid_idx = text.index("skipping duplicate launch")
        hyd_idx = text.index("hydrated_files = _hydrate_resume_from_drive(")
        self.assertLess(pid_idx, hyd_idx)
        self.assertIn(
            '_RESUME_CKPT_NAMES = {"resume_state.pt", "backup/resume.pt", "backup_state.pt"}',
            text,
        )
        self.assertIn(
            "resumed_from_drive = any(rel in _RESUME_CKPT_NAMES for rel in hydrated_files)",
            text,
        )

    def test_hydrate_skips_newer_local_mtime_and_rejects_absolute_path(self) -> None:
        text = _REMOTE_SCRIPT.read_text(encoding="utf-8")
        match = re.search(
            r"(def _parse_rfc3339_epoch\(.*?\n    return hydrated\n)",
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        assert match is not None

        hits: list[str] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                hits.append(self.path)
                data = b"OLD_DRIVE_CONTENT"
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        try:
            src = match.group(1).replace(
                "https://www.googleapis.com/drive/v3/files/{fid}?alt=media",
                f"http://127.0.0.1:{port}/files/{{fid}}?alt=media",
            )
            ns: dict[str, object] = {
                "datetime": __import__("datetime"),
                "os": os,
                "pathlib": pathlib,
                "re": re,
                "sys": sys,
                "time": time,
                "urllib": __import__("urllib"),
            }
            _ = (urllib.error, urllib.request)
            exec(src, ns)
            hydrate = ns["_hydrate_resume_from_drive"]
            assert callable(hydrate)

            with tempfile.TemporaryDirectory() as tmpdir:
                run_dir = pathlib.Path(tmpdir)
                local_log = run_dir / "train.log"
                local_log.write_bytes(b"NEWER_LONGER_LOCAL_LOG_CONTENT")
                now = time.time()
                os.utime(local_log, (now, now))
                # Drive copy is older and shorter -> must NOT overwrite local file.
                res = hydrate(
                    [
                        {
                            "rel_path": "train.log",
                            "id": "f1",
                            "size": 17,
                            "mtime": "2020-01-01T00:00:00.123456789Z",
                        }
                    ],
                    run_dir,
                    "tok",
                )
                self.assertEqual(res, ["train.log"])
                self.assertEqual(hits, [])
                self.assertEqual(
                    local_log.read_bytes(), b"NEWER_LONGER_LOCAL_LOG_CONTENT"
                )
                # Leading slash must be rejected rather than stripped.
                with self.assertRaises(RuntimeError):
                    hydrate(
                        [{"rel_path": "/etc/passwd", "id": "f1", "size": 1}],
                        run_dir,
                        "tok",
                    )
                # Same byte size + strictly newer Drive mtime MUST overwrite local checkpoint.
                same_sz_ckpt = run_dir / "resume_state.pt"
                old_bytes = b"OLD_CKPT_EXACT_17"
                same_sz_ckpt.write_bytes(old_bytes)
                old_t = 1577836800.0  # 2020-01-01T00:00:00Z
                os.utime(same_sz_ckpt, (old_t, old_t))
                hits.clear()
                res_newer = hydrate(
                    [
                        {
                            "rel_path": "resume_state.pt",
                            "id": "f2",
                            "size": len(b"OLD_DRIVE_CONTENT"),
                            "mtime": "2026-01-01T00:00:00Z",
                        }
                    ],
                    run_dir,
                    "tok",
                )
                self.assertEqual(res_newer, ["resume_state.pt"])
                self.assertEqual(len(hits), 1)
                self.assertEqual(same_sz_ckpt.read_bytes(), b"OLD_DRIVE_CONTENT")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_upload_drive_torn_mutation_guard_aborts_session(self) -> None:
        text = _REMOTE_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("def _abort_resumable_session(", text)
        self.assertIn("if skipped_mutated:\n    raise SystemExit(42)", text)
        self.assertIn(
            'if [[ "$rc" -eq 41 || "$rc" -eq 42 ]]; then',
            text,
        )

        # Exercise _upload_one directly against a real HTTP server, mutating the file mid-read.
        match = re.search(
            r"(def _abort_resumable_session\(.*?\n    return True\n)",
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        assert match is not None

        events: list[str] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                events.append("POST")
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header(
                    "Location", f"http://127.0.0.1:{self.server.server_address[1]}/up"
                )
                self.end_headers()

            def do_PUT(self) -> None:
                events.append("PUT")
                self.send_response(200)
                self.end_headers()

            def do_DELETE(self) -> None:
                events.append("DELETE")
                self.send_response(204)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        try:
            src = match.group(1).replace(
                "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable",
                f"http://127.0.0.1:{port}/init",
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt = pathlib.Path(tmpdir) / "resume_state.pt"
                ckpt.write_bytes(b"ABCD")
                real_fstat = os.fstat
                calls = {"n": 0}

                def _mutating_fstat(fd: int) -> os.stat_result:
                    st = real_fstat(fd)
                    calls["n"] += 1
                    if calls["n"] >= 2:
                        # Bump mtime_ns to simulate concurrent rewrite before final commit.
                        return os.stat_result(
                            (
                                st.st_mode,
                                st.st_ino,
                                st.st_dev,
                                st.st_nlink,
                                st.st_uid,
                                st.st_gid,
                                st.st_size,
                                st.st_atime,
                                st.st_mtime + 10,
                                st.st_ctime,
                            )
                        )
                    return st

                fake_os = type(
                    "_FakeOs", (), {"fstat": staticmethod(_mutating_fstat)}
                )()
                ns: dict[str, object] = {
                    "CHUNK": 1024,
                    "MODEL_EXTS": {".pt"},
                    "folder_id": "fid",
                    "json": json,
                    "mode": "checkpoints",
                    "os": fake_os,
                    "pathlib": pathlib,
                    "root_files": {},
                    "sub_cache": {},
                    "sys": sys,
                    "time": time,
                    "token": "tok",
                    "urllib": __import__("urllib"),
                    "_check_401": lambda _e, _c="": None,
                }
                exec(src, ns)
                upload_one = ns["_upload_one"]
                assert callable(upload_one)
                ok = upload_one((ckpt, "resume_state.pt"))
                self.assertFalse(ok)
                self.assertEqual(events, ["POST", "DELETE"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_upload_drive_caps_growing_log_to_snapshot_size_and_size0_raises_final(
        self,
    ) -> None:
        text = _REMOTE_SCRIPT.read_text(encoding="utf-8")
        match = re.search(
            r"(def _abort_resumable_session\(.*?\n    return True\n)",
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        assert match is not None

        put_headers: list[tuple[str, str, int]] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header(
                    "Location", f"http://127.0.0.1:{self.server.server_address[1]}/up"
                )
                self.end_headers()

            def do_PUT(self) -> None:
                cl = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(cl)
                put_headers.append(
                    (
                        self.headers.get("Content-Range", ""),
                        self.headers.get("Content-Length", ""),
                        len(body),
                    )
                )
                self.send_response(200)
                self.end_headers()

            def do_DELETE(self) -> None:
                self.send_response(204)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        try:
            src = match.group(1).replace(
                "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable",
                f"http://127.0.0.1:{port}/init",
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                log_p = pathlib.Path(tmpdir) / "train.log"
                log_p.write_bytes(b"123456")
                orig_open = pathlib.Path.open

                class _GrowingReader:
                    def __init__(self, fh: object) -> None:
                        self._fh = fh

                    def fileno(self) -> int:
                        return self._fh.fileno()  # type: ignore[attr-defined]

                    def read(self, n: int = -1) -> bytes:
                        # Append extra bytes before read to simulate concurrent log write.
                        with log_p.open("ab") as appender:
                            appender.write(b"EXTRA_APPENDED")
                        return self._fh.read(n)  # type: ignore[attr-defined]

                    def __enter__(self) -> _GrowingReader:
                        return self

                    def __exit__(self, *args: object) -> None:
                        self._fh.__exit__(*args)  # type: ignore[attr-defined]

                def _patched_open(self_p: pathlib.Path, *a: object, **kw: object):
                    fh = orig_open(self_p, *a, **kw)  # type: ignore[arg-type]
                    if self_p == log_p and a and a[0] == "rb":
                        return _GrowingReader(fh)
                    return fh

                ns: dict[str, object] = {
                    "CHUNK": 1024,
                    "MODEL_EXTS": {".pt"},
                    "folder_id": "fid",
                    "json": json,
                    "mode": "checkpoints",
                    "os": os,
                    "pathlib": pathlib,
                    "root_files": {},
                    "sub_cache": {},
                    "sys": sys,
                    "time": time,
                    "token": "tok",
                    "urllib": __import__("urllib"),
                    "_check_401": lambda _e, _c="": None,
                }
                pathlib.Path.open = _patched_open  # type: ignore[method-assign]
                try:
                    exec(src, ns)
                    upload_one = ns["_upload_one"]
                    assert callable(upload_one)
                    self.assertTrue(upload_one((log_p, "train.log")))
                finally:
                    pathlib.Path.open = orig_open  # type: ignore[method-assign]
                self.assertEqual(put_headers, [("bytes 0-5/6", "6", 6)])

                # Verify size == 0 model mutation raises RuntimeError in final (non-checkpoints) mode.
                empty_pt = pathlib.Path(tmpdir) / "best.pt"
                empty_pt.write_bytes(b"")
                real_fstat = os.fstat
                cnt = {"n": 0}

                def _mut_empty(fd: int) -> os.stat_result:
                    st = real_fstat(fd)
                    cnt["n"] += 1
                    if cnt["n"] >= 2:
                        return os.stat_result(
                            (
                                st.st_mode,
                                st.st_ino,
                                st.st_dev,
                                st.st_nlink,
                                st.st_uid,
                                st.st_gid,
                                st.st_size,
                                st.st_atime,
                                st.st_mtime + 10,
                                st.st_ctime,
                            )
                        )
                    return st

                ns_final = dict(ns)
                ns_final["mode"] = "best"
                ns_final["os"] = type(
                    "_FakeOs", (), {"fstat": staticmethod(_mut_empty)}
                )()
                exec(src, ns_final)
                upload_final = ns_final["_upload_one"]
                assert callable(upload_final)
                with self.assertRaisesRegex(RuntimeError, "mutated mid-read"):
                    upload_final((empty_pt, "best.pt"))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_leading_zero_interval_backoff_and_resume_lookup_warning(self) -> None:
        if not _can_run_bash():
            self.skipTest("bash/timeout required")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            home_dir = tmp / "home"
            home_dir.mkdir()
            _make_rclone_conf(home_dir)
            poll_count = tmp / "poll_count.txt"
            poll_count.write_text("0", encoding="utf-8")
            upload_log = tmp / "upload_calls.log"
            _write_exec(
                bin_dir / "rclone",
                "#!/usr/bin/env bash\n"
                'if [[ "$*" == *"lsjson --files-only -R"* ]]; then\n'
                '  echo "Error 403: insufficientFilePermissions" >&2\n'
                "  exit 1\n"
                "fi\n"
                'if [[ "$*" == *"lsjson --dirs-only"* ]]; then\n'
                '  printf \'[{"Name":"bk_run","ID":"folder-1"}]\\n\'\n'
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
                '      n="$(cat "$TEST_POLL_COUNT")"; n=$((n + 1)); printf "%s" "$n" > "$TEST_POLL_COUNT"\n'
                '      if [[ "$n" -le 2 ]]; then\n'
                '        printf \'__POLL_HEADER__{"state":"running","rc":null,"offset":0,"tb":0,"ckpts":{"resume_state.pt":[%s,10]}}\\n\' "$n"\n'
                "      else\n"
                '        printf \'__POLL_HEADER__{"state":"done","rc":0,"offset":0,"tb":0,"ckpts":{"resume_state.pt":[2,10]}}\\n\'\n'
                "      fi\n"
                "      exit 0\n"
                "    fi\n"
                '    if [[ "$*" == *upload_drive.py* ]]; then\n'
                '      printf "%s\\n" "$*" >> "$TEST_UPLOAD_LOG"\n'
                '      if [[ "$*" == *"STEPCOVNET_ARCHIVE_MODE=checkpoints"* ]]; then exit 1; fi\n'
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
            # Leading-zero decimal "08" must NOT raise bash octal error, and 8s backoff must block tick-2 retry storm!
            env["COLAB_SYNC_CHECKPOINTS_INTERVAL_S"] = "08"
            env["TEST_POLL_COUNT"] = str(poll_count)
            env["TEST_UPLOAD_LOG"] = str(upload_log)

            res = subprocess.run(
                [
                    "bash",
                    str(_REMOTE_SCRIPT),
                    "--session",
                    "bk-sess",
                    "--run-name",
                    "bk_run",
                    "--config",
                    _SAMPLE_CONFIG,
                    "--allow-no-datasets",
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
            self.assertIn("WARNING: Drive resume lookup failed", res.stderr)
            self.assertNotIn("value too great for base", res.stderr)
            uploads = upload_log.read_text(encoding="utf-8").splitlines()
            mid_run = [u for u in uploads if "STEPCOVNET_ARCHIVE_MODE=checkpoints" in u]
            # Tick 1 attempted & failed -> LAST_SYNC_ATTEMPT_TS set -> tick 2 suppressed by 8s backoff!
            self.assertEqual(len(mid_run), 1, msg="\n".join(uploads))

    def test_mint_shard_dir_safety_non_resume_remint_and_owned_cleanup(self) -> None:
        if not _can_run_bash():
            self.skipTest("bash/timeout required")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            home_dir = tmp / "home"
            home_dir.mkdir()
            _make_rclone_conf(home_dir)
            fixture_npz = tmp / "fixture.npz"
            _make_valid_teacher_npz(fixture_npz)
            fixture_json = tmp / "fixture.json"
            fixture_json.write_text(json.dumps({"n_charts": 1}), encoding="utf-8")
            manifest = tmp / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "dataset_config": _SAMPLE_CONFIG,
                        "archives": ["arch.tar"],
                        "checkpoints": [
                            {
                                "rel_path": "r1/best.pt",
                                "weight": 1.0,
                                "cost": 1.0,
                                "audio_radius": 7,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            prov_log = tmp / "prov.log"
            _write_exec(
                bin_dir / "rclone",
                "#!/usr/bin/env bash\n"
                'if [[ "$*" == *"data_archives"* ]]; then\n'
                '  printf \'[{"Name":"arch.tar","ID":"a1","Size":10,"ModTime":"t"}]\\n\'\n'
                'elif [[ "$*" == *"runs"* ]]; then\n'
                '  printf \'[{"Path":"r1/best.pt","ID":"c1","Size":10}]\\n\'\n'
                "fi\n"
                "exit 0\n",
            )
            _write_exec(bin_dir / "sleep", "#!/usr/bin/env bash\nexit 0\n")
            _write_exec(
                bin_dir / "colab",
                "#!/usr/bin/env bash\n"
                "while [[ $# -gt 0 ]]; do\n"
                '  case "$1" in --auth|--config) shift 2 ;; *) break ;; esac\n'
                "done\n"
                'cmd="${1:-}"; shift || true\n'
                'case "$cmd" in\n'
                '  new) printf "prov\\n" >> "$TEST_PROV_LOG"; exit 0 ;;\n'
                "  upload|stop|sessions) exit 0 ;;\n"
                '  exec) if [[ "$*" == *poll_* ]]; then printf "__STATUS__:DONE rc=0\\n"; fi; exit 0 ;;\n'
                "  download)\n"
                '    src="${@: -2:1}"; dst="${@: -1}"\n'
                '    if [[ "$src" == *".npz" ]]; then cp "$TEST_NPZ" "$dst"; else cp "$TEST_JSON" "$dst"; fi\n'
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
            env["TEST_NPZ"] = str(fixture_npz)
            env["TEST_JSON"] = str(fixture_json)

            # Unsafe --shard-dir values rejected up front.
            out_p = tmp / "out" / "merged.npz"
            for bad_dir in (
                "/",
                ".",
                "..",
                str(home_dir),
                str(_REPO_ROOT),
                str(tmp / "out"),
            ):
                r_bad = subprocess.run(
                    [
                        "bash",
                        str(_MINT_SCRIPT),
                        "--manifest",
                        str(manifest),
                        "--output",
                        str(out_p),
                        "--shard-dir",
                        bad_dir,
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(r_bad.returncode, 0, msg=f"bad_dir={bad_dir}")

            # 1) Mint with --keep-shards into shared dir that also holds an unrelated user file.
            sdir = tmp / "keep_dir"
            sdir.mkdir()
            sentinel = sdir / "user_notes.txt"
            sentinel.write_text("keep me", encoding="utf-8")
            r1 = subprocess.run(
                [
                    "bash",
                    str(_MINT_SCRIPT),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(out_p),
                    "--lanes",
                    "L4",
                    "--shard-dir",
                    str(sdir),
                    "--keep-shards",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r1.returncode, 0, msg=r1.stderr + r1.stdout)
            plan_data = json.loads((sdir / "plan.json").read_text(encoding="utf-8"))
            expected_cfg_sha = hashlib.sha256(
                (_REPO_ROOT / _SAMPLE_CONFIG).read_bytes()
            ).hexdigest()
            self.assertEqual(plan_data["dataset_config_sha256"], expected_cfg_sha)

            # 2) Omitting --resume MUST re-mint even though valid shards exist, and cleanup preserves sentinel!
            prov_log.write_text("", encoding="utf-8")
            r2 = subprocess.run(
                [
                    "bash",
                    str(_MINT_SCRIPT),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(out_p),
                    "--lanes",
                    "L4",
                    "--shard-dir",
                    str(sdir),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r2.returncode, 0, msg=r2.stderr + r2.stdout)
            self.assertIn("re-minting (pass --resume", r2.stdout)
            self.assertEqual(prov_log.read_text(encoding="utf-8").strip(), "prov")
            self.assertFalse((sdir / "shard_0.npz").exists())
            self.assertFalse((sdir / "plan.json").exists())
            self.assertTrue(sentinel.is_file())
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep me")

            # 3) Missing/blank keys_sha256 in .meta.json MUST fail validation and re-mint under --resume!
            r3 = subprocess.run(
                [
                    "bash",
                    str(_MINT_SCRIPT),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(out_p),
                    "--lanes",
                    "L4",
                    "--shard-dir",
                    str(sdir),
                    "--keep-shards",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r3.returncode, 0, msg=r3.stderr + r3.stdout)
            meta_p = sdir / "shard_0.meta.json"
            meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
            meta_obj.pop("keys_sha256", None)
            meta_p.write_text(json.dumps(meta_obj), encoding="utf-8")
            prov_log.write_text("", encoding="utf-8")
            r4 = subprocess.run(
                [
                    "bash",
                    str(_MINT_SCRIPT),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(out_p),
                    "--lanes",
                    "L4",
                    "--shard-dir",
                    str(sdir),
                    "--resume",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r4.returncode, 0, msg=r4.stderr + r4.stdout)
            self.assertIn("keys_sha256 missing or mismatch", r4.stderr)
            self.assertEqual(prov_log.read_text(encoding="utf-8").strip(), "prov")


if __name__ == "__main__":
    unittest.main()
