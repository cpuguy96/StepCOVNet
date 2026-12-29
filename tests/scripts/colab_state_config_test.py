from __future__ import annotations

import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_REMOTE_SCRIPT = _REPO_ROOT / "scripts" / "colab_run_remote.sh"
_PROBE_SCRIPT = _REPO_ROOT / "scripts" / "colab_probe.sh"
_WORKTREE_SCRIPT = _REPO_ROOT / "scripts" / "colab_worktree.sh"
_MINT_SCRIPT = _REPO_ROOT / "scripts" / "colab_mint_teacher_sharded.sh"


def _write_exec(path: pathlib.Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _init_fake_repo(root: pathlib.Path) -> pathlib.Path:
    repo = root / "repo"
    (repo / "scripts").mkdir(parents=True)
    for src in (_WORKTREE_SCRIPT, _REMOTE_SCRIPT):
        shutil.copy2(src, repo / "scripts" / src.name)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return repo


@unittest.skipIf(
    sys.platform == "win32" or shutil.which("bash") is None,
    "POSIX bash required",
)
class ColabStateConfigTests(unittest.TestCase):
    """Verify persistent session-state defaults, overrides, and deduplication."""

    def test_bash_syntax_all_colab_state_scripts(self) -> None:
        for script in (_REMOTE_SCRIPT, _PROBE_SCRIPT, _WORKTREE_SCRIPT, _MINT_SCRIPT):
            proc = subprocess.run(
                ["bash", "-n", str(script)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{script.name}: {proc.stderr}")

    def test_colab_run_remote_default_override_empty_and_sanitized_state_config(
        self,
    ) -> None:
        if shutil.which("timeout") is None:
            self.skipTest("timeout binary required")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            calls_log = tmp / "colab_calls.txt"
            _write_exec(
                bin_dir / "colab",
                "#!/usr/bin/env bash\n"
                'printf "%s\\n" "$*" >> "$TEST_COLAB_CALLS"\n'
                'echo "Session not found"\n'
                "exit 1\n",
            )
            _write_exec(bin_dir / "rclone", "#!/usr/bin/env bash\nexit 0\n")

            def _run(
                home_dir: pathlib.Path, extra_args: list[str], session: str
            ) -> tuple[subprocess.CompletedProcess[str], str]:
                calls_log.write_text("", encoding="utf-8")
                env = os.environ.copy()
                env["HOME"] = str(home_dir)
                env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
                env["TEST_COLAB_CALLS"] = str(calls_log)
                env["COLAB_LOCAL_RUNS_DIR"] = str(tmp / "runs")
                env.pop("COLAB_STATE_DIR", None)
                proc = subprocess.run(
                    [
                        "bash",
                        str(_REMOTE_SCRIPT),
                        "--session",
                        session,
                        "--run-name",
                        "r1",
                        "--attach",
                        *extra_args,
                    ],
                    cwd=_REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                return proc, calls_log.read_text(encoding="utf-8").strip()

            # 1. Default omitted --state-config creates persistent dir and uses <session>.json.
            home_def = tmp / "home_default"
            home_def.mkdir()
            proc_def, calls_def = _run(home_def, [], "exp-s2-t4")
            expected_dir = home_def / ".cache" / "stepcovnet" / "colab_sessions"
            expected_cfg = expected_dir / "exp-s2-t4.json"
            self.assertEqual(proc_def.returncode, 2, msg=proc_def.stderr)
            self.assertTrue(expected_dir.is_dir())
            self.assertIn(f"--config {expected_cfg}", calls_def)
            self.assertIn(str(expected_cfg), proc_def.stderr)
            self.assertIn("--state-config", proc_def.stderr)

            # 2. Explicit --state-config override is preserved and does NOT create default dir.
            home_ovr = tmp / "home_override"
            home_ovr.mkdir()
            custom_cfg = tmp / "custom" / "override.json"
            _write_exec(
                bin_dir / "colab",
                "#!/usr/bin/env bash\n"
                'printf "%s\\n" "$*" >> "$TEST_COLAB_CALLS"\n'
                'for arg in "$@"; do\n'
                '  if [[ "$arg" == "status" ]]; then echo "Session not found"; exit 1; fi\n'
                '  if [[ "$arg" == "exec" ]]; then echo \'__POLL_HEADER__{"state":"done","rc":0,"offset":0,"tb":0}\'; exit 0; fi\n'
                "done\n"
                "exit 0\n",
            )
            proc_ovr, calls_ovr = _run(
                home_ovr,
                ["--state-config", str(custom_cfg), "--poll-interval", "0"],
                "exp-s2-t4",
            )
            self.assertFalse(
                (home_ovr / ".cache" / "stepcovnet" / "colab_sessions").exists()
            )
            self.assertIn(f"--config {custom_cfg}", calls_ovr)
            self.assertIsNotNone(proc_ovr.returncode)

            # 3. Empty --state-config "" falls back to persistent default.
            _write_exec(
                bin_dir / "colab",
                "#!/usr/bin/env bash\n"
                'printf "%s\\n" "$*" >> "$TEST_COLAB_CALLS"\n'
                'echo "Session not found"\n'
                "exit 1\n",
            )
            home_empty = tmp / "home_empty"
            home_empty.mkdir()
            proc_emp, calls_emp = _run(home_empty, ["--state-config", ""], "exp-empty")
            self.assertEqual(proc_emp.returncode, 2, msg=proc_emp.stderr)
            emp_cfg = (
                home_empty
                / ".cache"
                / "stepcovnet"
                / "colab_sessions"
                / "exp-empty.json"
            )
            self.assertIn(f"--config {emp_cfg}", calls_emp)

            # 4. Unsafe session names (traversal, spaces, leading dot) are sanitized inside persistent dir.
            home_bad = tmp / "home_bad"
            home_bad.mkdir()
            for unsafe_sess in (
                "../evil name",
                ".hidden-sess",
                "/.hidden",
                "/..",
                " .a",
            ):
                proc_bad, calls_bad = _run(home_bad, [], unsafe_sess)
                self.assertEqual(proc_bad.returncode, 2, msg=proc_bad.stderr)
                bad_dir = home_bad / ".cache" / "stepcovnet" / "colab_sessions"
                cfg_arg = calls_bad.split("--config ", 1)[1].split()[0]
                self.assertTrue(cfg_arg.startswith(f"{bad_dir}/"), msg=cfg_arg)
                self.assertNotIn("../", cfg_arg)
                self.assertFalse(
                    pathlib.Path(cfg_arg).name.startswith("."), msg=cfg_arg
                )

            # 4b. COLAB_STATE_DIR with spaces and multiple trailing slashes works cleanly.
            spaced_dir = tmp / "state dir with spaces"
            calls_log.write_text("", encoding="utf-8")
            env_sp = os.environ.copy()
            env_sp["HOME"] = str(home_bad)
            env_sp["PATH"] = f"{bin_dir}:{env_sp.get('PATH', '')}"
            env_sp["TEST_COLAB_CALLS"] = str(calls_log)
            env_sp["COLAB_LOCAL_RUNS_DIR"] = str(tmp / "runs")
            env_sp["COLAB_STATE_DIR"] = f"{spaced_dir}///"
            proc_sp = subprocess.run(
                [
                    "bash",
                    str(_REMOTE_SCRIPT),
                    "--session",
                    "exp-space",
                    "--run-name",
                    "r1",
                    "--attach",
                ],
                cwd=_REPO_ROOT,
                env=env_sp,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_sp.returncode, 2, msg=proc_sp.stderr)
            self.assertTrue(spaced_dir.is_dir())
            self.assertIn(f"{spaced_dir}/exp-space.json", proc_sp.stderr)
            self.assertNotIn("//exp-space.json", proc_sp.stderr)

            # 4c. Leading ~/ in COLAB_STATE_DIR expands against HOME.
            tilde_dir = home_bad / "tilde_state"
            env_tilde = env_sp.copy()
            env_tilde["COLAB_STATE_DIR"] = "~/tilde_state///"
            proc_tilde = subprocess.run(
                [
                    "bash",
                    str(_REMOTE_SCRIPT),
                    "--session",
                    "exp-tilde",
                    "--run-name",
                    "r1",
                    "--attach",
                ],
                cwd=_REPO_ROOT,
                env=env_tilde,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_tilde.returncode, 2, msg=proc_tilde.stderr)
            self.assertTrue(tilde_dir.is_dir())
            self.assertIn(f"{tilde_dir}/exp-tilde.json", proc_tilde.stderr)

            # 5. Explicit --state-config pointing into default dir ensures dir creation.
            home_in_def = tmp / "home_in_def"
            home_in_def.mkdir()
            in_def_dir = home_in_def / ".cache" / "stepcovnet" / "colab_sessions"
            in_def_cfg = in_def_dir / "custom.json"
            _write_exec(
                bin_dir / "colab",
                "#!/usr/bin/env bash\n"
                'printf "%s\\n" "$*" >> "$TEST_COLAB_CALLS"\n'
                'for arg in "$@"; do\n'
                '  if [[ "$arg" == "exec" ]]; then echo \'__POLL_HEADER__{"state":"done","rc":0,"offset":0,"tb":0}\'; exit 0; fi\n'
                "done\n"
                "exit 0\n",
            )
            _run(
                home_in_def,
                ["--state-config", str(in_def_cfg), "--poll-interval", "0"],
                "exp-indef",
            )
            self.assertTrue(in_def_dir.is_dir())

    def test_colab_probe_dual_dir_discovery_and_dedup(self) -> None:
        if shutil.which("timeout") is None:
            self.skipTest("timeout binary required")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            pers = tmp / "pers"
            legacy = tmp / "legacy"
            pers.mkdir()
            legacy.mkdir()

            _write_exec(
                bin_dir / "colab",
                '#!/usr/bin/env bash\necho "CFG=$4 SESSION=$7"\n',
            )

            # Older persistent file + newer legacy file for same session -> legacy wins.
            p_old = pers / "exp-s2-t4.json"
            p_old.write_text(
                json.dumps(
                    {
                        "exp-s2-t4": {
                            "name": "exp-s2-t4",
                            "endpoint": "ep_old",
                            "variant": "GPU",
                            "accelerator": "T4",
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.utime(p_old, (1000, 1000))

            l_new = legacy / "colab_exp_s2_t4.json"
            l_new.write_text(
                json.dumps(
                    {
                        "exp-s2-t4": {
                            "name": "exp-s2-t4",
                            "endpoint": "ep_new",
                            "variant": "GPU",
                            "accelerator": "T4",
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.utime(l_new, (2000, 2000))

            # Persistent-only TPU session + symlink alias in legacy dir -> single TPU entry.
            p_tpu = pers / "exp-tpu.json"
            p_tpu.write_text(
                json.dumps(
                    {
                        "exp-tpu": {
                            "name": "exp-tpu",
                            "endpoint": "ep_tpu",
                            "variant": "TPU",
                            "accelerator": "V5E1",
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.utime(p_tpu, (3000, 3000))
            (legacy / "colab_exp_tpu.json").symlink_to(p_tpu)

            # Corrupt JSON and invalid raw UTF-8 bytes are skipped cleanly.
            (pers / "bad.json").write_text("{bad", encoding="utf-8")
            (pers / "bad_utf8.json").write_bytes(b"\xff\xfe{}")

            # Equal-mtime tie prefers persistent dir over legacy dir.
            p_tie = pers / "exp-tie-l4.json"
            p_tie.write_text(
                json.dumps(
                    {
                        "exp-tie-l4": {
                            "name": "exp-tie-l4",
                            "endpoint": "ep_tie_pers",
                            "variant": "GPU",
                            "accelerator": "L4",
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.utime(p_tie, (2500, 2500))
            l_tie = legacy / "colab_exp_tie_l4.json"
            l_tie.write_text(
                json.dumps(
                    {
                        "exp-tie-l4": {
                            "name": "exp-tie-l4",
                            "endpoint": "ep_tie_legacy",
                            "variant": "GPU",
                            "accelerator": "L4",
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.utime(l_tie, (2500, 2500))

            # Duplicate endpoint across a different session name is skipped.
            l_dup_ep = legacy / "colab_exp_alias_tpu.json"
            l_dup_ep.write_text(
                json.dumps(
                    {
                        "exp-alias-tpu": {
                            "name": "exp-alias-tpu",
                            "endpoint": "ep_tpu",
                            "variant": "TPU",
                            "accelerator": "V5E1",
                        }
                    }
                ),
                encoding="utf-8",
            )
            os.utime(l_dup_ep, (1500, 1500))

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["COLAB_STATE_DIR"] = str(pers)
            env["COLAB_LEGACY_STATE_DIR"] = str(legacy)
            env.pop("COLAB_STATE_PREFIX", None)

            proc = subprocess.run(
                ["bash", str(_PROBE_SCRIPT)],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(proc.stdout.count("=== t4"), 1, msg=proc.stdout)
            self.assertEqual(proc.stdout.count("=== l4"), 1, msg=proc.stdout)
            self.assertEqual(proc.stdout.count("=== tpu"), 1, msg=proc.stdout)
            self.assertIn(str(l_new.resolve()), proc.stdout)
            self.assertIn(str(p_tie.resolve()), proc.stdout)
            self.assertNotIn(str(l_tie.resolve()), proc.stdout)
            self.assertIn(str(p_tpu.resolve()), proc.stdout)
            self.assertNotIn(str(p_old.resolve()), proc.stdout)
            self.assertNotIn("exp-alias-tpu", proc.stdout)

            # glob.escape handles spaces and glob metacharacters in COLAB_STATE_DIR.
            meta_dir = tmp / "meta [dir]"
            meta_dir.mkdir()
            meta_cfg = meta_dir / "exp-meta.json"
            meta_cfg.write_text(
                json.dumps(
                    {
                        "exp-meta": {
                            "name": "exp-meta",
                            "endpoint": "ep_meta",
                            "variant": "GPU",
                            "accelerator": "A100",
                        }
                    }
                ),
                encoding="utf-8",
            )
            env_meta = env.copy()
            env_meta["COLAB_STATE_DIR"] = str(meta_dir)
            env_meta["COLAB_LEGACY_STATE_DIR"] = str(tmp / "empty_legacy")
            proc_meta = subprocess.run(
                ["bash", str(_PROBE_SCRIPT)],
                capture_output=True,
                text=True,
                env=env_meta,
                check=False,
            )
            self.assertEqual(proc_meta.returncode, 0, msg=proc_meta.stderr)
            self.assertIn("exp-meta", proc_meta.stdout)

            # Explicit COLAB_STATE_PREFIX override limits discovery to matching prefix.
            env_pfx = env.copy()
            env_pfx["COLAB_STATE_PREFIX"] = str(legacy / "colab_exp_s2")
            proc_pfx = subprocess.run(
                ["bash", str(_PROBE_SCRIPT)],
                capture_output=True,
                text=True,
                env=env_pfx,
                check=False,
            )
            self.assertEqual(proc_pfx.returncode, 0, msg=proc_pfx.stderr)
            self.assertEqual(proc_pfx.stdout.count("SESSION:"), 1, msg=proc_pfx.stdout)
            self.assertIn("exp-s2-t4", proc_pfx.stdout)

    def test_colab_worktree_and_mint_persistent_state_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            repo = _init_fake_repo(tmp)
            pers = tmp / "pers"
            pers.mkdir()
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            calls_log = tmp / "colab_calls.txt"
            _write_exec(
                bin_dir / "colab",
                "#!/usr/bin/env bash\n"
                'printf "%s\\n" "$*" >> "$TEST_COLAB_CALLS"\n'
                "exit 0\n",
            )
            _write_exec(bin_dir / "rclone", "#!/usr/bin/env bash\nexit 0\n")

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["COLAB_STATE_DIR"] = str(pers)
            env["TEST_COLAB_CALLS"] = str(calls_log)

            wt_create = subprocess.run(
                ["bash", str(repo / "scripts" / "colab_worktree.sh"), "create", "demo"],
                cwd=repo,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(wt_create.returncode, 0, msg=wt_create.stderr)
            self.assertIn(f"{pers}/exp-demo.json", wt_create.stdout)

            p_state = pers / "exp-demo.json"
            p_state.write_text("{}", encoding="utf-8")
            legacy_state = pathlib.Path("/tmp/colab_exp_demo.json")
            unrelated_state = pers / "exp-unrelated.json"
            unrelated_state.write_text("{}", encoding="utf-8")
            had_legacy = legacy_state.exists()
            if not had_legacy:
                legacy_state.write_text("{}", encoding="utf-8")
            try:
                wt_rm = subprocess.run(
                    [
                        "bash",
                        str(repo / "scripts" / "colab_worktree.sh"),
                        "remove",
                        "demo",
                        "--delete-branch",
                    ],
                    cwd=repo,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
            finally:
                if not had_legacy and legacy_state.exists():
                    legacy_state.unlink()
            self.assertEqual(wt_rm.returncode, 0, msg=wt_rm.stderr)
            self.assertFalse(p_state.exists())
            self.assertFalse(legacy_state.exists())
            self.assertTrue(unrelated_state.exists())
            calls = calls_log.read_text(encoding="utf-8")
            self.assertIn(f"--config {p_state} stop -s exp-demo", calls)
            self.assertIn(f"--config {legacy_state} stop -s exp-demo", calls)

            # Worktree remove rejects traversal names.
            wt_bad = subprocess.run(
                [
                    "bash",
                    str(repo / "scripts" / "colab_worktree.sh"),
                    "remove",
                    "../bad",
                ],
                cwd=repo,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(wt_bad.returncode, 0)
            self.assertIn("name must match", wt_bad.stderr)

            # Mint script rejects unsafe --session-prefix traversal and leading dash.
            manifest = tmp / "m.json"
            manifest.write_text("{}", encoding="utf-8")
            for bad_pfx in ("../bad", "-bad"):
                mint_bad = subprocess.run(
                    [
                        "bash",
                        str(_MINT_SCRIPT),
                        "--manifest",
                        str(manifest),
                        "--output",
                        str(tmp / "out.npz"),
                        "--session-prefix",
                        bad_pfx,
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(mint_bad.returncode, 0, msg=bad_pfx)
                self.assertIn("--session-prefix", mint_bad.stderr, msg=bad_pfx)

            # Mint script cleanup_root stops/removes only spawned sessions, never prefix-sharing neighbors.
            mint_home = tmp / "mint_home"
            (mint_home / ".config" / "rclone").mkdir(parents=True)
            (mint_home / ".config" / "rclone" / "rclone.conf").write_text(
                '[gdrive]\ntoken = {"access_token":"tok","expiry":"2099-01-01T00:00:00Z"}\n',
                encoding="utf-8",
            )
            _write_exec(
                bin_dir / "rclone",
                "#!/usr/bin/env bash\n"
                'if [[ "${1:-}" == "lsjson" ]]; then\n'
                '  if [[ "$*" == *"data_archives"* ]]; then\n'
                '    echo \'[{"Name":"a.tar","ID":"id_a","Size":1,"ModTime":"2026-01-01T00:00:00Z"}]\'\n'
                "  else\n"
                '    echo \'[{"Path":"r/best.pt","ID":"id_c","Size":1}]\'\n'
                "  fi\n"
                "fi\n"
                "exit 0\n",
            )
            _write_exec(
                bin_dir / "colab",
                "#!/usr/bin/env bash\n"
                'printf "%s\\n" "$*" >> "$TEST_COLAB_CALLS"\n'
                'for arg in "$@"; do\n'
                '  if [[ "$arg" == "stop" ]]; then exit 0; fi\n'
                "done\n"
                "exit 1\n",
            )
            manifest.write_text(
                json.dumps(
                    {
                        "dataset_config": "configs/stage2/x.json",
                        "archives": ["a.tar"],
                        "checkpoints": [{"rel_path": "r/best.pt", "weight": 1.0}],
                    }
                ),
                encoding="utf-8",
            )
            spawned_pers = pers / "kdtest-l4.json"
            spawned_pers.write_text("{}", encoding="utf-8")
            spawned_legacy = pathlib.Path("/tmp/colab_kdtest-l4.json")
            neighbor_pers = pers / "kdtest-other-l4.json"
            neighbor_pers.write_text("{}", encoding="utf-8")
            neighbor_legacy = pathlib.Path("/tmp/colab_kdtest-other-l4.json")
            had_sp_legacy = spawned_legacy.exists()
            had_nb_legacy = neighbor_legacy.exists()
            if not had_sp_legacy:
                spawned_legacy.write_text("{}", encoding="utf-8")
            if not had_nb_legacy:
                neighbor_legacy.write_text("{}", encoding="utf-8")
            calls_log.write_text("", encoding="utf-8")
            sleep_log = tmp / "sleep_calls.txt"
            sleep_stub = bin_dir / "sleep"
            _write_exec(
                sleep_stub,
                "#!/usr/bin/env bash\n"
                'printf "%s\\n" "$*" >> "$TEST_SLEEP_CALLS"\n'
                "exit 0\n",
            )
            sleep_log.write_text("", encoding="utf-8")
            env_mint = env.copy()
            env_mint["HOME"] = str(mint_home)
            env_mint["COLAB_MINT_RETRY_SLEEP_S"] = "0"
            env_mint["TEST_SLEEP_CALLS"] = str(sleep_log)
            try:
                mint_run = subprocess.run(
                    [
                        "bash",
                        str(_MINT_SCRIPT),
                        "--manifest",
                        str(manifest),
                        "--output",
                        str(tmp / "out.npz"),
                        "--session-prefix",
                        "kdtest",
                        "--lanes",
                        "L4",
                    ],
                    env=env_mint,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(mint_run.returncode, 0)
                self.assertIn("retrying in 0s...", mint_run.stderr)
                self.assertEqual(sleep_log.read_text(encoding="utf-8").strip(), "")
                self.assertFalse(spawned_pers.exists())
                self.assertFalse(spawned_legacy.exists())
                self.assertTrue(neighbor_pers.exists())
                self.assertTrue(neighbor_legacy.exists())
                mint_calls = calls_log.read_text(encoding="utf-8")
                self.assertIn(f"--config {spawned_pers} stop -s kdtest-l4", mint_calls)
                self.assertIn(
                    f"--config {spawned_legacy} stop -s kdtest-l4", mint_calls
                )
                self.assertNotIn("kdtest-other-l4", mint_calls)

                # Empty/negative/invalid COLAB_MINT_RETRY_SLEEP_S falls back safely to 20s.
                for bad_sleep in ("", "-5", "abc"):
                    sleep_log.write_text("", encoding="utf-8")
                    env_bad_sleep = env_mint.copy()
                    env_bad_sleep["COLAB_MINT_RETRY_SLEEP_S"] = bad_sleep
                    mint_bad_sleep = subprocess.run(
                        [
                            "bash",
                            str(_MINT_SCRIPT),
                            "--manifest",
                            str(manifest),
                            "--output",
                            str(tmp / "out.npz"),
                            "--session-prefix",
                            "kdbadsleep",
                            "--lanes",
                            "L4",
                        ],
                        env=env_bad_sleep,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(mint_bad_sleep.returncode, 0, msg=bad_sleep)
                    self.assertIn(
                        f"WARN: invalid COLAB_MINT_RETRY_SLEEP_S='{bad_sleep}', defaulting to 20s",
                        mint_bad_sleep.stderr,
                    )
                    self.assertIn("retrying in 20s...", mint_bad_sleep.stderr)
                    self.assertEqual(
                        sleep_log.read_text(encoding="utf-8").strip(), "20"
                    )

                # Leading-zero decimal ("08") passes validation without bash octal error.
                sleep_log.write_text("", encoding="utf-8")
                env_oct_sleep = env_mint.copy()
                env_oct_sleep["COLAB_MINT_RETRY_SLEEP_S"] = "08"
                mint_oct_sleep = subprocess.run(
                    [
                        "bash",
                        str(_MINT_SCRIPT),
                        "--manifest",
                        str(manifest),
                        "--output",
                        str(tmp / "out.npz"),
                        "--session-prefix",
                        "kdoctsleep",
                        "--lanes",
                        "L4",
                    ],
                    env=env_oct_sleep,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(mint_oct_sleep.returncode, 0)
                self.assertNotIn("WARN:", mint_oct_sleep.stderr)
                self.assertIn("retrying in 08s...", mint_oct_sleep.stderr)
                self.assertEqual(sleep_log.read_text(encoding="utf-8").strip(), "08")
            finally:
                sleep_stub.unlink(missing_ok=True)
                if not had_sp_legacy and spawned_legacy.exists():
                    spawned_legacy.unlink()
                if not had_nb_legacy and neighbor_legacy.exists():
                    neighbor_legacy.unlink()

            # colab_probe.sh expands leading ~/ in COLAB_STATE_DIR.
            env_probe_tilde = env.copy()
            env_probe_tilde["HOME"] = str(tmp)
            env_probe_tilde["COLAB_STATE_DIR"] = "~/pers"
            env_probe_tilde["COLAB_LEGACY_STATE_DIR"] = str(tmp / "empty_leg_tilde")
            env_probe_tilde.pop("COLAB_STATE_PREFIX", None)
            _write_exec(
                bin_dir / "colab",
                '#!/usr/bin/env bash\necho "CFG=$4 SESSION=$7"\n',
            )
            probe_tilde_cfg = pers / "exp-tilde-probe.json"
            probe_tilde_cfg.write_text(
                json.dumps(
                    {
                        "exp-tilde-probe": {
                            "name": "exp-tilde-probe",
                            "endpoint": "ep_tilde_probe",
                            "variant": "GPU",
                            "accelerator": "T4",
                        }
                    }
                ),
                encoding="utf-8",
            )
            proc_probe_tilde = subprocess.run(
                ["bash", str(_PROBE_SCRIPT)],
                capture_output=True,
                text=True,
                env=env_probe_tilde,
                check=False,
            )
            self.assertEqual(
                proc_probe_tilde.returncode, 0, msg=proc_probe_tilde.stderr
            )
            self.assertIn("exp-tilde-probe", proc_probe_tilde.stdout)


if __name__ == "__main__":
    unittest.main()
