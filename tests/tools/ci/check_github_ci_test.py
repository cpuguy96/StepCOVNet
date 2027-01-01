import contextlib
import io
import json
import subprocess
import unittest
import urllib.error
from unittest import mock

from tools.ci import check_github_ci


class ParseRemoteAndResolveTest(unittest.TestCase):
    def test_parse_github_repo_from_remote_variants(self):
        cases = (
            ("https://github.com/cpuguy96/StepCOVNet.git", "cpuguy96/StepCOVNet"),
            ("https://github.com/cpuguy96/StepCOVNet", "cpuguy96/StepCOVNet"),
            ("https://user@github.com/owner/repo.git/", "owner/repo"),
            ("git@github.com:owner/repo.git", "owner/repo"),
            ("ssh://git@github.com/owner/repo.git", "owner/repo"),
        )
        for url, expected in cases:
            with self.subTest(url=url):
                self.assertEqual(
                    check_github_ci.parse_github_repo_from_remote(url),
                    expected,
                )

        with self.assertRaises(ValueError):
            check_github_ci.parse_github_repo_from_remote(
                "https://gitlab.com/owner/repo.git"
            )

    def test_resolve_repo_and_sha_falls_back_to_git(self):
        with mock.patch.object(
            subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess(
                    ["git", "remote", "get-url", "origin"],
                    0,
                    stdout="git@github.com:o/r.git\n",
                    stderr="",
                ),
                subprocess.CompletedProcess(
                    ["git", "rev-parse", "HEAD"],
                    0,
                    stdout="abcdef1234567890\n",
                    stderr="",
                ),
            ],
            autospec=True,
        ) as mock_run:
            repo, sha = check_github_ci.resolve_repo_and_sha(None, None)
        self.assertEqual(repo, "o/r")
        self.assertEqual(sha, "abcdef1234567890")
        expected_kwargs = {
            "stdin": subprocess.DEVNULL,
            "capture_output": True,
            "text": True,
            "timeout": 10.0,
            "check": True,
        }
        self.assertEqual(
            mock_run.call_args_list,
            [
                mock.call(["git", "remote", "get-url", "origin"], **expected_kwargs),
                mock.call(["git", "rev-parse", "HEAD"], **expected_kwargs),
            ],
        )


class InspectCiStatusTest(unittest.TestCase):
    def _make_fetcher(self, responses: dict[str, dict]):
        def _fake_fetch(url: str, *, timeout: float = 15.0, token: str | None = None):
            del timeout, token
            if url not in responses:
                raise AssertionError(f"Unexpected URL fetched: {url}")
            return responses[url]

        return _fake_fetch

    def test_all_green_dedupes_rerun_and_uses_prefix_match(self):
        sha_full = "016d0e3" + "0" * 33
        runs_url = "https://api.github.com/repos/o/r/actions/runs?per_page=20"
        jobs_old = "https://api.github.com/repos/o/r/actions/runs/100/jobs"
        jobs_new = "https://api.github.com/repos/o/r/actions/runs/101/jobs"
        fetcher = self._make_fetcher(
            {
                runs_url: {
                    "workflow_runs": [
                        {
                            "id": 100,
                            "run_number": 10,
                            "name": "Pre-Submit Checks",
                            "head_sha": sha_full,
                            "status": "completed",
                            "conclusion": "failure",
                            "html_url": "https://github.com/o/r/actions/runs/100",
                            "jobs_url": jobs_old,
                        },
                        {
                            "id": 101,
                            "run_number": 11,
                            "name": "Pre-Submit Checks",
                            "head_sha": sha_full,
                            "status": "completed",
                            "conclusion": "success",
                            "html_url": "https://github.com/o/r/actions/runs/101",
                            "jobs_url": jobs_new,
                        },
                        {
                            "id": 102,
                            "run_number": 5,
                            "name": "CodeQL Advanced",
                            "head_sha": sha_full,
                            "status": "in_progress",
                            "conclusion": None,
                            "html_url": "https://github.com/o/r/actions/runs/102",
                            "jobs_url": "https://api.github.com/repos/o/r/actions/runs/102/jobs",
                        },
                    ]
                },
                jobs_new: {
                    "jobs": [
                        {
                            "name": "validation (3.13)",
                            "status": "completed",
                            "conclusion": "success",
                            "steps": [
                                {"name": "Run Unit Tests", "conclusion": "success"}
                            ],
                        },
                        {
                            "name": "validation (3.14)",
                            "status": "completed",
                            "conclusion": "success",
                            "steps": [],
                        },
                    ]
                },
            }
        )
        rep = check_github_ci.inspect_ci_status(
            repo="o/r", sha="016d0e3", fetcher=fetcher
        )
        self.assertEqual(rep["exit_code"], check_github_ci.EXIT_SUCCESS)
        self.assertEqual(rep["state"], "success")
        self.assertEqual(len(rep["runs"]), 1)
        self.assertEqual(rep["runs"][0]["id"], 101)
        text = check_github_ci.format_status_report(rep)
        self.assertIn("validation (3.13): completed/success", text)

    def test_failed_job_and_failed_step_reported(self):
        sha_full = "a" * 40
        runs_url = f"https://api.github.com/repos/o/r/actions/runs?head_sha={sha_full}&per_page=20"
        jobs_url = "https://api.github.com/repos/o/r/actions/runs/200/jobs"
        fetcher = self._make_fetcher(
            {
                runs_url: {
                    "workflow_runs": [
                        {
                            "id": 200,
                            "run_number": 20,
                            "name": "Pre-Submit Checks",
                            "head_sha": sha_full,
                            "status": "completed",
                            "conclusion": "failure",
                            "html_url": "https://github.com/o/r/actions/runs/200",
                            "jobs_url": jobs_url,
                        }
                    ]
                },
                jobs_url: {
                    "jobs": [
                        {
                            "name": "validation (3.13)",
                            "status": "completed",
                            "conclusion": "failure",
                            "steps": [
                                {"name": "Ruff check", "conclusion": "success"},
                                {"name": "Run Unit Tests", "conclusion": "failure"},
                            ],
                        },
                        {
                            "name": "validation (3.14)",
                            "status": "in_progress",
                            "conclusion": None,
                            "steps": [],
                        },
                    ]
                },
            }
        )
        rep = check_github_ci.inspect_ci_status(
            repo="o/r", sha=sha_full, fetcher=fetcher
        )
        self.assertEqual(rep["exit_code"], check_github_ci.EXIT_FAILURE)
        self.assertEqual(rep["state"], "failure")
        self.assertEqual(rep["runs"][0]["jobs"][0]["failed_steps"], ["Run Unit Tests"])
        self.assertIn("Run Unit Tests", check_github_ci.format_status_report(rep))

    def test_no_runs_yet_returns_pending(self):
        sha_full = "b" * 40
        runs_url = f"https://api.github.com/repos/o/r/actions/runs?head_sha={sha_full}&per_page=20"
        recent_url = "https://api.github.com/repos/o/r/actions/runs?per_page=20"
        rep = check_github_ci.inspect_ci_status(
            repo="o/r",
            sha=sha_full,
            fetcher=self._make_fetcher(
                {runs_url: {"workflow_runs": []}, recent_url: {"workflow_runs": []}}
            ),
        )
        self.assertEqual(rep["exit_code"], check_github_ci.EXIT_PENDING)
        self.assertEqual(rep["state"], "pending")

    def test_full_sha_falls_back_to_recent_runs_when_head_sha_index_lags(self):
        sha_full = "d" * 40
        runs_url = f"https://api.github.com/repos/o/r/actions/runs?head_sha={sha_full}&per_page=20"
        recent_url = "https://api.github.com/repos/o/r/actions/runs?per_page=20"
        jobs_url = "https://api.github.com/repos/o/r/actions/runs/401/jobs"
        rep = check_github_ci.inspect_ci_status(
            repo="o/r",
            sha=sha_full,
            workflow="Web Checks",
            fetcher=self._make_fetcher(
                {
                    runs_url: {"workflow_runs": []},
                    recent_url: {
                        "workflow_runs": [
                            {
                                "id": 401,
                                "run_number": 1,
                                "name": "Web Checks",
                                "head_sha": sha_full,
                                "status": "completed",
                                "conclusion": "success",
                                "html_url": "https://github.com/o/r/actions/runs/401",
                                "jobs_url": jobs_url,
                            }
                        ]
                    },
                    jobs_url: {
                        "jobs": [
                            {
                                "name": "web-build-and-test",
                                "status": "completed",
                                "conclusion": "success",
                                "steps": [],
                            }
                        ]
                    },
                }
            ),
        )
        self.assertEqual(rep["exit_code"], check_github_ci.EXIT_SUCCESS)
        self.assertEqual(rep["state"], "success")
        self.assertEqual(rep["runs"][0]["id"], 401)


class RunCheckWaitAndCliTest(unittest.TestCase):
    def test_wait_transitions_pending_to_success_deterministically(self):
        sha_full = "c" * 40
        runs_url = f"https://api.github.com/repos/o/r/actions/runs?head_sha={sha_full}&per_page=20"
        jobs_url = "https://api.github.com/repos/o/r/actions/runs/300/jobs"
        poll_count = {"n": 0}
        now = {"t": 0.0}
        sleeps: list[float] = []

        def _fake_fetch(url: str, *, timeout: float = 15.0, token: str | None = None):
            del timeout, token
            if url == runs_url:
                poll_count["n"] += 1
                is_done = poll_count["n"] >= 3
                return {
                    "workflow_runs": [
                        {
                            "id": 300,
                            "run_number": 30,
                            "name": "Pre-Submit Checks",
                            "head_sha": sha_full,
                            "status": "completed" if is_done else "in_progress",
                            "conclusion": "success" if is_done else None,
                            "html_url": "https://github.com/o/r/actions/runs/300",
                            "jobs_url": jobs_url,
                        }
                    ]
                }
            is_done = poll_count["n"] >= 3
            return {
                "jobs": [
                    {
                        "name": "validation (3.13)",
                        "status": "completed" if is_done else "in_progress",
                        "conclusion": "success" if is_done else None,
                        "steps": [],
                    }
                ]
            }

        def _fake_sleep(dt: float) -> None:
            sleeps.append(dt)
            now["t"] += dt

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_github_ci.run_check(
                [
                    "--repo",
                    "o/r",
                    "--sha",
                    sha_full,
                    "--wait",
                    "--poll-interval",
                    "10",
                    "--timeout",
                    "100",
                ],
                fetcher=_fake_fetch,
                sleep_fn=_fake_sleep,
                clock_fn=lambda: now["t"],
            )
        self.assertEqual(code, check_github_ci.EXIT_SUCCESS)
        self.assertEqual(len(sleeps), 2)
        self.assertIn("state=success (exit=0)", buf.getvalue())

    def test_wait_timeout_returns_pending_and_json_mode(self):
        sha_full = "d" * 40
        now = {"t": 0.0}
        seen_urls: list[str] = []

        def _fake_fetch(url: str, *, timeout: float = 15.0, token: str | None = None):
            del timeout, token
            seen_urls.append(url)
            self.assertIn("/repos/o/r/actions/runs?", url)
            return {"workflow_runs": []}

        def _fake_sleep(dt: float) -> None:
            now["t"] += dt

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = check_github_ci.run_check(
                [
                    "--repo",
                    "o/r",
                    "--sha",
                    sha_full,
                    "--wait",
                    "--poll-interval",
                    "5",
                    "--timeout",
                    "10",
                    "--json",
                ],
                fetcher=_fake_fetch,
                sleep_fn=_fake_sleep,
                clock_fn=lambda: now["t"],
            )
        self.assertEqual(code, check_github_ci.EXIT_PENDING)
        self.assertTrue(any(f"head_sha={sha_full}" in u for u in seen_urls))
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["state"], "pending")

    def test_network_error_returns_exit_error(self):
        def _boom(url: str, *, timeout: float = 15.0, token: str | None = None):
            del url, timeout, token
            raise urllib.error.URLError("offline")

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = check_github_ci.run_check(
                ["--repo", "o/r", "--sha", "e" * 40],
                fetcher=_boom,
            )
        self.assertEqual(code, check_github_ci.EXIT_ERROR)
        self.assertIn("offline", err.getvalue())

    def test_wait_transitions_pending_to_failure_returns_one(self):
        sha_full = "f" * 40
        runs_url = f"https://api.github.com/repos/o/r/actions/runs?head_sha={sha_full}&per_page=20"
        jobs_url = "https://api.github.com/repos/o/r/actions/runs/400/jobs"
        poll_count = {"n": 0}
        now = {"t": 0.0}

        def _fake_fetch(url: str, *, timeout: float = 15.0, token: str | None = None):
            del timeout, token
            if url == runs_url:
                poll_count["n"] += 1
                done = poll_count["n"] >= 2
                return {
                    "workflow_runs": [
                        {
                            "id": 400,
                            "run_number": 40,
                            "name": "Pre-Submit Checks",
                            "head_sha": sha_full,
                            "status": "completed" if done else "queued",
                            "conclusion": "failure" if done else None,
                            "html_url": "https://github.com/o/r/actions/runs/400",
                            "jobs_url": jobs_url,
                        }
                    ]
                }
            done = poll_count["n"] >= 2
            return {
                "jobs": [
                    {
                        "name": "validation (3.14)",
                        "status": "completed" if done else "queued",
                        "conclusion": "failure" if done else None,
                        "steps": (
                            [{"name": "Pyright type check", "conclusion": "failure"}]
                            if done
                            else []
                        ),
                    }
                ]
            }

        def _fake_sleep(dt: float) -> None:
            now["t"] += dt

        buf = io.StringIO()
        with (
            mock.patch.object(
                check_github_ci,
                "fetch_github_json",
                side_effect=_fake_fetch,
                autospec=True,
            ),
            mock.patch.object(
                check_github_ci.time, "sleep", side_effect=_fake_sleep, autospec=True
            ),
            mock.patch.object(
                check_github_ci.time,
                "monotonic",
                side_effect=lambda: now["t"],
                autospec=True,
            ),
            contextlib.redirect_stdout(buf),
        ):
            code = check_github_ci.main(
                [
                    "--repo",
                    "o/r",
                    "--sha",
                    sha_full,
                    "--wait",
                    "--poll-interval",
                    "5",
                    "--timeout",
                    "60",
                ]
            )
        self.assertEqual(code, check_github_ci.EXIT_FAILURE)
        self.assertIn("Pyright type check", buf.getvalue())

    def test_failed_job_fetches_annotations_and_filters_generic_noise(self):
        sha_full = "b" * 40
        runs_url = f"https://api.github.com/repos/o/r/actions/runs?head_sha={sha_full}&per_page=20"
        jobs_url = "https://api.github.com/repos/o/r/actions/runs/500/jobs"
        ann_url = (
            "https://api.github.com/repos/o/r/check-runs/9001/annotations?per_page=30"
        )

        def _fake_json(url: str, *, timeout: float = 15.0, token: str | None = None):
            del timeout, token
            if url == runs_url:
                return {
                    "workflow_runs": [
                        {
                            "id": 500,
                            "run_number": 50,
                            "name": "Pre-Submit Checks",
                            "head_sha": sha_full,
                            "status": "completed",
                            "conclusion": "failure",
                            "html_url": "https://github.com/o/r/actions/runs/500",
                            "jobs_url": jobs_url,
                        }
                    ]
                }
            if url == jobs_url:
                return {
                    "jobs": [
                        {
                            "id": 9001,
                            "name": "validation (3.13)",
                            "status": "completed",
                            "conclusion": "failure",
                            "steps": [
                                {"name": "Run Unit Tests", "conclusion": "failure"}
                            ],
                        }
                    ]
                }
            raise AssertionError(f"Unexpected URL: {url}")

        def _fake_anns(url: str, *, timeout: float = 15.0, token: str | None = None):
            del timeout, token
            self.assertEqual(url, ann_url)
            return [
                {
                    "path": ".github",
                    "start_line": 1,
                    "title": "",
                    "message": "Process completed with exit code 1.",
                },
                {
                    "path": "tests/stage2/motif_test.py",
                    "start_line": 248,
                    "title": "pytest (failure): tests/stage2/motif_test.py::test_x",
                    "message": "AssertionError: boom",
                },
            ]

        rep = check_github_ci.inspect_ci_status(
            repo="o/r",
            sha=sha_full,
            fetcher=_fake_json,
            annotations_fetcher=_fake_anns,
        )
        anns = rep["runs"][0]["jobs"][0]["annotations"]
        self.assertEqual(len(anns), 1)
        self.assertEqual(anns[0]["path"], "tests/stage2/motif_test.py")
        rendered = check_github_ci.format_status_report(rep)
        self.assertIn("tests/stage2/motif_test.py:248 - AssertionError: boom", rendered)
        self.assertNotIn("Process completed with exit code 1.", rendered)

        # Network errors fetching annotations degrade gracefully.
        def _err_anns(url: str, *, timeout: float = 15.0, token: str | None = None):
            del url, timeout, token
            raise urllib.error.URLError("offline")

        rep_err = check_github_ci.inspect_ci_status(
            repo="o/r",
            sha=sha_full,
            fetcher=_fake_json,
            annotations_fetcher=_err_anns,
        )
        self.assertEqual(rep_err["exit_code"], check_github_ci.EXIT_FAILURE)
        self.assertNotIn("annotations", rep_err["runs"][0]["jobs"][0])
        self.assertIn("offline", rep_err["runs"][0]["jobs"][0]["annotations_note"])
        self.assertIn(
            "[annotations] Unable to fetch check-run annotations: ",
            check_github_ci.format_status_report(rep_err),
        )

    def test_duration_telemetry_and_slow_ci_warnings(self):
        sha_full = "1" * 40
        runs_url = f"https://api.github.com/repos/o/r/actions/runs?head_sha={sha_full}&per_page=20"
        jobs_url = "https://api.github.com/repos/o/r/actions/runs/600/jobs"

        def _fake_json(url: str, *, timeout: float = 15.0, token: str | None = None):
            del timeout, token
            if url == runs_url:
                return {
                    "workflow_runs": [
                        {
                            "id": 600,
                            "run_number": 60,
                            "name": "Pre-Submit Checks",
                            "head_sha": sha_full,
                            "status": "completed",
                            "conclusion": "success",
                            "html_url": "https://github.com/o/r/actions/runs/600",
                            "jobs_url": jobs_url,
                        }
                    ]
                }
            if url == jobs_url:
                return {
                    "jobs": [
                        {
                            "id": 0,
                            "name": "static-checks",
                            "status": "completed",
                            "conclusion": "success",
                            "started_at": "2026-12-04T10:00:00Z",
                            "completed_at": "2026-12-04T10:00:44Z",
                            "steps": [],
                        },
                        {
                            "id": 0,
                            "name": "unit-tests (3.14, 1)",
                            "status": "completed",
                            "conclusion": "success",
                            "started_at": "2026-12-04T10:00:10Z",
                            "completed_at": "2026-12-04T10:02:45Z",
                            "steps": [],
                        },
                    ]
                }
            raise AssertionError(f"Unexpected URL: {url}")

        self.assertEqual(check_github_ci.DEFAULT_WARN_JOB_SECONDS, 150.0)
        rep = check_github_ci.inspect_ci_status(
            repo="o/r", sha=sha_full, fetcher=_fake_json
        )
        run = rep["runs"][0]
        self.assertEqual(run["wall_clock_sec"], 165.0)
        self.assertEqual(run["jobs"][0]["duration_sec"], 44.0)
        self.assertEqual(run["jobs"][1]["duration_sec"], 155.0)

        rendered_default = check_github_ci.format_status_report(rep)
        self.assertIn("completed/success [2m 45s]", rendered_default)
        self.assertIn("static-checks: completed/success (44s)", rendered_default)
        self.assertIn(
            "unit-tests (3.14, 1): completed/success (2m 35s)", rendered_default
        )
        self.assertNotIn("[WARN] slow CI run", rendered_default)
        self.assertIn(
            "[WARN] slow CI job unit-tests (3.14, 1): 2m 35s > 2m 30s budget",
            rendered_default,
        )

        # Jobs under 150s (e.g. 2m 22s = 142s) do not trigger slow CI job warnings.
        rep_under = {
            **rep,
            "runs": [
                {
                    **run,
                    "jobs": [
                        run["jobs"][0],
                        {**run["jobs"][1], "duration_sec": 142.0},
                    ],
                }
            ],
        }
        self.assertNotIn(
            "[WARN] slow CI job", check_github_ci.format_status_report(rep_under)
        )

        rendered_strict = check_github_ci.format_status_report(
            rep, warn_run_seconds=100.0, warn_job_seconds=160.0
        )
        self.assertIn("[WARN] slow CI run: 2m 45s > 1m 40s budget", rendered_strict)
        self.assertNotIn("[WARN] slow CI job", rendered_strict)

        rendered_disabled = check_github_ci.format_status_report(
            rep, warn_run_seconds=0.0, warn_job_seconds=0.0
        )
        self.assertNotIn("[WARN]", rendered_disabled)

    def test_green_run_warning_annotations_deduped_and_resilient(self):
        sha_full = "2" * 40
        runs_url = f"https://api.github.com/repos/o/r/actions/runs?head_sha={sha_full}&per_page=20"
        jobs_url = "https://api.github.com/repos/o/r/actions/runs/700/jobs"
        node_warn = "Node.js 20 is deprecated. Actions: astral-sh/setup-uv@v6."
        single_warn = "Single job cache miss notice."

        def _fake_json(url: str, *, timeout: float = 15.0, token: str | None = None):
            del timeout, token
            if url == runs_url:
                return {
                    "workflow_runs": [
                        {
                            "id": 700,
                            "run_number": 70,
                            "name": "Pre-Submit Checks",
                            "head_sha": sha_full,
                            "status": "completed",
                            "conclusion": "success",
                            "run_started_at": "2026-12-04T10:00:00Z",
                            "updated_at": "2026-12-04T10:01:05Z",
                            "html_url": "https://github.com/o/r/actions/runs/700",
                            "jobs_url": jobs_url,
                        }
                    ]
                }
            if url == jobs_url:
                return {
                    "jobs": [
                        {
                            "id": 801,
                            "name": "static-checks",
                            "status": "completed",
                            "conclusion": "success",
                            "steps": [],
                        },
                        {
                            "id": 802,
                            "name": "notebooks",
                            "status": "completed",
                            "conclusion": "success",
                            "steps": [],
                        },
                        {
                            "id": 803,
                            "name": "coverage",
                            "status": "completed",
                            "conclusion": "success",
                            "steps": [],
                        },
                    ]
                }
            raise AssertionError(f"Unexpected URL: {url}")

        def _fake_anns(url: str, *, timeout: float = 15.0, token: str | None = None):
            del timeout, token
            if "/801/" in url:
                return [
                    {
                        "annotation_level": "warning",
                        "path": ".github",
                        "start_line": 1,
                        "title": "",
                        "message": node_warn,
                    },
                    {
                        "annotation_level": "notice",
                        "path": ".github",
                        "start_line": 1,
                        "title": "",
                        "message": "Ignored notice",
                    },
                ]
            if "/802/" in url:
                return [
                    {
                        "annotation_level": "warning",
                        "path": ".github",
                        "start_line": 1,
                        "title": "",
                        "message": node_warn,
                    },
                    {
                        "annotation_level": "warning",
                        "path": ".github",
                        "start_line": 1,
                        "title": "",
                        "message": single_warn,
                    },
                ]
            if "/803/" in url:
                raise urllib.error.URLError("transient network glitch")
            raise AssertionError(f"Unexpected annotations URL: {url}")

        rep = check_github_ci.inspect_ci_status(
            repo="o/r",
            sha=sha_full,
            fetcher=_fake_json,
            annotations_fetcher=_fake_anns,
        )
        self.assertEqual(rep["exit_code"], check_github_ci.EXIT_SUCCESS)
        self.assertEqual(rep["runs"][0]["wall_clock_sec"], 65.0)
        self.assertEqual(len(rep["runs"][0]["jobs"][0]["warnings"]), 1)
        self.assertNotIn("warnings", rep["runs"][0]["jobs"][2])

        rendered = check_github_ci.format_status_report(rep)
        self.assertIn(f"[WARN] (2 jobs) {node_warn}", rendered)
        self.assertIn(f"[WARN] (notebooks) {single_warn}", rendered)
        self.assertNotIn("Ignored notice", rendered)
        self.assertNotIn("[CI PARITY GAP]", rendered)

    def test_format_status_report_emits_ci_parity_gap_only_on_failure(self):
        fail_report = {
            "repo": "o/r",
            "sha": "abcdef1234567",
            "state": "failure",
            "exit_code": check_github_ci.EXIT_FAILURE,
            "runs": [
                {
                    "id": 900,
                    "name": "Pre-Submit Checks",
                    "status": "completed",
                    "conclusion": "failure",
                    "wall_clock_sec": 42.0,
                    "html_url": "https://github.com/o/r/actions/runs/900",
                    "jobs": [
                        {
                            "name": "notebooks",
                            "status": "completed",
                            "conclusion": "failure",
                            "duration_sec": 36.0,
                            "failed_steps": ["Test Jupyter Notebooks"],
                        }
                    ],
                }
            ],
        }
        rendered_fail = check_github_ci.format_status_report(fail_report)
        self.assertIn("[CI PARITY GAP]", rendered_fail)
        self.assertIn("scripts/git_hooks/pre-push", rendered_fail)

        pending_report = dict(fail_report, state="pending", exit_code=2)
        self.assertNotIn(
            "[CI PARITY GAP]",
            check_github_ci.format_status_report(pending_report),
        )

    def test_run_git_logs_and_validation_errors(self):
        from tools.ci import github_ci_report

        with mock.patch.object(
            check_github_ci.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, "abc\n", ""),
            autospec=True,
        ):
            self.assertEqual(check_github_ci._run_git(["rev-parse", "HEAD"]), "abc")
        with (
            mock.patch.object(
                check_github_ci.subprocess,
                "run",
                side_effect=OSError("no git"),
                autospec=True,
            ),
            self.assertRaises(ValueError),
        ):
            check_github_ci._run_git(["rev-parse", "HEAD"])

        with self.assertRaises(ValueError):
            check_github_ci.resolve_repo_and_sha("noslash", "abc")
        with (
            mock.patch.object(
                check_github_ci.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, "\n", ""),
                autospec=True,
            ),
            self.assertRaises(ValueError),
        ):
            check_github_ci.resolve_repo_and_sha("o/r", "")
        self.assertEqual(
            check_github_ci.run_check(["--repo", "noslash", "--sha", "abc"]),
            check_github_ci.EXIT_ERROR,
        )

        # Cover github_ci_report edge branches and include_logs success/error.
        self.assertIsNone(github_ci_report._parse_iso_timestamp(""))
        self.assertIsNone(github_ci_report._parse_iso_timestamp("not-a-date"))
        self.assertIsNone(
            github_ci_report._parse_duration_seconds("bad", "2026-01-01T00:00:00Z")
        )
        self.assertEqual(github_ci_report._format_duration(None), "")
        with self.assertRaises(ValueError):
            github_ci_report._summarize_run_jobs(
                {"id": 1},
                repo="o/r",
                http_timeout=1.0,
                token=None,
                fetcher=lambda *_a, **_k: {"jobs": []},
            )
        with self.assertRaises(ValueError):
            github_ci_report._summarize_run_jobs(
                {"id": 1},
                repo="o/r",
                http_timeout=1.0,
                token=None,
                fetcher=lambda *_a, **_k: {"jobs": []},
                annotations_fetcher=lambda *_a, **_k: [],
            )

        jobs_log, wall = github_ci_report._summarize_run_jobs(
            {"id": 1, "status": "in_progress"},
            repo="o/r",
            http_timeout=1.0,
            token="tok",
            fetcher=lambda *_a, **_k: {
                "jobs": [
                    {
                        "id": 10,
                        "name": "j1",
                        "status": "completed",
                        "conclusion": "failure",
                        "steps": [],
                    },
                    {
                        "id": 11,
                        "name": "j2",
                        "status": "completed",
                        "conclusion": "failure",
                        "steps": [],
                    },
                    {
                        "id": 12,
                        "name": "j3",
                        "status": "completed",
                        "conclusion": "success",
                        "steps": [],
                    },
                ]
            },
            annotations_fetcher=lambda *_a, **_k: [
                {"annotation_level": "warning", "message": "   "}
            ],
            log_fetcher=lambda url, **_k: (
                "a\nb\nc" if "/10/" in url else (_ for _ in ()).throw(OSError("denied"))
            ),
            include_logs=True,
            log_lines=2,
        )
        self.assertIsNone(wall)
        self.assertEqual(jobs_log[0]["log_tail"], ["b", "c"])
        self.assertIn("denied", jobs_log[1]["log_note"])
        self.assertNotIn("warnings", jobs_log[2])

        # Also cover empty runs formatting + log_tail / log_note rendering.
        self.assertIn(
            "no runs found",
            github_ci_report.format_status_report(
                {
                    "repo": "o/r",
                    "sha": "abc",
                    "state": "pending",
                    "exit_code": 2,
                    "runs": [],
                }
            ),
        )
        rendered = github_ci_report.format_status_report(
            {
                "repo": "o/r",
                "sha": "abc",
                "state": "failure",
                "exit_code": 1,
                "runs": [
                    {
                        "id": 1,
                        "name": "wf",
                        "status": "completed",
                        "conclusion": "failure",
                        "wall_clock_sec": None,
                        "html_url": "u",
                        "jobs": [
                            {
                                "name": "j1",
                                "status": "completed",
                                "conclusion": "failure",
                                "duration_sec": None,
                                "failed_steps": [],
                                "log_note": "n/a",
                                "log_tail": ["boom"],
                            }
                        ],
                    }
                ],
            }
        )
        self.assertIn("[logs] n/a", rendered)
        self.assertIn("| boom", rendered)
        # Cover --wait with --json suppressing intermediate prints + --wait polling unchanged fingerprint.
        now = {"t": 0.0}
        with contextlib.redirect_stdout(io.StringIO()):
            rc_wait = check_github_ci.run_check(
                [
                    "--repo",
                    "o/r",
                    "--sha",
                    "a" * 40,
                    "--wait",
                    "--poll-interval",
                    "5",
                    "--timeout",
                    "10",
                ],
                fetcher=lambda *_a, **_k: {"workflow_runs": []},
                sleep_fn=lambda dt: now.__setitem__("t", now["t"] + dt),
                clock_fn=lambda: now["t"],
            )
        self.assertEqual(rc_wait, check_github_ci.EXIT_PENDING)
        # Cover --wait hitting an older run_number ignored by _select_latest_runs_per_workflow.
        self.assertEqual(
            len(
                github_ci_report._select_latest_runs_per_workflow(
                    [
                        {"name": "wf", "run_number": 5, "id": 2},
                        {"name": "wf", "run_number": 4, "id": 1},
                    ]
                )
            ),
            1,
        )
        # Cover _summarize_run_jobs without explicit jobs_url + non-matching sha + all_workflows=True.
        rep_all = check_github_ci.inspect_ci_status(
            repo="o/r",
            sha="a" * 40,
            all_workflows=True,
            fetcher=lambda url, **_k: (
                {
                    "workflow_runs": [
                        {
                            "id": 7,
                            "name": "wf",
                            "head_sha": "a" * 40,
                            "status": "in_progress",
                            "conclusion": None,
                        }
                    ]
                }
                if "actions/runs?" in url
                else {"jobs": []}
            ),
        )
        self.assertEqual(rep_all["exit_code"], check_github_ci.EXIT_PENDING)
        # Cover log_fetcher returning empty text (tail falsy) and format_status_report empty warning message.
        j_empty, _ = github_ci_report._summarize_run_jobs(
            {"id": 1, "status": "completed"},
            repo="o/r",
            http_timeout=1.0,
            token="t",
            fetcher=lambda *_a, **_k: {
                "jobs": [
                    {
                        "id": 9,
                        "name": "j",
                        "status": "completed",
                        "conclusion": "failure",
                        "steps": [],
                    }
                ]
            },
            annotations_fetcher=lambda *_a, **_k: [],
            log_fetcher=lambda *_a, **_k: "",
            include_logs=True,
        )
        self.assertNotIn("log_tail", j_empty[0])
        self.assertIn(
            "j1",
            github_ci_report.format_status_report(
                {
                    "repo": "o/r",
                    "sha": "a",
                    "state": "success",
                    "exit_code": 0,
                    "runs": [
                        {
                            "id": 1,
                            "name": "wf",
                            "status": "completed",
                            "conclusion": "success",
                            "wall_clock_sec": 1.0,
                            "html_url": "u",
                            "jobs": [
                                {
                                    "name": "j1",
                                    "status": "completed",
                                    "conclusion": "success",
                                    "duration_sec": 1.0,
                                    "annotations": [
                                        {
                                            "path": "a.py",
                                            "start_line": 3,
                                            "message": "m",
                                        },
                                        {"path": "b.py", "message": "m2"},
                                    ],
                                    "warnings": [
                                        {"message": "dup warn"},
                                        {"message": "dup warn"},
                                        {"message": ""},
                                    ],
                                },
                                {
                                    "name": "j2",
                                    "status": "completed",
                                    "conclusion": "success",
                                    "duration_sec": 1.0,
                                    "warnings": [{"message": "dup warn"}],
                                },
                            ],
                        }
                    ],
                }
            ),
        )
        self.assertEqual(
            github_ci_report._extract_warning_annotations(
                [{"annotation_level": "warning", "message": ""}]
            ),
            [],
        )

    def test_failed_run_skips_green_job_warning_annotations(self):
        sha_full = "9" * 40
        runs_url = f"https://api.github.com/repos/o/r/actions/runs?head_sha={sha_full}&per_page=20"
        jobs_url = "https://api.github.com/repos/o/r/actions/runs/999/jobs"
        fetched_ann_urls: list[str] = []

        def _fake_json(url: str, *, timeout: float = 15.0, token: str | None = None):
            del timeout, token
            if url == runs_url:
                return {
                    "workflow_runs": [
                        {
                            "id": 999,
                            "run_number": 99,
                            "name": "Pre-Submit Checks",
                            "head_sha": sha_full,
                            "status": "completed",
                            "conclusion": "failure",
                            "html_url": "https://github.com/o/r/actions/runs/999",
                            "jobs_url": jobs_url,
                        }
                    ]
                }
            if url == jobs_url:
                return {
                    "jobs": [
                        {
                            "id": 1001,
                            "name": "unit-tests (1)",
                            "status": "completed",
                            "conclusion": "success",
                            "steps": [],
                        },
                        {
                            "id": 1002,
                            "name": "coverage",
                            "status": "completed",
                            "conclusion": "failure",
                            "steps": [
                                {"name": "Coverage ratchet", "conclusion": "failure"}
                            ],
                        },
                    ]
                }
            raise AssertionError(f"Unexpected URL: {url}")

        def _fake_anns(url: str, *, timeout: float = 15.0, token: str | None = None):
            del timeout, token
            fetched_ann_urls.append(url)
            return [
                {
                    "path": "tools/research/logit_sandbox_opt.py",
                    "start_line": 484,
                    "title": "Coverage ratchet",
                    "message": "missed branches [484:483]",
                }
            ]

        rep = check_github_ci.inspect_ci_status(
            repo="o/r",
            sha=sha_full,
            fetcher=_fake_json,
            annotations_fetcher=_fake_anns,
        )
        self.assertEqual(rep["exit_code"], check_github_ci.EXIT_FAILURE)
        self.assertEqual(
            fetched_ann_urls,
            [
                "https://api.github.com/repos/o/r/check-runs/1002/annotations?per_page=30"
            ],
        )


if __name__ == "__main__":
    unittest.main()
