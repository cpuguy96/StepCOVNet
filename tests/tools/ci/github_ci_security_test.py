from __future__ import annotations

import contextlib
import io
import json
import unittest
import urllib.error
from unittest import mock

from tools.ci import check_github_ci, github_ci_http, github_ci_security


class GithubCiSecurityTest(unittest.TestCase):
    def test_inspect_and_format_zero_open_and_sparse_alerts(self) -> None:
        seen_tokens: list[str | None] = []

        def _fake_empty(
            url: str, *, timeout: float = 15.0, token: str | None = None
        ) -> list[dict[str, object]]:
            del url, timeout
            seen_tokens.append(token)
            return []

        empty = github_ci_security.inspect_security_alerts(
            "o/r", token="tok-1", list_fetcher=_fake_empty
        )
        self.assertEqual(empty["total_open"], 0)
        self.assertEqual(seen_tokens, ["tok-1", "tok-1"])
        self.assertIn(
            "open_alerts=0 (dependabot=0, code_scanning=0)",
            github_ci_security.format_security_report(empty),
        )

        def _fake_open(
            url: str, *, timeout: float = 15.0, token: str | None = None
        ) -> list[dict[str, object]]:
            del timeout, token
            if "dependabot" in url:
                return [
                    {
                        "number": 25,
                        "dependency": {
                            "package": {"name": "domutils"},
                            "manifest_path": "web/package-lock.json",
                        },
                        "security_advisory": {"severity": "high"},
                    },
                    {
                        "number": 26,
                        "dependency": {"package": {"name": "css-what"}},
                        "security_advisory": {"severity": "medium"},
                    },
                ]
            return [
                {
                    "number": 7,
                    "rule": {
                        "id": "actions/untrusted-checkout/high",
                        "security_severity_level": "high",
                    },
                    "most_recent_instance": {
                        "location": {
                            "path": ".github/workflows/release-desktop.yml",
                            "start_line": 217,
                        }
                    },
                },
                {
                    "number": 8,
                    "rule": {"id": "actions/foo", "severity": "warning"},
                    "most_recent_instance": {
                        "location": {"path": ".github/workflows/ci.yml"}
                    },
                },
                {
                    "number": 9,
                    "rule": {"id": "actions/bar", "severity": "error"},
                    "most_recent_instance": {"location": {"start_line": 10}},
                },
            ]

        opened = github_ci_security.inspect_security_alerts(
            "o/r", list_fetcher=_fake_open
        )
        self.assertEqual(opened["total_open"], 5)
        formatted = github_ci_security.format_security_report(opened)
        self.assertIn("open_alerts=5 (dependabot=2, code_scanning=3)", formatted)
        self.assertIn(
            "[dependabot #25] (high) domutils in web/package-lock.json", formatted
        )
        self.assertIn("[dependabot #26] (medium) css-what\n", formatted)
        self.assertIn(
            "[code-scanning #7] (high) actions/untrusted-checkout/high at .github/workflows/release-desktop.yml:217",
            formatted,
        )
        self.assertIn(
            "[code-scanning #8] (warning) actions/foo at .github/workflows/ci.yml",
            formatted,
        )
        self.assertIn("[code-scanning #9] (error) actions/bar", formatted)
        self.assertNotIn("at :10", formatted)

    def test_inspect_security_alerts_defaults_to_http_fetcher(self) -> None:
        with mock.patch.object(
            github_ci_http, "fetch_github_annotations", return_value=[], autospec=True
        ) as patched:
            res = github_ci_security.inspect_security_alerts(
                "o/r", http_timeout=7.5, token="t"
            )
        self.assertEqual(res["total_open"], 0)
        self.assertEqual(patched.call_count, 2)
        for call in patched.call_args_list:
            self.assertEqual(call.kwargs["token"], "t")

    def test_check_github_ci_security_alerts_states_json_pending_and_error(
        self,
    ) -> None:
        def _run_fetcher(status: str, conclusion: str | None):
            def _fetch(url: str, *, timeout: float = 15.0, token: str | None = None):
                del timeout, token
                if "/actions/runs" in url and "/jobs" not in url:
                    return {
                        "workflow_runs": [
                            {
                                "id": 10,
                                "name": "Pre-Submit Checks",
                                "head_sha": "abc1234",
                                "status": status,
                                "conclusion": conclusion,
                                "html_url": "https://example.invalid/10",
                            }
                        ]
                    }
                return {
                    "jobs": [
                        {
                            "id": 100,
                            "name": "static-checks",
                            "status": status,
                            "conclusion": conclusion,
                            "steps": [],
                        }
                    ]
                }

            return _fetch

        def _list_fetcher_open(
            url: str, *, timeout: float = 15.0, token: str | None = None
        ):
            del timeout, token
            if "dependabot" in url:
                return [
                    {
                        "number": 18,
                        "dependency": {
                            "package": {"name": "css-what"},
                            "manifest_path": "web/package-lock.json",
                        },
                        "security_advisory": {"severity": "medium"},
                    }
                ]
            return []

        def _list_fetcher_clean(
            url: str, *, timeout: float = 15.0, token: str | None = None
        ):
            del url, timeout, token
            return []

        # Fails with state="failure" and [CI PARITY GAP] when open security alerts remain.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc_open = check_github_ci.run_check(
                ["--repo", "o/r", "--sha", "abc1234", "--security-alerts"],
                fetcher=_run_fetcher("completed", "success"),
                annotations_fetcher=_list_fetcher_open,
            )
        self.assertEqual(rc_open, check_github_ci.EXIT_FAILURE)
        self.assertIn("state=failure", out.getvalue())
        self.assertIn("[CI PARITY GAP]", out.getvalue())
        self.assertIn("[github security] open_alerts=1", out.getvalue())

        # JSON contract also reports state="failure" and exit_code=1 when alerts are open.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc_open_json = check_github_ci.run_check(
                ["--repo", "o/r", "--sha", "abc1234", "--security-alerts", "--json"],
                fetcher=_run_fetcher("completed", "success"),
                annotations_fetcher=_list_fetcher_open,
            )
        self.assertEqual(rc_open_json, check_github_ci.EXIT_FAILURE)
        open_payload = json.loads(out.getvalue())
        self.assertEqual(open_payload["state"], "failure")
        self.assertEqual(open_payload["exit_code"], 1)
        self.assertEqual(open_payload["security_alerts"]["total_open"], 1)

        # Passes cleanly with --json when 0 open alerts.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc_clean = check_github_ci.run_check(
                ["--repo", "o/r", "--sha", "abc1234", "--security-alerts", "--json"],
                fetcher=_run_fetcher("completed", "success"),
                annotations_fetcher=_list_fetcher_clean,
            )
        self.assertEqual(rc_clean, check_github_ci.EXIT_SUCCESS)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["state"], "success")
        self.assertEqual(payload["security_alerts"]["total_open"], 0)

        # Skips security query while CI is still pending (exit 2).
        called_security = False

        def _list_fetcher_guard(
            url: str, *, timeout: float = 15.0, token: str | None = None
        ):
            nonlocal called_security
            del timeout, token
            if "dependabot" in url or "code-scanning" in url:
                called_security = True
            return []

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc_pending = check_github_ci.run_check(
                ["--repo", "o/r", "--sha", "abc1234", "--security-alerts"],
                fetcher=_run_fetcher("in_progress", None),
                annotations_fetcher=_list_fetcher_guard,
            )
        self.assertEqual(rc_pending, check_github_ci.EXIT_PENDING)
        self.assertFalse(called_security)

        # Returns EXIT_ERROR when security API query fails.
        def _list_fetcher_err(
            url: str, *, timeout: float = 15.0, token: str | None = None
        ):
            del timeout, token
            if "dependabot" in url:
                raise urllib.error.URLError("network down")
            return []

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc_err = check_github_ci.run_check(
                ["--repo", "o/r", "--sha", "abc1234", "--security-alerts"],
                fetcher=_run_fetcher("completed", "success"),
                annotations_fetcher=_list_fetcher_err,
            )
        self.assertEqual(rc_err, check_github_ci.EXIT_ERROR)
        self.assertIn("[github security] error:", err.getvalue())

        # Still prints security report when CI already failed with 0 security alerts.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc_fail = check_github_ci.run_check(
                ["--repo", "o/r", "--sha", "abc1234", "--security-alerts"],
                fetcher=_run_fetcher("completed", "failure"),
                annotations_fetcher=_list_fetcher_clean,
            )
        self.assertEqual(rc_fail, check_github_ci.EXIT_FAILURE)
        self.assertIn("[github security] open_alerts=0", out.getvalue())


if __name__ == "__main__":
    unittest.main()
