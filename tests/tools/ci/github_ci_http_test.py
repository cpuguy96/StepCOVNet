import io
import os
import subprocess
import unittest
import urllib.request
from unittest import mock

from tools.ci import github_ci_http


class _FakeResp:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> object:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class GitHubCiHttpTest(unittest.TestCase):
    def setUp(self) -> None:
        github_ci_http.clear_cached_github_token()

    def tearDown(self) -> None:
        github_ci_http.clear_cached_github_token()

    def _clean_env(self, **extra: str) -> dict[str, str]:
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("GITHUB_TOKEN", "GH_TOKEN", "STEPCOVNET_NO_GIT_CREDENTIAL")
        }
        env.update(extra)
        return env

    def test_precedence_and_cached_git_credential_fill(self) -> None:
        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            self.assertEqual(
                github_ci_http.resolve_github_token(" explicit-tok "),
                "explicit-tok",
            )
            with mock.patch.dict(
                os.environ, self._clean_env(GITHUB_TOKEN="env-tok"), clear=True
            ):
                self.assertEqual(github_ci_http.resolve_github_token(), "env-tok")
                self.assertEqual(github_ci_http.resolve_github_token("   "), "env-tok")
            with mock.patch.dict(
                os.environ,
                self._clean_env(GITHUB_TOKEN="   ", GH_TOKEN="gh-tok"),
                clear=True,
            ):
                self.assertEqual(github_ci_http.resolve_github_token(), "gh-tok")
            with mock.patch.dict(
                os.environ,
                self._clean_env(STEPCOVNET_NO_GIT_CREDENTIAL="1"),
                clear=True,
            ):
                self.assertEqual(github_ci_http.resolve_github_token(), "")

            fake_proc = subprocess.CompletedProcess(
                ["git", "credential", "fill"],
                0,
                stdout="protocol=https\nhost=github.com\nusername=u\npassword=cred-tok\n",
                stderr="",
            )
            with mock.patch.object(
                github_ci_http.subprocess,
                "run",
                return_value=fake_proc,
                autospec=True,
            ) as mock_run:
                self.assertEqual(github_ci_http.resolve_github_token(), "cred-tok")
                self.assertEqual(github_ci_http.resolve_github_token(), "cred-tok")
                self.assertEqual(mock_run.call_count, 1)
                self.assertEqual(
                    mock_run.call_args.kwargs["env"]["GIT_TERMINAL_PROMPT"], "0"
                )
                self.assertEqual(
                    mock_run.call_args.kwargs["env"]["GCM_INTERACTIVE"], "never"
                )

    def test_git_credential_fill_failure_modes_degrade_to_empty(self) -> None:
        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            with mock.patch.object(
                github_ci_http.subprocess,
                "run",
                side_effect=OSError("no git"),
                autospec=True,
            ):
                self.assertEqual(github_ci_http.resolve_github_token(), "")

            github_ci_http.clear_cached_github_token()
            with mock.patch.object(
                github_ci_http.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(["git"], 10.0),
                autospec=True,
            ):
                self.assertEqual(github_ci_http.resolve_github_token(), "")

            github_ci_http.clear_cached_github_token()
            with mock.patch.object(
                github_ci_http.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 1, stdout="", stderr=""),
                autospec=True,
            ):
                self.assertEqual(github_ci_http.resolve_github_token(), "")

            github_ci_http.clear_cached_github_token()
            with mock.patch.object(
                github_ci_http.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 0, stdout="protocol=https\nhost=github.com\n", stderr=""
                ),
                autospec=True,
            ):
                self.assertEqual(github_ci_http.resolve_github_token(), "")

    def test_cross_host_and_scheme_downgrade_strip_authorization_header(self) -> None:
        handler = github_ci_http.CrossHostAuthStripRedirectHandler()
        req = urllib.request.Request(
            "https://api.github.com/repos/o/r/actions/jobs/1/logs",
            headers={"Authorization": "Bearer secret-tok", "Accept": "text/plain"},
            method="GET",
        )
        same_host = handler.redirect_request(
            req,
            io.BytesIO(b""),
            302,
            "Found",
            {},
            "https://API.GITHUB.COM/repos/o/r/actions/jobs/1/logs-v2",
        )
        self.assertIsNotNone(same_host)
        assert same_host is not None
        self.assertEqual(same_host.get_header("Authorization"), "Bearer secret-tok")

        for unsafe_url in (
            "https://pipelines.actions.githubusercontent.com/logs?sig=abc",
            "http://api.github.com/repos/o/r/actions/jobs/1/logs",
            "https://api.github.com:8443/repos/o/r/actions/jobs/1/logs",
        ):
            with self.subTest(unsafe_url=unsafe_url):
                redirected = handler.redirect_request(
                    req, io.BytesIO(b""), 302, "Found", {}, unsafe_url
                )
                self.assertIsNotNone(redirected)
                assert redirected is not None
                self.assertIsNone(redirected.get_header("Authorization"))

    def test_fetchers_decode_valid_and_reject_wrong_json_types(self) -> None:
        with mock.patch.dict(
            os.environ, self._clean_env(STEPCOVNET_NO_GIT_CREDENTIAL="1"), clear=True
        ):
            with mock.patch.object(
                urllib.request.OpenerDirector,
                "open",
                return_value=_FakeResp(b'{"ok": true}'),
                autospec=True,
            ) as mock_open:
                self.assertEqual(
                    github_ci_http.fetch_github_json(
                        "https://api.github.com/x", token="tok"
                    ),
                    {"ok": True},
                )
                sent_req = mock_open.call_args.args[1]
                self.assertEqual(sent_req.get_header("Authorization"), "Bearer tok")
            with (
                mock.patch.object(
                    urllib.request.OpenerDirector,
                    "open",
                    return_value=_FakeResp(b"[]"),
                    autospec=True,
                ) as mock_open,
                self.assertRaises(ValueError),
            ):
                github_ci_http.fetch_github_json("https://api.github.com/x")
            self.assertIsNone(mock_open.call_args.args[1].get_header("Authorization"))
            with mock.patch.object(
                urllib.request.OpenerDirector,
                "open",
                return_value=_FakeResp(b'[{"a": 1}, "skip"]'),
                autospec=True,
            ):
                self.assertEqual(
                    github_ci_http.fetch_github_annotations("https://api.github.com/x"),
                    [{"a": 1}],
                )
            with (
                mock.patch.object(
                    urllib.request.OpenerDirector,
                    "open",
                    return_value=_FakeResp(b"{}"),
                    autospec=True,
                ),
                self.assertRaises(ValueError),
            ):
                github_ci_http.fetch_github_annotations("https://api.github.com/x")
            with mock.patch.object(
                urllib.request.OpenerDirector,
                "open",
                return_value=_FakeResp(b"line1\nline2"),
                autospec=True,
            ):
                self.assertEqual(
                    github_ci_http.fetch_github_text("https://api.github.com/x"),
                    "line1\nline2",
                )


if __name__ == "__main__":
    unittest.main()
