from __future__ import annotations

import collections.abc
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
import urllib.request
import zipfile
from unittest import mock

from tools.release import license_compliance, ms_store_publish


def _make_valid_msix(path: pathlib.Path) -> pathlib.Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("AppxManifest.xml", "<Package/>")
        zf.writestr("AppxBlockMap.xml", "<BlockMap/>")
        zf.writestr("StepCOVNet.exe", b"MZtest")
        zf.writestr("Assets/StoreLogo.scale-100.png", b"png")
        zf.writestr("Assets/Square44x44Logo.scale-100.png", b"png")
        zf.writestr("Assets/Square150x150Logo.scale-100.png", b"png")
        zf.writestr("app/bundle_manifest.json", '{"version":"2.1.1"}')
        for lic_name in license_compliance.BUNDLED_LICENSE_FILES:
            zf.writestr(lic_name, f"{lic_name}\n")
    return path


class _FakeHttpResponse:
    def __init__(self, body: bytes | str, status: int = 200) -> None:
        self._body = body.encode("utf-8") if isinstance(body, str) else body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False


class MsStorePublishTest(unittest.TestCase):
    def test_facade_delegates_urlopen_and_sleep_monkeypatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            msix = _make_valid_msix(
                pathlib.Path(tmp) / "StepCOVNet-2.1.1-windows-x64.msix"
            )
            with mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                return_value=_FakeHttpResponse(json.dumps({"access_token": "tok"})),
                autospec=True,
            ) as m_tok:
                tok = ms_store_publish.acquire_entra_token(
                    tenant_id="11111111-2222-3333-4444-555555555555",
                    client_id="cid",
                    client_secret="sec",
                )
            m_tok.assert_called_once()
            self.assertEqual(tok, "tok")

            with mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                return_value=_FakeHttpResponse(b"", status=201),
                autospec=True,
            ) as m_up:
                size = ms_store_publish.upload_msix_bundle_zip(
                    "https://store.blob.core.windows.net/sas?sig=1", msix
                )
            m_up.assert_called_once()
            self.assertGreater(size, 0)

            poll_responses = [
                _FakeHttpResponse(json.dumps({"status": "CommitStarted"})),
                _FakeHttpResponse(json.dumps({"status": "PreProcessing"})),
            ]
            with (
                mock.patch.object(
                    ms_store_publish.urllib.request,
                    "urlopen",
                    side_effect=poll_responses,
                    autospec=True,
                ),
                mock.patch.object(
                    ms_store_publish.time, "sleep", autospec=True
                ) as m_sleep,
            ):
                status = ms_store_publish.poll_submission_status(
                    product_id="9PM43QZT7GFH",
                    submission_id="sub1",
                    access_token="tok",
                    poll_interval_sec=0.0,
                )
            self.assertEqual(status, "PreProcessing")
            m_sleep.assert_called_once_with(0.0)

    def test_publish_end_to_end_pending_handling_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            msix = _make_valid_msix(tmp_p / "StepCOVNet-2.1.1-windows-x64.msix")
            notes_file = tmp_p / "notes.md"
            notes_file.write_text("Updated UI and sync controls", encoding="utf-8")

            calls: list[tuple[str, str]] = []

            def _fake_urlopen(
                req: urllib.request.Request, **_kw: object
            ) -> _FakeHttpResponse:
                method = req.get_method()
                url = req.full_url
                calls.append((method, url))
                if url.endswith("/oauth2/token"):
                    return _FakeHttpResponse(json.dumps({"access_token": "tok"}))
                if url.endswith("/applications/9PM43QZT7GFH") and method == "GET":
                    return _FakeHttpResponse(
                        json.dumps(
                            {
                                "lastPublishedApplicationSubmission": {"id": "pub-sub"},
                                "pendingApplicationSubmission": {"id": "old-sub"},
                            }
                        )
                    )
                if url.endswith("/submissions/old-sub") and method == "GET":
                    return _FakeHttpResponse(json.dumps({"status": "PendingCommit"}))
                if url.endswith("/submissions/old-sub") and method == "DELETE":
                    return _FakeHttpResponse("")
                if url.endswith("/submissions") and method == "POST":
                    return _FakeHttpResponse(
                        json.dumps(
                            {
                                "id": "new-sub",
                                "fileUploadUrl": (
                                    "https://blob.core.windows.net/up?sig=1"
                                ),
                                "applicationPackages": [
                                    {"fileName": "old.msix", "fileStatus": "Uploaded"}
                                ],
                                "listings": {"en-us": {"baseListing": {}}},
                            }
                        )
                    )
                if url.endswith("/submissions/new-sub") and method == "PUT":
                    return _FakeHttpResponse(json.dumps({"id": "new-sub"}))
                if (
                    urllib.parse.urlsplit(url).hostname == "blob.core.windows.net"
                    and method == "PUT"
                ):
                    return _FakeHttpResponse(b"", status=201)
                if url.endswith("/submissions/new-sub/commit") and method == "POST":
                    return _FakeHttpResponse(json.dumps({"status": "CommitStarted"}))
                if url.endswith("/submissions/new-sub/status") and method == "GET":
                    return _FakeHttpResponse(json.dumps({"status": "PreProcessing"}))
                raise AssertionError(f"Unexpected call: {method} {url}")

            with mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                side_effect=_fake_urlopen,
                autospec=True,
            ):
                res = ms_store_publish.publish_msix_to_store(
                    msix_path=msix,
                    tenant_id="11111111-2222-3333-4444-555555555555",
                    client_id="cid",
                    client_secret="sec",
                    release_notes="Fresh build",
                    poll_interval_sec=0.0,
                )
            self.assertEqual(res.submission_id, "new-sub")
            self.assertEqual(res.status, "PreProcessing")
            self.assertEqual(res.replaced_pending_id, "old-sub")
            self.assertTrue(
                any(m == "DELETE" and u.endswith("/old-sub") for m, u in calls)
            )

            def _unpublished_app(
                req: urllib.request.Request, **_kw: object
            ) -> _FakeHttpResponse:
                if req.full_url.endswith("/oauth2/token"):
                    return _FakeHttpResponse(json.dumps({"access_token": "tok"}))
                return _FakeHttpResponse(
                    json.dumps({"pendingApplicationSubmission": {"id": "draft-1"}})
                )

            with (
                mock.patch.object(
                    ms_store_publish.urllib.request,
                    "urlopen",
                    side_effect=_unpublished_app,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "no published submission yet"),
            ):
                ms_store_publish.publish_msix_to_store(
                    msix_path=msix,
                    tenant_id="11111111-2222-3333-4444-555555555555",
                    client_id="cid",
                    client_secret="sec",
                )

            def _active_pending(
                req: urllib.request.Request, **_kw: object
            ) -> _FakeHttpResponse:
                if req.full_url.endswith("/oauth2/token"):
                    return _FakeHttpResponse(json.dumps({"access_token": "tok"}))
                if req.full_url.endswith("/applications/9PM43QZT7GFH"):
                    return _FakeHttpResponse(
                        json.dumps(
                            {
                                "lastPublishedApplicationSubmission": {"id": "pub-sub"},
                                "pendingApplicationSubmission": {"id": "cert-sub"},
                            }
                        )
                    )
                return _FakeHttpResponse(json.dumps({"status": "Certification"}))

            with (
                mock.patch.object(
                    ms_store_publish.urllib.request,
                    "urlopen",
                    side_effect=_active_pending,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "Certification"),
            ):
                ms_store_publish.publish_msix_to_store(
                    msix_path=msix,
                    tenant_id="11111111-2222-3333-4444-555555555555",
                    client_id="cid",
                    client_secret="sec",
                )

            def _missing_upload_url(
                req: urllib.request.Request, **_kw: object
            ) -> _FakeHttpResponse:
                if req.full_url.endswith("/oauth2/token"):
                    return _FakeHttpResponse(json.dumps({"access_token": "tok"}))
                if req.full_url.endswith("/applications/9PM43QZT7GFH"):
                    return _FakeHttpResponse(
                        json.dumps(
                            {"lastPublishedApplicationSubmission": {"id": "pub-sub"}}
                        )
                    )
                return _FakeHttpResponse(json.dumps({"id": "new-sub"}))

            with (
                mock.patch.object(
                    ms_store_publish.urllib.request,
                    "urlopen",
                    side_effect=_missing_upload_url,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "fileUploadUrl"),
            ):
                ms_store_publish.publish_msix_to_store(
                    msix_path=msix,
                    tenant_id="11111111-2222-3333-4444-555555555555",
                    client_id="cid",
                    client_secret="sec",
                )

            def _commit_failed_immediately(
                req: urllib.request.Request, **_kw: object
            ) -> _FakeHttpResponse:
                if req.full_url.endswith("/submissions/new-sub/commit"):
                    return _FakeHttpResponse(
                        json.dumps(
                            {
                                "status": "CommitFailed",
                                "statusDetails": {"errors": ["bad manifest"]},
                            }
                        )
                    )
                return _fake_urlopen(req)

            with (
                mock.patch.object(
                    ms_store_publish.urllib.request,
                    "urlopen",
                    side_effect=_commit_failed_immediately,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "CommitFailed \\(bad manifest\\)"),
            ):
                ms_store_publish.publish_msix_to_store(
                    msix_path=msix,
                    tenant_id="11111111-2222-3333-4444-555555555555",
                    client_id="cid",
                    client_secret="sec",
                    wait_for_commit=False,
                )

            for bad_commit_body, expected_re in (
                ({"status": None}, "unexpected status 'Unknown'"),
                ({"status": "PendingCommit"}, "unexpected status 'PendingCommit'"),
            ):

                def _bad_commit(
                    req: urllib.request.Request,
                    _body: collections.abc.Mapping[str, object] = bad_commit_body,
                    **_kw: object,
                ) -> _FakeHttpResponse:
                    if req.full_url.endswith("/submissions/new-sub/commit"):
                        return _FakeHttpResponse(json.dumps(_body))
                    return _fake_urlopen(req)

                with (
                    mock.patch.object(
                        ms_store_publish.urllib.request,
                        "urlopen",
                        side_effect=_bad_commit,
                        autospec=True,
                    ),
                    self.assertRaisesRegex(RuntimeError, expected_re),
                ):
                    ms_store_publish.publish_msix_to_store(
                        msix_path=msix,
                        tenant_id="11111111-2222-3333-4444-555555555555",
                        client_id="cid",
                        client_secret="sec",
                        wait_for_commit=False,
                    )

            def _empty_commit_body(
                req: urllib.request.Request, **_kw: object
            ) -> _FakeHttpResponse:
                if req.full_url.endswith("/submissions/new-sub/commit"):
                    return _FakeHttpResponse("")
                return _fake_urlopen(req)

            with mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                side_effect=_empty_commit_body,
                autospec=True,
            ):
                empty_res = ms_store_publish.publish_msix_to_store(
                    msix_path=msix,
                    tenant_id="11111111-2222-3333-4444-555555555555",
                    client_id="cid",
                    client_secret="sec",
                    wait_for_commit=False,
                )
            self.assertEqual(empty_res.status, "CommitStarted")

            stdout = io.StringIO()
            with mock.patch("sys.stdout", stdout):
                rc_dry = ms_store_publish.main(
                    [
                        "--msix",
                        str(msix),
                        "--release-notes-file",
                        str(notes_file),
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc_dry, 0)
            self.assertIn("Dry-run OK", stdout.getvalue())

            with (
                mock.patch.dict(
                    ms_store_publish.os.environ,
                    {
                        ms_store_publish.TENANT_ID_ENV_VAR: "",
                        ms_store_publish.CLIENT_ID_ENV_VAR: "",
                        ms_store_publish.CLIENT_SECRET_ENV_VAR: "",
                    },
                    clear=False,
                ),
                self.assertRaises(SystemExit),
            ):
                ms_store_publish.main(["--msix", str(msix)])

            stdout_live = io.StringIO()
            with (
                mock.patch.dict(
                    ms_store_publish.os.environ,
                    {
                        ms_store_publish.TENANT_ID_ENV_VAR: (
                            "11111111-2222-3333-4444-555555555555"
                        ),
                        ms_store_publish.CLIENT_ID_ENV_VAR: "cid",
                        ms_store_publish.CLIENT_SECRET_ENV_VAR: "sec",
                    },
                    clear=False,
                ),
                mock.patch.object(
                    ms_store_publish.urllib.request,
                    "urlopen",
                    side_effect=_fake_urlopen,
                    autospec=True,
                ),
                mock.patch("sys.stdout", stdout_live),
            ):
                rc_live = ms_store_publish.main(
                    ["--msix", str(msix), "--version", "2.1.1", "--no-wait"]
                )
            self.assertEqual(rc_live, 0)
            self.assertIn(
                "Submitted StepCOVNet-2.1.1-windows-x64.msix", stdout_live.getvalue()
            )

            proc = subprocess.run(
                [sys.executable, "-m", "tools.release.ms_store_publish", "--help"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("--dry-run", proc.stdout)

            no_pil_proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys; sys.modules['PIL'] = None; "
                        "from tools.release import ms_store_publish, "
                        "windows_msix_manifest; "
                        "assert windows_msix_manifest.normalize_msix_version('2.1.1') "
                        "== '2.1.1.0'; "
                        "raise SystemExit(ms_store_publish.main("
                        "['--msix', sys.argv[1], '--dry-run']))"
                    ),
                    str(msix),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(no_pil_proc.returncode, 0, no_pil_proc.stderr)
            self.assertIn("Dry-run OK", no_pil_proc.stdout)

    def test_release_workflow_publish_store_handles_transitive_skipped_ancestors(
        self,
    ) -> None:
        wf = (
            pathlib.Path(__file__).resolve().parents[3]
            / ".github"
            / "workflows"
            / "release-desktop.yml"
        ).read_text(encoding="utf-8")
        section = wf.split("  publish-microsoft-store:\n", 1)[1].split(
            "    runs-on:", 1
        )[0]
        for required in (
            "always()",
            "!cancelled()",
            "needs.plan.result == 'success'",
            "needs.build-windows-msix.result == 'success'",
            "needs.publish-release.result == 'success'",
        ):
            self.assertIn(required, section)


if __name__ == "__main__":
    unittest.main()
