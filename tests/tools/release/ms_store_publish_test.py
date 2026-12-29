from __future__ import annotations

import email.message
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import traceback
import unittest
import urllib.error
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
    def test_token_acquisition_and_http_error_scrubbing(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            ms_store_publish.acquire_entra_token(
                tenant_id="11111111-2222-3333-4444-555555555555",
                client_id="",
                client_secret="s3cr3t",
            )
        with self.assertRaisesRegex(ValueError, "https://"):
            ms_store_publish.acquire_entra_token(
                tenant_id="11111111-2222-3333-4444-555555555555",
                client_id="cid",
                client_secret="s3cr3t",
                token_host="http://insecure.example.com",
            )

        token_reqs: list[urllib.request.Request] = []

        def _capture_token_req(
            req: urllib.request.Request, **_kw: object
        ) -> _FakeHttpResponse:
            token_reqs.append(req)
            return _FakeHttpResponse(json.dumps({"access_token": "tok123"}))

        with mock.patch.object(
            ms_store_publish.urllib.request,
            "urlopen",
            side_effect=_capture_token_req,
            autospec=True,
        ):
            tok = ms_store_publish.acquire_entra_token(
                tenant_id="11111111-2222-3333-4444-555555555555",
                client_id="cid",
                client_secret="super+secret",
            )
            self.assertEqual(tok, "tok123")
        self.assertEqual(len(token_reqs), 1)
        self.assertEqual(
            token_reqs[0].full_url,
            "https://login.microsoftonline.com/11111111-2222-3333-4444-555555555555/oauth2/token",
        )
        assert isinstance(token_reqs[0].data, bytes)
        form = urllib.parse.parse_qs(token_reqs[0].data.decode("utf-8"))
        self.assertEqual(form["grant_type"], ["client_credentials"])
        self.assertEqual(form["client_id"], ["cid"])
        self.assertEqual(form["client_secret"], ["super+secret"])
        self.assertEqual(form["resource"], ["https://manage.devcenter.microsoft.com"])

        with (
            mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                return_value=_FakeHttpResponse(json.dumps({})),
                autospec=True,
            ),
            self.assertRaisesRegex(RuntimeError, "access_token"),
        ):
            ms_store_publish.acquire_entra_token(
                tenant_id="11111111-2222-3333-4444-555555555555",
                client_id="cid",
                client_secret="s3cr3t",
            )

        # HTTP error scrubs secret from error message.
        http_err = urllib.error.HTTPError(
            url="https://login.microsoftonline.com/t/oauth2/token",
            code=401,
            msg="Unauthorized",
            hdrs=email.message.Message(),
            fp=io.BytesIO(b"bad secret super-secret-value"),
        )
        with (
            mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                side_effect=http_err,
                autospec=True,
            ),
            self.assertRaises(RuntimeError) as ctx,
        ):
            ms_store_publish.acquire_entra_token(
                tenant_id="11111111-2222-3333-4444-555555555555",
                client_id="cid",
                client_secret="super-secret-value",
            )
        self.assertNotIn("super-secret-value", str(ctx.exception))
        self.assertNotIn(
            "super-secret-value", "".join(traceback.format_exception(ctx.exception))
        )
        self.assertIn("***", str(ctx.exception))

        # URL error scrubs secret (including formatted traceback / __cause__); non-object JSON rejected.
        with (
            mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                side_effect=urllib.error.URLError("timeout super-secret-value"),
                autospec=True,
            ),
            self.assertRaises(RuntimeError) as url_ctx,
        ):
            ms_store_publish.acquire_entra_token(
                tenant_id="11111111-2222-3333-4444-555555555555",
                client_id="cid",
                client_secret="super-secret-value",
            )
        self.assertNotIn("super-secret-value", str(url_ctx.exception))
        self.assertNotIn(
            "super-secret-value",
            "".join(traceback.format_exception(url_ctx.exception)),
        )

        with (
            mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                return_value=_FakeHttpResponse("[1, 2, 3]"),
                autospec=True,
            ),
            self.assertRaisesRegex(RuntimeError, "Expected JSON object"),
        ):
            ms_store_publish.acquire_entra_token(
                tenant_id="11111111-2222-3333-4444-555555555555",
                client_id="cid",
                client_secret="s3cr3t",
            )

    def test_upload_msix_bundle_zip_and_error_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            msix = _make_valid_msix(
                pathlib.Path(tmp) / "StepCOVNet-2.1.1-windows-x64.msix"
            )
            captured: list[urllib.request.Request] = []

            def _fake_put(
                req: urllib.request.Request, **_kw: object
            ) -> _FakeHttpResponse:
                captured.append(req)
                return _FakeHttpResponse(b"", status=201)

            with mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                side_effect=_fake_put,
                autospec=True,
            ):
                size = ms_store_publish.upload_msix_bundle_zip(
                    "https://store.blob.core.windows.net/sas?sig=a+b%2Bc", msix
                )
            self.assertGreater(size, 0)
            self.assertEqual(len(captured), 1)
            req = captured[0]
            self.assertEqual(
                req.full_url,
                "https://store.blob.core.windows.net/sas?sig=a%2Bb%2Bc",
            )
            self.assertEqual(req.get_method(), "PUT")
            self.assertEqual(req.get_header("X-ms-blob-type"), "BlockBlob")
            self.assertIsNone(req.get_header("Authorization"))
            assert isinstance(req.data, bytes)
            with zipfile.ZipFile(io.BytesIO(req.data)) as zf:
                self.assertEqual(zf.namelist(), [msix.name])

            # Unexpected HTTP status, HTTPError, and URLError raise RuntimeError.
            with (
                mock.patch.object(
                    ms_store_publish.urllib.request,
                    "urlopen",
                    return_value=_FakeHttpResponse(b"", status=204),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "unexpected HTTP status 204"),
            ):
                ms_store_publish.upload_msix_bundle_zip(
                    "https://store.blob.core.windows.net/sas", msix
                )

            blob_err = urllib.error.HTTPError(
                url="https://store.blob.core.windows.net/sas?flag&sig=a+b%2Bc&se=2026",
                code=403,
                msg="Forbidden",
                hdrs=email.message.Message(),
                fp=io.BytesIO(b"SAS expired sig=a+b%2Bc raw a+b+c norm a%2Bb%2Bc"),
            )
            with (
                mock.patch.object(
                    ms_store_publish.urllib.request,
                    "urlopen",
                    side_effect=blob_err,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "HTTP 403") as blob_http_ctx,
            ):
                ms_store_publish.upload_msix_bundle_zip(
                    "https://store.blob.core.windows.net/sas?flag&sig=a+b%2Bc&se=2026",
                    msix,
                )
            blob_http_tb = "".join(traceback.format_exception(blob_http_ctx.exception))
            for leaked in ("a+b%2Bc", "a+b+c", "a%2Bb%2Bc"):
                self.assertNotIn(leaked, str(blob_http_ctx.exception))
                self.assertNotIn(leaked, blob_http_tb)

            with (
                mock.patch.object(
                    ms_store_publish.urllib.request,
                    "urlopen",
                    side_effect=urllib.error.URLError(
                        "reset sig=a+b%2Bc norm a%2Bb%2Bc"
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "network error") as blob_url_ctx,
            ):
                ms_store_publish.upload_msix_bundle_zip(
                    "https://store.blob.core.windows.net/sas?sig=a+b%2Bc", msix
                )
            blob_url_tb = "".join(traceback.format_exception(blob_url_ctx.exception))
            for leaked in ("a+b%2Bc", "a+b+c", "a%2Bb%2Bc"):
                self.assertNotIn(leaked, str(blob_url_ctx.exception))
                self.assertNotIn(leaked, blob_url_tb)

            # Upload URL without query string also fails cleanly without error.
            with (
                mock.patch.object(
                    ms_store_publish.urllib.request,
                    "urlopen",
                    side_effect=urllib.error.URLError("reset"),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "network error"),
            ):
                ms_store_publish.upload_msix_bundle_zip(
                    "https://store.blob.core.windows.net/sas", msix
                )

    def test_poll_submission_status_success_failure_unknown_and_timeout(self) -> None:
        responses = [
            _FakeHttpResponse(json.dumps({"status": "CommitStarted"})),
            _FakeHttpResponse(json.dumps({"status": "PreProcessing"})),
        ]
        with (
            mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                side_effect=responses,
                autospec=True,
            ),
            mock.patch.object(ms_store_publish.time, "sleep", autospec=True),
        ):
            final = ms_store_publish.poll_submission_status(
                product_id="9PM43QZT7GFH",
                submission_id="sub1",
                access_token="tok",
                poll_interval_sec=0.0,
            )
        self.assertEqual(final, "PreProcessing")

        # CommitFailed includes formatted statusDetails errors (dict and non-dict).
        fail_payload = {
            "status": "CommitFailed",
            "statusDetails": {
                "errors": [
                    {"code": "InvalidVersion", "details": "Version must increase"},
                    "extra detail",
                ]
            },
        }
        with (
            mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                return_value=_FakeHttpResponse(json.dumps(fail_payload)),
                autospec=True,
            ),
            self.assertRaisesRegex(
                RuntimeError, "InvalidVersion: Version must increase; extra detail"
            ),
        ):
            ms_store_publish.poll_submission_status(
                product_id="9PM43QZT7GFH", submission_id="sub1", access_token="tok"
            )

        # CommitFailed without statusDetails still raises cleanly.
        with (
            mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                return_value=_FakeHttpResponse(
                    json.dumps({"status": "PreProcessingFailed", "statusDetails": {}})
                ),
                autospec=True,
            ),
            self.assertRaisesRegex(RuntimeError, "PreProcessingFailed"),
        ):
            ms_store_publish.poll_submission_status(
                product_id="9PM43QZT7GFH", submission_id="sub1", access_token="tok"
            )
        with (
            mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                return_value=_FakeHttpResponse(json.dumps({"status": "CommitFailed"})),
                autospec=True,
            ),
            self.assertRaisesRegex(RuntimeError, "CommitFailed"),
        ):
            ms_store_publish.poll_submission_status(
                product_id="9PM43QZT7GFH", submission_id="sub1", access_token="tok"
            )

        # Official Partner Center statuses PendingPublication/Publishing succeed;
        # PublishFailed, Canceled, empty {}, and unexpected statuses fail loudly.
        for ok_status in ("PendingPublication", "Publishing"):
            with mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                return_value=_FakeHttpResponse(json.dumps({"status": ok_status})),
                autospec=True,
            ):
                self.assertEqual(
                    ms_store_publish.poll_submission_status(
                        product_id="9PM43QZT7GFH",
                        submission_id="sub1",
                        access_token="tok",
                    ),
                    ok_status,
                )

        for bad_payload, expected_re in (
            ({"status": "PublishFailed"}, "PublishFailed"),
            ({"status": "Canceled"}, "Canceled"),
            ({}, "unexpected status 'Unknown'"),
            (
                {"status": "CustomReview", "statusDetails": {"errors": ["oops"]}},
                "unexpected status 'CustomReview' \\(oops\\)",
            ),
        ):
            with (
                mock.patch.object(
                    ms_store_publish.urllib.request,
                    "urlopen",
                    return_value=_FakeHttpResponse(json.dumps(bad_payload)),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, expected_re),
            ):
                ms_store_publish.poll_submission_status(
                    product_id="9PM43QZT7GFH", submission_id="sub1", access_token="tok"
                )

        # Authenticated status HTTP error scrubs bearer access_token.
        tok_err = urllib.error.HTTPError(
            url="https://manage.devcenter.microsoft.com/v1.0/my/applications/9PM43QZT7GFH/submissions/sub1/status",
            code=500,
            msg="Server Error",
            hdrs=email.message.Message(),
            fp=io.BytesIO(b"leaked secret-jwt-token"),
        )
        with (
            mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                side_effect=tok_err,
                autospec=True,
            ),
            self.assertRaises(RuntimeError) as tok_ctx,
        ):
            ms_store_publish.poll_submission_status(
                product_id="9PM43QZT7GFH",
                submission_id="sub1",
                access_token="secret-jwt-token",
            )
        self.assertNotIn("secret-jwt-token", str(tok_ctx.exception))

        # Timeout when CommitStarted never finishes.
        with (
            mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                return_value=_FakeHttpResponse(json.dumps({"status": "CommitStarted"})),
                autospec=True,
            ),
            self.assertRaisesRegex(TimeoutError, "CommitStarted"),
        ):
            ms_store_publish.poll_submission_status(
                product_id="9PM43QZT7GFH",
                submission_id="sub1",
                access_token="tok",
                timeout_sec=0.0,
                poll_interval_sec=0.0,
            )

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
                                "fileUploadUrl": "https://blob.core.windows.net/up?sig=1",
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

            # Initial unpublished product fails safely before deleting any draft.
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

            # Active in-certification submission blocks overwrite cleanly.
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

            # Missing id/fileUploadUrl in POST /submissions response raises.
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

            # Immediate CommitFailed on POST /commit raises even with wait_for_commit=False.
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

            # Unexpected or null POST /commit status fails closed even with wait_for_commit=False;
            # empty {} body defaults to CommitStarted cleanly.
            for bad_commit_body, expected_re in (
                ({"status": None}, "unexpected status 'Unknown'"),
                ({"status": "PendingCommit"}, "unexpected status 'PendingCommit'"),
            ):

                def _bad_commit(
                    req: urllib.request.Request,
                    _body: dict[str, object] = bad_commit_body,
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

            # CLI --dry-run, missing env creds, --no-wait live path, and --help subprocess.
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
                        ms_store_publish.TENANT_ID_ENV_VAR: "11111111-2222-3333-4444-555555555555",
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

            # Verify stdlib-only execution (no Pillow installed, matching ubuntu-latest CI).
            no_pil_proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import sys; sys.modules['PIL'] = None; "
                        "from tools.release import ms_store_publish, windows_msix_manifest; "
                        "assert windows_msix_manifest.normalize_msix_version('2.1.1') == '2.1.1.0'; "
                        "raise SystemExit(ms_store_publish.main(['--msix', sys.argv[1], '--dry-run']))"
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
