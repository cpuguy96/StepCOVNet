from __future__ import annotations

import email.message
import io
import json
import pathlib
import tempfile
import traceback
import unittest
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from unittest import mock

from tools.release import license_compliance, ms_store_http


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


class MsStoreHttpTest(unittest.TestCase):
    def test_token_acquisition_and_http_error_scrubbing(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            ms_store_http.acquire_entra_token(
                tenant_id="11111111-2222-3333-4444-555555555555",
                client_id="",
                client_secret="s3cr3t",
            )
        with self.assertRaisesRegex(ValueError, "https://"):
            ms_store_http.acquire_entra_token(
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
            ms_store_http.urllib.request,
            "urlopen",
            side_effect=_capture_token_req,
            autospec=True,
        ) as m_open:
            tok = ms_store_http.acquire_entra_token(
                tenant_id="11111111-2222-3333-4444-555555555555",
                client_id="cid",
                client_secret="super+secret",
            )
        m_open.assert_called_once()
        self.assertEqual(tok, "tok123")
        self.assertEqual(
            token_reqs[0].full_url,
            "https://login.microsoftonline.com/"
            "11111111-2222-3333-4444-555555555555/oauth2/token",
        )
        assert isinstance(token_reqs[0].data, bytes)
        form = urllib.parse.parse_qs(token_reqs[0].data.decode("utf-8"))
        self.assertEqual(form["grant_type"], ["client_credentials"])
        self.assertEqual(form["client_id"], ["cid"])
        self.assertEqual(form["client_secret"], ["super+secret"])
        self.assertEqual(form["resource"], ["https://manage.devcenter.microsoft.com"])

        with (
            mock.patch.object(
                ms_store_http.urllib.request,
                "urlopen",
                return_value=_FakeHttpResponse(json.dumps({})),
                autospec=True,
            ),
            self.assertRaisesRegex(RuntimeError, "access_token"),
        ):
            ms_store_http.acquire_entra_token(
                tenant_id="11111111-2222-3333-4444-555555555555",
                client_id="cid",
                client_secret="s3cr3t",
            )

        http_err = urllib.error.HTTPError(
            url="https://login.microsoftonline.com/t/oauth2/token",
            code=401,
            msg="Unauthorized",
            hdrs=email.message.Message(),
            fp=io.BytesIO(b"bad secret super-secret-value"),
        )
        with (
            mock.patch.object(
                ms_store_http.urllib.request,
                "urlopen",
                side_effect=http_err,
                autospec=True,
            ),
            self.assertRaises(RuntimeError) as ctx,
        ):
            ms_store_http.acquire_entra_token(
                tenant_id="11111111-2222-3333-4444-555555555555",
                client_id="cid",
                client_secret="super-secret-value",
            )
        self.assertNotIn("super-secret-value", str(ctx.exception))
        self.assertNotIn(
            "super-secret-value", "".join(traceback.format_exception(ctx.exception))
        )
        self.assertIn("***", str(ctx.exception))

        with (
            mock.patch.object(
                ms_store_http.urllib.request,
                "urlopen",
                side_effect=urllib.error.URLError("timeout super-secret-value"),
                autospec=True,
            ),
            self.assertRaises(RuntimeError) as url_ctx,
        ):
            ms_store_http.acquire_entra_token(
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
                ms_store_http.urllib.request,
                "urlopen",
                return_value=_FakeHttpResponse("[1, 2, 3]"),
                autospec=True,
            ),
            self.assertRaisesRegex(RuntimeError, "Expected JSON object"),
        ):
            ms_store_http.acquire_entra_token(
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
                ms_store_http.urllib.request,
                "urlopen",
                side_effect=_fake_put,
                autospec=True,
            ) as m_put:
                size = ms_store_http.upload_msix_bundle_zip(
                    "https://store.blob.core.windows.net/sas?sig=a+b%2Bc", msix
                )
            m_put.assert_called_once()
            self.assertGreater(size, 0)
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

            with (
                mock.patch.object(
                    ms_store_http.urllib.request,
                    "urlopen",
                    return_value=_FakeHttpResponse(b"", status=204),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "unexpected HTTP status 204"),
            ):
                ms_store_http.upload_msix_bundle_zip(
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
                    ms_store_http.urllib.request,
                    "urlopen",
                    side_effect=blob_err,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "HTTP 403") as blob_http_ctx,
            ):
                ms_store_http.upload_msix_bundle_zip(
                    "https://store.blob.core.windows.net/sas?flag&sig=a+b%2Bc&se=2026",
                    msix,
                )
            blob_http_tb = "".join(traceback.format_exception(blob_http_ctx.exception))
            for leaked in ("a+b%2Bc", "a+b+c", "a%2Bb%2Bc"):
                self.assertNotIn(leaked, str(blob_http_ctx.exception))
                self.assertNotIn(leaked, blob_http_tb)

            with (
                mock.patch.object(
                    ms_store_http.urllib.request,
                    "urlopen",
                    side_effect=urllib.error.URLError(
                        "reset sig=a+b%2Bc norm a%2Bb%2Bc"
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "network error") as blob_url_ctx,
            ):
                ms_store_http.upload_msix_bundle_zip(
                    "https://store.blob.core.windows.net/sas?sig=a+b%2Bc", msix
                )
            blob_url_tb = "".join(traceback.format_exception(blob_url_ctx.exception))
            for leaked in ("a+b%2Bc", "a+b+c", "a%2Bb%2Bc"):
                self.assertNotIn(leaked, str(blob_url_ctx.exception))
                self.assertNotIn(leaked, blob_url_tb)

            with (
                mock.patch.object(
                    ms_store_http.urllib.request,
                    "urlopen",
                    side_effect=urllib.error.URLError("reset"),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "network error"),
            ):
                ms_store_http.upload_msix_bundle_zip(
                    "https://store.blob.core.windows.net/sas", msix
                )

    def test_poll_submission_status_success_failure_unknown_and_timeout(self) -> None:
        responses = [
            _FakeHttpResponse(json.dumps({"status": "CommitStarted"})),
            _FakeHttpResponse(json.dumps({"status": "PreProcessing"})),
        ]
        with (
            mock.patch.object(
                ms_store_http.urllib.request,
                "urlopen",
                side_effect=responses,
                autospec=True,
            ) as m_open,
            mock.patch.object(ms_store_http.time, "sleep", autospec=True) as m_sleep,
        ):
            final = ms_store_http.poll_submission_status(
                product_id="9PM43QZT7GFH",
                submission_id="sub1",
                access_token="tok",
                poll_interval_sec=0.0,
            )
        self.assertEqual(final, "PreProcessing")
        self.assertEqual(m_open.call_count, 2)
        m_sleep.assert_called_once_with(0.0)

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
                ms_store_http.urllib.request,
                "urlopen",
                return_value=_FakeHttpResponse(json.dumps(fail_payload)),
                autospec=True,
            ),
            self.assertRaisesRegex(
                RuntimeError, "InvalidVersion: Version must increase; extra detail"
            ),
        ):
            ms_store_http.poll_submission_status(
                product_id="9PM43QZT7GFH", submission_id="sub1", access_token="tok"
            )

        for payload, pattern in (
            (
                {"status": "PreProcessingFailed", "statusDetails": {}},
                "PreProcessingFailed",
            ),
            ({"status": "CommitFailed"}, "CommitFailed"),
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
                    ms_store_http.urllib.request,
                    "urlopen",
                    return_value=_FakeHttpResponse(json.dumps(payload)),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, pattern),
            ):
                ms_store_http.poll_submission_status(
                    product_id="9PM43QZT7GFH",
                    submission_id="sub1",
                    access_token="tok",
                )

        for ok_status in ("PendingPublication", "Publishing"):
            with mock.patch.object(
                ms_store_http.urllib.request,
                "urlopen",
                return_value=_FakeHttpResponse(json.dumps({"status": ok_status})),
                autospec=True,
            ):
                self.assertEqual(
                    ms_store_http.poll_submission_status(
                        product_id="9PM43QZT7GFH",
                        submission_id="sub1",
                        access_token="tok",
                    ),
                    ok_status,
                )

        tok_err = urllib.error.HTTPError(
            url=(
                "https://manage.devcenter.microsoft.com/v1.0/my/applications/"
                "9PM43QZT7GFH/submissions/sub1/status"
            ),
            code=500,
            msg="Server Error",
            hdrs=email.message.Message(),
            fp=io.BytesIO(b"leaked secret-jwt-token"),
        )
        with (
            mock.patch.object(
                ms_store_http.urllib.request,
                "urlopen",
                side_effect=tok_err,
                autospec=True,
            ),
            self.assertRaises(RuntimeError) as tok_ctx,
        ):
            ms_store_http.poll_submission_status(
                product_id="9PM43QZT7GFH",
                submission_id="sub1",
                access_token="secret-jwt-token",
            )
        self.assertNotIn("secret-jwt-token", str(tok_ctx.exception))

        with (
            mock.patch.object(
                ms_store_http.urllib.request,
                "urlopen",
                return_value=_FakeHttpResponse(json.dumps({"status": "CommitStarted"})),
                autospec=True,
            ),
            self.assertRaisesRegex(TimeoutError, "CommitStarted"),
        ):
            ms_store_http.poll_submission_status(
                product_id="9PM43QZT7GFH",
                submission_id="sub1",
                access_token="tok",
                timeout_sec=0.0,
                poll_interval_sec=0.0,
            )


if __name__ == "__main__":
    unittest.main()
