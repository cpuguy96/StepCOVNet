from __future__ import annotations

import io
import json
import pathlib
import tempfile
import unittest
import urllib.parse
import urllib.request
import zipfile
from unittest import mock

from tools.release import license_compliance, ms_store_payload, ms_store_publish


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


def _make_msix(path: pathlib.Path, version: str = "2.2.0") -> pathlib.Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("AppxManifest.xml", "<Package/>")
        zf.writestr("AppxBlockMap.xml", "<BlockMap/>")
        zf.writestr("StepCOVNet.exe", b"MZtest")
        zf.writestr("Assets/StoreLogo.scale-100.png", b"png")
        zf.writestr("Assets/Square44x44Logo.scale-100.png", b"png")
        zf.writestr("Assets/Square150x150Logo.scale-100.png", b"png")
        zf.writestr("app/bundle_manifest.json", json.dumps({"version": version}))
        for lic_name in license_compliance.BUNDLED_LICENSE_FILES:
            zf.writestr(lic_name, f"{lic_name}\n")
    return path


class MsStoreListingPublishTest(unittest.TestCase):
    def test_validate_listing_dry_run_and_metadata_only_publish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            msix = _make_msix(tmp_p / "StepCOVNet-2.2.0-windows-x64.msix")
            listing_file = tmp_p / "listing.json"
            listing_file.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "default_locale": "en-us",
                        "locales": {
                            "en-us": {
                                "description": "Turn any song into a 5-difficulty dance chart pack.",
                                "features": ["Play Along stage", "Batch mode"],
                                "release_notes": {
                                    "2.2.0": "Cleaner studio workspace and artwork editing."
                                },
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            stdout_val = io.StringIO()
            with mock.patch("sys.stdout", stdout_val):
                rc_val = ms_store_publish.main(
                    [
                        "--validate-listing",
                        "--listing-file",
                        str(listing_file),
                        "--version",
                        "2.2.0",
                    ]
                )
            self.assertEqual(rc_val, 0)
            self.assertIn("Listing OK", stdout_val.getvalue())

            with self.assertRaises(SystemExit):
                ms_store_publish.main([])
            with self.assertRaises(SystemExit):
                ms_store_publish.main(["--metadata-only"])

            stdout_dry = io.StringIO()
            with mock.patch("sys.stdout", stdout_dry):
                rc_dry = ms_store_publish.main(
                    [
                        "--msix",
                        str(msix),
                        "--listing-file",
                        str(listing_file),
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc_dry, 0)
            self.assertIn("Dry-run OK", stdout_dry.getvalue())

            stdout_meta_dry = io.StringIO()
            with mock.patch("sys.stdout", stdout_meta_dry):
                rc_meta_dry = ms_store_publish.main(
                    [
                        "--metadata-only",
                        "--listing-file",
                        str(listing_file),
                        "--version",
                        "2.2.0",
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc_meta_dry, 0)
            self.assertIn("(metadata-only)", stdout_meta_dry.getvalue())

            put_bodies: list[dict[str, object]] = []

            def _fake_meta_urlopen(
                req: urllib.request.Request, **_kw: object
            ) -> _FakeHttpResponse:
                method = req.get_method()
                url = req.full_url
                if url.endswith("/oauth2/token"):
                    return _FakeHttpResponse(json.dumps({"access_token": "tok"}))
                if url.endswith("/applications/9PM43QZT7GFH") and method == "GET":
                    return _FakeHttpResponse(
                        json.dumps(
                            {"lastPublishedApplicationSubmission": {"id": "pub-sub"}}
                        )
                    )
                if url.endswith("/submissions") and method == "POST":
                    return _FakeHttpResponse(
                        json.dumps(
                            {
                                "id": "new-sub",
                                "applicationPackages": [
                                    {"fileName": "old.msix", "fileStatus": "Uploaded"}
                                ],
                                "listings": {"en-us": {"baseListing": {}}},
                            }
                        )
                    )
                if url.endswith("/submissions/new-sub") and method == "PUT":
                    assert isinstance(req.data, bytes)
                    put_bodies.append(json.loads(req.data.decode("utf-8")))
                    return _FakeHttpResponse(json.dumps({"id": "new-sub"}))
                if urllib.parse.urlsplit(url).hostname == "blob.core.windows.net":
                    raise AssertionError("Metadata-only update must not upload blob")
                if url.endswith("/submissions/new-sub/commit") and method == "POST":
                    return _FakeHttpResponse(json.dumps({"status": "CommitStarted"}))
                raise AssertionError(f"Unexpected call: {method} {url}")

            # Both CLI --metadata-only and direct publish_listing_update_to_store work without blob upload.
            loaded = ms_store_payload.load_store_listing(listing_file, version="2.2.0")
            with mock.patch.object(
                ms_store_publish.urllib.request,
                "urlopen",
                side_effect=_fake_meta_urlopen,
                autospec=True,
            ):
                direct_res = ms_store_publish.publish_listing_update_to_store(
                    listing=loaded,
                    tenant_id="11111111-2222-3333-4444-555555555555",
                    client_id="cid",
                    client_secret="sec",
                    wait_for_commit=False,
                )
            self.assertEqual(direct_res.msix_filename, "(metadata-only)")
            self.assertEqual(len(put_bodies), 1)

            stdout_meta_live = io.StringIO()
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
                    side_effect=_fake_meta_urlopen,
                    autospec=True,
                ),
                mock.patch("sys.stdout", stdout_meta_live),
            ):
                rc_meta_live = ms_store_publish.main(
                    [
                        "--metadata-only",
                        "--listing-file",
                        str(listing_file),
                        "--version",
                        "2.2.0",
                        "--no-wait",
                    ]
                )
            self.assertEqual(rc_meta_live, 0)
            self.assertIn("(metadata-only)", stdout_meta_live.getvalue())
            self.assertEqual(len(put_bodies), 2)
            en_listing = put_bodies[-1]["listings"]["en-us"]["baseListing"]  # type: ignore[index]
            self.assertEqual(
                en_listing["description"],
                "Turn any song into a 5-difficulty dance chart pack.",
            )
            self.assertEqual(en_listing["features"], ["Play Along stage", "Batch mode"])
            self.assertEqual(
                en_listing["releaseNotes"],
                "Cleaner studio workspace and artwork editing.",
            )
            self.assertEqual(
                put_bodies[-1]["applicationPackages"],
                [{"fileName": "old.msix", "fileStatus": "Uploaded"}],
            )


if __name__ == "__main__":
    unittest.main()
