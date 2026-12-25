from __future__ import annotations

import unittest

from tools.release import ms_store_payload, ms_store_publish


class MsStorePayloadTest(unittest.TestCase):
    def test_validation_scrubbing_release_notes_and_payload_preparation(self) -> None:
        self.assertEqual(
            ms_store_publish.validate_product_id(" 9PM43QZT7GFH "), "9PM43QZT7GFH"
        )
        with self.assertRaisesRegex(ValueError, "Product ID"):
            ms_store_publish.validate_product_id("../bad")

        self.assertEqual(
            ms_store_publish.validate_tenant_id("contoso.onmicrosoft.com"),
            "contoso.onmicrosoft.com",
        )
        with self.assertRaisesRegex(ValueError, "tenant ID"):
            ms_store_publish.validate_tenant_id("bad/tenant")

        self.assertEqual(ms_store_payload.scrub_secret("plain text", ""), "plain text")
        self.assertEqual(
            ms_store_payload.scrub_secret("a+b and a%2Bb", "a+b"), "*** and ***"
        )
        self.assertEqual(
            ms_store_payload.normalize_blob_sas_url(
                "https://store.blob.core.windows.net/up?sig=a+b%2Bc"
            ),
            "https://store.blob.core.windows.net/up?sig=a%2Bb%2Bc",
        )

        self.assertEqual(
            ms_store_publish.format_store_release_notes("  short  "), "short"
        )
        md_notes = (
            "## StepCOVNet Desktop `2.1.1`\n\n"
            "### Downloads\n| A | B |\n\n"
            "### Summary of Changes\n\n"
            "Changes since `stable`.\n\n\n"
            "#### Features\n\n"
            "###\n"
            "- **desktop:** UI &amp; [audio](https://stepcov.net) ([`abcdef1`](https://github.com/x))\n\n"
            "_…and 3 additional commit(s) (see Full Changelog below)._\n\n"
            "**Full Changelog:** [`a...b`](https://github.com/c)\n"
        )
        self.assertEqual(
            ms_store_publish.format_store_release_notes(md_notes),
            "Changes since stable.\n\nFeatures:\n\n- desktop: UI & audio",
        )
        self.assertEqual(ms_store_publish.format_store_release_notes("hello", 1), "h")
        long_notes = "x" * 2000
        truncated = ms_store_publish.format_store_release_notes(long_notes)
        self.assertEqual(len(truncated), ms_store_publish.MAX_RELEASE_NOTES_CHARS)
        self.assertTrue(truncated.endswith("…"))

        # Payload swaps existing packages to PendingDelete and inherits DX/RAM metadata.
        sub = {
            "applicationPackages": [
                "ignored-non-dict",
                {
                    "fileName": "StepCOVNet-2.1.0-windows-x64.msix",
                    "fileStatus": "Uploaded",
                    "minimumDirectXVersion": "None",
                    "minimumSystemRam": "4GB",
                },
                {
                    "fileName": "extra.msix",
                    "fileStatus": "Uploaded",
                    "minimumDirectXVersion": "V9",
                    "minimumSystemRam": "8GB",
                },
            ],
            "listings": {
                "en-us": {"baseListing": {"title": "StepCOVNet Studio"}},
                "bad-locale": "not-a-dict",
                "fr-fr": {"baseListing": "not-a-dict"},
            },
        }
        updated = ms_store_publish.prepare_submission_payload(
            sub,
            msix_filename="StepCOVNet-2.1.1-windows-x64.msix",
            release_notes="UI polish and faster startup",
        )
        pkgs = updated["applicationPackages"]
        self.assertEqual(len(pkgs), 3)
        self.assertEqual(pkgs[0]["fileStatus"], "PendingDelete")
        self.assertEqual(pkgs[1]["fileStatus"], "PendingDelete")
        self.assertEqual(pkgs[2]["fileName"], "StepCOVNet-2.1.1-windows-x64.msix")
        self.assertEqual(pkgs[2]["fileStatus"], "PendingUpload")
        self.assertEqual(pkgs[2]["minimumDirectXVersion"], "V9")
        self.assertEqual(pkgs[2]["minimumSystemRam"], "4GB")
        self.assertEqual(
            updated["listings"]["en-us"]["baseListing"]["releaseNotes"],
            "UI polish and faster startup",
        )

        # Handles missing applicationPackages / listings cleanly.
        minimal = ms_store_publish.prepare_submission_payload(
            {"applicationPackages": "not-a-list", "listings": "not-a-dict"},
            msix_filename="app.msix",
            release_notes="notes",
        )
        self.assertEqual(
            minimal["applicationPackages"],
            [
                {
                    "fileName": "app.msix",
                    "fileStatus": "PendingUpload",
                    "minimumDirectXVersion": "None",
                    "minimumSystemRam": "None",
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
