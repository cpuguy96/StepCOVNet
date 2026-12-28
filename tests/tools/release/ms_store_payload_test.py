from __future__ import annotations

import json
import pathlib
import tempfile
import tomllib
import unittest
import zipfile

from tools.release import ms_store_payload, ms_store_publish

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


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

        self.assertEqual(ms_store_publish.format_store_release_notes(""), "")
        self.assertEqual(
            ms_store_publish.format_store_release_notes("  short  "), "short"
        )
        md_notes = (
            "## StepCOVNet Desktop `2.2.0`\n\n"
            "### Downloads\n| A | B |\n\n"
            "### Summary of Changes\n\n"
            "Changes since previous `stable` (`8d847d0`).\n\n\n"
            "#### Features\n\n"
            "###\n"
            "- **desktop:** UI &amp; [audio](https://stepcov.net) ([`abcdef1`](https://github.com/x))\n"
            "- **tools,hooks:** Add autonomous Drive workspace sync ([`1111111`](https://github.com/x))\n"
            "- **stage1,slot48:** Add 48-slot SuperFlux onset stream ([`2222222`](https://github.com/x))\n\n"
            "#### Performance\n\n"
            "- **ci,tests:** Eliminate import_hygiene AST GC stall and cache Numba ([`3333333`](https://github.com/x))\n"
            "- **ci-tests:** Drop hyphenated internal scope too ([`3333334`](https://github.com/x))\n"
            "- **modal,web:** Persist Triton kernel cache ([`4444444`](https://github.com/x))\n\n"
            "#### Bug Fixes\n\n"
            "- **web:** Wait for Turnstile verification approval ([`5555555`](https://github.com/x))\n"
            "- Log EXP-20261228-01 after pytest fix ([`6666666`](https://github.com/x))\n"
            "- Keep recent chart history accurate across unsaved previews ([`7777777`](https://github.com/x))\n\n"
            "Extra EXP-20261228-01 footnote line.\n\n"
            "Plain player note.\n\n"
            "_…and 3 additional commit(s) (see Full Changelog below)._\n\n"
            "**Full Changelog:** [`a...b`](https://github.com/c)\n"
        )
        formatted = ms_store_publish.format_store_release_notes(md_notes)
        self.assertEqual(
            formatted,
            "Features:\n\n"
            "- UI & audio\n\n"
            "Bug Fixes:\n\n"
            "- Keep recent chart history accurate across unsaved previews\n\n"
            "Plain player note.",
        )
        # Curated ### Highlights section takes precedence over raw Summary of Changes
        # and preserves intentional single-word labels (Studio:, Docs:, Performance:).
        highlights_md = (
            "## StepCOVNet Desktop `2.2.0`\n\n"
            "### Highlights\n\n"
            "Cleaner workspace and full artwork editing:\n"
            "- Studio: Update song title and artwork\n"
            "- Docs: Added quick-start guide\n\n"
            "## Additional Notes\nIgnored after H2.\n\n"
            "### Downloads\n| A | B |\n\n"
            "### Summary of Changes\n\n"
            "- **ci,tests:** internal noise\n"
        )
        self.assertEqual(
            ms_store_publish.format_store_release_notes(highlights_md),
            "Cleaner workspace and full artwork editing:\n"
            "- Studio: Update song title and artwork\n"
            "- Docs: Added quick-start guide",
        )
        # Curated plain-text notes also keep intentional single-word labels intact.
        self.assertEqual(
            ms_store_publish.format_store_release_notes(
                "- Performance: Faster previews\n- Style: Cleaner dark mode"
            ),
            "- Performance: Faster previews\n- Style: Cleaner dark mode",
        )
        # Highlights at EOF (no following ### section) also extracts cleanly.
        self.assertEqual(
            ms_store_publish.format_store_release_notes(
                "### Highlights\n\nAll new UI."
            ),
            "All new UI.",
        )
        # Changelog containing ONLY internal commits falls back to a clean player sentence.
        internal_only_md = (
            "### Summary of Changes\n\n"
            "Changes since previous `stable` (`8d847d0`).\n\n"
            "#### Maintenance & CI\n\n"
            "- **ci,tests:** Calibrate xdist shards\n"
            "- **tools,hooks:** Update rclone sync\n"
        )
        self.assertEqual(
            ms_store_publish.format_store_release_notes(internal_only_md),
            ms_store_payload.DEFAULT_FALLBACK_RELEASE_NOTES,
        )
        self.assertEqual(ms_store_publish.format_store_release_notes("hello", 1), "h")
        # Multi-line truncation prefers clean line break and drops dangling section headings.
        multi_line = "\n".join(f"- Improvement line {i}" for i in range(100))
        trunc_ml = ms_store_publish.format_store_release_notes(multi_line, max_chars=80)
        self.assertLessEqual(len(trunc_ml), 80)
        self.assertFalse(trunc_ml.endswith("…"))
        dangling_md = "Features:\n\n- Short item\n\nBug Fixes:\n\n- " + ("x" * 100)
        self.assertEqual(
            ms_store_payload._truncate_store_text(dangling_md, 38),
            "Features:\n\n- Short item",
        )
        self.assertEqual(
            ms_store_publish.format_store_release_notes("\n" + "x" * 20, max_chars=5),
            "xxxx…",
        )
        long_notes = "x" * 2000
        truncated = ms_store_publish.format_store_release_notes(long_notes)
        self.assertEqual(len(truncated), ms_store_publish.MAX_RELEASE_NOTES_CHARS)
        self.assertTrue(truncated.endswith("…"))
        # Leading newline before long line hits empty by_line fallback.
        self.assertEqual(
            ms_store_payload._truncate_store_text("\n" + "a" * 20, 6), "\naaaa…"
        )
        self.assertEqual(
            ms_store_payload._truncate_store_text("   \n" + "a" * 20, 6), "   \na…"
        )

        # Payload swaps existing packages to PendingDelete and inherits DX/RAM metadata.
        listing = ms_store_payload.StoreListingCopy(
            locale="en-us",
            description="Turn any song into a playable 4-panel dance chart pack.",
            features=("Generate 5-difficulty charts", "Play Along inside the studio"),
            release_notes="Curated listing release notes.",
        )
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
                "es-es": {"baseListing": {"title": "StepCOVNet Studio"}},
                "bad-locale": "not-a-dict",
                "fr-fr": {"baseListing": "not-a-dict"},
            },
        }
        updated = ms_store_publish.prepare_submission_payload(
            sub,
            msix_filename="StepCOVNet-2.2.0-windows-x64.msix",
            release_notes="UI polish and faster startup",
            listing=listing,
        )
        pkgs = updated["applicationPackages"]
        self.assertEqual(len(pkgs), 3)
        self.assertEqual(pkgs[0]["fileStatus"], "PendingDelete")
        self.assertEqual(pkgs[1]["fileStatus"], "PendingDelete")
        self.assertEqual(pkgs[2]["fileName"], "StepCOVNet-2.2.0-windows-x64.msix")
        self.assertEqual(pkgs[2]["fileStatus"], "PendingUpload")
        self.assertEqual(pkgs[2]["minimumDirectXVersion"], "V9")
        self.assertEqual(pkgs[2]["minimumSystemRam"], "4GB")
        en_base = updated["listings"]["en-us"]["baseListing"]
        self.assertEqual(en_base["description"], listing.description)
        self.assertEqual(en_base["features"], list(listing.features))
        self.assertEqual(en_base["releaseNotes"], "UI polish and faster startup")
        # Non-matching locale keeps its existing description/features while receiving notes.
        es_base = updated["listings"]["es-es"]["baseListing"]
        self.assertNotIn("description", es_base)
        self.assertEqual(es_base["releaseNotes"], "UI polish and faster startup")

        # Metadata-only payload (msix_filename=None) preserves applicationPackages and uses listing notes.
        meta_only = ms_store_publish.prepare_submission_payload(sub, listing=listing)
        self.assertEqual(meta_only["applicationPackages"], sub["applicationPackages"])
        self.assertEqual(
            meta_only["listings"]["en-us"]["baseListing"]["releaseNotes"],
            "Curated listing release notes.",
        )

        # Handles missing applicationPackages / listings and empty release notes cleanly.
        minimal = ms_store_publish.prepare_submission_payload(
            {"applicationPackages": "not-a-list", "listings": "not-a-dict"},
            msix_filename="app.msix",
            release_notes="",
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

    def test_public_copy_validator_listing_loader_and_msix_version_reader(self) -> None:
        # Reject empty fields, Store limit overflows, and internal repo/CI/research leaks.
        with self.assertRaisesRegex(ValueError, "description must be non-empty"):
            ms_store_payload.validate_store_public_copy(description="   ")
        with self.assertRaisesRegex(ValueError, "description exceeds"):
            ms_store_payload.validate_store_public_copy(
                description="a" * (ms_store_payload.MAX_DESCRIPTION_CHARS + 1)
            )
        with self.assertRaisesRegex(ValueError, "isolated local runtime"):
            ms_store_payload.validate_store_public_copy(
                description="Sets up an isolated local runtime."
            )
        with self.assertRaisesRegex(ValueError, "at least 1 item"):
            ms_store_payload.validate_store_public_copy(features=[])
        with self.assertRaisesRegex(ValueError, "exceeds 20 items"):
            ms_store_payload.validate_store_public_copy(features=["ok"] * 21)
        with self.assertRaisesRegex(ValueError, r"features\[1\] must be non-empty"):
            ms_store_payload.validate_store_public_copy(features=["  "])
        with self.assertRaisesRegex(ValueError, r"features\[1\] exceeds 200 chars"):
            ms_store_payload.validate_store_public_copy(features=["x" * 201])
        with self.assertRaisesRegex(ValueError, "CUDA"):
            ms_store_payload.validate_store_public_copy(
                features=["Optional NVIDIA CUDA acceleration"]
            )
        with self.assertRaisesRegex(ValueError, "release_notes must be non-empty"):
            ms_store_payload.validate_store_public_copy(release_notes="")
        with self.assertRaisesRegex(ValueError, "release_notes exceeds 1500 chars"):
            ms_store_payload.validate_store_public_copy(release_notes="z" * 1501)
        for leaky in (
            "Changes since previous stable (8d847d0).",
            "- ci,tests: fix xdist shard",
            "Logged EXP-20261228-01 and JRN-20261228-01",
            "Wait for Turnstile with Triton and Numba",
            "Em-dash — banned",
        ):
            with self.assertRaises(ValueError):
                ms_store_payload.validate_store_public_copy(release_notes=leaky)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            # Invalid JSON root / missing locales / missing locale / bad features / bad release_notes / missing version.
            bad_root = tmp_p / "bad_root.json"
            bad_root.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Expected JSON object"):
                ms_store_payload.load_store_listing(bad_root)

            no_loc = tmp_p / "no_loc.json"
            no_loc.write_text('{"locales": {}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "locales"):
                ms_store_payload.load_store_listing(no_loc)

            miss_loc = tmp_p / "miss_loc.json"
            miss_loc.write_text('{"locales": {"fr-fr": {}}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not found"):
                ms_store_payload.load_store_listing(miss_loc, locale="en-us")

            bad_feat = tmp_p / "bad_feat.json"
            bad_feat.write_text(
                '{"locales": {"en-us": {"description": "hi", "features": "nope"}}}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "features"):
                ms_store_payload.load_store_listing(bad_feat)

            bad_notes = tmp_p / "bad_notes.json"
            bad_notes.write_text(
                '{"locales": {"en-us": {"description": "hi", "features": ["a"], "release_notes": []}}}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "release_notes"):
                ms_store_payload.load_store_listing(bad_notes)

            valid_cfg = tmp_p / "valid.json"
            valid_cfg.write_text(
                json.dumps(
                    {
                        "locales": {
                            "en-us": {
                                "description": "Clean description.",
                                "features": ["Fast chart generation"],
                                "release_notes": {"2.2.0": "Fresh update."},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            loaded_no_ver = ms_store_payload.load_store_listing(valid_cfg)
            self.assertEqual(loaded_no_ver.release_notes, "")
            loaded = ms_store_payload.load_store_listing(valid_cfg, version="2.2.0")
            self.assertEqual(loaded.release_notes, "Fresh update.")
            loaded_opt = ms_store_payload.load_store_listing(valid_cfg, version="9.9.9")
            self.assertEqual(loaded_opt.release_notes, "")
            with self.assertRaisesRegex(ValueError, "9.9.9"):
                ms_store_payload.load_store_listing(
                    valid_cfg, version="9.9.9", require_version_notes=True
                )

            # read_msix_version handles valid manifest (POSIX and Windows backslash paths),
            # missing manifest, bad JSON, and non-dict JSON.
            msix_ok = tmp_p / "ok.msix"
            with zipfile.ZipFile(msix_ok, "w") as zf:
                zf.writestr("app/bundle_manifest.json", '{"version": "2.2.0"}')
            self.assertEqual(ms_store_payload.read_msix_version(msix_ok), "2.2.0")

            msix_win = tmp_p / "win.msix"
            with zipfile.ZipFile(msix_win, "w") as zf:
                zf.writestr("app\\bundle_manifest.json", '{"version": "2.2.1"}')
            self.assertEqual(ms_store_payload.read_msix_version(msix_win), "2.2.1")

            msix_no_m = tmp_p / "nom.msix"
            with zipfile.ZipFile(msix_no_m, "w") as zf:
                zf.writestr("AppxManifest.xml", "<Package/>")
            self.assertEqual(ms_store_payload.read_msix_version(msix_no_m), "")

            msix_bad_json = tmp_p / "badjson.msix"
            with zipfile.ZipFile(msix_bad_json, "w") as zf:
                zf.writestr("app/bundle_manifest.json", "{not-json")
            self.assertEqual(ms_store_payload.read_msix_version(msix_bad_json), "")

            msix_list = tmp_p / "list.msix"
            with zipfile.ZipFile(msix_list, "w") as zf:
                zf.writestr("app/bundle_manifest.json", "[]")
            self.assertEqual(ms_store_payload.read_msix_version(msix_list), "")

    def test_tracked_store_listing_matches_current_version_and_hygiene_rules(
        self,
    ) -> None:
        pyproject = tomllib.loads(
            (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        current_version = str(pyproject["project"]["version"]).strip()
        listing_path = _REPO_ROOT / ms_store_payload.DEFAULT_STORE_LISTING_REL_PATH
        self.assertTrue(listing_path.is_file(), f"Missing {listing_path}")

        loaded = ms_store_payload.load_store_listing(
            listing_path,
            version=current_version,
            require_version_notes=True,
        )
        self.assertTrue(loaded.description)
        self.assertGreaterEqual(len(loaded.features), 5)
        self.assertTrue(loaded.release_notes)

        raw = json.loads(listing_path.read_text(encoding="utf-8"))
        for loc_data in raw["locales"].values():
            for ver_key, notes_text in loc_data.get("release_notes", {}).items():
                self.assertTrue(ver_key)
                ms_store_payload.validate_store_public_copy(release_notes=notes_text)


if __name__ == "__main__":
    unittest.main()
