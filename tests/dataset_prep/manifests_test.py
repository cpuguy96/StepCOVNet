import pathlib
import tempfile
import unittest

from stepcovnet.dataset_prep import (
    config,
    constants,
    discovery,
    manifests,
    normalize,
    pack_results,
)


def _touch(path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


class ManifestMergeTest(unittest.TestCase):
    def test_manifest_raw_input_root_single_bundle_uses_parent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            bundle = root / "raw" / "ITL Online 2026" / "song"
            _touch(bundle / "chart.ssc")
            manifest = discovery.build_packs_manifest(root / "raw" / "ITL Online 2026")
        self.assertEqual(
            str(manifests.manifest_raw_input_root(manifest)),
            str((root / "raw").resolve()),
        )

    def test_merge_name_maps_keeps_entries_from_both_runs(self):
        existing = normalize.NameMap(
            schema_version=constants.SCHEMA_VERSION,
            raw_input_root="/data/raw",
            output_dir="/data/final",
            entries=[
                normalize.NameMapEntry(
                    normalized_bundle="itl_online_2026",
                    normalized_id="song_a",
                    output_relpath="itl_online_2026/song_a",
                    source_bundle="ITL Online 2026",
                    source_pack="ITL Online 2026/[01] Song A",
                    source_simfile="chart.ssc",
                    title="Song A",
                    artist="",
                    audio_source="",
                    result=pack_results.PACK_RESULT_EXPORTED,
                    reason=None,
                    warnings=[],
                    charts_exported=1,
                )
            ],
        )
        new = normalize.NameMap(
            schema_version=constants.SCHEMA_VERSION,
            raw_input_root="/data/raw",
            output_dir="/data/final",
            entries=[
                normalize.NameMapEntry(
                    normalized_bundle="mizuki_s_simfiles",
                    normalized_id="song_b",
                    output_relpath="mizuki_s_simfiles/song_b",
                    source_bundle="Mizuki S Simfiles",
                    source_pack="Mizuki S Simfiles/[01] Song B",
                    source_simfile="chart.ssc",
                    title="Song B",
                    artist="",
                    audio_source="",
                    result=pack_results.PACK_RESULT_EXPORTED,
                    reason=None,
                    warnings=[],
                    charts_exported=2,
                )
            ],
        )
        merged = manifests.merge_name_maps(existing, new)
        self.assertEqual(len(merged.entries), 2)
        self.assertEqual(
            {entry.source_pack for entry in merged.entries},
            {
                "ITL Online 2026/[01] Song A",
                "Mizuki S Simfiles/[01] Song B",
            },
        )

    def test_build_preprocess_report_aggregates_merged_name_map(self):
        name_map = normalize.NameMap(
            schema_version=constants.SCHEMA_VERSION,
            raw_input_root="/data/raw",
            output_dir="/data/final",
            entries=[
                normalize.NameMapEntry(
                    normalized_bundle="itl_online_2026",
                    normalized_id="exported",
                    output_relpath="itl_online_2026/exported",
                    source_bundle="ITL Online 2026",
                    source_pack="ITL Online 2026/exported",
                    source_simfile="chart.ssc",
                    title="Exported",
                    artist="",
                    audio_source="",
                    result=pack_results.PACK_RESULT_EXPORTED,
                    reason=None,
                    warnings=[],
                    charts_exported=1,
                ),
                normalize.NameMapEntry(
                    normalized_bundle="itl_online_2026",
                    normalized_id="skipped",
                    output_relpath="itl_online_2026/skipped",
                    source_bundle="ITL Online 2026",
                    source_pack="ITL Online 2026/skipped",
                    source_simfile="chart.ssc",
                    title="Skipped",
                    artist="",
                    audio_source="",
                    result=pack_results.PACK_RESULT_SKIPPED,
                    reason=pack_results.REASON_NO_DANCE_SINGLE,
                    warnings=[],
                ),
            ],
        )
        report = manifests.build_preprocess_report(
            name_map,
            packs_manifest=None,
            chart_skips=[],
            started_at="t0",
            finished_at="t1",
            dry_run=False,
        )
        self.assertEqual(report["counts"]["packs_exported"], 1)
        self.assertEqual(report["counts"]["packs_skipped"], 1)
        self.assertEqual(report["counts"]["charts_exported"], 1)

    def test_supplement_name_map_adds_skipped_worker_results(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            pack_dir = root / "raw" / "ITL Online 2026" / "[07] Delusion"
            _touch(pack_dir / "delusion.ssc")
            manifest = discovery.build_packs_manifest(root / "raw" / "ITL Online 2026")
            name_map = normalize.NameMap(
                schema_version=constants.SCHEMA_VERSION,
                raw_input_root=str((root / "raw").resolve()),
                output_dir=str((root / "out").resolve()),
                entries=[],
            )
            worker_results = [
                {
                    "normalized_bundle": "itl_online_2026",
                    "normalized_id": "1870_07_delusion_easy",
                    "output_relpath": "itl_online_2026/1870_07_delusion_easy",
                    "source_pack": "[07] Delusion",
                    "result": pack_results.PACK_RESULT_SKIPPED,
                    "reason": pack_results.REASON_NO_DANCE_SINGLE,
                    "warnings": [],
                    "charts_exported": 0,
                    "charts_skipped": 0,
                    "chart_skips": [],
                    "message": "",
                }
            ]
            supplemented = manifests.supplement_name_map_from_worker_results(
                name_map,
                worker_results,
                manifest,
            )
            report = manifests.build_preprocess_report(
                supplemented,
                packs_manifest=manifest,
                chart_skips=[],
                started_at="t0",
                finished_at="t1",
                dry_run=False,
            )
        self.assertEqual(len(supplemented.entries), 1)
        self.assertEqual(
            supplemented.entries[0].result, pack_results.PACK_RESULT_SKIPPED
        )
        self.assertEqual(report["counts"]["packs_skipped"], 1)
        self.assertEqual(len(report["skipped_packs"]), 1)
        self.assertEqual(
            report["skipped_packs"][0]["reason"],
            pack_results.REASON_NO_DANCE_SINGLE,
        )

    def test_canonicalize_source_pack_adds_bundle_prefix(self):
        entry = normalize.NameMapEntry(
            normalized_bundle="itl_online_2026",
            normalized_id="song",
            output_relpath="itl_online_2026/song",
            source_bundle="ITL Online 2026",
            source_pack="[01] Song",
            source_simfile="chart.ssc",
            title="Song",
            artist="",
            audio_source="",
            result=pack_results.PACK_RESULT_EXPORTED,
            reason=None,
            warnings=[],
        )
        canonical = manifests.canonicalize_source_pack(entry)
        self.assertEqual(canonical.source_pack, "ITL Online 2026/[01] Song")

    def test_run_normalization_merge_preserves_previous_bundle_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            bundle_a = root / "raw" / "Bundle A" / "song_a"
            bundle_b = root / "raw" / "Bundle B" / "song_b"
            _touch(bundle_a / "a.ssc")
            _touch(bundle_b / "b.ssc")
            out_dir = root / "final_data"
            prep_a = config.PrepConfig(
                input_dir=str(root / "raw" / "Bundle A"),
                output_dir=str(out_dir),
            )
            prep_b = config.PrepConfig(
                input_dir=str(root / "raw" / "Bundle B"),
                output_dir=str(out_dir),
            )
            manifest_a = discovery.run_discovery(prep_a)
            name_map_a = normalize.run_normalization(manifest_a, prep_a)
            name_map_a.entries[0].result = pack_results.PACK_RESULT_EXPORTED
            normalize.save_name_map(name_map_a, out_dir, merge=False)

            manifest_b = discovery.run_discovery(prep_b)
            merged = normalize.run_normalization(manifest_b, prep_b)

        self.assertEqual(len(merged.entries), 2)
        self.assertEqual(
            {entry.source_pack for entry in merged.entries},
            {"Bundle A/song_a", "Bundle B/song_b"},
        )
        exported = next(
            entry for entry in merged.entries if entry.source_pack == "Bundle A/song_a"
        )
        self.assertEqual(exported.result, pack_results.PACK_RESULT_EXPORTED)

    def test_merge_name_maps_preserves_terminal_existing_entries(self):
        existing = normalize.NameMap(
            schema_version=constants.SCHEMA_VERSION,
            raw_input_root="/data/raw",
            output_dir="/data/final",
            entries=[
                normalize.NameMapEntry(
                    normalized_bundle="itl_online_2026",
                    normalized_id="song_a",
                    output_relpath="itl_online_2026/song_a",
                    source_bundle="ITL Online 2026",
                    source_pack="ITL Online 2026/[01] Song A",
                    source_simfile="chart.ssc",
                    title="Song A",
                    artist="",
                    audio_source="",
                    result=pack_results.PACK_RESULT_EXPORTED,
                    reason=None,
                    warnings=[],
                    charts_exported=1,
                )
            ],
        )
        new = normalize.NameMap(
            schema_version=constants.SCHEMA_VERSION,
            raw_input_root="/data/raw",
            output_dir="/data/final",
            entries=[
                normalize.NameMapEntry(
                    normalized_bundle="itl_online_2026",
                    normalized_id="song_a",
                    output_relpath="itl_online_2026/song_a",
                    source_bundle="ITL Online 2026",
                    source_pack="ITL Online 2026/[01] Song A",
                    source_simfile="chart.ssc",
                    title="Song A",
                    artist="",
                    audio_source="",
                    result=pack_results.PACK_RESULT_PENDING,
                    reason=None,
                    warnings=[],
                )
            ],
        )
        merged = manifests.merge_name_maps(existing, new)
        self.assertEqual(len(merged.entries), 1)
        self.assertEqual(merged.entries[0].result, pack_results.PACK_RESULT_EXPORTED)

    def test_canonicalize_and_merge_root_edge_cases(self):
        pack_nested = discovery.PackManifestEntry(
            pack_relpath="other/p",
            simfile="c.ssc",
            source_bundle="B",
            bundle_relpath="B",
        )
        self.assertEqual(manifests.canonicalize_pack_relpath(pack_nested), pack_nested)
        pack_legacy = discovery.PackManifestEntry(
            pack_relpath="folder_only",
            simfile="c.ssc",
            source_bundle="B",
            bundle_relpath="B",
        )
        self.assertEqual(
            manifests.canonicalize_pack_relpath(pack_legacy).pack_relpath,
            "B/folder_only",
        )
        entry_nested = normalize.NameMapEntry(
            normalized_bundle="b",
            normalized_id="s",
            output_relpath="b/s",
            source_bundle="B",
            source_pack="other/p",
            source_simfile="c.ssc",
            title="",
            artist="",
            audio_source="",
            result=pack_results.PACK_RESULT_PENDING,
            reason=None,
            warnings=[],
        )
        self.assertEqual(manifests.canonicalize_source_pack(entry_nested), entry_nested)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            a = root / "a"
            sub = a / "sub"
            other = root / "other"
            self.assertEqual(
                manifests.merge_raw_input_roots(str(a), str(sub)), str(a.resolve())
            )
            self.assertEqual(
                manifests.merge_raw_input_roots(str(sub), str(a)), str(a.resolve())
            )
            self.assertEqual(
                manifests.merge_raw_input_roots(str(a), str(other)),
                str(other.resolve()),
            )
            self.assertEqual(manifests.load_worker_results(root / "missing"), [])

            # Report handles error, pending, and unknown rows cleanly.
            nm = normalize.NameMap(
                schema_version=constants.SCHEMA_VERSION,
                raw_input_root=str(a),
                output_dir=str(root),
                entries=[
                    normalize.NameMapEntry(
                        normalized_bundle="b",
                        normalized_id="err",
                        output_relpath="b/err",
                        source_bundle="B",
                        source_pack="B/err",
                        source_simfile="c.ssc",
                        title="",
                        artist="",
                        audio_source="",
                        result=pack_results.PACK_RESULT_ERROR,
                        reason=pack_results.REASON_IO_ERROR,
                        warnings=[],
                        message="boom",
                    ),
                    normalize.NameMapEntry(
                        normalized_bundle="b",
                        normalized_id="pend",
                        output_relpath="b/pend",
                        source_bundle="B",
                        source_pack="B/pend",
                        source_simfile="c.ssc",
                        title="",
                        artist="",
                        audio_source="",
                        result=pack_results.PACK_RESULT_PENDING,
                        reason=None,
                        warnings=[],
                    ),
                    normalize.NameMapEntry(
                        normalized_bundle="b",
                        normalized_id="unk",
                        output_relpath="b/unk",
                        source_bundle="B",
                        source_pack="B/unk",
                        source_simfile="c.ssc",
                        title="",
                        artist="",
                        audio_source="",
                        result="mystery",
                        reason=None,
                        warnings=[],
                    ),
                ],
            )
            rep = manifests.build_preprocess_report(
                nm,
                packs_manifest=None,
                chart_skips=[],
                started_at="t0",
                finished_at="t1",
                dry_run=False,
            )
            self.assertEqual(rep["counts"]["packs_errors"], 1)

            # load_chart_skips + merge_chart_skips
            import json

            (root / "preprocess_report.json").write_text(
                json.dumps(
                    {
                        "chart_skips": [
                            {
                                "output_relpath": "b/s",
                                "difficulty": "hard",
                                "reason": "r",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            loaded_skips = manifests.load_chart_skips(root)
            merged_skips = manifests.merge_chart_skips(
                loaded_skips,
                [{"output_relpath": "b/s", "difficulty": "hard", "reason": "r"}],
            )
            self.assertEqual(len(merged_skips), 1)

            # resolve_pack_for_worker_result misses non-matching bundle and pack
            pm = discovery.PacksManifest(
                schema_version=constants.SCHEMA_VERSION,
                input_dir=str(root),
                discovery_mode=discovery.DiscoveryMode.MULTI_BUNDLE,
                bundles=[],
                packs=[
                    discovery.PackManifestEntry(
                        pack_relpath="Other Bundle/song",
                        simfile="c.ssc",
                        source_bundle="Other Bundle",
                        bundle_relpath="Other Bundle",
                    )
                ],
                warnings=[],
            )
            self.assertIsNone(
                manifests.resolve_pack_for_worker_result(
                    {"normalized_bundle": "b", "source_pack": "b/x"}, pm
                )
            )
            self.assertIsNone(
                manifests.resolve_pack_for_worker_result(
                    {"normalized_bundle": "other_bundle", "source_pack": "other/nope"},
                    pm,
                )
            )
            # supplement_name_map_from_worker_results when pack lookup returns None
            supp = manifests.supplement_name_map_from_worker_results(
                nm,
                [
                    {
                        "normalized_bundle": "b",
                        "normalized_id": "new_id",
                        "output_relpath": "b/new_id",
                        "source_pack": "b/new_id",
                        "result": pack_results.PACK_RESULT_EXPORTED,
                    }
                ],
                None,
            )
            self.assertTrue(any(e.normalized_id == "new_id" for e in supp.entries))

            # merge_packs_manifest merges packs and bundles from both
            pm2 = discovery.PacksManifest(
                schema_version=constants.SCHEMA_VERSION,
                input_dir=str(root),
                discovery_mode=discovery.DiscoveryMode.MULTI_BUNDLE,
                bundles=[
                    discovery.BundleManifestEntry(
                        source_bundle="Other Bundle",
                        bundle_relpath="Other Bundle",
                        pack_count=1,
                    )
                ],
                packs=pm.packs,
                warnings=["w1"],
            )
            pm_merged = manifests.merge_packs_manifest(pm, pm2)
            self.assertEqual(len(pm_merged.bundles), 1)
            self.assertEqual(pm_merged.warnings, ["w1"])


if __name__ == "__main__":
    unittest.main()
