import pathlib
import tempfile
import unittest

from stepcovnet.dataset_prep import (
    config,
    discovery,
    normalize,
    pack_results,
)


def _touch(path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


class SlugifyTest(unittest.TestCase):
    def test_slugify_folds_unicode_and_punctuation(self):
        self.assertEqual(normalize.slugify("ITL Online 2026"), "itl_online_2026")
        self.assertEqual(normalize.slugify("Expanded!!"), "expanded")

    def test_finalize_slug_rewrites_reserved_name(self):
        slug, warnings = normalize.finalize_slug("nul")
        self.assertEqual(slug, "nul_dir")
        self.assertIn("reserved_slug_rewritten", warnings)

    def test_assign_unique_slug_appends_suffix(self):
        used: set[str] = set()
        first = normalize.assign_unique_slug("expanded", used)
        second = normalize.assign_unique_slug("expanded", used)
        self.assertEqual(first, "expanded")
        self.assertEqual(second, "expanded_2")


class BuildNameMapTest(unittest.TestCase):
    def _write_pack(
        self, root: pathlib.Path, bundle: str, pack_name: str, title: str
    ) -> None:
        pack = root / bundle / pack_name
        pack.mkdir(parents=True, exist_ok=True)
        sim = (
            "#TITLE:"
            + title
            + ";\n#ARTIST:Artist;\n#MUSIC:song.ogg;\n#OFFSET:0.0;\n#BPMS:0.0=120.0;\n"
            "#SELECTABLE:YES;\n#NOTEDATA:;\n#STEPSTYPE:dance-single;\n#DIFFICULTY:Hard;\n"
            "#METER:8;\n#NOTES:\n0001\n0000\n0000\n0000\n,\n;\n"
        )
        (pack / "chart.ssc").write_text(sim, encoding="utf-8")
        _touch(pack / "song.ogg")

    def test_build_name_map_assigns_bundle_and_song_slugs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            self._write_pack(root, "ITL Online 2026", "[12] Expanded", "Expanded!!")
            self._write_pack(root, "ITL Online 2026", "[07] Nightmare", "Nightmare")
            manifest = discovery.build_packs_manifest(root / "ITL Online 2026")
            prep = config.PrepConfig(output_dir=str(root / "out"))
            name_map = normalize.build_name_map(manifest, prep)
        self.assertEqual(len(name_map.entries), 2)
        bundles = {entry.normalized_bundle for entry in name_map.entries}
        self.assertEqual(bundles, {"itl_online_2026"})
        ids = {entry.normalized_id for entry in name_map.entries}
        self.assertIn("expanded", ids)
        self.assertIn("nightmare", ids)
        for entry in name_map.entries:
            self.assertTrue(entry.source_pack.startswith("ITL Online 2026/"))

    def test_build_name_map_resolves_title_collisions_within_bundle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            self._write_pack(root, "Bundle", "pack_a", "Same Title")
            self._write_pack(root, "Bundle", "pack_b", "Same Title")
            manifest = discovery.build_packs_manifest(root / "Bundle")
            prep = config.PrepConfig(output_dir=str(root / "out"))
            name_map = normalize.build_name_map(manifest, prep)
        ids = sorted(entry.normalized_id for entry in name_map.entries)
        self.assertEqual(ids, ["same_title", "same_title_2"])

    def test_build_name_map_limit_truncates_pack_list(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            self._write_pack(root, "Bundle", "aaa", "AAA")
            self._write_pack(root, "Bundle", "zzz", "ZZZ")
            manifest = discovery.build_packs_manifest(root / "Bundle")
            prep = config.PrepConfig(output_dir=str(root / "out"))
            name_map = normalize.build_name_map(manifest, prep, limit=1)
        self.assertEqual(len(name_map.entries), 1)
        self.assertTrue(name_map.entries[0].source_pack.endswith("/aaa"))

    def test_run_normalization_writes_name_map_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            self._write_pack(root, "Bundle", "song", "Song")
            input_dir = root / "Bundle"
            out_dir = root / "final_data"
            prep = config.PrepConfig(input_dir=str(input_dir), output_dir=str(out_dir))
            manifest = discovery.run_discovery(prep)
            name_map = normalize.run_normalization(manifest, prep)
            self.assertTrue(normalize.name_map_path(out_dir).is_file())
            self.assertTrue(normalize.name_map_csv_path(out_dir).is_file())
            self.assertEqual(
                name_map.entries[0].result, pack_results.PACK_RESULT_PENDING
            )
            self.assertIsNone(name_map.entries[0].reason)

    def test_slugify_and_identity_fallback_edge_cases(self):
        import unittest.mock

        self.assertEqual(normalize.slugify("!!!"), "")
        self.assertEqual(normalize.slugify("a" * 100), "a" * 64)
        self.assertEqual(normalize.finalize_slug(""), ("", []))
        self.assertEqual(
            normalize.assign_unique_slug("x", {"x", "x_2"}),
            "x_3",
        )
        # song_slug_from_identity falls back to folder then "song"
        id_bad_title = normalize.PackIdentity(
            title="!!!", artist="", title_source="title", warnings=[]
        )
        slug_folder, _ = normalize.song_slug_from_identity(id_bad_title, "b/MyFolder")
        self.assertEqual(slug_folder, "myfolder")
        slug_default, _ = normalize.song_slug_from_identity(id_bad_title, "b/!!!")
        self.assertEqual(slug_default, "song")

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            pack = root / "Bundle" / "!!!"
            pack.mkdir(parents=True)
            (pack / "chart.ssc").write_text(
                "#TITLE:!!!;\n#TITLETRANSLIT:Romanized;\n#ARTIST:A;\n",
                encoding="utf-8",
            )
            ident = normalize.read_pack_identity(root, "Bundle/!!!", "chart.ssc")
            self.assertEqual(ident.title_source, "translit")
            self.assertEqual(ident.title, "Romanized")

            (pack / "empty.ssc").write_text("#TITLE:!!!;\n", encoding="utf-8")
            ident_empty = normalize.read_pack_identity(root, "Bundle/!!!", "empty.ssc")
            self.assertEqual(ident_empty.title_source, "folder")
            self.assertIn("empty_title_slug_fallback", ident_empty.warnings)

            ident_missing = normalize.read_pack_identity(
                root, "Bundle/!!!", "missing.ssc"
            )
            self.assertIn("parse_error_slug_fallback", ident_missing.warnings)

            with unittest.mock.patch(
                "stepcovnet.dataset_prep.normalize.simfile_adapter.open_simfile",
                side_effect=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"),
                autospec=True,
            ):
                ident_enc = normalize.read_pack_identity(
                    root, "Bundle/!!!", "chart.ssc"
                )
            self.assertIn("encoding_error_slug_fallback", ident_enc.warnings)

            # build_name_map falls back when bundle name slugifies to empty
            manifest = discovery.PacksManifest(
                schema_version=discovery.constants.SCHEMA_VERSION,
                input_dir=str(root),
                discovery_mode=discovery.DiscoveryMode.MULTI_BUNDLE,
                bundles=[
                    discovery.BundleManifestEntry(
                        source_bundle="!!!", bundle_relpath="!!!", pack_count=0
                    )
                ],
                packs=[],
                warnings=[],
            )
            nm = normalize.build_name_map(
                manifest, config.PrepConfig(output_dir=str(root / "out"))
            )
            self.assertEqual(nm.entries, [])


if __name__ == "__main__":
    unittest.main()
