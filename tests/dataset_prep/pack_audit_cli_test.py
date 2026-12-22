from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
import unittest.mock

from stepcovnet.dataset_prep import pack_audit, pack_audit_cli


class PackAuditCliTest(unittest.TestCase):
    def test_main_prints_summary_and_writes_optional_report(self) -> None:
        stats = [
            pack_audit.PackSyncStats(
                bundle="pack_a",
                n_songs_total=2,
                n_songs_kept=2,
                n_songs_rejected=0,
                median_flux_peak_ms=9.1,
                iqr_flux_peak_ms=1.2,
                sync_classification="itg2_minus9ms",
                shifted_to_null=True,
            ),
            pack_audit.PackSyncStats(
                bundle="pack_b",
                n_songs_total=1,
                n_songs_kept=0,
                n_songs_rejected=1,
                median_flux_peak_ms=None,
                iqr_flux_peak_ms=None,
                sync_classification="insufficient_data",
                shifted_to_null=False,
            ),
        ]
        songs = [
            pack_audit.SongAuditResult(
                bundle="pack_a",
                song_id="s1",
                title="S1",
                artist="A1",
                source_sr=44100,
                hf_ratio_db=-10.0,
                flux_peak_ms=9.1,
                n_charts=1,
                min_meter=8,
                max_meter=8,
                rejected_reasons=(),
            )
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            clean_idx = root / "clean.json"
            report_p = root / "report.json"
            with unittest.mock.patch(
                "stepcovnet.dataset_prep.pack_audit_cli.pack_audit.audit_prepared_corpus_packs",
                return_value=(stats, songs),
                autospec=True,
            ) as mocked:
                rc = pack_audit_cli.main(
                    [
                        "--data_root",
                        str(root),
                        "--protected_roots",
                        str(root / "prot"),
                        "--apply_sync_shift",
                        "--output_clean_index",
                        str(clean_idx),
                        "--report_json",
                        str(report_p),
                    ]
                )
            self.assertEqual(rc, 0)
            mocked.assert_called_once()
            payload = json.loads(report_p.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["packs"]), 2)
            self.assertEqual(len(payload["songs"]), 1)

            with unittest.mock.patch(
                "stepcovnet.dataset_prep.pack_audit_cli.pack_audit.audit_prepared_corpus_packs",
                return_value=(stats, songs),
                autospec=True,
            ):
                self.assertEqual(pack_audit_cli.main(["--data_root", str(root)]), 0)
