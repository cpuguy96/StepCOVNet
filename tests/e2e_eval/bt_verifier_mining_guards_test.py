from __future__ import annotations

import contextlib
import json
import pathlib
import tempfile
from unittest import mock

import pytest

from stepcovnet.core import ood_firewall
from stepcovnet.e2e_eval import bt_verifier_mining_guards
from stepcovnet.stage2.evaluation import sampling


def test_normalized_excludes_and_resolved_bundle_check() -> None:
    excludes = bt_verifier_mining_guards.normalized_excludes(["CustomPack"])
    assert "mizuki_s_simfiles" in excludes
    assert "custompack" in excludes

    with tempfile.TemporaryDirectory() as tmp:
        mz_dir = pathlib.Path(tmp) / "mizuki_s_simfiles" / "s"
        mz_dir.mkdir(parents=True)
        mz_audio = mz_dir / "song.ogg"
        mz_audio.write_bytes(b"")
        alias = pathlib.Path(tmp) / "ok_pack" / "s" / "song.ogg"
        alias.parent.mkdir(parents=True)
        alias.symlink_to(mz_audio)

        assert (
            bt_verifier_mining_guards.check_resolved_bundle_allowed(
                alias, excludes=set(excludes), context="audio"
            )
            is False
        )
        ok_audio = pathlib.Path(tmp) / "ok_pack" / "s" / "clean.ogg"
        ok_audio.write_bytes(b"")
        assert (
            bt_verifier_mining_guards.check_resolved_bundle_allowed(
                ok_audio, excludes=set(excludes), context="audio"
            )
            is True
        )


def test_prescan_manifest_firewall_blocks_ood_before_chart_reads() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        nonmap = tmp_p / "nonmap.json"
        nonmap.write_text("[]", encoding="utf-8")
        bt_verifier_mining_guards.prescan_manifest_firewall(
            [tmp_p / "missing_index.json", nonmap]
        )

        no_entries = tmp_p / "no_entries.json"
        no_entries.write_text(json.dumps({"output_dir": str(tmp_p)}), encoding="utf-8")
        bt_verifier_mining_guards.prescan_manifest_firewall([no_entries])

        no_out_dir = tmp_p / "no_out_dir.json"
        no_out_dir.write_text(
            json.dumps(
                {
                    "entries": [
                        {
                            "normalized_bundle": "id_pack_0",
                            "audio_relpath": "id_pack_0/s/song.ogg",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        bt_verifier_mining_guards.prescan_manifest_firewall([no_out_dir])

        ok_idx = tmp_p / "ok.json"
        ok_idx.write_text(
            json.dumps(
                {
                    "output_dir": str(tmp_p),
                    "entries": [
                        "skip_me",
                        {
                            "normalized_bundle": "mizuki_s_simfiles",
                            "audio_relpath": "mizuki_s_simfiles/s/song.ogg",
                        },
                        {
                            "normalized_bundle": "id_pack_0",
                            "audio_relpath": "id_pack_0/s/song.ogg",
                            "chart_relpath": "id_pack_0/s/chart.json",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        bt_verifier_mining_guards.prescan_manifest_firewall([ok_idx])

        ood_idx = tmp_p / "bad_entry.json"
        ood_idx.write_text(
            json.dumps(
                {
                    "output_dir": str(tmp_p),
                    "entries": [
                        {
                            "normalized_bundle": "id_pack_0",
                            "chart_json_relpath": "sweet3/s/chart.json",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_mining_guards.prescan_manifest_firewall([ood_idx])

        # Spoofed excluded normalized_bundle cannot bypass entry relpath OOD scan.
        spoof_idx = tmp_p / "spoof.json"
        spoof_idx.write_text(
            json.dumps(
                {
                    "output_dir": str(tmp_p / "nonexistent_portable_root"),
                    "entries": [
                        {
                            "normalized_bundle": "mizuki_s_simfiles",
                            "audio_relpath": "cute/s/song.ogg",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_mining_guards.prescan_manifest_firewall([spoof_idx])

        # Non-existent output_dir falls back to manifest parent for symlink resolution.
        ood_target_dir = tmp_p / "ood_hidden"
        ood_target_dir.mkdir()
        ood_chart = ood_target_dir / "chart.json"
        ood_chart.write_text("{}", encoding="utf-8")
        portable_dir = tmp_p / "portable"
        portable_dir.mkdir()
        link = portable_dir / "benign.json"
        link.symlink_to(ood_chart)
        portable_idx = portable_dir / "training_index.json"
        portable_idx.write_text(
            json.dumps(
                {
                    "output_dir": str(tmp_p / "missing_dir"),
                    "entries": [
                        {
                            "normalized_bundle": "id_pack_0",
                            "chart_relpath": "benign.json",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_mining_guards.prescan_manifest_firewall([portable_idx])

        # Symlink escape inside an ALREADY-cached clean parent directory must still be blocked.
        shared_dir = tmp_p / "shared_pack" / "s"
        shared_dir.mkdir(parents=True)
        (shared_dir / "clean.ogg").write_bytes(b"")
        (shared_dir / "escaped.json").symlink_to(ood_chart)
        cached_symlink_idx = tmp_p / "cached_symlink.json"
        cached_symlink_idx.write_text(
            json.dumps(
                {
                    "output_dir": str(tmp_p),
                    "entries": [
                        {
                            "normalized_bundle": "id_pack_0",
                            "audio_relpath": "shared_pack/s/clean.ogg",
                            "chart_relpath": "shared_pack/s/escaped.json",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_mining_guards.prescan_manifest_firewall([cached_symlink_idx])

        # Parent-traversal ("..") segments with a benign raw path still fall back to
        # full resolution (both passing benign targets and blocking OOD symlink targets).
        sub_dir = shared_dir / "nested"
        sub_dir.mkdir()
        benign_traversal_idx = tmp_p / "benign_traversal.json"
        benign_traversal_idx.write_text(
            json.dumps(
                {
                    "output_dir": str(sub_dir),
                    "entries": [
                        {
                            "normalized_bundle": "id_pack_0",
                            "audio_relpath": "../clean.ogg",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        bt_verifier_mining_guards.prescan_manifest_firewall([benign_traversal_idx])

        traversal_idx = tmp_p / "traversal.json"
        traversal_idx.write_text(
            json.dumps(
                {
                    "output_dir": str(sub_dir),
                    "entries": [
                        {
                            "normalized_bundle": "id_pack_0",
                            "chart_relpath": "../escaped.json",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_mining_guards.prescan_manifest_firewall([traversal_idx])

        # Symlinked intermediate directory pointing to an OOD dir must also be blocked.
        sym_pack_dir = tmp_p / "benign_parent"
        sym_pack_dir.mkdir()
        (sym_pack_dir / "alias_dir").symlink_to(ood_target_dir)
        sym_dir_idx = tmp_p / "sym_dir.json"
        sym_dir_idx.write_text(
            json.dumps(
                {
                    "output_dir": str(tmp_p),
                    "entries": [
                        {
                            "normalized_bundle": "id_pack_0",
                            "chart_relpath": "benign_parent/alias_dir/chart.json",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_mining_guards.prescan_manifest_firewall([sym_dir_idx])

        # Multi-hop symlink chain (h1 -> h2 -> ood_target_dir) must be blocked.
        (sym_pack_dir / "hop2").symlink_to(ood_target_dir)
        (sym_pack_dir / "hop1").symlink_to(sym_pack_dir / "hop2")
        hop_idx = tmp_p / "hop_chain.json"
        hop_idx.write_text(
            json.dumps(
                {
                    "output_dir": str(tmp_p),
                    "entries": [
                        {
                            "normalized_bundle": "id_pack_0",
                            "chart_relpath": "benign_parent/hop1/chart.json",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_mining_guards.prescan_manifest_firewall([hop_idx])

        # Embedded NUL must match Path.resolve() by raising ValueError (not bypassing).
        nul_idx = tmp_p / "nul_entry.json"
        nul_idx.write_text(
            json.dumps(
                {
                    "output_dir": str(tmp_p),
                    "entries": [
                        {
                            "normalized_bundle": "id_pack_0",
                            "audio_relpath": "shared_pack/s/bad\x00.ogg",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="embedded null"):
            bt_verifier_mining_guards.prescan_manifest_firewall([nul_idx])

        # ENAMETOOLONG (>255-byte component) and OSError from Path.is_symlink()
        # (e.g. PermissionError on restricted dirs; Python 3.14+ swallows ENAMETOOLONG
        # inside Path.is_symlink) must both fall back cleanly to Path.resolve().
        long_idx = tmp_p / "long_entry.json"
        long_idx.write_text(
            json.dumps(
                {
                    "output_dir": str(tmp_p),
                    "entries": [
                        {
                            "normalized_bundle": "id_pack_0",
                            "audio_relpath": f"shared_pack/s/{'a' * 300}.ogg",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        bt_verifier_mining_guards.prescan_manifest_firewall([long_idx])

        with (
            mock.patch.object(
                pathlib.Path,
                "is_symlink",
                side_effect=PermissionError("lstat denied"),
                autospec=True,
            ),
            pytest.raises(ood_firewall.BlindOODFirewallError),
        ):
            bt_verifier_mining_guards.prescan_manifest_firewall([cached_symlink_idx])

        # Windows (sys.platform == "win32") delegates directly to assert_path_allowed so
        # NTFS junctions and 8.3 short names are always fully resolved.
        with (
            mock.patch.object(bt_verifier_mining_guards.sys, "platform", "win32"),
            mock.patch.object(
                bt_verifier_mining_guards.mining_scoring,
                "assert_path_allowed",
                wraps=bt_verifier_mining_guards.mining_scoring.assert_path_allowed,
                autospec=True,
            ) as spy_allowed,
            pytest.raises(ood_firewall.BlindOODFirewallError),
        ):
            bt_verifier_mining_guards.prescan_manifest_firewall([cached_symlink_idx])
        entry_contexts = [
            call.kwargs.get("context", "") for call in spy_allowed.call_args_list
        ]
        assert "index_paths[0].entries[0].audio_relpath" in entry_contexts
        assert "index_paths[0].entries[0].chart_relpath" in entry_contexts


def test_enter_preset_guard_scopes_activates_all_serve_time_guards() -> None:
    with contextlib.ExitStack() as stack:
        bt_verifier_mining_guards.enter_preset_guard_scopes(
            stack,
            {
                "selection_fast_jack_penalty": 0.5,
                "selection_fast_jump_overlap_penalty": 0.25,
                "selection_fast_jack_max_ms": 140.0,
                "selection_fourgram_rep_penalty": 0.4,
                "selection_stream_jump_damping": 0.3,
                "selection_trill_penalty": 1.0,
                "selection_cycle_penalty": 1.5,
                "selection_kind_planner_jump_logodds_beta": 0.25,
                "selection_drum_repeat_guard": True,
                "selection_drum_repeat_jack_bonus": 0.6,
            },
        )
        assert sampling.get_active_fast_transition_guard().fast_jack_penalty == 0.5
        assert sampling.get_active_trill_guard().penalty == 1.0
        assert sampling.get_active_cycle_guard().penalty == 1.5
        assert sampling.get_active_drum_repeat_guard().enabled is True
