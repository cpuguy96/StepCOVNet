from __future__ import annotations

import dataclasses
import json
import pathlib
import types

import numpy as np
import pytest

from stepcovnet.dataset_prep import (
    acoustic_balance,
    models,
    simfile_adapter,
    simfile_parser,
    training_index,
)
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.stage1.datasets import prefetch


def test_simfile_genre_preserved_in_metadata() -> None:
    sm_text = """
#TITLE:Trap Groove;
#ARTIST:Test MC;
#GENRE:Hip-Hop / Trap;
#MUSIC:trap.ogg;
#OFFSET:0.0;
#BPMS:0.0=84.0;
#SELECTABLE:YES;
"""
    parsed = simfile_parser.parse_simfile_text(sm_text, is_ssc=False)
    assert parsed.genre == "Hip-Hop / Trap"
    meta = simfile_adapter.parse_metadata(parsed)
    assert meta.genre == "Hip-Hop / Trap"
    roundtrip = models.SimfileMetadata.from_dict(meta.as_dict())
    assert roundtrip.genre == "Hip-Hop / Trap"

    legacy = meta.as_dict()
    legacy.pop("genre")
    assert models.SimfileMetadata.from_dict(legacy).genre == ""


def test_unsupervised_acoustic_density_weights_upweight_sparse_style_without_labels() -> (
    None
):
    rng = np.random.default_rng(7)
    # 90 dense EDM-like songs clustered around axis 0, 10 sparse trap/acoustic songs around axis 1.
    edm = np.zeros((90, 16), dtype=np.float32)
    edm[:, 0] = 1.0
    edm += 0.03 * rng.standard_normal(edm.shape).astype(np.float32)

    rare = np.zeros((10, 16), dtype=np.float32)
    rare[:, 1] = 1.0
    rare += 0.03 * rng.standard_normal(rare.shape).astype(np.float32)

    emb = np.concatenate([edm, rare], axis=0)
    w = acoustic_balance.compute_acoustic_density_weights(
        emb, power=0.5, temperature=0.50, max_weight_ratio=4.0
    )
    assert w.shape == (100,)
    assert float(np.mean(w)) == pytest.approx(1.0)
    # 90/10 cluster density ratio ~9 -> sqrt(9) ~= 3.0x weight for sparse style, zero labels!
    ratio = float(np.mean(w[90:]) / np.mean(w[:90]))
    assert 2.2 <= ratio <= 3.3

    # Extreme skew respects max_weight_ratio cap cleanly.
    extreme_edm = np.repeat(edm[:1], 500, axis=0)
    extreme = np.concatenate([extreme_edm, rare[:1]], axis=0)
    w_cap = acoustic_balance.compute_acoustic_density_weights(
        extreme, power=1.0, temperature=0.50, max_weight_ratio=4.0
    )
    assert float(w_cap[-1] / w_cap[0]) == pytest.approx(4.0, rel=1e-4)

    with pytest.raises(ValueError, match="power"):
        acoustic_balance.compute_acoustic_density_weights(emb, power=1.5)


def test_stage1_acoustic_balanced_chart_weights_dedup_songs_and_audit_cli(
    tmp_path: pathlib.Path,
) -> None:
    # 4 charts of 2 dense EDM songs (same acoustic cluster) + 1 chart of 1 sparse 84 BPM song.
    edm_tr = np.zeros((4, 48, 8), dtype=np.float16)
    edm_tr[:, :, 0] = 3.0
    trap_tr = np.zeros((4, 48, 8), dtype=np.float16)
    trap_tr[:, :, 7] = 3.0

    fake_charts = [
        types.SimpleNamespace(
            song_key="pack/edm_1",
            beat_audio=np.empty((0,), dtype=np.float32),
            transient_features=edm_tr,
            bpm=160.0,
        ),
        types.SimpleNamespace(
            song_key="pack/edm_1",
            beat_audio=np.empty((0,), dtype=np.float32),
            transient_features=edm_tr,
            bpm=160.0,
        ),
        types.SimpleNamespace(
            song_key="pack/edm_2",
            beat_audio=np.empty((0,), dtype=np.float32),
            transient_features=edm_tr,
            bpm=162.0,
        ),
        types.SimpleNamespace(
            song_key="pack/edm_3",
            beat_audio=np.empty((0,), dtype=np.float32),
            transient_features=edm_tr,
            bpm=158.0,
        ),
        types.SimpleNamespace(
            song_key="pack/trap_1",
            beat_audio=np.empty((0,), dtype=np.float32),
            transient_features=trap_tr,
            bpm=84.0,
        ),
    ]
    w = prefetch.compute_acoustic_balanced_chart_weights(
        fake_charts,  # type: ignore[arg-type]
        power=0.5,
        temperature=0.15,
        max_weight_ratio=4.0,
    )
    assert w.shape == (5,)
    assert float(np.mean(w)) == pytest.approx(1.0)
    # Multi-difficulty charts of edm_1 share identical song weight.
    assert float(w[0]) == pytest.approx(float(w[1]))
    # Sparse 84 BPM trap song gets upweighted strictly over dense 160 BPM EDM cluster.
    assert float(w[4]) > float(w[0]) * 1.4

    # End-to-end audit CLI on prepared manifest + sibling .spectral48.npy sidecars.
    def _write_song(
        bundle: str, song_id: str, bpm: float, tr: np.ndarray
    ) -> training_index.TrainingIndexEntry:
        song_dir = tmp_path / bundle / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        audio_p = song_dir / f"{song_id}.ogg"
        audio_p.write_bytes(b"")
        np.save(audio_p.with_suffix(".spectral48.npy"), tr)
        pack = models.ParsedSongPack(
            schema_version=prep_constants.SCHEMA_VERSION,
            normalized_bundle=bundle,
            normalized_id=song_id,
            source_pack_relpath=f"{bundle}/{song_id}",
            source_simfile=f"{song_id}.sm",
            metadata=models.SimfileMetadata(
                title=song_id,
                artist="Artist",
                subtitle="",
                music_filename=audio_p.name,
                offset_sec=0.0,
                initial_bpm=bpm,
                bpm_segments=[models.BpmSegment(0.0, bpm)],
                selectable=True,
            ),
            charts=[],
            default_chart_index=0,
            available_charts=[],
            audio_filename=audio_p.name,
            audio_source="music_tag",
            audio_resolved_relpath=audio_p.name,
            warnings=[],
        )
        models.chart_json_path(tmp_path, bundle, song_id).write_text(
            json.dumps(pack.as_dict()), encoding="utf-8"
        )
        return training_index.TrainingIndexEntry(
            split="train",
            normalized_bundle=bundle,
            normalized_id=song_id,
            chart_index=0,
            output_relpath=f"{bundle}/{song_id}",
            difficulty="challenge",
            meter=10,
            num_steps=100,
            audio_relpath=f"{bundle}/{song_id}/{audio_p.name}",
            chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
        )

    entries = [
        _write_song("pack", "edm_a", 155.0, edm_tr),
        _write_song("pack", "edm_b", 160.0, edm_tr),
        _write_song("pack", "trap_c", 84.0, trap_tr),
    ]
    idx = training_index.TrainingIndex(
        schema_version=1,
        output_dir=str(tmp_path),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.1,
        created_at="2026-12-14T00:00:00Z",
        counts=training_index.TrainingIndexCounts(
            songs={"train": 3, "val": 0},
            rows={"train": 3, "val": 0},
        ),
        entries=entries,
    )
    idx_path = tmp_path / "training_index.json"
    idx_path.write_text(json.dumps(dataclasses.asdict(idx)), encoding="utf-8")

    report = acoustic_balance.audit_corpus_acoustic_diversity([idx_path])
    assert report.total_songs == 3
    assert report.songs_with_features == 3
    assert report.bpm_lt_100 == 1
    assert report.weight_p95_over_p05 > 1.2
    assert acoustic_balance.main(["--training_index_paths", str(idx_path)]) == 0
    assert (
        acoustic_balance.main(["--training_index_paths", str(idx_path), "--json"]) == 0
    )


def test_acoustic_balance_edge_cases(tmp_path: pathlib.Path) -> None:
    # Zero vector stays zero; 1D beat_audio / transient_features skipped gracefully.
    sig_zero = acoustic_balance.extract_song_acoustic_signature(
        beat_audio=np.zeros((2, 4), dtype=np.float32),
        transient_features=np.zeros((2, 4), dtype=np.float32),
        bpm=0.0,
    )
    assert sig_zero.shape == (14,)
    assert float(np.linalg.norm(sig_zero)) == pytest.approx(1.0)
    sig_1d = acoustic_balance.extract_song_acoustic_signature(
        beat_audio=np.ones((4,), dtype=np.float32),
        transient_features=np.ones((4,), dtype=np.float32),
        bpm=120.0,
    )
    assert sig_1d.shape == (2,)
    sig_empty_tr = acoustic_balance.extract_song_acoustic_signature(
        beat_audio=np.ones((2, 4), dtype=np.float32),
        transient_features=np.empty((0, 4), dtype=np.float32),
        bpm=120.0,
    )
    assert sig_empty_tr.shape == (6,)

    # Validation errors + degenerate inputs for compute_acoustic_density_weights.
    with pytest.raises(ValueError, match="2D"):
        acoustic_balance.compute_acoustic_density_weights(np.ones((3,)))
    with pytest.raises(ValueError, match="temperature"):
        acoustic_balance.compute_acoustic_density_weights(
            np.ones((2, 2)), temperature=0.0
        )
    with pytest.raises(ValueError, match="max_weight_ratio"):
        acoustic_balance.compute_acoustic_density_weights(
            np.ones((2, 2)), max_weight_ratio=0.5
        )
    np.testing.assert_allclose(
        acoustic_balance.compute_acoustic_density_weights(np.ones((1, 4))),
        np.ones((1,)),
    )
    np.testing.assert_allclose(
        acoustic_balance.compute_acoustic_density_weights(np.ones((3, 4))),
        np.ones((3,)),
    )

    # Missing index raises ValueError.
    with pytest.raises(ValueError, match="training_index.json"):
        acoustic_balance.audit_corpus_acoustic_diversity([tmp_path / "missing_dir"])

    # Corrupt sidecar, corrupt chart JSON, split filter, duplicate song across manifests,
    # missing chart JSON, and differing signature dims.
    def _make_entry(
        bundle: str, song_id: str, split: str
    ) -> training_index.TrainingIndexEntry:
        sdir = tmp_path / bundle / song_id
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / f"{song_id}.ogg").write_bytes(b"")
        return training_index.TrainingIndexEntry(
            split=split,
            normalized_bundle=bundle,
            normalized_id=song_id,
            chart_index=0,
            output_relpath=f"{bundle}/{song_id}",
            difficulty="hard",
            meter=8,
            num_steps=10,
            audio_relpath=f"{bundle}/{song_id}/{song_id}.ogg",
            chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
        )

    e_corrupt = _make_entry("p", "corrupt_song", "train")
    models.chart_json_path(tmp_path, "p", "corrupt_song").write_text(
        "{bad json", encoding="utf-8"
    )
    (tmp_path / "p" / "corrupt_song" / "corrupt_song.spectral48.npy").write_bytes(
        b"not npy"
    )

    e_no_chart = _make_entry("p", "no_chart", "val")
    e_ok = _make_entry("p", "ok_song", "train")
    models.chart_json_path(tmp_path, "p", "ok_song").write_text(
        json.dumps(["not_a_dict"]), encoding="utf-8"
    )
    np.save(
        tmp_path / "p" / "ok_song" / "ok_song.spectral48.npy",
        np.ones((2, 4, 3), dtype=np.float32),
    )

    e_ok2 = _make_entry("p", "ok_song_2", "train")
    models.chart_json_path(tmp_path, "p", "ok_song_2").write_text(
        json.dumps({"metadata": "not_a_dict"}), encoding="utf-8"
    )
    np.save(
        tmp_path / "p" / "ok_song_2" / "ok_song_2.spectral48.npy",
        np.ones((2, 4, 3), dtype=np.float32),
    )

    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(tmp_path),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=1,
        val_fraction=0.2,
        created_at="2026-12-14T00:00:00Z",
        counts=training_index.counts_from_entries([e_corrupt, e_no_chart, e_ok, e_ok2]),
        entries=[e_corrupt, e_no_chart, e_ok, e_ok2],
    )
    idx_path = tmp_path / "training_index.json"
    training_index.save_training_index(idx, idx_path)

    # Single-song split (val only) skips pairwise cosine similarity; duplicate ref deduplicates.
    rep_val = acoustic_balance.audit_corpus_acoustic_diversity([idx_path], split="val")
    assert rep_val.total_songs == 1
    assert rep_val.songs_with_features == 0

    rep_dup = acoustic_balance.audit_corpus_acoustic_diversity(
        [idx_path, idx_path], split="all"
    )
    assert rep_dup.total_songs == 4
    assert rep_dup.songs_with_features == 2

    # Only one song with features hits emb.shape[0] < 2 branch.
    e_single = _make_entry("q", "single_feat", "train")
    np.save(
        tmp_path / "q" / "single_feat" / "single_feat.spectral48.npy",
        np.ones((2, 4, 5), dtype=np.float32),
    )
    idx_single = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(tmp_path),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=1,
        val_fraction=0.0,
        created_at="2026-12-14T00:00:00Z",
        counts=training_index.counts_from_entries([e_single]),
        entries=[e_single],
    )
    idx_single_p = tmp_path / "idx_single.json"
    training_index.save_training_index(idx_single, idx_single_p)
    rep_single = acoustic_balance.audit_corpus_acoustic_diversity([idx_single_p])
    assert rep_single.songs_with_features == 1
    assert rep_single.mean_cosine_sim == 0.0
