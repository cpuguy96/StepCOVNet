from __future__ import annotations

import dataclasses
import json
import pathlib
from unittest import mock

import pytest

from stepcovnet.e2e_eval import adversarial_audio, adversarial_audio_cli, dataset
from stepcovnet.generator import presets


def test_adversarial_audio_cli_dry_run_outputs_and_fail_on_warn(
    tmp_path: pathlib.Path,
) -> None:
    out_json = tmp_path / "adv.json"
    out_md = tmp_path / "adv.md"
    rc = adversarial_audio_cli.main(
        [
            "--dry-run",
            "--max-songs",
            "2",
            "--clip-sec",
            "0.5",
            "--transforms",
            "sync_jitter",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--fail-on-warn",
        ]
    )
    assert rc == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["dry_run"] is True
    assert out_md.is_file()

    with pytest.raises(ValueError, match="--training-index"):
        adversarial_audio_cli.main([])

    songs, _audio = adversarial_audio.build_synthetic_canary_songs(
        1, clip_sec=0.5, sample_rate=22050
    )
    with (
        mock.patch.object(
            dataset, "load_e2e_song_groups", return_value=songs, autospec=True
        ),
        pytest.raises(ValueError, match="--preset"),
    ):
        adversarial_audio_cli.main(
            ["--training-index", "data/final_data/training_index.json"]
        )

    # Preset with only default unsupported keys produces no warning.
    champ = presets.load_preset("champion")
    clean_preset = dataclasses.replace(
        champ,
        stage2=dataclasses.replace(
            champ.stage2,
            decoding={
                k: v
                for k, v in champ.stage2.decoding.items()
                if k
                not in {
                    "selection_fast_jack_penalty",
                    "selection_fast_jump_overlap_penalty",
                }
            },
        ),
    )
    dec = adversarial_audio_cli.build_preset_decoding_config(clean_preset, seed=3)
    assert dec.seed == 3

    warn_rep = {
        "schema_version": 1,
        "verdict": adversarial_audio.VERDICT_WARN,
        "suite_name": "id_canary",
        "mode": "e2e",
        "dry_run": True,
        "seed": 42,
        "n_songs": 1,
        "baseline_metrics": {
            "ev_f1_20ms": 0.9,
            "matched_hold_f1": 0.8,
            "matched_jump_f1": 0.8,
            "density_ratio": 1.0,
        },
        "thresholds": {},
        "transforms": [],
        "invariance_score": 0.5,
        "min_variant_score": 0.5,
        "worst_variant": "sync_plus_9ms",
        "breaches": ["drop"],
        "total_elapsed_s": 0.01,
    }
    with mock.patch.object(
        adversarial_audio,
        "run_adversarial_invariance_gate",
        return_value=warn_rep,
        autospec=True,
    ):
        rc_warn = adversarial_audio_cli.main(
            ["--dry-run", "--max-songs", "1", "--clip-sec", "0.5", "--fail-on-warn"]
        )
    assert rc_warn == 2
