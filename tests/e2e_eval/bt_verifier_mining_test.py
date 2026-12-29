from __future__ import annotations

import json
import pathlib
import tempfile
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking, runtime
from stepcovnet.core import ood_firewall
from stepcovnet.e2e_eval import bt_verifier_mining
from stepcovnet.e2e_eval import dataset as e2e_dataset
from stepcovnet.e2e_eval import types as e2e_types
from stepcovnet.generator import (
    arrow_models,
    kind_planner_runtime,
    pack_decode,
    preset_loading,
    presets,
    selection_audio,
)
from stepcovnet.musicality import (
    bt_verifier_cli,
    verifier,
)
from stepcovnet.stage2.evaluation import sampling


def _code(row: str) -> int:
    mapping = {"0": 0, "1": 1, "2": 2, "3": 3}
    return sum(mapping[ch] * (4 ** (3 - idx)) for idx, ch in enumerate(row))


def _make_song(
    pack: str,
    song_name: str,
    *,
    difficulties: tuple[str, ...] = ("easy",),
    audio_path: str | None = None,
) -> e2e_types.E2eSongGroup:
    times = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    codes = np.array(
        [_code("2000"), _code("3000"), _code("0100"), _code("0010")], dtype=np.int64
    )
    bt = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    grid = beat_tracking.BeatGrid(
        beat_times=bt, downbeat_times=bt[::4], bpm=120.0, tracker="oracle"
    )
    charts = tuple(
        e2e_types.E2eChartGroundTruth(
            song_key=f"{pack}/{song_name}",
            normalized_id=f"{pack}_{song_name}".lower(),
            difficulty=diff,
            meter=3 + i * 3,
            gt_times_sec=times,
            gt_arrow_codes=codes,
            n_gt_beats=4,
            target_density=1.0,
            gt_beats=np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
        )
        for i, diff in enumerate(difficulties)
    )
    return e2e_types.E2eSongGroup(
        song_key=f"{pack}/{song_name}",
        normalized_id=f"{pack}_{song_name}".lower(),
        audio_path=audio_path or f"/data/{pack}/{song_name}/song.ogg",
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=charts,
    )


def _make_dummy_preset() -> presets.GenerationPreset:
    return presets.GenerationPreset(
        schema_version=1,
        name="dummy",
        version="2026.12.29",
        description="test preset",
        stage1=presets.Stage1Spec(models=(presets.ModelSpec(path="s1.pt"),)),
        stage2=presets.Stage2Spec(
            models=(presets.ModelSpec(path="s2.pt"),),
            decoding={
                "selection_temperature": 1.0,
                "selection_fast_jack_penalty": 0.5,
                "selection_fast_jack_max_ms": 140.0,
                "selection_trill_penalty": 1.0,
                "selection_cycle_penalty": 1.5,
                "selection_drum_repeat_guard": True,
                "selection_drum_repeat_jack_bonus": 0.6,
                "selection_kind_planner_jump_logodds_beta": 0.25,
            },
        ),
    )


def test_mining_config_validation_and_prescan_firewall() -> None:
    cfg = bt_verifier_mining.MiningConfig().validated()
    assert cfg.candidates_n == bt_verifier_mining.DEFAULT_CANDIDATES_N
    assert cfg.min_packs == 5

    with pytest.raises(ood_firewall.BlindOODFirewallError):
        bt_verifier_mining.MiningConfig(preset="cute_preset.json").validated()
    with pytest.raises(ValueError, match="index_paths"):
        bt_verifier_mining.MiningConfig(index_paths=()).validated()
    with pytest.raises(ValueError, match="split"):
        bt_verifier_mining.MiningConfig(split="test").validated()
    for bad_kw in (
        {"max_charts": -1},
        {"max_charts": True},
        {"candidates_n": 1},
        {"min_margin": 0.0},
        {"min_margin": float("nan")},
        {"min_margin": True},
    ):
        with pytest.raises(ValueError):
            bt_verifier_mining.MiningConfig(**bad_kw).validated()  # type: ignore[arg-type]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        nonmap = tmp_p / "nonmap.json"
        nonmap.write_text("[]", encoding="utf-8")
        bt_verifier_mining.prescan_manifest_firewall([nonmap])

        no_entries = tmp_p / "no_entries.json"
        no_entries.write_text(json.dumps({"output_dir": str(tmp_p)}), encoding="utf-8")
        bt_verifier_mining.prescan_manifest_firewall([no_entries])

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
        bt_verifier_mining.prescan_manifest_firewall([ok_idx])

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
            bt_verifier_mining.prescan_manifest_firewall([ood_idx])


def test_select_charts_round_robin() -> None:
    songs = [
        _make_song("pack_a", "s1", difficulties=("easy", "medium", "hard")),
        _make_song("pack_b", "s1", difficulties=("easy",)),
        _make_song("pack_c", "s1", difficulties=("easy", "hard")),
    ]
    assert bt_verifier_mining.select_charts_round_robin(songs, max_charts=0) == {
        "pack_a/s1": [0, 1, 2],
        "pack_b/s1": [0],
        "pack_c/s1": [0, 1],
    }
    rr_sel = bt_verifier_mining.select_charts_round_robin(songs, max_charts=4)
    assert sum(len(v) for v in rr_sel.values()) == 4
    assert set(rr_sel.keys()) == {"pack_a/s1", "pack_b/s1", "pack_c/s1"}
    over_sel = bt_verifier_mining.select_charts_round_robin(songs, max_charts=99)
    assert sum(len(v) for v in over_sel.values()) == 6


def test_guard_scopes_dup_diff_s2a_waves_and_cli() -> None:
    songs = [_make_song(f"id_pack_{i}", f"song_{i}") for i in range(5)]
    songs.append(_make_song("mizuki_s_simfiles", "excluded_song"))
    songs.append(_make_song("other_pack", "filtered_song"))

    with tempfile.TemporaryDirectory() as tmp:
        # Symlink hiding mizuki_s_simfiles inside an innocuous path.
        mz_dir = pathlib.Path(tmp) / "mizuki_s_simfiles" / "hidden"
        mz_dir.mkdir(parents=True)
        mz_audio = mz_dir / "song.ogg"
        mz_audio.write_bytes(b"")
        alias = pathlib.Path(tmp) / "innocent" / "song" / "song.ogg"
        alias.parent.mkdir(parents=True)
        alias.symlink_to(mz_audio)
        songs.append(_make_song("id_pack_alias", "hidden", audio_path=str(alias)))

        good_codes = np.array(
            [_code("2000"), _code("3000"), _code("0100"), _code("0010")], dtype=np.int64
        )
        bad_codes = np.array(
            [_code("1110"), _code("1110"), _code("1110"), _code("1110")], dtype=np.int64
        )
        times = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
        observed_guards: list[tuple[float, float, float, bool]] = []

        def _fake_decode(
            specs: list[tuple[np.ndarray, str, int, float]], **kwargs: object
        ) -> list[tuple[np.ndarray, np.ndarray]]:
            observed_guards.append(
                (
                    sampling.get_active_fast_transition_guard().fast_jack_penalty,
                    sampling.get_active_trill_guard().penalty,
                    sampling.get_active_cycle_guard().penalty,
                    sampling.get_active_drum_repeat_guard().enabled,
                )
            )
            buf = sampling.get_active_pack_logp_collector()
            if buf is not None:
                buf.clear()
            out: list[tuple[np.ndarray, np.ndarray]] = []
            for idx, _ in enumerate(specs):
                out.append((times, good_codes if idx % 2 == 0 else bad_codes))
                lp = -0.2 if idx % 2 == 0 else -1.5
                if buf is not None:
                    buf.append(
                        sampling.CandidateLogpStats(
                            mean_step_logp=lp,
                            mean_excess_logp=0.0,
                            mean_kind_logp=lp,
                            kind_cal_l1=0.05,
                        )
                    )
            return out

        s2a_calls: list[int] = []

        def _fake_s2a(
            ckpt: str | pathlib.Path,
            *,
            chart_specs: list[tuple[str, np.ndarray, int, float]],
            **kwargs: object,
        ) -> kind_planner_runtime.Stage2APackOutputs:
            s2a_calls.append(len(chart_specs))
            return kind_planner_runtime.Stage2APackOutputs(
                hold_start_probs_by_diff={"easy": np.full(4, 0.2, dtype=np.float32)},
                hold_end_probs_by_diff={"easy": np.full(4, 0.2, dtype=np.float32)},
                jump_probs_by_diff={"easy": np.full(4, 0.1, dtype=np.float32)},
                posteriors_by_diff={
                    diff: np.full((4, 5), float(m), dtype=np.float32)
                    for diff, _o, m, _td in chart_specs
                },
                kind_probs_by_diff={"easy": np.full((4, 4), 0.25, dtype=np.float32)},
            )

        fake_preloaded = selection_audio.PreloadedSelectionAudio(
            sel_pair=None, sel_ens=None, song_audio=None, song_audio_map=None
        )
        raw_gen = preset_loading.preset_generate_kwargs(_make_dummy_preset())
        with (
            mock.patch.object(
                selection_audio,
                "preload_selection_audio_for_song",
                autospec=True,
                return_value=fake_preloaded,
            ),
            mock.patch.object(
                verifier,
                "resolve_cached_musicality_audio",
                autospec=True,
                return_value=None,
            ),
            mock.patch.object(
                pack_decode,
                "decode_pack_arrows_for_onsets",
                autospec=True,
                side_effect=_fake_decode,
            ),
            mock.patch.object(
                kind_planner_runtime,
                "predict_pack_stage2a_priors_and_posteriors",
                autospec=True,
                side_effect=_fake_s2a,
            ),
            mock.patch.object(
                e2e_dataset,
                "load_e2e_song_groups",
                autospec=True,
                return_value=songs,
            ),
            mock.patch.object(
                presets,
                "load_preset",
                autospec=True,
                return_value=_make_dummy_preset(),
            ),
            mock.patch.object(
                preset_loading,
                "preset_cli_defaults",
                autospec=True,
                return_value={
                    "arrow_model_path": "s2.pt",
                    "selection_kind_planner_path": "kp.pt",
                },
            ),
            mock.patch.object(
                kind_planner_runtime,
                "resolve_kind_planner_path",
                autospec=True,
                return_value="kp.pt",
            ),
            mock.patch.object(
                runtime,
                "resolve_device",
                autospec=True,
                return_value=torch.device("cpu"),
            ),
            mock.patch.object(
                arrow_models,
                "load_arrow_models_auto",
                autospec=True,
                return_value=object(),
            ),
        ):
            # Symlinked mizuki_s_simfiles audio returns empty pairs cleanly.
            assert bt_verifier_mining.mine_song_group_pairs(
                songs[-1], [0], arrow_model=object(), decode_kwargs={}
            ) == ([], 0, 0)
            assert bt_verifier_mining.mine_song_group_pairs(
                songs[0], [], arrow_model=object(), decode_kwargs={}
            ) == ([], 0, 0)

            # Duplicate-difficulty song invokes 2 collision-free Stage-2A waves
            # (with a distinct difficulty placed into existing wave 0).
            dup_song = _make_song(
                "id_pack_dup", "s", difficulties=("easy", "easy", "medium")
            )
            bt_verifier_mining.mine_song_group_pairs(
                dup_song,
                [0, 1, 2],
                arrow_model=object(),
                decode_kwargs={},
                guard_kwargs=raw_gen,
                kind_planner_path="kp.pt",
                candidates_n=2,
            )
            assert s2a_calls == [2, 1]
            # Verify serve-time guard scopes were actually entered during decode.
            assert observed_guards[0] == (0.5, 1.0, 1.5, True)

            # Point all CLI/API calls at a tiny synthetic temp manifest so tests
            # never scan real multi-thousand-chart manifests on disk.
            synth_idx = pathlib.Path(tmp) / "tiny_training_index.json"
            synth_idx.write_text(
                json.dumps(
                    {
                        "output_dir": str(tmp),
                        "entries": [
                            {
                                "normalized_bundle": f"id_pack_{i}",
                                "audio_relpath": f"id_pack_{i}/s/song.ogg",
                                "chart_relpath": f"id_pack_{i}/s/chart.json",
                            }
                            for i in range(3)
                        ]
                        + [
                            {
                                "normalized_bundle": "mizuki_s_simfiles",
                                "audio_relpath": "mizuki_s_simfiles/s/song.ogg",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            out_json = pathlib.Path(tmp) / "mined_id_pairs.json"
            rc = bt_verifier_mining.main(
                [
                    "--out",
                    str(out_json),
                    "--preset",
                    "dummy",
                    "--index-paths",
                    str(synth_idx),
                    "--packs",
                    "id_pack_0",
                    "id_pack_1",
                    "id_pack_2",
                    "id_pack_3",
                    "id_pack_4",
                    "--candidates-n",
                    "4",
                    "--max-charts",
                    "10",
                    "--min-packs",
                    "5",
                    "--seed",
                    "7",
                ]
            )
            assert rc == 0
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            assert payload["metadata"]["n_packs"] == 5
            assert "mizuki_s_simfiles" not in payload["metadata"]["packs"]
            assert "id_pack_alias" not in payload["metadata"]["packs"]
            assert "other_pack" not in payload["metadata"]["packs"]
            xw, xl, pks, fn, wr, lr_rows = bt_verifier_cli.load_paired_dataset(out_json)
            ens, rep = bt_verifier_cli.train_pack_grouped_bt_cv(
                xw, xl, pks, fn, wr, lr_rows, n_folds=5, hidden_dim=8, epochs=5
            )
            assert ens.n_members == 5 and rep["n_packs"] == 5

            dry_out = pathlib.Path(tmp) / "dry.json"
            assert (
                bt_verifier_mining.main(
                    [
                        "--out",
                        str(dry_out),
                        "--index-paths",
                        str(synth_idx),
                        "--candidates-n",
                        "8",
                        "--dry-run",
                    ]
                )
                == 0
            )
            assert not dry_out.exists()

            no_filter_out = pathlib.Path(tmp) / "nofilter.json"
            assert (
                bt_verifier_mining.main(
                    [
                        "--out",
                        str(no_filter_out),
                        "--preset",
                        "dummy",
                        "--index-paths",
                        str(synth_idx),
                        "--candidates-n",
                        "2",
                    ]
                )
                == 0
            )
            nf = json.loads(no_filter_out.read_text(encoding="utf-8"))
            assert "mizuki_s_simfiles" not in nf["metadata"]["packs"]
            assert "id_pack_alias" not in nf["metadata"]["packs"]

            one_chart_out = pathlib.Path(tmp) / "one_chart.json"
            with pytest.raises(ValueError, match="at least 5 distinct"):
                bt_verifier_mining.mine_bt_verifier_pairs(
                    bt_verifier_mining.MiningConfig(
                        preset="dummy",
                        index_paths=(str(synth_idx),),
                        max_charts=1,
                        candidates_n=2,
                    ),
                    one_chart_out,
                )

            assert (
                bt_verifier_mining.build_parser().parse_args([]).out
                == bt_verifier_mining.DEFAULT_OUT_PATH
            )
            assert bt_verifier_mining.DEFAULT_OUT_PATH.endswith(".json")
            bad_jsonl = pathlib.Path(tmp) / "bad.jsonl"
            with pytest.raises(ValueError, match=r"expected '\.json'"):
                bt_verifier_mining.main(["--out", str(bad_jsonl), "--dry-run"])
            with pytest.raises(ValueError, match=r"expected '\.json'"):
                bt_verifier_mining.mine_bt_verifier_pairs(
                    bt_verifier_mining.MiningConfig(
                        preset="dummy",
                        index_paths=(str(synth_idx),),
                    ),
                    bad_jsonl,
                )

    # Empty decoded candidate hits _beats_for_times empty branch and skips S2A.
    empty_song = _make_song("id_pack_0", "empty_c")
    with (
        mock.patch.object(
            selection_audio,
            "preload_selection_audio_for_song",
            autospec=True,
            return_value=fake_preloaded,
        ),
        mock.patch.object(
            verifier,
            "resolve_cached_musicality_audio",
            autospec=True,
            return_value=None,
        ),
        mock.patch.object(
            pack_decode,
            "decode_pack_arrows_for_onsets",
            autospec=True,
            return_value=[
                (np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.int64))
            ],
        ),
    ):
        ep_pairs, _, _ = bt_verifier_mining.mine_song_group_pairs(
            empty_song,
            [0],
            arrow_model=object(),
            decode_kwargs={},
            kind_planner_path=None,
            candidates_n=1,
        )
        assert len(ep_pairs) == 1
        assert ep_pairs[0]["win"]["mean_step_logp"] is None
        assert ep_pairs[0]["lose"]["mean_step_logp"] is None
