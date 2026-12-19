from __future__ import annotations

import json
import pathlib
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from stepcovnet import beat_tracking, e2e_eval, generator
from stepcovnet.dataset_prep import training_index
from stepcovnet.e2e_eval import cli as e2e_cli
from stepcovnet.e2e_eval import types as e2e_types
from stepcovnet.generator import pipeline as gen_pipeline
from stepcovnet.stage1 import beat_hmm, config, constants, trainers
from stepcovnet.stage1 import inference as onset_models
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import hmm_params
from stepcovnet.stage1.models import families as arch_families


def _make_hmm_model(
    *,
    checkpoint_path: pathlib.Path | None = None,
    with_vocab: bool = True,
    with_card: bool = True,
) -> nn.Module:
    torch.manual_seed(7)
    model = arch_families.build_arch_model(
        arch_families.ARCH_BIGLA_CONFORMER,
        d_model=16,
        n_heads=2,
        n_layers=1,
        cnn_hidden=4,
        dropout_rate=0.0,
        drop_path_rate=0.0,
        cond_dim=8,
        d_skip=8,
        audio_feature_type="mert",
        feature_dim=16,
        beat_vocab_size=(3 if with_vocab else 0),
        beat_cardinality_head=with_card,
        beat_transition_head=True,
    ).eval()
    if with_vocab:
        pats = torch.zeros((4, constants.N_SLOTS), dtype=torch.float32)
        pats[1, 0] = 1.0
        pats[2, [0, 24]] = 1.0
        pats[3, [0, 12, 24, 36]] = 1.0
        model.set_beat_vocab_patterns(pats)
    if checkpoint_path is not None:
        model.checkpoint_path = str(checkpoint_path)  # type: ignore[attr-defined]
    return model


def _simple_hmm_params() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vocab = np.zeros((4, constants.N_SLOTS), dtype=np.float64)
    vocab[1, 0] = 1.0
    vocab[2, [0, 24]] = 1.0
    vocab[3, [0, 12, 24, 36]] = 1.0
    log_uni = np.log(np.full((4,), 0.25, dtype=np.float64))
    log_trans = np.log(np.full((4, 4), 0.25, dtype=np.float64))
    return vocab, log_uni, log_trans


def _write_stage1_config_json(
    cfg_path: pathlib.Path,
    *,
    train_manifest_path: pathlib.Path,
    data_root: pathlib.Path,
) -> None:
    exp = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path=str(train_manifest_path),
            data_root=str(data_root),
            audio_feature_type="mert",
            n_frames_per_beat=24,
            mert_cache_suffix=".mert_l2_6_10_16.npy",
            secondary_mert_cache_suffix=".muq.npy",
            use_beat_this_activations=True,
            max_beats=64,
        ),
        model=config.ItgptModelConfig(),
        run=config.ItgptRunConfig(),
    )
    exp.to_json(cfg_path)


def _dummy_song_group(song_key: str, audio_path: str) -> e2e_types.E2eSongGroup:
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 2.5, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    chart = e2e_types.E2eChartGroundTruth(
        song_key=song_key,
        normalized_id=song_key.split("/")[-1],
        difficulty="challenge",
        meter=10,
        gt_times_sec=np.array([0.5, 1.0], dtype=np.float64),
        gt_arrow_codes=np.array([1, 4], dtype=np.int64),
        n_gt_beats=5,
        target_density=0.5,
        gt_beats=np.array([1.0, 2.0], dtype=np.float64),
    )
    return e2e_types.E2eSongGroup(
        song_key=song_key,
        normalized_id=song_key.split("/")[-1],
        audio_path=audio_path,
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )


class BeatHmmE2eWiringTest(unittest.TestCase):
    def setUp(self) -> None:
        hmm_params.clear_beat_hmm_params_cache()

    def tearDown(self) -> None:
        hmm_params.clear_beat_hmm_params_cache()

    def test_alpha_zero_never_mines_transitions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            ckpt = root / "s1" / "best_slot_f1.pt"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_bytes(b"ckpt")
            _write_stage1_config_json(
                ckpt.parent / "config.json",
                train_manifest_path=root / "train_idx.json",
                data_root=root,
            )
            model = _make_hmm_model(checkpoint_path=ckpt)
            ens = onset_models.OnsetEnsembleModelWrapper(
                models=(model,),
                weights=(1.0,),
                checkpoint_paths=(str(ckpt),),
            )
            songs = [
                _dummy_song_group("ood/s1", str(root / "s1.ogg")),
                _dummy_song_group("ood/s2", str(root / "s2.ogg")),
            ]
            preloaded = generator.PreloadedSelectionAudio(
                sel_pair=None,
                sel_ens=None,
                song_audio=None,
                song_audio_map=None,
            )
            mert = np.full((4, 24, 16), 0.25, dtype=np.float32)

            with (
                mock.patch.object(
                    beat_hmm,
                    "mine_transitions_for_split",
                    side_effect=AssertionError("must not mine when alpha == 0.0"),
                    autospec=True,
                ) as spy_mine,
                mock.patch.object(
                    onset_models,
                    "prepare_beat_ssl_for_onset_model",
                    return_value=(
                        mert,
                        {24: mert},
                        {(".mert_l2_6_10_16.npy", 24): mert},
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    onset_models,
                    "extract_optional_spectral48",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    onset_models,
                    "extract_optional_beat_this_act",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    beat_tracking,
                    "estimate_beats",
                    return_value=songs[0].oracle_grid,
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "preload_selection_audio_for_song",
                    return_value=preloaded,
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "decode_pack_arrows_for_onsets",
                    side_effect=lambda pack_specs, **_kw: [
                        (
                            np.asarray(spec[0], dtype=np.float64),
                            np.ones(len(spec[0]), dtype=np.int64),
                        )
                        for spec in pack_specs
                    ],
                    autospec=True,
                ),
            ):
                report = e2e_eval.evaluate_e2e_pipeline(
                    songs,
                    ens,
                    object(),
                    modes=(e2e_types.MODE_E2E, e2e_types.MODE_ORACLE_GRID),
                    decoding=e2e_types.E2eDecodingConfig(
                        s1_beat_hmm_alpha=0.0,
                        s1_beat_card_weight=0.0,
                        snap_beats=False,
                    ),
                )
            self.assertEqual(spy_mine.call_count, 0)
            self.assertEqual(report["n_songs"], 2)

            with (
                mock.patch.object(
                    beat_hmm,
                    "mine_transitions_for_split",
                    side_effect=AssertionError("must not mine when alpha == 0.0"),
                    autospec=True,
                ) as spy_mine_gen,
                mock.patch.object(
                    stage1_inference,
                    "predict_itgpt_onsets_from_audio",
                    return_value=(
                        np.array([0.5, 1.0], dtype=np.float64),
                        songs[0].oracle_grid,
                    ),
                    autospec=True,
                ),
            ):
                resolved = hmm_params.resolve_stage1_beat_hmm_params(
                    ens, s1_beat_hmm_alpha=0.0
                )
            self.assertIsNone(resolved)
            self.assertEqual(spy_mine_gen.call_count, 0)

    def test_alpha_positive_mines_train_split_once_for_e2e_eval_and_card_weight(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            train_manifest = root / "stage1_train_manifest.json"
            ckpt_0 = root / "member0" / "best_slot_f1.pt"
            ckpt_1 = root / "member1" / "best_slot_f1.pt"
            ckpt_0.parent.mkdir(parents=True, exist_ok=True)
            ckpt_1.parent.mkdir(parents=True, exist_ok=True)
            ckpt_0.write_bytes(b"m0")
            ckpt_1.write_bytes(b"m1")
            _write_stage1_config_json(
                ckpt_0.parent / "config.json",
                train_manifest_path=train_manifest,
                data_root=root,
            )
            m0 = _make_hmm_model(
                checkpoint_path=ckpt_0, with_vocab=True, with_card=True
            )
            m1 = _make_hmm_model(
                checkpoint_path=ckpt_1, with_vocab=False, with_card=False
            )
            ens = onset_models.OnsetEnsembleModelWrapper(
                models=(m0, m1),
                weights=(0.6, 0.4),
                checkpoint_paths=(str(ckpt_0), str(ckpt_1)),
            )
            songs = [
                _dummy_song_group("ood/s1", str(root / "s1.ogg")),
                _dummy_song_group("ood/s2", str(root / "s2.ogg")),
            ]
            preloaded = generator.PreloadedSelectionAudio(
                sel_pair=None,
                sel_ens=None,
                song_audio=None,
                song_audio_map=None,
            )
            mert = np.full((4, 24, 16), 0.25, dtype=np.float32)
            mined_hmm = _simple_hmm_params()

            with (
                mock.patch.object(
                    beat_hmm,
                    "mine_transitions_for_split",
                    return_value=mined_hmm,
                    autospec=True,
                ) as spy_mine,
                mock.patch.object(
                    beat_hmm,
                    "soft_forward_backward_hmm_probs",
                    wraps=beat_hmm.soft_forward_backward_hmm_probs,
                    autospec=True,
                ) as spy_hmm,
                mock.patch.object(
                    onset_models,
                    "prepare_beat_ssl_for_onset_model",
                    return_value=(
                        mert,
                        {24: mert},
                        {(".mert_l2_6_10_16.npy", 24): mert},
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    onset_models,
                    "extract_optional_spectral48",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    onset_models,
                    "extract_optional_beat_this_act",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    beat_tracking,
                    "estimate_beats",
                    return_value=songs[0].oracle_grid,
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "preload_selection_audio_for_song",
                    return_value=preloaded,
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "decode_pack_arrows_for_onsets",
                    side_effect=lambda pack_specs, **_kw: [
                        (
                            np.asarray(spec[0], dtype=np.float64),
                            np.ones(len(spec[0]), dtype=np.int64),
                        )
                        for spec in pack_specs
                    ],
                    autospec=True,
                ),
            ):
                report = e2e_eval.evaluate_e2e_pipeline(
                    songs,
                    ens,
                    object(),
                    modes=(e2e_types.MODE_E2E, e2e_types.MODE_ORACLE_GRID),
                    decoding=e2e_types.E2eDecodingConfig(
                        s1_beat_hmm_alpha=0.20,
                        s1_beat_vocab_blend_weight=0.15,
                        s1_beat_card_weight=0.10,
                        snap_beats=False,
                    ),
                )
            self.assertEqual(spy_mine.call_count, 1)
            self.assertEqual(
                spy_mine.call_args.kwargs["split"], training_index.SPLIT_TRAIN
            )
            self.assertEqual(
                spy_mine.call_args.args[0].training_index_path, str(train_manifest)
            )
            self.assertIsNotNone(spy_mine.call_args.kwargs["vocab_patterns"])
            # 2 songs x 2 modes = 4 Stage-1 HMM decodes using the single mined params.
            self.assertEqual(spy_hmm.call_count, 4)
            self.assertAlmostEqual(spy_hmm.call_args.kwargs["beat_card_weight"], 0.10)
            self.assertIsNotNone(spy_hmm.call_args.kwargs["beat_card_logits"])
            self.assertEqual(report["n_songs"], 2)

    def test_single_model_pack_and_generator_mine_once_without_value_error(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            ckpt = root / "solo" / "best_slot_f1.pt"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            model = _make_hmm_model(
                checkpoint_path=ckpt, with_vocab=True, with_card=True
            )
            trainers.save_checkpoint(model, ckpt)
            _write_stage1_config_json(
                ckpt.parent / "config.json",
                train_manifest_path=root / "train_idx.json",
                data_root=root,
            )

            loaded = onset_models.load_onset_model_auto(ckpt, device="cpu")
            self.assertEqual(getattr(loaded, "checkpoint_path", None), str(ckpt))

            mert = np.full((4, 24, 16), 0.25, dtype=np.float32)
            grid = beat_tracking.BeatGrid(
                beat_times=np.arange(0.0, 2.5, 0.5, dtype=np.float64),
                downbeat_times=np.array([0.0], dtype=np.float64),
                bpm=120.0,
                tracker="oracle",
            )
            mined_hmm = _simple_hmm_params()
            presets = (
                onset_models.DifficultyPreset(
                    name="Challenge",
                    meter=10,
                    target_density=1.0,
                    allowed_slots=onset_models.SLOTS_16TH_24TH,
                ),
            )
            with (
                mock.patch.object(
                    beat_hmm,
                    "mine_transitions_for_split",
                    return_value=mined_hmm,
                    autospec=True,
                ) as spy_mine,
                mock.patch.object(
                    beat_hmm,
                    "blend_chart_prob_predictions",
                    wraps=beat_hmm.blend_chart_prob_predictions,
                    autospec=True,
                ) as spy_blend,
                mock.patch.object(
                    onset_models,
                    "prepare_beat_ssl_for_onset_model",
                    return_value=(
                        mert,
                        {24: mert},
                        {(".mert_l2_6_10_16.npy", 24): mert},
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    onset_models,
                    "extract_optional_spectral48",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    onset_models,
                    "extract_optional_beat_this_act",
                    return_value=None,
                    autospec=True,
                ),
            ):
                onsets_by_diff, _ = stage1_inference.predict_itgpt_pack_from_audio(
                    str(root / "song.ogg"),
                    loaded,
                    difficulties=presets,
                    beat_grid=grid,
                    threshold=0.0,
                    filter_silence=False,
                    s1_beat_vocab_blend_weight=0.15,
                    s1_beat_hmm_alpha=0.20,
                    s1_beat_card_weight=0.10,
                    device="cpu",
                )
                # Second call reuses in-memory cache without re-mining.
                stage1_inference.predict_itgpt_pack_from_audio(
                    str(root / "song2.ogg"),
                    loaded,
                    difficulties=presets,
                    beat_grid=grid,
                    threshold=0.0,
                    filter_silence=False,
                    s1_beat_vocab_blend_weight=0.15,
                    s1_beat_hmm_alpha=0.20,
                    s1_beat_card_weight=0.10,
                    device="cpu",
                )
            self.assertEqual(spy_mine.call_count, 1)
            self.assertEqual(
                spy_mine.call_args.kwargs["split"], training_index.SPLIT_TRAIN
            )
            self.assertEqual(spy_blend.call_count, 2)
            self.assertGreater(onsets_by_diff["Challenge"].size, 0)

    def test_e2e_cli_and_generator_pipeline_wire_beat_hmm_params(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            val_idx = root / "ood_val_index.json"
            val_idx.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "normalized_bundle": "ood_pack",
                                "normalized_id": "song_a",
                                "difficulty": "challenge",
                                "meter": 10,
                                "audio_relpath": "song_a.ogg",
                                "split": "val",
                                "chart_index": 0,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            ckpt = root / "run_hmm" / "best_slot_f1.pt"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_bytes(b"s1")
            arrow_ckpt = root / "arrow.pt"
            arrow_ckpt.write_bytes(b"s2")
            _write_stage1_config_json(
                ckpt.parent / "config.json",
                train_manifest_path=root / "real_train_index.json",
                data_root=root,
            )
            model = _make_hmm_model(
                checkpoint_path=ckpt, with_vocab=True, with_card=True
            )
            song = _dummy_song_group("ood_pack/song_a", str(root / "song_a.ogg"))
            mined_hmm = _simple_hmm_params()
            captured_pack_kw: list[dict[str, object]] = []

            def _fake_pack(*_args: object, **kwargs: object) -> tuple[dict, object]:
                captured_pack_kw.append(dict(kwargs))
                return {
                    "challenge:10:0": np.array([0.5], dtype=np.float64)
                }, song.oracle_grid

            preloaded = generator.PreloadedSelectionAudio(
                sel_pair=None,
                sel_ens=None,
                song_audio=None,
                song_audio_map=None,
            )
            with (
                mock.patch.object(
                    stage1_inference,
                    "load_onset_model_auto",
                    return_value=model,
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "load_arrow_model_auto",
                    return_value=object(),
                    autospec=True,
                ),
                mock.patch.object(
                    e2e_eval,
                    "load_e2e_song_groups",
                    return_value=[song],
                    autospec=True,
                ),
                mock.patch.object(
                    beat_hmm,
                    "mine_transitions_for_split",
                    return_value=mined_hmm,
                    autospec=True,
                ) as spy_mine,
                mock.patch.object(
                    beat_tracking,
                    "estimate_beats",
                    return_value=song.oracle_grid,
                    autospec=True,
                ),
                mock.patch.object(
                    stage1_inference,
                    "predict_itgpt_pack_from_audio",
                    side_effect=_fake_pack,
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "preload_selection_audio_for_song",
                    return_value=preloaded,
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "decode_pack_arrows_for_onsets",
                    side_effect=lambda pack_specs, **_kw: [
                        (
                            np.asarray(spec[0], dtype=np.float64),
                            np.ones(len(spec[0]), dtype=np.int64),
                        )
                        for spec in pack_specs
                    ],
                    autospec=True,
                ),
            ):
                rc = e2e_cli.main(
                    [
                        "--training_index_paths",
                        str(val_idx),
                        "--onset_model_path",
                        str(ckpt),
                        "--arrow_model_path",
                        str(arrow_ckpt),
                        "--modes",
                        "e2e",
                        "--s1_beat_hmm_alpha",
                        "0.20",
                        "--s1_beat_vocab_blend_weight",
                        "0.15",
                        "--s1_beat_card_weight",
                        "0.10",
                        "--device",
                        "cpu",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(spy_mine.call_count, 1)
            self.assertEqual(
                spy_mine.call_args.kwargs["split"], training_index.SPLIT_TRAIN
            )
            self.assertIn("beat_hmm_params", captured_pack_kw[0])
            self.assertIs(captured_pack_kw[0]["beat_hmm_params"], mined_hmm)

            hmm_params.clear_beat_hmm_params_cache()
            model_fresh = _make_hmm_model(
                checkpoint_path=ckpt, with_vocab=True, with_card=True
            )
            gen_pack_kw: list[dict[str, object]] = []

            def _fake_gen_pack(*_args: object, **kwargs: object) -> tuple[dict, object]:
                gen_pack_kw.append(dict(kwargs))
                return {
                    "Challenge": np.array([0.5, 1.0], dtype=np.float64)
                }, song.oracle_grid

            preloaded_gen = generator.PreloadedSelectionAudio(
                sel_pair=(object(), object()),
                sel_ens=None,
                song_audio=object(),
                song_audio_map=None,
            )

            with (
                mock.patch.object(
                    beat_hmm,
                    "mine_transitions_for_split",
                    return_value=mined_hmm,
                    autospec=True,
                ) as spy_mine_gen,
                mock.patch.object(
                    stage1_inference,
                    "predict_itgpt_pack_from_audio",
                    side_effect=_fake_gen_pack,
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "preload_selection_audio_for_song",
                    return_value=preloaded_gen,
                    autospec=True,
                ),
                mock.patch.object(
                    gen_pipeline.arrow_models,
                    "unpack_selection_arrow_ensemble",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    gen_pipeline.arrow_models,
                    "unpack_selection_arrow_model",
                    return_value=(object(), object()),
                    autospec=True,
                ),
                mock.patch.object(
                    gen_pipeline.selection_audio,
                    "build_selection_chart_for_onsets",
                    side_effect=lambda onsets, **_kw: types.SimpleNamespace(
                        times_sec=onsets
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    gen_pipeline.selection_eval,
                    "generate_charts_autoregressive_batched",
                    return_value=[np.array([1, 4], dtype=np.int64)],
                    autospec=True,
                ),
                mock.patch.object(
                    gen_pipeline.selection_audio,
                    "codes_to_note_rows",
                    return_value=[("0001", "1000"), ("0002", "0100")],
                    autospec=True,
                ),
            ):
                out = generator.generate_output_data(
                    audio_path=str(root / "song_a.ogg"),
                    onset_model=model_fresh,
                    arrow_model=object(),
                    difficulties=(
                        onset_models.DifficultyPreset(
                            name="Challenge", meter=10, target_density=1.0
                        ),
                    ),
                    s1_beat_hmm_alpha=0.20,
                    s1_beat_vocab_blend_weight=0.15,
                    s1_beat_card_weight=0.10,
                )
            self.assertIn("Challenge", out.notes)
            self.assertEqual(spy_mine_gen.call_count, 1)
            self.assertEqual(
                spy_mine_gen.call_args.kwargs["split"], training_index.SPLIT_TRAIN
            )
            self.assertIs(gen_pack_kw[0]["beat_hmm_params"], mined_hmm)


if __name__ == "__main__":
    unittest.main()
