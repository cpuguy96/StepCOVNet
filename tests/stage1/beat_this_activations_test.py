from __future__ import annotations

import json
import pathlib
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.baselines.ddcl import config as ddcl_config
from stepcovnet.beat_tracking.beat_this import extract_cli as beat_this_extract_cli
from stepcovnet.beat_tracking.beat_this import model as beat_this_model
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import dataset_charts
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import eval as slot48_eval
from stepcovnet.slot48 import features as ddcl_features
from stepcovnet.stage1 import config, constants, datasets, trainers
from stepcovnet.stage1.models.baselines import itgpt as models


class _DummySpect(torch.nn.Module):
    """Minimal spectrogram stub returning fixed-length 50 Hz dummy frames."""

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """Convert 1D audio samples into a 2D ``(frames, mel)`` dummy tensor.

        Args:
            wav: 1D audio tensor.

        Returns:
            Dummy 2D float tensor of shape ``(n_frames, 8)``.
        """
        n_frames = max(1, int(wav.shape[0] // 441))
        return torch.zeros((n_frames, 8), device=wav.device, dtype=torch.float32)


class _DummyBeatThis(torch.nn.Module):
    """Minimal Beat This! model stub emitting fixed beat and downbeat logits."""

    def forward(self, spect: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return synthetic beat and downbeat logits matching ``spect``.

        Args:
            spect: Spectrogram batch ``(B, T, M)``.

        Returns:
            Dictionary with ``"beat"`` and ``"downbeat"`` logit tensors.
        """
        batch, n_frames, _ = spect.shape
        beat = torch.full((batch, n_frames), 2.0, device=spect.device)
        downbeat = torch.full((batch, n_frames), -2.0, device=spect.device)
        return {"beat": beat, "downbeat": downbeat}


def _make_dummy_chart(
    n_beats: int = 8,
    *,
    feature_dim: int = 16,
    with_beat_act: bool = True,
) -> ddcl_datasets.DdclChart:
    """Create a synthetic MERT ``DdclChart`` for unit tests.

    Args:
        n_beats: Number of integer beats.
        feature_dim: MERT feature width.
        with_beat_act: Whether to populate ``beat_activations``.

    Returns:
        Synthetic :class:`DdclChart` instance.
    """
    rng = np.random.default_rng(7)
    beat_audio = rng.normal(
        size=(n_beats, constants.CNN_FRAMES_OUT, feature_dim)
    ).astype(np.float32)
    stream = np.tile(np.array([[10.0, 140.0]], dtype=np.float32), (n_beats, 1))
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    slots[::2, 0] = 1.0
    beat_act = (
        rng.uniform(0.0, 1.0, size=(n_beats, constants.CNN_FRAMES_OUT, 2)).astype(
            np.float32
        )
        if with_beat_act
        else None
    )
    return ddcl_datasets.DdclChart(
        song_key="bundle/song",
        difficulty="challenge",
        meter=10,
        beat_audio=beat_audio,
        stream=stream,
        slots=slots,
        memlen=0,
        beat_activations=beat_act,
    )


class BeatThisActivationsTest(unittest.TestCase):
    """Tests covering Beat This! activation extraction, loading, and ITGPT wiring."""

    def test_predict_frame_activations_from_waveform_and_audio(self) -> None:
        """Verify 50 Hz sigmoid probability output shape and value mapping."""
        wav = np.zeros((22050,), dtype=np.float32)
        dummy_bundle = (_DummyBeatThis().eval(), _DummySpect().eval())
        with mock.patch.object(
            beat_this_model,
            "_load_cached_bundle",
            return_value=dummy_bundle,
            autospec=True,
        ):
            probs = beat_this_model.predict_frame_activations_from_waveform(
                wav, beat_this_model.BEAT_THIS_SR, device="cpu"
            )
            with mock.patch.object(
                beat_this_model.librosa,
                "load",
                return_value=(wav, beat_this_model.BEAT_THIS_SR),
                autospec=True,
            ):
                audio_probs = beat_this_model.predict_frame_activations_from_audio(
                    "dummy.ogg", device="cpu"
                )
        self.assertEqual(probs.dtype, np.float32)
        self.assertEqual(probs.ndim, 2)
        self.assertEqual(probs.shape[1], 2)
        self.assertGreater(probs.shape[0], 0)
        np.testing.assert_allclose(probs[:, 0], 1.0 / (1.0 + np.exp(-2.0)), atol=1e-5)
        np.testing.assert_allclose(probs[:, 1], 1.0 / (1.0 + np.exp(2.0)), atol=1e-5)
        np.testing.assert_allclose(audio_probs, probs, atol=1e-6)

        with self.assertRaises(ValueError):
            beat_this_model.predict_frame_activations_from_waveform(
                np.zeros((1, 2, 3), dtype=np.float32),
                beat_this_model.BEAT_THIS_SR,
            )

    def test_resample_and_load_beat_activations(self) -> None:
        """Verify linear interpolation, zero-fill bounds, and file loading guards."""
        # 50 Hz ramp in channel 0 (time in seconds * 1.0), constant 0.5 in channel 1.
        n_frames_src = 200
        ramp = np.arange(n_frames_src, dtype=np.float32) / 50.0
        act = np.stack([ramp, np.full_like(ramp, 0.5)], axis=-1)
        beat_times = np.array([0.5, 1.5, 5.0], dtype=np.float64)
        beats = ddcl_features.beats_to_beat_activations_tensor(
            act, beat_times, n_frames=4, frame_rate=50
        )
        self.assertEqual(beats.shape, (2, 4, 2))
        self.assertEqual(beats.dtype, np.float32)
        np.testing.assert_allclose(
            beats[0, :, 0],
            np.array([0.5, 0.75, 1.0, 1.25], dtype=np.float32),
            atol=1e-5,
        )
        # Second beat extends beyond end of 4.0 s source -> out-of-range frames are 0.0.
        self.assertAlmostEqual(float(beats[1, -1, 1]), 0.0, places=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = pathlib.Path(tmpdir) / "song.ogg"
            audio_path.write_bytes(b"")
            with self.assertRaises(FileNotFoundError):
                ddcl_features.load_beat_this_activations(audio_path)

            bad_path = audio_path.with_suffix(ddcl_constants.BEAT_THIS_ACT_CACHE_SUFFIX)
            np.save(bad_path, np.zeros((10, 3), dtype=np.float32))
            with self.assertRaises(ValueError):
                ddcl_features.load_beat_this_activations(audio_path)

            np.save(bad_path, act)
            loaded = ddcl_features.load_beat_this_activations(audio_path)
            np.testing.assert_allclose(loaded, act)

    def test_config_validation_for_beat_this_cache_suffix(self) -> None:
        """Verify DDCL and ITGPT dataset configs reject invalid activation suffixes."""
        with self.assertRaises(ValueError):
            ddcl_config.DdclDatasetConfig(
                training_index_path="idx.json",
                use_beat_this_activations=True,
                beat_this_cache_suffix="bad_suffix.txt",
            )
        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(
                training_index_path="idx.json",
                use_beat_this_activations=True,
                beat_this_cache_suffix="no_dot.npy",
            )
        valid = config.ItgptDatasetConfig(
            training_index_path="idx.json",
            use_beat_this_activations=True,
        )
        self.assertTrue(valid.use_beat_this_activations)
        self.assertEqual(
            valid.beat_this_cache_suffix, ddcl_constants.BEAT_THIS_ACT_CACHE_SUFFIX
        )

    def test_corrupt_chart_audio_syncs_beat_activations(self) -> None:
        """Verify zeros and beat shuffle corruptions transform beat_activations too."""
        chart = _make_dummy_chart(n_beats=12, with_beat_act=True)
        assert chart.beat_activations is not None
        zeroed = slot48_eval.corrupt_chart_audio(chart, "zeros", seed=42)
        assert zeroed.beat_activations is not None
        self.assertEqual(float(np.abs(zeroed.beat_activations).sum()), 0.0)

        shuffled = slot48_eval.corrupt_chart_audio(chart, "shuffle", seed=42)
        assert shuffled.beat_activations is not None
        rng = np.random.default_rng(42)
        expected_order = rng.permutation(chart.n_beats)
        np.testing.assert_allclose(
            shuffled.beat_activations, chart.beat_activations[expected_order]
        )

    def test_pack_chart_model_zero_init_grad_and_silence_aug(self) -> None:
        """Verify packing, exact zero-init baseline parity, gradient flow, and aug."""
        runtime.set_seed(0)
        chart_with = _make_dummy_chart(n_beats=8, feature_dim=16, with_beat_act=True)
        chart_without = _make_dummy_chart(
            n_beats=8, feature_dim=16, with_beat_act=False
        )
        max_beats = constants.CHUNK_ALIGN
        inputs_with, slots_t, mask_t = datasets.pack_chart_tensors(
            chart_with, max_beats=max_beats, difficulty_source="density"
        )
        inputs_without, _, _ = datasets.pack_chart_tensors(
            chart_without, max_beats=max_beats, difficulty_source="density"
        )
        self.assertIn("beat_act", inputs_with)
        self.assertNotIn("beat_act", inputs_without)
        self.assertEqual(
            tuple(inputs_with["beat_act"].shape),
            (1, max_beats, constants.CNN_FRAMES_OUT, 2),
        )
        self.assertEqual(float(inputs_with["beat_act"][0, 8:].abs().sum().item()), 0.0)

        runtime.set_seed(11)
        base_model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=max_beats,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=16,
            use_beat_this_activations=False,
        ).eval()
        act_model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=max_beats,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=16,
            use_beat_this_activations=True,
        ).eval()
        act_model.load_state_dict(base_model.state_dict(), strict=False)
        self.assertTrue(act_model.model_config()["use_beat_this_activations"])
        assert act_model.beat_act_proj is not None
        self.assertEqual(float(act_model.beat_act_proj.weight.abs().sum().item()), 0.0)

        with torch.no_grad():
            base_logits = base_model.forward_logits(inputs_without)
            act_logits = act_model.forward_logits(inputs_with)
            no_act_logits = act_model.forward_logits(inputs_without)
        torch.testing.assert_close(act_logits, base_logits, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(no_act_logits, base_logits, atol=1e-6, rtol=1e-6)

        act_model.train()
        criterion = models.ItgptPlacementLoss()
        loss = criterion(act_model.forward_logits(inputs_with), slots_t, mask_t)
        loss.backward()
        assert act_model.beat_act_proj.weight.grad is not None
        self.assertGreater(
            float(act_model.beat_act_proj.weight.grad.abs().sum().item()), 0.0
        )

        # Silence-negative augmentation must zero both audio and beat_act on full & span.
        # Full-chart zeroing (rng.random() < prob and second < 0.5).
        rng_full = random.Random(0)
        # Ensure first two draws trigger aug and choose full-chart path cleanly.
        with mock.patch.object(
            rng_full, "random", side_effect=[0.0, 0.0], autospec=True
        ):
            aug_in, aug_slots = trainers._apply_silence_negative_aug(
                inputs_with, slots_t, mask_t, rng_full, 0.5
            )
        self.assertEqual(float(aug_in["beat_act"].abs().sum().item()), 0.0)
        self.assertEqual(float(aug_in["audio"].abs().sum().item()), 0.0)
        self.assertEqual(float(aug_slots.abs().sum().item()), 0.0)

        # Partial-span zeroing (beat 0..4).
        rng_span = random.Random(0)
        with (
            mock.patch.object(
                rng_span, "random", side_effect=[0.0, 0.9, 0.0], autospec=True
            ),
            mock.patch.object(rng_span, "randint", return_value=4, autospec=True),
        ):
            span_in, _ = trainers._apply_silence_negative_aug(
                inputs_with, slots_t, mask_t, rng_span, 0.5
            )
        self.assertEqual(float(span_in["beat_act"][:, :4].abs().sum().item()), 0.0)
        self.assertGreater(float(span_in["beat_act"][:, 4:8].abs().sum().item()), 0.0)

    def test_extract_cli_output_path_validation(self) -> None:
        """Verify CLI parser defaults and cache suffix validation."""
        args = beat_this_extract_cli.build_parser().parse_args(
            ["--training_index", "idx.json"]
        )
        self.assertEqual(args.cache_suffix, ddcl_constants.BEAT_THIS_ACT_CACHE_SUFFIX)
        out = beat_this_extract_cli.output_path(
            "/tmp/song.ogg", cache_suffix=args.cache_suffix
        )
        self.assertEqual(out, pathlib.Path("/tmp/song.beat_this_act.npy"))
        with self.assertRaises(ValueError):
            beat_this_extract_cli.output_path(
                "/tmp/song.ogg", cache_suffix="invalid.npy"
            )

    def test_single_channel_beat_this_selection(self) -> None:
        """Verify 1-channel downbeat/beat config, masking, and round-trip."""
        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(
                training_index_path="idx.json",
                use_beat_this_activations=True,
                beat_this_channels="invalid",
            )
        for mode in constants.BEAT_THIS_CHANNEL_MODES:
            cfg = config.ItgptDatasetConfig(
                training_index_path="idx.json",
                use_beat_this_activations=True,
                beat_this_channels=mode,
            )
            self.assertEqual(cfg.beat_this_channels, mode)

        runtime.set_seed(5)
        chart = _make_dummy_chart(n_beats=8, feature_dim=16, with_beat_act=True)
        inputs_db, _, _ = datasets.pack_chart_tensors(
            chart, max_beats=constants.CHUNK_ALIGN, difficulty_source="density"
        )
        downbeat_model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=constants.CHUNK_ALIGN,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=16,
            use_beat_this_activations=True,
            beat_this_channels="downbeat",
        ).eval()
        assert downbeat_model.beat_act_proj is not None
        self.assertEqual(downbeat_model.beat_act_proj.in_features, 1)
        self.assertEqual(
            downbeat_model.model_config()["beat_this_channels"], "downbeat"
        )
        with torch.no_grad():
            downbeat_model.beat_act_proj.weight.fill_(0.25)
            perturbed_ch0 = dict(inputs_db)
            perturbed_ch0["beat_act"] = inputs_db["beat_act"].clone()
            perturbed_ch0["beat_act"][..., 0] += 5.0
            perturbed_ch1 = dict(inputs_db)
            perturbed_ch1["beat_act"] = inputs_db["beat_act"].clone()
            perturbed_ch1["beat_act"][..., 1] += 5.0
            out_ref = downbeat_model.forward_logits(inputs_db)
            out_ch0 = downbeat_model.forward_logits(perturbed_ch0)
            out_ch1 = downbeat_model.forward_logits(perturbed_ch1)
        torch.testing.assert_close(out_ch0, out_ref, atol=1e-6, rtol=1e-6)
        self.assertGreater(float((out_ch1 - out_ref).abs().max().item()), 1e-3)

        beat_model = models.build_itgpt_placement_model(
            d_model=32,
            n_heads=4,
            n_enc_layers=1,
            dropout_rate=0.0,
            max_beats=constants.CHUNK_ALIGN,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=16,
            use_beat_this_activations=True,
            beat_this_channels="beat",
        ).eval()
        assert beat_model.beat_act_proj is not None
        self.assertEqual(beat_model.beat_act_proj.in_features, 1)
        with torch.no_grad():
            beat_model.beat_act_proj.weight.fill_(0.25)
            out_b_ref = beat_model.forward_logits(inputs_db)
            out_b_ch0 = beat_model.forward_logits(perturbed_ch0)
            out_b_ch1 = beat_model.forward_logits(perturbed_ch1)
        torch.testing.assert_close(out_b_ch1, out_b_ref, atol=1e-6, rtol=1e-6)
        self.assertGreater(float((out_b_ch0 - out_b_ref).abs().max().item()), 1e-3)

    def test_shared_beat_activations_cached_once_per_song_in_lazy_dual_ssl(
        self,
    ) -> None:
        """Verify .beat_this_act.npy loads once per song and stays in RAM across batches."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            song_dir = root / "pack" / "song_a"
            song_dir.mkdir(parents=True)
            bpm = 120.0
            beat_sec = 60.0 / bpm
            n_beats = 4
            audio_path = song_dir / "audio.wav"
            audio_path.write_bytes(b"RIFF")
            n_frames_src = int((n_beats + 1) * beat_sec * 100) + 5
            np.save(
                audio_path.with_suffix(".mert.npy"),
                np.ones((n_frames_src, 4), dtype=np.float16),
            )
            np.save(
                audio_path.with_suffix(".muq.npy"),
                np.ones((n_frames_src, 4), dtype=np.float16),
            )
            np.save(
                audio_path.with_suffix(".beat_this_act.npy"),
                np.full((200, 2), 0.4, dtype=np.float32),
            )
            times = [0.0, 0.5 * beat_sec, 1.0 * beat_sec, 3.0 * beat_sec]
            arrow_rows = ["1000", "0100", "0010", "0001"]
            parsed_charts = [
                prep_models.ParsedChart(
                    summary=prep_models.ChartSummary(
                        stepstype="dance-single",
                        difficulty=diff,
                        difficulty_kind="standard",
                        meter=meter,
                        chart_name="",
                        credit="test",
                        num_steps=len(times),
                    ),
                    times_sec=times,
                    arrow_rows=arrow_rows,
                    column_codes=[64] * len(times),
                )
                for diff, meter in (("easy", 4), ("hard", 8))
            ]
            pack = prep_models.ParsedSongPack(
                schema_version=prep_constants.SCHEMA_VERSION,
                normalized_bundle="pack",
                normalized_id="song_a",
                source_pack_relpath="pack",
                source_simfile="song_a.sm",
                metadata=prep_models.SimfileMetadata(
                    title="Song A",
                    artist="Test",
                    subtitle="",
                    music_filename="audio.wav",
                    offset_sec=0.0,
                    initial_bpm=bpm,
                    bpm_segments=[prep_models.BpmSegment(start_beat=0.0, bpm=bpm)],
                    selectable=True,
                ),
                charts=parsed_charts,
                default_chart_index=0,
                available_charts=[],
                audio_filename="audio.wav",
                audio_source="music_tag",
                audio_resolved_relpath="pack/song_a/audio.wav",
                warnings=[],
            )
            (song_dir / "song_a.chart.json").write_text(
                json.dumps(pack.as_dict()), encoding="utf-8"
            )
            entries = [
                training_index.TrainingIndexEntry(
                    split=training_index.SPLIT_TRAIN,
                    normalized_bundle="pack",
                    normalized_id="song_a",
                    chart_index=c_idx,
                    output_relpath="pack/song_a",
                    difficulty=c_blk.summary.difficulty,
                    meter=c_blk.summary.meter,
                    num_steps=c_blk.summary.num_steps,
                    audio_relpath="pack/song_a/audio.wav",
                    chart_relpath="pack/song_a/song_a.chart.json",
                )
                for c_idx, c_blk in enumerate(parsed_charts)
            ]
            idx_path = root / "training_index.json"
            training_index.save_training_index(
                training_index.TrainingIndex(
                    schema_version=prep_constants.SCHEMA_VERSION,
                    output_dir=str(root),
                    split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                    split_seed=42,
                    val_fraction=0.1,
                    created_at="2026-12-07T00:00:00Z",
                    counts=training_index.counts_from_entries(entries),
                    entries=entries,
                ),
                idx_path,
            )
            cfg = config.ItgptDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                max_beats=constants.CHUNK_ALIGN,
                audio_feature_type="mert",
                n_frames_per_beat=48,
                mert_cache_suffix=".mert.npy",
                secondary_mert_cache_suffix=".muq.npy",
                lazy_mert_cache_size=4,
                mert_cache_dtype=ddcl_constants.MERT_CACHE_DTYPE_FLOAT16,
                use_beat_this_activations=True,
            )
            with mock.patch.object(
                dataset_charts.features,
                "load_beat_this_activations",
                wraps=dataset_charts.features.load_beat_this_activations,
                autospec=True,
            ) as mock_load_act:
                charts = datasets.load_split_charts(cfg, "train")
                self.assertEqual(mock_load_act.call_count, 1)
                self.assertEqual(len(charts), 2)
                assert charts[0].beat_activations is not None
                assert charts[1].beat_activations is not None
                self.assertFalse(charts[0].beat_activations.flags.writeable)
                inputs, _, _ = datasets.pack_charts_tensors(
                    charts, max_beats=constants.CHUNK_ALIGN
                )
                self.assertIn("beat_act", inputs)
                self.assertEqual(
                    tuple(inputs["beat_act"].shape),
                    (2, constants.CHUNK_ALIGN, 48, 2),
                )
                self.assertEqual(mock_load_act.call_count, 1)
