from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.selection import config, constants
from stepcovnet.selection.datasets import chart


def _make_tiny_chart(
    n_steps: int = 8,
    *,
    with_audio: bool = True,
    mert_dim: int = 8,
    song_key: str = "pack/song_0",
) -> chart.SelectionChart:
    codes = np.array([1, 4, 16, 64, 1, 16, 4, 65][:n_steps], dtype=np.int64)
    if n_steps > 8:
        codes = np.resize(np.array([1, 4, 16, 64], dtype=np.int64), n_steps)
    beats = np.arange(n_steps, dtype=np.float64) * 0.5
    times = beats * 0.5 + 0.1
    dp = np.zeros(n_steps, dtype=np.float32)
    dn = np.zeros(n_steps, dtype=np.float32)
    if n_steps > 1:
        diffs = np.diff(beats).astype(np.float32)
        dp[1:] = diffs
        dn[:-1] = diffs
    song_audio = (
        np.arange(120 * mert_dim, dtype=np.float32).reshape(120, mert_dim) / 100.0
    )
    loader = (lambda: song_audio) if with_audio else None
    return chart.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=9,
        bpm=120.0,
        density=2.0,
        times_sec=times,
        beats=beats,
        arrow_codes=codes,
        delta_beat_prev=dp,
        delta_beat_next=dn,
        beat_phase=np.mod(beats, 1.0).astype(np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="fake.ogg",
        _song_audio_loader=loader,
    )


class SelectionDatasetsChartTest(unittest.TestCase):
    def test_arrow_mirror_prev_tokens_and_load_song_audio(self) -> None:
        ch_no_aud = _make_tiny_chart(with_audio=False)
        self.assertEqual(ch_no_aud.n_steps, 8)
        self.assertIsNone(ch_no_aud.load_song_audio())

        codes_m0 = ch_no_aud.get_mirrored_arrow_codes(0)
        self.assertIs(ch_no_aud.get_mirrored_arrow_codes(0), codes_m0)
        codes_m1 = ch_no_aud.get_mirrored_arrow_codes(1)
        self.assertFalse(codes_m1.flags.writeable)
        np.testing.assert_array_equal(
            codes_m1, constants.MIRROR_TABLES[1, ch_no_aud.arrow_codes]
        )

        prev0 = ch_no_aud.get_mirrored_prev_tokens(0)
        self.assertIs(ch_no_aud.get_mirrored_prev_tokens(0), prev0)
        self.assertFalse(prev0.flags.writeable)
        self.assertEqual(int(prev0[0]), constants.START_TOKEN_ID)
        np.testing.assert_array_equal(prev0[1:], codes_m0[:-1])

        empty_ch = _make_tiny_chart(n_steps=0, with_audio=False)
        self.assertEqual(empty_ch.get_mirrored_prev_tokens(0).shape, (0,))

        one_ch = _make_tiny_chart(n_steps=1, with_audio=False)
        np.testing.assert_array_equal(
            one_ch.get_mirrored_prev_tokens(0), np.array([constants.START_TOKEN_ID])
        )

    def test_cached_audio_derived_accessors_and_corruption_paths(self) -> None:
        ch = _make_tiny_chart(n_steps=8, with_audio=True, mert_dim=8)
        self.assertIsNotNone(ch.load_song_audio())

        acc_clean = ch.get_mert_accent_features(radius=2)
        self.assertIs(ch.get_mert_accent_features(radius=2), acc_clean)
        self.assertFalse(acc_clean.flags.writeable)
        acc_zeros = ch.get_mert_accent_features(
            radius=2, audio_corruption=constants.GROUNDING_ZEROS
        )
        np.testing.assert_array_equal(acc_zeros, 0.0)

        idx_clean = ch.get_motif_index(min_lag_beats=1.0, min_sim=0.0, top_k=2)
        self.assertIs(
            ch.get_motif_index(min_lag_beats=1.0, min_sim=0.0, top_k=2), idx_clean
        )
        idx_zeros = ch.get_motif_index(
            min_lag_beats=1.0,
            min_sim=0.0,
            top_k=2,
            fallback_min_lag_beats=0.5,
            audio_corruption=constants.GROUNDING_ZEROS,
        )
        self.assertEqual(idx_zeros.match_idx.shape, (8,))

        s2n_clean = ch.get_sustain_to_next_features(radius=2)
        self.assertIs(ch.get_sustain_to_next_features(radius=2), s2n_clean)
        self.assertFalse(s2n_clean.flags.writeable)
        s2n_shuf = ch.get_sustain_to_next_features(
            radius=2, audio_corruption=constants.GROUNDING_SHUFFLE, corruption_seed=5
        )
        self.assertEqual(s2n_shuf.shape, s2n_clean.shape)

        pooled_clean = ch.get_ddcl_mert_pooled(radius=2)
        self.assertIs(ch.get_ddcl_mert_pooled(radius=2), pooled_clean)
        self.assertFalse(pooled_clean.flags.writeable)
        self.assertEqual(pooled_clean.shape, (8, 2, 8))
        pooled_zeros = ch.get_ddcl_mert_pooled(
            radius=2, audio_corruption=constants.GROUNDING_ZEROS
        )
        np.testing.assert_array_equal(pooled_zeros, 0.0)
        np.testing.assert_array_equal(
            ch.get_step_mert_attack_sustain(radius=2), pooled_clean
        )

    def test_motif_v3_candidates_cache_and_chart_sampling_weights(self) -> None:
        ch = _make_tiny_chart(n_steps=8, with_audio=True, mert_dim=8)
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type="mert",
            audio_radius=2,
            use_motif_input=True,
            motif_version=3,
            motif_top_k=2,
            motif_min_lag_beats=1.0,
            motif_min_sim=0.0,
            motif_fallback_min_lag_beats=0.5,
            use_motif_v3_prev_cont=True,
            use_motif_v3_rhythm_context=True,
        )
        cf, ct, cv = ch.get_motif_v3_candidates(ds_cfg, mirror_mode=0)
        self.assertIs(ch.get_motif_v3_candidates(ds_cfg, mirror_mode=0)[0], cf)
        self.assertEqual(cf.shape[:2], (8, 4))
        self.assertEqual(ct.shape[:2], (8, 4))
        self.assertEqual(cv.shape, (8, 4))

        cf_corr, _, _ = ch.get_motif_v3_candidates(
            ds_cfg, mirror_mode=0, audio_corruption=constants.GROUNDING_ZEROS
        )
        self.assertEqual(cf_corr.shape, cf.shape)

        w = chart.chart_sampling_weights([_make_tiny_chart(2), _make_tiny_chart(6)])
        np.testing.assert_allclose(w, [0.25, 0.75], atol=1e-7)
        w_zero = chart.chart_sampling_weights(
            [
                _make_tiny_chart(0, with_audio=False),
                _make_tiny_chart(3, with_audio=False),
            ]
        )
        np.testing.assert_allclose(w_zero, [0.25, 0.75], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
