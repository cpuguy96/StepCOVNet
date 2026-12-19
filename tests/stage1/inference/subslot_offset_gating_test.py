from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from stepcovnet.beat_tracking import beat_grid
from stepcovnet.stage1 import inference
from stepcovnet.stage1 import inference as onset_models
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import loaders


class _OffsetMemberStub(nn.Module):
    """Minimal Stage-1 stub exposing ``offset_head`` and optional loss weight."""

    def __init__(
        self,
        *,
        offset_val: float,
        subslot_offset_head: bool = True,
        subslot_offset_loss_weight: float | None = None,
        run_config: dict[str, object] | None = None,
    ) -> None:
        super().__init__()
        self.n_frames_per_beat = 24
        self.max_beats = 64
        self.audio_feature_type = "mert"
        self.subslot_offset_head = bool(subslot_offset_head)
        self.offset_head = nn.Linear(4, 4) if subslot_offset_head else None
        self.offset_val = float(offset_val)
        if subslot_offset_loss_weight is not None:
            self.subslot_offset_loss_weight = float(subslot_offset_loss_weight)
        if run_config is not None:
            self.run_config = run_config

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        ref = inputs.get("audio")
        if ref is None:
            ref = inputs["beat_audio"]
        b, n_b = ref.shape[:2]
        probs = torch.full((b, n_b, 48), 0.01, dtype=torch.float32)
        probs[:, :, 12] = 0.9
        return probs

    def forward_with_aux(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ref = inputs.get("audio")
        if ref is None:
            ref = inputs["beat_audio"]
        b, n_b = ref.shape[:2]
        logits = torch.full((b, n_b, 48), -4.5, dtype=torch.float32)
        logits[:, :, 12] = 3.0
        off = torch.full((b, n_b, 48), self.offset_val, dtype=torch.float32)
        return logits, {"subslot_offset": off}


def _make_grid_and_mert(n_beats: int = 4) -> tuple[beat_grid.BeatGrid, np.ndarray]:
    bt = np.arange(n_beats, dtype=np.float64) * 0.5
    grid = beat_grid.BeatGrid(
        beat_times=bt,
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_LIBROSA,
    )
    mert = np.ones((n_beats, 24, 16), dtype=np.float32) * 0.25
    return grid, mert


class SubslotOffsetGatingTest(unittest.TestCase):
    """Verify Stage-1 ``subslot_offset_head`` gating ignores untrained heads."""

    def test_load_onset_model_auto_attaches_subslot_offset_loss_weight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = pathlib.Path(tmp) / "salience_run"
            run_dir.mkdir()
            ckpt = run_dir / "best_slot_f1.pt"
            ckpt.write_bytes(b"stub")
            (run_dir / "config.json").write_text(
                json.dumps({"run": {"subslot_offset_loss_weight": 0.5}}),
                encoding="utf-8",
            )
            stub = _OffsetMemberStub(offset_val=0.25, subslot_offset_loss_weight=None)
            with (
                mock.patch.object(
                    stage1_inference,
                    "is_itgpt_checkpoint",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    loaders.itgpt_trainers,
                    "load_placement_model",
                    return_value=stub,
                    autospec=True,
                ),
            ):
                loaded = onset_models.load_onset_model_auto(ckpt, device="cpu")
            self.assertAlmostEqual(
                onset_models.resolve_member_subslot_offset_loss_weight(loaded), 0.5
            )

            run_dir_zero = pathlib.Path(tmp) / "zero_run"
            run_dir_zero.mkdir()
            ckpt_zero = run_dir_zero / "best_slot_f1.pt"
            ckpt_zero.write_bytes(b"stub")
            (run_dir_zero / "config.json").write_text(
                json.dumps({"run": {"subslot_offset_loss_weight": 0.0}}),
                encoding="utf-8",
            )
            stub_zero = _OffsetMemberStub(offset_val=0.1)
            with (
                mock.patch.object(
                    stage1_inference,
                    "is_itgpt_checkpoint",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    loaders.itgpt_trainers,
                    "load_placement_model",
                    return_value=stub_zero,
                    autospec=True,
                ),
            ):
                loaded_zero = onset_models.load_onset_model_auto(
                    ckpt_zero, device="cpu"
                )
            self.assertEqual(
                onset_models.resolve_member_subslot_offset_loss_weight(loaded_zero), 0.0
            )

    def test_ensemble_gates_offset_acc_to_trained_members_and_pack_parity(
        self,
    ) -> None:
        grid, mert = _make_grid_and_mert(4)
        trained_a = _OffsetMemberStub(offset_val=0.30, subslot_offset_loss_weight=0.5)
        trained_b = _OffsetMemberStub(
            offset_val=-0.10, run_config={"subslot_offset_loss_weight": 0.5}
        )
        untrained_c = _OffsetMemberStub(offset_val=0.45, subslot_offset_loss_weight=0.0)
        untrained_d = _OffsetMemberStub(
            offset_val=-0.45, run_config={"subslot_offset_loss_weight": 0.0}
        )
        no_head = _OffsetMemberStub(offset_val=0.99, subslot_offset_head=False)

        ens_mixed = onset_models.OnsetEnsembleModelWrapper(
            models=(trained_a, trained_b, untrained_c, untrained_d, no_head),
            weights=(0.15, 0.05, 0.35, 0.35, 0.10),
        )
        ens_trained_only = onset_models.OnsetEnsembleModelWrapper(
            models=(trained_a, trained_b),
            weights=(0.75, 0.25),
        )

        # Single-chart MERT path: untrained & no-head members do not dilute trained heads.
        times_mixed = inference.predict_itgpt_onsets_for_mert(
            "gating_song",
            mert,
            grid,
            ens_mixed,
            difficulty="Challenge",
            target_density=1.0,
            meter=10,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            subslot_offset_scale=1.0,
        )
        times_ref = inference.predict_itgpt_onsets_for_mert(
            "gating_song",
            mert,
            grid,
            ens_trained_only,
            difficulty="Challenge",
            target_density=1.0,
            meter=10,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            subslot_offset_scale=1.0,
        )
        np.testing.assert_allclose(times_mixed, times_ref, atol=1e-7)

        # Pack path matches trained-only ensemble bit-for-bit as well.
        presets = (
            onset_models.DifficultyPreset(
                name="challenge",
                meter=10,
                target_density=1.0,
                allowed_slots=onset_models.SLOTS_16TH_24TH,
            ),
        )
        with (
            mock.patch.object(
                onset_models,
                "prepare_beat_ssl_for_onset_model",
                return_value=(mert, {24: mert}, {(".mert_l2_6_10_16.npy", 24): mert}),
                autospec=True,
            ),
            mock.patch.object(
                onset_models,
                "extract_optional_spectral48",
                return_value=None,
                autospec=True,
            ),
        ):
            pack_mixed, _ = inference.predict_itgpt_pack_from_audio(
                "dummy.ogg",
                ens_mixed,
                difficulties=presets,
                beat_grid=grid,
                device=torch.device("cpu"),
                filter_silence=False,
                subslot_offset_scale=1.0,
            )
            pack_ref, _ = inference.predict_itgpt_pack_from_audio(
                "dummy.ogg",
                ens_trained_only,
                difficulties=presets,
                beat_grid=grid,
                device=torch.device("cpu"),
                filter_silence=False,
                subslot_offset_scale=1.0,
            )
        np.testing.assert_allclose(
            pack_mixed["challenge"], pack_ref["challenge"], atol=1e-7
        )

    def test_zero_weight_trained_member_and_legacy_fallback(self) -> None:
        grid, mert = _make_grid_and_mert(4)
        # Zero-weight trained member must NOT trigger filtering of active members.
        zero_wt_trained = _OffsetMemberStub(
            offset_val=0.40, subslot_offset_loss_weight=0.5
        )
        legacy_a = _OffsetMemberStub(offset_val=0.20)
        legacy_b = _OffsetMemberStub(offset_val=-0.20)

        ens_legacy = onset_models.OnsetEnsembleModelWrapper(
            models=(zero_wt_trained, legacy_a, legacy_b),
            weights=(0.0, 0.75, 0.25),
        )
        times_legacy = inference.predict_itgpt_onsets_for_mert(
            "legacy_song",
            mert,
            grid,
            ens_legacy,
            difficulty="Challenge",
            target_density=1.0,
            meter=10,
            threshold=0.5,
            max_beats=64,
            device=torch.device("cpu"),
            align_downbeat=False,
            subslot_offset_scale=1.0,
        )
        # Weighted offset = (0.75 * 0.20 + 0.25 * (-0.20)) / 1.0 = +0.10 slot.
        # Slot 12 base time = beat_t + (12 + 0.10) * (0.5 / 48).
        expected = np.array(
            [bt + 12.10 * (0.5 / 48.0) for bt in grid.beat_times[:3]],
            dtype=np.float64,
        )
        np.testing.assert_allclose(times_legacy[:3], expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
