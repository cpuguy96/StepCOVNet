from __future__ import annotations

import random
import unittest

import torch

from stepcovnet.stage1.trainers import augmentation


class AugmentationTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in augmentation.__all__))
        for sym in augmentation.__all__:
            self.assertTrue(hasattr(augmentation, sym), sym)

    def test_silence_negative_aug_and_draft_probs(self) -> None:
        inputs = {"audio": torch.ones((2, 8, 4), dtype=torch.float32)}
        slots = torch.ones((2, 8, 48), dtype=torch.float32)
        hold_slots = torch.ones((2, 8, 48), dtype=torch.float32)
        mask = torch.ones((2, 8), dtype=torch.float32)
        rng = random.Random(42)

        upd, new_slots, new_hold = augmentation.apply_silence_negative_aug_with_holds(
            inputs, slots, hold_slots, mask, rng, 1.0
        )
        assert new_hold is not None
        self.assertLess(
            float(upd["audio"].sum().item()), float(inputs["audio"].sum().item())
        )
        self.assertLess(float(new_slots.sum().item()), float(slots.sum().item()))
        self.assertLess(float(new_hold.sum().item()), float(hold_slots.sum().item()))

        upd2, new_slots2 = augmentation.apply_silence_negative_aug(
            inputs, slots, mask, random.Random(42), 0.0
        )
        self.assertIs(upd2, inputs)
        self.assertIs(new_slots2, slots)

        draft, remasked = augmentation.build_self_cond_draft_probs(
            torch.zeros((2, 8, 48), dtype=torch.float32),
            {"audio": torch.zeros((2, 8, 4), dtype=torch.float32)},
            dropout_p=0.0,
            mask_top_ratio=0.5,
        )
        self.assertEqual(draft.shape, (2, 8, 48))
        self.assertIsNotNone(remasked)

    def test_beat_grid_jitter_all_branches(self) -> None:
        from unittest import mock

        # Validation errors & early returns.
        base_inputs = {
            "audio": torch.arange(1, 2 * 4 * 4 * 2 + 1, dtype=torch.float32).reshape(
                2, 4, 4, 2
            ),
            "transient": torch.ones((2, 4, 8, 1), dtype=torch.float32),
            "beat_act": torch.ones((2, 4, 3, 1), dtype=torch.float32),
            "beat_mask": torch.tensor(
                [[True, True, True, False], [True, True, False, False]]
            ),
        }
        with self.assertRaises(ValueError):
            augmentation.apply_beat_grid_jitter_aug(base_inputs, max_frames=5)
        with self.assertRaises(ValueError):
            augmentation.apply_beat_grid_jitter_aug(
                {"audio": torch.zeros((2, 4, 4))}, max_frames=1
            )
        u0, o0 = augmentation.apply_beat_grid_jitter_aug(
            base_inputs, None, max_frames=0, training=True
        )
        self.assertIs(u0, base_inputs)
        self.assertIsNone(o0)
        u_empty, _ = augmentation.apply_beat_grid_jitter_aug(
            {"audio": torch.zeros((0, 4, 4, 2))}, max_frames=1
        )
        self.assertEqual(u_empty["audio"].shape[0], 0)

        # In-place CPU shift covering s=0, s>0, s<0, |s|>=total_frames + subslot_offsets + slots + beat_mask.
        inp_inplace = {k: v.clone() for k, v in base_inputs.items()}
        offs = torch.full((2, 4, 48), 0.1, dtype=torch.float32)
        slots = torch.zeros((2, 4, 48), dtype=torch.float32)
        slots[:, 0, 0] = 1.0
        out_ip, off_ip = augmentation.apply_beat_grid_jitter_aug(
            inp_inplace,
            offs,
            max_frames=2,
            slots=slots,
            shift_frames=torch.tensor([2, -2], dtype=torch.long),
            inplace=True,
        )
        self.assertIsNotNone(off_ip)
        self.assertEqual(out_ip["audio"].shape, (2, 4, 4, 2))

        # Large shift >= total_frames (53, 80->87, 84->87) + out-of-place CPU + s=0 + mask key fallback.
        inp_mask = {
            "audio": torch.ones((3, 2, 2, 1), dtype=torch.float32),
            "mask": torch.ones((3, 2), dtype=torch.float32),
        }
        offs_3 = torch.full((3, 2, 48), 0.1, dtype=torch.float32)
        augmentation.apply_beat_grid_jitter_aug(
            {k: v.clone() for k, v in inp_mask.items()},
            offs_3,
            max_frames=4,
            shift_frames=torch.tensor([0, 10, -10], dtype=torch.long),
            inplace=True,
        )
        augmentation.apply_beat_grid_jitter_aug(
            inp_mask,
            offs_3,
            max_frames=4,
            shift_frames=torch.tensor([0, 1, -1], dtype=torch.long),
            inplace=False,
        )
        augmentation.apply_beat_grid_jitter_aug(
            inp_mask,
            offs_3,
            max_frames=4,
            shift_frames=torch.tensor([10, -10, 0], dtype=torch.long),
            inplace=False,
        )

        # Compiled gather branch (93-101) + generator branch (210-223) + default rng (225-232)
        # + no beat_mask + no slots (279-280) + <4D aux tensor (24) + empty aux tensor (30).
        with mock.patch.object(
            augmentation.torch.compiler,
            "is_compiling",
            return_value=True,
            autospec=True,
        ):
            out_cmp, off_cmp = augmentation.apply_beat_grid_jitter_aug(
                {
                    "audio": torch.ones((2, 2, 4, 1), dtype=torch.float32),
                    "transient": torch.ones((2, 2, 4), dtype=torch.float32),
                    "beat_act": torch.ones((2, 0, 3, 1), dtype=torch.float32),
                },
                torch.zeros((2, 2, 48), dtype=torch.float32),
                max_frames=1,
                shift_frames=torch.tensor([1, -1], dtype=torch.long),
            )
        self.assertIsNotNone(off_cmp)
        self.assertEqual(out_cmp["audio"].shape, (2, 2, 4, 1))

        # Generator + default RNG + subslot_offsets with slots and no beat_mask (270->272).
        gen = torch.Generator(device="cpu").manual_seed(0)
        augmentation.apply_beat_grid_jitter_aug(
            {"audio": torch.ones((2, 2, 4, 1), dtype=torch.float32)},
            torch.zeros((2, 2, 48), dtype=torch.float32),
            max_frames=1,
            slots=torch.ones((2, 2, 48), dtype=torch.float32),
            generator=gen,
        )
        augmentation.apply_beat_grid_jitter_aug(
            {"audio": torch.ones((2, 2, 4, 1), dtype=torch.float32)},
            max_frames=1,
        )

        # Silence negative aug with beat_act, transient, teacher_probs (full + span branches).
        full_in = {
            "audio": torch.ones((2, 8, 4), dtype=torch.float32),
            "beat_act": torch.ones((2, 8, 2), dtype=torch.float32),
            "transient": torch.ones((2, 8, 2), dtype=torch.float32),
        }
        sl = torch.ones((2, 8, 48), dtype=torch.float32)
        hl = torch.ones((2, 8, 48), dtype=torch.float32)
        tp = torch.ones((2, 8, 48), dtype=torch.float32)
        mk = torch.ones((2, 8), dtype=torch.float32)
        upd_full, _, _, tp_full = augmentation.apply_silence_negative_aug_impl(
            full_in,
            sl,
            hl,
            mk,
            random.Random(0),
            1.0,
            real_beat_counts=[2, 8],
            teacher_probs=tp,
        )
        assert tp_full is not None
        self.assertIn("beat_act", upd_full)
        self.assertIn("transient", upd_full)

        # Span-only path (n_real=8, pick seed yielding rng.random() >= 0.5).
        class _SpanRng(random.Random):
            def random(self) -> float:
                return 0.9

        upd_span, _, _, tp_span = augmentation.apply_silence_negative_aug_impl(
            full_in,
            sl,
            hl,
            mk,
            _SpanRng(0),
            1.0,
            real_beat_counts=[8, 8],
            teacher_probs=tp,
        )
        assert tp_span is not None
        self.assertGreater(float(upd_span["beat_act"].sum().item()), 0.0)
        self.assertGreater(float(upd_span["transient"].sum().item()), 0.0)
