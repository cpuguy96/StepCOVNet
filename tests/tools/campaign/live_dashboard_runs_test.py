from __future__ import annotations

import unittest

from tools.campaign import live_dashboard_runs as ldr


class LiveDashboardRunsTest(unittest.TestCase):
    def test_infer_stage_from_name(self) -> None:
        self.assertEqual(
            ldr.infer_stage_from_name("stage2a_bi_conformer_s42"), "stage2a"
        )
        self.assertEqual(ldr.infer_stage_from_name("s1_axial2d_hpss88"), "stage1")
        self.assertEqual(ldr.infer_stage_from_name("k4_itgpt_drum_sim"), "stage2b")
        self.assertEqual(ldr.infer_stage_from_name("meta_stacker_slsqp"), "meta")
        self.assertEqual(ldr.infer_stage_from_name("rloo_verifier_v2"), "verifier")
        self.assertEqual(ldr.infer_stage_from_name("misc_probe"), "other")

    def test_parse_epochs_slot_f1_before_and_after_and_bad_lr(self) -> None:
        log = "\n".join(
            [
                "",
                "noise line",
                "Epoch 1: val_slot_f1_at_05 improved from 0.0 to 0.8100 (f1_max=0.8200 @ 0.45 hs_f1=0.4100 he_f1=0.2200)",
                "[ep 001/010] tr_ce=0.5500 val_loss=0.4400 lr=1.0e-04 (12.0s data=0.2s gpu=10.5s val=1.3s)",
                "[ep 002/010] tr_loss=0.4900 ema_val_loss=0.4100 val_slot_f1=0.8300(0.8400) acc=0.86 lr=bad_lr gpu=9.5s val=1.1s",
                "Epoch 2: val_slot_f1_at_05 improved to 0.8350 (f1_max=0.8450 hs_f1=0.4500 he_f1=0.2500)",
                "[ep 003/010] loss=0.4200 val_nll=0.3900 kind=0.8700 val_slot_f1=0.8500 gpu=9.0s",
                "Epoch 3: val_slot_f1_at_05 = 0.8550 (f1_max=0.8600)",
                "Epoch 4: val_slot_f1_at_05 = 0.8650 (f1_max=0.8700)",
                "[ep 004/010] gpu=8.0s",
            ]
        )
        eps = ldr.parse_epochs_from_text(log)
        self.assertEqual([e["ep"] for e in eps], [1, 2, 3, 4])
        self.assertAlmostEqual(eps[0]["slot_f1_max"], 0.82)
        self.assertAlmostEqual(eps[0]["hs_f1"], 0.41)
        self.assertAlmostEqual(eps[0]["he_f1"], 0.22)
        self.assertAlmostEqual(eps[0]["lr"], 1e-4)
        self.assertNotIn("lr", eps[1])
        self.assertAlmostEqual(eps[1]["val_metric"], 0.41)
        self.assertAlmostEqual(eps[1]["hs_f1"], 0.45)
        self.assertAlmostEqual(eps[2]["train_loss"], 0.42)
        self.assertAlmostEqual(eps[2]["slot_f1_max"], 0.86)
        self.assertNotIn("train_loss", eps[3])

    def test_analyze_overtrain_short_healthy_and_diverging(self) -> None:
        short = ldr.analyze_overtrain([{"ep": 1, "total": 10, "val_loss": 0.5}])
        self.assertFalse(short["flag"])
        self.assertEqual(short["best_ep"], 1)

        empty = ldr.analyze_overtrain([{"ep": 1, "total": 10}])
        self.assertFalse(empty["flag"])
        self.assertIsNone(empty["best_ep"])

        # Healthy cosine curve with mid-schedule bump that recovers: MUST NOT flag.
        healthy_vals = [0.50, 0.44, 0.41, 0.42, 0.43, 0.425, 0.40, 0.39, 0.385, 0.382]
        healthy = ldr.analyze_overtrain(
            [
                {"ep": i + 1, "total": 10, "val_loss": v}
                for i, v in enumerate(healthy_vals)
            ]
        )
        self.assertFalse(healthy["flag"])
        self.assertEqual(healthy["label"], "")

        # Stage-2A style monotonic overfit tail past Ep 6/20 (+0.0980).
        s2a_vals = [
            0.4368,
            0.4112,
            0.3950,
            0.3840,
            0.3780,
            0.3737,
            0.3810,
            0.3890,
            0.3980,
            0.4080,
            0.4170,
            0.4250,
            0.4310,
            0.4363,
            0.4438,
            0.4513,
            0.4592,
            0.4647,
            0.4705,
            0.4717,
        ]
        ot = ldr.analyze_overtrain(
            [{"ep": i + 1, "total": 20, "val_nll": v} for i, v in enumerate(s2a_vals)]
        )
        self.assertTrue(ot["flag"])
        self.assertTrue(ot["monotonic_tail"])
        self.assertEqual(ot["best_ep"], 6)
        self.assertAlmostEqual(ot["tail_waste_pct"], 70.0)
        self.assertIn("Best @ Ep 6/20", ot["label"])
        self.assertIn("70% overfit tail", ot["label"])
        self.assertIn("+0.0980", ot["label"])

    def test_roofline_and_summarize_run_epochs(self) -> None:
        self.assertEqual(ldr.roofline_status("stage1", "T4", None)["state"], "unknown")
        self.assertEqual(ldr.roofline_status("stage2b", "V5E1", 90.0)["state"], "ok")
        self.assertEqual(ldr.roofline_status("stage1", "T4", 70.0)["state"], "warn")
        self.assertEqual(ldr.roofline_status("stage2a", "Local", 200.0)["state"], "hot")
        self.assertEqual(ldr.roofline_status("stage2b", "L4", 50.0)["budget_s"], 65.0)

        # Single-epoch run + val_metrics fallback.
        s1 = ldr.summarize_run_epochs(
            [{"ep": 1, "total": 5, "gpu_s": 40.0}],
            {"best_val_loss": 0.1234, "best_slot_f1_max": 0.861},
            stage="stage1",
            accelerator="T4",
        )
        self.assertEqual(s1["steady_gpu_s"], 40.0)
        self.assertEqual(s1["best_val_loss"], 0.1234)
        self.assertEqual(s1["best_slot_f1"], 0.861)
        self.assertAlmostEqual(s1["eta_min"], round(4 * 40.0 / 60.0, 1))

        # Oscillating Stage-1 curve (rises/tail_steps == 0.7, max_consec_rise == 2): MUST NOT flag.
        osc = ldr.analyze_overtrain(
            [
                {"ep": i + 1, "total": 12, "val_loss": v}
                for i, v in enumerate(
                    [
                        0.14,
                        0.12,
                        0.13,
                        0.135,
                        0.131,
                        0.138,
                        0.142,
                        0.139,
                        0.145,
                        0.149,
                        0.146,
                        0.152,
                    ]
                )
            ]
        )
        self.assertFalse(osc["flag"])

        # Short strictly-rising 4-step tail (>35% waste, rises == tail_steps): flags even before 5 consec.
        short_strict = ldr.analyze_overtrain(
            [
                {"ep": i + 1, "total": 8, "val_loss": v}
                for i, v in enumerate([0.45, 0.42, 0.40, 0.38, 0.39, 0.40, 0.41, 0.42])
            ]
        )
        self.assertTrue(short_strict["flag"])

        # Exempt when primary metric (slot_f1_max / ema_acc) keeps peaking in the tail
        prim_peak = ldr.analyze_overtrain(
            [
                {"ep": i + 1, "total": 10, "val_loss": v, "ema_acc": 0.70 + i * 0.01}
                for i, v in enumerate(
                    [0.45, 0.40, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48]
                )
            ]
        )
        self.assertFalse(prim_peak["flag"])

        # Overtrain with a minor dip inside the tail (exercises cur_rise reset branch)
        bumpy_ot = ldr.analyze_overtrain(
            [
                {"ep": i + 1, "total": 10, "val_loss": v}
                for i, v in enumerate(
                    [0.45, 0.40, 0.41, 0.42, 0.415, 0.43, 0.44, 0.45, 0.46, 0.47]
                )
            ]
        )
        self.assertTrue(bumpy_ot["flag"])

        # No gpu_s & completed run with non-numeric val_metrics keys + already-present val/slot_f1.
        s2 = ldr.summarize_run_epochs(
            [{"ep": 2, "total": 2, "val_loss": 0.30, "slot_f1_05": 0.8, "acc": 0.88}],
            {"best_val_loss": "n/a", "best_slot_f1_max": None},
        )
        self.assertIsNone(s2["steady_gpu_s"])
        self.assertIsNone(s2["eta_min"])
        self.assertEqual(s2["best_acc"], 0.88)

        # Empty val_metrics with no matching numeric keys
        s_empty = ldr.summarize_run_epochs([{"ep": 1, "total": 1}], {"other": "x"})
        self.assertIsNone(s_empty["best_val_loss"])
        self.assertIsNone(s_empty["best_slot_f1"])

        # Multi-epoch run skipping warmup ep 1 for steady speed.
        s3 = ldr.summarize_run_epochs(
            [
                {"ep": 1, "total": 4, "val_loss": 0.5, "gpu_s": 120.0, "val_s": 5.0},
                {"ep": 2, "total": 4, "val_loss": 0.4, "gpu_s": 30.0, "val_s": 3.0},
                {"ep": 3, "total": 4, "val_loss": 0.35, "gpu_s": 32.0, "val_s": 3.0},
            ]
        )
        self.assertEqual(s3["steady_gpu_s"], 31.0)
        self.assertEqual(s3["eta_min"], round(1 * 34.0 / 60.0, 1))
        self.assertEqual(len(s3["sparkline"]), 3)


if __name__ == "__main__":
    unittest.main()
