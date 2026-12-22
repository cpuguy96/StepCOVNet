from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

import torch

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants, evaluation, models, trainers_eval


class _DummyWriter:
    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int]] = []

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        self.scalars.append((tag, float(value), int(step)))


def _fake_report(loss: float, acc: float) -> dict:
    return {
        "micro": {
            "loss": loss,
            "ppl": 2.0,
            "top1_acc": acc,
            "top2_acc": acc + 0.1,
            "hold_acc": 0.9,
            "step_acc": acc,
        },
        "macro": {"top1_acc": acc},
    }


class SelectionTrainersEvalTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in trainers_eval.__all__))
        for s in trainers_eval.__all__:
            self.assertTrue(hasattr(trainers_eval, s), s)

    def test_epoch_eval_checkpoint_saves_plateau_and_early_stopping(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json", audio_feature_type="none"
            ),
            model=config.SelectionModelConfig(
                model_type="ddc_lstm", lstm_units=8, lstm_layers=1
            ),
            run=config.SelectionRunConfig(
                epoch=4,
                eval_every_epochs=1,
                lr_schedule=constants.LR_SCHEDULE_PLATEAU,
                learning_rate=1e-2,
                min_lr=1e-4,
                plateau_patience=1,
                plateau_factor=0.5,
                early_stopping_patience=1,
                early_stopping_min_epochs=2,
                ema_decay=0.9,
                eval_ema_from_epoch=1,
            ),
        )
        mdl = models.build_selection_model(exp)
        opt = torch.optim.AdamW(mdl.parameters(), lr=1e-2)
        ema = runtime.ModelEMA(mdl, momentum=0.9)
        writer = _DummyWriter()
        state = trainers_eval.EpochEvalState()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp)
            # Epoch 0: improvement -> saves best.pt, best_acc.pt, best_ema.pt
            with mock.patch.object(
                evaluation,
                "evaluate_selection_charts_with_ema",
                return_value=(_fake_report(1.0, 0.5), _fake_report(0.9, 0.6)),
                autospec=True,
            ):
                ran, _ = trainers_eval.run_epoch_validation_and_checkpoints(
                    mdl,
                    mdl,
                    [],
                    exp,
                    epoch=0,
                    epoch_t0=0.0,
                    data_s=0.1,
                    gpu_s=0.2,
                    tr_total=1.2,
                    tr_ce=1.1,
                    cur_lr=1e-2,
                    target_device=torch.device("cpu"),
                    is_tpu=False,
                    out_dir=out_dir,
                    optimizer=opt,
                    writer=writer,
                    ema=ema,
                    use_dual_ema=True,
                    state=state,
                )
            self.assertTrue(ran)
            self.assertAlmostEqual(state.best_val_loss, 0.9)
            self.assertAlmostEqual(state.best_val_acc, 0.6)
            self.assertTrue((out_dir / "best.pt").is_file())
            self.assertTrue((out_dir / "best_acc.pt").is_file())
            self.assertTrue((out_dir / "best_ema.pt").is_file())
            self.assertFalse(state.stopped_early)

            # Epoch 1: worse loss & acc -> triggers LR plateau decay and early stopping.
            with mock.patch.object(
                evaluation,
                "evaluate_selection_charts_with_ema",
                return_value=(_fake_report(1.5, 0.4), _fake_report(1.4, 0.45)),
                autospec=True,
            ):
                trainers_eval.run_epoch_validation_and_checkpoints(
                    mdl,
                    mdl,
                    [],
                    exp,
                    epoch=1,
                    epoch_t0=0.0,
                    data_s=0.1,
                    gpu_s=0.2,
                    tr_total=1.3,
                    tr_ce=1.2,
                    cur_lr=1e-2,
                    target_device=torch.device("cpu"),
                    is_tpu=False,
                    out_dir=out_dir,
                    optimizer=opt,
                    writer=writer,
                    ema=ema,
                    use_dual_ema=True,
                    state=state,
                )
            self.assertAlmostEqual(float(opt.param_groups[0]["lr"]), 5e-3)
            self.assertTrue(state.stopped_early)

            # Non-eval epoch skips validation cleanly; EMA acc-only improvement skips best_ema.pt.
            exp_skip = config.SelectionExperimentConfig(
                dataset=exp.dataset,
                model=exp.model,
                run=config.SelectionRunConfig(
                    epoch=4,
                    eval_every_epochs=3,
                    ema_decay=0.9,
                    eval_ema_from_epoch=1,
                ),
            )
            ran_skip, val_s = trainers_eval.run_epoch_validation_and_checkpoints(
                mdl,
                mdl,
                [],
                exp_skip,
                epoch=1,
                epoch_t0=0.0,
                data_s=0.1,
                gpu_s=0.2,
                tr_total=1.0,
                tr_ce=1.0,
                cur_lr=1e-3,
                target_device=torch.device("cpu"),
                is_tpu=False,
                out_dir=out_dir,
                optimizer=opt,
                writer=writer,
                ema=ema,
                use_dual_ema=True,
                state=state,
            )
            self.assertFalse(ran_skip)
            self.assertEqual(val_s, 0.0)

            with mock.patch.object(
                evaluation,
                "evaluate_selection_charts_with_ema",
                return_value=(_fake_report(2.0, 0.3), _fake_report(2.0, 0.99)),
                autospec=True,
            ):
                ran_acc, _ = trainers_eval.run_epoch_validation_and_checkpoints(
                    mdl,
                    mdl,
                    [],
                    exp,
                    epoch=2,
                    epoch_t0=0.0,
                    data_s=0.1,
                    gpu_s=0.2,
                    tr_total=1.0,
                    tr_ce=1.0,
                    cur_lr=1e-3,
                    target_device=torch.device("cpu"),
                    is_tpu=False,
                    out_dir=out_dir,
                    optimizer=opt,
                    writer=writer,
                    ema=ema,
                    use_dual_ema=True,
                    state=state,
                )
            self.assertTrue(ran_acc)
            self.assertAlmostEqual(state.best_val_acc, 0.99)


if __name__ == "__main__":
    unittest.main()
