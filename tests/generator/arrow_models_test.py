"""Public-API tests for stepcovnet.generator.arrow_models."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from stepcovnet.generator import arrow_models
from stepcovnet.selection import config as selection_config


class ArrowModelsTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in arrow_models.__all__))
        for sym in arrow_models.__all__:
            self.assertTrue(hasattr(arrow_models, sym), sym)

    def test_wrappers_unpack_and_device_introspection(self) -> None:
        mod = nn.Linear(4, 4)
        exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
            ),
            model=selection_config.SelectionModelConfig(),
            run=selection_config.SelectionRunConfig(),
        )
        wrap = arrow_models.SelectionArrowModelWrapper(model=mod, experiment=exp)
        pair = arrow_models.unpack_selection_arrow_model(wrap)
        assert pair is not None
        self.assertIs(pair[0], mod)
        self.assertEqual(arrow_models.model_device(wrap), torch.device("cpu"))

        ens = arrow_models.SelectionEnsembleArrowModelWrapper(
            members=(wrap, wrap), weights=(0.5, 0.5)
        )
        self.assertIs(arrow_models.unpack_selection_arrow_ensemble(ens), ens)
        self.assertEqual(arrow_models.model_device(ens), torch.device("cpu"))
        self.assertFalse(arrow_models.is_itgpt_placement_model(mod))
