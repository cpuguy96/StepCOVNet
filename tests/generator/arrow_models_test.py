from __future__ import annotations

import unittest
from unittest import mock

import pytest
import torch
from torch import nn

from stepcovnet.generator import arrow_models
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import models as selection_models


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

        # Parameterless nn.Module and non-module fall back to CPU.
        self.assertEqual(arrow_models.model_device(nn.Identity()), torch.device("cpu"))
        self.assertEqual(arrow_models.model_device(object()), torch.device("cpu"))

        # load_arrow_model_auto with explicit torch.device.
        with (
            mock.patch.object(
                selection_models,
                "is_selection_checkpoint",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                selection_models,
                "load_selection_checkpoint",
                return_value=(mod, exp, {}),
                autospec=True,
            ),
        ):
            loaded = arrow_models.load_arrow_model_auto(
                "ckpt.pt", device=torch.device("cpu")
            )
            self.assertIs(loaded.model, mod)
            loaded_one = arrow_models.load_arrow_models_auto(
                "ckpt.pt", device=torch.device("cpu")
            )
            self.assertIs(loaded_one.model, mod)
            loaded_seq1 = arrow_models.load_arrow_models_auto(
                ["ckpt.pt"], device=torch.device("cpu")
            )
            self.assertIs(loaded_seq1.model, mod)

        with pytest.raises(ValueError, match="meta_stacker_path"):
            arrow_models.load_arrow_models_auto("ckpt.pt", meta_stacker_path="meta.pt")
        with pytest.raises(ValueError, match="at least one"):
            arrow_models.load_arrow_models_auto([])
        with pytest.raises(ValueError, match="meta_stacker_path"):
            arrow_models.load_arrow_models_auto(
                ["ckpt.pt"], meta_stacker_path="meta.pt"
            )
        with pytest.raises(ValueError, match="blend_mode"):
            arrow_models.load_arrow_models_auto(["a.pt", "b.pt"], blend_mode="bad_mode")
