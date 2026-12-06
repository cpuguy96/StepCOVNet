"""Mirrored fast unit tests for ``stepcovnet.ddcl.dataset_charts``."""

from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.ddcl import config, dataset_charts, datasets


class DatasetChartsModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in dataset_charts.__all__))
        for sym in dataset_charts.__all__:
            self.assertTrue(hasattr(dataset_charts, sym), msg=sym)
            self.assertTrue(hasattr(datasets, sym), msg=sym)

    def test_load_split_charts_empty_root_raises(self) -> None:
        cfg = config.DdclDatasetConfig(
            data_root="/nonexistent/ddcl_root",
            training_index_path="/nonexistent/training_index.json",
        )
        with self.assertRaises((FileNotFoundError, ValueError)):
            dataset_charts.load_split_charts(cfg, "val")
        self.assertEqual(np.zeros((2, 2)).shape, (2, 2))
