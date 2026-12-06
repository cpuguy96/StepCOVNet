"""Public-API tests for stepcovnet.itgpt.arch_families.registry."""

from __future__ import annotations

import unittest

from stepcovnet.itgpt import arch_families
from stepcovnet.itgpt.arch_families import common, registry


class RegistryTest(unittest.TestCase):
    def test_public_only_all_exports_and_compat(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in registry.__all__))
        for sym in registry.__all__:
            self.assertTrue(hasattr(registry, sym), sym)
        self.assertTrue(all(not s.startswith("_") for s in arch_families.__all__))
        self.assertTrue(hasattr(arch_families, "_BaseStage1PlacementModel"))
        self.assertTrue(hasattr(arch_families, "_SelectiveSSM"))

    def test_registry_covers_all_supported_arches(self) -> None:
        self.assertEqual(
            set(registry.ARCH_REGISTRY.keys()), set(common.SUPPORTED_ARCHES)
        )
        mdl = registry.build_arch_model(
            common.ARCH_CONFORMER,
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            cond_dim=8,
            d_skip=4,
            feature_dim=16,
        )
        self.assertIsNotNone(mdl)
        with self.assertRaises(ValueError):
            registry.build_arch_model("unknown_stage1_arch")


if __name__ == "__main__":
    unittest.main()
