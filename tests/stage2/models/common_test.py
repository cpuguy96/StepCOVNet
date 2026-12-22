from __future__ import annotations

import unittest

import torch
from torch import nn

from stepcovnet.stage2 import models
from stepcovnet.stage2.models import common


class SelectionModelsCommonTest(unittest.TestCase):
    def test_facade_reexports_match_submodules(self) -> None:
        self.assertFalse(hasattr(models, "torch"))
        self.assertTrue(all(not sym.startswith("_") for sym in models.__all__))
        for sym in models.__all__:
            self.assertTrue(hasattr(models, sym), sym)

    def test_init_module_and_make_arrow_head(self) -> None:
        lin = nn.Linear(4, 8)
        conv = nn.Conv1d(4, 4, kernel_size=1)
        common._init_module(lin)
        common._init_module(conv)
        self.assertTrue(torch.equal(lin.bias, torch.zeros_like(lin.bias)))
        assert conv.bias is not None
        self.assertTrue(torch.equal(conv.bias, torch.zeros_like(conv.bias)))

        head = common._make_arrow_head(8, use_k4=False)
        self.assertIsInstance(head, nn.Linear)
        self.assertEqual(head(torch.randn(2, 8)).shape, (2, 256))

        k4_head = common._make_arrow_head(8, use_k4=True)
        self.assertEqual(k4_head(torch.randn(2, 8)).shape, (2, 256))

    def test_run_lstm_match_dtype_and_slice_helpers(self) -> None:
        lstm = nn.LSTM(4, 6, batch_first=True)
        x = torch.randn(2, 3, 4)
        out, hid = common._run_lstm(lstm, x)
        self.assertEqual(out.shape, (2, 3, 6))
        out2, _ = common._run_lstm(lstm, x, hid)
        self.assertEqual(out2.shape, (2, 3, 6))
        out3, _ = common._run_lstm(lstm, x, (hid[0].double(), hid[1].double()))
        self.assertEqual(out3.shape, (2, 3, 6))

        a = torch.ones(2, 3, dtype=torch.float32)
        self.assertIs(common._match_audio_dtype(a, torch.float32), a)
        self.assertEqual(
            common._match_audio_dtype(a, torch.float16).dtype, torch.float16
        )
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            a_f16 = torch.ones(2, 3, dtype=torch.float16)
            self.assertEqual(
                common._match_audio_dtype(a_f16, torch.float32).dtype, torch.bfloat16
            )

        t = torch.arange(12).reshape(2, 3, 2)
        self.assertEqual(
            common._select_step_slice(t, 1, keep_time_dim=False).shape, (2, 2)
        )
        self.assertEqual(
            common._select_step_slice(t, 1, keep_time_dim=True).shape, (2, 1, 2)
        )
        self.assertTrue(
            torch.equal(common._select_step_slice(t, 1, keep_time_dim=False), t[:, 1])
        )
        self.assertTrue(
            torch.equal(
                common._select_step_slice(t, torch.tensor(1), keep_time_dim=False),
                t[:, 1],
            )
        )

        self.assertIsNone(common._slice_mem_state(None, 1))
        mem = (
            torch.zeros(3, 5),
            torch.ones(3, 5),
            torch.zeros(3, 4, 5),
            torch.ones(3, 4, 5),
            torch.zeros(3, 4, dtype=torch.long),
        )
        sliced = common._slice_mem_state(mem, 2)
        assert sliced is not None
        self.assertEqual(sliced[0].shape, (2, 5))
        self.assertEqual(sliced[2].shape, (2, 4, 5))

    def test_allocate_static_kv_and_context_helpers(self) -> None:
        kv = common.allocate_static_kv_cache(
            2, 4, 0, 8, device=torch.device("cpu"), dtype=torch.float32
        )
        self.assertEqual(kv["k"].shape, (2, 4, 1, 8))
        self.assertEqual(kv["v"].shape, (2, 4, 1, 8))
        self.assertTrue(torch.equal(kv["step_of_slot"], torch.tensor([-1])))

        fake = type(
            "_FakeModel",
            (),
            {
                "use_bag_of_arrows": False,
                "token_emb": nn.Embedding(256, 6),
                "_slice_audio_aux": True,
                "audio_aux_idx": torch.tensor([0, 2], dtype=torch.long),
                "biaudio_encoder": lambda _self, x, valid_mask=None: (
                    x + (0.0 if valid_mask is None else 1.0)
                ),
            },
        )()
        toks = torch.tensor([[1, 2]])
        self.assertEqual(common.embed_selection_tokens(fake, toks).shape, (1, 2, 6))
        aux = torch.tensor([[[1.0, 9.0, 2.0]]])
        bi = common.encode_audio_rhythm_biaudio(fake, aux)
        self.assertTrue(torch.equal(bi, torch.tensor([[[1.0, 2.0]]])))
        mem = common.assemble_audio_rhythm_context(fake, aux, bi)
        self.assertTrue(torch.equal(mem, torch.tensor([[[1.0, 2.0, 1.0, 2.0]]])))
        mem_no_bi = common.assemble_audio_rhythm_context(fake, aux, None)
        self.assertTrue(torch.equal(mem_no_bi, torch.tensor([[[1.0, 2.0]]])))


if __name__ == "__main__":
    unittest.main()
