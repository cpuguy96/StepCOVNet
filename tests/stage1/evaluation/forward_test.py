from __future__ import annotations

from unittest import mock

import torch

from stepcovnet.stage1.evaluation import forward


def test_capability_probes_default_false_for_plain_object() -> None:
    obj = object()
    assert forward.supports_draft_probs(obj) is False
    assert forward.supports_subslot_offset(obj) is False
    assert forward.supports_beat_card(obj) is False


def test_prepare_eval_tensor_inputs_and_self_cond_without_audio() -> None:
    # CPU narrowing and equal dtype
    inp = {
        "audio": torch.zeros((1, 4, 2), dtype=torch.float32),
        "bpm": torch.full((1, 1), 120.0, dtype=torch.float32),
    }
    out = forward.prepare_eval_tensor_inputs(inp, torch.device("cpu"), torch.float16)
    assert out["audio"].dtype == torch.float16
    assert out["bpm"].dtype == torch.float32

    # CUDA widening cast (float16 -> bfloat16) simulated safely on CPU.
    orig_to = torch.Tensor.to
    inp_f16 = {"audio": torch.zeros((1, 4, 2), dtype=torch.float16)}
    seen_calls: list[tuple[object, object]] = []

    def _fake_to(self_t: torch.Tensor, *args: object, **kw: object) -> torch.Tensor:
        seen_calls.append((kw.get("device"), kw.get("dtype")))
        clean_kw = {k: v for k, v in kw.items() if k not in ("device", "non_blocking")}
        return orig_to(self_t, *args, **clean_kw)  # type: ignore[arg-type]

    with mock.patch.object(torch.Tensor, "to", new=_fake_to):
        out_cuda = forward.prepare_eval_tensor_inputs(
            inp_f16, torch.device("cuda"), torch.bfloat16
        )
    assert out_cuda["audio"].dtype == torch.bfloat16
    assert any(
        dev is not None and dev.type == "cuda"
        for dev, _ in seen_calls  # type: ignore[union-attr]
    )

    # forward_aux_with_self_cond using audio_nonzero + n_beats (no 'audio' key)
    def _fake_fwd(
        _inp: dict[str, torch.Tensor],
        *,
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        assert draft_probs is not None
        return draft_probs, None

    nz = torch.ones((1, 4), dtype=torch.bool)
    logits, aux = forward.forward_aux_with_self_cond(
        _fake_fwd,
        {},
        passes=2,
        mask_ratio=0.0,
        cond_blend=1.0,
        audio_nonzero=nz,
        n_beats=4,
    )
    assert logits.shape == (1, 4, 48)
    assert aux is None
