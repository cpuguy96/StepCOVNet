from __future__ import annotations

from stepcovnet.stage1.evaluation import forward


def test_capability_probes_default_false_for_plain_object() -> None:
    obj = object()
    assert forward.supports_draft_probs(obj) is False
    assert forward.supports_subslot_offset(obj) is False
    assert forward.supports_beat_card(obj) is False
