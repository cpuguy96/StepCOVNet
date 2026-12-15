from __future__ import annotations

import torch

from stepcovnet.stage1.inference import ensemble, loaders


class _DummyMember(torch.nn.Module):
    def __init__(
        self,
        *,
        has_hold: bool = True,
        hold_end_active_loss_weight: float = 0.0,
        hold_end_active_neg_weight: float = 1.0,
        has_jump: bool = False,
    ) -> None:
        super().__init__()
        self.hold_event_head = torch.nn.Linear(2, 2) if has_hold else None
        self.hold_event_end_active_loss_weight = hold_end_active_loss_weight
        self.hold_event_end_active_neg_weight = hold_end_active_neg_weight
        self.jump_event_head = torch.nn.Linear(2, 1) if has_jump else None


def test_subset_onset_model_for_aux_only_drops_zero_hold_members() -> None:
    members = tuple(
        _DummyMember(
            has_hold=True,
            hold_end_active_loss_weight=0.5 if i >= 6 else 0.0,
            hold_end_active_neg_weight=4.0 if i >= 6 else 1.0,
        )
        for i in range(8)
    )
    wrapper = loaders.OnsetEnsembleModelWrapper(
        models=members,
        weights=(0.125,) * 8,
        hold_weights=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5),
        checkpoint_paths=tuple(f"m{i}.pt" for i in range(8)),
    )

    sub = ensemble.subset_onset_model_for_aux_only(
        wrapper, want_holds=True, want_hold_ends=True, want_jumps=False
    )

    assert isinstance(sub, loaders.OnsetEnsembleModelWrapper)
    assert len(sub.models) == 2
    assert sub.models == (members[6], members[7])
    assert sub.hold_weights == (0.5, 0.5)
    assert sub.checkpoint_paths == ("m6.pt", "m7.pt")
    assert abs(sum(sub.weights) - 1.0) < 1e-6


def test_subset_onset_model_for_aux_only_respects_jump_and_noop_cases() -> None:
    m0 = _DummyMember(has_hold=True, has_jump=True)
    m1 = _DummyMember(has_hold=True, has_jump=False)
    wrapper = loaders.OnsetEnsembleModelWrapper(
        models=(m0, m1),
        weights=(0.6, 0.4),
        hold_weights=(0.0, 1.0),
        jump_weights=(1.0, 0.0),
    )

    sub_hold = ensemble.subset_onset_model_for_aux_only(
        wrapper, want_holds=True, want_hold_ends=False, want_jumps=False
    )
    assert sub_hold.models == (m1,)

    sub_both = ensemble.subset_onset_model_for_aux_only(
        wrapper, want_holds=True, want_hold_ends=False, want_jumps=True
    )
    assert sub_both is wrapper

    assert (
        ensemble.subset_onset_model_for_aux_only(
            m0, want_holds=True, want_hold_ends=True, want_jumps=False
        )
        is m0
    )
