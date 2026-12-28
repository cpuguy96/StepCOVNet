from __future__ import annotations

import types
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.stage1.inference import ensemble, loaders


def test_resolve_ensemble_member_weights_single_model() -> None:
    wrapper = loaders.OnsetEnsembleModelWrapper(
        models=(object(),),
        weights=(1.0,),
        hold_weights=(1.0,),
    )
    weights, hold_weights = ensemble.resolve_ensemble_member_weights(wrapper)
    assert list(weights) == [1.0]
    assert list(hold_weights) == [1.0]


def test_shared_inputs_cache_and_vram_caps() -> None:
    cpu_cache = ensemble.make_shared_inputs_cache(torch.device("cpu"))
    assert cpu_cache == {}

    # Trigger _SingleEntryInputsCache via low total_vram_bytes on a cuda device handle
    fake_cuda = torch.device("cuda", 0)
    bounded = ensemble.make_shared_inputs_cache(fake_cuda, total_vram_bytes=4 * 1024**3)
    bounded[("a",)] = 1
    assert bounded.setdefault(("a",), 2) == 1
    assert bounded.setdefault(("b",), 3) == 3
    assert ("a",) not in bounded
    bounded.update({("c",): 4})
    assert list(bounded.keys()) == [("c",)]
    bounded |= {("d",): 5}
    assert list(bounded.keys()) == [("d",)]
    copied = bounded.copy()
    assert copied == {("d",): 5}
    copied[("e",)] = 6
    assert list(copied.keys()) == [("e",)]

    assert (
        ensemble.make_shared_inputs_cache(fake_cuda, total_vram_bytes=24 * 1024**3)
        == {}
    )
    # Axial2D uses tighter beat budget (384 vs 1024) on <=10 GiB GPUs to avoid WDDM paging.
    ax_stub = ensemble.axial2d.Stage1Axial2DNet.__new__(
        ensemble.axial2d.Stage1Axial2DNet
    )
    ax_compiled = types.SimpleNamespace(_orig_mod=ax_stub)
    assert (
        ensemble._resolve_pack_inference_batch_size(
            5, 400, fake_cuda, total_vram_bytes=8 * 1024**3
        )
        == 2
    )
    assert (
        ensemble._resolve_pack_inference_batch_size(
            5, 400, fake_cuda, member_model=ax_stub, total_vram_bytes=8 * 1024**3
        )
        == 1
    )
    assert (
        ensemble._resolve_pack_inference_batch_size(
            5, 384, fake_cuda, member_model=ax_compiled, total_vram_bytes=10 * 1024**3
        )
        == 1
    )
    assert (
        ensemble._resolve_pack_inference_batch_size(
            5, 160, fake_cuda, member_model=ax_compiled, total_vram_bytes=8 * 1024**3
        )
        == 2
    )
    assert (
        ensemble._resolve_pack_inference_batch_size(
            5, 400, fake_cuda, member_model=ax_stub, total_vram_bytes=24 * 1024**3
        )
        == 5
    )
    # Exception path in torch.cuda.get_device_properties
    with mock.patch.object(
        torch.cuda,
        "get_device_properties",
        side_effect=RuntimeError("no cuda"),
        autospec=True,
    ):
        err_cache = ensemble.make_shared_inputs_cache(fake_cuda)
        assert isinstance(err_cache, dict)
        # Also trigger except Exception in _resolve_pack_inference_batch_size (99-100)
        with mock.patch.object(
            ensemble.itgpt_eval,
            "predict_charts_slots_and_holds",
            return_value=([np.zeros((4, 48), dtype=np.float32)], None, None),
            autospec=True,
        ):
            p_err, _, _, _ = ensemble.predict_member_presets(
                torch.nn.Linear(2, 2),
                song_key="s",
                preset_specs=[
                    (
                        "hard",
                        8,
                        np.full((4, 2), 120.0, dtype=np.float32),
                        np.zeros((4, 48), dtype=np.float32),
                    )
                ],
                member_mert=np.ones((4, 4, 4), dtype=np.float32),
                member_transient=None,
                max_beats=16,
                device=fake_cuda,
                amp_dtype=None,
                out_hold_probs=None,
                scale=0.0,
                s1_shift_tta=False,
                s1_bar_phase_tta=True,
                blend_w=0.0,
                hmm_alpha=0.0,
                beat_hmm_params=None,
                use_pack_batch_for_module=True,
            )
            assert isinstance(p_err, list)

    # Also test predict_member_presets with constrained CUDA device path & aux heads
    class _ToyAuxModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.max_beats = 16
            self.hold_event_head = True
            self.jump_event_head = True
            self.subslot_offset_head = True
            self.beat_cardinality_head = True
            self.beat_transition_head = True

    model = _ToyAuxModel()
    mert = np.ones((4, 4, 4), dtype=np.float32)
    spec = [
        (
            "hard",
            8,
            np.full((4, 2), 120.0, dtype=np.float32),
            np.zeros((4, 48), dtype=np.float32),
        )
    ]
    out_aux: dict[str, list[np.ndarray]] = {}

    def _fake_pred(_m, charts, **kwargs):
        aux = kwargs.get("out_aux")
        if aux is not None:
            aux["beat_card_logits"] = [
                np.zeros((c.n_beats, 4), dtype=np.float32) for c in charts
            ]
            aux["beat_transition_probs"] = [
                np.zeros((c.n_beats,), dtype=np.float32) for c in charts
            ]
            aux["jump_probs"] = [
                np.full((c.n_beats, 48), 0.3, dtype=np.float32) for c in charts
            ]
            aux["subslot_offset"] = [
                np.zeros((c.n_beats, 48), dtype=np.float32) for c in charts
            ]
        return (
            [np.full((c.n_beats, 48), 0.4, dtype=np.float32) for c in charts],
            [np.full((c.n_beats, 48), 0.2, dtype=np.float32) for c in charts],
            [np.full((c.n_beats, 48), 0.1, dtype=np.float32) for c in charts],
        )

    with (
        mock.patch.object(
            ensemble.itgpt_eval,
            "predict_charts_slots_and_holds",
            side_effect=_fake_pred,
            autospec=True,
        ),
        mock.patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=types.SimpleNamespace(total_memory=6 * 1024**3),
            autospec=True,
        ),
    ):
        probs, hs, he, off = ensemble.predict_member_presets(
            model,
            song_key="s",
            preset_specs=spec,
            member_mert=mert,
            member_transient=None,
            max_beats=16,
            device=fake_cuda,
            amp_dtype=torch.float16,
            out_hold_probs={},
            scale=0.5,
            s1_shift_tta=True,
            s1_bar_phase_tta=True,
            blend_w=0.2,
            hmm_alpha=0.2,
            beat_hmm_params=(
                np.zeros((2, 48), dtype=np.float64),
                np.zeros((2,), dtype=np.float64),
                np.zeros((2, 2), dtype=np.float64),
            ),
            use_pack_batch_for_module=True,
            card_w=0.1,
            want_card_flag=True,
            want_trans_flag=True,
            want_jump_flag=True,
            out_hmm_aux=out_aux,
            shared_inputs_cache={},
        )
    assert len(probs) == 1 and hs is not None and he is not None and off is not None
    assert "beat_card_logits" in out_aux
    assert "beat_transition_probs" in out_aux
    assert "jump_probs" in out_aux

    # Non-batched path with amp_dtype
    with mock.patch.object(
        ensemble.itgpt_eval,
        "predict_chart_slots",
        return_value=np.zeros((4, 48), dtype=np.float32),
        autospec=True,
    ):
        p_nb, hs_nb, he_nb, off_nb = ensemble.predict_member_presets(
            object(),
            song_key="s",
            preset_specs=spec,
            member_mert=mert,
            member_transient=None,
            max_beats=16,
            device=torch.device("cpu"),
            amp_dtype=torch.float16,
            out_hold_probs=None,
            scale=0.0,
            s1_shift_tta=False,
            s1_bar_phase_tta=False,
            blend_w=0.0,
            hmm_alpha=0.0,
            beat_hmm_params=None,
            use_pack_batch_for_module=False,
        )
    assert len(p_nb) == 1 and hs_nb is None and he_nb is None and off_nb is None


def test_ensemble_weight_validation_and_aux_subsetting() -> None:
    empty = loaders.OnsetEnsembleModelWrapper(models=(), weights=())
    with pytest.raises(ValueError, match="non-empty"):
        ensemble.resolve_ensemble_member_weights(empty)

    bad_hold = loaders.OnsetEnsembleModelWrapper(
        models=(object(),), weights=(1.0,), hold_weights=(0.5, 0.5)
    )
    with pytest.raises(ValueError, match="hold_weights"):
        ensemble.resolve_ensemble_member_weights(bad_hold)

    no_hold = loaders.OnsetEnsembleModelWrapper(models=(object(),), weights=(1.0,))
    assert ensemble.resolve_ensemble_member_weights(no_hold) == ((1.0,), (1.0,))

    bad_jump = loaders.OnsetEnsembleModelWrapper(
        models=(object(),), weights=(1.0,), jump_weights=(0.5, 0.5)
    )
    with pytest.raises(ValueError, match="jump_weights"):
        ensemble.resolve_ensemble_jump_weights(bad_jump)

    class _CapModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.beat_vocab_patterns = torch.zeros(2, 48)
            self.hold_event_head = True
            self.jump_event_head = True
            self.hold_event_end_active_loss_weight = 1.0
            self.hold_event_end_active_neg_weight = 2.0
            self.subslot_offset_head = True
            self.subslot_offset_loss_weight = 1.0
            self.beat_hmm_params = (np.zeros((2, 48)), np.zeros((2,)), np.zeros((2, 2)))

        def forward_with_aux(self, x):
            return x

    cap = _CapModel()
    plain = object()
    assert ensemble.vocab_blend_member_flags([cap, plain], [0.5, 0.5]) == (True, False)
    assert ensemble.vocab_blend_member_flags([plain], [1.0]) == (True,)
    assert ensemble.hold_end_pool_member_flags([cap, plain], [0.5, 0.5]) == (
        True,
        False,
    )
    assert ensemble.subslot_offset_pool_member_flags([cap, plain], [0.5, 0.5]) == (
        True,
        False,
    )
    assert (
        ensemble.resolve_ensemble_hmm_params([plain, cap], None) is cap.beat_hmm_params
    )
    assert ensemble.resolve_ensemble_hmm_params([plain], None) is None
    # Also cover predict_member_presets when beat_hmm_params is None and reduce_tta_outputs returns None
    # (ensemble.py:269->271, 290->292, 302->304, 313->315)
    plain_mod = torch.nn.Module()
    plain_mod.beat_cardinality_head = True  # type: ignore[attr-defined]
    plain_mod.beat_transition_head = True  # type: ignore[attr-defined]
    plain_mod.jump_event_head = True  # type: ignore[attr-defined]

    def _fake_pred_with_all_aux(_m, charts, **kwargs):
        aux = kwargs.get("out_aux")
        if aux is not None:
            aux["beat_card_logits"] = [
                np.zeros((c.n_beats, 4), dtype=np.float32) for c in charts
            ]
            aux["beat_transition_probs"] = [
                np.zeros((c.n_beats,), dtype=np.float32) for c in charts
            ]
            aux["jump_probs"] = [
                np.zeros((c.n_beats, 48), dtype=np.float32) for c in charts
            ]
        return (
            [np.zeros((c.n_beats, 48), dtype=np.float32) for c in charts],
            [np.zeros((c.n_beats, 48), dtype=np.float32) for c in charts],
            [np.zeros((c.n_beats, 48), dtype=np.float32) for c in charts],
        )

    with (
        mock.patch.object(
            ensemble.itgpt_eval,
            "predict_charts_slots_and_holds",
            side_effect=_fake_pred_with_all_aux,
            autospec=True,
        ),
        mock.patch.object(
            ensemble.decoding,
            "reduce_tta_outputs",
            return_value=None,
            autospec=True,
        ),
    ):
        aux_empty: dict[str, list[np.ndarray]] = {}
        ensemble.predict_member_presets(
            plain_mod,
            song_key="s",
            preset_specs=[
                (
                    "hard",
                    8,
                    np.full((2, 2), 120.0, dtype=np.float32),
                    np.zeros((2, 48), dtype=np.float32),
                )
            ],
            member_mert=np.zeros((2, 4, 4), dtype=np.float32),
            member_transient=None,
            max_beats=8,
            device=torch.device("cpu"),
            amp_dtype=None,
            out_hold_probs={},
            scale=0.0,
            s1_shift_tta=False,
            s1_bar_phase_tta=False,
            blend_w=0.0,
            hmm_alpha=0.2,
            beat_hmm_params=None,
            use_pack_batch_for_module=False,
            card_w=0.1,
            want_card_flag=True,
            want_trans_flag=True,
            want_jump_flag=True,
            out_hmm_aux=aux_empty,
        )
        assert aux_empty == {}

    # subset_onset_model_for_aux_only
    assert ensemble.subset_onset_model_for_aux_only(plain, want_holds=True) is plain
    wrap = loaders.OnsetEnsembleModelWrapper(
        models=(cap, plain),
        weights=(0.0, 1.0),
        hold_weights=(1.0, 0.0),
        jump_weights=(1.0, 0.0),
        checkpoint_paths=("a.pt", "b.pt"),
    )
    assert ensemble.subset_onset_model_for_aux_only(wrap) is wrap
    sub = ensemble.subset_onset_model_for_aux_only(
        wrap, want_holds=True, want_hold_ends=True, want_jumps=True
    )
    assert isinstance(sub, loaders.OnsetEnsembleModelWrapper)
    assert len(sub.models) == 1 and sub.weights == (1.0,)
