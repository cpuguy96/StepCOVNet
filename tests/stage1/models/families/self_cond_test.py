from __future__ import annotations

import torch

from stepcovnet.stage1.models.families import self_cond


def test_build_self_cond_draft_probs_applies_mask() -> None:
    logits = torch.zeros(2, 4, 48)
    inputs = {"audio": torch.ones(2, 4, 24, 8)}
    probs, remasked = self_cond.build_self_cond_draft_probs(logits, inputs)
    assert probs.shape == (2, 4, 48)
    assert remasked is None
    assert torch.allclose(probs, torch.full_like(probs, 0.5))


def test_self_cond_validation_and_audio_nonzero_fallback() -> None:
    import types

    import pytest

    logits = torch.zeros(1, 2, 48)
    with pytest.raises(ValueError, match="mask_top_ratio"):
        self_cond.build_self_cond_draft_probs(
            logits, {"audio": torch.ones(1, 2, 2, 2)}, mask_top_ratio=1.0
        )

    dummy = types.SimpleNamespace()
    with pytest.raises(ValueError, match="self_cond_prob"):
        self_cond.init_self_conditioning(dummy, beat_width=8, self_cond_prob=1.5)
    with pytest.raises(ValueError, match="self_cond_dropout"):
        self_cond.init_self_conditioning(dummy, beat_width=8, self_cond_dropout=1.0)
    with pytest.raises(ValueError, match="self_cond_mask_top_ratio"):
        self_cond.init_self_conditioning(
            dummy, beat_width=8, self_cond_mask_top_ratio=1.0
        )

    self_cond.init_self_conditioning(dummy, beat_width=8, self_cond_prob=1.0)
    out = self_cond.apply_draft_conditioning(
        dummy,
        torch.zeros(1, 2, 8),
        torch.zeros(1, 2, 48),
        torch.ones(1, 2, dtype=torch.bool),
        torch.ones(1, 2, 4, 4),
        audio_nonzero=None,
    )
    assert out.shape == (1, 2, 8)


def test_self_cond_phrase_block_hard_anchor_and_phrase_lock() -> None:
    import pytest

    torch.manual_seed(0)
    # Bounds & non-finite validation for new probabilities.
    logits = torch.zeros(1, 4, 48)
    inputs_s = {"audio": torch.ones(1, 4, 8)}
    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="self_cond_phrase_block_prob"):
            self_cond.build_self_cond_draft_probs(
                logits, inputs_s, phrase_block_prob=bad
            )
        with pytest.raises(ValueError, match="self_cond_hard_anchor_prob"):
            self_cond.build_self_cond_draft_probs(
                logits, inputs_s, hard_anchor_prob=bad
            )
        with pytest.raises(ValueError, match="phrase_sim_threshold"):
            self_cond.build_self_cond_draft_probs(
                logits, inputs_s, phrase_sim_threshold=bad
            )

    # Repeating 4/8/16-beat audio fixture (4D sub-beat frames).
    seq_len = 32
    audio = torch.randn(2, seq_len, 4, 6)
    audio[:, 4:8] = audio[:, 0:4]
    audio[:, 8:16] = audio[:, 0:8]
    audio[:, 16:32] = audio[:, 0:16]
    logits_32 = torch.full((2, seq_len, 48), 0.2)
    inputs_4d = {"audio": audio, "beat_mask": torch.ones(2, seq_len, dtype=torch.bool)}

    # Default no-op parity when new flags are 0.0 / False.
    p_base, m_base = self_cond.build_self_cond_draft_probs(
        logits_32, inputs_4d, mask_top_ratio=0.4
    )
    p_noop, m_noop = self_cond.build_self_cond_draft_probs(
        logits_32,
        inputs_4d,
        mask_top_ratio=0.4,
        phrase_block_prob=0.0,
        hard_anchor_prob=0.0,
        phrase_lock=False,
    )
    assert torch.equal(p_base, p_noop)
    assert m_base is not None and m_noop is not None and torch.equal(m_base, m_noop)

    # Phrase-block masking masks whole contiguous blocks and keeps block 0 anchored.
    p_blk, m_blk = self_cond.build_self_cond_draft_probs(
        logits_32,
        inputs_4d,
        mask_top_ratio=0.4,
        phrase_block_prob=1.0,
    )
    assert m_blk is not None
    assert int(m_blk.sum().item()) > 0
    assert not bool(m_blk[:, 0].any().item())
    # Masked beats are exactly zeroed in p_blk.
    assert torch.equal(p_blk[m_blk], torch.zeros_like(p_blk[m_blk]))

    # Hard-anchor Bernoulli sampling produces strictly binary {0, 1} drafts.
    p_hard, m_hard = self_cond.build_self_cond_draft_probs(
        logits_32,
        inputs_4d,
        mask_top_ratio=0.0,
        hard_anchor_prob=1.0,
    )
    assert m_hard is None
    assert bool(((p_hard == 0.0) | (p_hard == 1.0)).all().item())

    # Dropout path (dropout_p > 0.0) scales/zeros draft entries.
    p_drop, _ = self_cond.build_self_cond_draft_probs(
        logits_32,
        inputs_4d,
        dropout_p=0.2,
    )
    assert p_drop.shape == (2, seq_len, 48)

    # Phrase-block without audio (audio_nonzero passed) & 2D audio branch.
    p_noaud, m_noaud = self_cond.build_self_cond_draft_probs(
        logits_32,
        {"beat_mask": torch.ones(2, seq_len, dtype=torch.bool)},
        mask_top_ratio=0.4,
        audio_nonzero=torch.ones(2, seq_len, dtype=torch.bool),
        phrase_block_prob=1.0,
        phrase_lock=True,
    )
    assert m_noaud is not None and p_noaud.shape == (2, seq_len, 48)

    # 2D audio & seq_len <= lag (2 beats).
    p_2d, m_2d = self_cond.build_self_cond_draft_probs(
        torch.zeros(1, 2, 48),
        {"audio": torch.ones(1, 2)},
        mask_top_ratio=0.5,
        phrase_block_prob=1.0,
        phrase_lock=True,
    )
    assert m_2d is not None and p_2d.shape == (1, 2, 48)

    # Phrase-lock alone (mask_top_ratio=0.0) masks later repeating beats & keeps beat 0..3.
    p_lock, m_lock = self_cond.build_self_cond_draft_probs(
        logits_32,
        inputs_4d,
        mask_top_ratio=0.0,
        phrase_lock=True,
        phrase_sim_threshold=0.85,
    )
    assert m_lock is not None
    assert not bool(m_lock[:, 0:4].any().item())
    assert bool(m_lock[:, 4:8].all().item())
    assert torch.equal(p_lock[m_lock], torch.zeros_like(p_lock[m_lock]))

    # Phrase-lock combined with mask_top_ratio > 0.0 merges masks cleanly.
    _, m_both = self_cond.build_self_cond_draft_probs(
        logits_32,
        inputs_4d,
        mask_top_ratio=0.25,
        phrase_lock=True,
        phrase_sim_threshold=0.85,
    )
    assert m_both is not None and bool(m_both[:, 4:8].all().item())

    # All 3 block lengths (4, 8, 16) exercised across batch via manual_seed sweep.
    for seed in range(5):
        torch.manual_seed(seed)
        _, m_var = self_cond.build_self_cond_draft_probs(
            logits_32,
            inputs_4d,
            mask_top_ratio=0.4,
            phrase_block_prob=1.0,
        )
        assert m_var is not None

    # run_with_self_conditioning explicit draft_probs & training pass-through.
    import types

    seen: list[torch.Tensor | None] = []

    def _fwd(
        dp: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        seen.append(dp)
        return logits, None

    dummy = types.SimpleNamespace(
        self_cond_prob=1.0,
        self_cond_mask_top_ratio=0.0,
        draft_proj=object(),
        training=True,
        build_self_cond_draft_probs=self_cond.build_self_cond_draft_probs,
    )
    explicit_dp = torch.zeros_like(logits)
    self_cond.run_with_self_conditioning(dummy, inputs_s, _fwd, draft_probs=explicit_dp)
    assert seen[-1] is explicit_dp
    self_cond.run_with_self_conditioning(dummy, inputs_s, _fwd, draft_probs=None)
    assert seen[-1] is None

    # Regression (P1 #2): block 0 stays anchored even with max entropy (logit=0.0)
    # when later blocks are confident (logit=8.0, near-zero entropy).
    logits_b0_hi = torch.full((2, seq_len, 48), 8.0)
    logits_b0_hi[:, :4, :] = 0.0
    for seed in range(5):
        torch.manual_seed(seed)
        p_anc, m_anc = self_cond.build_self_cond_draft_probs(
            logits_b0_hi,
            inputs_4d,
            mask_top_ratio=0.4,
            phrase_block_prob=1.0,
        )
        assert m_anc is not None
        assert not bool(m_anc[:, :4].any().item())
        assert int(m_anc.sum().item()) > 0
        assert torch.equal(p_anc[m_anc], torch.zeros_like(p_anc[m_anc]))

    # Regression (P2): empty T=0 does not raise IndexError when phrase_block_prob > 0.
    p_empty, m_empty = self_cond.build_self_cond_draft_probs(
        torch.zeros(2, 0, 48),
        {
            "audio": torch.zeros(2, 0, 4, 6),
            "beat_mask": torch.zeros(2, 0, dtype=torch.bool),
        },
        mask_top_ratio=0.4,
        phrase_block_prob=1.0,
    )
    assert p_empty.shape == (2, 0, 48)
    assert m_empty is not None and m_empty.shape == (2, 0)

    # Regression (P1 #1): _validate_unit_prob traces with fullgraph=True, dynamic=True.
    compiled_fn = torch.compile(
        self_cond.build_self_cond_draft_probs,
        backend="eager",
        fullgraph=True,
        dynamic=True,
    )
    p_comp, m_comp = compiled_fn(
        logits_32,
        inputs_4d,
        mask_top_ratio=0.4,
        phrase_block_prob=1.0,
        hard_anchor_prob=0.5,
    )
    assert p_comp.shape == (2, seq_len, 48)
    assert m_comp is not None and m_comp.shape == (2, seq_len)
