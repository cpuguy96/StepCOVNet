from __future__ import annotations

import pathlib

import pytest

from stepcovnet.core import ood_firewall


@pytest.mark.parametrize(
    ("target", "expected_token"),
    [
        ("cute", "cute"),
        ("fraxtil_s_cute_charts/west", "cute"),
        ("experiments/e2e/eval_e2e_cute.json", "cute"),
        ("sweet_arrows", "sweet_arrows"),
        ("ood_sweet_arrows_v3/song", "sweet_arrows"),
        ("eval_e2e_sweet3.json", "sweet3"),
        ("sweet3_hard", "sweet3"),
        ("mg_ood", "mg_ood"),
        ("blind_ood", "blind_ood"),
        ("data/ood_multigenre/training_index_clean.json", "ood"),
        ("evalOodReport.json", "ood"),
        ("cute100", "cute"),
        ("ood198", "ood"),
        ("sweet_3", "sweet3"),
        ("sweetarrows", "sweet_arrows"),
        ("sweetArrows", "sweet_arrows"),
        ("mgood", "mg_ood"),
        ("mgOod", "mg_ood"),
        ("mg_198", "mg_198"),
        ("blind_mg", "blind_mg"),
        ("blind_suite", "blind_suite"),
        ("evalE2eMultigenre", "eval_e2e_multigenre"),
        ("experiments/e2e/champion/eval_e2e_multigenre.json", "eval_e2e_multigenre"),
        (pathlib.Path("C:\\data\\blind_ood\\manifest.json"), "blind_ood"),
    ],
)
def test_blocks_blind_ood_targets_and_matches_canonical_token(
    target: str | pathlib.Path,
    expected_token: str,
) -> None:
    hits = ood_firewall.matched_blind_ood_tokens(target)
    assert expected_token in hits
    assert ood_firewall.is_blind_ood_target(target) is True
    with pytest.raises(ood_firewall.BlindOODFirewallError) as exc_info:
        ood_firewall.assert_inner_search_allowed(target, context="unit_test")
    assert isinstance(exc_info.value, PermissionError)
    assert "unit_test" in str(exc_info.value)


@pytest.mark.parametrize(
    "target",
    [
        "",
        "eval_e2e_allpad.json",
        "data/final_data/training_index.json",
        "data/literature_fraxtil_orig/training_index_standard.json",
        "models/release/stage1/s1_conformer_trissl_44k_multigenre_l4/best.pt",
        "data/multigenre/training_index_clean.json",
        "fraxtil_s_arrow_arrangements/good_mood",
        "fraxtil_s_arrow_arrangements/good_morning",
        "itl_online_2026/woodland_execute_acute",
    ],
)
def test_allows_in_distribution_targets_without_false_positives(target: str) -> None:
    assert ood_firewall.matched_blind_ood_tokens(target) == ()
    assert ood_firewall.is_blind_ood_target(target) is False
    ood_firewall.assert_inner_search_allowed(target)


def test_allow_outer_promotion_gate_bypasses_block() -> None:
    ood_firewall.assert_inner_search_allowed(
        "experiments/e2e/eval_e2e_cute.json",
        allow_outer_promotion_gate=True,
    )
    ood_firewall.assert_inner_search_allowed_payload(
        {
            "run_name": "mg_ood_check",
            "metadata": {
                "training_index_paths": [
                    "data/ood_multigenre/training_index_clean.json"
                ]
            },
        },
        source="eval_e2e_multigenre.json",
        allow_outer_promotion_gate=True,
    )


@pytest.mark.parametrize(
    ("source", "payload", "match_text"),
    [
        (
            "eval_e2e_id.json",
            {"run_name": "champ_ood_multigenre", "metadata": {}},
            "run_name",
        ),
        (
            "eval_e2e_id.json",
            {
                "run_name": "champ_eval",
                "metadata": {
                    "training_index_paths": [
                        "data/ood_multigenre/training_index_clean.json"
                    ]
                },
            },
            "metadata.training_index_paths",
        ),
        (
            "eval_e2e_id.json",
            {
                "run_name": "champ_eval",
                "modes": {
                    "e2e": {
                        "per_song": {
                            "fraxtil_s_cute_charts/sun": {"e2e_score": 0.9},
                        }
                    }
                },
            },
            "per_song.bundle",
        ),
        (
            "eval_e2e_id.json",
            {
                "run_name": "champ_eval",
                "modes": {
                    "e2e": {
                        "by_bundle": {"sweet_arrows_v3": {"n_charts": 4}},
                    }
                },
            },
            "by_bundle",
        ),
        (
            "eval_e2e_id.json",
            {
                "run_name": "champ_eval",
                "modes": {
                    "e2e": {
                        "per_chart": [
                            {"song_key": "fraxtil_s_cute_charts/sun", "e2e_score": 0.9}
                        ]
                    }
                },
            },
            "per_chart.bundle",
        ),
        (
            "eval_e2e_id.json",
            {
                "run_name": "champ_eval",
                "modes": {
                    "e2e": {
                        "charts": [
                            {
                                "chart_key": "sweet_arrows_v3/arch0wl:hard",
                                "e2e_score": 0.7,
                            }
                        ]
                    }
                },
            },
            "charts.bundle",
        ),
        (
            "eval_e2e_multigenre.json",
            {"run_name": "clean_name", "metadata": {}},
            "source",
        ),
    ],
)
def test_payload_firewall_blocks_embedded_blind_ood_metadata(
    source: str,
    payload: dict[str, object],
    match_text: str,
) -> None:
    with pytest.raises(PermissionError, match=match_text):
        ood_firewall.assert_inner_search_allowed_payload(payload, source=source)


def test_payload_firewall_allows_clean_id_payload() -> None:
    payload = {
        "run_name": "champ_allpad",
        "metadata": {
            "training_index_paths": [
                "data/final_data/training_index.json",
                "data/literature_fraxtil_orig/training_index_standard.json",
                123,
            ],
            "run_name": "inner_allpad",
        },
        "modes": {
            "ignored_non_mapping": "not-a-dict",
            "e2e": {
                "per_song": {
                    "itl_online_2026/1115_07_spooky_medium": {"e2e_score": 0.91},
                },
                "by_bundle": {"itl_online_2026": {"n_charts": 20}},
            },
        },
    }
    ood_firewall.assert_inner_search_allowed_payload(
        payload, source="eval_e2e_allpad.json"
    )
    ood_firewall.assert_inner_search_allowed_payload(payload)


@pytest.mark.parametrize(
    "song_key",
    [
        "lobster_roll/cute_turn",
        "0:lobster_roll/cute_turn",
        "pack/good_mood",
        "lobster_roll\\cute_turn",
        "itl_online_2026/woodland_execute_acute",
        "",
    ],
)
def test_song_key_firewall_allows_legitimate_id_titles(song_key: str) -> None:
    ood_firewall.assert_inner_search_allowed_song_key(song_key, context="unit_test")


def test_payload_firewall_blocks_non_canonical_per_song_keys() -> None:
    for bad_key in (
        "data/ood_multigenre/song",
        "./ood_cute/song",
        "../cute/song",
        "bundle//cute_song",
        "src/ood_multigenre::pack/song",
        "C:/data/ood_multigenre/song",
    ):
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            ood_firewall.assert_inner_search_allowed_payload(
                {"modes": {"e2e": {"per_song": {bad_key: {"e2e_score": 0.5}}}}},
                source="eval_e2e_id.json",
            )


@pytest.mark.parametrize(
    ("song_key", "expected_token"),
    [
        ("ood_fraxtil_cute/song", "cute"),
        ("fraxtil_cute/song", "cute"),
        ("cute/song", "cute"),
        ("sweet_arrows/song", "sweet_arrows"),
        ("ood_multigenre/song", "ood_multigenre"),
        ("cute\\song", "cute"),
        ("fraxtil_cute\\song", "cute"),
        ("cute", "cute"),
        ("/cute_song", "cute"),
        ("data/ood_multigenre/song", "ood_multigenre"),
        ("data\\ood_multigenre\\song", "ood_multigenre"),
        ("./ood_cute/song", "cute"),
        ("../cute/song", "cute"),
        (" /cute_pack/song", "cute"),
        ("bundle//cute_song", "cute"),
        ("src/ood_multigenre::pack/song", "ood_multigenre"),
        ("C:/data/ood_multigenre/song", "ood_multigenre"),
        ("./cute", "cute"),
        ("../cute", "cute"),
        ("a::cute/song", "cute"),
        ("cute/ ", "cute"),
        ("C:/ood_multigenre", "ood_multigenre"),
        ("file:/cute_pack", "cute"),
        ("~/cute_pack", "cute"),
        ("data/cute", "cute"),
        ("src/cute", "cute"),
        ("experiments/cute", "cute"),
        ("pack/ood_multigenre", "ood_multigenre"),
        ("pack/blind_ood", "blind_ood"),
        ("pack/sweet_arrows", "sweet_arrows"),
        ("pack/eval_e2e_multigenre", "eval_e2e_multigenre"),
        ("pack with/cute", "cute"),
        ("pack\n/cute", "cute"),
    ],
)
def test_song_key_firewall_blocks_ood_prefixes_and_bare_tokens(
    song_key: str,
    expected_token: str,
) -> None:
    with pytest.raises(ood_firewall.BlindOODFirewallError) as exc_info:
        ood_firewall.assert_inner_search_allowed_song_key(song_key, context="song_key")
    assert expected_token in str(exc_info.value)
    assert "song_key" in str(exc_info.value)
    ood_firewall.assert_inner_search_allowed_song_key(
        song_key, allow_outer_promotion_gate=True, context="outer_gate"
    )
