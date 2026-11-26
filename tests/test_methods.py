"""Unit and smoke tests for fuzzy matching methods and typo generator."""

from __future__ import annotations

import random
import string

import pandas as pd
import pytest
from rapidfuzz import distance as rf_distance

from src.methods import (
    build_all_methods,
    damerau_osa_dp,
    keyboard_weighted_osa_distance,
    levenshtein_dp,
)
from src.typo_generator import ERROR_TYPES, corrupt_word, generate_synthetic_typos


@pytest.fixture(scope="module")
def mini_dictionary() -> pd.DataFrame:
    """Small deterministic English dictionary for fast unit tests."""
    words = [
        ("the", 10_000_000),
        ("receive", 5_000_000),
        ("relieve", 2_000_000),
        ("achieve", 2_500_000),
        ("believe", 4_000_000),
        ("separate", 1_500_000),
        ("definitely", 1_200_000),
        ("abandoned", 800_000),
        ("aberration", 300_000),
        ("necessary", 1_800_000),
        ("occurrence", 900_000),
        ("telephone", 1_100_000),
        ("elephant", 700_000),
        ("station", 1_600_000),
        ("keyboard", 600_000),
        ("computer", 2_200_000),
        ("python", 1_000_000),
        ("recipe", 950_000),
        ("recap", 250_000),
        ("apple", 1_400_000),
        ("apply", 1_300_000),
        ("orange", 850_000),
        ("banana", 500_000),
        ("sitting", 750_000),
        ("kitten", 400_000),
        ("best", 3_500_000),
        ("fonts", 350_000),
        ("for", 9_000_000),
        ("data", 2_800_000),
        ("science", 2_100_000),
        ("cv", 180_000),
    ]
    return pd.DataFrame(words, columns=["word", "freq"])


def test_known_edit_distances() -> None:
    """Verify classic Levenshtein and Damerau-Levenshtein (OSA) test cases."""
    assert levenshtein_dp("kitten", "sitting") == 3
    assert levenshtein_dp("ab", "ba") == 2
    assert damerau_osa_dp("ab", "ba") == 1
    assert damerau_osa_dp("kitten", "sitting") == 3
    assert levenshtein_dp("", "abc") == 3
    assert levenshtein_dp("same", "same") == 0


def test_levenshtein_dp_matches_rapidfuzz_1000_pairs() -> None:
    """Ensure our own DP Levenshtein agrees with RapidFuzz on 1,000 random string pairs."""
    rng = random.Random(42)
    alphabet = string.ascii_lowercase[:8]
    for _ in range(1000):
        len_a = rng.randint(0, 12)
        len_b = rng.randint(0, 12)
        a = "".join(rng.choice(alphabet) for _ in range(len_a))
        b = "".join(rng.choice(alphabet) for _ in range(len_b))
        expected = rf_distance.Levenshtein.distance(a, b)
        assert levenshtein_dp(a, b) == expected


def test_keyboard_weighted_osa_costs() -> None:
    """Check QWERTY-adjacent substitution (0.5), non-adjacent (1.0), and transposition (0.7)."""
    # 'q' and 'w' are adjacent on QWERTY
    assert keyboard_weighted_osa_distance("q", "w") == pytest.approx(0.5)
    # 'q' and 'm' are not adjacent
    assert keyboard_weighted_osa_distance("q", "m") == pytest.approx(1.0)
    # adjacent transposition
    assert keyboard_weighted_osa_distance("ab", "ba") == pytest.approx(0.7)


def test_typo_generator_never_returns_original(mini_dictionary: pd.DataFrame) -> None:
    """Verify generated synthetic typos differ from the target word and dictionary."""
    rng = random.Random(42)
    for err_type in ERROR_TYPES:
        for word in mini_dictionary["word"]:
            if len(word) >= 4:
                typo = corrupt_word(word, err_type, rng)
                if typo is not None:
                    assert typo != word

    df = generate_synthetic_typos(mini_dictionary, n_samples=70, seed=42, save_csv=False)
    vocab = set(mini_dictionary["word"])
    assert len(df) == 70
    assert (df["typo"] != df["correct"]).all()
    assert (~df["typo"].isin(vocab)).all()


def test_methods_return_at_most_k_and_recieve_smoke(mini_dictionary: pd.DataFrame) -> None:
    """Check <= k suggestion count contract and 'recieve' -> 'receive' smoke test."""
    methods = [m.fit(mini_dictionary) for m in build_all_methods()]
    hits = 0
    for matcher in methods:
        for k in (1, 3, 5):
            preds = matcher.suggest("recieve", k=k)
            assert isinstance(preds, list)
            assert len(preds) <= k
            assert len(preds) == len(set(preds))
        top5 = matcher.suggest("recieve", k=5)
        if "receive" in top5:
            hits += 1

    # Most methods should retrieve 'receive' in top-5 for 'recieve'
    assert hits >= 7


def test_sentence_correction_best_fonts_data_sciene_cv(mini_dictionary: pd.DataFrame) -> None:
    """Ensure sentence correction keeps dictionary words intact and fixes 'sciene' -> 'science'."""
    sentence = "best fonts for data sciene cv"
    methods = [m.fit(mini_dictionary) for m in build_all_methods()]

    expected_correctors = {
        "Levenshtein",
        "Damerau-Levenshtein",
        "Jaro-Winkler",
        "Char-Trigram TF-IDF",
        "SymSpell",
        "Keyboard-Aware Edit",
        "Norvig Noisy Channel",
    }

    for matcher in methods:
        tokens = matcher.correct_sentence_tokens(sentence)
        # Every known dictionary token remains unchanged
        for idx, known in ((0, "best"), (1, "fonts"), (2, "for"), (3, "data"), (5, "cv")):
            assert tokens[idx] == (known, known, False)

        if matcher.name in expected_correctors:
            assert tokens[4] == ("sciene", "science", True)
            assert matcher.correct_sentence(sentence) == "best fonts for data science cv"

