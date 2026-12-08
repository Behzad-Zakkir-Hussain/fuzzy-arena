"""Four simple pytest tests for distances.py."""

from distances import (
    damerau_levenshtein,
    keyboard_levenshtein,
    levenshtein,
    load_dictionary,
    suggest,
)


def test_kitten_sitting() -> None:
    """Levenshtein distance between 'kitten' and 'sitting' should be 3."""
    assert levenshtein("kitten", "sitting") == 3


def test_ab_ba_transposition() -> None:
    """'ab' vs 'ba' is 2 edits in Levenshtein but only 1 swap in Damerau-Levenshtein."""
    assert levenshtein("ab", "ba") == 2
    assert damerau_levenshtein("ab", "ba") == 1


def test_sciene_corrects_to_science() -> None:
    """All four methods should suggest 'science' as the top-1 fix for 'sciene'."""
    dictionary = load_dictionary()
    for method in ("levenshtein", "damerau_levenshtein", "jaro_winkler", "keyboard_levenshtein"):
        top1 = suggest("sciene", dictionary, method, k=1)
        assert top1 == ["science"]


def test_keyboard_neighbor_cheaper_than_plain() -> None:
    """A QWERTY neighbor-key typo should cost less in keyboard_levenshtein than levenshtein."""
    # 'w' is right next to 'q' on a QWERTY keyboard, so substitution costs 0.5 instead of 1.
    plain_cost = levenshtein("cat", "car")  # 't' and 'r' are neighbors on QWERTY
    kb_cost = keyboard_levenshtein("cat", "car")
    assert kb_cost < plain_cost
    assert kb_cost == 0.5
