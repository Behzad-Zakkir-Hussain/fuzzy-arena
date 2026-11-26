"""Generate reproducible synthetic typos across seven error categories."""

from __future__ import annotations

import random
import string
from typing import Callable

import numpy as np
import pandas as pd

from src.config import (
    RANDOM_SEED,
    SYNTHETIC_SAMPLE_COUNT,
    SYNTHETIC_TYPOS_PATH,
    ensure_directories,
)

# Standard US QWERTY keyboard adjacency map (lowercase letters)
QWERTY_NEIGHBORS: dict[str, str] = {
    "q": "wa",
    "w": "qase",
    "e": "wsdr",
    "r": "edft",
    "t": "rfgy",
    "y": "tghu",
    "u": "yhji",
    "i": "ujko",
    "o": "iklp",
    "p": "ol",
    "a": "qwsz",
    "s": "qwedxza",
    "d": "wersfxc",
    "f": "ertdgcv",
    "g": "rtyfhvb",
    "h": "tyugjbn",
    "j": "yuihknm",
    "k": "uiojlm",
    "l": "iopk",
    "z": "asx",
    "x": "zsdc",
    "c": "xdfv",
    "v": "cfgb",
    "b": "vghn",
    "n": "bhjm",
    "m": "njk",
}

PHONETIC_RULES: tuple[tuple[str, str], ...] = (
    ("tion", "shun"),
    ("shun", "tion"),
    ("ph", "f"),
    ("f", "ph"),
    ("ee", "ea"),
    ("ea", "ee"),
    ("c", "k"),
    ("k", "c"),
    ("s", "z"),
    ("z", "s"),
)

ERROR_TYPES: tuple[str, ...] = (
    "substitution_neighbor",
    "substitution_random",
    "omission",
    "insertion",
    "transposition",
    "phonetic",
    "multi",
)


def apply_substitution_neighbor(word: str, rng: random.Random) -> str | None:
    """Replace one character with an adjacent QWERTY key."""
    indices = [i for i, ch in enumerate(word) if ch in QWERTY_NEIGHBORS]
    if not indices:
        return None
    idx = rng.choice(indices)
    replacement = rng.choice(QWERTY_NEIGHBORS[word[idx]])
    return word[:idx] + replacement + word[idx + 1 :]


def apply_substitution_random(word: str, rng: random.Random) -> str | None:
    """Replace one character with a different random ASCII letter."""
    if not word:
        return None
    idx = rng.randrange(len(word))
    choices = [ch for ch in string.ascii_lowercase if ch != word[idx]]
    replacement = rng.choice(choices)
    return word[:idx] + replacement + word[idx + 1 :]


def apply_omission(word: str, rng: random.Random) -> str | None:
    """Delete one character from the word."""
    if len(word) < 2:
        return None
    idx = rng.randrange(len(word))
    return word[:idx] + word[idx + 1 :]


def apply_insertion(word: str, rng: random.Random) -> str | None:
    """Insert either a doubled existing character or a random ASCII letter."""
    if not word:
        return None
    if rng.random() < 0.5:
        idx = rng.randrange(len(word))
        return word[: idx + 1] + word[idx] + word[idx + 1 :]
    pos = rng.randrange(len(word) + 1)
    ch = rng.choice(string.ascii_lowercase)
    return word[:pos] + ch + word[pos:]


def apply_transposition(word: str, rng: random.Random) -> str | None:
    """Swap two adjacent distinct characters."""
    indices = [i for i in range(len(word) - 1) if word[i] != word[i + 1]]
    if not indices:
        return None
    idx = rng.choice(indices)
    return word[:idx] + word[idx + 1] + word[idx] + word[idx + 2 :]


def apply_phonetic(word: str, rng: random.Random) -> str | None:
    """Apply one phonetic rule swap (ph<->f, c<->k, s<->z, ee<->ea, tion<->shun)."""
    matches: list[tuple[int, int, str]] = []
    for src, dst in PHONETIC_RULES:
        start = 0
        while True:
            pos = word.find(src, start)
            if pos == -1:
                break
            matches.append((pos, pos + len(src), dst))
            start = pos + 1
    if not matches:
        return None
    start, end, dst = rng.choice(matches)
    return word[:start] + dst + word[end:]


SINGLE_ERROR_FNS: dict[str, Callable[[str, random.Random], str | None]] = {
    "substitution_neighbor": apply_substitution_neighbor,
    "substitution_random": apply_substitution_random,
    "omission": apply_omission,
    "insertion": apply_insertion,
    "transposition": apply_transposition,
    "phonetic": apply_phonetic,
}


def apply_multi(word: str, rng: random.Random) -> str | None:
    """Combine two single-character typos sequentially."""
    base_ops = (
        apply_substitution_neighbor,
        apply_substitution_random,
        apply_omission,
        apply_insertion,
        apply_transposition,
    )
    first = rng.choice(base_ops)(word, rng)
    if first is None or len(first) < 2:
        return None
    second = rng.choice(base_ops)(first, rng)
    if second is None or second == word:
        return None
    return second


def corrupt_word(word: str, error_type: str, rng: random.Random) -> str | None:
    """Apply the specified typo corruption type to `word`."""
    if error_type == "multi":
        return apply_multi(word, rng)
    fn = SINGLE_ERROR_FNS.get(error_type)
    if fn is None:
        raise ValueError(f"Unknown error_type: {error_type}")
    return fn(word, rng)


def generate_synthetic_typos(
    dictionary_df: pd.DataFrame,
    n_samples: int = SYNTHETIC_SAMPLE_COUNT,
    seed: int = RANDOM_SEED,
    save_csv: bool = True,
) -> pd.DataFrame:
    """Generate `n_samples` synthetic typos balanced across all error types.

    Samples dictionary words of length >= 4 weighted by capped frequency so both
    common and rare words appear. Guarantees `typo != correct` and `typo` is not
    a valid dictionary word.
    """
    ensure_directories()
    eligible = dictionary_df[dictionary_df["word"].str.len() >= 4].reset_index(drop=True)
    if eligible.empty:
        raise ValueError("No eligible dictionary words of length >= 4.")

    words = eligible["word"].tolist()
    freqs = eligible["freq"].to_numpy(dtype=np.float64)
    cap = float(np.percentile(freqs, 75))
    weights = np.minimum(freqs, cap)
    probs = weights / weights.sum()

    vocab = set(dictionary_df["word"].astype(str))
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Precompute target counts per error type (balanced)
    per_type = n_samples // len(ERROR_TYPES)
    remainder = n_samples % len(ERROR_TYPES)
    targets = {
        err: per_type + (1 if i < remainder else 0) for i, err in enumerate(ERROR_TYPES)
    }

    rows: list[dict[str, object]] = []
    seen_pairs: set[tuple[str, str]] = set()
    batch_size = 4096

    for err_type in ERROR_TYPES:
        needed = targets[err_type]
        collected = 0
        attempts = 0
        max_attempts = needed * 30

        while collected < needed and attempts < max_attempts:
            sampled_indices = np_rng.choice(len(words), size=batch_size, p=probs)
            for idx in sampled_indices:
                if collected >= needed or attempts >= max_attempts:
                    break
                attempts += 1
                correct = words[int(idx)]
                typo = corrupt_word(correct, err_type, rng)
                if typo is None or typo == correct or typo in vocab:
                    continue
                pair = (typo, correct)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                rows.append(
                    {
                        "typo": typo,
                        "correct": correct,
                        "error_type": err_type,
                        "word_len": len(correct),
                    }
                )
                collected += 1

        if collected < needed:
            raise RuntimeError(
                f"Could only generate {collected}/{needed} samples for {err_type}."
            )

    df = pd.DataFrame(rows, columns=["typo", "correct", "error_type", "word_len"])
    # Shuffle deterministically
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    if save_csv:
        df.to_csv(SYNTHETIC_TYPOS_PATH, index=False)
        print(f"Saved {len(df):,} synthetic typos to {SYNTHETIC_TYPOS_PATH}")

    return df


if __name__ == "__main__":
    from src.data_loader import load_dictionary

    dict_df = load_dictionary()
    syn_df = generate_synthetic_typos(dict_df)
    print("\nCounts by error_type:")
    print(syn_df["error_type"].value_counts())
    print("\nSample rows:")
    print(syn_df.head(12))
