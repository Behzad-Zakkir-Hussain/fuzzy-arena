"""Fuzzy string matching and spelling correction methods with a unified interface."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Callable

import jellyfish
import numpy as np
import pandas as pd
from rapidfuzz import distance as rf_distance
from rapidfuzz import process as rf_process
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from symspellpy import SymSpell, Verbosity

from src.config import TOP_K
from src.typo_generator import QWERTY_NEIGHBORS


def levenshtein_dp(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance via O(min(m, n)) space dynamic programming."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(
                min(
                    prev[j] + 1,       # deletion
                    curr[j - 1] + 1,   # insertion
                    prev[j - 1] + cost # substitution
                )
            )
        prev = curr
    return prev[-1]


def damerau_osa_dp(a: str, b: str) -> int:
    """Compute Optimal String Alignment (restricted Damerau-Levenshtein) distance."""
    m, n = len(a), len(b)
    if a == b:
        return 0
    if m == 0:
        return n
    if n == 0:
        return m

    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            best = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, dp[i - 2][j - 2] + 1)
            dp[i][j] = best
    return dp[m][n]


def keyboard_weighted_osa_distance(a: str, b: str) -> float:
    """Compute weighted edit distance using QWERTY adjacency and cheaper transpositions.

    Costs:
      - insertion / deletion: 1.0
      - substitution (QWERTY-adjacent): 0.5
      - substitution (non-adjacent): 1.0
      - adjacent transposition: 0.7
    """
    m, n = len(a), len(b)
    if a == b:
        return 0.0
    if m == 0:
        return float(n)
    if n == 0:
        return float(m)

    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = float(i)
    for j in range(n + 1):
        dp[0][j] = float(j)

    for i in range(1, m + 1):
        ch_a = a[i - 1]
        neighbors_a = QWERTY_NEIGHBORS.get(ch_a, "")
        for j in range(1, n + 1):
            ch_b = b[j - 1]
            if ch_a == ch_b:
                sub_cost = 0.0
            elif ch_b in neighbors_a:
                sub_cost = 0.5
            else:
                sub_cost = 1.0

            best = min(
                dp[i - 1][j] + 1.0,
                dp[i][j - 1] + 1.0,
                dp[i - 1][j - 1] + sub_cost,
            )
            if i > 1 and j > 1 and ch_a == b[j - 2] and a[i - 2] == ch_b:
                best = min(best, dp[i - 2][j - 2] + 0.7)
            dp[i][j] = best

    return dp[m][n]


class BaseFuzzyMatcher(ABC):
    """Abstract base class for all spelling correction / fuzzy matching methods."""

    name: str = "Base"

    def __init__(self) -> None:
        self.words: list[str] = []
        self.vocab: set[str] = set()
        self.freq_map: dict[str, int] = {}
        self.total_freq: int = 0
        self._words_by_len: dict[int, list[str]] = {}
        self._len_window_cache: dict[tuple[int, int], list[str]] = {}

    def fit(self, dictionary_df: pd.DataFrame) -> BaseFuzzyMatcher:
        """Fit the matcher on a dictionary DataFrame with columns ['word', 'freq']."""
        ordered = dictionary_df.sort_values(
            ["freq", "word"], ascending=[False, True]
        ).reset_index(drop=True)
        self.words = ordered["word"].astype(str).tolist()
        self.vocab = set(self.words)
        freqs = ordered["freq"].astype(int).tolist()
        self.freq_map = dict(zip(self.words, freqs))
        self.total_freq = int(sum(freqs))

        by_len: dict[int, list[str]] = defaultdict(list)
        for word in self.words:
            by_len[len(word)].append(word)
        self._words_by_len = dict(by_len)
        self._len_window_cache.clear()
        self._fit_impl(ordered)
        return self

    def _fit_impl(self, ordered_df: pd.DataFrame) -> None:
        """Hook for subclass-specific fitting logic."""

    def get_length_filtered_candidates(self, query: str, max_len_diff: int = 2) -> list[str]:
        """Return dictionary words within `max_len_diff` of `len(query)`, ordered by frequency."""
        q_len = len(query)
        key = (q_len, max_len_diff)
        cached = self._len_window_cache.get(key)
        if cached is not None:
            return cached

        cands: list[str] = []
        for length in range(max(1, q_len - max_len_diff), q_len + max_len_diff + 1):
            cands.extend(self._words_by_len.get(length, ()))
        # Preserve descending frequency order across merged length buckets
        cands.sort(key=self.freq_map.__getitem__, reverse=True)
        self._len_window_cache[key] = cands
        return cands

    @abstractmethod
    def suggest(self, query: str, k: int = TOP_K) -> list[str]:
        """Return up to `k` candidate dictionary words for `query`."""

    def correct_sentence_tokens(self, sentence: str) -> list[tuple[str, str, bool]]:
        """Correct a whitespace-tokenized sentence using top-1 suggestions for unknown tokens.

        Tokens already in the dictionary are kept unchanged. Returns a list of
        `(original_token, corrected_token, was_corrected)` tuples.
        """
        results: list[tuple[str, str, bool]] = []
        for token in sentence.strip().split():
            token_lc = token.lower()
            if token_lc in self.vocab:
                results.append((token, token, False))
                continue
            preds = self.suggest(token_lc, k=1)
            if preds and preds[0] != token_lc:
                results.append((token, preds[0], True))
            else:
                results.append((token, token, False))
        return results

    def correct_sentence(self, sentence: str) -> str:
        """Return the corrected sentence string with unknown tokens replaced by top-1."""
        return " ".join(out_tok for _, out_tok, _ in self.correct_sentence_tokens(sentence))


class _RapidFuzzDistanceMatcher(BaseFuzzyMatcher):
    """Shared base for RapidFuzz distance-based matchers with length prefiltering."""

    def __init__(self, scorer: Callable[..., float | int], max_len_diff: int = 2) -> None:
        super().__init__()
        self._scorer = scorer
        self._max_len_diff = max_len_diff

    def suggest(self, query: str, k: int = TOP_K) -> list[str]:
        query = query.lower().strip()
        if not query or k <= 0:
            return []
        candidates = self.get_length_filtered_candidates(query, self._max_len_diff)
        if not candidates:
            candidates = self.words

        # Extract a larger pool so frequency tie-breaking is exact
        pool_limit = max(k * 10, 50)
        matches = rf_process.extract(
            query,
            candidates,
            scorer=self._scorer,
            limit=pool_limit,
        )
        matches.sort(key=lambda item: (item[1], -self.freq_map[item[0]], item[0]))
        return [item[0] for item in matches[:k]]


class LevenshteinMatcher(_RapidFuzzDistanceMatcher):
    """Levenshtein edit distance using RapidFuzz C++ scorer with length prefiltering."""

    name = "Levenshtein"

    def __init__(self, max_len_diff: int = 2) -> None:
        super().__init__(scorer=rf_distance.Levenshtein.distance, max_len_diff=max_len_diff)


class DamerauLevenshteinMatcher(_RapidFuzzDistanceMatcher):
    """Optimal String Alignment (Damerau-Levenshtein) matcher via RapidFuzz OSA."""

    name = "Damerau-Levenshtein"

    def __init__(self, max_len_diff: int = 2) -> None:
        super().__init__(scorer=rf_distance.OSA.distance, max_len_diff=max_len_diff)


class JaroWinklerMatcher(BaseFuzzyMatcher):
    """Jaro-Winkler similarity matcher via RapidFuzz."""

    name = "Jaro-Winkler"

    def suggest(self, query: str, k: int = TOP_K) -> list[str]:
        query = query.lower().strip()
        if not query or k <= 0:
            return []
        pool_limit = max(k * 10, 50)
        matches = rf_process.extract(
            query,
            self.words,
            scorer=rf_distance.JaroWinkler.similarity,
            limit=pool_limit,
        )
        matches.sort(key=lambda item: (-item[1], -self.freq_map[item[0]], item[0]))
        return [item[0] for item in matches[:k]]


class CharTrigramTFIDFMatcher(BaseFuzzyMatcher):
    """Character trigram (char_wb) TF-IDF cosine similarity over a sparse matrix."""

    name = "Char-Trigram TF-IDF"

    def __init__(self) -> None:
        super().__init__()
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix: csr_matrix | None = None

    def _fit_impl(self, ordered_df: pd.DataFrame) -> None:
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 3),
            lowercase=False,
            dtype=np.float32,
        )
        self._matrix = self._vectorizer.fit_transform(self.words)

    def suggest(self, query: str, k: int = TOP_K) -> list[str]:
        query = query.lower().strip()
        if not query or k <= 0 or self._vectorizer is None or self._matrix is None:
            return []

        q_vec = self._vectorizer.transform([query])
        if q_vec.nnz == 0:
            return self.words[:k]

        sims = (self._matrix @ q_vec.T).toarray().ravel()
        nonzero_idx = np.flatnonzero(sims > 0)
        if len(nonzero_idx) == 0:
            return self.words[:k]

        # Break similarity ties by smaller index (higher frequency, since self.words is sorted)
        order = np.lexsort((nonzero_idx, -sims[nonzero_idx]))
        top_indices = nonzero_idx[order[:k]]
        results = [self.words[int(idx)] for idx in top_indices]

        if len(results) < k:
            seen = set(results)
            for w in self.words:
                if w not in seen:
                    results.append(w)
                    if len(results) == k:
                        break
        return results


class _PhoneticBaseMatcher(BaseFuzzyMatcher):
    """Base matcher for phonetic hash buckets ranked by frequency then edit distance."""

    def __init__(self, encoder: Callable[[str], str]) -> None:
        super().__init__()
        self._encoder = encoder
        self._buckets: dict[str, list[str]] = {}

    def _fit_impl(self, ordered_df: pd.DataFrame) -> None:
        buckets: dict[str, list[str]] = defaultdict(list)
        for word in self.words:
            code = self._encoder(word)
            if code:
                buckets[code].append(word)
        self._buckets = dict(buckets)

    def suggest(self, query: str, k: int = TOP_K) -> list[str]:
        query = query.lower().strip()
        if not query or k <= 0:
            return []
        code = self._encoder(query)
        candidates = self._buckets.get(code, [])
        if not candidates:
            return []
        # Candidates are already sorted by (-freq, word); check top window for edit distance ties
        window = candidates[: max(k * 10, 50)]
        ranked = sorted(
            window,
            key=lambda w: (-self.freq_map[w], rf_distance.Levenshtein.distance(query, w), w),
        )
        return ranked[:k]


class SoundexMatcher(_PhoneticBaseMatcher):
    """Phonetic matching using Soundex via jellyfish."""

    name = "Soundex"

    def __init__(self) -> None:
        super().__init__(encoder=jellyfish.soundex)


class MetaphoneMatcher(_PhoneticBaseMatcher):
    """Phonetic matching using Metaphone via jellyfish (nearest equivalent to Double Metaphone)."""

    name = "Metaphone"

    def __init__(self) -> None:
        super().__init__(encoder=jellyfish.metaphone)


class SymSpellMatcher(BaseFuzzyMatcher):
    """SymSpell symmetric delete spelling correction (max_edit_distance=2)."""

    name = "SymSpell"

    def __init__(self, max_edit_distance: int = 2, prefix_length: int = 7) -> None:
        super().__init__()
        self._max_edit_distance = max_edit_distance
        self._prefix_length = prefix_length
        self._symspell: SymSpell | None = None

    def _fit_impl(self, ordered_df: pd.DataFrame) -> None:
        ss = SymSpell(
            max_dictionary_edit_distance=self._max_edit_distance,
            prefix_length=self._prefix_length,
        )
        for word, freq in zip(ordered_df["word"], ordered_df["freq"]):
            ss.create_dictionary_entry(str(word), int(freq))
        self._symspell = ss

    def suggest(self, query: str, k: int = TOP_K) -> list[str]:
        query = query.lower().strip()
        if not query or k <= 0 or self._symspell is None:
            return []
        items = self._symspell.lookup(
            query,
            Verbosity.ALL,
            max_edit_distance=self._max_edit_distance,
            include_unknown=False,
        )
        return [item.term for item in items[:k]]


class KeyboardWeightedEditMatcher(BaseFuzzyMatcher):
    """Keyboard-aware weighted OSA matcher (adjacent sub=0.5, transposition=0.7).

    Prefilters candidates using length diff <= 2 and C++ OSA distance before
    applying exact weighted DP on the top candidate pool.
    """

    name = "Keyboard-Aware Edit"

    def __init__(self, max_len_diff: int = 2, shortlist_size: int = 200) -> None:
        super().__init__()
        self._max_len_diff = max_len_diff
        self._shortlist_size = shortlist_size

    def suggest(self, query: str, k: int = TOP_K) -> list[str]:
        query = query.lower().strip()
        if not query or k <= 0:
            return []
        candidates = self.get_length_filtered_candidates(query, self._max_len_diff)
        if not candidates:
            candidates = self.words

        shortlist = rf_process.extract(
            query,
            candidates,
            scorer=rf_distance.OSA.distance,
            limit=self._shortlist_size,
        )
        scored = [
            (
                keyboard_weighted_osa_distance(query, word),
                -self.freq_map[word],
                word,
            )
            for word, _, _ in shortlist
        ]
        scored.sort()
        return [item[2] for item in scored[:k]]


class NorvigNoisyChannelMatcher(BaseFuzzyMatcher):
    """Norvig-style noisy channel: candidates within edit distance 2 scored by log P(word) - penalty * edits."""

    name = "Norvig Noisy Channel"

    def __init__(self, max_edit_distance: int = 2, edit_penalty: float = 10.0) -> None:
        super().__init__()
        self._max_edit_distance = max_edit_distance
        self._edit_penalty = edit_penalty
        self._log_probs: dict[str, float] = {}

    def _fit_impl(self, ordered_df: pd.DataFrame) -> None:
        log_total = math.log(self.total_freq)
        self._log_probs = {
            w: math.log(f) - log_total for w, f in self.freq_map.items()
        }

    def suggest(self, query: str, k: int = TOP_K) -> list[str]:
        query = query.lower().strip()
        if not query or k <= 0:
            return []
        candidates = self.get_length_filtered_candidates(query, self._max_edit_distance)
        if not candidates:
            return []

        within_dist = rf_process.extract(
            query,
            candidates,
            scorer=rf_distance.OSA.distance,
            score_cutoff=self._max_edit_distance,
            limit=None,
        )
        if not within_dist:
            return []

        scored = [
            (
                self._log_probs[word] - self._edit_penalty * dist,
                -self.freq_map[word],
                word,
            )
            for word, dist, _ in within_dist
        ]
        scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [item[2] for item in scored[:k]]


def build_all_methods() -> list[BaseFuzzyMatcher]:
    """Instantiate all benchmarked fuzzy matching methods in display order."""
    return [
        LevenshteinMatcher(),
        DamerauLevenshteinMatcher(),
        JaroWinklerMatcher(),
        CharTrigramTFIDFMatcher(),
        SoundexMatcher(),
        MetaphoneMatcher(),
        SymSpellMatcher(),
        KeyboardWeightedEditMatcher(),
        NorvigNoisyChannelMatcher(),
    ]


if __name__ == "__main__":
    import time
    from src.data_loader import load_dictionary

    dict_df = load_dictionary()
    methods = build_all_methods()
    query = "recieve"
    print(f"\nSmoke test for query='{query}':")
    for m in methods:
        t0 = time.perf_counter()
        m.fit(dict_df)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        preds = m.suggest(query, k=5)
        q_ms = (time.perf_counter() - t1) * 1000
        print(f"  {m.name:<24} fit={fit_s:5.2f}s  query={q_ms:6.2f}ms  -> {preds}")
