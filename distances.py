"""Four fuzzy string matching functions and a simple word suggester."""

from pathlib import Path
from rapidfuzz import distance as rf_distance

# Nearby keys on a standard US QWERTY keyboard for each lowercase letter.
QWERTY_NEIGHBORS = {
    "q": "wa", "w": "qase", "e": "wsdr", "r": "edft", "t": "rfgy",
    "y": "tghu", "u": "yhji", "i": "ujko", "o": "iklp", "p": "ol",
    "a": "qwsz", "s": "qwedxza", "d": "wersfxc", "f": "ertdgcv", "g": "rtyfhvb",
    "h": "tyugjbn", "j": "yuihknm", "k": "uiojlm", "l": "iopk", "z": "asx",
    "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn", "n": "bhjm", "m": "njk",
}


def levenshtein(a: str, b: str) -> int:
    """Return the minimum single-character edits needed to turn string a into b."""
    rows, cols = len(a) + 1, len(b) + 1
    # Create a (len(a)+1) x (len(b)+1) grid filled with zeros.
    dp = [[0] * cols for _ in range(rows)]
    # Turning a prefix of length i into an empty string takes i deletions.
    for i in range(rows):
        dp[i][0] = i
    # Turning an empty string into a prefix of length j takes j insertions.
    for j in range(cols):
        dp[0][j] = j

    # Fill the rest of the grid one cell at a time.
    for i in range(1, rows):
        for j in range(1, cols):
            # Substitution costs 0 if the letters match, otherwise 1.
            sub_cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,         # delete a letter from a
                dp[i][j - 1] + 1,         # insert a letter into a
                dp[i - 1][j - 1] + sub_cost,  # keep or replace a letter
            )
    return dp[-1][-1]


def damerau_levenshtein(a: str, b: str) -> int:
    """Return edit distance allowing adjacent letter swaps (transpositions) for cost 1."""
    rows, cols = len(a) + 1, len(b) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            sub_cost = 0 if a[i - 1] == b[j - 1] else 1
            best = min(
                dp[i - 1][j] + 1,         # deletion
                dp[i][j - 1] + 1,         # insertion
                dp[i - 1][j - 1] + sub_cost,  # substitution
            )
            # If the last two letters are swapped versions of each other, allow a swap.
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, dp[i - 2][j - 2] + 1)
            dp[i][j] = best
    return dp[-1][-1]


def jaro_winkler(a: str, b: str) -> float:
    """Return Jaro-Winkler similarity between 0.0 and 1.0 (higher is closer)."""
    return float(rf_distance.JaroWinkler.similarity(a, b))


def keyboard_levenshtein(a: str, b: str) -> float:
    """Return edit distance where QWERTY neighbor substitutions cost 0.5 instead of 1."""
    rows, cols = len(a) + 1, len(b) + 1
    dp = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = float(i)
    for j in range(cols):
        dp[0][j] = float(j)

    for i in range(1, rows):
        for j in range(1, cols):
            ch_a, ch_b = a[i - 1], b[j - 1]
            # Neighboring keys on QWERTY get half penalty; unrelated keys cost 1.0.
            if ch_a == ch_b:
                sub_cost = 0.0
            elif ch_b in QWERTY_NEIGHBORS.get(ch_a, ""):
                sub_cost = 0.5
            else:
                sub_cost = 1.0
            dp[i][j] = min(
                dp[i - 1][j] + 1.0,
                dp[i][j - 1] + 1.0,
                dp[i - 1][j - 1] + sub_cost,
            )
    return dp[-1][-1]


METHODS = {
    "levenshtein": levenshtein,
    "damerau_levenshtein": damerau_levenshtein,
    "jaro_winkler": jaro_winkler,
    "keyboard_levenshtein": keyboard_levenshtein,
}


def load_dictionary(path: Path | None = None) -> dict[str, int]:
    """Load lowercase alphabetic words and their frequencies into a plain dict."""
    dict_path = path or (Path(__file__).resolve().parent / "data" / "raw" / "frequency_dictionary_en_82_765.txt")
    dictionary: dict[str, int] = {}
    with open(dict_path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            word = parts[0].lower()
            if word.isascii() and word.isalpha():
                dictionary[word] = dictionary.get(word, 0) + int(parts[1])
    return dictionary


def suggest(word: str, dictionary: dict[str, int], method: str, k: int = 5) -> list[str]:
    """Return the top k closest dictionary words for `word` using `method`."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    word = word.lower().strip()
    if not word or k <= 0:
        return []

    score_fn = METHODS[method]
    is_similarity = method == "jaro_winkler"
    # Keep only words whose length differs from the query by at most 2 letters.
    candidates = [(w, f) for w, f in dictionary.items() if abs(len(w) - len(word)) <= 2]

    if not is_similarity:
        # Fast prefilter: keep words that differ by at most 2 unique letters first.
        w_chars = set(word)
        narrow = [(w, f) for w, f in candidates if len(w_chars - set(w)) <= 2 and len(set(w) - w_chars) <= 2]
        if len(narrow) >= k:
            candidates = narrow

    # Score every candidate; break ties by higher frequency, then alphabetically.
    scored = []
    for cand, freq in candidates:
        score = score_fn(word, cand)
        sort_score = -score if is_similarity else score
        scored.append((sort_score, -freq, cand))
    scored.sort()
    return [cand for _, _, cand in scored[:k]]
