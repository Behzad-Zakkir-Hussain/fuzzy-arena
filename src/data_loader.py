"""Download, cache, and parse dictionary and real-world typo datasets."""

from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from src.config import (
    DICT_FALLBACK_URL,
    DICT_URL,
    NORVIG_TESTSET1_URL,
    NORVIG_TESTSET2_URL,
    RAW_DICT_PATH,
    RAW_NORVIG1_PATH,
    RAW_NORVIG2_PATH,
    RAW_WIKI_PATH,
    REAL_TYPOS_PATH,
    WIKIPEDIA_TYPOS_URL,
    ensure_directories,
)

USER_AGENT = "FuzzyMethodArena/1.0 (mailto:research@example.org) python-requests"
ALPHA_ASCII_RE = re.compile(r"^[a-z]+$")


def _is_alpha_ascii(token: str) -> bool:
    """Return True if token consists strictly of lowercase ASCII letters a-z."""
    return bool(ALPHA_ASCII_RE.match(token))


def download_file(
    url: str,
    dest_path: Path,
    force: bool = False,
    timeout: int = 30,
) -> Path:
    """Download a file via HTTP GET with a tqdm progress bar and local caching.

    Skips downloading if `dest_path` already exists and is non-empty unless `force=True`.
    """
    ensure_directories()
    if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
        print(f"[cache hit] Using cached file: {dest_path}")
        return dest_path

    headers = {"User-Agent": USER_AGENT}
    print(f"[downloading] {url} -> {dest_path}")
    with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        total_size = int(resp.headers.get("content-length", 0))
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
        with (
            open(tmp_path, "wb") as fh,
            tqdm(
                total=total_size if total_size > 0 else None,
                unit="B",
                unit_scale=True,
                desc=dest_path.name,
            ) as pbar,
        ):
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    fh.write(chunk)
                    pbar.update(len(chunk))
        tmp_path.replace(dest_path)

    return dest_path


def load_dictionary(force_download: bool = False) -> pd.DataFrame:
    """Download (if needed) and parse the SymSpell English frequency dictionary.

    Returns a DataFrame with columns ['word', 'freq'], lowercased, ASCII alphabetic only,
    aggregated by word and sorted by descending frequency.
    """
    try:
        raw_path = download_file(DICT_URL, RAW_DICT_PATH, force=force_download)
    except requests.RequestException:
        raw_path = download_file(DICT_FALLBACK_URL, RAW_DICT_PATH, force=force_download)
    records: list[tuple[str, int]] = []
    skipped = 0

    with open(raw_path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            word = parts[0].strip().lower()
            try:
                freq = int(parts[1])
            except ValueError:
                skipped += 1
                continue
            if not _is_alpha_ascii(word) or freq <= 0:
                skipped += 1
                continue
            records.append((word, freq))

    df = pd.DataFrame(records, columns=["word", "freq"])
    # Aggregate in case case-folding merges entries
    df = (
        df.groupby("word", as_index=False)["freq"]
        .sum()
        .sort_values(["freq", "word"], ascending=[False, True])
        .reset_index(drop=True)
    )
    print(
        f"[dictionary] Loaded {len(df):,} unique alphabetic words "
        f"(skipped {skipped:,} non-alphabetic/invalid rows)."
    )
    return df


def parse_wikipedia_misspellings(raw_path: Path) -> pd.DataFrame:
    """Parse Wikipedia's Lists of common misspellings/For machines page.

    Expects lines of the form `typo->correction` (inside <pre> blocks in HTML or raw text).
    Skips entries with multiple comma-separated corrections or non-alphabetic characters.
    """
    text = raw_path.read_text(encoding="utf-8", errors="replace")

    # If HTML, prefer content inside <pre>...</pre> blocks if present
    pre_blocks = re.findall(r"<pre[^>]*>(.*?)</pre>", text, flags=re.DOTALL | re.IGNORECASE)
    if pre_blocks:
        body = "\n".join(pre_blocks)
        body = re.sub(r"<[^>]+>", "", body)
        body = html.unescape(body)
    else:
        body = html.unescape(text)

    rows: list[dict[str, str]] = []
    skipped_multi = 0
    skipped_nonalpha = 0

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if "->" not in line:
            continue
        typo_part, corr_part = line.split("->", 1)
        typo = typo_part.strip().lower()
        corr = corr_part.strip().lower()

        # Skip multiple comma-separated corrections
        if "," in corr:
            skipped_multi += 1
            continue

        if not (_is_alpha_ascii(typo) and _is_alpha_ascii(corr)):
            skipped_nonalpha += 1
            continue

        if typo == corr:
            continue

        rows.append({"typo": typo, "correct": corr, "source": "wikipedia"})

    df = pd.DataFrame(rows, columns=["typo", "correct", "source"])
    print(
        f"[wikipedia] Parsed {len(df):,} pairs "
        f"(skipped {skipped_multi:,} multi-correction, {skipped_nonalpha:,} non-alphabetic)."
    )
    return df


def parse_norvig_testset(raw_path: Path, source_name: str) -> pd.DataFrame:
    """Parse Norvig spelling test set files (`correct: typo1 typo2 ...`)."""
    text = raw_path.read_text(encoding="utf-8", errors="replace")
    rows: list[dict[str, str]] = []
    skipped_nonalpha = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        corr_part, typos_part = line.split(":", 1)
        correct = corr_part.strip().lower()
        if not _is_alpha_ascii(correct):
            skipped_nonalpha += 1
            continue

        for token in typos_part.strip().split():
            typo = token.strip().lower()
            if not _is_alpha_ascii(typo):
                skipped_nonalpha += 1
                continue
            if typo == correct:
                continue
            rows.append({"typo": typo, "correct": correct, "source": source_name})

    df = pd.DataFrame(rows, columns=["typo", "correct", "source"])
    print(
        f"[{source_name}] Parsed {len(df):,} pairs "
        f"(skipped {skipped_nonalpha:,} non-alphabetic)."
    )
    return df


def load_real_typos(
    dictionary_df: pd.DataFrame,
    force_download: bool = False,
    save_csv: bool = True,
) -> pd.DataFrame:
    """Download, parse, filter by dictionary coverage, and merge real typo datasets.

    Saves to `data/processed/real_typos.csv` with columns ['typo', 'correct', 'source'].
    """
    ensure_directories()
    if REAL_TYPOS_PATH.exists() and not force_download:
        df = pd.read_csv(REAL_TYPOS_PATH)
        print(f"[cache hit] Loaded processed real typos from {REAL_TYPOS_PATH}: {len(df):,} rows.")
        return df

    wiki_path = download_file(WIKIPEDIA_TYPOS_URL, RAW_WIKI_PATH, force=force_download)
    norvig1_path = download_file(NORVIG_TESTSET1_URL, RAW_NORVIG1_PATH, force=force_download)
    norvig2_path = download_file(NORVIG_TESTSET2_URL, RAW_NORVIG2_PATH, force=force_download)

    df_wiki = parse_wikipedia_misspellings(wiki_path)
    df_n1 = parse_norvig_testset(norvig1_path, "norvig_testset1")
    df_n2 = parse_norvig_testset(norvig2_path, "norvig_testset2")

    merged = pd.concat([df_wiki, df_n1, df_n2], ignore_index=True)
    total_before = len(merged)

    vocab = set(dictionary_df["word"].astype(str))
    in_dict_mask = merged["correct"].isin(vocab)
    dropped_oov = int((~in_dict_mask).sum())
    filtered = merged[in_dict_mask].copy()

    # Deduplicate exact (typo, correct) pairs while preserving first source
    before_dedup = len(filtered)
    filtered = filtered.drop_duplicates(subset=["typo", "correct"], keep="first").reset_index(
        drop=True
    )
    dropped_dups = before_dedup - len(filtered)

    print("\n=== Real Typos Coverage Report ===")
    print(f"Total parsed pairs (all sources): {total_before:,}")
    for src, grp in merged.groupby("source"):
        src_in = int(grp["correct"].isin(vocab).sum())
        src_drop = len(grp) - src_in
        pct = (src_in / len(grp) * 100.0) if len(grp) else 0.0
        print(f"  - {src}: {len(grp):,} parsed -> {src_in:,} in dict ({pct:.1f}%), dropped {src_drop:,}")
    print(f"Total dropped (target not in dictionary): {dropped_oov:,}")
    print(f"Total dropped (duplicate typo->correct):  {dropped_dups:,}")
    print(f"Final real_typos dataset size:            {len(filtered):,}")

    if save_csv:
        filtered.to_csv(REAL_TYPOS_PATH, index=False)
        print(f"Saved real typos to {REAL_TYPOS_PATH}")

    return filtered


if __name__ == "__main__":
    dict_df = load_dictionary()
    real_df = load_real_typos(dict_df)
    print(real_df.head(10))
