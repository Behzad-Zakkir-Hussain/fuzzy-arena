"""Run the Fuzzy Method Arena benchmark on real and synthetic typo datasets."""

from __future__ import annotations

import gc
import time
import tracemalloc
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import (
    BENCHMARK_MAX_SAMPLES,
    BY_ERROR_TYPE_RESULTS_PATH,
    BY_LENGTH_RESULTS_PATH,
    RANDOM_SEED,
    REAL_TYPOS_PATH,
    SUMMARY_RESULTS_PATH,
    SYNTHETIC_TYPOS_PATH,
    TOP_K,
    ensure_directories,
)
from src.data_loader import load_dictionary, load_real_typos
from src.methods import BaseFuzzyMatcher, build_all_methods
from src.typo_generator import generate_synthetic_typos

LENGTH_BUCKETS: tuple[str, ...] = ("<=4", "5-7", "8-10", "11+")


def assign_length_bucket(word_len: int) -> str:
    """Map target word length to one of the four evaluation buckets."""
    if word_len <= 4:
        return "<=4"
    if word_len <= 7:
        return "5-7"
    if word_len <= 10:
        return "8-10"
    return "11+"


def stratified_sample(
    df: pd.DataFrame,
    stratify_col: str,
    max_samples: int = BENCHMARK_MAX_SAMPLES,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Return a deterministic stratified sample of up to `max_samples` rows."""
    if len(df) <= max_samples:
        return df.copy().reset_index(drop=True)

    rng = np.random.default_rng(seed)
    counts = df[stratify_col].value_counts()
    fractions = counts / len(df)
    raw_alloc = fractions * max_samples
    alloc = np.floor(raw_alloc).astype(int)

    # Ensure every non-empty stratum gets at least 1 row when feasible
    for key in alloc.index:
        if alloc[key] == 0 and counts[key] > 0:
            alloc[key] = 1

    # Adjust total to match max_samples exactly
    diff = max_samples - int(alloc.sum())
    remainders = (raw_alloc - alloc).sort_values(ascending=False)
    if diff > 0:
        for key in remainders.index[:diff]:
            if alloc[key] < counts[key]:
                alloc[key] += 1
    elif diff < 0:
        for key in remainders.index[::-1]:
            if diff == 0:
                break
            if alloc[key] > 1:
                alloc[key] -= 1
                diff += 1

    parts: list[pd.DataFrame] = []
    for key, n_take in alloc.items():
        grp = df[df[stratify_col] == key]
        take = min(int(n_take), len(grp))
        if take > 0:
            idx = rng.choice(grp.index.to_numpy(), size=take, replace=False)
            parts.append(df.loc[idx])

    sampled = pd.concat(parts, ignore_index=True)
    return sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def evaluate_matcher_on_dataset(
    matcher: BaseFuzzyMatcher,
    df: pd.DataFrame,
    dataset_name: str,
    fit_time_s: float,
    memory_mb: float,
    peak_memory_mb: float,
    k: int = TOP_K,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate a fitted matcher on a typo DataFrame and return summary + per-query results."""
    typos = df["typo"].astype(str).tolist()
    corrects = df["correct"].astype(str).tolist()
    latencies_ms: list[float] = []
    top1_hits: list[bool] = []
    top5_hits: list[bool] = []

    for typo, target in tqdm(
        zip(typos, corrects),
        total=len(typos),
        desc=f"{matcher.name} [{dataset_name}]",
        leave=False,
    ):
        t0 = time.perf_counter()
        preds = matcher.suggest(typo, k=k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        top1_hits.append(len(preds) > 0 and preds[0] == target)
        top5_hits.append(target in preds[:k])

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    summary_row = {
        "method": matcher.name,
        "dataset": dataset_name,
        "n_queries": len(typos),
        "top1_acc": float(np.mean(top1_hits)),
        "top5_acc": float(np.mean(top5_hits)),
        "mean_latency_ms": float(np.mean(lat_arr)),
        "p95_latency_ms": float(np.percentile(lat_arr, 95)),
        "fit_time_s": fit_time_s,
        "memory_mb": memory_mb,
        "peak_memory_mb": peak_memory_mb,
    }

    per_query = df.copy()
    per_query["method"] = matcher.name
    per_query["dataset"] = dataset_name
    per_query["top1_hit"] = top1_hits
    per_query["top5_hit"] = top5_hits
    per_query["latency_ms"] = latencies_ms
    return summary_row, per_query


def run_benchmark(
    max_samples: int = BENCHMARK_MAX_SAMPLES,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all methods on real and synthetic datasets and save result CSVs."""
    ensure_directories()
    np.random.seed(seed)

    dictionary_df = load_dictionary()

    if REAL_TYPOS_PATH.exists():
        real_full = pd.read_csv(REAL_TYPOS_PATH)
    else:
        real_full = load_real_typos(dictionary_df)

    if SYNTHETIC_TYPOS_PATH.exists():
        syn_full = pd.read_csv(SYNTHETIC_TYPOS_PATH)
    else:
        syn_full = generate_synthetic_typos(dictionary_df, seed=seed)

    real_full["length_bucket"] = real_full["correct"].astype(str).str.len().map(assign_length_bucket)
    syn_full["length_bucket"] = syn_full["correct"].astype(str).str.len().map(assign_length_bucket)

    real_df = stratified_sample(real_full, stratify_col="source", max_samples=max_samples, seed=seed)
    syn_df = stratified_sample(syn_full, stratify_col="error_type", max_samples=max_samples, seed=seed)

    print(
        f"\n=== Benchmark Configuration ===\n"
        f"Dictionary size: {len(dictionary_df):,} words\n"
        f"Real typos evaluated: {len(real_df):,} / {len(real_full):,} (stratified by source)\n"
        f"Synthetic typos evaluated: {len(syn_df):,} / {len(syn_full):,} (stratified by error_type)\n"
        f"Top-k: {TOP_K}, Random seed: {seed}\n"
    )

    methods = build_all_methods()
    summary_rows: list[dict[str, Any]] = []
    all_query_records: list[pd.DataFrame] = []

    for matcher in tqdm(methods, desc="Benchmarking methods"):
        gc.collect()
        tracemalloc.start()
        t0 = time.perf_counter()
        matcher.fit(dictionary_df)
        fit_time_s = time.perf_counter() - t0
        curr_bytes, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        memory_mb = curr_bytes / (1024.0 * 1024.0)
        peak_memory_mb = peak_bytes / (1024.0 * 1024.0)

        for dataset_name, df in (("real", real_df), ("synthetic", syn_df)):
            s_row, q_df = evaluate_matcher_on_dataset(
                matcher=matcher,
                df=df,
                dataset_name=dataset_name,
                fit_time_s=fit_time_s,
                memory_mb=memory_mb,
                peak_memory_mb=peak_memory_mb,
                k=TOP_K,
            )
            summary_rows.append(s_row)
            all_query_records.append(q_df)

        # Free matcher internals after evaluating both datasets
        del matcher
        gc.collect()

    summary_df = pd.DataFrame(summary_rows)
    combined_queries = pd.concat(all_query_records, ignore_index=True)

    # Breakdown by error_type (synthetic)
    syn_queries = combined_queries[combined_queries["dataset"] == "synthetic"]
    by_error_df = (
        syn_queries.groupby(["method", "error_type"], as_index=False)
        .agg(
            n_queries=("top1_hit", "count"),
            top1_acc=("top1_hit", "mean"),
            top5_acc=("top5_hit", "mean"),
        )
    )

    # Breakdown by length bucket (real & synthetic)
    by_length_df = (
        combined_queries.groupby(["method", "dataset", "length_bucket"], as_index=False)
        .agg(
            n_queries=("top1_hit", "count"),
            top1_acc=("top1_hit", "mean"),
            top5_acc=("top5_hit", "mean"),
        )
    )
    bucket_order = {b: i for i, b in enumerate(LENGTH_BUCKETS)}
    by_length_df["_order"] = by_length_df["length_bucket"].map(bucket_order)
    by_length_df = (
        by_length_df.sort_values(["dataset", "method", "_order"])
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )

    summary_df.to_csv(SUMMARY_RESULTS_PATH, index=False)
    by_error_df.to_csv(BY_ERROR_TYPE_RESULTS_PATH, index=False)
    by_length_df.to_csv(BY_LENGTH_RESULTS_PATH, index=False)

    print("\n=== Benchmark Summary ===")
    display_df = summary_df.copy()
    display_df["top1_acc"] = (display_df["top1_acc"] * 100).round(2)
    display_df["top5_acc"] = (display_df["top5_acc"] * 100).round(2)
    display_df["mean_latency_ms"] = display_df["mean_latency_ms"].round(3)
    display_df["p95_latency_ms"] = display_df["p95_latency_ms"].round(3)
    display_df["fit_time_s"] = display_df["fit_time_s"].round(3)
    display_df["memory_mb"] = display_df["memory_mb"].round(2)
    print(display_df.to_string(index=False))

    print(f"\nSaved results to:\n  - {SUMMARY_RESULTS_PATH}\n  - {BY_ERROR_TYPE_RESULTS_PATH}\n  - {BY_LENGTH_RESULTS_PATH}")
    return summary_df, by_error_df, by_length_df


if __name__ == "__main__":
    run_benchmark()
