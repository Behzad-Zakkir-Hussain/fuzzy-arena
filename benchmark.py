"""Benchmark the four fuzzy matching methods on 1,000 labeled typos."""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from distances import METHODS, load_dictionary, suggest

ERROR_LABELS = {
    "transposition": "swap",
    "omission": "missing letter",
    "insertion": "extra letter",
    "substitution_neighbor": "keyboard slip",
}


def load_typo_sample(csv_path: Path, sample_size: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Load synthetic typos and take an even sample across the four error types."""
    df = pd.read_csv(csv_path)
    df = df[df["error_type"].isin(ERROR_LABELS)].copy()
    df["error_type"] = df["error_type"].map(ERROR_LABELS)

    # Sample an equal number of typos from each of the 4 error categories.
    per_type = sample_size // len(ERROR_LABELS)
    parts = [
        group.sample(n=per_type, random_state=seed)
        for _, group in df.groupby("error_type")
    ]
    return pd.concat(parts, ignore_index=True)


def evaluate_method(method: str, typos_df: pd.DataFrame, dictionary: dict[str, int]) -> tuple[dict, list[dict]]:
    """Run one method on all typos and collect accuracy, speed, and per-query hits."""
    top1_hits = 0
    top5_hits = 0
    total_time = 0.0
    records = []

    for row in typos_df.itertuples(index=False):
        t0 = time.perf_counter()
        preds = suggest(row.typo, dictionary, method, k=5)
        total_time += time.perf_counter() - t0

        hit1 = bool(preds) and preds[0] == row.correct
        hit5 = row.correct in preds
        top1_hits += int(hit1)
        top5_hits += int(hit5)
        records.append({"method": method, "error_type": row.error_type, "top1": hit1})

    n = len(typos_df)
    summary = {
        "method": method,
        "top1_acc": round(top1_hits / n * 100, 2),
        "top5_acc": round(top5_hits / n * 100, 2),
        "avg_time_ms": round(total_time / n * 1000, 2),
    }
    return summary, records


def save_heatmap(records_df: pd.DataFrame, out_path: Path) -> None:
    """Create and save a PNG heatmap of Top-1 accuracy by method and error type."""
    pivot = records_df.pivot_table(index="method", columns="error_type", values="top1", aggfunc="mean") * 100
    col_order = ["swap", "missing letter", "extra letter", "keyboard slip"]
    pivot = pivot[[c for c in col_order if c in pivot.columns]]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlGnBu", vmin=0, vmax=100, ax=ax)
    ax.set_title("Top-1 Accuracy (%) by Method and Error Type")
    ax.set_xlabel("Error Type")
    ax.set_ylabel("Method")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    """Run the benchmark, print tables, and save CSVs and the heatmap PNG."""
    root = Path(__file__).resolve().parent
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)

    dictionary = load_dictionary()
    typos_df = load_typo_sample(root / "data" / "processed" / "synthetic_typos.csv", sample_size=1000)
    print(f"Loaded {len(dictionary):,} dictionary words and {len(typos_df)} sampled typos.")

    summaries = []
    all_records = []
    for method in METHODS:
        summary, records = evaluate_method(method, typos_df, dictionary)
        summaries.append(summary)
        all_records.extend(records)
        print(f"Finished {method}: Top-1={summary['top1_acc']}%, Top-5={summary['top5_acc']}%, {summary['avg_time_ms']} ms/word")

    summary_df = pd.DataFrame(summaries)
    records_df = pd.DataFrame(all_records)
    by_error_df = (records_df.groupby(["method", "error_type"])["top1"].mean() * 100).round(2).unstack()

    print("\n=== Summary Table ===")
    print(summary_df.to_string(index=False))
    print("\n=== Top-1 Accuracy (%) by Error Type ===")
    print(by_error_df.to_string())

    summary_df.to_csv(results_dir / "summary.csv", index=False)
    by_error_df.to_csv(results_dir / "by_error_type.csv")
    save_heatmap(records_df, results_dir / "error_type_heatmap.png")
    print(f"\nSaved results to {results_dir}")


if __name__ == "__main__":
    main()
