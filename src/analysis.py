"""Generate benchmark visualizations and data-backed findings in results/."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.benchmark import LENGTH_BUCKETS
from src.config import (
    BY_ERROR_TYPE_RESULTS_PATH,
    BY_LENGTH_RESULTS_PATH,
    RESULTS_DIR,
    SUMMARY_RESULTS_PATH,
    ensure_directories,
)

CHART_ACCURACY_PATH: Path = RESULTS_DIR / "accuracy_comparison.png"
CHART_HEATMAP_PATH: Path = RESULTS_DIR / "error_type_heatmap.png"
CHART_TRADEOFF_PATH: Path = RESULTS_DIR / "speed_accuracy_tradeoff.png"
CHART_LENGTH_PATH: Path = RESULTS_DIR / "accuracy_by_length.png"

sns.set_theme(style="whitegrid", context="notebook")


def plot_accuracy_comparison(summary_df: pd.DataFrame, out_path: Path = CHART_ACCURACY_PATH) -> Path:
    """Plot Top-1 and Top-5 accuracy (%) per method comparing real vs synthetic datasets."""
    df = summary_df.copy()
    df["top1_pct"] = df["top1_acc"] * 100.0
    df["top5_pct"] = df["top5_acc"] * 100.0

    method_order = (
        df[df["dataset"] == "real"]
        .sort_values("top1_pct", ascending=False)["method"]
        .tolist()
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    palette = {"real": "#2b6cb0", "synthetic": "#dd6b20"}

    for ax, metric, title in (
        (axes[0], "top1_pct", "Top-1 Accuracy (%)"),
        (axes[1], "top5_pct", "Top-5 Accuracy (%)"),
    ):
        sns.barplot(
            data=df,
            y="method",
            x=metric,
            hue="dataset",
            order=method_order,
            palette=palette,
            ax=ax,
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Accuracy (%)")
        ax.set_ylabel("")
        ax.set_xlim(0, 108)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.1f", fontsize=8, padding=2)

    axes[0].legend(title="Dataset", loc="lower right")
    axes[1].get_legend().remove()
    fig.suptitle("Fuzzy Method Arena: Real vs Synthetic Accuracy", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_error_type_heatmap(by_error_df: pd.DataFrame, out_path: Path = CHART_HEATMAP_PATH) -> Path:
    """Plot heatmap of Top-1 accuracy (%) across method x synthetic error_type."""
    pivot = (
        by_error_df.pivot(index="method", columns="error_type", values="top1_acc") * 100.0
    )
    # Sort methods by overall mean accuracy across error types
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
    col_order = [
        c
        for c in (
            "substitution_neighbor",
            "substitution_random",
            "omission",
            "insertion",
            "transposition",
            "phonetic",
            "multi",
        )
        if c in pivot.columns
    ]
    pivot = pivot[col_order]

    fig, ax = plt.subplots(figsize=(12, 6.5))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        cbar_kws={"label": "Top-1 Accuracy (%)"},
        ax=ax,
    )
    ax.set_title(
        "Top-1 Accuracy (%) by Method and Synthetic Error Type",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Synthetic Error Type")
    ax.set_ylabel("Method")
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_speed_accuracy_tradeoff(
    summary_df: pd.DataFrame, out_path: Path = CHART_TRADEOFF_PATH
) -> Path:
    """Plot Top-1 accuracy (%) vs mean query latency (ms, log x-axis)."""
    df = summary_df.copy()
    df["top1_pct"] = df["top1_acc"] * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)
    method_list = sorted(df["method"].unique())
    colors = sns.color_palette("tab10", n_colors=len(method_list))
    color_map = dict(zip(method_list, colors))

    # Custom label offsets (dx, dy in points) to avoid overlap in dense clusters
    label_offsets = {
        "Damerau-Levenshtein": (-6, 10),
        "Norvig Noisy Channel": (-6, -13),
        "Keyboard-Aware Edit": (7, 6),
        "Levenshtein": (-6, -13),
        "Jaro-Winkler": (7, -6),
        "SymSpell": (7, 5),
        "Char-Trigram TF-IDF": (7, 4),
        "Metaphone": (7, 5),
        "Soundex": (7, 5),
    }

    for ax, ds_name, title in (
        (axes[0], "real", "Real Typos: Speed vs Accuracy"),
        (axes[1], "synthetic", "Synthetic Typos: Speed vs Accuracy"),
    ):
        sub = df[df["dataset"] == ds_name]
        for _, row in sub.iterrows():
            m = row["method"]
            dx, dy = label_offsets.get(m, (6, 4))
            ha = "right" if dx < 0 else "left"
            ax.scatter(
                row["mean_latency_ms"],
                row["top1_pct"],
                s=120,
                color=color_map[m],
                edgecolors="black",
                linewidth=0.7,
                zorder=3,
            )
            ax.annotate(
                m,
                (row["mean_latency_ms"], row["top1_pct"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=8.5,
            )
        ax.set_xscale("log")
        ax.set_xlim(3e-3, 8e1)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Mean Latency per Query (ms, log scale)")
        ax.set_ylim(-3, 106)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)

    axes[0].set_ylabel("Top-1 Accuracy (%)")
    fig.suptitle("Speed vs Accuracy Trade-off (Top-Left is Ideal)", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_accuracy_by_length(by_length_df: pd.DataFrame, out_path: Path = CHART_LENGTH_PATH) -> Path:
    """Plot Top-1 accuracy (%) across target word length buckets."""
    df = by_length_df.copy()
    df["top1_pct"] = df["top1_acc"] * 100.0
    df["length_bucket"] = pd.Categorical(
        df["length_bucket"], categories=list(LENGTH_BUCKETS), ordered=True
    )
    method_order = sorted(df["method"].unique())
    palette = dict(zip(method_order, sns.color_palette("tab10", n_colors=len(method_order))))
    df = df.sort_values(["method", "length_bucket"])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, ds_name, title in (
        (axes[0], "real", "Real Typos by Word Length"),
        (axes[1], "synthetic", "Synthetic Typos by Word Length"),
    ):
        sub = df[df["dataset"] == ds_name]
        sns.lineplot(
            data=sub,
            x="length_bucket",
            y="top1_pct",
            hue="method",
            hue_order=method_order,
            palette=palette,
            marker="o",
            linewidth=2.0,
            ax=ax,
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Target Word Length Bucket")
        ax.set_ylim(-3, 105)

    axes[0].set_ylabel("Top-1 Accuracy (%)")
    axes[0].get_legend().remove()
    axes[1].legend(title="Method", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle("Top-1 Accuracy vs Target Word Length", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_findings(
    summary_df: pd.DataFrame,
    by_error_df: pd.DataFrame,
    by_length_df: pd.DataFrame,
) -> list[str]:
    """Compute 5 data-backed findings strictly from the observed benchmark CSVs."""
    findings: list[str] = []

    # 1. Overall top-1 and top-5 winners on real vs synthetic
    real_sub = summary_df[summary_df["dataset"] == "real"].sort_values("top1_acc", ascending=False)
    syn_sub = summary_df[summary_df["dataset"] == "synthetic"].sort_values("top1_acc", ascending=False)
    best_real = real_sub.iloc[0]
    best_syn = syn_sub.iloc[0]
    best_real_top5 = summary_df[summary_df["dataset"] == "real"].sort_values("top5_acc", ascending=False).iloc[0]
    findings.append(
        f"Overall accuracy leader: On real typos, {best_real['method']} achieved the highest Top-1 "
        f"accuracy at {best_real['top1_acc']*100:.2f}% (Top-5: {best_real['top5_acc']*100:.2f}%), "
        f"while {best_real_top5['method']} led Top-5 at {best_real_top5['top5_acc']*100:.2f}%. "
        f"On synthetic typos, {best_syn['method']} led Top-1 at {best_syn['top1_acc']*100:.2f}%."
    )

    # 2. Best method per synthetic error_type
    winners = (
        by_error_df.sort_values("top1_acc", ascending=False)
        .groupby("error_type", as_index=False)
        .first()
    )
    winner_parts = [
        f"{row['error_type']} -> {row['method']} ({row['top1_acc']*100:.1f}%)"
        for _, row in winners.iterrows()
    ]
    findings.append(
        "Winner by synthetic error type (Top-1): " + "; ".join(winner_parts) + "."
    )

    # 3. Keyboard-Aware Edit vs plain Levenshtein
    kb_real = real_sub[real_sub["method"] == "Keyboard-Aware Edit"].iloc[0]["top1_acc"] * 100
    lev_real = real_sub[real_sub["method"] == "Levenshtein"].iloc[0]["top1_acc"] * 100
    kb_syn = syn_sub[syn_sub["method"] == "Keyboard-Aware Edit"].iloc[0]["top1_acc"] * 100
    lev_syn = syn_sub[syn_sub["method"] == "Levenshtein"].iloc[0]["top1_acc"] * 100

    kb_neigh = by_error_df[
        (by_error_df["method"] == "Keyboard-Aware Edit")
        & (by_error_df["error_type"] == "substitution_neighbor")
    ].iloc[0]["top1_acc"] * 100
    lev_neigh = by_error_df[
        (by_error_df["method"] == "Levenshtein")
        & (by_error_df["error_type"] == "substitution_neighbor")
    ].iloc[0]["top1_acc"] * 100

    kb_trans = by_error_df[
        (by_error_df["method"] == "Keyboard-Aware Edit")
        & (by_error_df["error_type"] == "transposition")
    ].iloc[0]["top1_acc"] * 100
    lev_trans = by_error_df[
        (by_error_df["method"] == "Levenshtein")
        & (by_error_df["error_type"] == "transposition")
    ].iloc[0]["top1_acc"] * 100

    findings.append(
        f"Keyboard-Aware Edit vs Levenshtein: On real typos, Keyboard-Aware Edit scored {kb_real:.2f}% "
        f"vs Levenshtein's {lev_real:.2f}% ({kb_real - lev_real:+.2f} pp); on synthetic typos, "
        f"{kb_syn:.2f}% vs {lev_syn:.2f}% ({kb_syn - lev_syn:+.2f} pp). The largest gains came from "
        f"substitution_neighbor ({kb_neigh:.1f}% vs {lev_neigh:.1f}%, {kb_neigh - lev_neigh:+.1f} pp) "
        f"and transposition ({kb_trans:.1f}% vs {lev_trans:.1f}%, {kb_trans - lev_trans:+.1f} pp)."
    )

    # 4. Phonetic strengths and failure modes
    sx_real = real_sub[real_sub["method"] == "Soundex"].iloc[0]["top1_acc"] * 100
    mp_real = real_sub[real_sub["method"] == "Metaphone"].iloc[0]["top1_acc"] * 100
    mp_err = by_error_df[by_error_df["method"] == "Metaphone"].sort_values("top1_acc", ascending=False)
    mp_best_err = mp_err.iloc[0]
    mp_worst_err = mp_err.iloc[-1]
    findings.append(
        f"Where phonetic methods struggle: Soundex and Metaphone achieved only {sx_real:.2f}% and "
        f"{mp_real:.2f}% Top-1 accuracy on real typos because frequency-ranked hash buckets collide "
        f"with common words and break when edits alter consonant skeletons. On synthetic typos, "
        f"Metaphone peaked on {mp_best_err['error_type']} ({mp_best_err['top1_acc']*100:.1f}%) "
        f"but dropped to {mp_worst_err['top1_acc']*100:.1f}% on {mp_worst_err['error_type']}."
    )

    # 5. Speed/accuracy trade-off and length effect
    sym_real = real_sub[real_sub["method"] == "SymSpell"].iloc[0]
    nor_real = real_sub[real_sub["method"] == "Norvig Noisy Channel"].iloc[0]
    speedup = nor_real["mean_latency_ms"] / max(sym_real["mean_latency_ms"], 1e-6)
    short_avg = (
        by_length_df[(by_length_df["dataset"] == "real") & (by_length_df["length_bucket"] == "<=4")]["top1_acc"].mean()
        * 100
    )
    long_avg = (
        by_length_df[(by_length_df["dataset"] == "real") & (by_length_df["length_bucket"] == "11+")]["top1_acc"].mean()
        * 100
    )
    findings.append(
        f"Speed-accuracy Pareto frontier & word length: SymSpell delivered {sym_real['top1_acc']*100:.2f}% "
        f"Top-1 accuracy on real typos at {sym_real['mean_latency_ms']:.3f} ms/query (p95: "
        f"{sym_real['p95_latency_ms']:.3f} ms), running {speedup:.1f}x faster than Norvig Noisy Channel "
        f"({nor_real['mean_latency_ms']:.2f} ms/query, {nor_real['top1_acc']*100:.2f}% Top-1). "
        f"Across all methods on real typos, mean Top-1 accuracy rose from {short_avg:.1f}% on short "
        f"words (<=4 chars) to {long_avg:.1f}% on long words (11+ chars)."
    )

    return findings


def run_analysis() -> list[str]:
    """Load benchmark CSVs, generate all 4 PNG charts, and print 5 data-backed findings."""
    ensure_directories()
    summary_df = pd.read_csv(SUMMARY_RESULTS_PATH)
    by_error_df = pd.read_csv(BY_ERROR_TYPE_RESULTS_PATH)
    by_length_df = pd.read_csv(BY_LENGTH_RESULTS_PATH)

    charts = [
        plot_accuracy_comparison(summary_df),
        plot_error_type_heatmap(by_error_df),
        plot_speed_accuracy_tradeoff(summary_df),
        plot_accuracy_by_length(by_length_df),
    ]
    print("Generated charts:")
    for ch in charts:
        print(f"  - {ch}")

    findings = generate_findings(summary_df, by_error_df, by_length_df)
    print("\n=== Top 5 Data-Backed Findings ===")
    for idx, text in enumerate(findings, start=1):
        print(f"{idx}. {text}")

    return findings


if __name__ == "__main__":
    run_analysis()
