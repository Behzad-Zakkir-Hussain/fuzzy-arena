"""Streamlit interactive demo for Fuzzy Method Arena."""

from __future__ import annotations

import html
import random
import time

import pandas as pd
import streamlit as st

from src.analysis import (
    CHART_ACCURACY_PATH,
    CHART_HEATMAP_PATH,
    CHART_LENGTH_PATH,
    CHART_TRADEOFF_PATH,
    generate_findings,
)
from src.config import (
    BY_ERROR_TYPE_RESULTS_PATH,
    BY_LENGTH_RESULTS_PATH,
    RANDOM_SEED,
    SUMMARY_RESULTS_PATH,
    TOP_K,
)
from src.data_loader import load_dictionary
from src.methods import BaseFuzzyMatcher, build_all_methods
from src.typo_generator import ERROR_TYPES, corrupt_word

st.set_page_config(
    page_title="Fuzzy Method Arena",
    page_icon="🔍",
    layout="wide",
)


_CACHE_VERSION = 2


@st.cache_resource(show_spinner="Loading dictionary and fitting all 9 fuzzy matchers...")
def load_resources(cache_version: int = _CACHE_VERSION) -> tuple[pd.DataFrame, list[BaseFuzzyMatcher]]:
    """Load the frequency dictionary and fit all matching methods once."""
    _ = cache_version
    dict_df = load_dictionary()
    methods = build_all_methods()
    for matcher in methods:
        matcher.fit(dict_df)
    return dict_df, methods


def render_method_cards(
    methods: list[BaseFuzzyMatcher],
    query: str,
    k: int,
    target: str | None = None,
) -> list[dict[str, object]]:
    """Run all methods on `query` and display side-by-side columns with latencies."""
    results_meta: list[dict[str, object]] = []
    cols_per_row = 3

    for start in range(0, len(methods), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, matcher in zip(cols, methods[start : start + cols_per_row]):
            t0 = time.perf_counter()
            preds = matcher.suggest(query, k=k)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            top1_hit = target is not None and len(preds) > 0 and preds[0] == target
            topk_hit = target is not None and target in preds

            results_meta.append(
                {
                    "Method": matcher.name,
                    "Latency (ms)": round(latency_ms, 3),
                    "Top-1 Hit": top1_hit,
                    f"Top-{k} Hit": topk_hit,
                    "Suggestions": ", ".join(preds) if preds else "(none)",
                }
            )

            with col:
                with st.container(border=True):
                    badge = ""
                    if target is not None:
                        if top1_hit:
                            badge = " :green[Top-1 Match]"
                        elif topk_hit:
                            badge = f" :orange[Top-{k} Match]"
                        else:
                            badge = " :red[Miss]"

                    st.markdown(f"**{matcher.name}**{badge}")
                    st.caption(f"Latency: `{latency_ms:.2f} ms`")

                    if not preds:
                        st.write("_No suggestions found_")
                    else:
                        for rank, word in enumerate(preds, start=1):
                            if target is not None and word == target:
                                st.markdown(f"{rank}. **`{word}`** ✅")
                            else:
                                st.markdown(f"{rank}. `{word}`")

    return results_meta


def render_sentence_cards(methods: list[BaseFuzzyMatcher], sentence: str) -> None:
    """Correct a sentence across all methods and show side-by-side highlighted outputs."""
    cols_per_row = 3

    for start in range(0, len(methods), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, matcher in zip(cols, methods[start : start + cols_per_row]):
            if not hasattr(matcher, "correct_sentence_tokens"):
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{matcher.name}**")
                        st.error(
                            f"`{type(matcher).__name__}` is missing `correct_sentence_tokens`. "
                            "Clear Streamlit's resource cache (press `C` or menu -> Clear cache) "
                            "and restart the app."
                        )
                continue

            t0 = time.perf_counter()
            token_results = matcher.correct_sentence_tokens(sentence)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            changes = [(orig, corr) for orig, corr, changed in token_results if changed]
            rendered_parts: list[str] = []
            for orig, corr, changed in token_results:
                safe_corr = html.escape(corr)
                if changed:
                    safe_orig = html.escape(orig)
                    rendered_parts.append(
                        f'<mark style="background-color: #fde047; color: #111827; '
                        f'padding: 1px 5px; border-radius: 4px; font-weight: 600;" '
                        f'title="Original: {safe_orig}">{safe_corr}</mark>'
                    )
                else:
                    rendered_parts.append(safe_corr)

            with col:
                with st.container(border=True):
                    st.markdown(f"**{matcher.name}**")
                    st.caption(
                        f"Latency: `{latency_ms:.2f} ms` · "
                        f"Corrected: `{len(changes)}` token(s)"
                    )
                    st.markdown(" ".join(rendered_parts), unsafe_allow_html=True)
                    if changes:
                        diffs = ", ".join(f"`{orig}` → `{corr}`" for orig, corr in changes)
                        st.caption(diffs)
                    else:
                        st.caption("_No changes_")


def main() -> None:
    """Render the Fuzzy Method Arena Streamlit interface."""
    st.title("Fuzzy Method Arena")
    st.caption(
        "Comparing 9 classic, phonetic, frequency-aware, and index-based fuzzy string "
        "matching methods on real and synthetic typos."
    )

    dict_df, methods = load_resources(_CACHE_VERSION)

    tab_live, tab_bench, tab_synth = st.tabs(
        ["Interactive Matcher", "Benchmark Results", "Random Synthetic Typo"]
    )

    with tab_live:
        col_input, col_k = st.columns([3, 1])
        with col_input:
            raw_query = st.text_input(
                "Enter a misspelled word or sentence",
                value="recieve",
                placeholder="e.g., recieve, or a sentence like: best fonts for data sciene cv",
            )
        with col_k:
            k = st.slider("Top-k suggestions", min_value=1, max_value=10, value=TOP_K)

        query = raw_query.strip()
        if query:
            if any(ch.isspace() for ch in query):
                st.info(
                    "Input contains spaces — it will be treated as a **sentence**. "
                    "Dictionary words stay unchanged, and unknown tokens use each method's Top-1 suggestion."
                )
                render_sentence_cards(methods, sentence=query)
            else:
                query_lc = query.lower()
                in_dict = query_lc in set(dict_df["word"])
                if in_dict:
                    st.info(f"`{query_lc}` is already in the dictionary; showing nearest neighbors.")
                render_method_cards(methods, query=query_lc, k=k)
        else:
            st.warning("Type a word or sentence above to compare suggestions across all methods.")

    with tab_bench:
        if not (
            SUMMARY_RESULTS_PATH.exists()
            and BY_ERROR_TYPE_RESULTS_PATH.exists()
            and BY_LENGTH_RESULTS_PATH.exists()
        ):
            st.warning(
                "Benchmark results not found yet. Run `python -m src.benchmark` and "
                "`python -m src.analysis` first."
            )
        else:
            summary_df = pd.read_csv(SUMMARY_RESULTS_PATH)
            by_error_df = pd.read_csv(BY_ERROR_TYPE_RESULTS_PATH)
            by_length_df = pd.read_csv(BY_LENGTH_RESULTS_PATH)

            st.subheader("Summary Metrics")
            display_df = summary_df.copy()
            display_df["Top-1 (%)"] = (display_df["top1_acc"] * 100).round(2)
            display_df["Top-5 (%)"] = (display_df["top5_acc"] * 100).round(2)
            display_df["Mean Latency (ms)"] = display_df["mean_latency_ms"].round(3)
            display_df["p95 Latency (ms)"] = display_df["p95_latency_ms"].round(3)
            display_df["Fit Time (s)"] = display_df["fit_time_s"].round(3)
            display_df["Memory (MB)"] = display_df["memory_mb"].round(2)
            st.dataframe(
                display_df[
                    [
                        "method",
                        "dataset",
                        "n_queries",
                        "Top-1 (%)",
                        "Top-5 (%)",
                        "Mean Latency (ms)",
                        "p95 Latency (ms)",
                        "Fit Time (s)",
                        "Memory (MB)",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )

            st.subheader("Key Findings")
            for idx, finding in enumerate(
                generate_findings(summary_df, by_error_df, by_length_df), start=1
            ):
                st.markdown(f"**{idx}.** {finding}")

            st.subheader("Benchmark Charts")
            chart_specs = [
                ("Accuracy: Real vs Synthetic", CHART_ACCURACY_PATH),
                ("Method x Error Type Heatmap", CHART_HEATMAP_PATH),
                ("Speed vs Accuracy Trade-off", CHART_TRADEOFF_PATH),
                ("Accuracy by Word Length", CHART_LENGTH_PATH),
            ]
            for title, path in chart_specs:
                if path.exists():
                    st.markdown(f"#### {title}")
                    st.image(str(path), width="stretch")

    with tab_synth:
        st.subheader("Test Methods on a Fresh Synthetic Typo")
        eligible_words = dict_df[dict_df["word"].str.len() >= 4]["word"].tolist()
        vocab = set(dict_df["word"].astype(str))

        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            selected_error = st.selectbox("Error type", options=list(ERROR_TYPES))
        with c2:
            k_synth = st.slider("Top-k", min_value=1, max_value=10, value=TOP_K, key="k_synth")
        with c3:
            st.write("")
            st.write("")
            generate_clicked = st.button("Generate Random Typo", type="primary")

        if "synth_sample" not in st.session_state or generate_clicked:
            rng = random.Random(
                RANDOM_SEED if "synth_sample" not in st.session_state else None
            )
            sampled_pair = None
            for _ in range(500):
                target_word = rng.choice(eligible_words[:15000])
                typo_word = corrupt_word(target_word, selected_error, rng)
                if typo_word and typo_word != target_word and typo_word not in vocab:
                    sampled_pair = (typo_word, target_word, selected_error)
                    break
            if sampled_pair is not None:
                st.session_state["synth_sample"] = sampled_pair

        if "synth_sample" in st.session_state:
            typo_word, target_word, err_label = st.session_state["synth_sample"]
            st.markdown(
                f"Corrupted word: **`{typo_word}`** &nbsp;|&nbsp; "
                f"Ground truth: **`{target_word}`** &nbsp;|&nbsp; "
                f"Error type: `{err_label}`"
            )
            meta = render_method_cards(
                methods, query=typo_word, k=k_synth, target=target_word
            )
            n_top1 = sum(1 for r in meta if r["Top-1 Hit"])
            n_topk = sum(1 for r in meta if r[f"Top-{k_synth} Hit"])
            st.success(
                f"Scoreboard: **{n_top1}/{len(methods)}** got `{target_word}` at Top-1; "
                f"**{n_topk}/{len(methods)}** in Top-{k_synth}."
            )


if __name__ == "__main__":
    main()
