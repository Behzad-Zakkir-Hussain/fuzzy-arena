# Fuzzy Method Arena

**Fuzzy Method Arena** is an end-to-end, reproducible benchmark and interactive Streamlit demo comparing 9 classic edit-distance, phonetic, n-gram TF-IDF, symmetric-delete, keyboard-weighted, and noisy-channel fuzzy string matching / spelling correction methods on both **real-world** and **synthetic** English typos.

---

## Problem Statement

Given a misspelled single-word query `q` and a reference dictionary of 82,769 English words with corpus frequencies, how accurately and how fast can different fuzzy matching algorithms recover the intended word in Top-1 and Top-5 suggestions—and how does performance vary by error mechanism (keyboard neighbor slips, transpositions, omissions, insertions, phonetic swaps, multi-edit typos) and word length?

---

## Methods Benchmarked

All methods share a unified `BaseFuzzyMatcher` interface (`fit(dictionary_df)` and `suggest(query, k=5) -> list[str]`) with frequency-based tie breaking:

1. **Levenshtein** (`src/methods.py`): Exact DP implementation (`levenshtein_dp`, unit-tested against RapidFuzz on 1,000 random pairs) + fast C++ RapidFuzz variant with length-difference `<= 2` prefiltering.
2. **Damerau-Levenshtein (OSA)** (`src/methods.py`): Optimal String Alignment handling adjacent transpositions as single edits (both custom DP `damerau_osa_dp` and RapidFuzz `OSA.distance`).
3. **Jaro-Winkler** (`src/methods.py`): Prefix-weighted string similarity via RapidFuzz.
4. **Char-Trigram TF-IDF** (`src/methods.py`): Sparse `char_wb` character trigram TF-IDF cosine similarity via `scikit-learn`.
5. **Phonetic — Soundex** (`src/methods.py`): `jellyfish.soundex` hash buckets ranked by frequency, then edit distance.
6. **Phonetic — Metaphone** (`src/methods.py`): `jellyfish.metaphone` hash buckets ranked by frequency, then edit distance (`jellyfish` provides standard Metaphone rather than Double Metaphone).
7. **SymSpell** (`src/methods.py`): Symmetric delete spelling correction index (`symspellpy`, `max_edit_distance=2`).
8. **Keyboard-Aware Edit** (`src/methods.py`): Weighted OSA edit distance (QWERTY-adjacent substitution = `0.5`, other substitution = `1.0`, insertion/deletion = `1.0`, adjacent transposition = `0.7`) over length- and OSA-shortlisted candidates.
9. **Norvig Noisy Channel** (`src/methods.py`): Candidates within edit distance `<= 2` scored by `log P(word) - 10.0 * edit_distance`.

---

## Datasets

All raw datasets are downloaded automatically with `requests` + `tqdm` and cached under `data/raw/`:

- **Dictionary**: SymSpell English frequency dictionary (`frequency_dictionary_en_82_765.txt`, 82,769 unique lowercase ASCII alphabetic words after filtering 65 non-alphabetic entries).
- **Real Typos (`data/processed/real_typos.csv`, 4,526 pairs)**:
  - Wikipedia *Lists of common misspellings / For machines*: 4,052 parsed pairs (3,974 in dictionary, 98.1% coverage).
  - Norvig `spell-testset1.txt`: 270 parsed pairs (266 in dictionary, 98.5% coverage).
  - Norvig `spell-testset2.txt`: 400 parsed pairs (392 in dictionary, 98.0% coverage).
  - Dropped 90 pairs whose target word was not in the dictionary and 106 duplicate `(typo, correct)` pairs.
- **Synthetic Typos (`data/processed/synthetic_typos.csv`, 5,000 pairs)**:
  - Generated deterministically (`seed=42`) from dictionary words of length `>= 4` using capped-frequency sampling across 7 balanced error categories (~714–715 each): `substitution_neighbor`, `substitution_random`, `omission`, `insertion` (random + doubled letter), `transposition`, `phonetic` (`ph<->f`, `c<->k`, `s<->z`, `ee<->ea`, `tion<->shun`), and `multi` (2 combined errors). Every typo differs from the target and is non-dictionary.

---

## Setup Instructions

```bash
git clone <repo-url>
cd fuzzy-arena
```

Create and activate a virtual environment:

- **macOS / Linux**:
  ```bash
  python3 -m venv .venv && source .venv/bin/activate
  ```
- **Windows (PowerShell)**:
  ```powershell
  python -m venv .venv ; .venv\Scripts\Activate.ps1
  ```
- **Windows (cmd)**:
  ```cmd
  .venv\Scripts\activate.bat
  ```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running the Pipeline & App

```bash
# 1. Download & parse dictionary and real typos
python -m src.data_loader

# 2. Generate 5,000 synthetic typos
python -m src.typo_generator

# 3. Run unit tests
pytest -v

# 4. Run full benchmark (2,000 stratified queries per dataset)
python -m src.benchmark

# 5. Generate charts & data-backed findings
python -m src.analysis

# 6. Launch interactive Streamlit app
streamlit run app.py
```

---

## Benchmark Results

Evaluated on **2,000 stratified queries** from `real_typos.csv` (stratified by source) and **2,000 stratified queries** from `synthetic_typos.csv` (stratified by `error_type`), `top-k = 5`, `seed = 42`:

| Method | Dataset | Top-1 (%) | Top-5 (%) | Mean Latency (ms) | p95 Latency (ms) | Fit Time (s) | Index Memory (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| Damerau-Levenshtein | real | **85.20** | **97.15** | 7.861 | 12.590 | 0.611 | 9.55 |
| Damerau-Levenshtein | synthetic | 78.30 | **95.65** | 7.572 | 12.167 | 0.611 | 9.55 |
| Norvig Noisy Channel | real | 84.75 | 96.45 | 7.594 | 11.616 | 0.695 | 13.28 |
| Norvig Noisy Channel | synthetic | 77.85 | 95.20 | 7.027 | 10.903 | 0.695 | 13.28 |
| SymSpell | real | 84.75 | 96.45 | 0.490 | 1.757 | 12.097 | 125.21 |
| SymSpell | synthetic | 77.85 | 95.20 | 0.643 | 2.783 | 12.097 | 125.21 |
| Keyboard-Aware Edit | real | 81.15 | 95.90 | 15.472 | 21.858 | 0.682 | 9.55 |
| Keyboard-Aware Edit | synthetic | **82.50** | 94.70 | 13.790 | 20.567 | 0.682 | 9.55 |
| Levenshtein | real | 80.15 | 94.55 | 8.806 | 14.072 | 0.707 | 9.55 |
| Levenshtein | synthetic | 72.30 | 90.65 | 8.735 | 14.183 | 0.707 | 9.55 |
| Jaro-Winkler | real | 79.15 | 94.90 | 19.973 | 26.412 | 0.580 | 9.55 |
| Jaro-Winkler | synthetic | 70.70 | 92.40 | 19.430 | 25.694 | 0.580 | 9.55 |
| Char-Trigram TF-IDF | real | 54.15 | 80.50 | 7.696 | 10.830 | 4.510 | 15.92 |
| Char-Trigram TF-IDF | synthetic | 49.35 | 76.75 | 7.435 | 10.395 | 4.510 | 15.92 |
| Metaphone | real | 50.50 | 62.05 | **0.007** | **0.025** | 0.926 | 17.39 |
| Metaphone | synthetic | 22.35 | 32.80 | **0.010** | **0.039** | 0.926 | 17.39 |
| Soundex | real | 17.50 | 43.45 | 0.038 | 0.061 | 0.829 | 10.85 |
| Soundex | synthetic | 5.25 | 20.00 | 0.025 | 0.044 | 0.829 | 10.85 |

---

## Visual Analysis

![Accuracy Comparison](results/accuracy_comparison.png)

![Error Type Heatmap](results/error_type_heatmap.png)

![Speed vs Accuracy Trade-off](results/speed_accuracy_tradeoff.png)

![Accuracy by Word Length](results/accuracy_by_length.png)

---

## Key Data-Backed Findings

1. **Overall accuracy leaders**: On real typos, **Damerau-Levenshtein** achieved the highest Top-1 accuracy at **85.20%** (Top-5: **97.15%**). On synthetic typos, **Keyboard-Aware Edit** led Top-1 at **82.50%**, while **Damerau-Levenshtein** led Top-5 at **95.65%**.
2. **Best method by synthetic error type (Top-1)**: `insertion` -> Levenshtein (**97.6%**); `transposition` -> Keyboard-Aware Edit (**96.5%**); `substitution_neighbor` -> Keyboard-Aware Edit (**96.2%**); `substitution_random` -> Norvig Noisy Channel (**88.5%**); `phonetic` -> Keyboard-Aware Edit (**88.1%**); `omission` -> Jaro-Winkler (**78.7%**); `multi` -> Keyboard-Aware Edit (**63.9%**).
3. **Keyboard-Aware Edit vs. plain Levenshtein**: Modeling QWERTY-adjacent substitutions (`0.5`) and transpositions (`0.7`) boosted Top-1 accuracy by **+1.00 pp** on real typos (**81.15%** vs **80.15%**) and **+10.20 pp** on synthetic typos (**82.50%** vs **72.30%**), driven by **+13.3 pp** on `substitution_neighbor` (**96.2%** vs **82.9%**) and **+49.0 pp** on `transposition` (**96.5%** vs **47.6%**).
4. **Where phonetic methods fail**: **Soundex** (**17.50%** real / **5.25%** synthetic Top-1) and **Metaphone** (**50.50%** real / **22.35%** synthetic Top-1) suffer from coarse hash collisions when ranked by corpus frequency and break whenever typos alter consonant skeletons—Metaphone peaked at **48.8%** on `phonetic` typos but collapsed to **6.6%** on `substitution_random`, while Soundex degraded sharply on longer (`11+` char) words due to its 4-character truncation.
5. **Speed–accuracy Pareto frontier & word length**: **SymSpell** reached **84.75%** Top-1 on real typos at **0.490 ms/query** (p95: **1.757 ms**)—running **15.5x faster** per query than Norvig Noisy Channel (**7.594 ms/query**, **84.75%** Top-1) at the cost of a 12.1 s index build and ~125 MB memory. Longer words are substantially easier to recover: mean Top-1 accuracy across all methods on real typos rose from **43.1%** on `<=4`-char words to **75.7%** on `11+`-char words.

---

## Limitations

- **Dictionary coverage**: Only single-word lowercase ASCII alphabetic tokens present in the 82,769-word SymSpell dictionary can be suggested; proper nouns, hyphenations, and compound/split-word errors are out of scope.
- **English-only assumptions**: Both frequency priors and phonetic encoders (Soundex, Metaphone) are tailored to English orthography and phonology.
- **Synthetic typo assumptions**: Synthetic typos assume equal proportions across the 7 error types and uniform error positions, whereas real-world typos skew heavily toward specific morphological, doubled-letter, and cognitive spelling patterns (e.g., *ie/ei*, *ance/ence*).
- **Context-free correction**: Every method scores words in isolation without surrounding sentence context (real-word errors like *their/there* cannot be caught).

---

## Future Work

- **Neural / Seq2Seq Corrector**: Fine-tune a lightweight character-level or subword sequence-to-sequence model (e.g., ByT5 / CharFormer) with sentence context to handle multi-edit and real-word confusions.
- **Malayalam / Manglish Transliteration Matching**: Extend the arena to Romanized Indian-language input (Manglish -> Malayalam script / canonical spellings) using phoneme-aware weighted edit costs and bilingual transliteration lexicons, where non-standardized vowel lengthening (*aa*, *ee*, *oo*) and retroflex/dental consonant variants (*t/th*, *n/nh*, *zh/l*) pose rich fuzzy matching challenges.
