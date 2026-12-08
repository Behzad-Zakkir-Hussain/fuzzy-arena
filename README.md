# Fuzzy Method Arena

A clean, plain-function Python benchmark and interactive Streamlit app comparing four classic fuzzy string-matching and spelling correction methods on an 82,769-word English frequency dictionary.

Built with **no classes, no inheritance, and no caching tricks**—every core file is under 150 lines so every line is easy to read and understand.

---

## Features

- **4 Matching Methods (`distances.py`)**:
  - **`levenshtein(a, b)`**: Custom dynamic-programming edit distance (insertions, deletions, substitutions cost `1`).
  - **`damerau_levenshtein(a, b)`**: Custom DP edit distance supporting adjacent letter swaps (transpositions) for cost `1`.
  - **`jaro_winkler(a, b)`**: Prefix-weighted string similarity (`0.0` to `1.0`, higher is closer) via `rapidfuzz`.
  - **`keyboard_levenshtein(a, b)`**: Custom DP edit distance where QWERTY-adjacent key substitutions cost `0.5` instead of `1.0`.
- **Smart Candidate Search (`suggest`)**: Prefilters candidates by length difference `<= 2` and unique-character difference `<= 2` (with automatic fallback), breaking ties by word frequency.
- **Interactive Streamlit Demo (`app.py`)**:
  - **Single-word mode**: Shows Top-5 suggestions from all 4 methods side by side in 4 columns.
  - **Sentence mode**: Automatically detects spaces, keeps known dictionary words unchanged, corrects only unknown words using each method's Top-1 suggestion, and highlights changes.
- **1,000-Typo Benchmark (`benchmark.py`)**: Evaluates Top-1 accuracy, Top-5 accuracy, and average query latency across 4 error types (`swap`, `missing letter`, `extra letter`, `keyboard slip`) and generates a heatmap.

---

## Project Structure

```text
fuzzy-arena/
├── app.py                     # Single-page Streamlit UI (word & sentence modes)
├── benchmark.py               # 1,000-typo benchmark script + heatmap generator
├── distances.py               # 4 distance/similarity functions, dictionary loader, suggest()
├── tests/
│   └── test_distances.py      # 4 pytest unit tests
├── data/
│   ├── raw/                   # Ignored by git (place frequency_dictionary_en_82_765.txt here)
│   └── processed/
│       ├── real_typos.csv     # Cleaned Wikipedia + Norvig typo pairs (4,526 rows)
│       └── synthetic_typos.csv# Generated labeled typos (5,000 rows)
├── results/
│   ├── summary.csv            # Top-1, Top-5, and latency summary
│   ├── by_error_type.csv      # Top-1 accuracy broken down by error category
│   └── error_type_heatmap.png # Visual heatmap of method x error type accuracy
├── requirements.txt
└── .gitignore
```

---

## Setup

### 1. Clone & create a virtual environment

- **macOS / Linux**:
  ```bash
  git clone <your-repo-url>
  cd fuzzy-arena
  python3 -m venv .venv && source .venv/bin/activate
  ```
- **Windows (PowerShell)**:
  ```powershell
  git clone <your-repo-url>
  cd fuzzy-arena
  python -m venv .venv ; .venv\Scripts\Activate.ps1
  ```
- **Windows (cmd)**:
  ```cmd
  git clone <your-repo-url>
  cd fuzzy-arena
  python -m venv .venv && .venv\Scripts\activate.bat
  ```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download the dictionary (`data/raw/` is git-ignored)

Download SymSpell's English frequency dictionary into `data/raw/frequency_dictionary_en_82_765.txt`:

- **macOS / Linux**:
  ```bash
  mkdir -p data/raw
  curl -L -o data/raw/frequency_dictionary_en_82_765.txt https://raw.githubusercontent.com/mammothb/symspellpy/master/symspellpy/frequency_dictionary_en_82_765.txt
  ```
- **Windows (PowerShell)**:
  ```powershell
  New-Item -ItemType Directory -Force -Path data/raw | Out-Null
  Invoke-WebRequest -Uri "https://raw.githubusercontent.com/mammothb/symspellpy/master/symspellpy/frequency_dictionary_en_82_765.txt" -OutFile "data/raw/frequency_dictionary_en_82_765.txt"
  ```

---

## Usage

### Launch the Streamlit app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser. Try typing a single word like `recieve` or a sentence like `best fonts for data sciene cv`.

### Run tests

```bash
pytest -v
```

### Run the benchmark

```bash
python benchmark.py
```

---

## Benchmark Results

Evaluated on **1,000 stratified typos** from `data/processed/synthetic_typos.csv` (250 each of `swap`, `missing letter`, `extra letter`, and `keyboard slip`; `seed=42`) against **82,769** dictionary words:

| Method | Top-1 Accuracy | Top-5 Accuracy | Avg Time / Word |
|---|---:|---:|---:|
| `damerau_levenshtein` | **83.3%** | **98.0%** | 83.99 ms |
| `jaro_winkler` | 80.7% | 97.4% | **60.74 ms** |
| `keyboard_levenshtein` | 73.5% | 90.7% | 61.75 ms |
| `levenshtein` | 72.6% | 91.1% | 77.38 ms |

### Top-1 Accuracy (%) by Error Type

| Method | Swap | Missing Letter | Extra Letter | Keyboard Slip |
|---|---:|---:|---:|---:|
| `damerau_levenshtein` | **84.4%** | 68.0% | 96.4% | 84.4% |
| `jaro_winkler` | 82.0% | **80.4%** | 96.4% | 64.0% |
| `keyboard_levenshtein` | 42.4% | 60.4% | 93.6% | **97.6%** |
| `levenshtein` | 41.2% | 68.0% | **96.8%** | 84.4% |

![Top-1 Accuracy Heatmap](results/error_type_heatmap.png)

---

## Tech Stack

- **Python 3.13** — Core dynamic programming & dictionary search
- **RapidFuzz** — Fast Jaro-Winkler similarity
- **Pandas** — Typo sampling & result aggregation
- **Matplotlib & Seaborn** — Accuracy heatmap visualization
- **Streamlit** — Interactive single-page web UI
- **Pytest** — Unit tests
