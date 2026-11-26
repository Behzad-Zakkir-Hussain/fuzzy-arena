"""Central configuration for Fuzzy Method Arena."""

from pathlib import Path

# Project directories
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
RESULTS_DIR: Path = PROJECT_ROOT / "results"

# Reproducibility and evaluation defaults
RANDOM_SEED: int = 42
TOP_K: int = 5
SYNTHETIC_SAMPLE_COUNT: int = 5000
BENCHMARK_MAX_SAMPLES: int = 2000

# Data sources
DICT_URL: str = (
    "https://raw.githubusercontent.com/mammothb/symspellpy/master/"
    "symspellpy/frequency_dictionary_en_82_765.txt"
)
DICT_FALLBACK_URL: str = (
    "https://raw.githubusercontent.com/wolfgarbe/SymSpell/master/"
    "SymSpell.FrequencyDictionary/en-80k.txt"
)
WIKIPEDIA_TYPOS_URL: str = (
    "https://en.wikipedia.org/wiki/"
    "Wikipedia:Lists_of_common_misspellings/For_machines"
)
NORVIG_TESTSET1_URL: str = "https://norvig.com/spell-testset1.txt"
NORVIG_TESTSET2_URL: str = "https://norvig.com/spell-testset2.txt"

# Cached raw file paths
RAW_DICT_PATH: Path = RAW_DATA_DIR / "frequency_dictionary_en_82_765.txt"
RAW_WIKI_PATH: Path = RAW_DATA_DIR / "wikipedia_misspellings.html"
RAW_NORVIG1_PATH: Path = RAW_DATA_DIR / "spell-testset1.txt"
RAW_NORVIG2_PATH: Path = RAW_DATA_DIR / "spell-testset2.txt"

# Processed dataset paths
REAL_TYPOS_PATH: Path = PROCESSED_DATA_DIR / "real_typos.csv"
SYNTHETIC_TYPOS_PATH: Path = PROCESSED_DATA_DIR / "synthetic_typos.csv"

# Benchmark result paths
SUMMARY_RESULTS_PATH: Path = RESULTS_DIR / "summary.csv"
BY_ERROR_TYPE_RESULTS_PATH: Path = RESULTS_DIR / "by_error_type.csv"
BY_LENGTH_RESULTS_PATH: Path = RESULTS_DIR / "by_length.csv"


def ensure_directories() -> None:
    """Create project data and results directories if they do not exist."""
    for path in (RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
