
"""Centralized paths for the interview-anonymization project."""

from pathlib import Path
from typing import Optional


def find_project_root(start: Optional[Path] = None) -> Path:
    """Find the project root by locating the src/paths.py file."""
    start = (start or Path.cwd()).resolve()

    for candidate in (start, *start.parents):
        if (
            (candidate / "src" / "paths.py").is_file()
            and (candidate / "notebooks").is_dir()
        ):
            return candidate

    raise FileNotFoundError(
        "Could not find the project root. "
        "Expected src/paths.py and notebooks/."
    )


PROJECT_ROOT = find_project_root(Path(__file__).parent)

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"
RESULTS_DIR = DATA_DIR / "results"

# MonoTED dataset
MONOTED_ROOT = RAW_DATA_DIR / "MonoTED"
MONOTED_AUDIO_DIR = MONOTED_ROOT / "audio_wav"
MONOTED_TRANSCRIPTS_DIR = MONOTED_ROOT / "transcripts"
MONOTED_METADATA_PATH = MONOTED_ROOT / "names_and_labels.csv"

# MonoTED processed data
MONOTED_PROCESSED_DIR = PROCESSED_DATA_DIR / "monoted"
MONOTED_MANIFEST_PATH = MONOTED_PROCESSED_DIR / "manifest.jsonl"
MONOTED_UTTERANCE_AUDIO_DIR = MONOTED_PROCESSED_DIR / "utterance_audio"

# MonoTED content-anonymization experiment
MONOTED_AGGAZZOTTI_DIR = DATA_DIR / "monoted_aggazzotti"

# Other experiment data
AGGAZZOTTI_TEST_DIR = DATA_DIR / "aggazzotti_test"

# Project outputs
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
