"""Paths and names shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "xlam_function_calling_60k.json"
SPLIT_DIR = DATA_DIR / "splits"

OUTPUT_DIR = ROOT / "outputs"
RUNS_DIR = OUTPUT_DIR / "runs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
COMPARISON_DIR = OUTPUT_DIR / "comparisons"
FIGURE_DIR = OUTPUT_DIR / "figures"

MODEL = "Qwen/Qwen3-1.7B"
