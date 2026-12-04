"""Project paths and small shared helpers."""

from __future__ import annotations

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
HOSPITALS_CSV = DATA_DIR / "hospitals.csv"
MANIFEST_PATH = DATA_DIR / "manifest.json"


def slugify(text: str) -> str:
    """Make a filesystem-safe identifier, e.g. "Dell Children's" -> "dell-children-s"."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
