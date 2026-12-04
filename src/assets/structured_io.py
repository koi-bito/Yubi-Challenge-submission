"""Shared YAML/JSON configuration file loading helper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def load_structured_file(path: Path) -> Any:
    """Read and parse a YAML or JSON configuration file."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    raw_text = path.read_text(encoding="utf-8")
    return json.loads(raw_text) if path.suffix.lower() == ".json" else yaml.safe_load(raw_text)
