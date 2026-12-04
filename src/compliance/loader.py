"""YAML/JSON loader for declarative suitability RuleSet configurations."""

from __future__ import annotations

from pathlib import Path

from assets.structured_io import load_structured_file
from compliance.models import RuleSet


def load_rules(path: Path) -> RuleSet:
    """Load and validate a declarative RuleSet from YAML or JSON."""
    data = load_structured_file(path)
    if not isinstance(data, dict):
        raise ValueError(f"Rules file {path} must deserialize to a mapping.")
    return RuleSet.model_validate(data)
