"""JSON/YAML loader for client suitability profiles."""

from __future__ import annotations

from pathlib import Path

from assets.structured_io import load_structured_file
from clients.models import ClientProfile


def load_clients(path: Path) -> tuple[ClientProfile, ...]:
    """Load and validate client profiles from JSON or YAML."""
    data = load_structured_file(path)
    raw_clients = data.get("clients") if isinstance(data, dict) else data

    if not isinstance(raw_clients, list) or not raw_clients:
        raise ValueError(f"Clients file {path} must provide a non-empty list of clients.")

    seen_ids: set[str] = set()
    profiles: list[ClientProfile] = []
    for item in raw_clients:
        profile = ClientProfile.model_validate(item)
        if profile.client_id in seen_ids:
            raise ValueError(f"Duplicate client_id {profile.client_id!r} in {path}")
        seen_ids.add(profile.client_id)
        profiles.append(profile)

    return tuple(profiles)
