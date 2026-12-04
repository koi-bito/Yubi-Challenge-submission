"""YAML/JSON loader for the asset universe."""

from __future__ import annotations

from pathlib import Path

from assets.models import Asset, AssetUniverse
from assets.structured_io import load_structured_file


def load_asset_universe(path: Path) -> AssetUniverse:
    """Load and validate an AssetUniverse from a YAML or JSON configuration file."""
    data = load_structured_file(path)
    if not isinstance(data, dict):
        raise ValueError(f"Asset file {path} must deserialize to a mapping.")

    raw_assets = data.get("assets", data)
    parsed: dict[str, Asset] = {}

    if isinstance(raw_assets, list):
        for item in raw_assets:
            asset = Asset.model_validate(item)
            if asset.ticker in parsed:
                raise ValueError(f"Duplicate ticker in asset file: {asset.ticker}")
            parsed[asset.ticker] = asset
    elif isinstance(raw_assets, dict):
        for ticker, item in raw_assets.items():
            if not isinstance(item, dict):
                raise ValueError(f"Invalid asset entry for {ticker}: expected mapping.")
            payload = {"ticker": ticker, **item}
            asset = Asset.model_validate(payload)
            parsed[asset.ticker] = asset
    else:
        raise ValueError(f"Invalid 'assets' section in {path}: expected list or mapping.")

    return AssetUniverse(assets=parsed)
