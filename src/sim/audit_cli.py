"""CLI utility to query persisted SQLite compliance/trade audit logs live."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ledger.store import PortfolioLedger


def main(argv: list[str] | None = None) -> int:
    """Query blocked or executed compliance events from an audit SQLite DB."""
    parser = argparse.ArgumentParser(prog="yubi-audit", description="Query audit log events.")
    parser.add_argument("--db", type=Path, required=True, help="Path to SQLite audit DB.")
    parser.add_argument("--run-id", type=str, default=None, help="Filter by run_id.")
    parser.add_argument("--client-id", type=str, default=None, help="Filter by client_id.")
    parser.add_argument(
        "--verdict", choices=("ALLOW", "BLOCK"), default=None, help="Filter by verdict."
    )
    parser.add_argument("--limit", type=int, default=20, help="Maximum records to display.")
    args = parser.parse_args(argv)

    rows = PortfolioLedger.query_audit_db(
        db_path=args.db,
        run_id=args.run_id,
        client_id=args.client_id,
        verdict=args.verdict,
        limit=args.limit,
    )
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
