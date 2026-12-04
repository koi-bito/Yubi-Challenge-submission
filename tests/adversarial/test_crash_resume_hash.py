"""Subprocess SIGKILL crash-resume test verifying bit-identical final state hash."""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Fields in BenchmarkSummary that depend on wall-clock timing or are accumulated only over the
# resumed session's tick range rather than restored from SQLite checkpoint state.
_SESSION_OR_TIMING_FIELDS = frozenset(
    {
        "wall_time_sec",
        "throughput_client_ticks_per_sec",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "total_proposals",
        "blocked_proposals",
        "compliance_veto_rate",
        "remediation_events",
        "max_projection_residual",
    }
)


def _hash_deterministic_summary(summary_data: dict[str, Any]) -> str:
    """Compute canonical SHA-256 over deterministic financial and invariant summary fields."""
    filtered = {k: v for k, v in summary_data.items() if k not in _SESSION_OR_TIMING_FIELDS}
    canonical = json.dumps(filtered, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _hash_checkpoint_final_state(db_path: Path, run_id: str) -> tuple[int, str]:
    """Read final checkpoint row from SQLite and return (tick, sha256(states + nav_history))."""
    with contextlib.closing(sqlite3.connect(str(db_path), timeout=10.0)) as conn:
        row = conn.execute(
            "SELECT last_completed_tick, states_json, nav_history_json "
            "FROM checkpoints WHERE run_id = ?",
            (run_id,),
        ).fetchone()
    assert row is not None, f"Missing checkpoint row for run_id={run_id!r}"
    last_tick = int(row[0])
    states: dict[str, Any] = json.loads(str(row[1]))
    prefix = f"{run_id}:"
    for acct in states.values():
        for pending in acct.get("pending_receivables", []):
            key = str(pending.get("idempotency_key", ""))
            if key.startswith(prefix):
                pending["idempotency_key"] = "<RUN>:" + key[len(prefix) :]
    payload = json.dumps(
        {"states": states, "nav_history": json.loads(str(row[2]))},
        sort_keys=True,
        separators=(",", ":"),
    )
    return last_tick, hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _poll_until_checkpoint_and_dirty_tick(
    proc: subprocess.Popen[str],
    db_path: Path,
    run_id: str,
    target_checkpoint_tick: int,
    timeout_sec: float = 60.0,
) -> int:
    """Wait until SQLite records >= target_checkpoint_tick and at least one post-checkpoint tick."""
    deadline = time.monotonic() + timeout_sec
    db_uri = f"file:{db_path.as_posix()}?mode=ro"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AssertionError(
                f"Subprocess exited prematurely (rc={proc.returncode}) before kill point."
            )
        if db_path.exists():
            try:
                with contextlib.closing(sqlite3.connect(db_uri, uri=True, timeout=0.5)) as conn:
                    ckpt_row = conn.execute(
                        "SELECT last_completed_tick FROM checkpoints WHERE run_id = ?",
                        (run_id,),
                    ).fetchone()
                    if ckpt_row is not None and int(ckpt_row[0]) >= target_checkpoint_tick:
                        ckpt_tick = int(ckpt_row[0])
                        audit_row = conn.execute(
                            "SELECT MAX(tick) FROM audit_events WHERE run_id = ?",
                            (run_id,),
                        ).fetchone()
                        if (
                            audit_row is not None
                            and audit_row[0] is not None
                            and int(audit_row[0]) > ckpt_tick
                        ):
                            return ckpt_tick
            except sqlite3.OperationalError:
                pass
        time.sleep(0.05)
    raise TimeoutError(
        f"Timed out after {timeout_sec}s waiting for checkpoint >= {target_checkpoint_tick}"
    )


def test_kill9_resume_produces_identical_final_state(tmp_path: Path) -> None:
    """Kill a live yubi-pms CLI subprocess with SIGKILL mid-run and verify identical resume."""
    max_ticks = 150
    checkpoint_every = 25
    baseline_dir = tmp_path / "baseline"
    crash_dir = tmp_path / "crash_resume"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    crash_dir.mkdir(parents=True, exist_ok=True)

    baseline_run_id = "kill9-baseline"
    crash_run_id = "kill9-resumed"

    # 1. Run uninterrupted baseline simulation via CLI entrypoint.
    base_cmd = [
        sys.executable,
        "-m",
        "sim.cli",
        "--run-id",
        baseline_run_id,
        "--max-ticks",
        str(max_ticks),
        "--checkpoint-every",
        str(checkpoint_every),
        "--workers",
        "1",
        "--output-dir",
        str(baseline_dir),
    ]
    base_proc = subprocess.run(
        base_cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert base_proc.returncode == 0, f"Baseline failed:\n{base_proc.stdout}\n{base_proc.stderr}"
    base_summary_path = baseline_dir / f"{baseline_run_id}_summary.json"
    base_summary = json.loads(base_summary_path.read_text(encoding="utf-8"))

    # 2. Launch second CLI run via Popen and poll until checkpoint at tick >= 49 + dirty tick.
    crash_cmd = [
        sys.executable,
        "-m",
        "sim.cli",
        "--run-id",
        crash_run_id,
        "--max-ticks",
        str(max_ticks),
        "--checkpoint-every",
        str(checkpoint_every),
        "--workers",
        "1",
        "--output-dir",
        str(crash_dir),
    ]
    crash_db_path = crash_dir / f"{crash_run_id}.db"
    stdout_log = crash_dir / "phase1_stdout.log"
    stderr_log = crash_dir / "phase1_stderr.log"
    with (
        stdout_log.open("w", encoding="utf-8") as out_fh,
        stderr_log.open("w", encoding="utf-8") as err_fh,
    ):
        proc = subprocess.Popen(
            crash_cmd,
            cwd=str(REPO_ROOT),
            stdout=out_fh,
            stderr=err_fh,
            text=True,
        )
        try:
            killed_after_ckpt = _poll_until_checkpoint_and_dirty_tick(
                proc=proc,
                db_path=crash_db_path,
                run_id=crash_run_id,
                target_checkpoint_tick=49,
                timeout_sec=60.0,
            )
            assert killed_after_ckpt < max_ticks - 1
        finally:
            # 3. Abruptly kill the running process with SIGKILL (TerminateProcess on Windows).
            proc.kill()
            proc.wait(timeout=15)

    # 4. Resume the killed run to completion at --max-ticks 150.
    resume_cmd = [*crash_cmd, "--resume"]
    resume_proc = subprocess.run(
        resume_cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert resume_proc.returncode == 0, (
        f"Resume failed:\n{resume_proc.stdout}\n{resume_proc.stderr}"
    )

    resumed_summary_path = crash_dir / f"{crash_run_id}_summary.json"
    resumed_summary = json.loads(resumed_summary_path.read_text(encoding="utf-8"))

    # 5. Compare deterministic summary SHA-256 hashes and checkpointed final portfolio state hashes.
    base_hash = _hash_deterministic_summary(base_summary)
    resumed_hash = _hash_deterministic_summary(resumed_summary)
    assert resumed_hash == base_hash

    base_tick, base_state_hash = _hash_checkpoint_final_state(
        baseline_dir / f"{baseline_run_id}.db", baseline_run_id
    )
    resumed_tick, resumed_state_hash = _hash_checkpoint_final_state(crash_db_path, crash_run_id)
    assert resumed_tick == base_tick == max_ticks - 1
    assert resumed_state_hash == base_state_hash

    # 6. Assert resumed run preserves all required zero-breach / conservation invariants.
    assert resumed_summary["active_breach_count"] == 0
    assert resumed_summary["double_fill_count"] == 0
    assert Decimal(str(resumed_summary["max_conservation_error"])) == Decimal("0")
