"""AST-based behavioral mutation testing harness for compliance/engine.py and ledger/store.py."""

from __future__ import annotations

import ast
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET_FILES = (
    Path("src/compliance/engine.py"),
    Path("src/ledger/store.py"),
)
FAST_UNIT_TESTS = (
    "tests/unit/test_compliance_engine.py",
    "tests/unit/test_ledger_and_models.py",
    "tests/unit/test_cost_reduction.py",
    "tests/unit/test_vol_targeting.py",
)
DEEP_STAGE2_TESTS = (
    "tests/unit/test_stateful_ledger.py",
    "tests/adversarial/test_phase5_verification.py::test_contradictory_profiles_and_schema_validation",
)


@dataclass(frozen=True)
class MutantSpec:
    """Single deterministic AST mutation site."""

    mutant_id: int
    rel_path: str
    lineno: int
    col_offset: int
    description: str
    mutated_source: str


def _is_docstring_expr(node: ast.AST, parent: ast.AST | None) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        and isinstance(parent, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )


def _inside_excluded_context(ancestors: list[ast.AST]) -> bool:
    for anc in ancestors:
        if isinstance(anc, ast.Call):
            fn = anc.func
            # Skip mutating SQL strings or diagnostic message/reason keyword formatting
            if isinstance(fn, ast.Attribute) and fn.attr in {
                "execute",
                "executemany",
                "executescript",
            }:
                return True
        if isinstance(anc, ast.keyword) and anc.arg in {"message", "reason", "description"}:
            return True
    return False


def _collect_mutants_for_file(rel_path: Path, start_id: int) -> list[MutantSpec]:
    abs_path = REPO_ROOT / rel_path
    src_text = abs_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    # Walk with parent & ancestor chain to skip docstrings, imports, type annotations, and SQL/msgs
    sites: list[tuple[ast.AST, str, ast.AST]] = []

    def _visit(node: ast.AST, ancestors: list[ast.AST]) -> None:
        parent = ancestors[-1] if ancestors else None
        if _is_docstring_expr(node, parent):
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return
        if isinstance(node, ast.AnnAssign) and node.value is None:
            return

        if not _inside_excluded_context(ancestors):
            if isinstance(node, ast.Compare):
                for idx, op in enumerate(node.ops):
                    repls: list[tuple[str, ast.cmpop]] = []
                    if isinstance(op, ast.Lt):
                        repls = [("Lt->LtE", ast.LtE()), ("Lt->GtE", ast.GtE())]
                    elif isinstance(op, ast.LtE):
                        repls = [("LtE->Lt", ast.Lt()), ("LtE->Gt", ast.Gt())]
                    elif isinstance(op, ast.Gt):
                        repls = [("Gt->GtE", ast.GtE()), ("Gt->LtE", ast.LtE())]
                    elif isinstance(op, ast.GtE):
                        repls = [("GtE->Gt", ast.Gt()), ("GtE->Lt", ast.Lt())]
                    elif isinstance(op, ast.Eq):
                        repls = [("Eq->NotEq", ast.NotEq())]
                    elif isinstance(op, ast.NotEq):
                        repls = [("NotEq->Eq", ast.Eq())]
                    elif isinstance(op, ast.In):
                        repls = [("In->NotIn", ast.NotIn())]
                    elif isinstance(op, ast.NotIn):
                        repls = [("NotIn->In", ast.In())]
                    for label, new_op in repls:
                        mut_cmp = copy.deepcopy(node)
                        mut_cmp.ops[idx] = new_op
                        sites.append((node, label, mut_cmp))
            elif isinstance(node, ast.BoolOp):
                if isinstance(node.op, ast.And):
                    mut_bool = copy.deepcopy(node)
                    mut_bool.op = ast.Or()
                    sites.append((node, "And->Or", mut_bool))
                elif isinstance(node.op, ast.Or):
                    mut_bool = copy.deepcopy(node)
                    mut_bool.op = ast.And()
                    sites.append((node, "Or->And", mut_bool))
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                sites.append((node, "DropNot", copy.deepcopy(node.operand)))
            elif isinstance(node, ast.BinOp) and not (
                isinstance(node.left, ast.Constant) and isinstance(node.left.value, str)
            ):
                if isinstance(node.op, ast.Add):
                    mut_bin = copy.deepcopy(node)
                    mut_bin.op = ast.Sub()
                    sites.append((node, "Add->Sub", mut_bin))
                elif isinstance(node.op, ast.Sub):
                    mut_bin = copy.deepcopy(node)
                    mut_bin.op = ast.Add()
                    sites.append((node, "Sub->Add", mut_bin))
                elif isinstance(node.op, ast.Mult):
                    mut_bin = copy.deepcopy(node)
                    mut_bin.op = ast.Div()
                    sites.append((node, "Mult->Div", mut_bin))
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, bool)
                and not (isinstance(parent, ast.keyword) and parent.arg in {"frozen", "strict"})
            ):
                sites.append(
                    (
                        node,
                        f"Bool->{not node.value}",
                        ast.Constant(value=not node.value),
                    )
                )

        for field_name, child in ast.iter_fields(node):
            if field_name in {"annotation", "returns", "type_comment"}:
                continue
            if isinstance(child, ast.AST):
                _visit(child, [*ancestors, node])
            elif isinstance(child, list):
                for item in child:
                    if isinstance(item, ast.AST):
                        _visit(item, [*ancestors, node])

    _visit(tree, [])

    mutants: list[MutantSpec] = []
    for offset, (target_node, desc, replacement) in enumerate(sites):
        mut_tree = _apply_single_replacement(tree, target_node, replacement)
        try:
            mut_src = ast.unparse(mut_tree)
        except Exception:
            continue
        mutants.append(
            MutantSpec(
                mutant_id=start_id + offset,
                rel_path=rel_path.as_posix(),
                lineno=getattr(target_node, "lineno", 0),
                col_offset=getattr(target_node, "col_offset", 0),
                description=desc,
                mutated_source=mut_src,
            )
        )
    return mutants


def _apply_single_replacement(
    tree: ast.AST,
    target_node: ast.AST,
    replacement: ast.AST,
) -> ast.AST:
    """Return a deep copy of `tree` with exactly `target_node` replaced."""
    target_pos = (
        getattr(target_node, "lineno", 0),
        getattr(target_node, "col_offset", 0),
        type(target_node),
    )
    target_dump = ast.dump(target_node)
    replaced = False

    class _SingleReplacer(ast.NodeTransformer):
        def generic_visit(self, n: ast.AST) -> ast.AST:
            nonlocal replaced
            if (
                not replaced
                and (getattr(n, "lineno", -1), getattr(n, "col_offset", -1), type(n)) == target_pos
                and ast.dump(n) == target_dump
            ):
                replaced = True
                return ast.copy_location(replacement, n)
            return super().generic_visit(n)

    mut_tree = cast(ast.AST, _SingleReplacer().visit(copy.deepcopy(tree)))
    ast.fix_missing_locations(mut_tree)
    return mut_tree


# Worker-local isolated source directory initialized once per process
_W_SANDBOX_DIR: Path | None = None
_W_ORIG_CONTENTS: dict[str, str] = {}


def _init_mutant_worker(base_temp_root: str) -> None:
    global _W_SANDBOX_DIR, _W_ORIG_CONTENTS
    pid = os.getpid()
    sandbox = Path(base_temp_root) / f"worker_{pid}"
    if sandbox.exists():
        shutil.rmtree(sandbox, ignore_errors=True)
    shutil.copytree(REPO_ROOT / "src", sandbox / "src")
    _W_SANDBOX_DIR = sandbox
    _W_ORIG_CONTENTS = {
        rel.as_posix(): (REPO_ROOT / rel).read_text(encoding="utf-8") for rel in TARGET_FILES
    }


def _run_pytest_stage(
    tests: tuple[str, ...],
    env: dict[str, str],
    timeout_sec: int,
) -> int:
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            *tests,
            "-x",
            "-q",
            "--no-header",
            "-o",
            "pythonpath=",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    return proc.returncode


def _run_one_mutant(spec: MutantSpec) -> dict[str, Any]:
    assert _W_SANDBOX_DIR is not None
    target = _W_SANDBOX_DIR / spec.rel_path
    try:
        target.write_text(spec.mutated_source, encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(_W_SANDBOX_DIR / "src")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        rc1 = _run_pytest_stage(FAST_UNIT_TESTS, env, timeout_sec=20)
        if rc1 != 0:
            status = "killed"
        else:
            rc2 = _run_pytest_stage(DEEP_STAGE2_TESTS, env, timeout_sec=35)
            status = "killed" if rc2 != 0 else "survived"
    except subprocess.TimeoutExpired:
        status = "timeout"
    finally:
        target.write_text(_W_ORIG_CONTENTS[spec.rel_path], encoding="utf-8")

    return {
        "mutant_id": spec.mutant_id,
        "file": spec.rel_path,
        "lineno": spec.lineno,
        "col_offset": spec.col_offset,
        "description": spec.description,
        "status": status,
    }


def main() -> None:
    """Generate and execute behavioral AST mutants over compliance/engine.py and ledger/store.py."""
    all_mutants: list[MutantSpec] = []
    next_id = 1
    for rel in TARGET_FILES:
        file_mutants = _collect_mutants_for_file(rel, next_id)
        print(f"Generated {len(file_mutants)} behavioral mutants for {rel.as_posix()}")
        all_mutants.extend(file_mutants)
        next_id += len(file_mutants)

    print(f"Running {len(all_mutants)} total mutants across 12 workers...")
    t0 = time.perf_counter()
    tmp_root = Path(tempfile.mkdtemp(prefix="yubi_mut_"))
    results: list[dict[str, Any]] = []
    try:
        with ProcessPoolExecutor(
            max_workers=12,
            initializer=_init_mutant_worker,
            initargs=(str(tmp_root),),
        ) as pool:
            for idx, res in enumerate(pool.map(_run_one_mutant, all_mutants, chunksize=4), 1):
                results.append(res)
                if idx % 50 == 0 or idx == len(all_mutants):
                    killed_so_far = sum(1 for r in results if r["status"] in {"killed", "timeout"})
                    print(
                        f"  Progress: {idx}/{len(all_mutants)} "
                        f"(killed+timeout={killed_so_far}, "
                        f"score={killed_so_far / idx:.1%}, elapsed={time.perf_counter() - t0:.1f}s)"
                    )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    by_file: dict[str, dict[str, Any]] = {}
    for rel in TARGET_FILES:
        key = rel.as_posix()
        sub = [r for r in results if r["file"] == key]
        killed = sum(1 for r in sub if r["status"] == "killed")
        timed_out = sum(1 for r in sub if r["status"] == "timeout")
        survived = [r for r in sub if r["status"] == "survived"]
        tot = len(sub)
        score = ((killed + timed_out) / tot) if tot > 0 else 0.0
        by_file[key] = {
            "total": tot,
            "killed": killed,
            "timeout": timed_out,
            "survived_count": len(survived),
            "mutation_score": score,
        }

    tot_all = len(results)
    tot_killed = sum(1 for r in results if r["status"] in {"killed", "timeout"})
    survivors = [r for r in results if r["status"] == "survived"]
    overall_score = (tot_killed / tot_all) if tot_all > 0 else 0.0

    report = {
        "total_mutants": tot_all,
        "killed_or_timeout": tot_killed,
        "survived_count": len(survivors),
        "overall_mutation_score": overall_score,
        "elapsed_sec": time.perf_counter() - t0,
        "by_file": by_file,
        "survivors": survivors,
    }
    out_path = REPO_ROOT / "outputs" / "diagnostics" / "phase5_mutation_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Phase 5 Mutation Testing Summary ===")
    print(
        f"Overall: {tot_killed}/{tot_all} killed+timeout "
        f"({overall_score:.2%}), {len(survivors)} survived in {report['elapsed_sec']:.1f}s"
    )
    for fname, st_dict in by_file.items():
        print(
            f"  {fname:28s}: {st_dict['killed'] + st_dict['timeout']}/{st_dict['total']} "
            f"({st_dict['mutation_score']:.2%}), survived={st_dict['survived_count']}"
        )
    print(f"Saved detailed report to {out_path}")


if __name__ == "__main__":
    main()
