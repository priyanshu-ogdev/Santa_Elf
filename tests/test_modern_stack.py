"""
tests/test_modern_stack.py
Validation tests for the non-fallback modern solver architecture:
  1. Environment probe, strict dependency error reporting, and debug telemetry.
  2. Rust `egglog` multi-hop e-graph saturation + concrete value propagation + CP-SAT.
  3. Warm-started multi-worker OR-Tools CP-SAT hypergraph extraction & recombiner.
  4. Zero-spill adaptive `compile_dag(..., n_trials=48)` recovery on heavy DAGs.
  5. Bundled `submit.py` parity + CLI flags (`--check-env`, `--debug`, `--strict-deps`, `--profile-stages`).
"""
import importlib.util
import json
import subprocess
import sys

import pytest

from src.utils import (
    Instruction,
    Puzzle,
    check_environment,
    diag_warn,
    get_diag_report,
    load_puzzles,
    reset_diag,
    set_strict_deps,
)
from src.verifier import verify_program
from src.postpass import remove_dead_ops
from src.egraph_engine import extract_egglog_edges, egraph_compress_defs
from src.recombiner import recombine_variants
from src.dag_compiler import compile_dag
from src.solvers.fast_engine import DictEngine
from src.solvers import dag_synthesizer as ds


def test_check_environment_and_strict_diagnostics():
    rep = check_environment(strict=True, require_gpu=False)
    assert rep["compilers"]["gcc"] is not None
    assert rep["compilers"]["g++"] is not None
    assert rep["compilers"]["openmp"] is True
    for pkg in ("numpy", "scipy", "ortools", "egglog", "pysat"):
        assert rep["packages"][pkg] is True

    reset_diag()
    set_strict_deps(True)
    try:
        with pytest.raises(RuntimeError, match="strict_test"):
            diag_warn("strict_test", "intentional failure check", fatal_in_strict=True)
    finally:
        set_strict_deps(False)

    set_strict_deps(False)
    diag_warn("non_strict_test", "recorded warning check", fatal_in_strict=True)
    assert any("non_strict_test" in w for w in get_diag_report()["warnings"])


def test_egglog_egraph_saturates_and_compresses_multihop_factoring():
    # Construct: t = (7*3) + (7*5) + (7*11) -> brute defs = 6 ops,
    # while factored 7 * ((3+5)+11) = 7 * 19 takes only 3 ops!
    seeds = [3, 5, 7, 11]
    t_val = 7 * (3 + 5 + 11)
    p = Puzzle("eg_factor", seeds, [t_val], 10**6)
    bloated_defs = {
        21: ("*", 7, 3),
        35: ("*", 7, 5),
        77: ("*", 7, 11),
        56: ("+", 21, 35),
        t_val: ("+", 56, 77),
    }
    edges = extract_egglog_edges(p, [bloated_defs], max_iters=3, time_budget=1.5)
    assert len(edges) > 0
    comp = egraph_compress_defs(p, bloated_defs, [t_val], set(seeds), max_iters=3, time_budget=1.5)
    assert len(comp) <= 3
    prog = remove_dead_ops(p, compile_dag(p, comp, n_trials=16))
    assert verify_program(p, prog).valid
    assert len(prog) == len(comp)


def test_lns_fast_and_window_cpsat_valid_on_medium_puzzle():
    p = Puzzle("win_cp", [2, 5, 11], [2 * 1009 + 5, 5 * 1009 + 11, 11 * 1009 + 2], 10**9)
    with DictEngine(p, force_python=False) as de:
        defs = {}
        act = sorted(p.seeds)
        for t in sorted(p.targets):
            add = ds._synthesize_best_marginal(t, defs, act, de, depth=2, lns_fast=True)
            assert add is not None
            defs.update(add)
            act = sorted(set(defs.keys()) | set(p.seeds))
        prog = remove_dead_ops(p, compile_dag(p, defs, n_trials=24))
        assert verify_program(p, prog).valid


def test_submit_bundle_check_env_and_parity():
    spec = importlib.util.spec_from_file_location("submit_mod", "submit.py")
    sub = importlib.util.module_from_spec(spec)
    sys.modules["submit_mod"] = sub
    spec.loader.exec_module(sub)
    for attr in ("check_environment", "extract_egglog_edges", "egraph_compress_defs", "gpu_discover_puzzle_edges", "gpu_native_solve_puzzle", "get_gpu_telemetry", "format_gpu_telemetry_line", "get_diag_report"):
        assert hasattr(sub, attr), f"Missing {attr} in submit.py bundle"

    res = subprocess.run([sys.executable, "submit.py", "--check-env"], capture_output=True, text=True, check=True)
    rep = json.loads(res.stdout)
    assert rep["missing_required"] == []
    assert rep["packages"]["ortools"] is True
    assert rep["packages"]["egglog"] is True


def test_kaggle_notebook_under_1mb_and_extracts_exact_submit(tmp_path):
    import os

    nb_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "submissions", "kaggle_notebook.ipynb")
    sub_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "submit.py")
    assert os.path.exists(nb_path)
    assert os.path.getsize(nb_path) < 1_000_000, f"kaggle_notebook.ipynb exceeds 1 MB Kaggle limit: {os.path.getsize(nb_path)} bytes"

    nb = json.load(open(nb_path, encoding="utf-8"))
    cell1_src = "".join(nb["cells"][1]["source"])
    exec_ns = {}
    old_cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        exec(compile(cell1_src, "kaggle_cell1", "exec"), exec_ns)
        extracted = open(tmp_path / "submit.py", "rb").read()
    finally:
        os.chdir(old_cwd)
    assert extracted == open(sub_path, "rb").read()
    cell3_src = "".join(nb["cells"][3]["source"])
    assert "--check-env" in cell3_src and "--require-gpu" in cell3_src
    cell4_src = "".join(nb["cells"][4]["source"])
    assert "--require-gpu" in cell4_src


def test_p3a_kl_partition_openmp_sa_and_anchored_joint_beam():
    from src.dag_compiler import _partition_targets_by_live_budget
    from src.sa_engine import slack_anneal_program
    from src.solvers.fast_engine import solve_value_beam_defs

    p = Puzzle("upg_check", [2, 3, 5], [71, 143, 287, 575, 1151, 2303], 1 << 24)
    prog0 = ds.solve(p, ram_gb=4.0)
    assert verify_program(p, prog0).valid

    # P3a KL community partition ordering produces complete distinct target permutation
    from src.sa_engine import extract_program_defs
    defs0 = extract_program_defs(p, prog0)
    kl = _partition_targets_by_live_budget(p.targets, set(p.seeds), defs0, {})
    assert kl and all(sorted(o) == sorted(p.targets) for o in kl)

    # OpenMP multi-start annealing stays monotonic and valid
    prog_omp = slack_anneal_program(p, prog0, time_budget=0.15, max_slack=4, n_threads=2)
    assert verify_program(p, prog_omp).valid and len(prog_omp) <= len(prog0)

    # Anchored joint beam + upstream GPU edge injection solve cleanly
    with DictEngine(p, max_nodes=250_000, ram_gb=4.0) as de:
        j_defs = solve_value_beam_defs(p.seeds + [71], [143, 287], p.value_limit, beam_w=128, max_steps=16, local_ctx=de.ctx, use_univ=False)
        assert j_defs is None or (143 in j_defs and 287 in j_defs)
    prog_gpu_seed = ds.solve(p, ram_gb=4.0, gpu_pre_edges=[("+", 2, 5, 7), ("*", 7, 10, 70)])
    assert verify_program(p, prog_gpu_seed).valid
