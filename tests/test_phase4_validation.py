"""
tests/test_phase4_validation.py
Lightweight unit & invariant tests for all Phase 4 upgrades:
  1. `_bidir_cache` keys on full active tuple (no stale `-64` cache hits)
  2. `fe_local_create` Layer 2/3a/3b & Tier 4 fill without cost > 20 bloat
  3. `_milp_polish` trims dense candidate pools instead of returning None
  4. `_peephole_algebra_pass` commutative + distributive + live `r_track` tracking
  5. `_dag_peak_pressure` accuracy & `dag_synthesizer` + `submit.py` Phase 4 parity
"""
import importlib.util
import os
import sys

import pytest

from src.utils import Puzzle, Instruction, load_puzzles
from src.verifier import verify_program
from src.postpass import peephole
import src.solvers.fast_engine as fe
import src.solvers.dag_synthesizer as ds
import src.orchestrator as orch


def test_bidir_cache_full_active_key_no_stale_hit():
    clib = fe.get_clib()
    if clib is None:
        pytest.skip("C99 compiler unavailable")
    seeds = [17, 53, 97]
    p = Puzzle(id="bidir_cache_iso", seeds=seeds, targets=[17 * 53 * 53 * 97 + 123], value_limit=10**14)
    with fe.DictEngine(p, max_nodes=300_000, ram_gb="4.0") as de:
        assert de.p2_size > 0
        tgt = 17 * 53 * 53 * 97 + 123
        tail64 = list(range(100_000, 100_064))
        act1 = [17, 53, 97, 501] + tail64
        act2 = [17, 53, 97, 777] + tail64  # differs ONLY outside act[-64:]!
        _ = de.bidir_probe(tgt, act1, K=6)
        assert (tgt, de.univ_ctx is not None, tuple(act1)) in de._bidir_cache
        _ = de.bidir_probe(tgt, act2, K=6)
        assert len(de._bidir_cache) == 2, "Stale cache collision on act[:-64] difference!"


def test_local_create_layer3_purity_and_tier4_full_fill():
    orig = fe.get_ram_profile
    try:
        fe.get_ram_profile = lambda r="auto": {
            **orig("compact_ram"),
            "local_cap": 300_000,
            "local_ht_pow": 20,
            "local_scan": 100_000,
            "per_bucket": 16_000,
        }
        p = Puzzle(id="tier4_phase4", seeds=[17, 53, 97], targets=[9876543210123], value_limit=10**15)
        with fe.DictEngine(p, ram_gb="compact_ram") as de:
            if de.clib is None:
                pytest.skip("C99 compiler unavailable")
            n_scan = de.c_scan_size
            assert n_scan == 100_000, f"Expected full scan_cap=100,000, got {n_scan}"
            vals_arr = (fe.ctypes.c_uint64 * n_scan)()
            costs_arr = (fe.ctypes.c_uint8 * n_scan)()
            got = int(de.clib.fe_dict_copy_cheap(
                de.ctx, vals_arr, costs_arr, fe.ctypes.c_uint32(n_scan),
                fe.ctypes.c_uint8(63), fe.ctypes.c_int(1), fe.ctypes.c_int(64),
            ))
            assert got == n_scan
            max_scan_c = max(costs_arr[i] for i in range(got))
            assert max_scan_c <= 20, f"Found unexpected cost > 20 node in scan_vals: max_cost={max_scan_c}"
    finally:
        fe.get_ram_profile = orig


def test_milp_polish_trims_dense_edges_cleanly():
    # Create cur_defs and dense alternative candidate_recipes whose total edges exceed max_edges,
    # ensuring _milp_polish trims extra recipes instead of aborting with None.
    seeds_set = {2, 3}
    t1, t2 = 12, 18
    # Suboptimal cur_defs (5 nodes) vs shared compact defs (3 nodes: 6=2*3, 12=6*2, 18=6*3)
    cur_defs = {
        4: ("+", 2, 2),
        8: ("+", 4, 4),
        12: ("+", 8, 4),
        9: ("*", 3, 3),
        18: ("+", 9, 9),
    }
    cand_recipes = {
        t1: [
            {6: ("*", 2, 3), 12: ("*", 6, 2)},
            {5: ("+", 2, 3), 10: ("*", 5, 2), 12: ("+", 10, 2)},
            {12: ("*", 4, 3), 4: ("+", 2, 2)},
        ],
        t2: [
            {6: ("*", 2, 3), 18: ("*", 6, 3)},
            {15: ("+", 12, 3), 18: ("+", 15, 3)},
        ],
    }
    # Force max_edges=9 (full union > 9, trimmed cap=1 -> <= 9 and finds shared 3-node DAG!)
    res = ds._milp_polish([t1, t2], seeds_set, cur_defs, cand_recipes, max_edges=9, time_limit=1.0)
    assert res is not None and len(res) < len(cur_defs)
    assert len(res) == 3


def test_peephole_algebra_commutative_and_distributive():
    # Test 1: c2 + (a - b) when (c2 - b) is already live in register
    # seeds: [10, 2, 5, 3] -> need target 12 via redundant (10 - 2) + 4 where (4 - 2) = 2 is live!
    p1 = Puzzle(id="peep_comm", seeds=[10, 2, 4], targets=[12], value_limit=100)
    prog1 = [
        Instruction("-", 0, 1, 3),  # r3 = 10 - 2 = 8
        Instruction("+", 2, 3, 4),  # r4 = 4 + 8 = 12 (2 + (a - b), where (4 - 2) = r1 = 2!)
    ]
    assert verify_program(p1, prog1).valid
    opt1 = peephole(p1, prog1)
    assert len(opt1) == 1 and verify_program(p1, opt1).valid

    # Test 2: (a * b) + a -> a * (b + 1) when b+1 is live
    p2 = Puzzle(id="peep_dist", seeds=[7, 5, 6], targets=[42], value_limit=100)
    prog2 = [
        Instruction("*", 0, 1, 3),  # r3 = 7 * 5 = 35
        Instruction("+", 3, 0, 4),  # r4 = 35 + 7 = 42 -> collapse to 7 * 6 = 42!
    ]
    assert verify_program(p2, prog2).valid
    opt2 = peephole(p2, prog2)
    assert len(opt2) == 1 and verify_program(p2, opt2).valid


def test_dag_peak_pressure_and_bundle_phase4_parity():
    dmap = {
        4: ("+", 2, 2),
        8: ("*", 4, 2),
        10: ("+", 8, 2),
    }
    pk, ov = ds._dag_peak_pressure(dmap, [8, 10], {2}, n_regs=48)
    assert pk >= 2 and ov == 0

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    submit_path = os.path.join(root, "submit.py")
    spec = importlib.util.spec_from_file_location("santa_submit_ph4", submit_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["santa_submit_ph4"] = mod
    spec.loader.exec_module(mod)

    puzs = {p.id: p for p in load_puzzles(os.path.join(root, "data", "puzzles.csv"))}
    for pid in ("scored_0066", "scored_0029"):
        p = puzs[pid]
        prog = orch.solve_puzzle(p, ram_gb="4.0")
        assert verify_program(p, prog).valid
        prog_sub = mod.solve_puzzle(
            mod.Puzzle(p.id, list(p.seeds), list(p.targets), p.value_limit, p.registers),
            sa_time=0.0, n_starts=1, ram_gb="4.0",
        )
        assert verify_program(p, prog_sub).valid
