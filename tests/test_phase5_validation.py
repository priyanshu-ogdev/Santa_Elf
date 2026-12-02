"""
tests/test_phase5_validation.py
Unit & integration invariants for Phase 5 upgrades:
  1. C99 `fe_deep_bidir` multi-layer pruned BFS & Python chain reconstruction
  2. C99 `fe_steiner_bridges` cross-target backward near-bridge discovery + Prim/Steiner MST
  3. Active ternary linear combination bridge `(c*a +- d*b) +- gap`
  4. Bundle parity (`submit.py` & `submissions/kaggle_submission_cell.py`) & end-to-end validity
"""
import importlib.util
import os
import sys

import pytest

from src.utils import Puzzle, load_puzzles
from src.verifier import verify_program
import src.solvers.fast_engine as fe
import src.solvers.dag_synthesizer as ds
import src.orchestrator as orch


def test_deep_bidir_probe_reconstructs_multi_layer_valid():
    clib = fe.get_clib()
    if clib is None:
        pytest.skip("C99 compiler unavailable")
    seeds = [14, 17, 25]
    # Synthetic 4-layer composed target (> 36 bits)
    q1 = 17 * 17 * 25 + 14  # 7239
    q2 = q1 * 34 + 3        # 246129
    q3 = q2 * 25 - 11       # 6153214
    tgt = q3 * 19 + 7       # 116911073
    p = Puzzle(id="ph5_deep_bidir", seeds=seeds, targets=[tgt], value_limit=10**15)
    with fe.DictEngine(p, max_nodes=300_000, ram_gb="4.0") as de:
        hits = de.deep_bidir_probe(tgt, sorted(seeds), beam_w=56, max_depth=4, K=4)
        assert hits, "Expected deep_bidir_probe to return valid hits"
        for h in hits:
            cur = h["leaf"]
            for kind, sgn, mul_v, rem_v, par_v in h["steps"]:
                if kind == 1:
                    prod = cur * mul_v
                    calc = (prod + rem_v) if sgn == 1 else (prod - rem_v)
                elif kind == 2:
                    sq = mul_v * mul_v
                    calc = (sq + rem_v) if sgn == 1 else (sq - rem_v)
                else:
                    calc = (cur + mul_v) if sgn == 1 else (cur - mul_v)
                assert calc == par_v
                cur = par_v
            assert cur == tgt
        added = ds._synthesize_best_marginal(tgt, {}, sorted(seeds), de, depth=2)
        assert added is not None and tgt in added


def test_steiner_bridges_discovers_near_pair_and_orders_mst():
    clib = fe.get_clib()
    if clib is None:
        pytest.skip("C99 compiler unavailable")
    seeds = [14, 17, 24, 25, 34]
    # 35-bit shared quotient Q with near-bridge df = 5
    q = 12345678901
    t_unrelated = 987654321
    t1 = q * 34 + 17
    t2 = (q + 5) * 68 - 14
    targets = sorted([t_unrelated, t1, t2])
    p = Puzzle(id="ph5_steiner", seeds=seeds, targets=targets, value_limit=10**16)
    with fe.DictEngine(p, max_nodes=300_000, ram_gb="4.0") as de:
        bridges = de.discover_steiner_bridges(targets, max_diff=65536, K=12)
        assert bridges, "Expected fe_steiner_bridges to discover near-bridge pair"
        matched = [b for b in bridges if {b["t1"], b["t2"]} == {t1, t2}]
        assert matched, f"Missing expected ({t1}, {t2}) bridge in {bridges}"
        pair_cost, hubs, lns_pairs = ds._build_steiner_plan(targets, bridges, de)
        assert (t1, t2) in pair_cost and (t2, t1) in pair_cost
        assert hubs and lns_pairs
        mst = ds._target_mst_order(targets, de, steiner_pair_cost=pair_cost)
        assert set(mst) == set(targets)


def test_active_ternary_linear_bridge():
    seeds = [11, 19]
    h1 = 100_000_003
    h2 = 200_000_017
    tgt = 3 * h1 + 7 * h2 + 11
    p = Puzzle(id="ph5_ternary", seeds=seeds, targets=[tgt], value_limit=10**15)
    with fe.DictEngine(p, max_nodes=100_000, ram_gb="4.0", force_python=True) as de:
        act_defs = {
            h1: ("+", 11, h1 - 11),
            h2: ("+", 19, h2 - 19),
        }
        act_sorted = sorted(set(seeds) | set(act_defs.keys()))
        added = ds._synthesize_best_marginal(tgt, act_defs, act_sorted, de, depth=2)
        assert added is not None and tgt in added
        assert len(added) <= 6


def test_phase5_bundle_parity_and_end_to_end():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    submit_path = os.path.join(root, "submit.py")
    cell_path = os.path.join(root, "submissions", "kaggle_submission_cell.py")
    with open(submit_path, "rb") as fs, open(cell_path, "rb") as fc:
        b_sub = fs.read()
        b_cell = fc.read()
    assert b_sub == b_cell
    assert b"fe_deep_bidir" in b_sub and b"fe_steiner_bridges" in b_sub

    spec = importlib.util.spec_from_file_location("santa_submit_ph5", submit_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["santa_submit_ph5"] = mod
    spec.loader.exec_module(mod)

    puzs = {p.id: p for p in load_puzzles(os.path.join(root, "data", "puzzles.csv"))}
    for pid in ("scored_0066", "scored_0492"):
        p = puzs[pid]
        prog = orch.solve_puzzle(p, ram_gb="4.0")
        assert verify_program(p, prog).valid
        prog_sub = mod.solve_puzzle(
            mod.Puzzle(p.id, list(p.seeds), list(p.targets), p.value_limit, p.registers),
            sa_time=0.0, n_starts=1, ram_gb="4.0",
        )
        assert verify_program(p, prog_sub).valid
