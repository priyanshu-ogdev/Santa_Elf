"""
Validation tests for Stage B (C99 Bloom, tier-8 array, batched sweep, deep BFS v2,
compiler alloc_reg upper-bound pruning) and Stage C (exact 3..6-target neighborhood
window MILP and LP-guided Directed Steiner Hypergraph Column Generation).
"""
import pytest
from src.utils import Puzzle
from src.verifier import verify_program
from src.dag_compiler import compile_dag
from src.solvers.fast_engine import DictEngine
from src.solvers import dag_synthesizer as ds


def test_bloom_tier8_and_batch_two_pointer():
    """
    Verify C99 Bloom prefilter (zero false negatives), L2/L3 cost<=8 `tier8_vals`
    fast two-pointer sweep, and batched 64-pointer `fe_batch_sweep` populate cache
    with valid arithmetic decompositions.
    """
    p = Puzzle(
        id="test_stageb_batch",
        seeds=[2, 3, 5, 7],
        targets=[10007 * 97 + 13, 10007 * 101 - 7, 10009 * 89 + 5, 10037 * 73 - 3],
        value_limit=1 << 32,
        registers=48,
    )
    with DictEngine(p, max_nodes=250_000, ram_gb=2.0) as de:
        assert de.c_scan_size > 0
        # Zero false negatives on Bloom-backed lookups for seed & small composites
        for x in (2, 3, 5, 7, 6, 10, 14, 15, 21, 35, 105):
            assert de.has(x), f"Bloom/hash lookup missed reachable node {x}"

        # Batch warm cache via single-pass C99 fe_batch_sweep
        de.batch_two_pointer(p.targets, K=12)
        has_u = de.univ_ctx is not None
        for t in p.targets:
            hits = de._tp_cache.get((t, has_u, True))
            assert hits is not None and len(hits) > 0
            d1, d2, prod, gap, sgn = hits[0]
            assert prod == d1 * d2
            if sgn == 1:
                assert prod + gap == t
            else:
                assert prod - gap == t

            # Individual fast two_pointer agrees with cached batch hits
            tp_fast = de.two_pointer(t, K=12, fast=True)
            assert tp_fast == hits[:12]


def test_deep_bidir_v2_act_mitm():
    """
    Verify C99 `fe_deep_bidir` v2 (`max_depth=5`, `ActP2` active-divisor MITM)
    finds exact active-hub decompositions on multi-step 36b+ targets.
    """
    h1 = 100003  # hypothetical shared active hub
    # 5-level arithmetic composition built from active hub + tiny constants
    t = ((h1 * 37 + 11) * 19 - 7) * 13 + 5
    p = Puzzle(
        id="test_stageb_deep_bidir",
        seeds=[2, 3, 5, 7],
        targets=[t],
        value_limit=1 << 50,
        registers=48,
    )
    with DictEngine(p, max_nodes=300_000, ram_gb=2.0) as de:
        act_sorted = sorted(p.seeds + [11, 13, 19, 37, h1])
        hits = de.deep_bidir_probe(t, act_sorted, beam_w=72, max_depth=5, K=6)
        assert len(hits) > 0
        # Every returned hit must arithmetically reconstruct `t`
        for h in hits:
            cur = h["leaf"]
            for kind, sgn, mul_v, rem_v, par_v in h["steps"]:
                if kind == 1:
                    lhs = cur * mul_v + (rem_v if sgn == 1 else -rem_v)
                elif kind == 2:
                    lhs = mul_v * mul_v + (rem_v if sgn == 1 else -rem_v)
                else:
                    lhs = cur + (mul_v if sgn == 1 else -mul_v)
                assert lhs == par_v
                cur = par_v
            assert cur == t


def test_alloc_reg_upper_bound_equivalence_and_validity():
    """
    Verify optimized `compile_dag` (upper-bound sorted `alloc_reg`) produces
    valid, verified instruction schedules under tight live register pressure.
    """
    seeds = [1, 2, 3, 5]
    defs = {}
    prev = 5
    # Create 65 chained nodes with skip-links forcing live-set spilling on 48 regs
    skips = []
    for k in range(1, 66):
        nv = prev + k * 2 + 1
        c = k * 2 + 1
        if c not in defs and c not in seeds:
            defs[c] = ("+", 1, c - 1) if (c - 1 in defs or c - 1 in seeds) else ("+", 2, 1)
            # Ensure valid parent construction from seeds
            if c - 1 not in defs and c - 1 not in seeds:
                cur = 2
                while cur + 1 < c:
                    defs[cur + 1] = ("+", cur, 1)
                    cur += 1
                defs[c] = ("+", cur, 1)
        defs[nv] = ("+", prev, c)
        if k % 3 == 0:
            skips.append(nv)
        prev = nv
    # Combine early skip values late so > 48 registers become live pressure
    acc = prev
    for sk in skips[:10]:
        nxt = acc + sk
        defs[nxt] = ("+", acc, sk)
        acc = nxt
    p = Puzzle(id="test_reg_alloc", seeds=seeds, targets=[acc], value_limit=1 << 40, registers=48)
    prog = compile_dag(p, defs, n_trials=12)
    vr = verify_program(p, prog)
    assert vr.valid, f"Compiled tight-reg DAG failed verification: {vr.error}"


def test_hypergraph_colgen_and_window_milp_optimal_sharing():
    """
    Verify Stage C `_solve_hypergraph_milp` and `_hypergraph_colgen` extract strictly
    smaller acyclic shared-hub hypergraphs over greedy/unshared baselines.
    """
    try:
        import scipy.optimize  # noqa: F401
    except ImportError:
        pytest.skip("scipy not installed")

    seeds_set = {2, 3, 5}
    # Greedy baseline uses independent unshared intermediate paths for [424, 636] (13 ops total)
    r1 = {
        4: ("+", 2, 2),
        16: ("*", 4, 4),
        48: ("*", 16, 3),
        53: ("+", 48, 5),
        8: ("*", 4, 2),
        424: ("*", 53, 8),
    }
    r2 = {
        9: ("*", 3, 3),
        27: ("*", 9, 3),
        54: ("+", 27, 27),
        108: ("+", 54, 54),
        106: ("-", 108, 2),
        6: ("*", 2, 3),
        636: ("*", 106, 6),
    }
    cur_defs = {**r1, **r2}

    # Shared optimal hypergraph reuses 212 = 53*4 across both targets (7 ops total)
    shared_r1 = {4: ("+", 2, 2), 16: ("*", 4, 4), 48: ("*", 16, 3), 53: ("+", 48, 5), 212: ("*", 53, 4), 424: ("*", 212, 2)}
    shared_r2 = {**shared_r1, 636: ("+", 424, 212)}

    cand_recipes = {424: [shared_r1], 636: [shared_r2]}
    p = Puzzle(id="test_stagec_milp", seeds=[2, 3, 5], targets=[424, 636], value_limit=1 << 20, registers=48)

    opt = ds._milp_polish([424, 636], seeds_set, cur_defs, cand_recipes, max_edges=100, time_limit=1.0)
    assert opt is not None
    assert len(opt) == 7 < len(cur_defs)
    assert verify_program(p, compile_dag(p, opt, n_trials=8)).valid

    # Verify _hypergraph_colgen also extracts <= 7 nodes via LP pricing + MILP
    with DictEngine(p, max_nodes=20_000, ram_gb=2.0) as de:
        opt_cg = ds._hypergraph_colgen([424, 636], seeds_set, cur_defs, cand_recipes, de, {}, max_edges=100, time_limit=1.0)
        assert opt_cg is not None
        assert len(opt_cg) == 7
        assert verify_program(p, compile_dag(p, opt_cg, n_trials=8)).valid


def test_stage_d_ml_ranker_scoring():
    """
    Verify zero-dependency pure-Python `score_recipe_delta` returns finite scores
    and prefers shorter/better-sharing candidate recipes over bloated alternatives.
    """
    from src.ml_ranker import score_recipe_delta
    import math

    seeds_set = {2, 3, 5}
    active_defs = {6: ("*", 2, 3)}
    rem_targets = [212 * 11, 212 * 13]

    compact = {25: ("*", 5, 5), 106: ("+", 25, 6), 212: ("+", 106, 106)}
    bloated = {
        4: ("+", 2, 2),
        16: ("*", 4, 4),
        48: ("*", 16, 3),
        53: ("+", 48, 5),
        106: ("+", 53, 53),
        212: ("+", 106, 106),
    }
    s_compact = score_recipe_delta(212, compact, 3, active_defs, seeds_set, rem_targets)
    s_bloated = score_recipe_delta(212, bloated, 3, active_defs, seeds_set, rem_targets)
    assert math.isfinite(s_compact) and math.isfinite(s_bloated)
    assert s_compact < s_bloated
