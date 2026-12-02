"""
Validation tests for Stage F:
- Acyclic recipe merge check (_can_merge_acyclic) & _prune_dag_local
- Target-pair & GCD bridge discovery (_collect_target_pair_bridges)
- Fixed _ml_multi_route_beam_search, _ordering_beam_synthesis, and _joint_cluster_beam
- 26-feature ML ranker (extract_features_26, compute_puzzle_affinity, score_recipe_delta)
- Section 10 top-step subgoal bypass & D_local+U canary verification
"""
from pathlib import Path
import math
import pytest

from src.utils import Puzzle, load_puzzles
from src.verifier import verify_program
from src.dag_compiler import compile_dag
from src.ml_ranker import (
    extract_features_26,
    extract_features_v3,
    score_future_delta,
    score_recipe_delta,
    compute_puzzle_affinity,
)
from src.solvers.fast_engine import DictEngine
from src.solvers import dag_synthesizer as ds


def test_can_merge_acyclic_and_prune_local():
    """Verify cycle detection, missing-operand rejection, non-overlapping merge check, and local pruning."""
    seeds = {1, 2, 3}
    base = {6: ("*", 2, 3), 10: ("+", 6, 4)}
    # Note 4 not in base|seeds unless provided cleanly:
    base_clean = {4: ("+", 2, 2), 6: ("*", 2, 3), 10: ("+", 6, 4)}

    assert ds._can_merge_acyclic(base_clean, {}, seeds)
    assert ds._can_merge_acyclic(base_clean, {12: ("+", 10, 2)}, seeds)
    # Non-overwriting contract: redefining an existing node is safe because existing node is kept
    assert ds._can_merge_acyclic(base_clean, {6: ("+", 5, 1), 12: ("*", 6, 2)}, seeds)

    # Reject self-cycle, 2-cycle, 3-cycle, and dangling parent
    assert not ds._can_merge_acyclic(base_clean, {15: ("+", 15, 1)}, seeds)
    assert not ds._can_merge_acyclic(base_clean, {15: ("+", 16, 1), 16: ("-", 15, 1)}, seeds)
    assert not ds._can_merge_acyclic(
        base_clean,
        {15: ("+", 16, 1), 16: ("+", 17, 1), 17: ("-", 15, 2)},
        seeds,
    )
    assert not ds._can_merge_acyclic(base_clean, {15: ("+", 999, 1)}, seeds)

    dmap = {**base_clean, 99: ("+", 3, 2), 100: ("*", 99, 2)}
    pruned = ds._prune_dag_local(dmap, [10], seeds)
    assert pruned == {4: ("+", 2, 2), 6: ("*", 2, 3), 10: ("+", 6, 4)}


def test_collect_target_pair_bridges():
    """Verify target-pair diff, multiple, affine q*ta+-r, and shared GCD bridge discovery."""
    g = 10007
    ta = g * 19        # 190133
    tb = ta + 17       # 190150 (diff bridge)
    tc = ta * 7 + 5    # 1330936 (affine bridge)
    td = g * 23        # 230161 (shared GCD bridge with ta)
    p = Puzzle(
        id="test_stagef_bridges",
        seeds=[2, 3, 5, 7],
        targets=[ta, tb, tc, td],
        value_limit=1 << 28,
        registers=48,
    )
    with DictEngine(p, max_nodes=120_000, ram_gb=2.0) as de:
        cand_recipes: dict[int, list[dict[int, tuple[str, int, int]]]] = {t: [] for t in p.targets}
        n_added = ds._collect_target_pair_bridges(
            p.targets, set(p.seeds), de, {}, cand_recipes, max_pairs=20
        )
        assert n_added >= 2
        # Diff bridge tb = ta + 17 should be discovered referencing ta
        assert any(tb in r and r[tb][0] in ("+", "*") and (ta in (r[tb][1], r[tb][2]))
                   for r in cand_recipes[tb])
        # Affine bridge tc = 7*ta + 5 should reference ta
        assert any(any(ta in (op_a, op_b) for _, (_, op_a, op_b) in r.items())
                   for r in cand_recipes[tc])


def test_stage_f_beams_and_joint_cluster_validity():
    """
    Verify _ml_multi_route_beam_search, _ordering_beam_synthesis, and _joint_cluster_beam
    find optimal shared paths without cycles or NameErrors and compile validly.
    """
    seeds = [2, 3, 5]
    seeds_set = set(seeds)
    # Deliberately pass harder order [636, 424] so optimal ordering [424, 636] wins (7 ops)
    p = Puzzle(id="test_stagef_beams", seeds=seeds, targets=[636, 424], value_limit=1 << 20, registers=48)
    shared_r1 = {4: ("+", 2, 2), 16: ("*", 4, 4), 48: ("*", 16, 3), 53: ("+", 48, 5), 212: ("*", 53, 4), 424: ("*", 212, 2)}
    shared_r2 = {**shared_r1, 636: ("+", 424, 212)}
    alt_r2 = {9: ("*", 3, 3), 27: ("*", 9, 3), 54: ("+", 27, 27), 108: ("+", 54, 54), 106: ("-", 108, 2), 6: ("*", 2, 3), 636: ("*", 106, 6)}
    cand_recipes = {424: [shared_r1], 636: [alt_r2, shared_r2, {212: ("/", 424, 2), 636: ("+", 424, 212)}]}

    with DictEngine(p, max_nodes=30_000, ram_gb=2.0) as de:
        ob = ds._ordering_beam_synthesis(
            [636, 424], seeds_set, de, cand_recipes, {}, beam_width=16, time_budget=2.0, initial_ub=15
        )
        assert ob is not None
        assert len(ob) <= 7
        assert verify_program(p, compile_dag(p, ob, n_trials=8)).valid

        mr = ds._ml_multi_route_beam_search(
            [636, 424], seeds_set, de, cand_recipes, {}, {**alt_r2, **shared_r1},
            orderings=[[636, 424], [424, 636]], beam_width=12, branch_k=4, time_budget=2.0
        )
        assert mr is not None
        assert len(mr) <= 7
        assert verify_program(p, compile_dag(p, mr, n_trials=8)).valid

        # _joint_cluster_beam must keep unrelated base_defs nodes when optimizing cluster
        p3 = Puzzle(id="test_stagef_jcb", seeds=seeds, targets=[424, 636, 17], value_limit=1 << 20, registers=48)
        base_17 = {15: ("*", 3, 5), 17: ("+", 15, 2)}
        jcb = ds._joint_cluster_beam(
            [424, 636], seeds_set, base_17, de, cand_recipes, {},
            beam_width=16, time_budget=2.0, all_targets=[424, 636, 17]
        )
        assert jcb is not None
        assert 17 in jcb and 424 in jcb and 636 in jcb
        assert len(jcb) <= 9
        assert verify_program(p3, compile_dag(p3, jcb, n_trials=8)).valid


def test_ml_ranker_26f_features_and_affinity():
    """Verify 26-feature extraction, puzzle affinity bounds, and ML ranking preference."""
    seeds_set = {2, 3, 5}
    active = {6: ("*", 2, 3)}
    rem = [212 * 11, 212 * 13]
    aff = compute_puzzle_affinity([10007 * 11, 10007 * 13, 10007 * 17])
    assert math.isfinite(aff) and 0.0 <= aff <= 1.0

    compact = {25: ("*", 5, 5), 106: ("+", 25, 6), 212: ("+", 106, 106)}
    bloated = {
        4: ("+", 2, 2), 16: ("*", 4, 4), 48: ("*", 16, 3),
        53: ("+", 48, 5), 106: ("+", 53, 53), 212: ("+", 106, 106),
    }
    feats = extract_features_26(212, compact, 3, active, seeds_set, rem, puzzle_aff=aff)
    assert len(feats) == 26
    assert all(math.isfinite(float(x)) for x in feats)

    s_cmp = score_recipe_delta(212, compact, 3, active, seeds_set, rem, puzzle_aff=aff)
    s_blt = score_recipe_delta(212, bloated, 3, active, seeds_set, rem, puzzle_aff=aff)
    assert math.isfinite(s_cmp) and math.isfinite(s_blt)
    assert s_cmp < s_blt

    # Verify upgraded 36-feature contextual extractor & pure future tiebreaker:
    feats36 = extract_features_v3(212, compact, 3, active, seeds_set, rem, puzzle_aff=aff)
    assert len(feats36) == 36
    assert all(math.isfinite(float(x)) for x in feats36)
    # Anti-saturation: nontrivial tight_mod_cnt [23] must not trigger on small <= 512 ints
    assert feats36[23] == 0.0
    # Subtract-cycle safety & pure future score finiteness
    f_cmp = score_future_delta(212, compact, active, seeds_set, rem, puzzle_aff=aff)
    assert math.isfinite(f_cmp)


def test_section10_top_step_bypass_and_pool_regression():
    """
    Regression check: db_ensure_pools bit-band quota fix + Section 10 top-step subgoal
    bypass resolve `scored_0599` target 189459100889 cleanly (<= 14 ops) and verify.
    """
    csv_path = Path("data/puzzles.csv") if Path("data/puzzles.csv").exists() else Path("puzzles.csv")
    if not csv_path.exists():
        pytest.skip("data/puzzles.csv not present")
    puz_map = {p.id: p for p in load_puzzles(csv_path)}
    p599 = puz_map.get("scored_0599")
    if p599 is None or 189459100889 not in p599.targets:
        pytest.skip("scored_0599 target 189459100889 not found")

    sub_p = Puzzle(
        id="test_599_sub",
        seeds=p599.seeds,
        targets=[189459100889],
        value_limit=p599.value_limit,
        registers=p599.registers,
    )
    prog = ds.solve(sub_p, ram_gb=2.0)
    vr = verify_program(sub_p, prog)
    assert vr.valid, f"Failed verification: {vr.error}"
    assert len(prog) <= 14, f"Expected <=14 ops on 189459100889, got {len(prog)}"


def test_stage_c_soa_p2_radix64_and_kaggle_profile():
    """Verify Stage C SoA P2 table, radix64 LUT lower-bound, and 30GB Kaggle profile caps."""
    from src.solvers.fast_engine import get_ram_profile

    kprof = get_ram_profile("kaggle_high_ram")
    assert kprof["univ_cap"] == 380_000_000
    assert kprof["local_cap"] == 44_000_000
    assert kprof["local_scan"] == 12_000_000
    assert kprof["p2_cap"] == 32_000_000

    p = Puzzle(
        id="test_stagec_soa",
        seeds=[3, 7, 11],
        targets=[100003 * 997 + 19, 100019 * 887 - 13, (101 * 103) * 199 + 5],
        value_limit=1 << 44,
        registers=48,
    )
    with DictEngine(p, max_nodes=400_000, ram_gb=4.0) as de:
        assert de.p2_size > 0
        for t in p.targets:
            hits = de.bidir_probe(t, sorted(p.seeds), K=6)
            assert len(hits) > 0
            for d1, d2, pv, gq, sgq, d3, r, sgr, sh, sgsh, _sc in hits:
                assert pv == d1 * d2
                q_rec = (pv + gq) if sgq == 1 else (pv - gq)
                t2_rec = q_rec * d3 + (r if sgr == 1 else -r)
                t_rec = t2_rec if sgsh == 2 else (t2_rec + sh if sgsh == 1 else t2_rec - sh)
                assert t_rec == t


def test_stage_f_shared_muls_discovery():
    """Verify C99 fe_find_shared_muls & Python fallback discover a shared multi-target multiplier."""
    m_shared = (11 * 13) * (17 * 19)  # 46189 (16b, cost=3)
    tgts = [m_shared * 37 + 11, m_shared * 53 - 7, m_shared * 97 + 5, m_shared * 131 + 3, m_shared * 193 - 11]
    p = Puzzle(id="test_shared_muls", seeds=[2, 3, 5, 7, 11, 13, 17, 19], targets=tgts, value_limit=1 << 36, registers=48)
    with DictEngine(p, max_nodes=350_000, ram_gb=4.0) as de:
        assert de.has(m_shared)
        sm = de.discover_shared_muls(p.targets, K=8)
        assert m_shared in sm or any(t % m <= 16 for m in sm[:3] for t in tgts)
    with DictEngine(p, force_python=True, ram_gb=2.0) as de_py:
        sm_py = de_py.discover_shared_muls(p.targets, K=8)
        assert isinstance(sm_py, list)


def test_stage_d_egraph_rewrite_and_liveness_gate():
    """Verify distributive factoring & private algebraic folding reduce DAG ops validly."""
    p = Puzzle(
        id="test_stage_d_egraph",
        seeds=[2, 3, 5],
        targets=[180],
        value_limit=1 << 20,
        registers=48,
    )
    # 7*5 + 11*5 == 18*5 = 90 -> *2 = 180; rewrite merges (35 + 55) with 18 existing -> -1 op
    bloated_defs = {
        4: ("+", 2, 2),
        7: ("+", 5, 2),
        11: ("+", 7, 4),
        18: ("+", 11, 7),
        35: ("*", 5, 7),
        55: ("*", 5, 11),
        90: ("+", 35, 55),
        180: ("*", 90, 2),
    }
    out = ds._egraph_rewrite_pass(p, bloated_defs, p.targets, set(p.seeds))
    assert len(out) < len(bloated_defs)
    assert out[90] in (("*", 5, 18), ("*", 18, 5))
    prog = compile_dag(p, out, n_trials=16)
    assert verify_program(p, prog).valid

    # Product associative constant fold: (x * 3) * 5 -> x * 15 when 15 already available
    p2 = Puzzle(id="test_egraph_assoc", seeds=[2, 3, 5], targets=[300], value_limit=1 << 20, registers=48)
    defs2 = {
        15: ("*", 3, 5),
        20: ("*", 4, 5),
        4: ("+", 2, 2),
        60: ("*", 20, 3),
        300: ("*", 60, 5),
    }
    out2 = ds._egraph_rewrite_pass(p2, defs2, p2.targets, set(p2.seeds))
    assert len(out2) < len(defs2)
    assert verify_program(p2, compile_dag(p2, out2, n_trials=16)).valid
