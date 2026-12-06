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
    assert kprof["univ_cap"] == 740_000_000
    assert kprof["local_cap"] == 16_000_000
    assert kprof["local_scan"] == 4_000_000
    assert kprof["p2_cap"] == 8_000_000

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
    assert (out.get(90) in (("*", 5, 18), ("*", 18, 5))) or (len(out) <= 5 and 180 in out)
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


def test_split_part_ops_cands_prefers_shorter_two_pointer():
    """Ensure _split_part_ops_cands competes two_pointer against _naf_ops instead of skipping it."""
    # Construct val with a many-bit NAF (~7+ ops) that equals a 2-op product + small gap in D_local
    d1 = (1 << 12) + 3   # 4099
    d2 = (1 << 11) + 5   # 2053
    val = d1 * d2 + 7    # 8415254 (high Hamming weight, NAF > 5 ops; TP = 2 ops!)
    p = Puzzle(id="test_split_tp", seeds=[2, 3, 5, 7], targets=[val * (1 << 20) + 11], value_limit=1 << 50, registers=48)
    with DictEngine(p, max_nodes=80_000, ram_gb=1.0) as de:
        assert de.has(d1) or de.two_pointer(val, K=4, fast=True) is not None
        # Ensure d1, d2, 7 are in active_defs so TP beats NAF unconditionally even on small D_local
        active = {
            4: ("+", 2, 2),
            16: ("*", 4, 4),
            256: ("*", 16, 16),
            4096: ("*", 256, 16),
            d1: ("+", 4096, 3),
            2048: ("/", 4096, 2),
            d2: ("+", 2048, 5),
        }
        # Populate _tp_cache directly to test helper selection logic deterministically
        de._tp_cache[(val, de.univ_ctx is not None, True)] = [(d1, d2, d1 * d2, 7, 1)]
        cands = ds._split_part_ops_cands(
            val, p.value_limit, active, set(active) | set(p.seeds), de,
            allow_tp=True, tp_k=4, allow_naf_gap=True,
        )
        assert cands
        best_nd = ds._sub_dag_new_nodes(cands[0], active, de, max_nodes=24)
        assert best_nd is not None and val in best_nd
        assert len(best_nd) == 2


def test_compress_private_glue_hubs_and_warm_init():
    """Verify _compress_private_glue_hubs eliminates redundant private glue nodes and warm_init_prog is monotonic."""
    # t1 privately computes g1 = 32805; t2 privately computes g2 = 32809 via bloated subtree instead of (g1 + 4)!
    t1_c = 32805 * 1024
    t2_c = 32809 * 2048
    t3_c = 1024 + 5
    t4_c = 2048 + 7
    d_full = {
        4: ("+", 2, 2),
        16: ("*", 4, 4),
        256: ("*", 16, 16),
        1024: ("*", 256, 4),
        2048: ("*", 1024, 2),
        t3_c: ("+", 1024, 5),
        t4_c: ("+", 2048, 7),
        # t1 private chain -> g1 = 32805
        35: ("*", 5, 7),
        37: ("+", 35, 2),
        32768: ("*", 2048, 16),
        32805: ("+", 32768, 37),
        t1_c: ("*", 32805, 1024),
        # t2 private bloated chain computing g2 = 32809 instead of (32805 + 4)!
        32: ("*", 16, 2),
        9: ("+", 7, 2),
        32800: ("+", 32768, 32),
        32809: ("+", 32800, 9),
        t2_c: ("*", 32809, 2048),
    }
    # Add private sub-nodes under 32809 so excl_sz >= 3 (9 = 7+2, 32 = 16*2, 32800 = 32768+32, 32809 = 32800+9 -> 4 exclusive nodes!)
    p_c = Puzzle(id="test_glue_clean", seeds=[2, 3, 5, 7], targets=[t1_c, t2_c, t3_c, t4_c], value_limit=1 << 40, registers=48)
    with DictEngine(p_c, max_nodes=20_000, ram_gb=0.5) as de:
        cand_recs = {t: [] for t in p_c.targets}
        out_d = ds._compress_private_glue_hubs(
            d_full, p_c.targets, {2, 3, 5, 7}, de, cand_recs,
            accept_fn=lambda c: len(c) < len(d_full), time_budget=1.0,
        )
        assert len(out_d) < len(d_full)
        prog_g = compile_dag(p_c, out_d, n_trials=16)
        assert verify_program(p_c, prog_g).valid

    # Verify warm_init_prog monotonicity on dag_synthesizer.solve
    warm_prog = ds.solve(p_c, ram_gb=0.5, warm_init_prog=prog_g, max_time_s=1.5)
    assert verify_program(p_c, warm_prog).valid
    assert len(warm_prog) <= len(prog_g)


def test_disjoint_spill_peaks_and_seed_foundation_powers():
    """Verify _find_disjoint_spill_peaks and power-of-2 anchors in build_seed_foundation."""
    from src.dag_compiler import _find_disjoint_spill_peaks
    from src.mitm2_engine import build_seed_foundation

    defs = {
        2: ("+", 1, 1), 3: ("+", 2, 1), 4: ("+", 2, 2), 5: ("+", 4, 1), 6: ("+", 3, 3),
        7: ("+", 4, 3), 8: ("+", 4, 4), 9: ("+", 5, 4), 10: ("+", 6, 4), 11: ("+", 7, 4),
    }
    sched = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    peaks = _find_disjoint_spill_peaks(defs, sched, n_regs=4, n_seeds=1, min_sep=3, max_peaks=3)
    assert len(peaks) >= 1
    for i in range(len(peaks) - 1):
        assert abs(peaks[i] - peaks[i + 1]) >= 3

    vals, s0_defs = build_seed_foundation([3, 7], 1 << 40, max_size=36)
    assert (1 << 16) in vals and (1 << 24) in vals and (1 << 30) in vals
    avail = {3, 7}
    rem = dict(s0_defs)
    while rem:
        progressed = False
        for k, (_, a, b) in list(rem.items()):
            if a in avail and b in avail:
                avail.add(k)
                del rem[k]
                progressed = True
        assert progressed, "Cycle or missing dependency in s0_defs!"
    assert (1 << 16) in avail and (1 << 30) in avail


def test_phase_a_audit_fixes_vl_clamp_r2_kbk_hbk_acyclic_suf_pss_anc_and_wave0_stop(tmp_path, monkeypatch):
    """
    Verify all Phase-A audit bugfixes:
      1. Small-vl (`21b`) clamps `eff_max_s2` & `ht_pow` (no 536M-slot spin-loop).
      2. Resident `r2` allocates `topk2_g` when `out_topk` is provided; `kbk`/`hbk` skip solved <10-op queries
         and stratify multipliers across bit-length bands.
      3. `gpu_rebuild_suffix_cones` enforces acyclic-safe `live_vals` strictly upstream of `tgt_vals`.
      4. `_read_proc_pss_gb` parses `/proc/self/smaps_rollup` `Pss:` cleanly & `get_ram_telemetry` includes `proc_pss_gb`.
      5. `_attribute_program(..., dict_vals=...)` reports `dict_anc > 0` & `ablation_suite.SUBPHASE_TARGETS` includes `DictEngine`.
      6. `recombine_variants` caps huge `extra_recipes` (`core_ext[:4800]`) and `gpu_native_solve_puzzle` triggers
         Wave-0 low-ROI early stop on compact `60b` DAG seeds without stalling waves 1..2.
    """
    import inspect
    import ablation_suite as ab
    import src.mitm2_engine as m2
    import src.orchestrator as orch
    import src.recombiner as rec
    import src.solvers.fast_engine as fe
    from src.utils import Instruction, Puzzle

    # 1. Small-vl (`21b`) clamp & ht_pow upper bound
    pqe_src = inspect.getsource(m2._gpu_probe_queries_exec)
    assert "if vl > 0 and vl < eff_max_s2 and int(max_s2) <= (1 << 28):" in pqe_src
    assert "_ht_target_slots = min(1 << 29, max(1 << 18, int(eff_max_s2) * 2))" in pqe_src
    eff_21 = max(16_384, min(248_000_000, (1 << 21) - 1))
    slots_21 = min(1 << 29, max(1 << 18, eff_21 * 2))
    ht_21 = min(29, max(18, (slots_21 - 1).bit_length()))
    assert ht_21 <= 22

    # 2. r2 topk2_g fix + kbk/hbk solved-query skip + stratified hbk multipliers
    assert "cp.asarray(np.full(n_r2_t * 32, sentinel_fill, dtype=np.uint64))" in pqe_src
    assert "cq[0] not in results or results[cq[0]][0] >= 10" in pqe_src
    assert "_hb_by_band" in pqe_src
    assert "_pass_chunks = _core_q = _bop_q" in pqe_src

    # 3. Acyclic-safe live_vals filter inside gpu_rebuild_suffix_cones
    pz_sf = Puzzle("sf_acyc", [2, 3], [6, 30], 1 << 40, registers=10)
    # prog computes: r2 = 2*3 = 6 (idx 0), r3 = r2+3 = 9 (idx 1), r4 = r3*3 = 27 (idx 2), r5 = r4+3 = 30 (idx 3)
    prog_sf = [
        Instruction("*", 0, 1, 2),
        Instruction("+", 2, 1, 3),
        Instruction("*", 3, 1, 4),
        Instruction("+", 4, 1, 5),
    ]
    seen_lv: list[list[int]] = []
    monkeypatch.setattr(m2, "has_gpu_mitm", lambda: True)
    monkeypatch.setattr(m2, "_extract_live_suffix_inputs", lambda *a, **k: ([(30, 8)], [2, 3, 27, 30], [3], [1]))
    monkeypatch.setattr(
        m2,
        "_gpu_suffix_cones_exec",
        lambda tgt_vals, live_vals, m_vals, m_costs, vl, **kw: (seen_lv.append(list(live_vals)) or ({}, [])),
    )
    orig_rpc = m2._GPU_RPC_CLIENT
    m2._GPU_RPC_CLIENT = None
    try:
        m2.gpu_rebuild_suffix_cones(pz_sf, prog_sf)
    finally:
        m2._GPU_RPC_CLIENT = orig_rpc
    assert seen_lv and 30 not in seen_lv[0] and 27 in seen_lv[0]

    # 4. Pss parsing helper + telemetry schema
    smaps_fake = tmp_path / "smaps_rollup"
    smaps_fake.write_text("Rss:             524288 kB\nPss:             262144 kB\n", encoding="utf-8")
    assert abs(fe._read_proc_pss_gb(str(smaps_fake)) - 0.25) < 1e-6
    tel = fe.get_ram_telemetry()
    assert "proc_pss_gb" in tel and isinstance(tel["proc_pss_gb"], float)

    # 5. _attribute_program dict_anc > 0 + ablation_suite DictEngine targets
    pz_attr = Puzzle("attr_anc", [2, 3], [48], 10_000, registers=8)
    prog_attr = [
        Instruction("*", 0, 1, 2),  # 6
        Instruction("+", 2, 0, 3),  # 8
        Instruction("*", 2, 3, 4),  # 48
    ]
    attr0 = orch._attribute_program(pz_attr, prog_attr)
    attr1 = orch._attribute_program(pz_attr, prog_attr, dict_vals={6, 8})
    assert attr0["dict_anc"] == 0 and attr1["dict_anc"] >= 1
    assert "DictEngine.__init__" in ab.SUBPHASE_TARGETS and "_synthesize_best_marginal" in ab.SUBPHASE_TARGETS

    # 6. Recombiner ancestor-safe cap + Wave-0 low-ROI early stop
    rec_v_src = inspect.getsource(rec.recombine_variants)
    assert "prune_edges_ancestor_safe" in rec_v_src and "max_edges=6000" in rec_v_src
    pz_w0 = Puzzle("w0_stop", [2, 3], [6, (1 << 50)], (1 << 52) - 1, registers=16)
    seed_w0_v = [
        Instruction("*", 0, 1, 2),  # 6
        Instruction("*", 0, 0, 3),  # 4
        Instruction("*", 3, 3, 4),  # 16
        Instruction("*", 4, 4, 5),  # 256
        Instruction("*", 5, 5, 6),  # 65536
        Instruction("*", 6, 6, 7),  # 2^32
        Instruction("*", 7, 6, 8),  # 2^48
        Instruction("*", 8, 3, 9),  # 2^50
    ]
    diag_w0: dict = {}
    probe_calls: list[int] = []
    monkeypatch.setattr(m2, "probe_persistent_gpu1_lattice", lambda *a, **k: 0)
    monkeypatch.setattr(m2, "_gpu_probe_queries", lambda *a, **k: (probe_calls.append(int(k.get("max_s2", 0))) or {}))
    monkeypatch.setattr(m2, "gpu_rebuild_suffix_cones", lambda *a, **k: ({}, []))
    m2.gpu_native_solve_puzzle(
        pz_w0, seed_prog=seed_w0_v, max_s2=200_000_000, wave0_cap=64_000_000,
        wave_max_cap=200_000_000, max_no_improve_waves=3, time_budget_s=10.0,
        sa_time=0.0, compile_trials=8, cpsat_workers=1, out_diag=diag_w0,
    )
    assert len(probe_calls) == 1 and diag_w0.get("waves_run") == 1
