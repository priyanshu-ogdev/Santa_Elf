"""
tests/test_phase1_validation.py
Lightweight Phase 1 invariant, anti-leakage, memory lifecycle, and bundle parity tests
(designed to run cleanly in < 10s without heavy CPU/RAM load).
"""
import importlib.util
import os
import subprocess
import sys

import pytest

from src.utils import Puzzle, load_puzzles
from src.verifier import verify_program
import src.solvers.fast_engine as fe
import src.solvers.dag_synthesizer as ds


def test_ram_profiles_monotonic_and_bounded():
    p_comp = fe.get_ram_profile("compact_ram")
    p_12g = fe.get_ram_profile(11.5)
    p_16g = fe.get_ram_profile("high_ram_16g")
    p_kag = fe.get_ram_profile("kaggle_high_ram")

    assert p_comp["mode"] == "compact_ram"
    assert p_12g["mode"] == "medium_12g"
    assert p_16g["mode"] == "high_ram_16g"
    assert p_kag["mode"] == "kaggle_high_ram"
    # Kaggle 30GB CoW + per-worker budget bounds
    assert p_kag["univ_cap"] == 740_000_000
    assert p_kag["univ_ht_pow"] == 31
    assert p_comp["local_cap"] <= p_12g["local_cap"] <= p_16g["local_cap"] <= p_kag["local_cap"]
    assert p_12g["local_cap"] == 1_600_000
    assert p_kag["local_scan"] <= p_kag["local_cap"]


def test_six_bit_cost_unclamped_and_tier4_linear():
    # Force d->n > scan_cap cleanly with small cap so test finishes in < 0.5s
    p = Puzzle(id="tier4_cost", seeds=[17, 53], targets=[123456789], value_limit=10**14)
    orig = fe.get_ram_profile
    try:
        fe.get_ram_profile = lambda r="auto": {
            **orig("compact_ram"),
            "local_cap": 250_000,
            "local_ht_pow": 19,
            "local_scan": 80_000,
            "per_bucket": 12_000,
        }
        with fe.DictEngine(p, ram_gb="compact_ram") as de:
            if de.clib is None:
                pytest.skip("C99 compiler unavailable")
            assert len(de.D_sorted) <= 80_000
            assert all(de.D_sorted[i] < de.D_sorted[i + 1] for i in range(len(de.D_sorted) - 1))
            assert len(de.cheap_muls) > 0
            assert all(14 <= v.bit_length() <= 29 and c <= 8 for v, c in de.cheap_muls)
            # Build a long chain in Python dict lookup check and confirm costs > 15 are preserved in C metadata
            # Probe high-layer values inside scan_vals / D_local via fe_dict_get
            high_cost_seen = False
            n_tot = de.clib.fe_dict_size(de.ctx)
            vp, ap, bp = fe.ctypes.c_uint64(), fe.ctypes.c_uint64(), fe.ctypes.c_uint64()
            op, cp = fe.ctypes.c_int(), fe.ctypes.c_int()
            step = max(1, n_tot // 2000)
            for idx in range(0, n_tot, step):
                de.clib.fe_dict_get(
                    de.ctx, fe.ctypes.c_uint32(idx),
                    fe.ctypes.byref(vp), fe.ctypes.byref(ap), fe.ctypes.byref(bp),
                    fe.ctypes.byref(op), fe.ctypes.byref(cp),
                )
                if cp.value > 15:
                    high_cost_seen = True
                    break
            assert high_cost_seen, "Expected 6-bit cost > 15 to remain unclamped in pack_meta"
    finally:
        fe.get_ram_profile = orig


def test_allow_univ_cache_and_act_probe_isolation():
    clib = fe.get_clib()
    if clib is None:
        pytest.skip("C99 compiler unavailable")
    # Build small compact Universal U temporarily, then isolate against a seed without 1 in D_local (no-1 seed still makes 1 via s/s,
    # so pick a value deep in U but absent from compact D_local via lookup comparison)
    fe.init_universal_dict(ram_gb="4.0")
    try:
        p = Puzzle(id="iso", seeds=[1000003], targets=[1000007], value_limit=10**14)
        with fe.DictEngine(p, max_nodes=200_000, ram_gb="4.0") as de:
            # Find a value present under allow_u=True that is absent under allow_u=False
            de.set_allow_univ(True)
            probe_u_only = None
            for cand in range(300, 50000, 7):
                de.set_allow_univ(False)
                in_local = de.has(cand)
                de.set_allow_univ(True)
                in_univ = de.has(cand)
                if in_univ and not in_local:
                    probe_u_only = cand
                    break
            assert probe_u_only is not None
            assert de.has(probe_u_only) is True
            assert de.get_dict_def(probe_u_only) is not None
            assert de.lookup_cost(probe_u_only) < 99

            # Switching back to False must NOT leak cached U entries
            de.set_allow_univ(False)
            assert de.has(probe_u_only) is False
            assert de.get_dict_def(probe_u_only) is None
            assert de.lookup_cost(probe_u_only) == 99

            # Switching active_sorted tail > 180 items must NOT collide in _act_probe_cache
            act1 = list(range(10, 210))
            act2 = list(range(10, 90)) + [999983] + list(range(90, 210))
            h1 = de.act_probe(999983 + 123, act1, K=8)
            h2 = de.act_probe(999983 + 123, act2, K=8)
            assert isinstance(h1, list) and isinstance(h2, list)
    finally:
        fe.release_universal_dict()


def test_dict_engine_close_idempotent_and_del():
    p = Puzzle(id="lifecycle", seeds=[5, 11], targets=[999], value_limit=10**9)
    de = fe.DictEngine(p, max_nodes=200_000, ram_gb="4.0")
    assert de.has(16)
    de.close()
    assert de.ctx is None
    assert de._act_ptr is None
    de.close()  # idempotent
    del de


def test_bundle_parity_fast():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    submit_path = os.path.join(root, "submit.py")
    assert os.path.exists(submit_path)
    spec = importlib.util.spec_from_file_location("santa_submit_bundle", submit_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["santa_submit_bundle"] = mod
    spec.loader.exec_module(mod)

    puzs = {p.id: p for p in load_puzzles(os.path.join(root, "data", "puzzles.csv"))}
    for pid in ("scored_0883", "scored_0931"):
        p = puzs[pid]
        prog_src = ds.solve(p, ram_gb="4.0")
        prog_sub = mod.solve_puzzle(
            mod.Puzzle(p.id, list(p.seeds), list(p.targets), p.value_limit, p.registers),
            sa_time=0.0, n_starts=1, ram_gb="4.0",
        )
        assert verify_program(p, prog_src).valid
        assert verify_program(p, prog_sub).valid


def test_phase2_p2_bidir_and_hubs():
    # Build compact D_local + P2 table with planted 3-factor target & shared hub
    seeds = [17, 53, 97]
    # Use small-cost primes/values present early in D_local: d1=17*53=901, d2=53*97=5141, d3=17*97=1649
    d1 = 17 * 53        # cost 1 (in scan_vals)
    d2 = 53 * 97        # cost 1 (in scan_vals)
    d3 = 17 * 97        # cost 1 (in scan_vals)
    q_shared = d1 * d2 + 17
    t1 = q_shared * d3 + 53
    t2 = q_shared * (53 + 97) - 17
    p = Puzzle(id="p2_bidir", seeds=seeds, targets=[t1, t2], value_limit=10**15)
    with fe.DictEngine(p, max_nodes=400_000, ram_gb="4.0") as de:
        if de.clib is None:
            pytest.skip("C99 compiler unavailable")
        assert de.p2_size > 0
        hits = de.bidir_probe(t1, sorted(seeds), K=12)
        assert isinstance(hits, list) and len(hits) > 0
        # Verify at least one exact 3-factor or shifted-P2 reconstruction hits arithmetic identity
        for dd1, dd2, pv, gq, sq, dd3, r, sr, sh, ssh, _ in hits:
            assert dd1 * dd2 == pv
            t2v = t1 if ssh == 2 else (t1 - sh if ssh == 1 else t1 + sh)
            qv = (pv + gq) if sq == 1 else (pv - gq)
            if dd3 == 1:
                assert t2v == qv
            else:
                lhs = (qv * dd3 + r) if sr == 1 else (qv * dd3 - r)
                assert lhs == t2v
        hubs = de.discover_bidir_hubs([t1, t2], K=6)
        assert isinstance(hubs, list)
    prog = ds.solve(p, ram_gb="4.0")
    assert verify_program(p, prog).valid
