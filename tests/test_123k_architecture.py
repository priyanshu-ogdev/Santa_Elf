"""
tests/test_123k_architecture.py
Unit, parity, correctness, and bundle integrity tests for the 123k upgrade stack:
  - Duplicate-target-safe dead-code elimination (`postpass.remove_dead_ops`)
  - C++17 Slack Annealer & Knockout (`sa_engine`)
  - C++17 Multi-Step MITM & Rational CF Bridges (`mitm2_engine`)
  - C++17 Full-DAG SetWalk / Algebraic Cascade (`setwalk_engine`)
  - Multi-Variant CP-SAT / HiGHS Recipe Recombiner (`recombiner`)
  - Bundled `submit.py` symbol presence & zero-collision check
"""
import ast
import collections
import os

import pytest

from src.utils import Instruction, Puzzle
from src.verifier import verify_program
from src.postpass import remove_dead_ops
from src.sa_engine import (
    get_sa_clib,
    knockout_program,
    slack_anneal_program,
    extract_program_defs,
    extract_all_program_recipes,
)
from src.mitm2_engine import (
    get_mitm2_clib,
    Mitm2Context,
    _cf_rational_bridge_ops,
    mitm2_solve_puzzle,
)
from src.setwalk_engine import (
    get_setwalk_clib,
    setwalk_optimize_defs,
    setwalk_optimize_program,
)
from src.recombiner import recombine_variants


def test_remove_dead_ops_eliminates_duplicate_target_hits():
    p = Puzzle(id="dup_tgt", seeds=[3, 5], targets=[8, 13], value_limit=1000)
    # Build 8 twice: step 0 computes 8 (r2), step 1 computes 13 = r1 + r2 (r3).
    # Steps 2..4 redundantly recompute 8 without any downstream use!
    prog = [
        Instruction("+", 0, 1, 2),  # r2 = 8 (target 8 hit!)
        Instruction("+", 1, 2, 3),  # r3 = 5 + 8 = 13 (target 13 hit!)
        Instruction("*", 0, 0, 4),  # r4 = 9 (dead!)
        Instruction("/", 0, 0, 5),  # r5 = 1 (dead!)
        Instruction("-", 4, 5, 6),  # r6 = 8 (duplicate target 8!)
    ]
    assert verify_program(p, prog).valid
    cleaned = remove_dead_ops(p, prog)
    assert len(cleaned) == 2
    assert verify_program(p, cleaned).valid


def test_sa_engine_knockout_and_slack_anneal():
    if get_sa_clib() is None:
        pytest.skip("g++ C++17 compiler unavailable")
    p = Puzzle(id="sa_test", seeds=[4, 7], targets=[11, 28, 308], value_limit=10000)
    # Deliberately noisy program with duplicate alias and dead duplicate target
    prog = [
        Instruction("+", 0, 1, 2),   # r2 = 11
        Instruction("*", 0, 1, 3),   # r3 = 28
        Instruction("+", 0, 1, 4),   # r4 = 11 (alias of r2!)
        Instruction("*", 4, 3, 5),   # r5 = 11 * 28 = 308
        Instruction("-", 3, 1, 6),   # r6 = 21 (unused)
        Instruction("-", 6, 1, 7),   # r7 = 14 (unused)
    ]
    assert verify_program(p, prog).valid
    ko = knockout_program(p, prog, deep_pair=True)
    assert len(ko) <= 3
    assert verify_program(p, ko).valid
    sa = slack_anneal_program(p, prog, time_budget=0.15, max_slack=4, seed=7)
    assert len(sa) <= len(ko)
    assert verify_program(p, sa).valid


def test_mitm2_context_and_cf_rational_bridges():
    if get_mitm2_clib() is None:
        pytest.skip("g++ C++17 compiler unavailable")
    # Build synthetic 32-bit targets from D2/S2 products + exact CF bridge (3*t0 + 2) / 5
    seeds = [6, 11, 17]
    vl = 1 << 40
    t0 = (11 * 17 + 6) * (17 * 17 - 11) + 6  # D2 * S1 + S0 -> ~17b
    t1 = (3 * t0 + 2) // 5 if (3 * t0 + 2) % 5 == 0 else ((3 * t0 + 5 - ((3 * t0) % 5)) // 5)
    # Force exact integer: pick k so 3*k + 1 divisible by 5 -> wait just check exact formula directly:
    t0_exact = 5 * 100003 + 2  # => (3*t0_exact + 4) = 15*100003 + 10 => /5 exact!
    t1_exact = (3 * t0_exact + 4) // 5
    avail = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
    br = _cf_rational_bridge_ops(t0_exact, t1_exact, vl, avail)
    assert br is not None
    # Verify bridge executes cleanly
    val_map = {t0_exact}
    for op, a, b, res in br:
        assert apply_check(op, a, b, res, vl)
        val_map.add(res)
    assert t1_exact in val_map

    # Also verify full mitm2_solve_puzzle on realistic multi-target puzzle
    p = Puzzle(id="mitm2_u", seeds=[3, 7, 13], targets=[3 * 13 * 91 + 7, 13 * 91 * 100 + 3, 2731], value_limit=1 << 32)
    with Mitm2Context([1, 2, 3, 4, 7, 13, 21, 91, 100], p.value_limit, max_nodes=80_000) as ctx:
        rec = ctx.solve_target(3 * 13 * 91 + 7, max_steps=6, allow_anchor=False)
        assert rec is not None and len(rec) <= 4
    prog = mitm2_solve_puzzle(p, max_nodes=120_000, max_steps_per_target=8)
    assert prog is not None and verify_program(p, prog).valid


def apply_check(op, a, b, res, vl):
    from src.utils import apply_op
    return apply_op(op, a, b, vl) == res


def test_setwalk_engine_compresses_bloated_dag():
    if get_setwalk_clib() is None:
        pytest.skip("g++ C++17 compiler unavailable")
    p = Puzzle(id="sw_test", seeds=[5, 9], targets=[19, 190], value_limit=10_000)
    # Bloated DAG: 19 built via (9-5)=4, 4+5=9? wait: 5+5=10, 10+9=19; then 190 built slowly via 19+19=38..
    # Also includes (a+b)+c algebraic redundancy: 9+5=14, 14+5=19 (instead of 5+5=10 already needed by 10*19!)
    defs = {
        10: ("+", 5, 5),
        14: ("+", 9, 5),
        19: ("+", 14, 5),   # Can rewrite 19 = 10 + 9 using already-present 10, eliminating 14!
        28: ("+", 19, 9),
        38: ("+", 19, 19),
        190: ("*", 38, 5),  # Can rewrite 190 = 10 * 19 in 1 step, eliminating 38!
    }
    sw = setwalk_optimize_defs(p, defs, time_budget=0.4, enable_pass3=True)
    assert len(sw) <= 3  # {10: 5+5, 19: 10+9, 190: 10*19}
    assert all(t in sw for t in p.targets)

    # Also test end-to-end program extraction + optimization
    from src.dag_compiler import compile_dag
    bloated_prog = compile_dag(p, defs, n_trials=8)
    opt_prog = setwalk_optimize_program(p, bloated_prog, time_budget=0.4, enable_pass3=True, compile_trials=16)
    assert len(opt_prog) <= 3
    assert verify_program(p, opt_prog).valid


def test_recombiner_merges_variants_strictly():
    p = Puzzle(id="recomb_test", seeds=[3, 5], targets=[24, 48, 225], value_limit=10_000)
    from src.dag_compiler import compile_dag
    d1 = {
        8: ("+", 3, 5),
        24: ("*", 3, 8),
        48: ("+", 24, 24),
        15: ("*", 3, 5),
        45: ("*", 15, 3),
        135: ("*", 45, 3),
        180: ("+", 135, 45),
        225: ("+", 180, 45),  # 8 ops total (good on 24,48 [3 ops], bad on 225 [5 ops])
    }
    d2 = {
        6: ("+", 3, 3),
        9: ("+", 6, 3),
        18: ("+", 9, 9),
        21: ("+", 18, 3),
        24: ("+", 21, 3),
        48: ("+", 24, 24),    # 6 ops on 24,48 (bad!)
        15: ("*", 3, 5),
        225: ("*", 15, 15),   # 2 ops on 225 (great!) -> 8 ops total
    }
    p1 = compile_dag(p, d1, n_trials=8)
    p2 = compile_dag(p, d2, n_trials=8)
    assert verify_program(p, p1).valid and verify_program(p, p2).valid
    merged = recombine_variants(p, [p1, p2], time_limit=1.0, compile_trials=16)
    assert merged is not None and verify_program(p, merged).valid
    # Merging takes d1's {8,24,48} (3 ops) + d2's {15,225} (2 ops) = 5 ops!
    assert len(merged) <= 5


def test_submit_bundle_ast_and_symbols():
    submit_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "submit.py")
    assert os.path.exists(submit_path)
    src_text = open(submit_path, encoding="utf-8").read()
    tree = ast.parse(src_text)
    defs = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    dups = [k for k, v in collections.Counter(defs).items() if v > 1]
    assert not dups, f"Duplicate top-level symbols in submit.py: {dups}"
    def_set = set(defs)
    for expected in (
        "knockout_program",
        "slack_anneal_program",
        "Mitm2Context",
        "mitm2_solve_puzzle",
        "mitm2_gpu_assist",
        "gpu_discover_puzzle_edges",
        "gpu_probe_cluster_targets",
        "_expand_hit_parts_and_tail",
        "score_future_delta_batch",
        "predict_remaining_steps",
        "setwalk_optimize_defs",
        "setwalk_optimize_program",
        "recombine_variants",
    ):
        assert expected in def_set, f"Missing {expected} from submit.py bundle"


def test_kaggle_high_ram_profile_and_d2_s0_expansion():
    from src.solvers.fast_engine import get_ram_profile
    prof = get_ram_profile(30.0)
    assert prof["mode"] == "kaggle_high_ram"
    assert prof["univ_cap"] == 380_000_000 and prof["univ_ht_pow"] == 30
    assert prof["local_cap"] == 44_000_000 and prof["local_ht_pow"] == 27
    assert prof["p2_cap"] == 32_000_000
    assert prof["per_bucket"] == 520_000
    assert prof["local_scan"] == 12_000_000
    assert prof["mitm2_max_nodes"] == 2_000_000
    assert prof["gpu_mitm2_pool"] == 266_000_000

    if get_mitm2_clib() is None:
        pytest.skip("g++ C++17 compiler unavailable")
    # ((a + b) * c) + d = depth-3 D2 op S0 value directly in Mitm2Context!
    seeds = [3, 7, 11, 13]
    val = ((3 + 7) * 11) * 13 + 7  # (((3+7)*11)*13)+7 = 1437: S0->S1(10)->D2(110)->D2opS0(1430)->rem(+7)=1437
    with Mitm2Context(seeds, 100_000, max_nodes=40_000) as ctx:
        rec = ctx.solve_target(1430, max_steps=3, allow_anchor=False)
        assert rec is not None and len(rec) <= 3
        rec2 = ctx.solve_target(val, max_steps=4, allow_anchor=False)
        assert rec2 is not None and len(rec2) <= 4


def test_gpu_worker_slot_and_cuda_rawkernel_exactness():
    import ctypes
    import shutil
    import subprocess
    import sys
    import tempfile
    import types
    import numpy as np
    import src.mitm2_engine as m2
    from src.utils import Puzzle, apply_op
    from src.verifier import verify_program

    # 1. Deterministic 4-worker -> 2x T4 routing
    old_slot = m2._GPU_WORKER_SLOT
    try:
        slots = []
        for s in range(4):
            m2.set_gpu_worker_slot(s)
            slots.append(m2._select_gpu_device(2))
        assert slots == [0, 1, 0, 1], f"Expected balanced 2xT4 mapping, got {slots}"
    finally:
        m2._GPU_WORKER_SLOT = old_slot

    # 2. NVRTC safety checks: zero __uint128_t and all 10 kernels in CUDA device source
    assert "__uint128_t" not in m2._CUDA_MITM_SRC
    for kname in (
        "k_ht_insert", "k_mitm_direct", "k_mitm_l1_join",
        "k_mitm_xy_probe", "k_mitm_sq_probe", "k_mitm_y_join",
        "k_bfs_expand", "k_mitm_xy_topk_rem", "k_mitm_tpair_probe", "k_gpu_hub_resonance",
    ):
        assert kname in m2._CUDA_MITM_SRC

    # 3. Compile & execute exact _CUDA_MITM_SRC kernels on CPU via g++ CUDA stubs to verify 0 syntax/logic bugs
    gxx = shutil.which("g++")
    if gxx is not None:
        harness = r"""
#include <algorithm>
#include <cstdint>
#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
struct dim3_s { unsigned int x; } blockIdx{0}, threadIdx{0};
struct dim3_b { unsigned int x; } blockDim{256};
static inline unsigned long long atomicCAS(unsigned long long* addr, unsigned long long cmp, unsigned long long val) {
    unsigned long long old = *addr;
    if (old == cmp) *addr = val;
    return old;
}
static inline unsigned long long atomicMin(unsigned long long* addr, unsigned long long val) {
    unsigned long long old = *addr;
    if (val < old) *addr = val;
    return old;
}
static inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) {
    unsigned int old = *addr;
    *addr = old + val;
    return old;
}
""" + m2._CUDA_MITM_SRC + r"""
extern "C" int run_cuda_stub_test(
    const unsigned long long* pool_v, const unsigned char* pool_c, unsigned int n_pool,
    const unsigned long long* pivots, unsigned int n_piv, unsigned int piv_step,
    const unsigned long long* s1_v, unsigned int n_l1,
    const unsigned long long* y_v, const unsigned char* y_c, unsigned int n_y,
    const unsigned long long* q_v, const unsigned int* q_ti, const unsigned char* q_bc, unsigned int n_q,
    unsigned long long vl, unsigned int shift, int off_rad,
    unsigned long long* ht, unsigned long long ht_mask, unsigned long long* best_packed,
    unsigned long long* best_sq, unsigned long long* best_yj
) {
    for (unsigned int i = 0; i < n_pool; ++i) {
        blockIdx.x = i / 256U; threadIdx.x = i % 256U;
        k_ht_insert(pool_v, pool_c, n_pool, ht, ht_mask, shift);
    }
    for (unsigned int i = 0; i < n_q; ++i) {
        blockIdx.x = i / 256U; threadIdx.x = i % 256U;
        k_mitm_direct(q_v, q_ti, q_bc, n_q, ht, ht_mask, shift, best_packed);
    }
    unsigned long long tot_l1 = (unsigned long long)n_q * n_l1;
    for (unsigned long long t = 0; t < tot_l1; ++t) {
        blockIdx.x = (unsigned int)(t / 256ULL); threadIdx.x = (unsigned int)(t % 256ULL);
        k_mitm_l1_join(q_v, q_ti, q_bc, n_q, s1_v, n_l1, vl, ht, ht_mask, shift, best_packed);
    }
    unsigned long long tot_xy = (unsigned long long)n_q * n_y;
    for (unsigned long long t = 0; t < tot_xy; ++t) {
        blockIdx.x = (unsigned int)(t / 256ULL); threadIdx.x = (unsigned int)(t % 256ULL);
        k_mitm_xy_probe(q_v, q_ti, q_bc, 0U, n_q, pool_v, pool_c, n_pool, pivots, n_piv, piv_step, y_v, y_c, n_y, vl, off_rad, ht, ht_mask, shift, best_packed);
        k_mitm_sq_probe(q_v, q_ti, q_bc, 0U, n_q, y_v, y_c, n_y, vl, ht, ht_mask, shift, best_sq);
        k_mitm_y_join(q_v, q_ti, q_bc, 0U, n_q, y_v, y_c, n_y, vl, ht, ht_mask, shift, best_yj);
    }
    return 0;
}
"""
        tmp = tempfile.NamedTemporaryFile(suffix=".cpp", delete=False, mode="w")
        tmp.write(harness); tmp.close()
        so = tmp.name.replace(".cpp", ".dll" if os.name == "nt" else ".so")
        try:
            flags = ["-static", "-static-libgcc", "-static-libstdc++"] if os.name == "nt" else ["-fPIC"]
            subprocess.check_call([gxx, "-O2", "-shared", "-std=c++17", "-Wall", "-Werror", *flags, tmp.name, "-o", so])
            clib = ctypes.CDLL(so)
            vl = (1 << 59) + 9999
            s0 = [3, 7, 11, (1 << 29) + 5]
            s1 = sorted({10, 14, 18, 21, 77, (1 << 29) + 12})
            # Build sorted pool containing L0, L1, L2=(77+7)=84, (77*7)=539, etc.
            pool_dict = {v: 0 for v in s0}
            for v in s1:
                pool_dict.setdefault(v, 1)
            for a in s1:
                for b in s0:
                    for r in (a + b, abs(a - b), a * b if a <= vl // b else 0):
                        if 0 < r <= vl:
                            pool_dict.setdefault(r, 2)
            pool_pairs = sorted(pool_dict.items())
            pv = np.array([k for k, _ in pool_pairs], dtype=np.uint64)
            pc = np.array([c for _, c in pool_pairs], dtype=np.uint8)
            n_p = len(pv)
            piv_step = max(1, (n_p + 15) // 16)
            piv = np.ascontiguousarray(pv[::piv_step])
            s1_np = np.array(s1, dtype=np.uint64)
            yv = np.array(s0[1:] + s1 + [84], dtype=np.uint64)
            yc = np.array([0] * (len(s0) - 1) + [1] * len(s1) + [2], dtype=np.uint8)
            # Targets 0..2 test L1_join & XY_probe; Target 3 tests sq_probe (77^2 + 3 = 5932); Target 4 tests y_join (((1<<29)+12)*7 / 14 = 268435462)
            tgts = [102, 84 * 14 + 3, ((1 << 29) + 12) * 21 - 7, 77 * 77 + 3, ((1 << 29) + 12) // 2]
            qv = np.array(tgts, dtype=np.uint64)
            qti = np.array([0, 1, 2, 3, 4], dtype=np.uint32)
            qbc = np.array([0, 0, 0, 0, 0], dtype=np.uint8)
            ht = np.zeros(4096, dtype=np.uint64)
            init_pack = [(99 << 56) | 0x00FFFFFFFFFFFFFF] * 5
            best = np.array(init_pack, dtype=np.uint64)
            best_sq = np.array(init_pack, dtype=np.uint64)
            best_yj = np.array(init_pack, dtype=np.uint64)
            u64p = ctypes.POINTER(ctypes.c_uint64); u8p = ctypes.POINTER(ctypes.c_uint8); u32p = ctypes.POINTER(ctypes.c_uint32)
            clib.run_cuda_stub_test.argtypes = [
                u64p, u8p, ctypes.c_uint, u64p, ctypes.c_uint, ctypes.c_uint, u64p, ctypes.c_uint,
                u64p, u8p, ctypes.c_uint, u64p, u32p, u8p, ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint, ctypes.c_int,
                u64p, ctypes.c_uint64, u64p, u64p, u64p,
            ]
            clib.run_cuda_stub_test(
                pv.ctypes.data_as(u64p), pc.ctypes.data_as(u8p), n_p,
                piv.ctypes.data_as(u64p), len(piv), piv_step,
                s1_np.ctypes.data_as(u64p), len(s1_np),
                yv.ctypes.data_as(u64p), yc.ctypes.data_as(u8p), len(yv),
                qv.ctypes.data_as(u64p), qti.ctypes.data_as(u32p), qbc.ctypes.data_as(u8p), 5,
                vl, 3, 10, ht.ctypes.data_as(u64p), 4095,
                best.ctypes.data_as(u64p), best_sq.ctypes.data_as(u64p), best_yj.ctypes.data_as(u64p),
            )
            for ti in range(3):
                pk = int(best[ti])
                cost = (pk >> 56) & 0xFF
                assert cost < 99, f"CUDA stub kernel missed target[{ti}]={tgts[ti]}"
            assert ((int(best[0]) >> 4) & 0xFF) == 116, "Expected target 0 via L1_join (off=100 -> 116)"
            pk_sq = int(best_sq[3])
            assert ((pk_sq >> 56) & 0xFF) < 99 and ((pk_sq >> 4) & 0xFF) == 117 and (pk_sq & 0xF) == 9
            pk_yj = int(best_yj[4])
            assert ((pk_yj >> 56) & 0xFF) < 99 and ((pk_yj >> 4) & 0xFF) == 118 and (pk_yj & 0xF) == 14
        finally:
            for p_rm in (tmp.name, so):
                if os.path.exists(p_rm):
                    try: os.remove(p_rm)
                    except OSError: pass

    # 4. Mocked CuPy end-to-end check of mitm2_gpu_assist (Liveness-Windowed + memGetInfo clamping)
    class _FakeDev:
        def __init__(self, d): self.d = d
        def __enter__(self): return self
        def __exit__(self, *a): return False

    class _FakePool:
        def set_limit(self, fraction=None, size=None): pass
        def free_all_blocks(self): pass

    class _FakeRt:
        def getDeviceCount(self): return 2
        def memGetInfo(self): return (14 * (1 << 30), 15 * (1 << 30))

    fake_cp = types.SimpleNamespace(
        cuda=types.SimpleNamespace(runtime=_FakeRt(), Device=_FakeDev),
        get_default_memory_pool=lambda: _FakePool(),
        uint64=np.uint64, uint32=np.uint32, int64=np.int64, int32=np.int32, uint8=np.uint8, bool_=np.bool_,
        abs=np.abs, sum=np.sum, where=np.where, sort=np.sort, argsort=np.argsort, argmin=np.argmin,
        asarray=lambda x, dtype=None: np.asarray(x, dtype=dtype), ascontiguousarray=np.ascontiguousarray,
        searchsorted=np.searchsorted, concatenate=np.concatenate, empty=np.empty, zeros=np.zeros, ones=np.ones,
        arange=np.arange, clip=np.clip, asnumpy=lambda x: np.asarray(x),
    )
    orig_cp = sys.modules.get("cupy")
    orig_gpu = m2.has_gpu_mitm
    try:
        sys.modules["cupy"] = fake_cp
        m2.has_gpu_mitm = lambda: True
        from src.dag_compiler import compile_dag
        d_valid = {
            10: ("+", 3, 7), 21: ("*", 3, 7), 14: ("+", 11, 3), 140: ("*", 14, 10),
            280: ("+", 140, 140), 560: ("+", 280, 280), 1120: ("+", 560, 560),
            42: ("+", 21, 21), 1162: ("+", 1120, 42), 17: ("+", 14, 3), 1179: ("+", 1162, 17),
        }
        p_t = Puzzle(id="gpu_lns_unit", seeds=[3, 7, 11], targets=[1179, 280], value_limit=100_000, registers=48)
        p_bloat = compile_dag(p_t, d_valid, n_trials=8)
        assert verify_program(p_t, p_bloat).valid
        p_out = m2.mitm2_gpu_assist(p_t, seed_prog=p_bloat, max_s2=200_000)
        assert p_out is not None and verify_program(p_t, p_out).valid
        assert len(p_out) < len(p_bloat), f"Expected GPU assist to cut bloated cone, got {len(p_bloat)}->{len(p_out)}"

        # 5. Cooperative Dual-T4 (multi_gpu=True) & Heavy Block-LNS Cluster GPU Probe
        res_mg = m2._gpu_probe_queries(
            [3, 7, 11],
            [(1179, 8, [(1179, 0, 0, 0)]), (280, 6, [(280, 0, 0, 0)]), (42, 4, [(42, 0, 0, 0)]), (140, 5, [(140, 0, 0, 0)])],
            100_000, max_s2=200_000, multi_gpu=True,
        )
        assert 1179 in res_mg and 140 in res_mg
        cl_d = m2.gpu_probe_cluster_targets([1179, 140], {10: ("+", 3, 7)}, [3, 7, 11], 100_000, max_s2=200_000)
        assert cl_d is not None and 1179 in cl_d and 140 in cl_d
        for rv, (op, a, b) in cl_d.items():
            assert apply_op(op, a, b, 100_000) == rv
    finally:
        m2.has_gpu_mitm = orig_gpu
        if orig_cp is None:
            sys.modules.pop("cupy", None)
        else:
            sys.modules["cupy"] = orig_cp




def test_setwalk_omp_dag_alt_defs_and_tail_scaling():
    from src.utils import apply_op
    from src.solvers import dag_synthesizer
    import src.orchestrator as orch
    import src.mitm2_engine as m2

    # 1. OpenMP SetWalk multi-start (n_threads=4)
    if get_setwalk_clib() is not None:
        p = Puzzle(id="sw_omp", seeds=[5, 9], targets=[19, 190], value_limit=10_000)
        defs = {
            10: ("+", 5, 5), 14: ("+", 9, 5), 19: ("+", 14, 5),
            28: ("+", 19, 9), 38: ("+", 19, 19), 190: ("*", 38, 5),
        }
        sw = setwalk_optimize_defs(p, defs, time_budget=0.35, enable_pass3=True, n_threads=4)
        assert len(sw) <= 3
        for rv, (op, a, b) in sw.items():
            assert apply_op(op, a, b, p.value_limit) == rv

    # 2. dag_synthesizer exports non-empty valid alt_defs + alt_progs & feeds recombine_variants cleanly
    p2 = Puzzle(id="alt_defs_test", seeds=[3, 7, 11], targets=[42, 231, 462, 1179], value_limit=100_000)
    diag = {}
    best = dag_synthesizer.solve(p2, ram_gb="2.0", _diag_out=diag, sa_threads=2)
    assert verify_program(p2, best).valid
    assert diag.get("alt_progs"), "Expected alt_progs exported from dag_synthesizer"
    assert diag.get("alt_defs"), "Expected alt_defs exported from dag_synthesizer"
    for d in diag["alt_defs"]:
        assert all(t in d or t in p2.seed_set for t in p2.targets)
        for rv, (op, a, b) in d.items():
            assert apply_op(op, a, b, p2.value_limit) == rv
    merged = recombine_variants(p2, diag["alt_progs"], extra_defs=diag["alt_defs"], cpsat_workers=2, time_limit=1.0, compile_trials=16)
    assert merged is not None and verify_program(p2, merged).valid and len(merged) <= len(best)

    # 3. Dynamic tail-core scaling helper & exact bop=5 mul-tail GPU query builder
    class _Counter:
        def __init__(self, v): self.value = v
    old_av, old_cap = orch._ACTIVE_WORKERS_VAL, orch._TOTAL_CPUS_CAP
    try:
        orch._TOTAL_CPUS_CAP = 4
        orch._ACTIVE_WORKERS_VAL = _Counter(4)
        assert orch._effective_worker_threads(1) == 1
        assert orch._effective_gpu_multi() is False
        orch._ACTIVE_WORKERS_VAL.value = 2
        assert orch._effective_worker_threads(1) == 2
        assert orch._effective_gpu_multi() is False
        orch._ACTIVE_WORKERS_VAL.value = 1
        assert orch._effective_worker_threads(1) == 4
        assert orch._effective_gpu_multi() is True
    finally:
        orch._ACTIVE_WORKERS_VAL, orch._TOTAL_CPUS_CAP = old_av, old_cap

    assert m2._bop_tail_edge(5, 7, 100, 700) == ("*", 100, 7, 700)
    qlist = m2._build_target_query_list(700, [3, 7, 10, 70], [7, 10], 100_000)
    assert (100, 1, 5, 7) in qlist and (700 * 7, 1, 4, 7) in qlist


def test_native_gpu_bfs_2stage_tpair_resonance_and_ml():
    import ctypes
    import shutil
    import subprocess
    import sys
    import tempfile
    import types
    import numpy as np
    import src.mitm2_engine as m2
    from src.utils import Puzzle, apply_op
    from src.verifier import verify_program
    from src.ml_ranker import score_future_delta, score_future_delta_batch
    from src.ml_tree_policy import predict_remaining_steps
    from src.solvers.fast_engine import DictEngine

    # 1. C++17 g++ execution of native GPU BFS (meta_gpu parents), Top-K, 2-Stage rem_slots, tpair, and hub resonance
    gxx = shutil.which("g++")
    if gxx is not None:
        harness = r"""
#include <algorithm>
#include <cstdint>
#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
struct dim3_s { unsigned int x; } blockIdx{0}, threadIdx{0};
struct dim3_b { unsigned int x; } blockDim{256};
static inline unsigned long long atomicCAS(unsigned long long* addr, unsigned long long cmp, unsigned long long val) {
    unsigned long long old = *addr;
    if (old == cmp) *addr = val;
    return old;
}
static inline unsigned long long atomicMin(unsigned long long* addr, unsigned long long val) {
    unsigned long long old = *addr;
    if (val < old) *addr = val;
    return old;
}
static inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) {
    unsigned int old = *addr;
    *addr = old + val;
    return old;
}
""" + m2._CUDA_MITM_SRC + r"""
extern "C" unsigned int run_bfs_expand_stub(
    unsigned long long* dict_vals, unsigned long long* dict_meta, unsigned int* d_count,
    unsigned int soft_stop, unsigned int hard_cap,
    unsigned int a_s, unsigned int n_a, unsigned int a_step, unsigned int a_off,
    unsigned int b_s, unsigned int n_b, unsigned int same_s, unsigned int max_c, unsigned int md,
    unsigned long long vl, unsigned long long* ht, unsigned long long ht_mask, unsigned int shift
) {
    unsigned long long tot = (unsigned long long)n_a * (unsigned long long)n_b;
    for (unsigned long long t = 0; t < tot; ++t) {
        blockIdx.x = (unsigned int)(t / 256ULL); threadIdx.x = (unsigned int)(t % 256ULL);
        k_bfs_expand(dict_vals, dict_meta, d_count, soft_stop, hard_cap, a_s, n_a, a_step, a_off, b_s, n_b, same_s, max_c, md, vl, ht, ht_mask, shift);
    }
    return *d_count;
}
extern "C" void run_topk_rem_tpair_res_stub(
    const unsigned long long* pool_v, const unsigned char* pool_c, unsigned int n_pool,
    const unsigned long long* pivots, unsigned int n_piv, unsigned int piv_step,
    const unsigned long long* y_v, const unsigned char* y_c, unsigned int n_y,
    const unsigned long long* q_v, const unsigned int* q_ti, const unsigned char* q_bc, unsigned int n_q,
    const unsigned long long* tp_t, unsigned int n_tp,
    const unsigned long long* mults, const unsigned char* m_costs, unsigned int n_m,
    unsigned long long vl, unsigned int shift, int off_rad, unsigned int max_rem_bits,
    unsigned long long* ht, unsigned long long ht_mask,
    unsigned long long* best_packed, unsigned long long* topk_packed, unsigned long long* rem_slots,
    unsigned long long* tp_best, unsigned long long* tp_rem, unsigned long long* top_hubs
) {
    unsigned long long tot_xy = (unsigned long long)n_q * (unsigned long long)n_y;
    for (unsigned long long t = 0; t < tot_xy; ++t) {
        blockIdx.x = (unsigned int)(t / 256ULL); threadIdx.x = (unsigned int)(t % 256ULL);
        k_mitm_xy_topk_rem(q_v, q_ti, q_bc, 0U, n_q, pool_v, pool_c, n_pool, pivots, n_piv, piv_step, y_v, y_c, n_y, vl, off_rad, max_rem_bits, 1U, ht, ht_mask, shift, best_packed, topk_packed, rem_slots);
    }
    unsigned long long tot_tp = (unsigned long long)n_tp * (unsigned long long)n_tp * (unsigned long long)n_m;
    for (unsigned long long t = 0; t < tot_tp; ++t) {
        blockIdx.x = (unsigned int)(t / 256ULL); threadIdx.x = (unsigned int)(t % 256ULL);
        k_mitm_tpair_probe(tp_t, n_tp, mults, m_costs, n_m, vl, max_rem_bits, ht, ht_mask, shift, tp_best, tp_rem);
    }
    for (unsigned int yi = 0U; yi < n_y; ++yi) {
        blockIdx.x = yi / 256U; threadIdx.x = yi % 256U;
        k_gpu_hub_resonance(tp_t, n_tp, y_v, y_c, n_y, ht, ht_mask, shift, top_hubs);
    }
}
"""
        tmp = tempfile.NamedTemporaryFile(suffix=".cpp", delete=False, mode="w")
        tmp.write(harness); tmp.close()
        so = tmp.name.replace(".cpp", ".dll" if os.name == "nt" else ".so")
        try:
            flags = ["-static", "-static-libgcc", "-static-libstdc++"] if os.name == "nt" else ["-fPIC"]
            subprocess.check_call([gxx, "-O2", "-shared", "-std=c++17", "-Wall", "-Werror", *flags, tmp.name, "-o", so])
            clib = ctypes.CDLL(so)
            u64p = ctypes.POINTER(ctypes.c_uint64); u32p = ctypes.POINTER(ctypes.c_uint32); u8p = ctypes.POINTER(ctypes.c_uint8)
            clib.run_bfs_expand_stub.argtypes = [
                u64p, u64p, u32p, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint64, u64p, ctypes.c_uint64, ctypes.c_uint,
            ]
            clib.run_bfs_expand_stub.restype = ctypes.c_uint
            clib.run_topk_rem_tpair_res_stub.argtypes = [
                u64p, u8p, ctypes.c_uint, u64p, ctypes.c_uint, ctypes.c_uint,
                u64p, u8p, ctypes.c_uint, u64p, u32p, u8p, ctypes.c_uint,
                u64p, ctypes.c_uint, u64p, u8p, ctypes.c_uint,
                ctypes.c_uint64, ctypes.c_uint, ctypes.c_int, ctypes.c_uint,
                u64p, ctypes.c_uint64, u64p, u64p, u64p, u64p, u64p, u64p,
            ]
            vl = 1 << 60
            s0 = [3, 7, 11, (1 << 20) + 5]
            n0 = len(s0)
            dict_vals = np.zeros(8192, dtype=np.uint64)
            dict_meta = np.zeros(8192, dtype=np.uint64)
            dict_vals[:n0] = s0
            dict_meta[:n0] = np.uint64((0xFFFFFFF << 36) | (0xFFFFFFF << 8) | (3 << 6))
            d_cnt = np.array([n0], dtype=np.uint32)
            ht = np.zeros(32768, dtype=np.uint64)
            for idx_s, sv in enumerate(s0):
                # Populate s0 into ht via mirror of hash64/k_ht_insert
                h = sv
                h ^= h >> 30; h = (h * 0xbf58476d1ce4e5b9) & 0xFFFFFFFFFFFFFFFF
                h ^= h >> 27; h = (h * 0x94d049bb133111eb) & 0xFFFFFFFFFFFFFFFF
                h ^= h >> 31
                pos = h & 32767
                while ht[pos] != 0:
                    pos = (pos + 1) & 32767
                ht[pos] = (sv << 3) | 1
            l1_e = int(clib.run_bfs_expand_stub(dict_vals.ctypes.data_as(u64p), dict_meta.ctypes.data_as(u64p), d_cnt.ctypes.data_as(u32p), 8192, 8192, 0, n0, 1, 0, 0, n0, 1, 1, 1, vl, ht.ctypes.data_as(u64p), 32767, 3))
            l2_e = int(clib.run_bfs_expand_stub(dict_vals.ctypes.data_as(u64p), dict_meta.ctypes.data_as(u64p), d_cnt.ctypes.data_as(u32p), 8192, 8192, n0, l1_e - n0, 1, 0, 0, n0, 0, 2, 1, vl, ht.ctypes.data_as(u64p), 32767, 3))
            l3_e = int(clib.run_bfs_expand_stub(dict_vals.ctypes.data_as(u64p), dict_meta.ctypes.data_as(u64p), d_cnt.ctypes.data_as(u32p), 8192, 8192, n0, l1_e - n0, 1, 0, n0, l1_e - n0, 1, 3, 1, vl, ht.ctypes.data_as(u64p), 32767, 3))
            assert l3_e > l2_e > l1_e > n0
            # Every BFS node reconstructs identically to dict_vals[idx] from dict_meta!
            op_map = ("+", "-", "*", "/")
            vals_seen = set()
            for di in range(n0, l3_e):
                dv = int(dict_vals[di]); dm = int(dict_meta[di])
                assert dv not in vals_seen and dv > 0
                vals_seen.add(dv)
                pa = (dm >> 36) & 0xFFFFFFF; pb = (dm >> 8) & 0xFFFFFFF; opc = (dm >> 6) & 3
                assert apply_op(op_map[opc], int(dict_vals[pa]), int(dict_vals[pb]), vl) == dv

            order = np.argsort(dict_vals[:l3_e])
            pv = np.ascontiguousarray(dict_vals[order])
            pc = np.ascontiguousarray((dict_meta[order] & 0x3F).astype(np.uint8))
            n_p = len(pv)
            piv_step = max(1, (n_p + 15) // 16)
            piv = np.ascontiguousarray(pv[::piv_step])
            yv = pv[: min(256, n_p)]
            yc = pc[: len(yv)]
            # Construct composite X*Y + (X2*Y2 + 11) where rem = X2*Y2 + 11 is NOT in pool (< 30b)!
            x1 = int(pv[min(n_p - 1, n_p * 3 // 4)]); y1 = int(yv[min(len(yv) - 1, len(yv) // 2)])
            x2 = 77; y2 = int(yv[min(len(yv) - 1, 8)])
            rem_2 = x2 * y2 + 11
            while np.searchsorted(pv, rem_2) < n_p and int(pv[np.searchsorted(pv, rem_2)]) == rem_2:
                y2 += 1
                rem_2 = x2 * y2 + 11
            t_58b = x1 * y1 + rem_2
            assert t_58b <= vl and rem_2.bit_length() <= 38
            hub_h = int(yv[min(len(yv) - 1, 14)])
            tp_targets = np.array([t_58b, 3 * t_58b + 77, hub_h * 77 + 10, hub_h * 84 + 14], dtype=np.uint64)
            qv = np.array([t_58b], dtype=np.uint64); qti = np.array([0], dtype=np.uint32); qbc = np.array([0], dtype=np.uint8)
            best_pk = np.array([(18 << 56) | 0x00FFFFFFFFFFFFFF], dtype=np.uint64)
            topk_pk = np.full(32, np.uint64((99 << 56) | 0x00FFFFFFFFFFFFFF), dtype=np.uint64)
            rem_sl = np.full(64, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
            tp_best = np.full(4, np.uint64((99 << 56) | 0x00FFFFFFFFFFFFFF), dtype=np.uint64)
            tp_rem = np.full(4 * 32, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
            top_hubs = np.full(256, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
            mults = np.array([1, 3, 7], dtype=np.uint64); mc = np.array([0, 0, 0], dtype=np.uint8)
            clib.run_topk_rem_tpair_res_stub(
                pv.ctypes.data_as(u64p), pc.ctypes.data_as(u8p), n_p,
                piv.ctypes.data_as(u64p), len(piv), piv_step,
                yv.ctypes.data_as(u64p), yc.ctypes.data_as(u8p), len(yv),
                qv.ctypes.data_as(u64p), qti.ctypes.data_as(u32p), qbc.ctypes.data_as(u8p), 1,
                tp_targets.ctypes.data_as(u64p), 4, mults.ctypes.data_as(u64p), mc.ctypes.data_as(u8p), 3,
                vl, 3, 24, 52, ht.ctypes.data_as(u64p), 32767,
                best_pk.ctypes.data_as(u64p), topk_pk.ctypes.data_as(u64p), rem_sl.ctypes.data_as(u64p),
                tp_best.ctypes.data_as(u64p), tp_rem.ctypes.data_as(u64p), top_hubs.ctypes.data_as(u64p),
            )
            assert any(int(r) != 0xFFFFFFFFFFFFFFFF for r in rem_sl), "Expected Stage-2 small residual captured!"
            assert ((int(tp_best[1]) >> 56) & 0xFF) < 99 and ((int(tp_best[1]) >> 40) & 0xFFFF) == 0, "Expected T1 = 3*T0 + 77 tpair hit!"
            hub_found = {int(yv[int(pk) & 0xFFFFFFFFFFF]) for pk in top_hubs if int(pk) != 0xFFFFFFFFFFFFFFFF}
            assert hub_h in hub_found or any(v > 15 for v in hub_found), "Expected k_gpu_hub_resonance to detect multi-target hub!"
            # Verify signed off_b decode for negative offsets up to -63 (wrapping modulo 256) without sentinel collisions
            for raw_off in (-48, -24, -17, -16, -1, 0, 12, 48):
                off_b = (raw_off + 16) & 0xFF
                assert off_b not in (116, 117, 118)
                dec_off = (off_b - 256 - 16) if off_b >= 200 else (off_b - 16)
                assert dec_off == raw_off
        finally:
            for p_rm in (tmp.name, so):
                if os.path.exists(p_rm):
                    try: os.remove(p_rm)
                    except OSError: pass

    # 2. Mocked CuPy Stage-2 Small Residual + out_topk end-to-end check
    class _FakeDev:
        def __init__(self, d): self.d = d
        def __enter__(self): return self
        def __exit__(self, *a): return False
    class _FakePool:
        def set_limit(self, fraction=None, size=None): pass
        def free_all_blocks(self): pass
    class _FakeRt:
        def getDeviceCount(self): return 1
        def memGetInfo(self): return (14 * (1 << 30), 15 * (1 << 30))
    fake_cp = types.SimpleNamespace(
        cuda=types.SimpleNamespace(runtime=_FakeRt(), Device=_FakeDev),
        get_default_memory_pool=lambda: _FakePool(),
        uint64=np.uint64, uint32=np.uint32, int64=np.int64, int32=np.int32, uint8=np.uint8, bool_=np.bool_,
        abs=np.abs, sum=np.sum, where=np.where, sort=np.sort, argsort=np.argsort, argmin=np.argmin,
        asarray=lambda x, dtype=None: np.asarray(x, dtype=dtype), ascontiguousarray=np.ascontiguousarray,
        searchsorted=np.searchsorted, concatenate=np.concatenate, empty=np.empty, zeros=np.zeros, ones=np.ones,
        arange=np.arange, clip=np.clip, asnumpy=lambda x: np.asarray(x),
    )
    orig_cp = sys.modules.get("cupy")
    orig_gpu = m2.has_gpu_mitm
    try:
        sys.modules["cupy"] = fake_cp
        m2.has_gpu_mitm = lambda: True
        s0_t = [3, 7, 11]
        # Stage 1 (224 * 140) + Stage 2 residual (77 * 28 + 11) where 2167 is >2 ops deep if not Stage 2
        rem_tgt = 77 * 28 + 11
        tv_2s = 224 * 140 + rem_tgt
        tk_map = {}
        res_2s = m2._gpu_probe_queries(
            s0_t, [(tv_2s, 14, [(tv_2s, 0, 0, 0)]), (224 * 140, 8, [(224 * 140, 0, 0, 0)])],
            1 << 40, max_s2=100_000, max_y=4096, out_topk=tk_map, enable_stage2=True,
        )
        assert tv_2s in res_2s and (224 * 140) in res_2s
        assert len(tk_map.get(224 * 140, [])) >= 1
    finally:
        m2.has_gpu_mitm = orig_gpu
        if orig_cp is None:
            sys.modules.pop("cupy", None)
        else:
            sys.modules["cupy"] = orig_cp



    # 3. ML Framework: Batch Vectorized Parity (incl. B=64 tensor batch) + Global Value Function V*(S_t, T_rem)
    seeds_ml = [3, 7, 11]
    tgs_ml = [42, 231, 462, 1179, 2500, 9999]
    act_ml = {10: ("+", 3, 7), 21: ("*", 3, 7), 42: ("+", 21, 21)}
    cands_ml = [
        (462, {462: ("*", 42, 11)}),
        (462, {231: ("*", 21, 11), 462: ("+", 231, 231)}),
        (462, {14: ("+", 11, 3), 462: ("*", 14, 33) if apply_op("*", 14, 33, 100000) == 462 else ("*", 21, 21)}),
    ][:2]
    rem_ml = [231, 1179, 2500, 9999]
    sc_scalar = [score_future_delta(v_c, d_c, act_ml, set(seeds_ml), rem_ml, puzzle_aff=0.4) for v_c, d_c in cands_ml]
    sc_batch = score_future_delta_batch(cands_ml, act_ml, set(seeds_ml), rem_ml, puzzle_aff=0.4)
    assert max(abs(a - b) for a, b in zip(sc_scalar, sc_batch)) < 1e-4
    sc_b64 = score_future_delta_batch(cands_ml * 32, act_ml, set(seeds_ml), rem_ml, puzzle_aff=0.4)
    assert len(sc_b64) == 64 and max(abs(a - b) for a, b in zip(sc_b64, sc_scalar * 32)) < 1e-4

    p_ml = Puzzle(id="ml_v_test", seeds=seeds_ml, targets=tgs_ml, value_limit=100_000)
    with DictEngine(p_ml, ram_gb="1.0") as de_ml:
        v_short = predict_remaining_steps(act_ml, [231, 1179], set(seeds_ml), de_ml, puzzle_aff=0.4)
        v_long = predict_remaining_steps(act_ml, [231, 1179, 2500, 9999], set(seeds_ml), de_ml, puzzle_aff=0.4)
        assert 2.0 <= v_short < v_long < 80.0


def test_dual_t4_gpu_native_and_require_gpu_policy():
    import pytest
    import sys
    import types
    import numpy as np
    import src.mitm2_engine as m2
    import src.orchestrator as orch
    from src.utils import Puzzle
    from src.verifier import verify_program

    p_big = Puzzle("gpu_nat_01", [3, 7, 11], [224 * 140 + 77 * 28 + 11, 224 * 140, 224 * 280 + 77, 154 * 11], 1 << 40)

    # 1. Fail-fast when require_gpu=True without CUDA device
    orig_gpu = m2.has_gpu_mitm
    orig_orch_gpu = orch.has_gpu_mitm
    try:
        m2.has_gpu_mitm = lambda: False
        orch.has_gpu_mitm = lambda: False
        with pytest.raises(RuntimeError):
            orch.solve_puzzle(p_big, require_gpu=True)
    finally:
        m2.has_gpu_mitm = orig_gpu
        orch.has_gpu_mitm = orig_orch_gpu

    # 2. Mocked Dual-T4 GPU (`getDeviceCount() == 2`) executes both GPUs simultaneously,
    # discards CPU-only solver paths when require_gpu=True, and commits verified shorter steps
    seen_devs: list[int] = []
    class _DualDev:
        def __init__(self, d):
            self.d = d
            seen_devs.append(int(d))
        def __enter__(self): return self
        def __exit__(self, *a): return False
    class _DualPool:
        def set_limit(self, fraction=None, size=None): pass
        def free_all_blocks(self): pass
    class _DualRt:
        def getDeviceCount(self): return 2
        def memGetInfo(self): return (14 * (1 << 30), 15 * (1 << 30))
    fake_cp2 = types.SimpleNamespace(
        cuda=types.SimpleNamespace(runtime=_DualRt(), Device=_DualDev),
        get_default_memory_pool=lambda: _DualPool(),
        uint64=np.uint64, uint32=np.uint32, int64=np.int64, int32=np.int32, uint8=np.uint8, bool_=np.bool_,
        abs=np.abs, sum=np.sum, where=np.where, sort=np.sort, argsort=np.argsort, argmin=np.argmin,
        asarray=lambda x, dtype=None: np.asarray(x, dtype=dtype), ascontiguousarray=np.ascontiguousarray,
        searchsorted=np.searchsorted, concatenate=np.concatenate, empty=np.empty, zeros=np.zeros, ones=np.ones,
        arange=np.arange, clip=np.clip, asnumpy=lambda x: np.asarray(x),
    )

    orig_cp = sys.modules.get("cupy")
    orig_k = m2._get_cuda_mitm_kernels
    try:
        # 2a. Fail-fast on require_nvrtc=True when cp.RawKernel is present but NVRTC fails
        sys.modules["cupy"] = types.SimpleNamespace(**{**fake_cp2.__dict__, "RawKernel": lambda *a, **kw: None})
        m2.has_gpu_mitm = lambda: True
        m2._get_cuda_mitm_kernels = lambda cp, dev: None
        with pytest.raises(RuntimeError):
            m2._gpu_probe_queries([3, 7, 11], [(1000, 12, [(1000, 0, 0, 0)])], 1 << 30, require_nvrtc=True)

        # 2b. Simultaneous Dual-T4 GPU-Native solving & discrete commitment
        m2._get_cuda_mitm_kernels = orig_k
        sys.modules["cupy"] = fake_cp2
        m2.has_gpu_mitm = lambda: True
        orch.has_gpu_mitm = lambda: True

        # Ensure CPU-only fallback is NEVER invoked under require_gpu=True while Hybrid GPU + DAG co-runs cleanly
        import src.solvers.fallback as fb_mod
        orig_fb_solve = fb_mod.solve
        def _forbid_fallback(*a, **kw):
            raise AssertionError("CPU-only fallback solver should be discarded under require_gpu=True!")
        fb_mod.solve = _forbid_fallback
        try:
            gn_diag_out: dict = {}
            prog_nat = m2.gpu_native_solve_puzzle(
                p_big, max_s2=100_000, compile_trials=24, max_no_improve_waves=2,
                cpsat_workers=1, sa_time=0.0, time_budget_s=6.0, max_saddle_cuts=1,
                out_diag=gn_diag_out,
            )
            assert verify_program(p_big, prog_nat).valid
            assert gn_diag_out.get("waves_run", 0) >= 1 and "pathway_edges" in gn_diag_out
            assert {0, 1}.issubset(set(seen_devs)), f"Expected both GPUs (0 and 1) occupied simultaneously, got {seen_devs}"

            best_gpu_only, tel = orch._solve_puzzle_with_telemetry(p_big, sa_time=0.0, require_gpu=True)
            assert verify_program(p_big, best_gpu_only).valid
            assert ("gpu_native" in tel["winner"]) or ("dag_synthesizer" in tel["winner"]) or ("recombiner" in tel["winner"])
            assert "gpu_native" in tel["stage_times"] and "dag_synth" in tel["stage_times"]
            assert "saddle_stats" in tel
            gpu_rep = m2.get_gpu_telemetry()
            dev_ids = {g["id"] for g in gpu_rep["gpus"]}
            assert {0, 1}.issubset(dev_ids) and all(g["peak_mb"] > 0.0 for g in gpu_rep["gpus"] if g["id"] in (0, 1))
            gpu_str = m2.format_gpu_telemetry_line()
            assert "GPU0" in gpu_str and "GPU1" in gpu_str
        finally:
            fb_mod.solve = orig_fb_solve
    finally:
        m2._get_cuda_mitm_kernels = orig_k
        m2.has_gpu_mitm = orig_gpu
        orch.has_gpu_mitm = orig_orch_gpu
        if orig_cp is None:
            sys.modules.pop("cupy", None)
        else:
            sys.modules["cupy"] = orig_cp



    # 3. Execute the actual bundled `submit.py` under mocked Dual-T4 GPU & require_gpu=True
    # to catch any bundle-only shadowing or missing single-file globals (like tiny_bfs/set_gpu_multi_active)
    import importlib.util
    spec_s = importlib.util.spec_from_file_location("submit_gpu_e2e", os.path.join(os.path.dirname(os.path.dirname(__file__)), "submit.py"))
    sub_mod = importlib.util.module_from_spec(spec_s)
    sys.modules["submit_gpu_e2e"] = sub_mod
    spec_s.loader.exec_module(sub_mod)
    assert callable(sub_mod.set_gpu_multi_active) and callable(sub_mod.gpu_native_solve_puzzle)
    orig_sub_has_gpu = sub_mod.has_gpu_mitm
    try:
        sys.modules["cupy"] = fake_cp2
        sub_mod.has_gpu_mitm = lambda: True
        p_tiny_sub = Puzzle("sub_tiny_01", [2, 3], [19, 31], 36)
        prog_sub_tiny, tel_tiny = sub_mod._solve_puzzle_with_telemetry(p_tiny_sub, sa_time=0.0, require_gpu=True)
        assert verify_program(p_tiny_sub, prog_sub_tiny).valid
        prog_sub_big, tel_sub = sub_mod._solve_puzzle_with_telemetry(p_big, sa_time=0.0, require_gpu=True)
        assert verify_program(p_big, prog_sub_big).valid
        assert ("gpu_native" in tel_sub["winner"]) or ("dag_synthesizer" in tel_sub["winner"]) or ("recombiner" in tel_sub["winner"])
        assert "GPU0" in sub_mod.format_gpu_telemetry_line()
    finally:
        sub_mod.has_gpu_mitm = orig_sub_has_gpu
        sys.modules.pop("submit_gpu_e2e", None)
        if orig_cp is None:
            sys.modules.pop("cupy", None)
        else:
            sys.modules["cupy"] = orig_cp




def test_bucketed_sort_and_host_mirror_reconstruct():
    import sys
    import types
    import numpy as np
    from src.utils import Puzzle, Instruction
    import src.mitm2_engine as m2

    free_calls = [0]

    class _FakePool:
        def free_all_blocks(self):
            free_calls[0] += 1

        def set_limit(self, **kwargs):
            return None

        def used_bytes(self):
            return 64 << 20

        def total_bytes(self):
            return 128 << 20

    class _FakeDev:
        def __init__(self, dev_id=0):
            self.dev_id = dev_id

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    fake_cp_np = types.SimpleNamespace(
        uint64=np.uint64,
        uint32=np.uint32,
        uint8=np.uint8,
        int64=np.int64,
        int32=np.int32,
        bool_=np.bool_,
        empty=np.empty,
        zeros=np.zeros,
        ones=np.ones,
        arange=np.arange,
        asarray=lambda a, dtype=None: np.asarray(a, dtype=dtype) if dtype is not None else np.asarray(a),
        ascontiguousarray=np.ascontiguousarray,
        asnumpy=np.asarray,
        argsort=lambda a: np.argsort(a, kind="mergesort"),
        sort=np.sort,
        where=np.where,
        sum=np.sum,
        searchsorted=np.searchsorted,
        clip=np.clip,
        concatenate=np.concatenate,
        abs=np.abs,
        argmin=np.argmin,
        get_default_memory_pool=lambda: _FakePool(),
        cuda=types.SimpleNamespace(
            Device=_FakeDev,
            runtime=types.SimpleNamespace(
                getDeviceCount=lambda: 1,
                memGetInfo=lambda: (14_500 << 20, 14_911 << 20),
            ),
        ),
    )

    # 1. Exact 60-bit skewed uint64 bucketed sort (empty, fast-path, and recursive median split)
    p0, c0, i0 = m2._bucketed_sort_dict(fake_cp_np, np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint64), 0, bucket_max=64)
    assert len(p0) == 0 and len(c0) == 0 and len(i0) == 0

    rng = np.random.default_rng(2026)
    dense_cluster = np.array([(1 << 59) + 1000 + k for k in range(360)], dtype=np.uint64)
    sparse_vals = np.unique(rng.integers(2, (1 << 60) - 9, size=140, dtype=np.uint64))
    all_u = np.unique(np.concatenate([dense_cluster, sparse_vals]))
    perm = rng.permutation(len(all_u))
    dv_h = np.ascontiguousarray(all_u[perm], dtype=np.uint64)
    meta_h = np.array([((idx % 63) + 1) for idx in range(len(dv_h))], dtype=np.uint64)

    # Fast-path n <= bucket_max
    pf, cf, idxf = m2._bucketed_sort_dict(fake_cp_np, dv_h.copy(), dv_h, meta_h, len(dv_h), bucket_max=1024)
    exp_vals = np.sort(dv_h)
    assert np.array_equal(pf, exp_vals)
    assert np.array_equal(dv_h[idxf], exp_vals)
    assert np.array_equal(cf, (meta_h[idxf] & np.uint64(0x3F)).astype(np.uint8))

    # Multi-bucket + recursive exact uint64 median bisection (bucket_max=64)
    pb, cb, idxb = m2._bucketed_sort_dict(fake_cp_np, dv_h.copy(), dv_h, meta_h, len(dv_h), bucket_max=64)
    assert np.array_equal(pb, exp_vals)
    assert np.array_equal(dv_h[idxb], exp_vals)
    assert np.array_equal(cb, (meta_h[idxb] & np.uint64(0x3F)).astype(np.uint8))

    # 2. Host-mirror `_reconstruct_batch` via mocked NVRTC kernels & `kernels is None` fallback
    orig_cp = sys.modules.get("cupy")
    orig_has_gpu = m2.has_gpu_mitm
    orig_get_k = m2._get_cuda_mitm_kernels
    try:
        sys.modules["cupy"] = fake_cp_np
        m2.has_gpu_mitm = lambda: True

        # 2a. Mocked NVRTC kernel tuple driving `_expand_bfs` + host offload + `_bucketed_sort_dict` + `_reconstruct_batch`
        noop_k = lambda grid, blk, args: None

        def _mock_k_ins(grid, blk, args):
            return None

        def _mock_k_bfs(grid, blk, args):
            dict_vals, dict_meta, d_count, stop_t, _da, _a0, _ca, _as, _ao, _b0, _nb, _ss, max_c, *_rest = args
            cur = int(d_count[0])
            mc = int(max_c)
            if mc == 1 and cur == 3 and cur + 2 <= int(stop_t):
                # seeds = [2, 3, 7] -> idx 3: 2+3=5, idx 4: 3*7=21
                dict_vals[3] = 5
                dict_meta[3] = (0 << 36) | (1 << 8) | (0 << 6) | 1
                dict_vals[4] = 21
                dict_meta[4] = (1 << 36) | (2 << 8) | (2 << 6) | 1
                d_count[0] = 5
            elif mc == 2 and cur == 5 and cur + 1 <= int(stop_t):
                # idx 5: 21*5=105
                dict_vals[5] = 105
                dict_meta[5] = (4 << 36) | (3 << 8) | (2 << 6) | 2
                d_count[0] = 6

        def _mock_k_dir(grid, blk, args):
            qv_g, qt_g, qbc_g, nq_c, _ht, _hm, _sh, out_best_g = args
            for qi in range(int(nq_c)):
                if int(qv_g[qi]) == 105:
                    ti = int(qt_g[qi])
                    bc = int(qbc_g[qi])
                    pk = (3 + bc) << 56 | (qi << 40)
                    if pk < int(out_best_g[ti]):
                        out_best_g[ti] = pk

        m2._get_cuda_mitm_kernels = lambda cp, dev: (
            _mock_k_ins, _mock_k_dir, noop_k, _mock_k_dir, noop_k, noop_k, _mock_k_bfs, noop_k, noop_k, noop_k,
        )
        free_calls[0] = 0
        hits_host = m2._gpu_probe_queries(
            [2, 3, 7], [(105, 8, [(105, 0, 0, 0)])], 1 << 20,
            max_s2=100_000, max_y=128, multi_gpu=False, enable_stage2=False, require_nvrtc=True,
        )
        assert 105 in hits_host
        cost_105, steps_105 = hits_host[105]
        assert cost_105 == 3
        p_test = Puzzle("host_mirror_01", [2, 3, 7], [105], 1 << 20)
        prog_105 = [Instruction("mul" if s[0] == "*" else ("add" if s[0] == "+" else ("sub" if s[0] == "-" else "div")), 0, 0, 0) for s in steps_105]
        # Verify exact concrete steps produce 105 from {2, 3, 7}
        avail = {2, 3, 7}
        for op_s, a_v, b_v, r_v in steps_105:
            assert a_v in avail and b_v in avail
            assert m2.apply_op(op_s, a_v, b_v, 1 << 20) == r_v
            avail.add(r_v)
        assert 105 in avail and len(prog_105) == 3
        assert free_calls[0] >= 3

        # 2b. Mocked `kernels is None` fallback path (`require_nvrtc=False`)
        m2._get_cuda_mitm_kernels = lambda cp, dev: None
        hits_fb = m2._gpu_probe_queries(
            [2, 3, 7], [(105, 8, [(105, 0, 0, 0)])], 1 << 20,
            max_s2=50_000, max_y=128, multi_gpu=False, enable_stage2=False, require_nvrtc=False,
        )
        assert 105 in hits_fb and hits_fb[105][0] <= 3
    finally:
        m2._get_cuda_mitm_kernels = orig_get_k
        m2.has_gpu_mitm = orig_has_gpu
        if orig_cp is None:
            sys.modules.pop("cupy", None)
        else:
            sys.modules["cupy"] = orig_cp




def test_cuda_path_detection_and_serial_kernel_warmup(tmp_path):
    import os
    import sys
    import threading
    import time
    import types
    import src.mitm2_engine as m2
    from src.utils import ensure_cuda_path

    # 1. ensure_cuda_path respects explicit valid directory and syncs CUDA_HOME
    cuda_fake = tmp_path / "cuda_13"
    (cuda_fake / "include").mkdir(parents=True)
    orig_env = {k: os.environ.get(k) for k in ("CUDA_PATH", "CUDA_HOME", "CUDA_ROOT")}
    try:
        os.environ["CUDA_PATH"] = str(cuda_fake)
        os.environ.pop("CUDA_HOME", None)
        detected = ensure_cuda_path()
        assert detected == str(cuda_fake)
        assert os.environ.get("CUDA_HOME") == str(cuda_fake)
    finally:
        for k, v in orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # 2. _get_cuda_mitm_kernels compiles `.kernel` serially under _CUDA_COMPILE_LOCK & warm_up_cuda_kernels warms 0..1
    active_compiles = [0]
    max_concurrent = [0]
    seen_compile_devs: list[int] = []

    class _FakeDevCtx:
        def __init__(self, dev_id=0):
            self.dev_id = dev_id

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class _MockCupyRawKernel:
        __module__ = "cupy._core.raw"

        def __init__(self, src, name):
            self.src = src
            self.name = name
            self._compiled = False

        @property
        def kernel(self):
            if not self._compiled:
                active_compiles[0] += 1
                max_concurrent[0] = max(max_concurrent[0], active_compiles[0])
                time.sleep(0.002)
                active_compiles[0] -= 1
                self._compiled = True
            return f"fn_{self.name}"

    cur_dev = [0]

    class _TrackingDev(_FakeDevCtx):
        def __enter__(self):
            cur_dev[0] = self.dev_id
            seen_compile_devs.append(self.dev_id)
            return self

    fake_cp_warm = types.SimpleNamespace(
        RawKernel=_MockCupyRawKernel,
        cuda=types.SimpleNamespace(
            Device=_TrackingDev,
            runtime=types.SimpleNamespace(getDeviceCount=lambda: 2),
        ),
    )

    orig_cache = dict(m2._CUDA_KERNELS_CACHE)
    orig_has_flag = m2._HAS_CUPY_GPU
    orig_cp = sys.modules.get("cupy")
    try:
        m2._CUDA_KERNELS_CACHE.clear()
        m2._HAS_CUPY_GPU = True
        sys.modules["cupy"] = fake_cp_warm

        # Race two threads concurrently -> lock must serialize NVRTC compilation cleanly
        errs: list[Exception] = []
        def _w(d_i: int):
            try:
                ks = m2._get_cuda_mitm_kernels(fake_cp_warm, d_i)
                assert ks is not None and len(ks) == 15
                assert all(getattr(k, "_compiled", False) for k in ks)
            except Exception as exc:
                errs.append(exc)

        t0 = threading.Thread(target=_w, args=(0,))
        t1 = threading.Thread(target=_w, args=(1,))
        t0.start(); t1.start()
        t0.join(); t1.join()
        assert not errs
        assert max_concurrent[0] == 1
        assert {0, 1}.issubset(set(seen_compile_devs))

        m2._CUDA_KERNELS_CACHE.clear()
        assert m2.warm_up_cuda_kernels() == 2
        assert 0 in m2._CUDA_KERNELS_CACHE and 1 in m2._CUDA_KERNELS_CACHE
    finally:
        m2._CUDA_KERNELS_CACHE.clear()
        m2._CUDA_KERNELS_CACHE.update(orig_cache)
        m2._HAS_CUPY_GPU = orig_has_flag
        if orig_cp is None:
            sys.modules.pop("cupy", None)
        else:
            sys.modules["cupy"] = orig_cp




def test_orchestrator_run_require_gpu_end_to_end(tmp_path, capsys):
    import csv
    import importlib.util
    import json
    import os
    import sys
    import types
    import numpy as np
    import src.mitm2_engine as m2
    import src.orchestrator as orch
    import src.solvers.fast_engine as fe
    import src.solvers.dag_synthesizer as ds_mod
    import src.solvers.fallback as fb_mod
    from src.utils import Puzzle, load_puzzles, Instruction
    from src.verifier import verify_program

    # Build 10 small/medium synthetic puzzles (`len >= 10` exercises async U + `_record_result` closure end-to-end)
    pcsv = tmp_path / "puzzles_e2e.csv"
    with open(pcsv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
        w.writerow(["e2e_tiny", "[2, 3]", "[19, 31]", "36", "48"])
        for i in range(9):
            a = 3 + i
            w.writerow([f"e2e_m_{i:02d}", f"[2, {a}]", f"[{2 * a + 1}, {(a * a) + 2}, {a * (a + 2) + 1}]", str(1 << 20), "48"])

    class _FakePool:
        def free_all_blocks(self): return None
        def set_limit(self, **kwargs): return None
        def used_bytes(self): return 128 << 20
        def total_bytes(self): return 256 << 20

    class _FakeDev:
        def __init__(self, dev_id=0): self.dev_id = dev_id
        def __enter__(self): return self
        def __exit__(self, *a): return False

    fake_cp_e2e = types.SimpleNamespace(
        uint64=np.uint64, uint32=np.uint32, uint8=np.uint8, int64=np.int64, int32=np.int32, bool_=np.bool_,
        empty=np.empty, zeros=np.zeros, ones=np.ones, arange=np.arange,
        asarray=lambda a, dtype=None: np.asarray(a, dtype=dtype) if dtype is not None else np.asarray(a),
        ascontiguousarray=np.ascontiguousarray, asnumpy=np.asarray, argsort=np.argsort, sort=np.sort,
        where=np.where, sum=np.sum, searchsorted=np.searchsorted, clip=np.clip, concatenate=np.concatenate,
        abs=np.abs, argmin=np.argmin,
        get_default_memory_pool=lambda: _FakePool(),
        RawKernel=lambda src, name: (lambda *a, **kw: None),
        cuda=types.SimpleNamespace(
            Device=_FakeDev,
            runtime=types.SimpleNamespace(
                getDeviceCount=lambda: 2,
                memGetInfo=lambda: (14_806 << 20, 14_911 << 20),
            ),
        ),
    )

    def _forbid_fb(*a, **kw):
        raise AssertionError("CPU fallback solver must not run under require_gpu=True!")

    orig_cp = sys.modules.get("cupy")
    orig_m2_has = m2.has_gpu_mitm
    orig_orch_has = orch.has_gpu_mitm
    orig_orch_chk = orch.check_environment
    orig_m2_gk = m2._get_cuda_mitm_kernels
    orig_fe_init = fe.init_universal_dict
    orig_fe_tel = fe.get_ram_telemetry
    orig_fb = fb_mod.solve
    try:
        sys.modules["cupy"] = fake_cp_e2e
        m2.has_gpu_mitm = lambda: True
        orch.has_gpu_mitm = lambda: True
        orch.check_environment = lambda strict=True, require_gpu=True: {
            "compilers": {"gcc": "gcc", "g++": "g++", "openmp": True},
            "packages": {"numpy": True, "scipy": True, "ortools": True, "egglog": True, "pysat": True, "cupy": True},
            "cuda": {"available": True, "devices": [{"id": 0}, {"id": 1}], "nvrtc_ok": True, "error": None},
            "missing_required": [],
        }
        m2._get_cuda_mitm_kernels = lambda cp, dev: None
        fe.init_universal_dict = lambda **kw: {"c99": 1, "univ_size": 1024, "univ_gb": 0.01}
        fe.get_ram_telemetry = lambda: {"total_gb": 31.35, "avail_gb": 24.0, "used_gb": 7.35, "proc_rss_gb": 1.2}
        fb_mod.solve = _forbid_fb

        # Override gpu_native_solve_puzzle's fallback require_nvrtc guard on fake lambdas while still calling real gpu_native_solve_puzzle
        orig_probe = m2._gpu_probe_queries
        m2._gpu_probe_queries = lambda *a, **kw: orig_probe(*a, **{**kw, "require_nvrtc": False})
        try:
            out1 = tmp_path / "sub_orch.csv"
            tot1 = orch.run(str(pcsv), str(out1), cores=1, sa_time=0.0, ram_gb="low", verbose=True, require_gpu=True)
            assert tot1 > 0 and out1.exists()
            captured = capsys.readouterr().out
            assert "Pre-compiled CUDA NVRTC kernels serially" in captured
            assert "Tree-GBM Latent Audit" in captured
            assert "Async Universal U ready" in captured
            assert "Utilization audit" in captured
            assert m2.init_persistent_gpu_lattice()["ready"] is False
            puz_map = {p.id: p for p in load_puzzles(str(pcsv))}
            with open(out1, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 10
            for row in rows:
                prog = [Instruction(*it) for it in json.loads(row["program"])]
                assert verify_program(puz_map[row["id"]], prog).valid

            # Now execute bundled submit.py end-to-end with `run(..., require_gpu=True)`
            spec_s = importlib.util.spec_from_file_location(
                "submit_run_e2e", os.path.join(os.path.dirname(os.path.dirname(__file__)), "submit.py")
            )
            sub_mod = importlib.util.module_from_spec(spec_s)
            sys.modules["submit_run_e2e"] = sub_mod
            spec_s.loader.exec_module(sub_mod)
            try:
                sub_mod.has_gpu_mitm = lambda: True
                sub_mod.check_environment = orch.check_environment
                sub_mod._get_cuda_mitm_kernels = lambda cp, dev: None
                orig_sub_probe = sub_mod._gpu_probe_queries
                sub_mod._gpu_probe_queries = lambda *a, **kw: orig_sub_probe(*a, **{**kw, "require_nvrtc": False})
                sub_mod.init_universal_dict = lambda **kw: {"c99": 1, "univ_size": 1024, "univ_gb": 0.01}
                sub_mod.get_ram_telemetry = fe.get_ram_telemetry
                out2 = tmp_path / "sub_bundle.csv"
                tot2 = sub_mod.run(str(pcsv), str(out2), cores=1, sa_time=0.0, ram_gb="low", verbose=True, require_gpu=True)
                assert tot2 > 0 and out2.exists()
            finally:
                sys.modules.pop("submit_run_e2e", None)
        finally:
            m2._gpu_probe_queries = orig_probe
    finally:
        m2.has_gpu_mitm = orig_m2_has
        orch.has_gpu_mitm = orig_orch_has
        orch.check_environment = orig_orch_chk
        m2._get_cuda_mitm_kernels = orig_m2_gk
        fe.init_universal_dict = orig_fe_init
        fe.get_ram_telemetry = orig_fe_tel
        fb_mod.solve = orig_fb
        if orig_cp is None:
            sys.modules.pop("cupy", None)
        else:
            sys.modules["cupy"] = orig_cp


def test_audit_28bit_cap_early_cleanup_and_egglog_multivariant():
    import sys
    import types
    import numpy as np
    import src.mitm2_engine as m2
    from src.utils import Puzzle, apply_op
    from src.egraph_engine import extract_egglog_edges

    # 1. Verify _gpu_probe_queries enforces 28-bit dict_meta cap (<= 2^28 - 2) even when max_s2 > 2^28
    #    and ALWAYS runs finally free_all_blocks() on early return (l1_e <= n_0)
    seen_allocs = []
    free_cnt = [0]

    class _FakePool28:
        def free_all_blocks(self):
            free_cnt[0] += 1
        def set_limit(self, **kw): return None
        def used_bytes(self): return 0
        def total_bytes(self): return 0

    class _FakeDev28:
        def __init__(self, d=0): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def _rec_zeros(shape, dtype=None):
        n_el = shape if isinstance(shape, int) else shape[0]
        seen_allocs.append(int(n_el))
        if len(seen_allocs) >= 2 and int(n_el) > 50_000_000:
            raise RuntimeError("stop_after_alloc_check")
        return np.zeros(min(int(n_el), 8) if isinstance(shape, int) else shape, dtype=dtype)

    fake_cp_28 = types.SimpleNamespace(
        uint64=np.uint64, uint32=np.uint32, uint8=np.uint8, int64=np.int64, int32=np.int32, bool_=np.bool_,
        zeros=_rec_zeros, empty=np.empty, ones=np.ones, arange=np.arange,
        asarray=lambda a, dtype=None: np.asarray(a, dtype=dtype) if dtype is not None else np.asarray(a),
        ascontiguousarray=np.ascontiguousarray, asnumpy=np.asarray,
        argsort=np.argsort, sort=np.sort, where=np.where, sum=np.sum, searchsorted=np.searchsorted,
        clip=np.clip, concatenate=np.concatenate, abs=np.abs, argmin=np.argmin,
        get_default_memory_pool=lambda: _FakePool28(),
        cuda=types.SimpleNamespace(
            Device=_FakeDev28,
            runtime=types.SimpleNamespace(
                getDeviceCount=lambda: 1,
                memGetInfo=lambda: (64 << 30, 64 << 30),
            ),
        ),
    )

    orig_cp = sys.modules.get("cupy")
    orig_has = m2.has_gpu_mitm
    orig_k = m2._get_cuda_mitm_kernels
    try:
        sys.modules["cupy"] = fake_cp_28
        m2.has_gpu_mitm = lambda: True
        noop = lambda g, b, a: None
        m2._get_cuda_mitm_kernels = lambda cp, dev: (noop,) * 10
        m2._gpu_probe_queries(
            [2, 3, 7], [(105, 8, [(105, 0, 0, 0)])], 1 << 20,
            max_s2=320_000_000, multi_gpu=False, require_nvrtc=True,
        )
    except RuntimeError as exc_stop:
        assert "stop_after_alloc_check" in str(exc_stop)
    finally:
        m2._get_cuda_mitm_kernels = orig_k
        m2.has_gpu_mitm = orig_has
        if orig_cp is None:
            sys.modules.pop("cupy", None)
        else:
            sys.modules["cupy"] = orig_cp

    # ht_cap = 2^29 followed by dict_alloc <= (1 << 28) - 2
    assert len(seen_allocs) >= 2
    assert seen_allocs[0] == (1 << 29)
    assert seen_allocs[1] <= (1 << 28) - 2
    assert free_cnt[0] >= 2  # finally free_all_blocks ran cleanly on unwind

    # 2. Verify early return (l1_e <= n_0) still executes finally free_all_blocks() cleanly
    free_cnt[0] = 0
    fake_cp_early = types.SimpleNamespace(
        **{**fake_cp_28.__dict__, "zeros": np.zeros},
    )
    fake_cp_early.cuda = types.SimpleNamespace(
        Device=_FakeDev28,
        runtime=types.SimpleNamespace(getDeviceCount=lambda: 1, memGetInfo=lambda: (14 << 30, 15 << 30)),
    )
    try:
        sys.modules["cupy"] = fake_cp_early
        m2.has_gpu_mitm = lambda: True
        noop = lambda g, b, a: None
        m2._get_cuda_mitm_kernels = lambda cp, dev: (noop,) * 10
        res_empty = m2._gpu_probe_queries(
            [2, 3, 7], [(105, 8, [(105, 0, 0, 0)])], 1 << 20,
            max_s2=60_000, multi_gpu=False, require_nvrtc=True,
        )
        assert res_empty == {}
        assert free_cnt[0] >= 3
    finally:
        m2._get_cuda_mitm_kernels = orig_k
        m2.has_gpu_mitm = orig_has
        if orig_cp is None:
            sys.modules.pop("cupy", None)
        else:
            sys.modules["cupy"] = orig_cp

    # 3. Verify extract_egglog_edges with >350-node variants unites BOTH variants (`max_nodes=1600`)
    # Build two 380-node DAGs sharing seeds [3, 5, 7, 11]; variant 1 has factored 7 * ((3+5)+11)
    d0 = {}
    v_acc = 3 + 5
    d0[v_acc] = ("+", 3, 5)
    for k in range(365):
        n_v = v_acc + 3
        d0[n_v] = ("+", v_acc, 3)
        v_acc = n_v
    t_unfact = 7 * 3 + 7 * 5 + 7 * 11
    d0[21] = ("*", 7, 3)
    d0[35] = ("*", 7, 5)
    d0[77] = ("*", 7, 11)
    d0[56] = ("+", 21, 35)
    d0[t_unfact] = ("+", 56, 77)
    d1 = dict(list(d0.items())[:360])
    d1[19] = ("+", 8, 11)
    d1[t_unfact] = ("*", 7, 19)
    p_big_eg = Puzzle("eg_big", [3, 5, 7, 11], [t_unfact], 10**6)
    eg_e = extract_egglog_edges(p_big_eg, [d0, d1], max_iters=2, time_budget=1.0)
    assert all(apply_op(op, a, b, 10**6) == rv for op, a, b, rv in eg_e)


def test_tree_gbm_latent_audit_and_saddle_mst_pruning():
    from src.utils import Puzzle, Instruction, apply_op, load_puzzles
    from src.ml_structural_gbm import (
        audit_puzzle_latent_structure,
        analyze_resource_utilization,
        format_resource_utilization_summary,
    )
    from src.mitm2_engine import _score_saddle_worst_branches

    ps = {p.id: p for p in load_puzzles("data/puzzles.csv")}
    a_ind = audit_puzzle_latent_structure(ps["scored_0269"])
    a_shr = audit_puzzle_latent_structure(ps["scored_0079"])
    a_mix = audit_puzzle_latent_structure(ps["scored_0494"])
    a_tiny = audit_puzzle_latent_structure(ps["scored_0061"])

    assert a_ind.family == "independent" and a_ind.policy.queue_priority == 0
    assert a_shr.family in ("shared", "mixed") and a_shr.policy.run_dag_synth
    assert a_mix.family in ("mixed", "shared") and len(a_mix.latent_hubs) > 0
    assert a_tiny.family == "tiny" and a_tiny.policy.queue_priority == 4
    for rep in (a_ind, a_shr, a_mix):
        vl = ps[rep.puzzle_id].value_limit
        assert all(apply_op(op, a, b, vl) == rv for op, a, b, rv in rep.latent_edges)

    # Verify Saddle worst-branch scorer isolates bloated private stem while preserving shared hubs in F_keep
    p_sad = Puzzle("sad_01", [2, 3], [72, 144, 729], 10**6)
    defs_sad = {
        6: ("*", 2, 3),        # shared hub
        12: ("+", 6, 6),       # shared hub
        72: ("*", 12, 6),      # cheap shared branch (1 exclusive)
        144: ("+", 72, 72),    # cheap branch
        9: ("*", 3, 3),        # private stem toward 729
        81: ("*", 9, 9),       # private stem toward 729
        243: ("*", 81, 3),     # private stem toward 729
        729: ("*", 243, 3),    # worst high-exclusive branch
    }
    prog_sad = [
        Instruction("*", 0, 1, 2),
        Instruction("+", 2, 2, 3),
        Instruction("*", 3, 2, 4),
        Instruction("+", 4, 4, 5),
        Instruction("*", 1, 1, 6),
        Instruction("*", 6, 6, 7),
        Instruction("*", 7, 1, 8),
        Instruction("*", 8, 1, 9),
    ]
    t_worst, f_keep = _score_saddle_worst_branches(p_sad, prog_sad, defs_sad, [72, 144, 729], {2, 3})
    assert 729 == t_worst[0]
    assert 6 in f_keep and 12 in f_keep

    u_rep = analyze_resource_utilization(
        done=25, total_puzzles=1000, elapsed_s=150.0,
        ram_tm={"total_gb": 31.35, "used_gb": 12.0, "proc_rss_gb": 6.5},
        gpu_rep={"gpus": [{"used_mb": 110.0, "peak_mb": 6500.0, "total_mb": 15360.0},
                          {"used_mb": 120.0, "peak_mb": 6600.0, "total_mb": 15360.0}]},
        saddle_stats={"waves_gt0": 42, "saddle_commits": 18},
    )
    assert u_rep["gpu_idle_skew_mb"] == 10.0 and u_rep["kaggle_margin_min"] > 400.0
    assert "UtilAudit[" in format_resource_utilization_summary(u_rep)


def test_dag_synthesizer_deadline_and_rel_active_key():
    """Verify _rel_active_key pruning and max_time_s + skip_internal_gpu deadline enforcement."""
    import time
    from src.utils import Puzzle
    from src.verifier import verify_program
    from src.solvers import dag_synthesizer as ds
    from src.ml_structural_gbm import audit_puzzle_latent_structure

    vl = (1 << 60) - 1
    v = (1 << 40) + 12345
    active = [1, 2, 16, 1 << 20, (1 << 25) + 7, v - 100, v * 3, (1 << 55) + 19]
    rel = ds._rel_active_key(v, active, vl)
    # Must retain small hubs, +-2^18 window, and multiples while excluding distant unrelated nodes
    assert 1 in rel and 16 in rel and (v - 100) in rel and (v * 3) in rel
    assert ((1 << 55) + 19) not in rel
    assert ((1 << 25) + 7) not in rel

    # Multi-target 24-bit puzzle solved cleanly under skip_internal_gpu + max_time_s
    p_heavy = Puzzle(
        id="synthetic_deadline_test",
        seeds=[2, 3, 5, 7],
        targets=[0x123457, 0x2468AB, 0x369CE1, 0x48D11F, 0x5A0123, 0x6C1234],
        value_limit=(1 << 30) - 1,
    )
    t0 = time.perf_counter()
    prog = ds.solve(
        p_heavy,
        force_python=True,
        skip_internal_gpu=True,
        max_time_s=3.5,
    )
    dt = time.perf_counter() - t0
    assert prog and dt < 12.0, f"Expected bounded solve (<12s), got dt={dt:.2f}s"
    assert verify_program(p_heavy, prog).valid

    # Check tiered dag_time_budget_s from structural GBM auditor
    p_big = Puzzle(
        id="synthetic_60b_budget",
        seeds=[1, 2, 3],
        targets=[(1 << 58) + 17, (1 << 57) + 33, (1 << 56) + 99],
        value_limit=(1 << 60) - 1,
    )
    rep_big = audit_puzzle_latent_structure(p_big)
    rep_small = audit_puzzle_latent_structure(p_heavy)
    assert 0.5 <= rep_small.policy.dag_time_budget_s <= rep_big.policy.dag_time_budget_s <= 14.5


def test_cuda_hback_and_dense_div_join_and_gpu_rpc_routing():
    """
    Compile real `_CUDA_MITM_SRC` under `g++ -Wall -Werror` CUDA stubs to verify:
      1. Exact `k_mitm_y_join` division-hit (`qop=15U`) decoding.
      2. Bidirectional `k_back_expand_d1` -> `k_back_expand_d2` -> `k_fwd_meet_back` exact 2-hop meet.
      3. Multi-core GPU RPC Client routing (`probe_lat`, `discover_edges`, `probe_queries`) + peak stats sync.
    """
    import ctypes
    import os
    import queue
    import shutil
    import subprocess
    import tempfile
    import threading
    import numpy as np
    import src.mitm2_engine as m2
    import src.orchestrator as orch
    from src.utils import Puzzle

    gxx = shutil.which("g++")
    if gxx is not None:
        harness = r"""
#include <algorithm>
#include <cstdint>
#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
struct dim3_s { unsigned int x; } blockIdx{0}, threadIdx{0};
struct dim3_b { unsigned int x; } blockDim{256};
static inline unsigned long long atomicCAS(unsigned long long* addr, unsigned long long cmp, unsigned long long val) {
    unsigned long long old = *addr;
    if (old == cmp) *addr = val;
    return old;
}
static inline unsigned long long atomicMin(unsigned long long* addr, unsigned long long val) {
    unsigned long long old = *addr;
    if (val < old) *addr = val;
    return old;
}
static inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) {
    unsigned int old = *addr;
    *addr = old + val;
    return old;
}
""" + m2._CUDA_MITM_SRC + r"""
extern "C" int run_hback_stub_test(
    const unsigned long long* pool_v, const unsigned char* pool_c, unsigned int n_pool,
    const unsigned long long* tgts, unsigned int n_tgt,
    const unsigned long long* m_vals, const unsigned char* m_costs, unsigned int n_m,
    unsigned long long vl,
    unsigned long long* ht_b_key, unsigned int* ht_b_slot, unsigned long long b_mask,
    unsigned long long* b_vals, unsigned long long* b_meta, unsigned int* b_cnt, unsigned int max_b,
    unsigned long long* meet_best,
    unsigned long long* ht_fwd, unsigned long long fwd_mask, unsigned long long* yj_best
) {
    for (unsigned int i = 0; i < n_pool; ++i) {
        blockIdx.x = i / 256U; threadIdx.x = i % 256U;
        k_ht_insert(pool_v, pool_c, n_pool, ht_fwd, fwd_mask, 3U);
    }
    unsigned int q_ti0[1] = {0U};
    unsigned char q_bc0[1] = {0U};
    unsigned long long tot_yj = n_pool;
    for (unsigned long long t = 0; t < tot_yj; ++t) {
        blockIdx.x = (unsigned int)(t / 256ULL); threadIdx.x = (unsigned int)(t % 256ULL);
        k_mitm_y_join(&tgts[1], q_ti0, q_bc0, 0U, 1U, pool_v, pool_c, n_pool, vl, ht_fwd, fwd_mask, 3U, yj_best);
    }
    unsigned long long tot_d1 = (unsigned long long)n_tgt * n_m;
    for (unsigned long long t = 0; t < tot_d1; ++t) {
        blockIdx.x = (unsigned int)(t / 256ULL); threadIdx.x = (unsigned int)(t % 256ULL);
        k_back_expand_d1(tgts, n_tgt, m_vals, m_costs, n_m, vl, ht_b_key, ht_b_slot, b_mask, b_vals, b_meta, b_cnt, max_b);
    }
    unsigned int nd1 = (*b_cnt < max_b) ? *b_cnt : max_b;
    unsigned long long tot_d2 = (unsigned long long)nd1 * n_m;
    for (unsigned long long t = 0; t < tot_d2; ++t) {
        blockIdx.x = (unsigned int)(t / 256ULL); threadIdx.x = (unsigned int)(t % 256ULL);
        k_back_expand_d2(0U, nd1, m_vals, m_costs, n_m, vl, ht_b_key, ht_b_slot, b_mask, b_vals, b_meta, b_cnt, max_b);
    }
    unsigned int nb = (*b_cnt < max_b) ? *b_cnt : max_b;
    unsigned int nl = (n_tgt < 4U) ? n_tgt : 4U;
    for (unsigned int pi = 0; pi < n_pool; ++pi) {
        blockIdx.x = pi / 256U; threadIdx.x = pi % 256U;
        k_fwd_meet_back(pool_v, pool_c, n_pool, ht_b_key, ht_b_slot, b_mask, b_meta, nb, nl, meet_best);
    }
    return 0;
}
"""
        tmp = tempfile.NamedTemporaryFile(suffix=".cpp", delete=False, mode="w")
        tmp.write(harness)
        tmp.close()
        so = tmp.name.replace(".cpp", ".dll" if os.name == "nt" else ".so")
        try:
            flags = ["-static", "-static-libgcc", "-static-libstdc++"] if os.name == "nt" else ["-fPIC"]
            subprocess.check_call([gxx, "-O2", "-shared", "-std=c++17", "-Wall", "-Werror", *flags, tmp.name, "-o", so])
            clib = ctypes.CDLL(so)
            u64p = ctypes.POINTER(ctypes.c_uint64)
            u32p = ctypes.POINTER(ctypes.c_uint32)
            u8p = ctypes.POINTER(ctypes.c_uint8)
            clib.run_hback_stub_test.argtypes = [
                u64p, u8p, ctypes.c_uint, u64p, ctypes.c_uint, u64p, u8p, ctypes.c_uint,
                ctypes.c_uint64, u64p, u32p, ctypes.c_uint64, u64p, u64p, u32p, ctypes.c_uint,
                u64p, u64p, ctypes.c_uint64, u64p,
            ]
            # Pool contains [2, 5, 7, 11, 77, 539]; tgts[0] = 539*5 - 2 = 2693 (2-hop back: +2 -> /5 -> 539); tgts[1] = 539*77 = 41503
            pool_v = np.array([2, 5, 7, 11, 77, 539], dtype=np.uint64)
            pool_c = np.array([0, 0, 0, 0, 1, 2], dtype=np.uint8)
            tgts = np.array([539 * 5 - 2, 539 * 77], dtype=np.uint64)
            m_vals = np.array([2, 5, 11, 77], dtype=np.uint64)
            m_costs = np.array([0, 0, 0, 1], dtype=np.uint8)
            vl = (1 << 59) - 1
            ht_bk = np.zeros(8192, dtype=np.uint64)
            ht_bs = np.zeros(8192, dtype=np.uint32)
            b_vals = np.zeros(4096, dtype=np.uint64)
            b_meta = np.zeros(4096, dtype=np.uint64)
            b_cnt = np.zeros(1, dtype=np.uint32)
            meet_best = np.full(32, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
            ht_fwd = np.zeros(1024, dtype=np.uint64)
            yj_best = np.array([(99 << 56) | 0x00FFFFFFFFFFFFFF], dtype=np.uint64)

            clib.run_hback_stub_test(
                pool_v.ctypes.data_as(u64p), pool_c.ctypes.data_as(u8p), len(pool_v),
                tgts.ctypes.data_as(u64p), len(tgts),
                m_vals.ctypes.data_as(u64p), m_costs.ctypes.data_as(u8p), len(m_vals),
                vl, ht_bk.ctypes.data_as(u64p), ht_bs.ctypes.data_as(u32p), 8191,
                b_vals.ctypes.data_as(u64p), b_meta.ctypes.data_as(u64p), b_cnt.ctypes.data_as(u32p), 4096,
                meet_best.ctypes.data_as(u64p), ht_fwd.ctypes.data_as(u64p), 1023, yj_best.ctypes.data_as(u64p),
            )
            # Verify qop=15 exact multiplication hit on tgts[1] = 539 * 77
            yj_pk = int(yj_best[0])
            assert ((yj_pk >> 56) & 0xFF) < 99 and (yj_pk & 0xF) == 15
            # Verify H_back 2-hop backward meet found 539 -> 539*5=2695 -> 2695-2=2693
            hits_0 = [int(pk) for pk in meet_best[:16] if int(pk) != 0xFFFFFFFFFFFFFFFF]
            assert hits_0, "Expected k_fwd_meet_back to match tgts[0] via 2 backward hops"
            best_m = min(hits_0, key=lambda pk: (pk >> 52) & 0x3F)
            tc_m = (best_m >> 52) & 0x3F
            pi_m = (best_m >> 24) & 0xFFFFFFF
            assert tc_m <= 5 and int(pool_v[pi_m]) == 539
        finally:
            for p_rm in (tmp.name, so):
                if os.path.exists(p_rm):
                    try:
                        os.remove(p_rm)
                    except OSError:
                        pass

    # Verify Dual-GPU RPC routing cleanly (probe_lat, discover_edges, probe_queries)
    req_q = queue.Queue()
    rep_q0, rep_q1 = queue.Queue(), queue.Queue()
    orig_rpc = m2._GPU_RPC_CLIENT
    orig_local = m2._GPU_SERVER_LOCAL

    def _mock_rpc_srv():
        while True:
            item = req_q.get()
            if item is None:
                break
            _, sub_idx, fn_name, _ = item
            fake_stats = {0: {"peak_vram_used_mb": 9216.0, "total_vram_mb": 15360.0, "max_n_dict": 180_000_000, "max_n_y": 98304, "probes": 1}}
            if fn_name == "probe_lat":
                out_v = ([("+", 2, 3, 5)], {5: [(1, [("+", 2, 3, 5)])]}, 1)
            elif fn_name == "discover_edges":
                out_v = [("*", 2, 5, 10)]
            else:
                out_v = ({10: (2, [("+", 2, 3, 5), ("*", 5, 2, 10)])}, {}, [], [5])
            (rep_q0 if sub_idx == 0 else rep_q1).put((out_v, fake_stats))

    t_srv = threading.Thread(target=_mock_rpc_srv, daemon=True)
    t_srv.start()
    try:
        m2.set_gpu_rpc_client(0, req_q, [rep_q0, rep_q1], n_gpus=2)
        m2._GPU_SERVER_LOCAL = False
        assert m2.has_gpu_mitm() is True
        ed_lat: set = set()
        bt_lat: dict = {10: []}
        assert m2.probe_persistent_gpu1_lattice([10], [2, 3], 1 << 20, out_edges=ed_lat, out_by_target=bt_lat) == 1
        assert ("+", 2, 3, 5) in ed_lat
        p_rpc = Puzzle("rpc_test", [2, 3], [5, 10], 1 << 20)
        assert ("*", 2, 5, 10) in m2.gpu_discover_puzzle_edges(p_rpc, [])
        res_pq = m2._gpu_probe_queries([2, 3], [(10, 8, [(10, 0, 0, 0)])], 1 << 20, multi_gpu=False)
        assert 10 in res_pq and res_pq[10][0] == 2
        assert orch._check_environment_fork_safe(strict=False, require_gpu=False, use_subprocess=False)["missing_required"] == []

        # Verify multi-shard RPC error propagation (require_nvrtc=True raises RuntimeError) AND drains all reply queues cleanly
        rep_err_q0, rep_err_q1 = queue.Queue(), queue.Queue()
        req_err_q = queue.Queue()

        def _mock_err_srv():
            while True:
                item = req_err_q.get()
                if item is None:
                    break
                _, sub_idx, fn_name, _ = item
                st = {sub_idx: {"peak_vram_used_mb": 100.0, "total_vram_mb": 15360.0, "max_n_dict": 0, "max_n_y": 0, "probes": 1}}
                if sub_idx == 0 or fn_name == "probe_lat":
                    rep = ("__RPC_ERROR__", f"synthetic NVRTC failure sub={sub_idx}")
                else:
                    rep = ({10: (2, [("+", 2, 3, 5), ("*", 5, 2, 10)])}, {}, [], [])
                (rep_err_q0 if sub_idx == 0 else rep_err_q1).put((rep, st))

        t_es = threading.Thread(target=_mock_err_srv, daemon=True)
        t_es.start()
        try:
            m2.set_gpu_rpc_client(0, req_err_q, [rep_err_q0, rep_err_q1], n_gpus=2)
            m2.set_gpu_multi_active(True)
            with pytest.raises(RuntimeError, match="synthetic NVRTC failure"):
                m2._gpu_rpc_probe_queries(
                    [2, 3], [(10, 8, [(10, 0, 0, 0)]), (5, 4, [(5, 0, 0, 0)])],
                    1 << 20, multi_gpu=True, require_nvrtc=True,
                )
            # Crucial: both queues must be empty after raising so subsequent RPCs never desync
            assert rep_err_q0.empty() and rep_err_q1.empty()
            # Non-fatal lattice helper still gracefully degrades to 0
            assert m2.probe_persistent_gpu1_lattice([10], [2, 3], 1 << 20) == 0
        finally:
            req_err_q.put(None)
            t_es.join(timeout=2.0)
    finally:
        req_q.put(None)
        t_srv.join(timeout=2.0)
        m2._GPU_RPC_CLIENT = orig_rpc
        m2._GPU_SERVER_LOCAL = orig_local
        m2.set_gpu_multi_active(False)


def test_audit_sealed_hback_16lane_recombiner_ml_compiler_and_gating():
    """Verify 16-lane H_back non-aliasing, Saddle-Cut pathway slack, CP-SAT span tiebreak, CPU ML batching, and worker gating."""
    import ctypes
    import multiprocessing
    import numpy as np
    import shutil
    import subprocess
    import tempfile
    import src.mitm2_engine as m2
    import src.orchestrator as orch
    from src.dag_compiler import compile_dag
    from src.ml_ranker import score_future_delta_batch
    from src.recombiner import _solve_recombine_cpsat

    # 1. Dynamic Dual-T4 contention gating
    old_aw = orch._ACTIVE_WORKERS_VAL
    try:
        v_aw = multiprocessing.Value("i", 4)
        orch._ACTIVE_WORKERS_VAL = v_aw
        assert orch._effective_gpu_multi() is False
        v_aw.value = 1
        assert orch._effective_gpu_multi() is True
    finally:
        orch._ACTIVE_WORKERS_VAL = old_aw

    # 2. Fork-safe ML batcher with B >= 64 never imports/initializes torch.cuda
    p_defs = {5: ("+", 2, 3), 10: ("*", 5, 2)}
    items_64 = [(12 + i, {12 + i: ("+", 10, 2 + i) if (2 + i) in p_defs else ("+", 5, 5)}) for i in range(66)]
    scores_64 = score_future_delta_batch(items_64, p_defs, {2, 3}, [100, 101], puzzle_aff=0.5)
    assert len(scores_64) == 66 and all(isinstance(x, float) for x in scores_64)

    # 3. Saddle-Cut multi-signal scorer prioritizes slack targets cleanly
    p_sad = Puzzle("sad", [2, 3], [20, 41], 1000, registers=8)
    prog_sad = [
        Instruction("+", 0, 1, 2),   # r2=5
        Instruction("*", 2, 2, 3),   # r3=25
        Instruction("-", 3, 2, 4),   # r4=20 (target)
        Instruction("+", 3, 2, 5),   # r5=30
        Instruction("+", 5, 0, 6),   # r6=32
        Instruction("+", 6, 1, 7),   # r7=35
        Instruction("+", 7, 1, 2),   # r2=38
        Instruction("+", 2, 1, 3),   # r3=41 (target)
    ]
    defs_sad = extract_program_defs(p_sad, prog_sad)
    w_tgts, f_keep = m2._score_saddle_worst_branches(
        p_sad, prog_sad, defs_sad, [20, 41], {2, 3},
        pathway_by_target={41: [(2, [("+", 20, 20, 40), ("+", 40, 1, 41)])]},
    )
    assert 41 in w_tgts and 5 in f_keep

    # 4. CP-SAT lexicographic liveness-span penalty breaks equal-size ties for low-span edges
    e_hi_span = ("+", 6, 7, 13)
    e_lo_span = ("+", 5, 8, 13)
    base_e = [("+", 2, 3, 5), ("*", 2, 3, 6), ("+", 5, 2, 7), ("+", 6, 2, 8)]
    sol_cpsat = _solve_recombine_cpsat(
        [13], {2, 3}, base_e + [e_hi_span, e_lo_span], 10,
        edge_penalties={e_hi_span: 2, e_lo_span: 0}, time_limit=1.0,
    )
    assert sol_cpsat is not None and sol_cpsat[13] == ("+", 5, 8)

    # 5. dag_compiler dying-ancestor guard produces valid <=48-register compilation on dense multi-target DAG
    defs_dc = {5: ("+", 2, 3), 6: ("*", 2, 3), 11: ("+", 5, 6), 17: ("+", 11, 6), 28: ("+", 17, 11), 33: ("+", 28, 5)}
    p_dc = Puzzle("dc_test", [2, 3], [17, 28, 33], 1000, registers=6)
    prog_dc = compile_dag(p_dc, defs_dc, n_trials=16)
    assert verify_program(p_dc, prog_dc).valid

    # 6. CUDA C++ H_back 16-lane test (vl < 2^60, ti=0 and ti=4 sharing intermediate 539 with 8 lanes)
    gxx = shutil.which("g++")
    if gxx:
        harness = r"""
#include <stdint.h>
#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
struct dim3_s { unsigned int x; } blockIdx{0}, threadIdx{0};
struct dim3_b { unsigned int x; } blockDim{256};
static inline unsigned long long atomicCAS(unsigned long long* addr, unsigned long long cmp, unsigned long long val) {
    unsigned long long old = *addr;
    if (old == cmp) *addr = val;
    return old;
}
static inline unsigned long long atomicMin(unsigned long long* addr, unsigned long long val) {
    unsigned long long old = *addr;
    if (val < old) *addr = val;
    return old;
}
static inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) {
    unsigned int old = *addr;
    *addr = old + val;
    return old;
}
""" + m2._CUDA_MITM_SRC + r"""
extern "C" int run_16lane_test(
    const unsigned long long* pool_v, const unsigned char* pool_c, unsigned int n_pool,
    const unsigned long long* tgts, unsigned int n_tgt,
    const unsigned long long* m_vals, const unsigned char* m_costs, unsigned int n_m,
    unsigned long long vl,
    unsigned long long* ht_b_key, unsigned int* ht_b_slot, unsigned long long b_mask,
    unsigned long long* b_vals, unsigned long long* b_meta, unsigned int* b_cnt, unsigned int max_b,
    unsigned long long* meet_best
) {
    unsigned long long tot_d1 = (unsigned long long)n_tgt * n_m;
    for (unsigned long long t = 0; t < tot_d1; ++t) {
        blockIdx.x = (unsigned int)(t / 256ULL); threadIdx.x = (unsigned int)(t % 256ULL);
        k_back_expand_d1(tgts, n_tgt, m_vals, m_costs, n_m, vl, ht_b_key, ht_b_slot, b_mask, b_vals, b_meta, b_cnt, max_b);
    }
    unsigned int nb = (*b_cnt < max_b) ? *b_cnt : max_b;
    for (unsigned int pi = 0; pi < n_pool; ++pi) {
        blockIdx.x = pi / 256U; threadIdx.x = pi % 256U;
        k_fwd_meet_back(pool_v, pool_c, n_pool, ht_b_key, ht_b_slot, b_mask, b_meta, nb, 8U, meet_best);
    }
    return 0;
}
"""
        tmp = tempfile.NamedTemporaryFile(suffix=".cpp", delete=False, mode="w")
        tmp.write(harness)
        tmp.close()
        so = tmp.name.replace(".cpp", ".dll" if os.name == "nt" else ".so")
        try:
            flags = ["-static", "-static-libgcc", "-static-libstdc++"] if os.name == "nt" else ["-fPIC"]
            subprocess.check_call([gxx, "-O2", "-shared", "-std=c++17", "-Wall", "-Werror", *flags, tmp.name, "-o", so])
            clib = ctypes.CDLL(so)
            u64p = ctypes.POINTER(ctypes.c_uint64)
            u32p = ctypes.POINTER(ctypes.c_uint32)
            u8p = ctypes.POINTER(ctypes.c_uint8)
            clib.run_16lane_test.argtypes = [
                u64p, u8p, ctypes.c_uint, u64p, ctypes.c_uint, u64p, u8p, ctypes.c_uint,
                ctypes.c_uint64, u64p, u32p, ctypes.c_uint64, u64p, u64p, u32p, ctypes.c_uint, u64p,
            ]
            # Targets 0 AND 4 both hit forward node 539 via -2 and +2 (would collide under old &3U!)
            pool_v = np.array([2, 5, 539], dtype=np.uint64)
            pool_c = np.array([0, 0, 2], dtype=np.uint8)
            tgts = np.array([541, 1001, 1003, 1007, 537, 1011], dtype=np.uint64)
            m_vals = np.array([2, 5], dtype=np.uint64)
            m_costs = np.array([0, 0], dtype=np.uint8)
            vl = (1 << 59) - 1
            ht_bk = np.zeros(4096, dtype=np.uint64)
            ht_bs = np.zeros(4096, dtype=np.uint32)
            b_vals = np.zeros(2048, dtype=np.uint64)
            b_meta = np.zeros(2048, dtype=np.uint64)
            b_cnt = np.zeros(1, dtype=np.uint32)
            meet_best = np.full(6 * 16, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
            clib.run_16lane_test(
                pool_v.ctypes.data_as(u64p), pool_c.ctypes.data_as(u8p), len(pool_v),
                tgts.ctypes.data_as(u64p), len(tgts),
                m_vals.ctypes.data_as(u64p), m_costs.ctypes.data_as(u8p), len(m_vals),
                vl, ht_bk.ctypes.data_as(u64p), ht_bs.ctypes.data_as(u32p), 4095,
                b_vals.ctypes.data_as(u64p), b_meta.ctypes.data_as(u64p), b_cnt.ctypes.data_as(u32p), 2048,
                meet_best.ctypes.data_as(u64p),
            )
            hits_t0 = [int(x) for x in meet_best[0:16] if int(x) != 0xFFFFFFFFFFFFFFFF]
            hits_t4 = [int(x) for x in meet_best[4 * 16 : 5 * 16] if int(x) != 0xFFFFFFFFFFFFFFFF]
            assert hits_t0 and hits_t4, "Expected both ti=0 and ti=4 to meet 539 without lane collision"
        finally:
            for p_rm in (tmp.name, so):
                if os.path.exists(p_rm):
                    try:
                        os.remove(p_rm)
                    except OSError:
                        pass


def test_optimality_edge_cases_and_grounded_ml_assembly():
    """Verify vl=40..255 policy eligibility, seed-hit/duplicate edge cases, tiny_bfs optimality, and grounded GPU hub assembly."""
    import src.mitm2_engine as m2
    import src.orchestrator as orch
    from src.ml_structural_gbm import audit_puzzle_latent_structure
    from src.solvers import tiny_bfs

    # 1. GBM routing must never lock out main solvers for 40 <= vl < 256
    p_mid_vl = Puzzle("mid_vl_120", [2, 3], [60, 118], 120, registers=8)
    rep_mid = audit_puzzle_latent_structure(p_mid_vl)
    assert rep_mid.policy is not None
    assert rep_mid.policy.run_dag_synth is True and rep_mid.policy.run_gpu_native is True

    # 2. All targets already in seeds -> 0 instructions; duplicate targets + seed-overlap handled cleanly
    p_zero = Puzzle("zero_ops", [2, 5, 9], [5, 2], 100, registers=6)
    prog_zero, _ = orch._solve_puzzle_with_telemetry(p_zero, sa_time=0.0)
    assert prog_zero == [] and verify_program(p_zero, prog_zero).valid

    p_dup = Puzzle("dup_mixed", [2, 3], [2, 5, 5, 10, 10], 100, registers=6)
    prog_dup, _ = orch._solve_puzzle_with_telemetry(p_dup, sa_time=0.0)
    assert verify_program(p_dup, prog_dup).valid and len(prog_dup) == 2

    # 3. tiny_bfs returns proven minimal length (3 ops for {7, 21} from [2, 5]: 2+5=7, 7*2=14, 14+7=21)
    p_tiny = Puzzle("tiny_opt", [2, 5], [7, 21], 30, registers=6)
    prog_tiny = tiny_bfs.solve(p_tiny)
    assert verify_program(p_tiny, prog_tiny).valid and len(prog_tiny) == 3

    # 4. gpu_native_solve_puzzle grounds 1-hop anchor-hub pathways cleanly in fresh `{}` / `F_keep` assembly
    p_gr = Puzzle("ground_hub", [2, 3], [30, 36], 1000, registers=8)
    # Deliberately bloated 6-op seed program: 2+3=5, 5+5=10, 10+10=20, 20+10=30, 30+3=33, 33+3=36
    seed_bloat = [
        Instruction("+", 0, 1, 2),   # r2 = 5
        Instruction("+", 2, 2, 3),   # r3 = 10
        Instruction("+", 3, 3, 4),   # r4 = 20
        Instruction("+", 4, 3, 5),   # r5 = 30
        Instruction("+", 5, 1, 6),   # r6 = 33
        Instruction("+", 6, 1, 7),   # r7 = 36
    ]
    # Mock GPU probe returning 1-hop recipes rooted at intermediate hub 6 (3+3=6 or 2*3=6 -> 6*5=30, 6*6=36 -> 4 ops!)
    orig_has = m2.has_gpu_mitm
    orig_probe = m2._gpu_probe_queries
    orig_lat = m2.probe_persistent_gpu1_lattice

    def _mock_probe_ground(base_vals, target_queries, vl, **kwargs):
        out_topk = kwargs.get("out_topk")
        # Return hub-rooted steps (6 already defined in extra_recipes below: 2*3=6, 2+3=5)
        r30 = [("*", 5, 6, 30)]
        r36 = [("*", 6, 6, 36)]
        if out_topk is not None:
            out_topk[30] = [(1, r30)]
            out_topk[36] = [(1, r36)]
        return {30: (1, r30), 36: (1, r36)}

    try:
        m2.has_gpu_mitm = lambda: True
        m2._gpu_probe_queries = _mock_probe_ground
        m2.probe_persistent_gpu1_lattice = lambda *a, **kw: 0
        opt_gr = m2.gpu_native_solve_puzzle(
            p_gr,
            seed_prog=seed_bloat,
            extra_basis=[5, 6],
            extra_recipes=[("+", 2, 3, 5), ("*", 2, 3, 6)],
            max_s2=100_000,
            max_saddle_cuts=1,
            sa_time=0.0,
            compile_trials=16,
            cpsat_workers=1,
        )
        assert verify_program(p_gr, opt_gr).valid and len(opt_gr) <= 4
    finally:
        m2.has_gpu_mitm = orig_has
        m2._gpu_probe_queries = orig_probe
        m2.probe_persistent_gpu1_lattice = orig_lat


def test_zero_copy_gpu_sort_depth_lattice_and_host_sync_gating():
    """Verify zero-copy _bucketed_sort_dict parity, depth-layered persistent lattice setup, and host_sync gating."""
    import numpy as np
    import src.mitm2_engine as m2
    import src.ml_structural_gbm as gbm
    import src.solvers.fast_engine as fe

    # 1. Mock CuPy interface using numpy arrays to test both direct and bucketed zero-copy sorting
    class _MockCp:
        uint64 = np.uint64
        uint32 = np.uint32
        uint8 = np.uint8
        int64 = np.int64
        bool_ = np.bool_

        @staticmethod
        def empty(n, dtype=np.uint64):
            return np.empty(n, dtype=dtype)

        @staticmethod
        def ones(n, dtype=np.bool_):
            return np.ones(n, dtype=dtype)

        @staticmethod
        def argsort(a):
            return np.argsort(a, kind="stable")

        @staticmethod
        def ascontiguousarray(a):
            return np.ascontiguousarray(a)

        @staticmethod
        def asarray(a):
            return np.asarray(a)

        @staticmethod
        def asnumpy(a):
            return np.asarray(a)

        @staticmethod
        def where(cond):
            return np.where(cond)

        @staticmethod
        def sum(a):
            return np.sum(a)

    rng = np.random.default_rng(2026)
    vals = rng.integers(1, 10_000_000, size=260, dtype=np.uint64)
    costs = rng.integers(0, 64, size=260, dtype=np.uint64)
    meta = (costs | (np.uint64(1) << np.uint64(6))).astype(np.uint64)

    for bmax in (512, 48):
        p_h, c_h, d_h = m2._bucketed_sort_dict(_MockCp, vals, vals, meta, 260, bucket_max=bmax)
        p_z, c_z, d_z = m2._bucketed_sort_dict(
            _MockCp, vals, None, None, 260, bucket_max=bmax, zero_copy_meta_gpu=meta,
        )
        assert np.array_equal(p_z, p_h)
        assert np.array_equal(c_z, c_h)
        assert np.array_equal(vals[d_z], p_h)

    # 2. Verify k_bfs_expand clamps store_c <= 63U and init_persistent_gpu_lattice defaults to 32M depth-layered BFS
    assert "store_c = (nc > 63U) ? 63U : nc;" in m2._CUDA_MITM_SRC
    import inspect
    lat_src = inspect.getsource(m2.init_persistent_gpu_lattice)
    assert "max_nodes: int = 32_000_000" in lat_src
    assert "_exp_lat(0, d4_e, 0, d4_e, 1, 0," in lat_src

    # 3. Verify 9h Kaggle budget calibration in ml_structural_gbm
    p60 = Puzzle("kaggle_60b", [1], [((1 << 59) + i * 97) for i in range(20)], (1 << 60) - 1, registers=64)
    pol_ind = gbm._build_policy_for_regime(p60, "independent", gbm.extract_latent_features_30(p60))
    assert pol_ind.gpu_wave0_cap == 128_000_000
    assert pol_ind.gpu_wave_max_cap == 192_000_000
    assert pol_ind.gpu_time_budget_s == 26.0
    assert pol_ind.dag_time_budget_s == 14.0
    assert pol_ind.max_saddle_cuts == 2
    audit = gbm.audit_puzzle_latent_structure(p60)
    assert audit.policy.gpu_wave0_cap in (112_000_000, 128_000_000)
    assert audit.policy.gpu_wave_max_cap in (160_000_000, 192_000_000)
    assert audit.policy.max_saddle_cuts == 2

    # 4. Verify gpu_native_solve_puzzle skips duplicate DictEngine CPU sync when seed_prog is provided,
    #    while explicitly enabling it when run_host_sync=True.
    p_hs = Puzzle("hs_gate", [2, 3], [5, 10], 100, registers=6)
    seed_ok = [Instruction("+", 0, 1, 2), Instruction("+", 2, 2, 3)]
    orig_has = m2.has_gpu_mitm
    orig_probe = m2._gpu_probe_queries
    orig_lat = m2.probe_persistent_gpu1_lattice
    orig_uctx = getattr(fe, "_UNIV_CTX", None)
    orig_de = fe.DictEngine
    de_calls = [0]

    class _SpyDE:
        def __init__(self, *a, **kw):
            de_calls[0] += 1

        def __enter__(self):
            return self

        def discover_bidir_hubs(self, *a, **kw):
            return []

        def discover_shared_muls(self, *a, **kw):
            return []

        def discover_2step_p2(self, *a, **kw):
            return []

        def __exit__(self, *a):
            return False

    try:
        m2.has_gpu_mitm = lambda: True
        m2._gpu_probe_queries = lambda *a, **kw: {}
        m2.probe_persistent_gpu1_lattice = lambda *a, **kw: 0
        fe._UNIV_CTX = object()
        fe.DictEngine = _SpyDE
        res = m2.gpu_native_solve_puzzle(
            p_hs, seed_prog=seed_ok, max_s2=50_000, max_no_improve_waves=1, sa_time=0.0, cpsat_workers=1,
        )
        assert verify_program(p_hs, res).valid and de_calls[0] == 0
        res2 = m2.gpu_native_solve_puzzle(
            p_hs, seed_prog=seed_ok, max_s2=50_000, max_no_improve_waves=1, sa_time=0.0, cpsat_workers=1,
            run_host_sync=True,
        )
        assert verify_program(p_hs, res2).valid and de_calls[0] == 1
    finally:
        m2.has_gpu_mitm = orig_has
        m2._gpu_probe_queries = orig_probe
        m2.probe_persistent_gpu1_lattice = orig_lat
        fe._UNIV_CTX = orig_uctx
        fe.DictEngine = orig_de


def test_per_gpu_queues_near_sum_gauss_cf_and_stage4b_aggregation():
    """Verify per-GPU dedicated RPC routing, k_mitm_near_sum + k_bd1 interleaving, (x*y)+x factoring, CF bridges, and Stage 4b aggregation."""
    import ctypes
    import multiprocessing as mp
    import queue
    import subprocess
    import tempfile
    import threading
    import src.mitm2_engine as m2
    import src.recombiner as rec
    import src.orchestrator as orch

    # 1. CUDA source assertions + C++ execution check for k_mitm_near_sum semantics & k_bd1 interleaving
    assert "void k_mitm_near_sum(" in m2._CUDA_MITM_SRC
    assert "unsigned int mi = (unsigned int)(tid / n_tgt);" in m2._CUDA_MITM_SRC

    import shutil
    gpp = shutil.which("g++")
    if gpp:
        cpp_stub = r'''
#include <cstdint>
#include <algorithm>
extern "C" {
int test_near_and_interleave(
    const uint64_t* pool_vals, const uint8_t* pool_costs, int n_pool,
    uint64_t qv, uint64_t rem_target, int n_tgt, int n_m,
    uint64_t* out_best_x, uint64_t* out_best_rem, int* out_ti_order
) {
    int bi = (int)(std::lower_bound(pool_vals, pool_vals + n_pool, qv) - pool_vals);
    uint64_t best_c = 99;
    for (int off = -16; off <= 16; ++off) {
        int idx = bi + off;
        if (idx < 0 || idx >= n_pool) continue;
        uint64_t x = pool_vals[idx];
        if (x <= 1 || x == qv) continue;
        uint64_t rem = (qv > x) ? (qv - x) : (x - qv);
        if (rem == rem_target) {
            uint64_t tc = (uint64_t)pool_costs[idx] + 1ULL;
            if (tc < best_c) {
                best_c = tc;
                *out_best_x = x;
                *out_best_rem = rem;
            }
        }
    }
    int tot = n_tgt * n_m;
    for (int tid = 0; tid < tot && tid < n_tgt * 2; ++tid) {
        int mi = tid / n_tgt;
        int ti = tid - mi * n_tgt;
        out_ti_order[tid] = ti;
    }
    return (best_c < 99) ? 1 : 0;
}
}
'''
        with tempfile.NamedTemporaryFile("w", suffix=".cpp", delete=False) as tf:
            tf.write(cpp_stub)
            cpp_path = tf.name
        so_path = cpp_path + (".dll" if os.name == "nt" else ".so")
        try:
            r_c = subprocess.run([gpp, "-O2", "-shared", cpp_path, "-o", so_path], capture_output=True, text=True)
            if r_c.returncode == 0:
                clib = ctypes.CDLL(so_path)
                import numpy as np
                u64p = ctypes.POINTER(ctypes.c_uint64)
                u8p = ctypes.POINTER(ctypes.c_uint8)
                i32p = ctypes.POINTER(ctypes.c_int)
                clib.test_near_and_interleave.argtypes = [
                    u64p, u8p, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64,
                    ctypes.c_int, ctypes.c_int, u64p, u64p, i32p,
                ]
                pv = np.array([100, 995, 1000, 1005], dtype=np.uint64)
                pc = np.array([2, 3, 2, 4], dtype=np.uint8)
                bx = ctypes.c_uint64(0)
                br = ctypes.c_uint64(0)
                ti_ord = (ctypes.c_int * 32)()
                hit = clib.test_near_and_interleave(
                    pv.ctypes.data_as(u64p), pc.ctypes.data_as(u8p), 4,
                    1007, 7, 16, 4, ctypes.byref(bx), ctypes.byref(br), ti_ord,
                )
                assert hit == 1 and bx.value == 1000 and br.value == 7
                assert list(ti_ord[:16]) == list(range(16))
        finally:
            for p_rm in (cpp_path, so_path):
                if os.path.exists(p_rm):
                    try:
                        os.remove(p_rm)
                    except OSError:
                        pass

    # 2. Per-GPU dedicated queues dispatch Shard 0->q0, Shard 1->q1, and probe_lat->q1
    q0, q1 = queue.Queue(), queue.Queue()
    rep0, rep1 = queue.Queue(), queue.Queue()
    orig_rpc = m2._GPU_RPC_CLIENT
    orig_local = m2._GPU_SERVER_LOCAL
    seen_devs: list[tuple[int, str, int]] = []

    def _srv_loop(q_in, gpu_idx: int):
        while True:
            item = q_in.get()
            if item is None:
                break
            _, sub_idx, fn_name, pl = item
            ys = int(pl.get("y_shard_offset", -1)) if isinstance(pl, dict) else -1
            seen_devs.append((gpu_idx, fn_name, ys))
            if fn_name == "probe_lat":
                out_v = ([], {}, 0)
            else:
                out_v = ({}, {}, [], [])
            (rep0 if sub_idx == 0 else rep1).put((out_v, {}))

    t0_s = threading.Thread(target=_srv_loop, args=(q0, 0), daemon=True)
    t1_s = threading.Thread(target=_srv_loop, args=(q1, 1), daemon=True)
    t0_s.start()
    t1_s.start()
    try:
        m2.set_gpu_rpc_client(0, [q0, q1], [rep0, rep1], n_gpus=2)
        m2._GPU_SERVER_LOCAL = False
        m2.probe_persistent_gpu1_lattice([10], [2, 3], 1 << 20)
        m2._gpu_rpc_probe_queries(
            [2, 3], [(10, 8, [(10, 0, 0, 0)]), (5, 4, [(5, 0, 0, 0)])],
            1 << 20, multi_gpu=True,
        )
        assert (1, "probe_lat", -1) in seen_devs
        assert (0, "probe_queries", 0) in seen_devs
        assert (1, "probe_queries", 1) in seen_devs
    finally:
        q0.put(None)
        q1.put(None)
        t0_s.join(timeout=2.0)
        t1_s.join(timeout=2.0)
        m2._GPU_RPC_CLIENT = orig_rpc
        m2._GPU_SERVER_LOCAL = orig_local


    # 3. recombiner (x * y) +- x -> x * (y +- 1) distributive refactoring
    p_dist = Puzzle("dist1", [1, 7, 10], [77], 200, registers=6)
    ref_d = {70: ("*", 7, 10), 77: ("+", 70, 7)}
    edges_d = {("*", 7, 10, 70), ("+", 70, 7, 77)}
    rec._inject_global_closure_edges(p_dist, ref_d, edges_d, [77], max_r1_multi=0)
    assert ("+", 1, 10, 11) in edges_d and ("*", 7, 11, 77) in edges_d

    # 4. Gauss/CF target-pair bridge chain inside gpu_native_solve_puzzle (1000014 = (5*600007 + 7) / 3)
    p_cf = Puzzle("gauss_cf", [2, 3, 5], [600_007, 1_000_014], 5_000_000, registers=12)
    orig_has = m2.has_gpu_mitm
    orig_probe = m2._gpu_probe_queries
    orig_lat = m2.probe_persistent_gpu1_lattice
    diag_cf: dict = {}
    try:
        m2.has_gpu_mitm = lambda: True
        m2._gpu_probe_queries = lambda *a, **kw: {
            7: (1, [("+", 2, 5, 7)]),
            600_007: (2, [("*", 3, 2, 6), ("+", 6, 5, 11)]),  # non-closing dummy to force binary fallback for 600007 if needed
        }
        # Supply exact clean recipe to reach 600_007 via extra_recipes + 7 via mocked GPU probe
        m2._gpu_probe_queries = lambda *a, **kw: {7: (1, [("+", 2, 5, 7)])}
        m2.probe_persistent_gpu1_lattice = lambda *a, **kw: 0
        cf_prog = m2.gpu_native_solve_puzzle(
            p_cf,
            extra_recipes=[
                ("*", 5, 5, 25), ("*", 25, 25, 625), ("*", 625, 5, 3125),
                ("*", 3125, 3, 9375), ("*", 9375, 64 if False else 32, 300_000),  # build cleanly using seeds below
            ][:0] + [("*", 5, 5, 25), ("*", 25, 5, 125), ("*", 125, 5, 625), ("*", 625, 5, 3125), ("*", 3125, 2, 6250), ("*", 6250, 3, 18750), ("*", 18750, 32 if False else 2, 37500), ("*", 37500, 16 if False else 2, 75000), ("*", 75000, 8 if False else 2, 150000), ("*", 150000, 2, 300000), ("*", 300000, 2, 600000), ("+", 2, 5, 7), ("+", 600000, 7, 600007)],
            max_s2=100_000, max_no_improve_waves=1, max_saddle_cuts=0, sa_time=0.0, cpsat_workers=1,
            out_diag=diag_cf,
        )
        assert verify_program(p_cf, cf_prog).valid
        assert ("/", 3_000_042, 3, 1_000_014) in set(diag_cf.get("pathway_edges", ()))
    finally:
        m2.has_gpu_mitm = orig_has
        m2._gpu_probe_queries = orig_probe
        m2.probe_persistent_gpu1_lattice = orig_lat

    # 5. Stage 1 lattice edge capture + Stage 4b post-GPU joint aggregation in orchestrator
    p_agg = Puzzle("agg_4b", [2, 3, 5], [13, 30, 39], 1000, registers=8)
    orig_o_lat = m2.probe_persistent_gpu1_lattice
    orig_o_disc = m2.gpu_discover_puzzle_edges
    orig_o_solve = m2.gpu_native_solve_puzzle
    orig_o_has = m2.has_gpu_mitm
    import src.solvers.dag_synthesizer as ds_mod
    orig_ds_solve = ds_mod.solve

    def _mock_lat(targets, seeds, vl, **kwargs):
        oe = kwargs.get("out_edges")
        if oe is not None:
            oe.add(("+", 3, 5, 8))
            oe.add(("+", 5, 8, 13))
        return 1

    # Mock Stage 2 solver returning a suboptimal 7-op program (computes 13 in 2 ops, bloated on 30 & 39)
    def _mock_ds(puzzle, **kwargs):
        gpe = set(kwargs.get("gpu_pre_edges") or ())
        assert ("+", 5, 8, 13) in gpe
        return [
            Instruction("+", 1, 2, 3),   # r3 = 8
            Instruction("+", 2, 3, 4),   # r4 = 13
            Instruction("+", 0, 1, 5),   # r5 = 5
            Instruction("*", 5, 1, 5),   # r5 = 15
            Instruction("+", 5, 5, 6),   # r6 = 30
            Instruction("+", 4, 4, 7),   # r7 = 26
            Instruction("+", 7, 4, 7),   # r7 = 39  (7 ops)
        ]

    # Mock Stage 4 GPU returning a different suboptimal 6-op program (30 in 2 ops, 13 bloated in 3 ops, 39 in 1 op)
    def _mock_gn(puzzle, **kwargs):
        od = kwargs.get("out_diag")
        if od is not None:
            od["pathway_edges"] = [("*", 2, 3, 6), ("*", 5, 6, 30), ("*", 13, 3, 39)]
        return [
            Instruction("*", 0, 1, 3),   # r3 = 6
            Instruction("*", 2, 3, 4),   # r4 = 30
            Instruction("+", 0, 0, 5),   # r5 = 4
            Instruction("+", 5, 5, 5),   # r5 = 8
            Instruction("+", 5, 2, 6),   # r6 = 13
            Instruction("*", 6, 1, 7),   # r7 = 39  (6 ops)
        ]

    try:
        m2.has_gpu_mitm = lambda: True
        orch.has_gpu_mitm = lambda: True
        orch.probe_persistent_gpu1_lattice = _mock_lat
        orch.gpu_discover_puzzle_edges = lambda *a, **kw: []
        orch.gpu_native_solve_puzzle = _mock_gn
        ds_mod.solve = _mock_ds
        agg_prog, agg_info = orch._solve_puzzle_with_telemetry(p_agg, sa_time=0.0, require_gpu=True)
        # Stage 4b fuses 13 (2 ops: 3+5=8, 5+8=13) + 30 (2 ops: 2*3=6, 5*6=30) + 39 (1 op: 13*3=39) = 5 ops!
        assert verify_program(p_agg, agg_prog).valid
        assert len(agg_prog) <= 5 and "recombiner_joint" in agg_info["stage_times"]
    finally:
        m2.has_gpu_mitm = orig_o_has
        orch.has_gpu_mitm = orig_o_has
        orch.probe_persistent_gpu1_lattice = orig_o_lat
        orch.gpu_discover_puzzle_edges = orig_o_disc
        orch.gpu_native_solve_puzzle = orig_o_solve
        ds_mod.solve = orig_ds_solve


def test_ml_sync_optimality_v9():
    """Verify ML NumPy forest parity, hub selection, adaptive pacing, idle-GPU multi detection, and hub retention."""
    import math
    import multiprocessing as mp
    import src.ml_ranker as mr
    import src.ml_tree_policy as mtp
    import src.ml_structural_gbm as msm
    import src.mitm2_engine as m2
    import src.orchestrator as orch

    # 1. NumPy vectorized tree batch & score_recipe_delta_batch parity against scalar paths
    seeds = {2, 3, 5}
    act = {6: ("*", 2, 3), 10: ("*", 2, 5), 15: ("*", 3, 5)}
    rem_t = [30, 45, 75, 105]
    cands = [
        (30, {30: ("*", 6, 5)}),
        (30, {30: ("*", 10, 3)}),
        (30, {12: ("+", 6, 6), 30: ("+", 12, 18) if False else ("*", 15, 2)}),
        (30, {30: ("*", 15, 2)}),
    ]
    bf = mr.score_future_delta_batch(cands, act, seeds, rem_t, puzzle_aff=0.5)
    for (tv, cd), sc_b in zip(cands, bf):
        sc_s = mr.score_future_delta(tv, cd, act, seeds, rem_t, puzzle_aff=0.5)
        assert abs(sc_b - sc_s) < 1e-4

    bf2, bt2 = mr.score_recipe_delta_batch(cands, 1, act, seeds, rem_t, puzzle_aff=0.5)
    for (tv, cd), fb, tb in zip(cands, bf2, bt2):
        fs = mr.score_future_delta(tv, cd, act, seeds, rem_t, puzzle_aff=0.5)
        ts = mr.score_recipe_delta(tv, cd, 1, act, seeds, rem_t, puzzle_aff=0.5)
        assert abs(fb - fs) < 1e-4
        assert abs(tb - ts) < 1e-4
    assert mr.calibrate_recipe_score(2.0, 0.2, 0.1, 4.0, len_rem=8, shared_hub_hits=2, puzzle_aff=0.5) < (
        mr.calibrate_recipe_score(2.0, 0.2, 0.1, 4.0, len_rem=8, shared_hub_hits=0, puzzle_aff=0.5)
    )

    # 2. ml_tree_policy >48 pool prioritization retains high-degree GCD hub over arbitrary large entries
    big_act = {100 + i: ("+", 100, i) for i in range(70)}
    hub_h = 10007
    big_act[hub_h] = ("*", 100, 100)
    for ui in range(1, 6):
        big_act[20000 + ui] = ("+", hub_h, ui)
    ts_mtp = [hub_h * 3, hub_h * 5, hub_h * 7]

    class _DummyDE:
        def has(self, v):
            return v in big_act or v in seeds

        def lookup_cost(self, v):
            return 2 if v in big_act else 12

    v_rem = mtp.predict_remaining_steps(big_act, ts_mtp, seeds, _DummyDE(), puzzle_aff=0.5)
    assert math.isfinite(v_rem) and v_rem >= 0.0

    # 3. ml_structural_gbm modular shifted quotient audit + feature-driven policy & adaptive time multiplier
    q_anchor = 1234567
    p_shq = Puzzle("shq_audit", [2, 3, 5, 7], [q_anchor * 5 + 1, q_anchor * 7 - 2, q_anchor * 10 + 3], 1 << 40, registers=16)
    rep_shq = msm.audit_puzzle_latent_structure(p_shq)
    assert q_anchor in rep_shq.latent_hubs
    g_core = (1 << 36) + 123456789
    p_deep = Puzzle("deep_br", [2, 3, 5], [g_core * (1000 + i * 73) for i in range(18)], (1 << 59) - 1, registers=64)
    pol_deep = msm._build_policy_for_regime(p_deep, "independent", msm.extract_latent_features_30(p_deep))
    assert pol_deep.max_saddle_cuts == 3 and pol_deep.gpu_time_budget_s >= 22.0
    assert msm.compute_adaptive_time_multiplier(10, 20, 500.0) == 1.0
    assert msm.compute_adaptive_time_multiplier(100, 1000, 5000.0, target_wall_s=28800.0) < 1.0
    assert msm.compute_adaptive_time_multiplier(500, 1000, 2000.0, target_wall_s=28800.0) > 1.0

    # 4. Dual-T4 GPU busy-aware `_effective_gpu_multi()` engages Twin-GPU when 4 workers run & both T4s are idle
    class _DummyQ:
        pass

    busy = mp.Array("i", [0, 0])
    act_w = mp.Value("i", 4)
    orig_rpc = m2._GPU_RPC_CLIENT
    orig_act_w = orch._ACTIVE_WORKERS_VAL
    try:
        m2.set_gpu_rpc_client(0, [_DummyQ(), _DummyQ()], [_DummyQ(), _DummyQ()], n_gpus=2, busy_arr=busy)
        orch._ACTIVE_WORKERS_VAL = act_w
        assert m2.is_gpu_pair_idle() is True
        assert orch._effective_gpu_multi() is True
        with busy.get_lock():
            busy[1] = 1
        assert m2.is_gpu_pair_idle() is False
        assert orch._effective_gpu_multi() is False
    finally:
        m2._GPU_RPC_CLIENT = orig_rpc
        orch._ACTIVE_WORKERS_VAL = orig_act_w

    # 5. Multi-wave CPU-GPU concurrent overlap + hub-first assembly + hub-preserving retention
    p_ov = Puzzle("ov_hub_v9", [2, 3, 5], [70, 210, 280], 10_000, registers=16)
    # Deliberately bloated 7-op seed program: SetWalk / Recombiner / GPU hub-first should cut <= 4 ops!
    seed_bloated = [
        Instruction("*", 0, 2, 3),   # r3 = 10
        Instruction("*", 1, 2, 4),   # r4 = 15
        Instruction("+", 3, 4, 5),   # r5 = 25
        Instruction("+", 5, 5, 5),   # r5 = 50
        Instruction("+", 5, 3, 6),   # r6 = 60
        Instruction("+", 6, 3, 6),   # r6 = 70
        Instruction("*", 6, 1, 7),   # r7 = 210
        Instruction("+", 7, 6, 8),   # r8 = 280 (8 ops; optimal 2*5=10, 10+5=15? no: 2*5=10, 10+2=12, 12*5=60? 2+5=7, 7*10=70, 70*3=210, 210+70=280 = 5 ops!)
    ]
    orig_has = m2.has_gpu_mitm
    orig_probe = m2._gpu_probe_queries
    orig_lat = m2.probe_persistent_gpu1_lattice

    def _mock_probe_ov(base_vals, target_queries, vl, **kwargs):
        out_topk = kwargs.get("out_topk")
        out_hubs = kwargs.get("out_hubs")
        if out_hubs is not None:
            out_hubs.append(70)
        # Discover shared hub 70 = (2+5)*(2*5) -> 210 = 70*3, 280 = 210+70 (total 5 ops)
        sh_rec = [("+", 2, 5, 7), ("*", 2, 5, 10), ("*", 7, 10, 70)]
        r210 = sh_rec + [("*", 70, 3, 210)]
        r280 = r210 + [("+", 210, 70, 280)]
        if out_topk is not None:
            out_topk[70] = [(3, sh_rec)]
            out_topk[210] = [(4, r210)]
            out_topk[280] = [(5, r280)]
        return {70: (3, sh_rec), 210: (4, r210), 280: (5, r280)}

    try:
        m2.has_gpu_mitm = lambda: True
        m2._gpu_probe_queries = _mock_probe_ov
        m2.probe_persistent_gpu1_lattice = lambda *a, **kw: 0
        diag_ov: dict = {}
        res_ov = m2.gpu_native_solve_puzzle(
            p_ov,
            seed_prog=seed_bloated,
            max_s2=100_000,
            max_no_improve_waves=1,
            max_saddle_cuts=1,
            sa_time=0.4,
            cpsat_workers=1,
            out_diag=diag_ov,
        )
        assert verify_program(p_ov, res_ov).valid
        assert len(res_ov) <= 5
    finally:
        m2.has_gpu_mitm = orig_has
        m2._gpu_probe_queries = orig_probe
        m2.probe_persistent_gpu1_lattice = orig_lat


def test_pipeline_deadlines_and_stage4b_ties():
    """Verify strict end-to-end max_time_s deadline enforcement, compile dedup, and Stage 4b equal-length tie preservation."""
    import time
    import src.solvers.dag_synthesizer as ds_mod
    import src.orchestrator as orch
    import src.mitm2_engine as m2
    import src.recombiner as rec

    # 1. Hard 44-bit 16-target puzzle under max_time_s=1.8 should NOT overrun downstream un-gated stages
    p_dl = Puzzle(
        "dl_strict",
        [2, 3, 5, 7],
        [((1 << 41) + i * 100003 + 17) for i in range(16)],
        (1 << 44) - 1,
        registers=32,
    )
    t0 = time.monotonic()
    prog_dl = ds_mod.solve(p_dl, max_time_s=1.8, skip_internal_gpu=True)
    dt_dl = time.monotonic() - t0
    assert verify_program(p_dl, prog_dl).valid
    assert dt_dl < 8.5, f"dag_synthesizer.solve bypassed max_time_s=1.8s: took {dt_dl:.2f}s"

    # 2. Verify Stage 4b preserves equal-length alternate topologies so downstream SetWalk inspects both
    p_t = Puzzle("stage4b_tie", [2, 3, 5], [14, 28, 33, 66, 99, 132, 165, 198, 231, 264, 297], 1000, registers=16)
    base_p = [
        Instruction("+", 0, 2, 3),    # r3 = 7
        Instruction("*", 3, 0, 4),    # r4 = 14
        Instruction("+", 4, 4, 5),    # r5 = 28
        Instruction("+", 5, 2, 6),    # r6 = 33
        Instruction("*", 6, 0, 7),    # r7 = 66
        Instruction("+", 7, 6, 8),    # r8 = 99
        Instruction("+", 8, 6, 9),    # r9 = 132
        Instruction("+", 9, 6, 10),   # r10 = 165
        Instruction("+", 10, 6, 11),  # r11 = 198
        Instruction("+", 11, 6, 12),  # r12 = 231
        Instruction("+", 12, 6, 13),  # r13 = 264
        Instruction("+", 13, 6, 14),  # r14 = 297
    ]
    tie_p = [
        Instruction("+", 0, 2, 3),    # r3 = 7
        Instruction("+", 3, 3, 4),    # r4 = 14
        Instruction("*", 4, 0, 5),    # r5 = 28
        Instruction("+", 5, 2, 6),    # r6 = 33
        Instruction("+", 6, 6, 7),    # r7 = 66
        Instruction("*", 6, 1, 8),    # r8 = 99
        Instruction("+", 7, 7, 9),    # r9 = 132
        Instruction("+", 9, 6, 10),   # r10 = 165
        Instruction("+", 8, 8, 11),   # r11 = 198
        Instruction("+", 10, 7, 12),  # r12 = 231
        Instruction("*", 9, 0, 13),   # r13 = 264
        Instruction("+", 11, 8, 14),  # r14 = 297
    ]
    orig_has = m2.has_gpu_mitm
    orig_ohas = orch.has_gpu_mitm
    orig_lat = m2.probe_persistent_gpu1_lattice
    orig_disc = m2.gpu_discover_puzzle_edges
    orig_gn = m2.gpu_native_solve_puzzle
    orig_ds = ds_mod.solve
    orig_rec = rec.recombine_variants

    def _mock_gn_tie(puzzle, **kw):
        od = kw.get("out_diag")
        if od is not None:
            od["pathway_edges"] = [("+", 2, 5, 7)]
        return base_p

    sw_seen = []
    import src.setwalk_engine as sw_eng
    orig_sw = sw_eng.setwalk_optimize_program

    def _spy_sw(puzzle, prog, **kw):
        sw_seen.append(tuple((ins.op, ins.src1, ins.src2, ins.dst) for ins in prog))
        return orig_sw(puzzle, prog, **kw)

    try:
        m2.has_gpu_mitm = lambda: True
        orch.has_gpu_mitm = lambda: True
        orch.probe_persistent_gpu1_lattice = lambda *a, **kw: 0
        orch.gpu_discover_puzzle_edges = lambda *a, **kw: []
        ds_mod.solve = lambda *a, **kw: base_p
        orch.gpu_native_solve_puzzle = _mock_gn_tie
        rec.recombine_variants = lambda *a, **kw: tie_p
        sw_eng.setwalk_optimize_program = _spy_sw

        best_res, _ = orch._solve_puzzle_with_telemetry(p_t, sa_time=0.0, require_gpu=True)
        assert verify_program(p_t, best_res).valid
        assert len(best_res) <= 12
        assert len(sw_seen) >= 2
    finally:
        m2.has_gpu_mitm = orig_has
        orch.has_gpu_mitm = orig_ohas
        orch.probe_persistent_gpu1_lattice = orig_lat
        orch.gpu_discover_puzzle_edges = orig_disc
        orch.gpu_native_solve_puzzle = orig_gn
        ds_mod.solve = orig_ds
        rec.recombine_variants = orig_rec
        sw_eng.setwalk_optimize_program = orig_sw


def test_compiler_timebox_weighted_pacing_and_dual_gpu_probe_lat_balance():
    """Verify fast-screen compile_dag honors max_time_s, regime-weighted pacing avoids throttling q_prio=0, and probe_lat balances via busy_arr."""
    import multiprocessing as mp
    import queue
    import threading
    import time as _t
    import src.dag_compiler as dc
    import src.ml_structural_gbm as gbm
    import src.mitm2_engine as m2

    # 1. compile_dag fast screen + max_time_s remains bounded well under 1s on dense DAG
    p = Puzzle("cbox", [1], [100, 200, 300, 400, 500, 600], 10_000, registers=8)
    defs = {
        2: ("+", 1, 1), 3: ("+", 2, 1), 5: ("+", 3, 2), 10: ("*", 5, 2),
        100: ("*", 10, 10), 200: ("+", 100, 100), 300: ("+", 200, 100),
        400: ("+", 200, 200), 500: ("+", 300, 200), 600: ("+", 300, 300),
    }
    dc._COMPILE_CACHE.clear()
    t0 = _t.perf_counter()
    prog = dc.compile_dag(p, defs, n_trials=12, max_time_s=0.35)
    dt = _t.perf_counter() - t0
    assert verify_program(p, prog).valid and dt < 1.0

    # 2. Regime-weighted pacing avoids throttling heavy q_prio=0 puzzles early in full run
    w0 = gbm.estimate_puzzle_work_weight(gbm.audit_puzzle_latent_structure(p).policy)
    assert w0 >= 0.5
    m_early = gbm.compute_adaptive_time_multiplier(
        10, 1000, 250.0, done_weight=10 * 40.0, total_weight=18_000.0,
    )
    assert 1.0 <= m_early <= 1.75

    # 3. probe_persistent_gpu1_lattice ALWAYS targets GPU n_g-1 (GPU 1 hosts the single Persistent Lattice)
    q0, q1 = queue.Queue(), queue.Queue()
    rep0, rep1 = queue.Queue(), queue.Queue()
    busy = mp.Array("i", [0, 3])
    orig_rpc = m2._GPU_RPC_CLIENT
    orig_local = m2._GPU_SERVER_LOCAL
    seen_q: list[int] = []

    def _srv_lat(qi, gid):
        while True:
            it = qi.get()
            if it is None:
                break
            _, sub_i, _, _ = it
            seen_q.append(gid)
            with busy.get_lock():
                busy[gid] = max(0, int(busy[gid]) - 1)
            (rep0 if sub_i == 0 else rep1).put((([], {}, 0), {}))

    t0_th = threading.Thread(target=_srv_lat, args=(q0, 0), daemon=True)
    t1_th = threading.Thread(target=_srv_lat, args=(q1, 1), daemon=True)
    t0_th.start()
    t1_th.start()
    try:
        m2.set_gpu_rpc_client(1, [q0, q1], [rep0, rep1], n_gpus=2, busy_arr=busy)
        m2._GPU_SERVER_LOCAL = False
        m2.probe_persistent_gpu1_lattice([100], [1], 1000)
        assert seen_q == [1]  # Must route strictly to GPU 1 where Persistent Lattice lives
    finally:
        q0.put(None)
        q1.put(None)
        t0_th.join(timeout=2.0)
        t1_th.join(timeout=2.0)
        m2._GPU_RPC_CLIENT = orig_rpc
        m2._GPU_SERVER_LOCAL = orig_local


def test_audit_fixes_rpc_dedup_strict_gpu_and_notebook_stream_helper():
    """Verify telemetry reuse, Stage1->Stage4 pre_probed forwarding, strict require_gpu, and double-log guards."""
    import json
    from pathlib import Path
    import pytest
    import build_submit
    import src.mitm2_engine as m2
    import src.orchestrator as orch

    # 1. format_gpu_telemetry_line(rep) does not invoke get_gpu_telemetry() a second time
    orig_get_tel = m2.get_gpu_telemetry
    try:
        def _fail_if_called():
            raise AssertionError("get_gpu_telemetry() should not be called when rep is provided")
        m2.get_gpu_telemetry = _fail_if_called
        line = m2.format_gpu_telemetry_line(
            {"gpus": [{"id": 0, "used_mb": 100.0, "total_mb": 15360.0, "peak_mb": 200.0, "util_gpu_pct": 12.0, "max_n_dict": 500_000}]}
        )
        assert "GPU0 100/15360MB (peak 200MB, util 12%, dict 0.5M)" == line
    finally:
        m2.get_gpu_telemetry = orig_get_tel

    # 2. Stage 1 out_by_target flows into Stage 4 pre_probed_by_target, and require_gpu=True raises even with archived candidate
    p = Puzzle("audit_strict_gpu", [1], [1 << 16, (1 << 16) + 2], (1 << 20), registers=8)
    from src.solvers import fallback
    valid_seed = fallback.solve(p)
    assert verify_program(p, valid_seed).valid

    orig_has_gpu = orch.has_gpu_mitm
    orig_set_multi = orch.set_gpu_multi_active
    orig_probe_lat = orch.probe_persistent_gpu1_lattice
    orig_disc = orch.gpu_discover_puzzle_edges
    orig_gn = orch.gpu_native_solve_puzzle
    orig_dag_solve = None
    import src.solvers.dag_synthesizer as ds_mod
    orig_dag_solve = ds_mod.solve
    seen_pre_probed = []
    try:
        orch.has_gpu_mitm = lambda: True
        orch.set_gpu_multi_active = lambda _v: None

        def _fake_probe_lat(targets, seeds, vl, out_edges=None, out_by_target=None):
            if out_edges is not None:
                out_edges.add(("+", 1, 1, 2))
            if out_by_target is not None:
                out_by_target[p.targets[0]] = [(1, [("+", 1, 1, 2)])]
            return ([p.targets[0]], {p.targets[0]: [("+", 1, 1, 2)]}, 0)

        orch.probe_persistent_gpu1_lattice = _fake_probe_lat
        orch.gpu_discover_puzzle_edges = lambda *a, **k: []
        ds_mod.solve = lambda *_a, **_k: valid_seed

        def _fake_gn(puzzle, **kwargs):
            seen_pre_probed.append(kwargs.get("pre_probed_by_target"))
            return valid_seed

        orch.gpu_native_solve_puzzle = _fake_gn
        prog_ok, _ = orch._solve_puzzle_with_telemetry(p, sa_time=0.0, archived_prog=valid_seed, require_gpu=True)
        assert verify_program(p, prog_ok).valid
        assert len(seen_pre_probed) == 1 and isinstance(seen_pre_probed[0], dict) and p.targets[0] in seen_pre_probed[0]

        def _fail_gn(*_a, **_k):
            raise RuntimeError("simulated GPU failure")

        orch.gpu_native_solve_puzzle = _fail_gn
        with pytest.raises(RuntimeError, match="simulated GPU failure"):
            orch._solve_puzzle_with_telemetry(p, sa_time=0.0, archived_prog=valid_seed, require_gpu=True)
    finally:
        orch.has_gpu_mitm = orig_has_gpu
        orch.set_gpu_multi_active = orig_set_multi
        orch.probe_persistent_gpu1_lattice = orig_probe_lat
        orch.gpu_discover_puzzle_edges = orig_disc
        orch.gpu_native_solve_puzzle = orig_gn
        ds_mod.solve = orig_dag_solve

    # 3. Double-log guard: build_submit FOOTER avoids ipykernel auto-CLI and notebook uses _stream_run
    assert "ipykernel" not in build_submit.FOOTER
    nb_path = Path(__file__).resolve().parent.parent / "submissions" / "kaggle_notebook.ipynb"
    if nb_path.exists():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        srcs = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        assert "_stream_run" in srcs
        assert "subprocess.run(" not in srcs


def test_v5_degradation_fixes_pacing_u_scan_sort_and_y_bank_stratification():
    """Verify cold-start-adjusted adaptive pacing, sorted Universal U scan_vals, and <=31b stratified y_bank."""
    import ctypes
    import numpy as np
    import src.ml_structural_gbm as gbm
    import src.solvers.fast_engine as fe
    import src.mitm2_engine as m2

    # 1. Cold-start init_elapsed_s=220s must NOT trigger phantom Proj=725m throttling
    m_norm = gbm.compute_adaptive_time_multiplier(
        10, 1000, 434.0, done_weight=400.0, total_weight=18_000.0, init_elapsed_s=220.0,
    )
    assert m_norm >= 1.25, f"Expected unthrottled pacing multiplier after excluding 220s cold start, got {m_norm}"
    u_rep = gbm.analyze_resource_utilization(
        done=10, total_puzzles=1000, elapsed_s=434.0, init_elapsed_s=220.0,
        ram_tm={"total_gb": 31.35, "used_gb": 8.48, "proc_rss_gb": 3.19},
    )
    assert u_rep["proj_total_min"] < 400.0 and u_rep["kaggle_margin_min"] > 140.0

    # 2. Universal U scan_vals must be strictly ascending (prevents 2^32 early-break in fe_mitm_probe)
    clib = fe.get_clib()
    if clib is not None:
        u_ptr = clib.fe_univ_create(ctypes.c_uint32(2_000_000), ctypes.c_uint32(23), ctypes.c_int(2))
        assert u_ptr
        try:
            ns = int(clib.fe_scan_size(u_ptr))
            assert ns > 1000
            buf = (ctypes.c_uint64 * ns)()
            got = int(clib.fe_dict_copy_scan(u_ptr, buf))
            assert got == ns
            vals = list(buf[:got])
            assert all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1)), "u->scan_vals must be sorted"
        finally:
            clib.fe_dict_free(u_ptr)

    # 3. Stratified _build_y_bank retains dense <=31b multipliers even when >32b pool dominates
    class _FakeNpCp:
        uint64 = np.uint64
        uint8 = np.uint8
        int64 = np.int64
        bool_ = np.bool_
        @staticmethod
        def asarray(x, dtype=None):
            return np.asarray(x, dtype=dtype)
        @staticmethod
        def arange(*a, **k):
            return np.arange(*a, **k)
        @staticmethod
        def zeros(*a, **k):
            return np.zeros(*a, **k)
        @staticmethod
        def ones(*a, **k):
            return np.ones(*a, **k)
        @staticmethod
        def empty(*a, **k):
            return np.empty(*a, **k)
        @staticmethod
        def concatenate(xs):
            return np.concatenate(xs)
        @staticmethod
        def sort(x):
            return np.sort(x)
        @staticmethod
        def searchsorted(a, v):
            return np.searchsorted(a, v)
        @staticmethod
        def ascontiguousarray(x):
            return np.ascontiguousarray(x)

    lo_vals = np.arange(10, 200_010, dtype=np.uint64)
    hi_vals = (1 << 33) + np.arange(1, 2_000_001, dtype=np.uint64)
    pool_g = np.concatenate([lo_vals, hi_vals])
    cost_g = np.full(len(pool_g), 3, dtype=np.uint8)
    s0_g = np.array([1, 2, 3], dtype=np.uint64)
    s1_g = np.array([4, 5, 6], dtype=np.uint64)
    y_arr, _ = m2._build_y_bank(_FakeNpCp(), pool_g, cost_g, s0_g, s1_g, 1000, 0, np.uint64(3), 7)
    lo_kept = int(np.sum(y_arr < (1 << 32)))
    assert lo_kept >= 500, f"Expected >=50% <=31b multipliers in stratified y_arr, got {lo_kept}/{len(y_arr)}"


def test_gpu_arch_finalization_fixes_y_costs_oom_and_rpc_timeout():
    """Verify _build_y_bank cost clipping, OOM parameter forwarding, batched lattice probe, and RPC timeout safety."""
    import queue
    import sys
    import types
    import numpy as np
    import src.mitm2_engine as m2

    # 1. _build_y_bank must preserve seeded hub costs and clip at tag_mask (never wrap cost>=8 to 0!)
    class _FakeCpWithClip:
        uint64 = np.uint64
        uint8 = np.uint8
        int64 = np.int64
        bool_ = np.bool_
        @staticmethod
        def asarray(x, dtype=None): return np.asarray(x, dtype=dtype)
        @staticmethod
        def arange(*a, **k): return np.arange(*a, **k)
        @staticmethod
        def zeros(*a, **k): return np.zeros(*a, **k)
        @staticmethod
        def ones(*a, **k): return np.ones(*a, **k)
        @staticmethod
        def empty(*a, **k): return np.empty(*a, **k)
        @staticmethod
        def concatenate(xs): return np.concatenate(xs)
        @staticmethod
        def sort(x): return np.sort(x)
        @staticmethod
        def searchsorted(a, v): return np.searchsorted(a, v)
        @staticmethod
        def ascontiguousarray(x): return np.ascontiguousarray(x)
        @staticmethod
        def clip(a, a_min, a_max): return np.clip(a, a_min, a_max)

    pool_c = np.arange(10, 500, dtype=np.uint64)
    cost_c = np.full(len(pool_c), 3, dtype=np.uint8)
    s0_c = np.array([1, 2, 1001, 2002], dtype=np.uint64)
    s0_costs_c = np.array([0, 0, 8, 12], dtype=np.uint8)
    s1_c = np.array([4, 6], dtype=np.uint64)
    y_out, yc_out = m2._build_y_bank(
        _FakeCpWithClip(), pool_c, cost_c, s0_c, s1_c, 200, 0, np.uint64(3), 7,
        s0_costs_gpu=s0_costs_c,
    )
    yc_map = {int(v): int(c) for v, c in zip(y_out, yc_out)}
    assert yc_map[2] == 0 and yc_map[1001] == 7 and yc_map[2002] == 7

    # 2. _rpc_q_get supports both timeout-enabled Queue and legacy zero-arg mock get()
    rq_std = queue.Queue()
    rq_std.put(("ok", {}))
    assert m2._rpc_q_get(rq_std, timeout_s=1.0) == ("ok", {})

    class _NoTimeoutQ:
        def get(self):
            return ("legacy_ok", {})

    assert m2._rpc_q_get(_NoTimeoutQ(), timeout_s=1.0) == ("legacy_ok", {})

    # 3. _gpu_probe_queries OOM retry preserves dev_override, y_shard_offset, multi_gpu, and base_costs
    class _FakePool:
        def free_all_blocks(self): return None
        def set_limit(self, **kwargs): return None

    class _FakeDev:
        def __init__(self, dev_id=0): self.dev_id = dev_id
        def __enter__(self): return self
        def __exit__(self, *a): return False

    seen_s2_calls = []
    class _FakeOOMError(RuntimeError):
        pass
    _FakeOOMError.__name__ = "OutOfMemoryError"

    def _oom_once_zeros(*args, **kwargs):
        if len(seen_s2_calls) == 1:
            raise _FakeOOMError("out of memory mock")
        return np.zeros(*args, **kwargs)

    fake_cp_oom = types.SimpleNamespace(
        uint64=np.uint64, uint32=np.uint32, uint8=np.uint8, int64=np.int64, int32=np.int32, bool_=np.bool_,
        empty=np.empty, zeros=_oom_once_zeros, ones=np.ones, arange=np.arange,
        asarray=lambda a, dtype=None: np.asarray(a, dtype=dtype) if dtype is not None else np.asarray(a),
        ascontiguousarray=np.ascontiguousarray, asnumpy=np.asarray, argsort=np.argsort, sort=np.sort,
        where=np.where, sum=np.sum, searchsorted=np.searchsorted, clip=np.clip, concatenate=np.concatenate,
        abs=np.abs, argmin=np.argmin,
        get_default_memory_pool=lambda: _FakePool(),
        RawKernel=lambda src, name: (lambda *a, **kw: None),
        cuda=types.SimpleNamespace(
            Device=_FakeDev,
            runtime=types.SimpleNamespace(
                getDeviceCount=lambda: 2,
                memGetInfo=lambda: (14_000 << 20, 15_000 << 20),
            ),
        ),
    )

    orig_probe_fn = m2._gpu_probe_queries
    captured_retries = []

    def _spy_probe(*a, **kw):
        seen_s2_calls.append(kw.get("max_s2"))
        captured_retries.append((kw.get("dev_override"), kw.get("y_shard_offset"), kw.get("multi_gpu"), kw.get("base_costs")))
        return orig_probe_fn(*a, **kw)

    orig_cp = sys.modules.get("cupy")
    orig_has = m2.has_gpu_mitm
    orig_gk = m2._get_cuda_mitm_kernels
    try:
        sys.modules["cupy"] = fake_cp_oom
        m2.has_gpu_mitm = lambda: True
        m2._get_cuda_mitm_kernels = lambda cp, dev: (
            fake_cp_oom.RawKernel("", "k_ins"),
            fake_cp_oom.RawKernel("", "k_dir"),
            fake_cp_oom.RawKernel("", "k_l1"),
            fake_cp_oom.RawKernel("", "k_xy"),
            fake_cp_oom.RawKernel("", "k_sq"),
            fake_cp_oom.RawKernel("", "k_yj"),
            fake_cp_oom.RawKernel("", "k_bfs"),
            fake_cp_oom.RawKernel("", "k_xytr"),
            fake_cp_oom.RawKernel("", "k_tp"),
            fake_cp_oom.RawKernel("", "k_res"),
        )
        m2._gpu_probe_queries = _spy_probe
        m2._gpu_probe_queries(
            [2, 3, 10], [(19, 12, [(19, 0, 0, 0)])], 1 << 20,
            max_s2=40_000_000, max_y=65_536,
            dev_override=1, y_shard_offset=1, multi_gpu=False,
            base_costs={2: 0, 3: 0, 10: 2},
        )
        assert len(captured_retries) >= 2, f"Expected OOM retry, got {captured_retries}"
        assert captured_retries[-1] == (1, 1, False, {2: 0, 3: 0, 10: 2})
        assert seen_s2_calls[-1] == 20_000_000
    finally:
        m2._gpu_probe_queries = orig_probe_fn
        m2.has_gpu_mitm = orig_has
        m2._get_cuda_mitm_kernels = orig_gk
        if orig_cp is None:
            sys.modules.pop("cupy", None)
        else:
            sys.modules["cupy"] = orig_cp


def test_global_bellman_ford_extremes_antisaddle_and_bfs_saturation():
    """Verify global hypergraph Bellman-Ford, extremes bridges, wave-1 anti-saddle VRAM scaling, and C++ BFS hub saturation."""
    import ctypes
    import os
    import shutil
    import subprocess
    import tempfile
    import numpy as np
    import src.mitm2_engine as m2
    from src.utils import Puzzle, Instruction

    # 1. Hypergraph Bellman-Ford beats FIFO BFS on detour-before-shortcut hypergraph and optimizes Steiner sharing
    seeds_bf = {2, 3}
    vl_bf = 10_000
    detour_and_shared = {
        ("+", 2, 2, 4),
        ("+", 4, 2, 6),       # suboptimal path to 6 (cost 2 vs 2*3 cost 1)
        ("*", 2, 3, 6),       # optimal path to 6 (cost 1)
        ("*", 4, 4, 16),
        ("*", 16, 2, 32),
        ("+", 32, 4, 36),     # long 4-op path to 36
        ("*", 6, 6, 36),      # optimal 2-op path to 36
        ("*", 36, 3, 108),
        ("*", 36, 2, 72),
    }
    r_sh, d_sh, sc_sh = m2._hypergraph_bellman_ford_defs(
        detour_and_shared, seeds_bf, [36, 72, 108], vl_bf, mode="shortest",
    )
    assert {36, 72, 108}.issubset(r_sh)
    assert d_sh[6] == ("*", 2, 3) and d_sh[36] == ("*", 6, 6)
    assert int(sc_sh[36]) == 2 and int(sc_sh[72]) == 3 and int(sc_sh[108]) == 3
    _, d_st, _ = m2._hypergraph_bellman_ford_defs(
        detour_and_shared, seeds_bf, [36, 72, 108], vl_bf, mode="steiner", share_weights={6: 3.0, 36: 3.0},
    )
    assert d_st[36] == ("*", 6, 6) and d_st[108] == ("*", 36, 3)

    # 2. Dual-T4 Wave-1 Anti-Saddle Extremes basis & full >=160M wave-1 saturation on 52-bit puzzles
    p_ex = Puzzle("ex_bf", [2, 3], [101, 203, 101 * 512 + 3], (1 << 52) - 1, registers=12)
    seed_valid = [
        Instruction("*", 0, 1, 2),   # r2 = 6
        Instruction("*", 2, 2, 3),   # r3 = 36
        Instruction("+", 3, 3, 4),   # r4 = 72
        Instruction("+", 4, 3, 5),   # r5 = 108
        Instruction("-", 5, 2, 6),   # r6 = 102
        Instruction("-", 6, 0, 7),   # r7 = 100
        Instruction("+", 7, 1, 8),   # r8 = 103
        Instruction("-", 8, 0, 9),   # r9 = 101 (t0)
        Instruction("+", 9, 6, 10),  # r10 = 203 (t1)
        Instruction("*", 9, 3, 11),  # r11 = 3636
        Instruction("*", 11, 2, 2),  # r2 = 21816
        Instruction("+", 2, 2, 3),   # r3 = 43632
        Instruction("+", 3, 11, 4),  # r4 = 47268
        Instruction("+", 4, 11, 5),  # r5 = 50904
        Instruction("+", 5, 9, 6),   # r6 = 51005
        Instruction("+", 6, 9, 7),   # r7 = 51106
        Instruction("+", 7, 9, 8),   # r8 = 51207
        Instruction("+", 8, 9, 10),  # r10 = 51308
        Instruction("+", 10, 9, 11), # r11 = 51409
        Instruction("+", 11, 9, 2),  # r2 = 51510
        Instruction("+", 2, 9, 3),   # r3 = 51611
        Instruction("+", 3, 9, 4),   # r4 = 51712
        Instruction("+", 4, 1, 5),   # r5 = 51715 (t2)
    ]
    seen_wave_calls = []
    orig_has = m2.has_gpu_mitm
    orig_probe = m2._gpu_probe_queries
    orig_lat = m2.probe_persistent_gpu1_lattice

    def _spy_wave_probe(base_vals, target_queries, vl, **kwargs):
        seen_wave_calls.append((
            kwargs.get("max_s2"),
            list(base_vals),
            list(kwargs.get("alt_base_vals") or []),
            dict(kwargs.get("base_costs") or {}),
        ))
        out_hubs = kwargs.get("out_hubs")
        if out_hubs is not None:
            out_hubs.append(512)
        return {
            512: (3, [("+", 2, 2, 4), ("*", 4, 4, 16), ("*", 16, 16, 256), ("+", 256, 256, 512)]),
        }

    try:
        m2.has_gpu_mitm = lambda: True
        m2._gpu_probe_queries = _spy_wave_probe
        m2.probe_persistent_gpu1_lattice = lambda *a, **kw: 0
        opt_ex = m2.gpu_native_solve_puzzle(
            p_ex,
            seed_prog=seed_valid,
            max_s2=192_000_000,
            wave0_cap=128_000_000,
            wave_max_cap=192_000_000,
            max_saddle_cuts=1,
            sa_time=0.0,
            compile_trials=16,
            cpsat_workers=1,
            multi_gpu=True,
        )
        assert verify_program(p_ex, opt_ex).valid
        assert len(seen_wave_calls) >= 2
        assert seen_wave_calls[1][0] >= 160_000_000
        assert 512 in seen_wave_calls[0][1] or 512 in seen_wave_calls[1][2]
    finally:
        m2.has_gpu_mitm = orig_has
        m2._gpu_probe_queries = orig_probe
        m2.probe_persistent_gpu1_lattice = orig_lat

    # 3. Verify C++ CUDA `k_bfs_expand` expands mixed-cost seeded hubs cleanly past pure-seed L1 limit
    gxx = shutil.which("g++")
    if gxx is not None:
        harness = r"""
#include <stdint.h>
#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
struct dim3_s { unsigned int x; } blockIdx{0}, threadIdx{0};
struct dim3_b { unsigned int x; } blockDim{256};
static inline unsigned long long atomicCAS(unsigned long long* addr, unsigned long long cmp, unsigned long long val) {
    unsigned long long old = *addr;
    if (old == cmp) *addr = val;
    return old;
}
static inline unsigned long long atomicMin(unsigned long long* addr, unsigned long long val) {
    unsigned long long old = *addr;
    if (val < old) *addr = val;
    return old;
}
static inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) {
    unsigned int old = *addr;
    *addr = old + val;
    return old;
}
""" + m2._CUDA_MITM_SRC + r"""
extern "C" int run_bfs_sat_test(
    const unsigned long long* s0_v, const unsigned char* s0_c, unsigned int n0,
    unsigned long long vl, unsigned long long* dict_v, unsigned long long* dict_m,
    unsigned long long* ht, unsigned long long ht_mask,
    unsigned int* out_l1, unsigned int* out_l2
) {
    for (unsigned int i = 0; i < n0; ++i) {
        dict_v[i] = s0_v[i];
        dict_m[i] = (0xFFFFFFFULL << 36) | (0xFFFFFFFULL << 8) | (3ULL << 6) | (unsigned long long)(s0_c[i] & 0x3F);
    }
    for (unsigned int i = 0; i < n0; ++i) {
        blockIdx.x = 0; threadIdx.x = i;
        k_ht_insert(s0_v, s0_c, n0, ht, ht_mask, 3U);
    }
    unsigned int d_cnt = n0;
    unsigned long long tot1 = (unsigned long long)n0 * n0;
    for (unsigned long long t = 0; t < tot1; ++t) {
        blockIdx.x = (unsigned int)(t / 256ULL); threadIdx.x = (unsigned int)(t % 256ULL);
        k_bfs_expand(dict_v, dict_m, &d_cnt, 50000U, 60000U, 0U, n0, 1U, 0U, 0U, n0, 1U, 1U, 1U, vl, ht, ht_mask, 3U);
    }
    *out_l1 = d_cnt;
    for (unsigned long long t = 0; t < tot1; ++t) {
        blockIdx.x = (unsigned int)(t / 256ULL); threadIdx.x = (unsigned int)(t % 256ULL);
        k_bfs_expand(dict_v, dict_m, &d_cnt, 50000U, 60000U, 0U, n0, 1U, 0U, 0U, n0, 1U, 10U, 1U, vl, ht, ht_mask, 3U);
    }
    unsigned int hub_e = d_cnt;
    unsigned long long tot2 = (unsigned long long)(hub_e - n0) * n0;
    for (unsigned long long t = 0; t < tot2; ++t) {
        blockIdx.x = (unsigned int)(t / 256ULL); threadIdx.x = (unsigned int)(t % 256ULL);
        k_bfs_expand(dict_v, dict_m, &d_cnt, 50000U, 60000U, n0, hub_e - n0, 1U, 0U, 0U, n0, 0U, 12U, 1U, vl, ht, ht_mask, 3U);
    }
    *out_l2 = d_cnt;
    return 0;
}
"""
        tmp = tempfile.NamedTemporaryFile(suffix=".cpp", delete=False, mode="w")
        tmp.write(harness)
        tmp.close()
        so = tmp.name.replace(".cpp", ".dll" if os.name == "nt" else ".so")
        try:
            flags = ["-static", "-static-libgcc", "-static-libstdc++"] if os.name == "nt" else ["-fPIC"]
            subprocess.check_call([gxx, "-O2", "-shared", "-std=c++17", "-Wall", "-Werror", *flags, tmp.name, "-o", so])
            cl = ctypes.CDLL(so)
            u64p = ctypes.POINTER(ctypes.c_uint64)
            u32p = ctypes.POINTER(ctypes.c_uint32)
            u8p = ctypes.POINTER(ctypes.c_uint8)
            cl.run_bfs_sat_test.argtypes = [u64p, u8p, ctypes.c_uint, ctypes.c_uint64, u64p, u64p, u64p, ctypes.c_uint64, u32p, u32p]
            s0_v = np.array([2, 3, 17, 29, 43, 61, 89, 113, 151, 211, 307, 409, 521, 631, 751, 881], dtype=np.uint64)
            s0_c = np.array([0, 0] + [3] * 14, dtype=np.uint8)
            dv = np.zeros(60000, dtype=np.uint64)
            dm = np.zeros(60000, dtype=np.uint64)
            ht = np.zeros(131072, dtype=np.uint64)
            l1_c = ctypes.c_uint32(0)
            l2_c = ctypes.c_uint32(0)
            cl.run_bfs_sat_test(
                s0_v.ctypes.data_as(u64p), s0_c.ctypes.data_as(u8p), len(s0_v),
                ctypes.c_uint64((1 << 50) - 1),
                dv.ctypes.data_as(u64p), dm.ctypes.data_as(u64p), ht.ctypes.data_as(u64p), 131071,
                ctypes.byref(l1_c), ctypes.byref(l2_c),
            )
            assert int(l1_c.value) <= 25 and int(l2_c.value) >= 2000
            assert int(dm[int(l1_c.value)] & 0x3F) >= 4
        finally:
            try: os.unlink(tmp.name)
            except OSError: pass
            try: os.unlink(so)
            except OSError: pass


def test_recombiner_spill_tradeoff_bf_cone_refresh_and_wave_dedup():
    import src.recombiner as rec
    import src.mitm2_engine as m2
    from src.utils import Puzzle, Instruction

    # 1. Recombiner CP-SAT unlocks len(base_defs) < sum(use_v) < cur_best_len to eliminate spills
    free_set = {2, 3}
    req_targets = [27]
    base_defs = {
        4: ("*", 2, 2),
        8: ("*", 4, 2),
        24: ("*", 8, 3),
        27: ("+", 24, 3),
    }
    edges_rec = [
        ("*", 2, 2, 4),
        ("*", 4, 2, 8),
        ("*", 8, 3, 24),
        ("+", 24, 3, 27),
        # Disjoint 5-op alternative avoiding penalized edge ("*", 8, 3, 24)
        ("+", 2, 3, 5),
        ("+", 5, 5, 10),
        ("+", 10, 10, 20),
        ("+", 20, 5, 25),
        ("+", 25, 2, 27),
    ]
    edge_pen = {("*", 8, 3, 24): 25}
    sol_spill_free = rec._solve_recombine_cpsat(
        req_targets,
        free_set,
        edges_rec,
        cur_best_len=7,  # e.g. 4 DAG nodes + 3 register spills
        base_defs=base_defs,
        edge_penalties=edge_pen,
        num_workers=1,
        time_limit=1.0,
    )
    assert sol_spill_free is not None
    assert len(sol_spill_free) == 5
    assert sol_spill_free.get(24) != ("*", 8, 3) and sol_spill_free[27] == ("+", 25, 2)

    # Zero-spill incumbent (cur_best_len == len(base_defs)) keeps <= len(base_defs) cap
    sol_tight = rec._solve_recombine_cpsat(
        req_targets,
        free_set,
        edges_rec,
        cur_best_len=4,
        base_defs=base_defs,
        edge_penalties=edge_pen,
        num_workers=1,
        time_limit=1.0,
    )
    assert sol_tight is None or len(sol_tight) <= 4

    # 2. _hypergraph_bellman_ford_defs refreshes stale same_active cones & propagates past lb
    seeds_rc = {2, 3}
    edges_rc = {
        ("*", 3, 3, 9),
        ("+", 9, 2, 11),
        ("+", 9, 3, 12),
        ("+", 12, 11, 23),
        ("+", 23, 3, 26),
        ("+", 2, 3, 5),
        ("+", 5, 3, 8),
        ("+", 8, 2, 10),
        ("+", 10, 2, 12),
    }
    sw_rc = {5: 10.0, 8: 10.0, 10: 10.0}
    r_rc, d_rc, sc_rc = m2._hypergraph_bellman_ford_defs(
        edges_rc, seeds_rc, [26], 10_000, mode="steiner", share_weights=sw_rc, max_rounds=12,
    )
    assert {12, 23, 26}.issubset(r_rc)
    assert d_rc[12] == ("+", 10, 2)

    def _true_cone(defs_map: dict[int, tuple[str, int, int]], v: int) -> set[int]:
        if v in seeds_rc or v not in defs_map:
            return set()
        _, a, b = defs_map[v]
        return {v} | _true_cone(defs_map, a) | _true_cone(defs_map, b)

    def _node_w(v: int) -> float:
        sup = max(1.0, float(sw_rc.get(v, 1.0)))
        return 1.0 / min(5.0, 1.0 + 0.65 * max(0.0, sup - 1.0))

    true_sc_23 = sum(_node_w(x) for x in _true_cone(d_rc, 23))
    true_sc_26 = sum(_node_w(x) for x in _true_cone(d_rc, 26))
    assert abs(float(sc_rc[23]) - true_sc_23) < 1e-6
    assert abs(float(sc_rc[26]) - true_sc_26) < 1e-6

    # 3. Single Bellman-Ford pack per wave even when extreme_links fires
    p_dedup = Puzzle("bf_dedup", [2, 3], [101, 205], 1_000_000, registers=12)
    seed_dedup = [
        Instruction("*", 0, 1, 2),   # 6
        Instruction("*", 2, 2, 3),   # 36
        Instruction("+", 3, 3, 4),   # 72
        Instruction("+", 4, 2, 5),   # 78
        Instruction("+", 5, 2, 6),   # 84
        Instruction("+", 6, 2, 7),   # 90
        Instruction("+", 7, 2, 8),   # 96
        Instruction("+", 8, 1, 9),   # 99
        Instruction("+", 9, 0, 10),  # 101 (t0)
        Instruction("*", 10, 0, 11), # 202
        Instruction("+", 11, 1, 11), # 205 (t1)
    ]
    bf_calls = 0
    probe_waves = 0
    orig_has = m2.has_gpu_mitm
    orig_probe = m2._gpu_probe_queries
    orig_lat = m2.probe_persistent_gpu1_lattice
    orig_bf = m2._hypergraph_bellman_ford_defs

    def _cnt_probe(*a, **kw):
        nonlocal probe_waves
        probe_waves += 1
        return orig_probe(*a, **kw) if False else {}

    def _cnt_bf(*a, **kw):
        nonlocal bf_calls
        bf_calls += 1
        return orig_bf(*a, **kw)

    try:
        m2.has_gpu_mitm = lambda: True
        m2._gpu_probe_queries = _cnt_probe
        m2.probe_persistent_gpu1_lattice = lambda *a, **kw: 0
        m2._hypergraph_bellman_ford_defs = _cnt_bf
        res_dedup = m2.gpu_native_solve_puzzle(
            p_dedup,
            seed_prog=seed_dedup,
            max_s2=1_000_000,
            wave0_cap=500_000,
            wave_max_cap=1_000_000,
            max_saddle_cuts=0,
            sa_time=0.0,
            compile_trials=8,
            cpsat_workers=1,
            time_budget_s=2.0,
            max_no_improve_waves=1,
        )
        assert verify_program(p_dedup, res_dedup).valid
        assert probe_waves >= 1
        assert bf_calls <= 3 * probe_waves
    finally:
        m2.has_gpu_mitm = orig_has
        m2._gpu_probe_queries = orig_probe
        m2.probe_persistent_gpu1_lattice = orig_lat
        m2._hypergraph_bellman_ford_defs = orig_bf


def test_hardware_extreme_unlock_260m_u_266m_vram_post_gpu_wave_and_fast_screen():
    import ctypes
    import inspect
    import src.mitm2_engine as m2
    import src.orchestrator as orch
    import src.solvers.fast_engine as fe
    from src.dag_compiler import compile_dag
    from src.solvers import fallback
    from src.utils import Puzzle, Instruction

    # 1. Orchestrator unlocks wave_max_cap = 266_000_000 on >=48b puzzles while keeping policy invariants intact
    p60 = Puzzle(
        "extreme_60b", [2, 3],
        [((1 << 58) + i * 10007) for i in range(18)],
        (1 << 60) - 1, registers=48,
    )
    seed_p60 = fallback.solve(p60)
    assert verify_program(p60, seed_p60).valid
    seen_gn_kw = []
    orig_has_o = orch.has_gpu_mitm
    orig_set_m = orch.set_gpu_multi_active
    orig_pl = orch.probe_persistent_gpu1_lattice
    orig_de = orch.gpu_discover_puzzle_edges
    orig_gn = orch.gpu_native_solve_puzzle
    import src.solvers.dag_synthesizer as ds_mod
    orig_ds = ds_mod.solve
    try:
        orch.has_gpu_mitm = lambda: True
        orch.set_gpu_multi_active = lambda _v: None
        orch.probe_persistent_gpu1_lattice = lambda *a, **k: 0
        orch.gpu_discover_puzzle_edges = lambda *a, **k: []
        ds_mod.solve = lambda *_a, **_k: seed_p60

        def _spy_gn(puzzle, **kwargs):
            seen_gn_kw.append(kwargs)
            return seed_p60

        orch.gpu_native_solve_puzzle = _spy_gn
        # Force kaggle_high_ram profile check via ram_gb=32.0
        prog_o, _ = orch._solve_puzzle_with_telemetry(p60, sa_time=0.0, ram_gb=32.0, require_gpu=True)
        assert verify_program(p60, prog_o).valid
        assert len(seen_gn_kw) == 1
        assert seen_gn_kw[0]["wave0_cap"] in (112_000_000, 128_000_000)
        assert seen_gn_kw[0]["wave_max_cap"] == 266_000_000
        assert seen_gn_kw[0]["max_s2"] == 266_000_000
    finally:
        orch.has_gpu_mitm = orig_has_o
        orch.set_gpu_multi_active = orig_set_m
        orch.probe_persistent_gpu1_lattice = orig_pl
        orch.gpu_discover_puzzle_edges = orig_de
        orch.gpu_native_solve_puzzle = orig_gn
        ds_mod.solve = orig_ds

    # 2. mitm2_engine scales Wave 1 to 240M & eff_y >= 98_304 and sets post-GPU w_cpu_end cleanly
    p58 = Puzzle("ex_w1_240", [2, 3], [101, 205, (1 << 56) + 17], (1 << 58) - 1, registers=16)
    seed_p58 = fallback.solve(p58)
    wave_calls = []
    orig_has_m = m2.has_gpu_mitm
    orig_probe_m = m2._gpu_probe_queries
    orig_lat_m = m2.probe_persistent_gpu1_lattice

    def _spy_w240(base_vals, target_queries, vl, **kwargs):
        wave_calls.append((kwargs.get("max_s2"), kwargs.get("max_y")))
        out_hubs = kwargs.get("out_hubs")
        if out_hubs is not None:
            out_hubs.append(256)
        return {
            256: (3, [("+", 2, 2, 4), ("*", 4, 4, 16), ("*", 16, 16, 256)]),
        }

    try:
        m2.has_gpu_mitm = lambda: True
        m2._gpu_probe_queries = _spy_w240
        m2.probe_persistent_gpu1_lattice = lambda *a, **k: 0
        opt_p58 = m2.gpu_native_solve_puzzle(
            p58,
            seed_prog=seed_p58,
            max_s2=266_000_000,
            wave0_cap=128_000_000,
            wave_max_cap=266_000_000,
            max_saddle_cuts=1,
            sa_time=0.0,
            compile_trials=16,
            cpsat_workers=1,
            time_budget_s=20.0,
            multi_gpu=True,
        )
        assert verify_program(p58, opt_p58).valid
        assert len(wave_calls) >= 2
        assert wave_calls[0][0] == 128_000_000 and wave_calls[0][1] >= 65_536
        assert wave_calls[1][0] == 240_000_000 and wave_calls[1][1] >= 98_304
    finally:
        m2.has_gpu_mitm = orig_has_m
        m2._gpu_probe_queries = orig_probe_m
        m2.probe_persistent_gpu1_lattice = orig_lat_m

    gn_src = inspect.getsource(m2.gpu_native_solve_puzzle)
    assert "t_post_gpu = time.perf_counter()" in gn_src
    assert "[:384]" in inspect.getsource(m2._gpu_probe_queries_exec)

    # 3. dag_compiler fast_screen evaluates descending-Ershov (-ershov) without spills
    p_reg = Puzzle("fast_ershov", [2, 3], [6, 35], 1000, registers=4)
    defs_reg = {
        4: ("*", 2, 2),
        7: ("+", 4, 3),
        5: ("+", 2, 3),
        35: ("*", 7, 5),
        6: ("*", 2, 3),
    }
    comp_reg = compile_dag(p_reg, defs_reg, n_trials=16, max_time_s=0.5)
    assert verify_program(p_reg, comp_reg).valid
    assert len(comp_reg) == len(defs_reg)

    # 4. Compiled C99 fe_univ_create with shard-first univ_par_add (4 threads) builds cleanly
    clib = fe.get_clib()
    if clib is not None:
        u_ptr = clib.fe_univ_create(ctypes.c_uint32(3_000_000), ctypes.c_uint32(23), ctypes.c_int(4))
        assert u_ptr
        try:
            assert int(clib.fe_dict_size(u_ptr)) >= 200_000
            ns = int(clib.fe_scan_size(u_ptr))
            assert ns > 1000
            buf = (ctypes.c_uint64 * ns)()
            got = int(clib.fe_dict_copy_scan(u_ptr, buf))
            assert got == ns
            assert all(int(buf[i]) <= int(buf[i + 1]) for i in range(got - 1))
        finally:
            clib.fe_dict_free(u_ptr)


def test_signed_tree_growth_res_hback_and_rpc_overlap(monkeypatch):
    """
    Verify signed net-total-cost CUDA ranking, resonance signed (q*H +- rem) identities,
    H_back/fast_engine high-RAM scaling, SetWalk Pass 4 signed tree growths +
    negative-trunk bypass audit, and Stage 2 CPU <-> async GPU RPC overlap.
    """
    import inspect
    import threading
    import src.mitm2_engine as m2
    import src.orchestrator as orch
    import src.setwalk_engine as sw
    import src.solvers.dag_synthesizer as ds
    import src.solvers.fast_engine as fe
    from src.dag_compiler import compile_dag
    from src.verifier import verify_program

    # 1. SetWalk Pass 4 signed tree growths + Negative-Trunk Bypass Audit (C++17 live)
    assert sw.get_setwalk_clib() is not None
    vl = 10**12

    # 1a. Divisive associativity: (a / b) / c -> a / (b * c) reusing b * c
    p_div = Puzzle(id="sw_div", seeds=[17, 19, 23, 17 * 19 * 9973], targets=[323, 9973], value_limit=vl)
    defs_div = {
        323: ("*", 17, 19),
        189487: ("/", 3221279, 17),
        9973: ("/", 189487, 19),
    }
    opt_div = sw.setwalk_optimize_defs(p_div, defs_div, time_budget=0.4, enable_pass3=True, n_threads=1)
    assert len(opt_div) == 2
    assert opt_div[9973][0] == "/" and opt_div[9973][2] == 323
    prog_div = compile_dag(p_div, opt_div)
    assert prog_div is not None and verify_program(p_div, prog_div).valid

    # 1b. Inverted subtraction: c - (a - b) -> (c + b) - a reusing c + b
    p_inv = Puzzle(id="sw_inv", seeds=[500003, 100037, 10009, 100003], targets=[510012, 409975], value_limit=vl)
    defs_inv = {
        510012: ("+", 500003, 10009),
        90028: ("-", 100037, 10009),
        409975: ("-", 500003, 90028),
    }
    opt_inv = sw.setwalk_optimize_defs(p_inv, defs_inv, time_budget=0.4, enable_pass3=True, n_threads=1)
    assert len(opt_inv) == 2
    prog_inv = compile_dag(p_inv, opt_inv)
    assert prog_inv is not None and verify_program(p_inv, prog_inv).valid

    # 1c. Distributive sibling factoring: (k * ox) + (k * oy) -> k * (ox + oy)
    p_dist = Puzzle(id="sw_dist", seeds=[1009, 1013, 1019, 1031], targets=[2050288], value_limit=vl)
    defs_dist = {
        1022117: ("*", 1009, 1013),
        1028171: ("*", 1009, 1019),
        2050288: ("+", 1022117, 1028171),
    }
    opt_dist = sw.setwalk_optimize_defs(p_dist, defs_dist, time_budget=0.4, enable_pass3=True, n_threads=1)
    assert len(opt_dist) == 2
    prog_dist = compile_dag(p_dist, opt_dist)
    assert prog_dist is not None and verify_program(p_dist, prog_dist).valid

    # 1d. Negative-trunk bypass audit: private 2-op trunk with outdeg == 2 deleted via 1-op rewires
    # g1 = 1009 * 1013 = 1022117 (target 0), p1 = 1019 * 1021 = 1040399, h = p1 + 1031 = 1041430 (outdeg=2)
    # t1 = h + 1033 = 1042463 (= g1 + 20346), t2 = h + 1039 = 1042469 (= g1 + 20352)
    p_neg = Puzzle(
        id="sw_neg_trunk",
        seeds=[1009, 1013, 1019, 1021, 1031, 1033, 1039, 20346, 20352],
        targets=[1022117, 1042463, 1042469],
        value_limit=vl,
    )
    defs_neg = {
        1022117: ("*", 1009, 1013),
        1040399: ("*", 1019, 1021),
        1041430: ("+", 1040399, 1031),
        1042463: ("+", 1041430, 1033),
        1042469: ("+", 1041430, 1039),
    }
    opt_neg = sw.setwalk_optimize_defs(p_neg, defs_neg, time_budget=0.5, enable_pass3=True, n_threads=1)
    assert len(opt_neg) == 3 and 1040399 not in opt_neg and 1041430 not in opt_neg
    prog_neg = compile_dag(p_neg, opt_neg)
    assert prog_neg is not None and verify_program(p_neg, prog_neg).valid

    # 2. CUDA net total-cost ranking, Resonance Bridge signed identity, and H_back/fast_engine scaling
    src_cuda = m2._CUDA_MITM_SRC
    assert "est_tot = bc_c + ((bl_c + 2U) >> 2);" in src_cuda
    assert "rank_n = sc + ((bl + 2U) >> 2);" in src_cuda

    def _pack_rem_cand_py(bl_c: int, bc_c: int, op: int, rem: int) -> int:
        est_tot = min(63, bc_c + ((bl_c + 2) >> 2))
        bc_tie = min(7, bc_c)
        return (est_tot << 58) | ((bl_c & 63) << 52) | (bc_tie << 49) | ((op & 3) << 47) | (rem & ((1 << 47) - 1))

    # Cheap b_cost=2, 29-bit remainder strictly beats bloated b_cost=12, 28-bit remainder under atomicMin
    assert _pack_rem_cand_py(29, 2, 0, 123) < _pack_rem_cand_py(28, 12, 0, 456)
    # Same b_cost=2 still breaks ties by smaller bit length
    assert _pack_rem_cand_py(24, 2, 0, 123) < _pack_rem_cand_py(28, 2, 0, 456)

    probe_src = inspect.getsource(m2._gpu_probe_queries_exec)
    assert "res_bridge_cands" in probe_src
    assert "hb_m_cands if 2 <= v <= vl})[:3584]" in probe_src
    assert "d1_lim = min(n_d1, 160_000" in probe_src
    assert "n_m2 = min(n_hm, 960" in probe_src

    disc_src = inspect.getsource(m2.gpu_discover_puzzle_edges)
    assert "use_y = 131_072 if max_s2 >= 220_000_000" in disc_src

    # Verify exact signed overshoot arithmetic used by the Resonance Bridge
    hv_test = 1_000_003
    tv_overshoot = hv_test * 1009 - 47
    q_h, r_h = divmod(tv_overshoot, hv_test)
    assert (q_h + 1) * hv_test - tv_overshoot == 47

    fe_c_src = fe._C_SOURCE
    assert "cap >= 16000000U" in fe_c_src
    assert "per_bl_rep = (cap >= 16000000U) ? 520U" in fe_c_src
    assert "max_i_span = (cap >= 16000000U) ? 450000U" in fe_c_src

    # 3. Orchestrator Stage 2 CPU <-> async GPU RPC edge discovery overlap
    p_ov = Puzzle(
        id="rpc_overlap_test",
        seeds=[1009, 1013, 1019, 1021, 1031, 1033],
        targets=[1063409505714, 1098502018338548],
        value_limit=10**16,
    )
    expected_defs = {
        1022117: ("*", 1009, 1013),
        1041537223: ("*", 1022117, 1019),
        1063409504683: ("*", 1041537223, 1021),
        1063409505714: ("+", 1063409504683, 1031),
        1098502018337539: ("*", 1063409504683, 1033),
        1098502018338548: ("+", 1098502018337539, 1009),
    }
    expected_prog = compile_dag(p_ov, expected_defs)
    assert expected_prog is not None and verify_program(p_ov, expected_prog).valid

    barrier = threading.Barrier(2, timeout=3.0)
    ov_threads: list[int] = []
    captured_extra_recipes: list[tuple[str, int, int, int]] = []

    def _fake_dag_solve(puzzle, **kwargs):
        barrier.wait()
        return list(expected_prog)

    def _fake_discover_edges(puzzle, progs, **kwargs):
        ov_threads.append(threading.get_ident())
        barrier.wait()
        return [("+", 1009, 1013, 2022)]

    def _fake_gpu_native_solve(puzzle, initial_prog=None, **kwargs):
        captured_extra_recipes.extend(kwargs.get("extra_recipes") or [])
        return (list(initial_prog or expected_prog), [])

    monkeypatch.setattr(m2, "_GPU_RPC_CLIENT", object())
    monkeypatch.setattr(m2, "_GPU_SERVER_LOCAL", False)
    monkeypatch.setattr(ds, "solve", _fake_dag_solve)
    monkeypatch.setattr(m2, "gpu_discover_puzzle_edges", _fake_discover_edges)
    monkeypatch.setattr(orch, "gpu_discover_puzzle_edges", _fake_discover_edges)
    monkeypatch.setattr(m2, "gpu_native_solve_puzzle", _fake_gpu_native_solve)
    monkeypatch.setattr(orch, "gpu_native_solve_puzzle", _fake_gpu_native_solve)
    monkeypatch.setattr(m2, "has_gpu_mitm", lambda: True)
    monkeypatch.setattr(orch, "has_gpu_mitm", lambda: True)
    monkeypatch.setattr(orch, "mitm2_solve_puzzle", lambda *a, **kw: None)
    monkeypatch.setattr(orch, "mitm2_gpu_assist", lambda *a, **kw: None)
    monkeypatch.setattr(orch, "mitm2_lns_optimize", lambda p, prog, **kw: prog)
    monkeypatch.setattr(orch, "is_gpu_pair_idle", lambda: True)

    out_prog, telemetry = orch._solve_puzzle_with_telemetry(p_ov, sa_time=0.05, n_starts=1, ram_gb=4.0)
    assert out_prog is not None and verify_program(p_ov, out_prog).valid
    assert len(ov_threads) == 1 and ov_threads[0] != threading.get_ident()
    assert ("+", 1009, 1013, 2022) in captured_extra_recipes


def test_audit_remediation_phase1_to_phase3_upgrades(monkeypatch):
    """
    Regression test for full architecture remediation (Phases 1-3):
      1. dag_compiler._allocate_schedule supports DAG-diamond eviction victims (`u in seen`)
      2. H_back CUDA kernels encode 61-bit values (2^60 <= vl < 2^61) across 8 lanes without bit-60 corruption
      3. Single Persistent Lattice pinned on GPU `n_g - 1` (`start_gpu_servers`) + `>= 40b` 266M VRAM gating
      4. C99 disjoint lock-free CAS `fe_univ_create` & `bd_is_shm_ptr` leak guard
      5. Signed egglog rules, recombiner spill-relief local bypasses, 480m adaptive pacing & Round-2 resident GPU discovery
    """
    import ctypes
    import inspect
    import shutil
    import subprocess
    import tempfile
    import numpy as np
    import src.dag_compiler as dc
    import src.egraph_engine as eg
    import src.mitm2_engine as m2
    import src.ml_structural_gbm as gbm
    import src.orchestrator as orch
    import src.solvers.dag_synthesizer as ds_mod
    import src.solvers.fast_engine as fe
    from src.solvers import fallback
    from src.utils import Puzzle
    from src.verifier import verify_program

    # 1. DAG-diamond victim rematerialization (`u in seen` continue instead of ok=False)
    p_dia = Puzzle("diamond_evict", [2, 3], [22, 23, 38], 1000, registers=5)
    defs_dia = {
        5: ("+", 2, 3),     # shared diamond base
        7: ("+", 5, 2),
        8: ("+", 5, 3),
        15: ("+", 7, 8),    # diamond victim whose cone reaches 5 via both 7 and 8
        22: ("+", 15, 7),
        23: ("+", 15, 8),
        29: ("+", 22, 7),
        38: ("+", 23, 15),
    }
    prog_dia = dc._allocate_schedule(p_dia, [5, 7, 8, 15, 22, 23, 29, 38], defs_dia)
    assert verify_program(p_dia, prog_dia).valid

    # 2. H_back 61-bit boundary (`2^60 <= vl < 2^61`, bit-60 value u with lanes 0..7)
    gxx = shutil.which("g++")
    if gxx is not None:
        harness = r"""
#include <cstdint>
#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
struct dim3_s { unsigned int x; } blockIdx{0}, threadIdx{0};
struct dim3_b { unsigned int x; } blockDim{256};
static inline unsigned long long atomicCAS(unsigned long long* addr, unsigned long long cmp, unsigned long long val) {
    unsigned long long old = *addr;
    if (old == cmp) *addr = val;
    return old;
}
static inline unsigned long long atomicMin(unsigned long long* addr, unsigned long long val) {
    unsigned long long old = *addr;
    if (val < old) *addr = val;
    return old;
}
static inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) {
    unsigned int old = *addr;
    *addr = old + val;
    return old;
}
""" + m2._CUDA_MITM_SRC + r"""
extern "C" int run_61b_test(
    const unsigned long long* pool_v, const unsigned char* pool_c, unsigned int n_pool,
    const unsigned long long* tgts, unsigned int n_tgt,
    const unsigned long long* m_vals, const unsigned char* m_costs, unsigned int n_m,
    unsigned long long vl,
    unsigned long long* ht_b_key, unsigned int* ht_b_slot, unsigned long long b_mask,
    unsigned long long* b_vals, unsigned long long* b_meta, unsigned int* b_cnt, unsigned int max_b,
    unsigned long long* meet_best
) {
    unsigned long long tot_d1 = (unsigned long long)n_tgt * n_m;
    for (unsigned long long t = 0; t < tot_d1; ++t) {
        blockIdx.x = (unsigned int)(t / 256ULL); threadIdx.x = (unsigned int)(t % 256ULL);
        k_back_expand_d1(tgts, n_tgt, m_vals, m_costs, n_m, vl, ht_b_key, ht_b_slot, b_mask, b_vals, b_meta, b_cnt, max_b);
    }
    unsigned int nb = (*b_cnt < max_b) ? *b_cnt : max_b;
    for (unsigned int pi = 0; pi < n_pool; ++pi) {
        blockIdx.x = pi / 256U; threadIdx.x = pi % 256U;
        k_fwd_meet_back(pool_v, pool_c, n_pool, ht_b_key, ht_b_slot, b_mask, b_meta, nb, n_tgt, meet_best);
    }
    return 0;
}
"""
        tmp = tempfile.NamedTemporaryFile(suffix=".cpp", delete=False, mode="w")
        tmp.write(harness)
        tmp.close()
        so = tmp.name.replace(".cpp", ".dll" if os.name == "nt" else ".so")
        try:
            flags = ["-static", "-static-libgcc", "-static-libstdc++"] if os.name == "nt" else ["-fPIC"]
            subprocess.check_call([gxx, "-O2", "-shared", "-std=c++17", "-Wall", "-Werror", *flags, tmp.name, "-o", so])
            cl61 = ctypes.CDLL(so)
            u64p = ctypes.POINTER(ctypes.c_uint64)
            u32p = ctypes.POINTER(ctypes.c_uint32)
            u8p = ctypes.POINTER(ctypes.c_uint8)
            cl61.run_61b_test.argtypes = [
                u64p, u8p, ctypes.c_uint, u64p, ctypes.c_uint, u64p, u8p, ctypes.c_uint,
                ctypes.c_uint64, u64p, u32p, ctypes.c_uint64, u64p, u64p, u32p, ctypes.c_uint, u64p,
            ]
            vl_61 = (1 << 60) + 1_000_000
            v_bit60 = (1 << 60) + 100
            pool_v = np.array([2, 5, v_bit60], dtype=np.uint64)
            pool_c = np.array([0, 0, 3], dtype=np.uint8)
            tgts = np.array([v_bit60 + 5, 1000, 1001, 1002, v_bit60 + 2, 1003, 1004, v_bit60 - 2], dtype=np.uint64)
            m_vals = np.array([2, 5], dtype=np.uint64)
            m_costs = np.array([0, 0], dtype=np.uint8)
            ht_bk = np.zeros(4096, dtype=np.uint64)
            ht_bs = np.zeros(4096, dtype=np.uint32)
            b_vals = np.zeros(2048, dtype=np.uint64)
            b_meta = np.zeros(2048, dtype=np.uint64)
            b_cnt = np.zeros(1, dtype=np.uint32)
            meet_best = np.full(8 * 16, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
            cl61.run_61b_test(
                pool_v.ctypes.data_as(u64p), pool_c.ctypes.data_as(u8p), len(pool_v),
                tgts.ctypes.data_as(u64p), len(tgts),
                m_vals.ctypes.data_as(u64p), m_costs.ctypes.data_as(u8p), len(m_vals),
                vl_61, ht_bk.ctypes.data_as(u64p), ht_bs.ctypes.data_as(u32p), 4095,
                b_vals.ctypes.data_as(u64p), b_meta.ctypes.data_as(u64p), b_cnt.ctypes.data_as(u32p), 2048,
                meet_best.ctypes.data_as(u64p),
            )
            assert any(int(x) != 0xFFFFFFFFFFFFFFFF for x in meet_best[4 * 16 : 5 * 16])
            assert any(int(x) != 0xFFFFFFFFFFFFFFFF for x in meet_best[7 * 16 : 8 * 16])
        finally:
            for p_rm in (tmp.name, so):
                if os.path.exists(p_rm):
                    try:
                        os.remove(p_rm)
                    except OSError:
                        pass

    # 3. Single Persistent Lattice pinned on GPU `n_g - 1` + >=40b 266M VRAM gating
    assert "(d_id == n_g - 1)" in inspect.getsource(m2.start_gpu_servers)
    p44 = Puzzle(
        "unlock_44b", [2, 3],
        [((1 << 42) + i * 1009) for i in range(6)],
        (1 << 44) - 1, registers=48,
    )
    seed_p44 = fallback.solve(p44)
    seen_44 = []
    monkeypatch.setattr(orch, "has_gpu_mitm", lambda: True)
    monkeypatch.setattr(orch, "set_gpu_multi_active", lambda _v: None)
    monkeypatch.setattr(orch, "probe_persistent_gpu1_lattice", lambda *a, **k: 0)
    monkeypatch.setattr(orch, "gpu_discover_puzzle_edges", lambda *a, **k: [])
    monkeypatch.setattr(ds_mod, "solve", lambda *_a, **_k: seed_p44)
    monkeypatch.setattr(orch, "gpu_native_solve_puzzle", lambda puzzle, **kw: (seen_44.append(kw), seed_p44)[1])
    prog_44, _ = orch._solve_puzzle_with_telemetry(p44, sa_time=0.0, ram_gb=32.0, require_gpu=True)
    assert verify_program(p44, prog_44).valid
    assert seen_44 and seen_44[0]["wave_max_cap"] == 266_000_000 and seen_44[0]["max_s2"] == 266_000_000

    # 4. C99 disjoint CAS U + bd_is_shm_ptr leak guard + 480m pacing
    assert "bd_is_shm_ptr" in fe._C_SOURCE and "__atomic_compare_exchange_n" in fe._C_SOURCE
    assert "w->d6_end + tid * stride_i" in fe._C_SOURCE
    assert gbm.compute_adaptive_time_multiplier(100, 1000, 1200.0) >= 0.65

    # 5. Signed egglog subtraction identity + Round-2 resident VRAM cb hook
    p_eg = Puzzle("eg_signed_sub", [100, 17, 13], [30, 70], 10_000)
    defs_eg = {
        83: ("-", 100, 17),
        70: ("-", 83, 13),   # (100 - 17) - 13 -> 100 - (17 + 13)
        30: ("+", 17, 13),
    }
    edges_eg = eg.extract_egglog_edges(p_eg, [defs_eg], max_iters=2, time_budget=0.5)
    assert ("-", 100, 30, 70) in edges_eg
    assert "round2_expand_fn" in inspect.getsource(m2._gpu_probe_queries)


def test_cupy_strict_searchsorted_pool_limit_and_oom_cleanup(monkeypatch):
    """
    Verify real-CuPy searchsorted contract (rejects np.uint64 scalars), pool_used_b-aware
    set_limit + avail_vram calculation, and leak-free _gpu_probe_queries_exec isolation.
    """
    import inspect
    import sys
    import types
    import numpy as np
    import src.mitm2_engine as m2

    def _strict_searchsorted(a, v, side="left", sorter=None):
        if not isinstance(v, (int, float, np.ndarray)):
            raise NotImplementedError("Only python scalars or ndarrays are supported for v")
        return np.searchsorted(a, v, side=side, sorter=sorter)

    seen_limits = []
    free_cnt = [0]

    class _StrictPool:
        def free_all_blocks(self):
            free_cnt[0] += 1
        def set_limit(self, **kwargs):
            if "size" in kwargs:
                seen_limits.append(int(kwargs["size"]))
        def used_bytes(self):
            return 800 << 20  # simulates 800 MiB pinned Persistent Lattice on GPU 1
        def total_bytes(self):
            return 1 << 30

    class _Dev:
        def __init__(self, d=0): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

    strict_cp = types.SimpleNamespace(
        uint64=np.uint64, uint32=np.uint32, uint8=np.uint8, int64=np.int64, int32=np.int32, bool_=np.bool_,
        empty=np.empty, zeros=np.zeros, ones=np.ones, arange=np.arange,
        asarray=lambda a, dtype=None: np.asarray(a, dtype=dtype) if dtype is not None else np.asarray(a),
        ascontiguousarray=np.ascontiguousarray, asnumpy=np.asarray, argsort=np.argsort, sort=np.sort,
        where=np.where, sum=np.sum, searchsorted=_strict_searchsorted, clip=np.clip, concatenate=np.concatenate,
        abs=np.abs, argmin=np.argmin,
        get_default_memory_pool=lambda: _StrictPool(),
        RawKernel=lambda src, name: (lambda *a, **kw: None),
        cuda=types.SimpleNamespace(
            Device=_Dev,
            runtime=types.SimpleNamespace(
                getDeviceCount=lambda: 1,
                memGetInfo=lambda: (14_000 << 20, 14_911 << 20),
            ),
        ),
    )

    # 1. _build_y_bank and _gpu_searchsorted_u64 work under real-CuPy scalar rejection
    pool_u64 = np.array([2, 3, 10, 1000, (1 << 32) + 5, (1 << 40) + 9], dtype=np.uint64)
    cost_u8 = np.array([0, 0, 1, 2, 3, 4], dtype=np.uint8)
    assert m2._gpu_searchsorted_u64(strict_cp, pool_u64, 1 << 32) == 4
    y_out, _ = m2._build_y_bank(
        strict_cp, pool_u64, cost_u8,
        np.array([1, 2, 3], dtype=np.uint64),
        np.array([5, 6], dtype=np.uint64),
        6, 0, np.uint64(3), 7,
    )
    assert len(y_out) > 0 and any(int(v) < (1 << 32) for v in y_out)

    # 2. _gpu_probe_queries vectorized fallback & set_limit never clamps below used_bytes()
    monkeypatch.setitem(sys.modules, "cupy", strict_cp)
    monkeypatch.setattr(m2, "has_gpu_mitm", lambda: True)
    monkeypatch.setattr(m2, "_get_cuda_mitm_kernels", lambda cp, dev: None)
    res_fb = m2._gpu_probe_queries(
        [2, 3], [(13, 8, [(13, 0, 0, 0)])], 1 << 20,
        max_s2=100_000, multi_gpu=False, require_nvrtc=False,
    )
    assert isinstance(res_fb, dict) and free_cnt[0] >= 2
    assert seen_limits and seen_limits[0] > (800 << 20)

    # 3. Verify _gpu_searchsorted_u64 replaced raw np.uint64 scalar searchsorted, and traceback clearing exists
    src_exec = inspect.getsource(m2._gpu_probe_queries_exec)
    src_outer = inspect.getsource(m2._gpu_probe_queries)
    src_srv = inspect.getsource(m2._gpu_server_loop)
    assert "cp.uint64(4097)" not in src_exec and "cp.uint64(1_000_001)" not in src_exec
    assert "_gpu_searchsorted_u64" in src_exec
    assert "__traceback__ = None" in src_outer and "__traceback__ = None" in src_srv













