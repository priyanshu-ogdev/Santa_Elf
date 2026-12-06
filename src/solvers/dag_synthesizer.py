"""
src/solvers/dag_synthesizer.py
Multi-engine shared-DAG solver for the Santa 2026 Elf Calculator.

Combines five complementary synthesis engines over a shared value DAG:
  1. Exact Dictionary & Active-DAG 0/1-op lookup (via C99/Python DictEngine)
  2. Smooth-Neighbor factoring (t +- 28, seeds, 2^k) + bounded Pollard Rho +
     Byte-Pair Encoding (BPE) factor-multiset CSE across targets
  3. Target-to-Target Anchor quotients & rational-ratio latent common roots
  4. Recursive Two-Pointer Product Residual (depth <= 2) + Scaled 20-bit Split
  5. Multi-Radix Horner (B in {8, 10, 12, 16, 32, 64}) & Squaring-Backbone NAF ceiling

Optimization stages:
  - Multi-ordering initial DAG construction (scoring strictly by true marginal
    added DAG nodes beyond the already-selected DAG)
  - Monotone Rip-and-Reroute iterative refinement across targets
  - Optional tight bounded SciPy HiGHS MILP polish (skipped gracefully if unavailable)
  - Sethi-Ullman / Subtree-Affinity 48-register compilation (`compile_dag`)
"""
from __future__ import annotations
import bisect
import math
import os
import time
from collections import Counter, defaultdict
from typing import Optional

from src.utils import Puzzle, Instruction, apply_op, diag_info, diag_warn, iround_div, record_stage_time
from src.solvers.fast_engine import DictEngine
from src.dag_compiler import (
    compile_dag,
    _extract_needed_subgraph,
    _compute_heights,
    _compute_ershov,
    _schedule_min_live_beam,
    _allocate_schedule,
)
from src.ml_ranker import (
    score_recipe_delta,
    score_future_delta,
    score_future_delta_batch,
    compute_puzzle_affinity,
)
from src.ml_tree_policy import predict_remaining_steps
from src.solvers.range_tree import macro_range_decision_tree, find_cluster_vtree_recipes, find_gauss_bridge_recipes
from src.egraph_engine import egraph_compress_defs


# ---------------------------------------------------------------------------
# Primes & Fast Hybrid Factoring (Trial <= 2000 + Miller-Rabin + Pollard Rho)
# ---------------------------------------------------------------------------

def _sieve_primes(limit: int) -> list[int]:
    sieve = bytearray([1]) * (limit + 1)
    sieve[0] = sieve[1] = 0
    for i in range(2, int(math.isqrt(limit)) + 1):
        if sieve[i]:
            sieve[i * i :: i] = bytearray(len(sieve[i * i :: i]))
    return [i for i, v in enumerate(sieve) if v]


_SMALL_PRIMES = _sieve_primes(2000)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_rho(n: int) -> int:
    if n % 2 == 0:
        return 2
    for c in (1, 2, 3):
        x = y = 2
        d = 1
        steps = 0
        while d == 1 and steps < 2500:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
            steps += 1
        if 1 < d < n:
            return d
    return n


def _factor_hybrid(n: int, rho_limit: int = 10**11) -> tuple[list[int], int]:
    """
    Factor `n` using primes <= 2000 plus bounded Pollard's Rho up to `rho_limit`.
    Returns (list_of_small_or_medium_factors, remaining_unfactored).
    """
    facs: list[int] = []
    for p in _SMALL_PRIMES:
        if p * p > n:
            if 1 < n <= (1 << 25):
                facs.append(n)
                n = 1
            break
        while n % p == 0:
            facs.append(p)
            n //= p

    if 1 < n <= rho_limit:
        stk = [n]
        rem_out = 1
        while stk:
            m = stk.pop()
            if m <= 1:
                continue
            if m <= (1 << 24) or _is_prime(m):
                if m <= (1 << 24):
                    facs.append(m)
                else:
                    rem_out *= m
            else:
                d = _pollard_rho(m)
                if d == m:
                    rem_out *= m
                else:
                    stk.append(d)
                    stk.append(m // d)
        return facs, rem_out
    return facs, n


# ---------------------------------------------------------------------------
# Value-Level Helpers: Sub-DAG Extraction + NAF + Radix Horner
# ---------------------------------------------------------------------------

def _get_static_subdag(
    root: int,
    de: DictEngine,
) -> Optional[tuple[frozenset[int], dict[int, tuple[str, int, int]]]]:
    """Cache full downward dictionary DAG from `root` to seeds (keyed by univ state)."""
    has_u = de.univ_ctx is not None
    caches = getattr(de, "_static_subdag_caches", None)
    if caches is None:
        caches = {False: {}, True: {}}
        setattr(de, "_static_subdag_caches", caches)
    scache = caches[has_u]
    hit = scache.get(root)
    if hit is not None:
        return hit
    seeds = de.seeds_set
    if root in seeds:
        entry = (frozenset(), {})
        if len(scache) < 32768:
            scache[root] = entry
        return entry
    edges: dict[int, tuple[str, int, int]] = {}
    stk = [root]
    while stk:
        u = stk.pop()
        if u in seeds or u in edges:
            continue
        if len(edges) >= 128:
            return None
        ddef = de.get_dict_def(u)
        if ddef is None:
            return None
        op, a, b = ddef
        edges[u] = (op, a, b)
        if a not in seeds and a not in edges:
            stk.append(a)
        if b not in seeds and b not in edges:
            stk.append(b)
    entry = (frozenset(edges.keys()), edges)
    if len(scache) < 32768:
        scache[root] = entry
    return entry


def _sub_dag_new_nodes(
    ops_list: list[tuple[str, int, int, int]],
    active_defs: dict[int, tuple[str, int, int]],
    de: DictEngine,
    *,
    max_nodes: int = 1_000_000,
) -> Optional[dict[int, tuple[str, int, int]]]:
    """
    Resolve missing ancestors from `de` (dictionary) beyond `active_defs`.
    Returns `{v: (op, a, b)}` of newly required nodes, or None if invalid/cyclic/over limit.
    """
    added: dict[int, tuple[str, int, int]] = {}
    vl = de.vl
    seeds = de.seeds_set
    node_cache = de._node_cache
    get_def = de.get_dict_def

    if len(ops_list) == 1:
        op0, a0, b0, r0 = ops_list[0]
        if op0 == "+":
            ok_v = (a0 + b0 == r0)
        elif op0 == "*":
            ok_v = (a0 * b0 == r0)
        elif op0 == "-":
            ok_v = (a0 - b0 == r0)
        elif op0 == "/":
            ok_v = (b0 > 0 and a0 % b0 == 0 and a0 // b0 == r0)
        else:
            ok_v = (apply_op(op0, a0, b0, vl) == r0)
        if not ok_v or r0 <= 0 or r0 > vl:
            return None
        added[r0] = (op0, a0, b0)
        need_a = a0 not in seeds and a0 not in active_defs
        need_b = b0 not in seeds and b0 not in active_defs and b0 != a0
        if (need_a and a0 == r0) or (need_b and b0 == r0):
            return None
        if not need_a and not need_b:
            return added

        # Probe pre-cached static dictionary subtrees (fast path + partial-overlap static dict walk)
        caches = getattr(de, "_static_subdag_caches", None)
        if caches is not None:
            scache = caches[de.univ_ctx is not None]
            ea = scache.get(a0) if need_a else (frozenset(), {})
            eb = scache.get(b0) if need_b else (frozenset(), {})
            if ea is not None and eb is not None:
                na, ma = ea
                nb, mb = eb
                if na.isdisjoint(active_defs) and nb.isdisjoint(active_defs):
                    if r0 in na or r0 in nb:
                        return None
                    if 1 + len(ma) + len(mb) <= max_nodes:
                        added.update(ma)
                        added.update(mb)
                        return added
                else:
                    # Pure Python walk inside cached static subtrees without crossing ctypes/get_dict_def
                    stk_c: list[int] = []
                    if need_a:
                        stk_c.append(a0)
                    if need_b:
                        stk_c.append(b0)
                    while stk_c:
                        u = stk_c.pop()
                        if u in added or u in active_defs or u in seeds:
                            continue
                        if len(added) >= max_nodes:
                            return None
                        ddef = ma.get(u) or mb.get(u)
                        if ddef is None:
                            ddef = node_cache.get(u)
                            if ddef is None and u not in node_cache:
                                ddef = get_def(u)
                        if ddef is None:
                            return None
                        op, a, b = ddef
                        if a == r0 or b == r0:
                            return None
                        added[u] = ddef
                        if a not in seeds and a not in active_defs and a not in added:
                            stk_c.append(a)
                        if b not in seeds and b not in active_defs and b not in added:
                            stk_c.append(b)
                    return added

        stk: list[int] = []
        if need_a:
            stk.append(a0)
        if need_b:
            stk.append(b0)
        while stk:
            u = stk.pop()
            if u in added:
                continue
            if len(added) >= max_nodes:
                return None
            ddef = node_cache.get(u)
            if ddef is None and u not in node_cache:
                ddef = get_def(u)
            if ddef is None:
                return None
            op, a, b = ddef
            if a == r0 or b == r0:
                return None
            added[u] = ddef
            if a not in seeds and a not in active_defs and a not in added:
                stk.append(a)
            if b not in seeds and b not in active_defs and b not in added:
                stk.append(b)
        if max_nodes >= 20 and len(added) <= 96:
            if need_a:
                _get_static_subdag(a0, de)
            if need_b:
                _get_static_subdag(b0, de)
        return added

    local_edges: dict[int, tuple[str, int, int]] = {}
    stk = []
    # Validate ops_list inline & verify local_edges topological acyclicity in O(|ops_list|)
    local_topo_ok = True
    for op, a, b, res in ops_list:
        if res <= 0 or res > vl:
            return None
        if op == "+":
            ok_v = (a + b == res)
        elif op == "*":
            ok_v = (a * b == res)
        elif op == "-":
            ok_v = (a - b == res)
        elif op == "/":
            ok_v = (b > 0 and a % b == 0 and a // b == res)
        else:
            ok_v = (apply_op(op, a, b, vl) == res)
        if not ok_v:
            return None
        if a == res or b == res:
            return None
        local_edges[res] = (op, a, b)

    # Check if local_edges references appear bottom-up cleanly and collect external roots
    seen_loc: set[int] = set()
    ext_roots: list[int] = []
    for _, a, b, res in ops_list:
        if a in local_edges and a not in seen_loc:
            local_topo_ok = False
        if b in local_edges and b not in seen_loc:
            local_topo_ok = False
        seen_loc.add(res)
        if res not in active_defs and res not in seeds:
            stk.append(res)
        if a not in local_edges and a not in seeds and a not in active_defs:
            stk.append(a)
            ext_roots.append(a)
        if b not in local_edges and b not in seeds and b not in active_defs and b != a:
            stk.append(b)
            ext_roots.append(b)

    touches_local = False
    caches = getattr(de, "_static_subdag_caches", None)
    if caches is not None and ext_roots and max_nodes >= len(local_edges):
        scache = caches[de.univ_ctx is not None]
        # Pre-resolve non-local external roots from cached static dict subtrees when disjoint
        cached_maps: list[dict[int, tuple[str, int, int]]] = []
        unresolved: list[int] = []
        for r_ext in ext_roots:
            er = scache.get(r_ext)
            if er is not None:
                nr_set, mr_map = er
                if nr_set.isdisjoint(local_edges) and nr_set.isdisjoint(active_defs):
                    cached_maps.append(mr_map)
                    continue
            unresolved.append(r_ext)
        if cached_maps and not unresolved:
            for k_r, v_r in local_edges.items():
                if k_r not in active_defs and k_r not in seeds:
                    added[k_r] = v_r
            for mr_map in cached_maps:
                added.update(mr_map)
            if len(added) > max_nodes:
                return None
            if local_topo_ok:
                return added
            stk = []

    while stk:
        u = stk.pop()
        if u in added:
            continue
        if len(added) >= max_nodes:
            return None
        ddef = local_edges.get(u)
        if ddef is None:
            ddef = node_cache.get(u)
            if ddef is None and u not in node_cache:
                ddef = get_def(u)
            if ddef is None:
                return None
            op, a, b = ddef
            if a in local_edges or b in local_edges:
                touches_local = True
        else:
            op, a, b = ddef
        added[u] = ddef
        if a not in seeds and a not in active_defs and a not in added:
            stk.append(a)
        if b not in seeds and b not in active_defs and b not in added:
            stk.append(b)

    # Since de's internal dictionary graph is strictly acyclic by construction cost,
    # a cycle in `added` can ONLY exist if `local_edges` itself isn't topo-ordered
    # or a dictionary ancestor loops back into `local_edges`.
    if local_topo_ok and not touches_local:
        return added

    # Strict cycle check within `added`
    state: dict[int, int] = {}
    for start in added:
        if start in state:
            continue
        path_stk = [(start, 0)]
        while path_stk:
            node, ph = path_stk.pop()
            if node not in added:
                continue
            if ph == 0:
                st = state.get(node)
                if st == 1:
                    continue
                if st == 0:
                    return None
                state[node] = 0
                path_stk.append((node, 1))
                _, pa, pb = added[node]
                if pa in added:
                    path_stk.append((pa, 0))
                if pb in added and pb != pa:
                    path_stk.append((pb, 0))
            else:
                state[node] = 1
    return added


def _naf_ops(x: int, vl: int, powers: set[int]) -> list[tuple[str, int, int, int]]:
    """Build `x` as signed sum/diff of powers of 2 from `powers` (binary fallback if needed)."""
    if x <= 0:
        return []
    terms: list[tuple[int, int]] = []
    n = x
    pos = 0
    while n > 0:
        if n & 1:
            d = 2 - (n & 3)
            n -= d
            terms.append((pos, d))
        n >>= 1
        pos += 1
    top_pwr = 1 << terms[-1][0]
    if top_pwr > vl or top_pwr not in powers:
        terms = [(i, 1) for i in range(x.bit_length()) if (x >> i) & 1]
    if (1 << terms[-1][0]) not in powers:
        return []
    ops: list[tuple[str, int, int, int]] = []
    acc = 1 << terms[-1][0]
    for pos, sgn in reversed(terms[:-1]):
        pwr = 1 << pos
        if pwr not in powers:
            return []
        nxt = acc + pwr if sgn > 0 else acc - pwr
        if nxt <= 0 or nxt > vl:
            return []
        ops.append(("+" if sgn > 0 else "-", acc, pwr, nxt))
        acc = nxt
    return ops if acc == x else []


def _radix_horner_ops(x: int, B: int, de: DictEngine) -> list[tuple[str, int, int, int]]:
    """Build `x` via signed-digit Horner in base B using digits already in `de`."""
    vl = de.vl
    if x <= B or not de.has(B):
        return []
    half = B // 2
    digits: list[int] = []
    n = x
    while n > 0:
        r = n % B
        if r > half:
            r -= B
        digits.append(r)
        n = (n - r) // B
    msb = list(reversed(digits))
    if not msb or msb[0] <= 0:
        return []
    acc = msb[0]
    if acc not in de.seeds_set and not de.has(acc):
        return []
    ops: list[tuple[str, int, int, int]] = []
    for d in msb[1:]:
        nxt = acc * B
        if nxt > vl:
            return []
        ops.append(("*", acc, B, nxt))
        acc = nxt
        if d > 0:
            if d not in de.seeds_set and not de.has(d):
                return []
            nxt2 = acc + d
            if nxt2 > vl:
                return []
            ops.append(("+", acc, d, nxt2))
            acc = nxt2
        elif d < 0:
            ad = -d
            if ad not in de.seeds_set and not de.has(ad):
                return []
            if acc <= ad:
                return []
            nxt2 = acc - ad
            ops.append(("-", acc, ad, nxt2))
            acc = nxt2
    return ops if acc == x else []


# ---------------------------------------------------------------------------
# Smooth-Neighbor + Byte-Pair Encoding (BPE) Prime-Multiset CSE
# ---------------------------------------------------------------------------

def _trace_bpe_factor_chain(
    counts: Counter[int],
    rem: int,
    k: int,
    cand: int,
    tgt: int,
    de: DictEngine,
    *,
    expand_powers: bool,
) -> Optional[tuple[Counter[int], list[tuple[str, int, int, int]]]]:
    """Build verified factor-chain operations and initial multiset over prime powers or prime atoms."""
    vl = de.vl
    parts: list[int] = []
    ops: list[tuple[str, int, int, int]] = []
    seen_vals: set[int] = set(de.seeds_set)
    seen_ops: set[tuple[str, int, int, int]] = set()

    def _emit(op_s: str, va: int, vb: int, res_v: int) -> None:
        ed = (op_s, va, vb, res_v)
        if res_v not in seen_vals and ed not in seen_ops:
            seen_ops.add(ed)
            seen_vals.add(res_v)
            ops.append(ed)

    def _ensure_atom(val: int) -> bool:
        if val <= 1 or val in seen_vals or de.has(val):
            seen_vals.add(val)
            return True
        tp_p = de.two_pointer(val, K=3, fast=True) if val.bit_length() >= 14 else []
        for d1p, d2p, pp, gp, sgp in tp_p:
            if gp == 0:
                _emit("*", d1p, d2p, pp)
                return True
            if gp in de.seeds_set or de.has(gp):
                if not de.has(pp):
                    _emit("*", d1p, d2p, pp)
                _emit("+" if sgp == 1 else "-", pp, gp, val)
                return True
        np_ops = _naf_ops(val, vl, de.powers)
        if not np_ops:
            return False
        for op_n, an, bn, rn in np_ops:
            _emit(op_n, an, bn, rn)
        return val in seen_vals

    ms: Counter[int] = Counter()
    for p, e in counts.items():
        if not _ensure_atom(p):
            return None
        if not expand_powers:
            pe = p ** e
            if pe > vl:
                return None
            if not de.has(pe) and e > 1:
                res_p: Optional[int] = None
                base = p
                kk = e
                while kk > 0:
                    if kk & 1:
                        if res_p is None:
                            res_p = base
                        else:
                            nv = res_p * base
                            if nv > vl:
                                return None
                            if not de.has(nv):
                                _emit("*", res_p, base, nv)
                            res_p = nv
                    kk >>= 1
                    if kk > 0:
                        nb = base * base
                        if nb > vl:
                            return None
                        if not de.has(nb):
                            _emit("*", base, base, nb)
                        base = nb
            parts.append(pe)
        else:
            ms[p] += e
    if not parts and not ms:
        return None
    if rem > 1:
        if not _ensure_atom(rem):
            return None
        if expand_powers:
            ms[rem] += 1
        else:
            parts.append(rem)
    if not expand_powers:
        ms = Counter(parts)
    if k != 0 and abs(k) not in seen_vals and not de.has(abs(k)):
        return None
    return ms, ops


def _run_bpe_over_multisets(
    entries: list[tuple[int, int, int, Counter[int], list[tuple[str, int, int, int]]]],
    de: DictEngine,
    *,
    max_merges: int = 28,
) -> dict[int, list[list[tuple[str, int, int, int]]]]:
    """
    Shared Byte-Pair Encoding CSE over factor multisets weighted by DISTINCT target count
    so intermediate products/squares are only hoisted when shared across >= 2 targets.
    """
    vl = de.vl
    multisets: list[Counter[int]] = [e[3].copy() for e in entries]
    bpe_ops: dict[int, tuple[str, int, int, int]] = {}
    for _ in range(max_merges):
        pair_targets: dict[tuple[int, int], set[int]] = defaultdict(set)
        pair_uses: Counter[tuple[int, int]] = Counter()
        for (tgt, _, _, _, _), ms in zip(entries, multisets):
            elems = sorted(ms.keys())
            for i, a in enumerate(elems):
                if ms[a] >= 2 and a * a <= vl:
                    pair_targets[(a, a)].add(tgt)
                    pair_uses[(a, a)] += ms[a] // 2
                for b in elems[i + 1 :]:
                    if a * b <= vl:
                        pair_targets[(a, b)].add(tgt)
                        pair_uses[(a, b)] += min(ms[a], ms[b])
        if not pair_targets:
            break
        best_pair = max(pair_targets.keys(), key=lambda pr: (len(pair_targets[pr]), pair_uses[pr], -pr[0], -pr[1]))
        if len(pair_targets[best_pair]) < 2:
            break
        pa, pb = best_pair
        merged = pa * pb
        if merged in bpe_ops:
            break
        bpe_ops[merged] = ("*", pa, pb, merged)
        for ms in multisets:
            if pa == pb:
                c = ms[pa] // 2
                if c > 0:
                    ms[pa] -= 2 * c
                    if ms[pa] == 0:
                        del ms[pa]
                    ms[merged] += c
            elif ms[pa] > 0 and ms[pb] > 0:
                c = min(ms[pa], ms[pb])
                ms[pa] -= c
                ms[pb] -= c
                if ms[pa] == 0:
                    del ms[pa]
                if ms[pb] == 0:
                    del ms[pb]
                ms[merged] += c

    out: dict[int, list[list[tuple[str, int, int, int]]]] = defaultdict(list)
    for (t, k, cand, _, base_ops), ms in zip(entries, multisets):
        ops = list(base_ops)
        flat: list[int] = []
        seen_b: set[int] = set()
        for val, cnt in sorted(ms.items()):
            flat.extend([val] * cnt)
            stk = [val]
            while stk:
                u = stk.pop()
                if u in seen_b or u not in bpe_ops:
                    continue
                seen_b.add(u)
                op_e = bpe_ops[u]
                ops.append(op_e)
                stk.append(op_e[1])
                stk.append(op_e[2])
        if not flat:
            continue
        flat.sort()
        acc = flat[0]
        ok = True
        for f in flat[1:]:
            nv = acc * f
            if nv > vl:
                ok = False
                break
            ops.append(("*", acc, f, nv))
            acc = nv
        if ok and acc == cand:
            if k != 0:
                ops.append(("-" if k > 0 else "+", cand, abs(k), t))
            elif not ops and de.has(t):
                ddef = de.get_dict_def(t)
                if ddef is not None:
                    ops.append((ddef[0], ddef[1], ddef[2], t))
            if ops:
                out[t].append(ops)
    return out


def _precompute_smooth_bpe(
    targets: list[int], de: DictEngine, *, deadline: Optional[float] = None,
) -> dict[int, list[list[tuple[str, int, int, int]]]]:
    """
    Find smooth-neighbor factorizations (`t + k` with C99-screened shifts |k|<=off_lim
    plus seeds) and run both power-level BPE and Prime-Level Vectorial Addition Chain BPE
    so multiplicative & shared targets reuse common intermediate powers and prime blocks.
    """
    vl = de.vl
    off_lim = int(de.profile.get("smooth_offset_lim", 64))
    raw_k = [0]
    for d in range(1, off_lim + 1):
        if d in de.seeds_set or de.has(d):
            raw_k.extend([d, -d])
    for s in de.seeds:
        if s > off_lim:
            raw_k.extend([s, -s])

    target_cands: dict[int, list[tuple[int, int, Counter[int], int]]] = defaultdict(list)
    must_k = [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5] + [
        kv for s in de.seeds for kv in (s, -s) if s > off_lim
    ]
    rem_lim = min(vl, 1 << 34)
    for t in targets[:48]:
        if deadline is not None and time.monotonic() >= deadline:
            break
        screened = de.screen_smooth_offsets(t, raw_k, _SMALL_PRIMES, top_m=18)
        k_short = list(must_k)
        for kv in screened:
            if kv not in must_k:
                k_short.append(kv)
        cands = []
        seen_k = set()
        for k in k_short:
            if k in seen_k:
                continue
            seen_k.add(k)
            cand = t + k
            if cand <= 0 or cand > vl:
                continue
            if k != 0 and abs(k) not in de.seeds_set and not de.has(abs(k)):
                continue
            facs, rem = _factor_hybrid(cand)
            if rem > 1 and rem not in de.seeds_set and not de.has(rem) and rem > rem_lim:
                continue
            if rem == 1 or rem in de.seeds_set:
                rem_c = 0
            else:
                dc = de.lookup_cost(rem)
                rem_c = dc if dc < 99 else (rem.bit_length() // 3 + 3)
            fac_c = 0
            for fp in facs:
                if fp <= 2000 or fp in de.seeds_set:
                    fac_c += 1
                else:
                    dfc = de.lookup_cost(fp)
                    fac_c += dfc if dfc < 99 else (fp.bit_length() // 3 + 3)
            sc = fac_c + rem_c + (0 if k == 0 else 1)
            cands.append((sc, k, cand, Counter(facs), rem))
        if not cands:
            continue
        cands.sort(key=lambda x: x[0])
        for _, k, cand, fcounts, rem in cands[:2]:
            target_cands[t].append((k, cand, fcounts, rem))

    entries_pow: list[tuple[int, int, int, Counter[int], list[tuple[str, int, int, int]]]] = []
    entries_vec: list[tuple[int, int, int, Counter[int], list[tuple[str, int, int, int]]]] = []
    for t, clist in target_cands.items():
        for ci, (k, cand, fcounts, rem) in enumerate(clist):
            tr_p = _trace_bpe_factor_chain(fcounts, rem, k, cand, t, de, expand_powers=False)
            if tr_p is not None:
                entries_pow.append((t, k, cand, tr_p[0], tr_p[1]))
            if ci == 0 and (sum(fcounts.values()) >= 3 or any(ev >= 2 for ev in fcounts.values())):
                tr_v = _trace_bpe_factor_chain(fcounts, rem, k, cand, t, de, expand_powers=True)
                if tr_v is not None:
                    entries_vec.append((t, k, cand, tr_v[0], tr_v[1]))

    out = _run_bpe_over_multisets(entries_pow, de, max_merges=25)
    if len(entries_vec) >= 2:
        out_vec = _run_bpe_over_multisets(entries_vec, de, max_merges=32)
        for t, ops_list in out_vec.items():
            seen_ops = {tuple(op_seq) for op_seq in out[t]}
            for op_seq in ops_list:
                if tuple(op_seq) not in seen_ops:
                    out[t].append(op_seq)
    return out


# ---------------------------------------------------------------------------
# Latent Common Root Discovery & Global Joint Trunk / Anchor Matrix Solver
# ---------------------------------------------------------------------------

def _discover_latent_roots(targets: list[int], vl: int) -> list[int]:
    """
    Discover high-leverage shared roots H across ALL target pairs:
      1. Common nontrivial GCDs `gcd(A +- k1, B +- k2) > 100` (weighted by bit-savings).
      2. Constant-shift-invariant difference GCDs `gcd(T_j - T_i, T_l - T_k) > 100`
         so affine trunks `T_i = a_i*H + C` recover H regardless of C.
      3. Deep CF rational convergents `B/A ≈ p/q` (q <= 4096) with multi-target consensus.
      4. Near-square integer trunk roots `isqrt(A)`.
    """
    roots: Counter[int] = Counter()
    ts = sorted(targets)
    n_t = len(ts)
    cf_cands: set[int] = set()

    for i, A in enumerate(ts):
        if A <= 200:
            continue
        r_sq = math.isqrt(A)
        if r_sq > 100 and abs(A - r_sq * r_sq) <= max(65536, A >> 16):
            roots[r_sq] += max(2, r_sq.bit_length() // 3)
        for B in ts[i + 1 : n_t]:
            g0 = math.gcd(A, B)
            if 100 < g0 < A:
                roots[g0] += max(4, g0.bit_length())
            for off_a in (-2, -1, 0, 1, 2):
                for off_b in (-2, -1, 0, 1, 2):
                    if off_a == 0 and off_b == 0:
                        continue
                    ga = math.gcd(A + off_a, B + off_b)
                    if 100 < ga < A:
                        roots[ga] += max(2, ga.bit_length() // 2)
            for k_eq in (-16, -12, -8, -7, -6, -5, -4, -3, 3, 4, 5, 6, 7, 8, 12, 16):
                ga = math.gcd(A + k_eq, B + k_eq)
                if 100 < ga < A:
                    roots[ga] += max(2, ga.bit_length() // 2)
            if B > A and (len(cf_cands) < 160):
                x, y = B, A
                p0, p1 = 0, 1
                q0, q1 = 1, 0
                while y > 0:
                    qt = x // y
                    p2, q2 = qt * p1 + p0, qt * q1 + q0
                    if q2 > 4096:
                        break
                    p0, p1 = p1, p2
                    q0, q1 = q1, q2
                    x, y = y, x - qt * y
                    if q1 >= 2 and p1 > q1 and p1 <= 250 and q1 <= 64:
                        # Accept complexity-gated perturbed rational pairs (rel_err <= 0.5%)
                        rel_ok = abs(q1 * B - p1 * A) * 200 <= q1 * B
                        strict_ok = (p1 <= 32 and q1 <= 16) or (q1 <= 6 and p1 <= 250) or (min(p1, q1) <= 3)
                        if rel_ok and strict_ok:
                            H = (A + (q1 >> 1)) // q1
                            if 200 < H <= vl // 2 and q1 * H <= vl and p1 * H <= vl:
                                cf_cands.add(H)
            # Also scan small denominators q1 in 2..12 explicitly when CF stops early on medium drift
            if B > A and len(cf_cands) < 420:
                for q1_d in range(2, 13):
                    p1_d = (q1_d * B + (A >> 1)) // A
                    if p1_d > 250 or p1_d <= q1_d or math.gcd(p1_d, q1_d) != 1:
                        continue
                    if abs(q1_d * B - p1_d * A) * 250 <= q1_d * B:
                        H = (A + (q1_d >> 1)) // q1_d
                        if 200 < H <= vl // 2 and q1_d * H <= vl and p1_d * H <= vl:
                            cf_cands.add(H)

    # Bilinear / near-square trunk roots for large outlier targets (e.g., 53..60b jump tiers)
    if n_t >= 4 and ts[-1] > (ts[0] << 12):
        small_ts = [t for t in ts if t > 100 and t <= (1 << 38)][:20]
        for t_big in [t for t in ts if t.bit_length() >= 40]:
            for k_s in (1, 2, 3, 4, 6, 8, 9, 10, 12, 16, 20, 22, 23, 27, 31, 32, 40, 50, 64):
                if t_big // k_s < 10_000:
                    break
                r_k = math.isqrt(t_big // k_s)
                if r_k > 1000 and abs(t_big - k_s * r_k * r_k) * 200 <= t_big:
                    roots[r_k] += max(3, r_k.bit_length() // 4)
            for t_sm in small_ts:
                q_b = (t_big + (t_sm >> 1)) // t_sm
                if 1000 < q_b <= vl // 2 and abs(t_big - q_b * t_sm) * 100 <= t_big:
                    if min(q_b, t_sm) > 100 and (t_big - q_b * t_sm == 0 or abs(t_big - q_b * t_sm).bit_length() <= max(20, t_big.bit_length() - 16)):
                        roots[q_b] += max(3, q_b.bit_length() // 5)

    # Zero-offset affine invariance: T_i = a_i * H + C => gcd(T_j - T_i, T_l - T_k) = H
    if n_t >= 3:
        diffs: list[int] = []
        seen_df: set[int] = set()
        for i in range(n_t):
            for j in range(i + 1, min(n_t, i + 6)):
                df = ts[j] - ts[i]
                if df > 200 and df not in seen_df:
                    seen_df.add(df)
                    diffs.append(df)
                    if len(diffs) >= 48:
                        break
            if len(diffs) >= 48:
                break
        for ia in range(len(diffs)):
            da = diffs[ia]
            for ib in range(ia + 1, min(len(diffs), ia + 16)):
                db = diffs[ib]
                for oa in (-2, -1, 0, 1, 2):
                    gd = math.gcd(da + oa, db + oa)
                    if 200 < gd <= ts[-1]:
                        roots[gd] += max(3, gd.bit_length() // 2)
                        if oa == 0:
                            for sf in (2, 3, 4, 6):
                                if gd % sf == 0 and (gd // sf) > 200:
                                    roots[gd // sf] += max(3, gd.bit_length() // 2)

    # Multi-target consensus validation for CF rational roots
    for H in cf_cands:
        tol = max(65536, H >> 8)
        hits_h = 0
        for Tv in ts:
            if Tv >= H:
                rem_h = Tv % H
                if min(rem_h, H - rem_h) <= tol:
                    hits_h += 1
        if hits_h >= 2:
            roots[H] += hits_h * max(2, H.bit_length() // 4)

    return [h for h, _ in roots.most_common(24)]


def _int_lll_reduce(basis: list[list[int]], delta: float = 0.99, max_iters: int = 180) -> list[list[int]]:
    """Compact exact integer LLL lattice reduction (float64 Gram-Schmidt, dim <= 10)."""
    n = len(basis)
    if n <= 1:
        return [list(r) for r in basis]
    d = len(basis[0])
    B = [list(v) for v in basis]

    def _gs() -> tuple[list[list[float]], list[float]]:
        ortho = [[0.0] * d for _ in range(n)]
        mu = [[0.0] * n for _ in range(n)]
        norm2 = [0.0] * n
        for i in range(n):
            v = [float(x) for x in B[i]]
            for j in range(i):
                nj = norm2[j]
                if nj > 1e-18:
                    u = sum(float(B[i][col]) * ortho[j][col] for col in range(d)) / nj
                    mu[i][j] = u
                    oj = ortho[j]
                    for col in range(d):
                        v[col] -= u * oj[col]
            ortho[i] = v
            norm2[i] = sum(x * x for x in v)
        return mu, norm2

    mu, norm2 = _gs()
    k = 1
    iters = 0
    while k < n and iters < max_iters:
        iters += 1
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > 0.5:
                q = round(mu[k][j])
                if q != 0:
                    for col in range(d):
                        B[k][col] -= q * B[j][col]
                    mu, norm2 = _gs()
        if norm2[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, norm2 = _gs()
            k = k - 1 if k > 1 else 1
    return B


def _mine_lll_target_relations(
    ts: list[int],
    de: DictEngine,
    base_costs: dict[int, int],
    synth_val_fn,
    *,
    max_time_s: float = 0.08,
) -> tuple[
    dict[int, list[dict[int, tuple[str, int, int]]]],
    dict[int, list[list[tuple[str, int, int, int]]]],
    dict[int, set[int]],
]:
    """
    Use LLL lattice reduction over overlapping 5-8 target clusters to discover sparse
    multi-target integer linear relations `t_star = sum(c_j * t_j) + r` where `|c_j| <= 5`
    and `|r|` is small / cheaply synthesizable. Emits verified acyclic DAG recipes and
    target-ordering dependencies.
    """
    lll_recs: dict[int, list[dict[int, tuple[str, int, int]]]] = defaultdict(list)
    lll_ops: dict[int, list[list[tuple[str, int, int, int]]]] = defaultdict(list)
    lll_deps: dict[int, set[int]] = defaultdict(set)
    n_t = len(ts)
    if n_t < 4 or de.vl < (1 << 18):
        return lll_recs, lll_ops, lll_deps

    vl = de.vl
    seeds_set = de.seeds_set
    t0 = time.monotonic()

    def _build_scaled_term(val: int, coeff: int) -> Optional[tuple[int, dict[int, tuple[str, int, int]], list[tuple[str, int, int, int]]]]:
        if coeff == 1:
            return val, {}, []
        if coeff == 2:
            rv = val + val
            if rv > vl:
                return None
            return rv, {rv: ("+", val, val)}, [("+", val, val, rv)]
        if coeff == 3:
            v2 = val + val
            v3 = v2 + val
            if v3 > vl:
                return None
            return v3, {v2: ("+", val, val), v3: ("+", v2, val)}, [("+", val, val, v2), ("+", v2, val, v3)]
        if coeff == 4:
            v2 = val + val
            v4 = v2 + v2
            if v4 > vl:
                return None
            return v4, {v2: ("+", val, val), v4: ("+", v2, v2)}, [("+", val, val, v2), ("+", v2, v2, v4)]
        c_d = synth_val_fn(coeff, max_ops=4)
        rv = val * coeff
        if c_d is not None and rv <= vl:
            d_map = dict(c_d)
            d_map[rv] = ("*", val, coeff)
            # Extract topo steps cleanly for just coeff + prod
            steps_c: list[tuple[str, int, int, int]] = []
            seen_c = set(seeds_set) | {val}
            rem_c = dict(c_d)
            while rem_c:
                prog = False
                for kv, (opv, av, bv) in list(rem_c.items()):
                    if av in seen_c and bv in seen_c:
                        if apply_op(opv, av, bv, vl) != kv:
                            return None
                        steps_c.append((opv, av, bv, kv))
                        seen_c.add(kv)
                        del rem_c[kv]
                        prog = True
                if not prog:
                    return None
            steps_c.append(("*", val, coeff, rv))
            return rv, d_map, steps_c
        return None

    m = min(7, n_t)
    win_cands: list[list[int]] = []
    seen_w: set[tuple[int, ...]] = set()
    for step_w in (1, 2, 3):
        for i0 in range(0, n_t - m + 1, step_w):
            wt = ts[i0 : i0 + m]
            kw = tuple(wt)
            if kw not in seen_w:
                seen_w.add(kw)
                win_cands.append(wt)
    # Also include 2 strided global spans for multi-scale cancellations
    if n_t >= 12:
        for sh_s in (0, 1):
            wt = ts[sh_s :: max(2, n_t // m)][:m]
            if len(wt) >= 4 and tuple(wt) not in seen_w:
                seen_w.add(tuple(wt))
                win_cands.append(wt)

    seen_sig: set[tuple[int, tuple[tuple[int, str, int, int], ...]]] = set()
    for wt in win_cands[:18]:
        if (time.monotonic() - t0) >= max_time_s:
            break
        mw = len(wt)
        S = max(1, wt[-1] >> 24)
        basis = [[(S if i == j else 0) for j in range(mw)] + [wt[i]] for i in range(mw)]
        red = _int_lll_reduce(basis)
        for row in red:
            cs = [row[j] // S for j in range(mw)]
            nz = [(j, cs[j]) for j in range(mw) if cs[j] != 0]
            if len(nz) < 2 or len(nz) > 5:
                continue
            if any(abs(c) > 5 for _, c in nz):
                continue
            # Require at least one unit entry (`+-1`) to express t_star without extra exact division
            unit_js = [j for j, c in nz if abs(c) == 1]
            if not unit_js:
                continue
            r_exact = sum(cs[j] * wt[j] for j in range(mw))
            # Pick heaviest unit target as `t_star` so larger targets benefit from smaller siblings
            k_star = max(unit_js)
            t_star = wt[k_star]
            if t_star in seeds_set:
                continue
            ck = cs[k_star]  # +1 or -1
            # Identity: t_star = sum_{j != k*} (-ck * cs[j]) * wt[j] + (ck * r_exact)
            pos_terms: list[int] = []
            neg_terms: list[int] = []
            comb_defs: dict[int, tuple[str, int, int]] = {}
            comb_steps: list[tuple[str, int, int, int]] = []
            dep_targets: set[int] = set()
            ok_terms = True
            for j, cj in nz:
                if j == k_star:
                    continue
                eff_c = -ck * cj
                wj = wt[j]
                dep_targets.add(wj)
                built = _build_scaled_term(wj, abs(eff_c))
                if built is None:
                    ok_terms = False
                    break
                sv, sd_m, st_l = built
                for dk, dv in sd_m.items():
                    if dk in comb_defs and comb_defs[dk] != dv:
                        ok_terms = False
                        break
                    comb_defs[dk] = dv
                if not ok_terms:
                    break
                comb_steps.extend(st_l)
                if eff_c > 0:
                    pos_terms.append(sv)
                else:
                    neg_terms.append(sv)
            if not ok_terms:
                continue

            r_signed = ck * r_exact
            r_abs = abs(r_signed)
            if r_abs > 0:
                if r_abs > min(vl, 1 << 30):
                    continue
                r_defs = synth_val_fn(r_abs, max_ops=10)
                if r_defs is None:
                    continue
                # Topological emit for r_defs
                r_steps: list[tuple[str, int, int, int]] = []
                seen_r = set(seeds_set)
                rem_r = dict(r_defs)
                while rem_r:
                    prog_r = False
                    for kv, (opv, av, bv) in list(rem_r.items()):
                        if av in seen_r and bv in seen_r:
                            if apply_op(opv, av, bv, vl) != kv:
                                ok_terms = False
                                break
                            r_steps.append((opv, av, bv, kv))
                            seen_r.add(kv)
                            del rem_r[kv]
                            prog_r = True
                    if not prog_r or not ok_terms:
                        ok_terms = False
                        break
                if not ok_terms:
                    continue
                for dk, dv in r_defs.items():
                    comb_defs.setdefault(dk, dv)
                comb_steps.extend(r_steps)
                if r_signed > 0:
                    pos_terms.append(r_abs)
                else:
                    neg_terms.append(r_abs)

            if not pos_terms:
                continue
            # Interleave positive and negative terms strictly within (0, vl]
            pos_rem = sorted(pos_terms, reverse=True)
            neg_rem = sorted(neg_terms, reverse=True)
            acc = pos_rem.pop(0)
            ok_chain = True
            while pos_rem or neg_rem:
                picked = False
                for pi, pv in enumerate(pos_rem):
                    if acc + pv <= vl:
                        nxt = acc + pv
                        if nxt in comb_defs and comb_defs[nxt] != ("+", acc, pv):
                            continue
                        comb_defs[nxt] = ("+", acc, pv)
                        comb_steps.append(("+", acc, pv, nxt))
                        acc = nxt
                        pos_rem.pop(pi)
                        picked = True
                        break
                if not picked:
                    for ni, nv in enumerate(neg_rem):
                        if acc > nv:
                            nxt = acc - nv
                            if nxt in comb_defs and comb_defs[nxt] != ("-", acc, nv):
                                continue
                            comb_defs[nxt] = ("-", acc, nv)
                            comb_steps.append(("-", acc, nv, nxt))
                            acc = nxt
                            neg_rem.pop(ni)
                            picked = True
                            break
                if not picked:
                    ok_chain = False
                    break
            if not ok_chain or acc != t_star or t_star not in comb_defs:
                continue
            if len(comb_defs) <= 18 and len(comb_defs) < base_costs.get(t_star, 16):
                sig_k = (t_star, tuple(sorted((kv, v[0], v[1], v[2]) for kv, v in comb_defs.items())))
                if sig_k not in seen_sig:
                    seen_sig.add(sig_k)
                    lll_recs[t_star].append(comb_defs)
                    lll_ops[t_star].append(comb_steps)
                    lll_deps[t_star].update(dep_targets)

    return lll_recs, lll_ops, lll_deps


def _discover_joint_trunks_and_anchors(
    targets: list[int],
    de: DictEngine,
    latent_roots: list[int],
    *,
    out_lll_deps: Optional[dict[int, set[int]]] = None,
    deadline: Optional[float] = None,
) -> tuple[
    list[int],
    dict[int, list[dict[int, tuple[str, int, int]]]],
    dict[int, list[list[tuple[str, int, int, int]]]],
]:
    """
    Unified Global Trunk & Shared 18-34b Anchor Matrix Discovery:
      - Evaluates affine congruences `T_i = q_i * H + C` (shared non-zero remainder `C`),
        latent GCD/CF roots `latent_roots`, multi-target `two_pointer` co-factors, and
        low-cost 18-34b hubs in `D_local U U`.
      - Runs Submodular Facility-Location Set Cover across all targets to select shared
        trunks/anchors maximizing total compression minus hub construction cost, then emits
        exact verified DAG recipes for greedy synthesis, ML beams, and HiGHS/CP-SAT MILP.
    """
    if len(targets) < 3 or de.vl < (1 << 18):
        return [], {}, {}

    vl = de.vl
    seeds_set = de.seeds_set
    seed_sorted = sorted(seeds_set)
    ts = sorted(set(targets) - seeds_set)
    if len(ts) < 3:
        return [], {}, {}

    has_u = de.univ_ctx is not None

    def _est_cost(v: int) -> int:
        if v <= 0 or v in seeds_set:
            return 0
        if de.has(v):
            return min(24, de.lookup_cost(v))
        best_c = max(2, v.bit_length() // 3 + 3)
        tp_hit = de._tp_cache.get((v, has_u, True)) or de._tp_cache.get((v, False, True))
        if tp_hit:
            d1_c, d2_c, prod_c, g_c, _ = tp_hit[0]
            if g_c == 0:
                c_tp = (1 if not de.has(prod_c) else 0) + (de.lookup_cost(d1_c) if d1_c not in seeds_set else 0) + (de.lookup_cost(d2_c) if d2_c not in seeds_set else 0)
                if c_tp < best_c:
                    best_c = c_tp
            elif g_c in seeds_set or de.has(g_c):
                c_tp = (
                    (1 if not de.has(prod_c) else 0)
                    + (de.lookup_cost(d1_c) if d1_c not in seeds_set else 0)
                    + (de.lookup_cost(d2_c) if d2_c not in seeds_set else 0)
                    + (de.lookup_cost(g_c) if g_c not in seeds_set else 0)
                    + 1
                )
                if c_tp < best_c:
                    best_c = c_tp
        return best_c

    val_defs_cache: dict[int, Optional[dict[int, tuple[str, int, int]]]] = {}

    def _synth_val_defs(v: int, max_ops: int = 16) -> Optional[dict[int, tuple[str, int, int]]]:
        if v <= 0 or v > vl:
            return None
        if v in seeds_set:
            return {}
        if v in val_defs_cache:
            return val_defs_cache[v]
        res_d: Optional[dict[int, tuple[str, int, int]]] = None
        sd = _get_static_subdag(v, de)
        if sd is not None and len(sd[1]) <= max_ops:
            res_d = dict(sd[1])
        elif v.bit_length() >= 14:
            for d1, d2, prod, gap, sgn in de.two_pointer(v, K=4, fast=True):
                ops_tp: list[tuple[str, int, int, int]] = [("*", d1, d2, prod)] if not de.has(prod) and prod not in seeds_set else []
                if gap > 0:
                    if not (gap in seeds_set or de.has(gap)):
                        continue
                    ops_tp.append(("+" if sgn == 1 else "-", prod, gap, v))
                elif not ops_tp:
                    ddef = de.get_dict_def(v)
                    if ddef is not None:
                        ops_tp = [(ddef[0], ddef[1], ddef[2], v)]
                if ops_tp:
                    cand_d = _sub_dag_new_nodes(ops_tp, {}, de, max_nodes=max_ops)
                    if cand_d is not None and v in cand_d:
                        res_d = cand_d
                        break
        if res_d is None and v <= (1 << 28):
            res_bm = _synthesize_best_marginal(v, {}, seed_sorted, de, depth=1, enable_heavy=False)
            if res_bm is not None and len(res_bm) <= max_ops and v in res_bm:
                res_d = res_bm
        if res_d is None and v.bit_length() <= 34:
            nops = _naf_ops(v, vl, de.powers)
            if nops and len(nops) <= max_ops:
                cand_d = _sub_dag_new_nodes(nops, {}, de, max_nodes=max_ops)
                if cand_d is not None and v in cand_d:
                    res_d = cand_d
        val_defs_cache[v] = res_d
        return res_d

    # 1. Gather candidate shared hubs & 18-34b anchors
    cand_scores: Counter[int] = Counter()
    for h in latent_roots:
        if 16 <= h <= vl // 2 and h not in seeds_set:
            cand_scores[h] += 10

    # Harvest repeated 14-36b two-pointer factors cached across targets and their split halves
    tp_freq: Counter[int] = Counter()
    tp_probe_vals: list[int] = list(ts)
    for t_pv in ts:
        bl_pv = t_pv.bit_length()
        for sh_pv in (24, 28, 30, 32):
            if bl_pv > sh_pv + 8 and (1 << sh_pv) in de.powers:
                bp_pv = 1 << sh_pv
                q_pv, r_pv = divmod(t_pv, bp_pv)
                if r_pv > bp_pv // 2 and (q_pv + 1) * bp_pv <= vl:
                    q_pv += 1
                    r_pv = q_pv * bp_pv - t_pv
                if q_pv > 100 and 14 <= q_pv.bit_length() <= 38:
                    tp_probe_vals.append(q_pv)
                if r_pv > 100 and 14 <= r_pv.bit_length() <= 38:
                    tp_probe_vals.append(r_pv)
    seen_tpv: set[int] = set()
    for pv in tp_probe_vals:
        if pv in seen_tpv:
            continue
        seen_tpv.add(pv)
        hits_tp = de._tp_cache.get((pv, has_u, True)) or de._tp_cache.get((pv, False, True)) or ()
        seen_t_fac: set[int] = set()
        for d1, d2, _, _, _ in hits_tp[:8]:
            for f_v in (d1, d2):
                if 14 <= f_v.bit_length() <= 36 and f_v not in seeds_set and f_v not in seen_t_fac:
                    seen_t_fac.add(f_v)
                    tp_freq[f_v] += 1
    for f_v, cnt in tp_freq.most_common(48):
        if cnt >= 2:
            cand_scores[f_v] += cnt * 3

    # Quotient anchors from smallest targets & small dictionary divisors
    small_divs = [v for v in de.D_sorted[:140] if 2 <= v <= 16384]
    for ts_i in ts[:8]:
        for dv in small_divs[:20]:
            q = (ts_i + (dv >> 1)) // dv
            if 1000 < q <= vl // 2 and q not in seeds_set:
                cand_scores[q] += 2

    # Joint Hcub high-bit prefix & target-quotient GCD fundamentals
    msb_cnt: Counter[int] = Counter()
    quot_roots: Counter[int] = Counter()
    for t in ts:
        bl_t = t.bit_length()
        for sh_m in (16, 20, 24, 28, 32):
            if bl_t > sh_m + 6:
                mv = t >> sh_m
                if 16 <= mv <= vl // 2 and mv not in seeds_set:
                    msb_cnt[mv] += 1
        for dv in small_divs[:12]:
            q_m = t // dv
            if q_m > 1000:
                quot_roots[q_m] += 1
    for mv, cnt in msb_cnt.most_common(24):
        if cnt >= 2:
            cand_scores[mv] += cnt * 4
    q_list = [q for q, _ in quot_roots.most_common(32)]
    for ia in range(len(q_list)):
        for ib in range(ia + 1, min(len(q_list), ia + 12)):
            gq = math.gcd(q_list[ia], q_list[ib])
            if 100 < gq <= vl // 2 and gq not in seeds_set:
                cand_scores[gq] += max(3, gq.bit_length() // 4)

    # Stratified low-cost 18-34b dictionary anchors
    if de.D_sorted:
        lo_i = bisect.bisect_left(de.D_sorted, 1 << 18)
        hi_i = bisect.bisect_right(de.D_sorted, min(vl // 2, 1 << 34))
        if hi_i > lo_i:
            span = hi_i - lo_i
            step = max(1, span // 160)
            for idx_d in range(lo_i, hi_i, step):
                v_d = de.D_sorted[idx_d]
                if v_d not in seeds_set and de.lookup_cost(v_d) <= 10:
                    cand_scores[v_d] += 1

    cands = [h for h, _ in cand_scores.most_common(240)]

    # Build a small value -> defs cache once for shared pre-multiplication checks
    def _small_facs(n: int) -> list[int]:
        out_f: list[int] = []
        if n <= 3:
            return out_f
        for s_k in seed_sorted:
            if 2 <= s_k <= 64 and (n % s_k) == 0:
                out_f.append(s_k)
        for dv in range(2, min(65, n)):
            if (n % dv) == 0 and dv not in out_f:
                out_f.append(dv)
                if len(out_f) >= 8:
                    break
        return out_f

    # 2. Evaluate savings per candidate H across all targets (including shared modulo C = t % H)
    base_costs = {t: _est_cost(t) for t in ts}
    # Allow H if either cheaply synthesizable directly OR anchorable cleanly from a cheap cluster target
    cand_plans: dict[int, tuple[int, dict[int, tuple[int, int, str, int]], Optional[int]]] = {}
    for H in cands:
        if deadline is not None and time.monotonic() >= deadline:
            break
        h_cost = _est_cost(H)
        hits_h: dict[int, tuple[int, int, str, int]] = {}
        rem_cnt: Counter[int] = Counter()
        for t in ts:
            if t < H:
                continue
            rem_cnt[t % H] += 1
            q0 = (t + (H >> 1)) // H
            if q0 < 1 or q0 * H > vl:
                continue
            r = abs(t - q0 * H)
            sgn = "+" if t >= q0 * H else "-"
            qc = 0 if q0 == 1 else (1 + _est_cost(q0))
            rc = 0 if r == 0 else (1 + _est_cost(r))
            save = base_costs[t] - (qc + rc)
            if save >= 2 or r == 0 or (r > 0 and de.has(r)) or (q0 > 1 and de.has(q0)) or (r * 200 <= t and q0 <= 64):
                if qc + rc < base_costs[t] or (r * 200 <= t and q0 <= 32):
                    hits_h[t] = (q0, r, sgn, max(1, base_costs[t] - (qc + rc)))
        common_c: Optional[int] = None
        if rem_cnt:
            c_top, c_freq = rem_cnt.most_common(1)[0]
            if c_freq >= 3 and c_top > 0:
                c_cost = _est_cost(c_top)
                alt_hits: dict[int, tuple[int, int, str, int]] = {}
                for t in ts:
                    if t > H and (t % H) == c_top:
                        q_c = (t - c_top) // H
                        if q_c >= 1:
                            sv_c = base_costs[t] - (1 + _est_cost(q_c) + 1)
                            if sv_c > 0:
                                alt_hits[t] = (q_c, c_top, "+", sv_c)
                if len(alt_hits) >= 2 and sum(x[3] for x in alt_hits.values()) > c_cost:
                    common_c = c_top
                    for t_k, tup_c in alt_hits.items():
                        if t_k not in hits_h or tup_c[3] > hits_h[t_k][3]:
                            hits_h[t_k] = tup_c
        if len(hits_h) >= 2:
            # Estimate effective trunk creation cost (min of direct synthesis vs anchor target / q_anchor)
            anc_c = h_cost
            for t_a, (qa, ra, _, _) in hits_h.items():
                if qa <= 32 and qa * H <= vl and ra <= (1 << 24):
                    c_anc = 2 + (0 if qa == 1 else _est_cost(qa)) + (0 if ra == 0 else _est_cost(ra)) + min(4, base_costs[t_a] // 3)
                    if c_anc < anc_c:
                        anc_c = c_anc
            tot_gain = sum(x[3] for x in hits_h.values()) - anc_c
            if tot_gain >= 2 or len(hits_h) >= 3:
                cand_plans[H] = (anc_c, hits_h, common_c)

    # 3. Submodular Set Cover selecting up to 8 complementary trunks/anchors (if any)
    selected: list[int] = []
    if cand_plans:
        best_cov = dict(base_costs)
        avail_h = list(cand_plans.keys())
        for _ in range(8):
            best_h = None
            best_marg = 2
            for H in avail_h:
                h_cost, hits_h, _ = cand_plans[H]
                marg = -h_cost
                for t, (_, _, _, save) in hits_h.items():
                    new_c = base_costs[t] - save
                    if new_c < best_cov[t]:
                        marg += best_cov[t] - new_c
                if marg > best_marg:
                    best_marg = marg
                    best_h = H
            if best_h is None:
                break
            selected.append(best_h)
            avail_h.remove(best_h)
            _, hits_h, _ = cand_plans[best_h]
            for t, (_, _, _, save) in hits_h.items():
                best_cov[t] = min(best_cov[t], base_costs[t] - save)

    # 4. Materialize exact verified DAG recipes & smooth ops for selected trunks/anchors
    joint_hubs: list[int] = []
    trunk_recipes: dict[int, list[dict[int, tuple[str, int, int]]]] = defaultdict(list)
    trunk_ops: dict[int, list[list[tuple[str, int, int, int]]]] = defaultdict(list)

    def _topo_ops_from_defs(dmap: dict[int, tuple[str, int, int]], req_t: int) -> Optional[list[tuple[str, int, int, int]]]:
        ops_out: list[tuple[str, int, int, int]] = []
        seen_o = set(seeds_set)
        rem_d = dict(dmap)
        while rem_d:
            prog = False
            for kv, (op_v, av, bv) in list(rem_d.items()):
                if av in seen_o and bv in seen_o:
                    if apply_op(op_v, av, bv, vl) != kv:
                        return None
                    ops_out.append((op_v, av, bv, kv))
                    seen_o.add(kv)
                    del rem_d[kv]
                    prog = True
            if not prog:
                return None
        return ops_out if req_t in seen_o else None

    for H in selected:
        if deadline is not None and time.monotonic() >= deadline:
            break
        _, hits_h, common_c = cand_plans[H]
        h_defs = _synth_val_defs(H, max_ops=20)
        anc_mode = False
        anc_defs_by_t: dict[int, dict[int, tuple[str, int, int]]] = {}
        if h_defs is None:
            # Target-anchored recovery of H = (t_anchor -+ r_a) / q_a so large clusters (`1.247B`, `674.6k`) still fire!
            for t_a, (qa, ra, sgn_a, _) in sorted(hits_h.items(), key=lambda kv: (kv[1][0], kv[1][1])):
                if qa > 32 or qa * H > vl or (t_a + ra > vl and sgn_a == "-"):
                    continue
                qa_d = _synth_val_defs(qa, max_ops=8) if qa > 1 else {}
                ra_d = _synth_val_defs(ra, max_ops=10) if ra > 0 else {}
                if qa_d is None or ra_d is None:
                    continue
                if ra == 0:
                    if qa == 1:
                        continue
                    h_anc = {**qa_d, H: ("/", t_a, qa)}
                else:
                    num_h = (t_a - ra) if sgn_a == "+" else (t_a + ra)
                    op_inv = "-" if sgn_a == "+" else "+"
                    if num_h <= 0 or num_h > vl or num_h == t_a:
                        continue
                    if qa == 1:
                        h_anc = {**ra_d, H: (op_inv, t_a, ra)}
                    else:
                        if num_h % qa != 0 or (num_h // qa) != H:
                            continue
                        h_anc = {**qa_d, **ra_d, num_h: (op_inv, t_a, ra), H: ("/", num_h, qa)}
                anc_defs_by_t[t_a] = h_anc
            if not anc_defs_by_t:
                continue
            anc_mode = True
        joint_hubs.append(H)
        c_defs = _synth_val_defs(common_c, max_ops=16) if common_c is not None else None
        for t, (q0, r, sgn, _) in hits_h.items():
            # Choose either seed-built H or best anchor-built H avoiding self-cycle on anchor t
            use_h_defs = h_defs
            if use_h_defs is None:
                use_h_defs = next((hd for ta_k, hd in anc_defs_by_t.items() if ta_k != t), None)
            if use_h_defs is None:
                continue
            q_defs = _synth_val_defs(q0, max_ops=12) if q0 > 1 else {}
            r_defs = (c_defs if (common_c is not None and r == common_c and c_defs is not None) else _synth_val_defs(r, max_ops=12)) if r > 0 else {}
            if q_defs is not None and r_defs is not None:
                comb = dict(use_h_defs)
                comb.update(q_defs)
                comb.update(r_defs)
                prod = q0 * H
                if q0 > 1 and prod not in seeds_set and prod not in comb:
                    comb[prod] = ("*", H, q0)
                if r == 0:
                    if t not in seeds_set and t not in comb and q0 > 1:
                        comb[t] = ("*", H, q0)
                elif t not in seeds_set and t not in comb and (sgn != "-" or prod > r):
                    comb[t] = (sgn, prod, r)
                if t in comb and len(comb) <= 32:
                    if not anc_mode:
                        ops_t = _topo_ops_from_defs(comb, t)
                        if ops_t is not None:
                            trunk_recipes[t].append(comb)
                            trunk_ops[t].append(ops_t)
                    else:
                        trunk_recipes[t].append(comb)

            # Pre-multiplication division compression: t = k * (q'*H +- pre_d) +- rem_post for factors k | q0
            if q0 >= 2 and r > 0:
                signed_r = r if sgn == "+" else -r
                cand_ks = [math.gcd(q0, r)] + _small_facs(q0)
                seen_k_pm: set[int] = set()
                for k_f in cand_ks:
                    if k_f <= 1 or k_f in seen_k_pm or (q0 % k_f) != 0:
                        continue
                    seen_k_pm.add(k_f)
                    qp = q0 // k_f
                    pre_d = iround_div(signed_r, k_f)
                    if pre_d == 0:
                        continue
                    rem_post = (q0 * H + signed_r) - k_f * (qp * H + pre_d)
                    if abs(rem_post) > max(64, k_f):
                        continue
                    kf_d = _synth_val_defs(k_f, max_ops=8)
                    qp_d = _synth_val_defs(qp, max_ops=8) if qp > 1 else {}
                    pd_d = _synth_val_defs(abs(pre_d), max_ops=10)
                    rp_d = _synth_val_defs(abs(rem_post), max_ops=6) if rem_post != 0 else {}
                    if kf_d is None or qp_d is None or pd_d is None or rp_d is None:
                        continue
                    comb_pm = {**use_h_defs, **kf_d, **qp_d, **pd_d, **rp_d}
                    base_p = qp * H if qp > 1 else H
                    if qp > 1 and base_p not in seeds_set and base_p not in comb_pm:
                        comb_pm[base_p] = ("*", H, qp)
                    inner = base_p + pre_d
                    if inner <= 0 or inner > vl:
                        continue
                    op_in = "+" if pre_d > 0 else "-"
                    if inner not in seeds_set and inner not in comb_pm and (op_in != "-" or base_p > abs(pre_d)):
                        comb_pm[inner] = (op_in, base_p, abs(pre_d))
                    outer = k_f * inner
                    if outer <= 0 or outer > vl:
                        continue
                    if rem_post == 0:
                        if t not in seeds_set and t not in comb_pm and apply_op("*", inner, k_f, vl) == t:
                            comb_pm[t] = ("*", inner, k_f)
                    else:
                        if outer not in seeds_set and outer not in comb_pm:
                            comb_pm[outer] = ("*", inner, k_f)
                        op_out = "+" if rem_post > 0 else "-"
                        if t not in seeds_set and t not in comb_pm and apply_op(op_out, outer, abs(rem_post), vl) == t:
                            comb_pm[t] = (op_out, outer, abs(rem_post))
                    if t in comb_pm and len(comb_pm) <= 32:
                        if not anc_mode:
                            ops_pm = _topo_ops_from_defs(comb_pm, t)
                            if ops_pm is not None:
                                trunk_recipes[t].append(comb_pm)
                                trunk_ops[t].append(ops_pm)
                        else:
                            trunk_recipes[t].append(comb_pm)

    # 5. Exact integer LLL multi-target linear relation mining (`k = 4..7` targets)
    rem_lll = 0.075 if deadline is None else max(0.0, min(0.075, deadline - time.monotonic()))
    if rem_lll > 0.01:
        lll_recs, lll_ops, lll_deps = _mine_lll_target_relations(ts, de, base_costs, _synth_val_defs, max_time_s=rem_lll)
    else:
        lll_recs, lll_ops, lll_deps = {}, {}, {}
    for lt, recs_l in lll_recs.items():
        trunk_recipes[lt].extend(recs_l)
    for lt, ops_l in lll_ops.items():
        trunk_ops[lt].extend(ops_l)
    if out_lll_deps is not None:
        for lt, ds_l in lll_deps.items():
            out_lll_deps.setdefault(lt, set()).update(ds_l)

    return joint_hubs, trunk_recipes, trunk_ops


def _build_steiner_plan(
    targets: list[int],
    steiner_bridges: list[dict],
    de: DictEngine,
) -> tuple[dict[tuple[int, int], int], list[int], list[tuple[int, int]]]:
    """
    Build directed pair-bridge cost overrides, top shared Steiner hubs, and
    high-value non-adjacent LNS target pairs from C99 backward-forest bridges.
    """
    pair_cost: dict[tuple[int, int], int] = {}
    hub_scores: Counter[int] = Counter()
    pairs: list[tuple[int, int, int]] = []

    for h in steiner_bridges:
        t1, t2 = h["t1"], h["t2"]
        q1, q2 = h["q1"], h["q2"]
        d1, r1, d2, r2 = h["d1"], h["r1"], h["d2"], h["r2"]
        df = abs(q2 - q1)
        cdf = 0 if df == 0 else (1 + (de.lookup_cost(df) if de.has(df) else (df.bit_length() // 2 + 2)))
        c_d1 = 0 if d1 in de.seeds_set else min(de.lookup_cost(d1), d1.bit_length() // 3 + 2)
        c_r1 = 0 if (r1 == 0 or r1 in de.seeds_set) else (1 + min(de.lookup_cost(r1), r1.bit_length() // 3 + 2))
        c_d2 = 0 if d2 in de.seeds_set else min(de.lookup_cost(d2), d2.bit_length() // 3 + 2)
        c_r2 = 0 if (r2 == 0 or r2 in de.seeds_set) else (1 + min(de.lookup_cost(r2), r2.bit_length() // 3 + 2))

        edge_12 = 1 + c_d1 + c_r1 + cdf + 1 + c_d2 + c_r2
        edge_21 = 1 + c_d2 + c_r2 + cdf + 1 + c_d1 + c_r1
        if (t1, t2) not in pair_cost or edge_12 < pair_cost[(t1, t2)]:
            pair_cost[(t1, t2)] = edge_12
        if (t2, t1) not in pair_cost or edge_21 < pair_cost[(t2, t1)]:
            pair_cost[(t2, t1)] = edge_21

        hub_scores[q1] += max(1, h["saving"])
        pairs.append((h["saving"], t1, t2))

    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    seen_p: set[tuple[int, int]] = set()
    top_pairs: list[tuple[int, int]] = []
    for _, ta, tb in pairs:
        key = (min(ta, tb), max(ta, tb))
        if key not in seen_p:
            seen_p.add(key)
            top_pairs.append((ta, tb))
        if len(top_pairs) >= 12:
            break

    top_hubs = [hub for hub, _ in hub_scores.most_common(4) if hub not in de.seeds_set]
    return pair_cost, top_hubs, top_pairs


def _target_mst_order(
    targets: list[int],
    de: DictEngine,
    steiner_pair_cost: Optional[dict[tuple[int, int], int]] = None,
) -> list[int]:
    """
    Prim Minimum Spanning Arborescence over targets scored by exact pair-bridge costs:
    |v - u|, q*u +- r, rational (u // d)*q +- r, and backward-forest Steiner bridges.
    """
    if len(targets) <= 2:
        return sorted(targets, key=lambda x: (x.bit_length(), x))
    unvis = set(targets)
    start = min(unvis, key=lambda x: (de.lookup_cost(x), x.bit_length(), x))
    order = [start]
    unvis.remove(start)
    best_edge = {}
    for v in unvis:
        best_edge[v] = de.lookup_cost(v) if de.has(v) else (v.bit_length() // 3 + 3)

    rat_divs = (2, 3, 4, 5, 6, 8, 9, 10, 12, 16)
    while unvis:
        u = order[-1]
        for v in unvis:
            if steiner_pair_cost is not None:
                sc_st = steiner_pair_cost.get((u, v))
                if sc_st is not None and sc_st < best_edge[v]:
                    best_edge[v] = sc_st
            diff = abs(v - u)
            dc = (1 + de.lookup_cost(diff)) if diff > 0 else 0
            if dc < best_edge[v]:
                best_edge[v] = dc
            if 1 < u < v:
                q = (v + (u >> 1)) // u
                if q >= 1 and q * u <= de.vl:
                    r = abs(v - q * u)
                    qc = (1 if q > 1 else 0) + (de.lookup_cost(q) if q > 1 else 0)
                    rc = 0 if r == 0 else (1 + de.lookup_cost(r))
                    if qc + rc < best_edge[v]:
                        best_edge[v] = qc + rc
            if u > 4:
                for d in rat_divs:
                    if u % d == 0 and de.has(d):
                        base = u // d
                        q = (v + (base >> 1)) // base
                        if 1 <= q <= 64 and q * base <= de.vl:
                            r = abs(v - q * base)
                            rc_q = 0 if q == 1 else (1 + de.lookup_cost(q))
                            rc_r = 0 if r == 0 else (1 + de.lookup_cost(r))
                            c_rat = 1 + de.lookup_cost(d) + rc_q + rc_r
                            if c_rat < best_edge[v]:
                                best_edge[v] = c_rat
        nxt = min(unvis, key=lambda v: (best_edge[v], v.bit_length(), v))
        order.append(nxt)
        unvis.remove(nxt)
    return order


# ---------------------------------------------------------------------------
# Marginal Synthesis Over All Engines
# ---------------------------------------------------------------------------

def _dag_peak_pressure(
    dmap: dict[int, tuple[str, int, int]],
    targets: list[int],
    seeds_set: set[int],
    n_regs: int = 48,
) -> tuple[int, int]:
    """
    Fast O(|V|) live-register pressure estimate (peak_live, over_cap_steps)
    in ascending-height target DFS order (0 allocations beyond arrays/sets).
    """
    needed: set[int] = set()
    stk = [t for t in targets if t not in seeds_set]
    vis = set(seeds_set)
    while stk:
        v = stk.pop()
        if v in vis or v not in dmap:
            continue
        vis.add(v)
        needed.add(v)
        _, a, b = dmap[v]
        if a not in vis:
            stk.append(a)
        if b not in vis:
            stk.append(b)
    if not needed:
        return len(seeds_set), 0

    height: dict[int, int] = {s: 0 for s in seeds_set}
    st_h: dict[int, int] = {}
    for root in needed:
        if root in height:
            continue
        hstk = [(root, 0)]
        while hstk:
            v, ph = hstk.pop()
            if v in seeds_set or v in height:
                continue
            if ph == 0:
                if st_h.get(v) == 2:
                    continue
                if st_h.get(v) == 1:
                    return 999, 999
                st_h[v] = 1
                hstk.append((v, 1))
                _, a, b = dmap[v]
                if a not in seeds_set and st_h.get(a, 0) != 2:
                    hstk.append((a, 0))
                if b not in seeds_set and b != a and st_h.get(b, 0) != 2:
                    hstk.append((b, 0))
            else:
                _, a, b = dmap[v]
                height[v] = max(height.get(a, 0), height.get(b, 0)) + 1
                st_h[v] = 2

    emitted = set(seeds_set)
    sched: list[int] = []
    for root in sorted(targets, key=lambda t: (height.get(t, 0), t)):
        if root in emitted:
            continue
        dfs = [(root, 0)]
        while dfs:
            v, ph = dfs.pop()
            if v in emitted:
                continue
            if ph == 0:
                dfs.append((v, 1))
                _, a, b = dmap[v]
                if height.get(a, 0) >= height.get(b, 0):
                    if b not in emitted:
                        dfs.append((b, 0))
                    if a not in emitted:
                        dfs.append((a, 0))
                else:
                    if a not in emitted:
                        dfs.append((a, 0))
                    if b not in emitted:
                        dfs.append((b, 0))
            else:
                if v not in emitted:
                    emitted.add(v)
                    sched.append(v)

    last_use: dict[int, int] = {}
    for idx, v in enumerate(sched):
        _, a, b = dmap[v]
        last_use[a] = idx
        if b != a:
            last_use[b] = idx

    live = len(seeds_set)
    peak = live
    ov_steps = 0
    for idx, v in enumerate(sched):
        _, a, b = dmap[v]
        freed = (1 if (a not in seeds_set and last_use.get(a, -1) <= idx) else 0) + (
            1 if (b != a and b not in seeds_set and last_use.get(b, -1) <= idx) else 0
        )
        step_peak = live + (0 if freed > 0 else 1)
        if step_peak > peak:
            peak = step_peak
        if step_peak > n_regs:
            ov_steps += 1
        live = live + 1 - freed - (1 if last_use.get(v, -1) <= idx else 0)
    return peak, ov_steps


def _rel_active_key(v: int, active_sorted: list[int], vl: int) -> tuple[int, ...]:
    """Compact relevant-cone key for `_synthesize_best_marginal` memoization."""
    v_bl = v.bit_length()
    half_bl = v_bl >> 1
    rel = [
        x for x in active_sorted
        if (
            x <= (1 << 18)
            or x == v
            or abs(x.bit_length() - v_bl) <= 1
            or (v_bl >= 30 and abs(x.bit_length() - half_bl) <= 2)
            or (x > 1 and v % x == 0)
            or (v > 1 and x > v and x % v == 0)
            or abs(v - x) <= (1 << 18)
        )
    ]
    return (len(active_sorted),) + tuple(rel)


def _split_part_ops_cands(
    val: int,
    vl: int,
    active_defs: dict[int, tuple[str, int, int]],
    active_set: set[int],
    de: DictEngine,
    *,
    allow_tp: bool,
    tp_min_bits: int = 12,
    tp_max_bits: int = 38,
    tp_k: int = 4,
    allow_naf_gap: bool = False,
) -> list[list[tuple[str, int, int, int]]]:
    """
    Generate and rank op chains for a split quotient/remainder `val` by evaluating both
    `_naf_ops` and `de.two_pointer` (`D_local U U`) via marginal DAG node cost.
    """
    cands: list[list[tuple[str, int, int, int]]] = []
    naf = _naf_ops(val, vl, de.powers)
    if naf:
        cands.append(naf)
    if allow_tp and tp_min_bits <= val.bit_length() <= tp_max_bits:
        for d1, d2, prod, g, sg in de.two_pointer(val, K=max(4, tp_k), fast=True)[:max(2, tp_k)]:
            if prod <= 0 or prod > vl:
                continue
            base_p = (
                []
                if (prod in active_set or prod in de.seeds_set or de.has(prod))
                else [("*", d1, d2, prod)]
            )
            if g == 0:
                if base_p:
                    cands.append(base_p)
            elif g in active_set or de.has(g):
                cands.append(base_p + [("+" if sg == 1 else "-", prod, g, val)])
            elif allow_naf_gap and 0 < g <= (1 << 18):
                gn = _naf_ops(g, vl, de.powers)
                if gn and len(gn) <= 5:
                    cands.append(base_p + gn + [("+" if sg == 1 else "-", prod, g, val)])
    if len(cands) <= 1:
        return cands
    scored: list[tuple[int, int, int, list[tuple[str, int, int, int]]]] = []
    seen_sig: set[tuple[tuple[str, int, int, int], ...]] = set()
    for idx_c, cops in enumerate(cands):
        sig = tuple(cops)
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        nd = _sub_dag_new_nodes(cops, active_defs, de, max_nodes=24)
        if nd is not None and val in nd:
            ext = sum(1 for _, (_, ax, bx) in nd.items() for x in (ax, bx) if x in active_defs)
            scored.append((len(nd), -ext, idx_c, cops))
    scored.sort(key=lambda x: (x[0], x[1], x[2]))
    return [it[3] for it in scored[:2]] if scored else cands[:1]


def _synthesize_best_marginal(
    v: int,
    active_defs: dict[int, tuple[str, int, int]],
    active_sorted: list[int],
    de: DictEngine,
    *,
    depth: int = 2,
    extra_cands: Optional[list[list[tuple[str, int, int, int]]]] = None,
    recipe_collector: Optional[list[dict[int, tuple[str, int, int]]]] = None,
    enable_heavy: bool = True,
    lns_fast: bool = False,
    rem_targets: Optional[list[int]] = None,
    rank_mode: str = "ml",
    puzzle_aff: float = 0.0,
    _in_bypass: bool = False,
) -> Optional[dict[int, tuple[str, int, int]]]:
    """
    Evaluate candidate recipes for `v`, picking the one minimizing newly added DAG
    nodes beyond `active_defs`. Supports:
      - `rank_mode="ext"`: pure min-size, max active-ext tiebreak
      - `rank_mode="ml"`: ML tree future-delta ranker breaks ties on same min-size
      - `rank_mode="ml_explore"`: admits +1 op shared-hub recipe if ML predicts <= -0.85 gain
    Optionally appends compact candidates to `recipe_collector`.
    """
    seeds = de.seeds_set
    vl = de.vl
    if v in seeds or v in active_defs:
        return {}

    # Exact memoization across repeated prefixes / LNS / recursive calls (with full diverse col replay)
    want_col = recipe_collector is not None
    sbm_cache = getattr(de, "_sbm_cache", None)
    if sbm_cache is None:
        sbm_cache = {}
        setattr(de, "_sbm_cache", sbm_cache)
    rem_key = (
        tuple(rem_targets[:8])
        if (rem_targets and rank_mode != "ext" and depth >= 1)
        else ()
    )
    act_key_t = _rel_active_key(v, active_sorted, vl) if depth >= 1 else tuple(active_sorted)
    rm_eff = rank_mode if rem_key else "ext"
    has_u = de.univ_ctx is not None
    sbm_key = (
        v,
        has_u,
        depth,
        enable_heavy,
        lns_fast,
        bool(extra_cands),
        want_col,
        rm_eff,
        rem_key,
        act_key_t,
    )
    active_set = set(active_sorted)

    def _cache_entry_valid(cand_d: Optional[dict[int, tuple[str, int, int]]]) -> bool:
        if cand_d is None:
            return True
        known = active_set | seeds
        return all((op_a in known or op_a in cand_d) and (op_b in known or op_b in cand_d) for _, (_, op_a, op_b) in cand_d.items())

    if lns_fast:
        full_key = (
            v, has_u, depth, enable_heavy, False, bool(extra_cands), want_col, rm_eff, rem_key, act_key_t,
        )
        if full_key in sbm_cache:
            cached_best, cached_col = sbm_cache[full_key]
            if _cache_entry_valid(cached_best):
                if want_col and cached_col:
                    for r_c in cached_col:
                        if _cache_entry_valid(r_c):
                            recipe_collector.append(dict(r_c))  # type: ignore[union-attr]
                return dict(cached_best) if cached_best is not None else None
    if sbm_key in sbm_cache:
        cached_best, cached_col = sbm_cache[sbm_key]
        if _cache_entry_valid(cached_best):
            if want_col and cached_col:
                for r_c in cached_col:
                    if _cache_entry_valid(r_c):
                        recipe_collector.append(dict(r_c))  # type: ignore[union-attr]
            return dict(cached_best) if cached_best is not None else None

    def _finish(res: Optional[dict[int, tuple[str, int, int]]]) -> Optional[dict[int, tuple[str, int, int]]]:
        if len(sbm_cache) >= 65536:
            sbm_cache.clear()
        saved_col: tuple[dict[int, tuple[str, int, int]], ...] = ()
        if want_col and recipe_collector:
            seen_cs: set[frozenset[int]] = set()
            uniq_c: list[dict[int, tuple[str, int, int]]] = []
            for r_item in recipe_collector:
                fk = frozenset(r_item.keys())
                if fk not in seen_cs:
                    seen_cs.add(fk)
                    uniq_c.append(dict(r_item))
            if len(uniq_c) > 20:
                uniq_c.sort(key=len)
                # Preserve both shortest 14 and diverse tail 6 recipes
                kept_c = uniq_c[:14]
                tstep = max(1, (len(uniq_c) - 14) // 6)
                kept_c.extend(uniq_c[14::tstep][:6])
                uniq_c = kept_c
            saved_col = tuple(uniq_c)
        sbm_cache[sbm_key] = (dict(res) if res is not None else None, saved_col)
        return res

    best_added: Optional[dict[int, tuple[str, int, int]]] = None
    best_min_len: int = 10**9
    best_ext: int = 10**9
    best_ml: Optional[float] = None
    best_tot_ml: Optional[float] = None

    def _can_beat_with_missing(prefix_ops: list[tuple[str, int, int, int]], missing_val: int) -> bool:
        if recipe_collector is not None or best_added is None:
            return True
        new_sub = 0
        has_missing = False
        for _, _, _, rx in prefix_ops:
            if rx == missing_val:
                has_missing = True
            if rx not in active_set and rx not in seeds:
                new_sub += 1
        cur_lim = best_min_len + (1 if (rank_mode == "ml_explore" and rem_targets and len(rem_targets) >= 4) else 0)
        return (new_sub + (1 if has_missing else 2)) <= cur_lim

    def consider_ops(ops_list: Optional[list[tuple[str, int, int, int]]]) -> None:
        nonlocal best_added, best_min_len, best_ext, best_ml, best_tot_ml
        if not ops_list:
            return
        if recipe_collector is not None:
            lim = min(28, best_min_len + 4) if best_added is not None else 28
        else:
            lim = (best_min_len + 1) if (best_added is not None and rank_mode == "ml_explore" and rem_targets and len(rem_targets) >= 4) else (best_min_len if best_added is not None else 1_000_000)
        if len(ops_list) == 1:
            _, a0, b0, r0 = ops_list[0]
            min_n = 1 + (0 if (a0 in seeds or a0 in active_set) else 1) + (0 if (b0 == a0 or b0 in seeds or b0 in active_set) else 1)
            if min_n > lim:
                return
        else:
            loc_res = {r for _, _, _, r in ops_list}
            ext_need: set[int] = set()
            new_n = 0
            for _, a0, b0, r0 in ops_list:
                if r0 not in active_set and r0 not in seeds:
                    new_n += 1
                if a0 not in loc_res and a0 not in active_set and a0 not in seeds:
                    ext_need.add(a0)
                if b0 not in loc_res and b0 not in active_set and b0 not in seeds:
                    ext_need.add(b0)
            if new_n + len(ext_need) > lim:
                return
        nd = _sub_dag_new_nodes(ops_list, active_defs, de, max_nodes=lim)
        if nd is None or (v not in nd and v not in active_defs and v not in seeds):
            return
        n_nd = len(nd)
        if recipe_collector is not None and n_nd <= 28:
            recipe_collector.append(nd)
        ext = sum(1 for _, (_, ax, bx) in nd.items() for x in (ax, bx) if x in active_defs)
        if best_added is None or n_nd < best_min_len:
            best_min_len = n_nd
            best_added = nd
            best_ext = ext
            best_ml = None
            best_tot_ml = None
        elif n_nd == len(best_added):
            if nd == best_added:
                return
            if rank_mode != "ext" and rem_targets and ext <= best_ext + 4:
                eff_rem_t = rem_targets[:10] if (puzzle_aff < 0.02 and len(rem_targets) > 10) else rem_targets
                if best_ml is None:
                    best_ml = score_future_delta(
                        v, best_added, active_defs, seeds, eff_rem_t, puzzle_aff=puzzle_aff
                    )
                ml_sc = score_future_delta(
                    v, nd, active_defs, seeds, eff_rem_t, puzzle_aff=puzzle_aff
                )
                if (ml_sc, ext) < (best_ml, best_ext):
                    best_added = nd
                    best_ext = ext
                    best_ml = ml_sc
                    best_tot_ml = None
            elif ext < best_ext:
                best_added = nd
                best_ext = ext
                best_ml = None
                best_tot_ml = None
        elif n_nd < len(best_added) and rank_mode == "ml_explore" and rem_targets:
            # Earlier ml_explore accepted a +1 op recipe; allow better min-len candidate back in if total wins
            if best_tot_ml is None:
                best_tot_ml = score_recipe_delta(
                    v, best_added, best_min_len, active_defs, seeds, rem_targets, puzzle_aff=puzzle_aff
                )
            ml_tot_sc = score_recipe_delta(
                v, nd, best_min_len, active_defs, seeds, rem_targets, puzzle_aff=puzzle_aff
            )
            if ml_tot_sc < best_tot_ml + 0.75:
                best_added = nd
                best_ext = ext
                best_ml = None
                best_tot_ml = ml_tot_sc
        elif (
            rank_mode == "ml_explore"
            and n_nd == best_min_len + 1
            and rem_targets
            and len(rem_targets) >= 4
            and puzzle_aff >= 0.35
        ):
            if best_tot_ml is None:
                best_tot_ml = score_recipe_delta(
                    v, best_added, best_min_len, active_defs, seeds, rem_targets, puzzle_aff=puzzle_aff
                )
            ml_tot_sc = score_recipe_delta(
                v, nd, best_min_len, active_defs, seeds, rem_targets, puzzle_aff=puzzle_aff
            )
            if ml_tot_sc <= best_tot_ml - 0.75:
                best_added = nd
                best_ext = ext
                best_ml = None
                best_tot_ml = ml_tot_sc

    # 0. Direct dictionary lookup
    if de.has(v):
        ddef = de.get_dict_def(v)
        if ddef is not None:
            consider_ops([(ddef[0], ddef[1], ddef[2], v)])

    # 1. 1-op from active_defs directly
    for a in active_sorted:
        if a < v:
            b = v - a
            if b in active_set:
                consider_ops([("+", a, b, v)])
                if best_added is not None and len(best_added) <= 1 and recipe_collector is None:
                    return _finish(best_added)
            if a > 1 and v % a == 0 and (v // a) in active_set:
                consider_ops([("*", a, v // a, v)])
                if best_added is not None and len(best_added) <= 1 and recipe_collector is None:
                    return _finish(best_added)
        elif a > v:
            b = a - v
            if b in active_set:
                consider_ops([("-", a, b, v)])
                if best_added is not None and len(best_added) <= 1 and recipe_collector is None:
                    return _finish(best_added)
            if v > 0 and a % v == 0 and (a // v) in active_set:
                consider_ops([("/", a, a // v, v)])
                if best_added is not None and len(best_added) <= 1 and recipe_collector is None:
                    return _finish(best_added)

    # 2. 1-op combining active_defs x DictEngine (C99 batched when available)
    if de.ctx is not None:
        for op1, a1, b1, r1 in de.find_active_1ops(v, active_sorted):
            consider_ops([(op1, a1, b1, r1)])
    else:
        for a in active_sorted:
            if a < v:
                b = v - a
                if de.has(b):
                    consider_ops([("+", a, b, v)])
                if a > 1 and v % a == 0 and de.has(v // a):
                    consider_ops([("*", a, v // a, v)])
            elif a > v:
                b = a - v
                if de.has(b):
                    consider_ops([("-", a, b, v)])
                if v > 0 and a % v == 0 and de.has(a // v):
                    consider_ops([("/", a, a // v, v)])
            if a > 1 and v * a <= vl and de.has(v * a):
                consider_ops([("/", v * a, a, v)])

    if best_added is not None and len(best_added) <= 1:
        return _finish(best_added)

    # 2b. Active Pair Sum/Diff 2-op Bridge (`v ≈ (a +- b) +- gap` for relevant non-power active hubs)
    if depth >= 2 and len(active_sorted) >= 2:
        act_cand_p = [a for a in active_sorted if a > 100 and a not in de.powers]
        if len(act_cand_p) > 28:
            v_bl_p = v.bit_length()
            small_p = act_cand_p[:8]
            near_p = sorted(act_cand_p, key=lambda a: (abs(a.bit_length() - v_bl_p), -a))[:10]
            rec_p = act_cand_p[-10:]
            seen_ap_s: set[int] = set()
            act_p = sorted(x for x in (small_p + near_p + rec_p) if not (x in seen_ap_s or seen_ap_s.add(x)))[:28]
        else:
            act_p = act_cand_p
        np_len = len(act_p)
        de_has = de.has
        for ia in range(np_len):
            aa = act_p[ia]
            for ib in range(ia + 1, np_len):
                bb = act_p[ib]
                for op_ab, comb in (("+", aa + bb), ("-", bb - aa)):
                    if comb <= 0 or comb > vl or comb in active_set:
                        continue
                    gap = v - comb if v >= comb else comb - v
                    if gap == 0:
                        consider_ops([(op_ab, aa if op_ab == "+" else bb, bb if op_ab == "+" else aa, v)])
                    elif gap in active_set or de_has(gap):
                        op_g = "+" if v >= comb else "-"
                        pa, pb = (aa, bb) if op_ab == "+" else (bb, aa)
                        consider_ops([(op_ab, pa, pb, comb), (op_g, comb, gap, v)])

    # 2c. Active Pair Linear Combination Bridge: v ~ (c*a +- d*b) +- gap (precomputed scaled operands + early bound prune)
    if enable_heavy and (not lns_fast) and depth >= 2 and (best_added is None or len(best_added) > 4):
        act_cand_hi = [a for a in active_sorted if a > 100 and a not in de.powers]
        if len(act_cand_hi) > 12:
            v_bl_h = v.bit_length()
            small_h = act_cand_hi[:4]
            near_h = sorted(act_cand_hi, key=lambda a: (abs(a.bit_length() - v_bl_h), -a))[:4]
            rec_h = act_cand_hi[-4:]
            seen_ah_s: set[int] = set()
            act_hi = sorted(x for x in (small_h + near_h + rec_h) if not (x in seen_ah_s or seen_ah_s.add(x)))[:12]
        else:
            act_hi = act_cand_hi
        if len(act_hi) >= 2:
            de_has = de.has
            coef_pool = [c for c in (1, 2, 3, 4, 5, 7, 8, 9) if c == 1 or c in active_set or de_has(c)]
            scaled_by_i: list[list[tuple[int, int, int]]] = []
            for aa in act_hi:
                row_s: list[tuple[int, int, int]] = []
                for cc in coef_pool:
                    tt = aa * cc
                    if tt > vl:
                        break
                    c_cost = (1 if (cc > 1 and tt not in active_set and tt not in seeds) else 0) + (1 if (cc > 1 and cc not in active_set and cc not in seeds) else 0)
                    row_s.append((cc, tt, c_cost))
                scaled_by_i.append(row_s)
            nh_len = len(act_hi)
            gap_cap = 1 << 22
            for ia in range(nh_len):
                aa = act_hi[ia]
                row_a = scaled_by_i[ia]
                for ib in range(ia + 1, nh_len):
                    bb = act_hi[ib]
                    row_b = scaled_by_i[ib]
                    for ca, ta, cost_a in row_a:
                        for cb, tb, cost_b in row_b:
                            if ca == 1 and cb == 1:
                                continue  # already covered by 2b
                            base_new = cost_a + cost_b + 1
                            if best_added is not None and base_new >= len(best_added):
                                continue
                            s_comb = ta + tb
                            if 0 < s_comb <= vl and s_comb not in active_set:
                                gap = v - s_comb if v >= s_comb else s_comb - v
                                if gap <= gap_cap:
                                    min_new = base_new + (0 if gap == 0 else (1 if (gap in active_set or gap in seeds or gap == 1) else 2))
                                    if best_added is None or min_new < len(best_added):
                                        if gap == 0 or gap in active_set or de_has(gap):
                                            ops_l = []
                                            if ca > 1 and ta not in active_set:
                                                ops_l.append(("*", aa, ca, ta))
                                            if cb > 1 and tb not in active_set:
                                                ops_l.append(("*", bb, cb, tb))
                                            if gap == 0:
                                                ops_l.append(("+", ta, tb, v))
                                            else:
                                                ops_l.append(("+", ta, tb, s_comb))
                                                ops_l.append(("+" if v >= s_comb else "-", s_comb, gap, v))
                                            consider_ops(ops_l)
                            d_comb = ta - tb if ta > tb else tb - ta
                            if 0 < d_comb <= vl and d_comb not in active_set:
                                gap = v - d_comb if v >= d_comb else d_comb - v
                                if gap <= gap_cap:
                                    min_new = base_new + (0 if gap == 0 else (1 if (gap in active_set or gap in seeds or gap == 1) else 2))
                                    if best_added is None or min_new < len(best_added):
                                        if gap == 0 or gap in active_set or de_has(gap):
                                            ops_l = []
                                            if ca > 1 and ta not in active_set:
                                                ops_l.append(("*", aa, ca, ta))
                                            if cb > 1 and tb not in active_set:
                                                ops_l.append(("*", bb, cb, tb))
                                            pa, pb = (ta, tb) if ta >= tb else (tb, ta)
                                            if gap == 0:
                                                ops_l.append(("-", pa, pb, v))
                                            else:
                                                ops_l.append(("-", pa, pb, d_comb))
                                                ops_l.append(("+" if v >= d_comb else "-", d_comb, gap, v))
                                            consider_ops(ops_l)

    # 3. Precomputed smooth-BPE candidates
    if extra_cands:
        for ops in extra_cands:
            consider_ops(ops)

    # 4. Multi-Radix Signed-Digit Horner (cached per DictEngine + allow_univ + depth tier) & NAF
    if best_added is not None and len(best_added) <= 2:
        return _finish(best_added)
    h_cache = getattr(de, "_horner_cache", None)
    h_key = (v, de.univ_ctx is not None, depth >= 1)
    cached_horner = h_cache.get(h_key) if h_cache is not None else None
    if cached_horner is None:
        h_bases = (16, 32, 64, 256, 1024, 65536, 10, 12, 100, 8) if depth >= 1 else (16, 256, 65536)
        cached_horner = []
        for B in h_bases:
            if B < v and de.has(B):
                hops = _radix_horner_ops(v, B, de)
                if hops:
                    cached_horner.append(hops)
        if h_cache is not None:
            h_cache[h_key] = cached_horner
    for hops in cached_horner:
        consider_ops(hops)

    nops = _naf_ops(v, vl, de.powers)
    if nops:
        consider_ops(nops)
    if de.powers and (best_added is None or len(best_added) > 4):
        S = max(p.bit_length() - 1 for p in de.powers)
        split_shifts: list[int] = [max(1, S - 1)]
        if depth >= 1 and v.bit_length() >= 36:
            half_sh = max(16, v.bit_length() // 2)
            s_extra = (half_sh, 30, 24, 32) if lns_fast else (half_sh, 30, 28, 32, 24, 20, 36)
            for sh in s_extra:
                if sh not in split_shifts:
                    split_shifts.append(sh)
        seen_sq: set[int] = set()
        has_u_sp = (de.univ_ctx is not None)
        for sh_i, sh in enumerate(split_shifts):
            bp = 1 << sh
            if bp not in de.powers or bp <= 1 or bp >= v:
                continue
            q, r = divmod(v, bp)
            if r > bp // 2 and (q + 1) * bp <= vl:
                q += 1
                r = q * bp - v
                sgn = "-"
            else:
                sgn = "+"
            if 0 < q * bp <= vl and q not in seen_sq:
                seen_sq.add(q)
                q_ok = (q == 1 or q in active_set or de.has(q))
                if q_ok:
                    q_opts: list[list[tuple[str, int, int, int]]] = [[]]
                else:
                    q_cached = (q, has_u_sp, True) in de._tp_cache
                    q_allow_tp = q_cached or (depth >= 2 and (not lns_fast or sh_i <= 2)) or (depth == 1 and has_u_sp and not lns_fast)
                    q_opts = _split_part_ops_cands(
                        q, vl, active_defs, active_set, de,
                        allow_tp=q_allow_tp, tp_max_bits=38, tp_k=4,
                        allow_naf_gap=(not lns_fast or depth >= 2),
                    )
                r_ok = (r == 0 or r in active_set or de.has(r))
                if r_ok:
                    r_opts: list[list[tuple[str, int, int, int]]] = [[]]
                else:
                    r_cached = (r, has_u_sp, True) in de._tp_cache
                    r_allow_tp = r_cached or (depth >= 2 and (not lns_fast or sh_i <= 2)) or (depth == 1 and has_u_sp and not lns_fast)
                    r_opts = _split_part_ops_cands(
                        r, vl, active_defs, active_set, de,
                        allow_tp=r_allow_tp, tp_max_bits=38, tp_k=4,
                        allow_naf_gap=(not lns_fast or depth >= 2),
                    )
                if q_opts and r_opts:
                    pair_limit = 3 if (recipe_collector is not None or not lns_fast) else 1
                    tried_sp = 0
                    for qo in q_opts:
                        for ro in r_opts:
                            if tried_sp >= pair_limit:
                                break
                            tried_sp += 1
                            sub = list(qo)
                            if q > 1 and (q * bp) not in active_set:
                                sub.append(("*", q, bp, q * bp))
                            if r > 0:
                                sub.extend(ro)
                                sub.append((sgn, q * bp, r, v))
                            consider_ops(sub)
                        if tried_sp >= pair_limit:
                            break

    if depth <= 0 or (best_added is not None and len(best_added) <= 2):
        return _finish(best_added)

    # 5. Active-node * D via C99 full-pool anchor_scan + active rational bridges (a // d) * q +- r
    if depth >= 2 or v.bit_length() >= 30:
        anc_hits = de.anchor_scan(v, active_sorted, K=18)
        seen_prods: set[int] = set()
        tried_ap = 0
        for _, gap, a, qq, prod, sgn_int in anc_hits:
            if prod in seen_prods:
                continue
            seen_prods.add(prod)
            tried_ap += 1
            if tried_ap > 5:
                break
            sgn = "+" if sgn_int == 1 else "-"
            q_sub_cands: list[list[tuple[str, int, int, int]]] = []
            if qq == 1:
                q_sub_cands.append([])
            elif de.has(qq) or qq in active_set:
                q_sub_cands.append([("*", a, qq, prod)] if prod not in active_set else [])
            else:
                q_opts_a = _split_part_ops_cands(
                    qq, vl, active_defs, active_set, de,
                    allow_tp=(depth >= 2 or (qq, de.univ_ctx is not None, True) in de._tp_cache),
                    tp_max_bits=38, tp_k=4, allow_naf_gap=True,
                )
                for qops in q_opts_a[:(2 if recipe_collector is not None else 1)]:
                    q_sub_cands.append(qops + ([("*", a, qq, prod)] if prod not in active_set else []))
            for sub in q_sub_cands:
                if gap == 0:
                    consider_ops(sub)
                elif gap in active_set or de.has(gap):
                    consider_ops(sub + [(sgn, prod, gap, v)])
                elif depth >= 2 and _can_beat_with_missing(sub, gap):
                    res_depth = 1 if tried_ap <= 2 else 0
                    g_added = _synthesize_best_marginal(gap, active_defs, active_sorted, de, depth=res_depth)
                    if g_added is not None:
                        consider_ops(
                            list(sub)
                            + [(op, ax, bx, rx) for rx, (op, ax, bx) in g_added.items()]
                            + [(sgn, prod, gap, v)]
                        )

    # 5b. Active-target rational bridges: v ≈ (a // d) * q +- r (top-level depth >= 2)
    if depth >= 2 and v > 100 and active_sorted:
        rat_cands: list[tuple[int, int, int, int, int, int, str]] = []
        act_big = [a for a in active_sorted if a > 100 and a not in de.powers][-48:]
        for a in act_big:
            for d in (2, 3, 4, 5, 6, 8, 10, 12):
                if a % d != 0 or not (d in active_set or de.has(d)):
                    continue
                base = a // d
                if base <= 1:
                    continue
                q = (v + (base >> 1)) // base
                if q <= 0:
                    q = 1
                prod = base * q
                if prod <= 0 or prod > vl:
                    continue
                if q == 1 or q <= 64 or q in active_set or de.has(q):
                    gap = abs(v - prod)
                    est = (0 if gap == 0 else gap.bit_length() // 3 + 3) + (0 if q == 1 else 2)
                    rat_cands.append((est, gap, a, d, base, q, "+" if v >= prod else "-"))
        rat_cands.sort(key=lambda x: (x[0], x[1]))
        for _, gap, a, d, base, q, sgn in rat_cands[:3]:
            sub_r: list[tuple[str, int, int, int]] = [] if base in active_set else [("/", a, d, base)]
            prod = base * q
            if q > 1:
                if q not in active_set and not de.has(q):
                    q_opts_rb = _split_part_ops_cands(
                        q, vl, active_defs, active_set, de,
                        allow_tp=(depth >= 2 or (q, de.univ_ctx is not None, True) in de._tp_cache),
                        tp_max_bits=36, tp_k=2, allow_naf_gap=False,
                    )
                    if not q_opts_rb:
                        continue
                    sub_r.extend(q_opts_rb[0])
                if prod not in active_set:
                    sub_r.append(("*", base, q, prod))
            if gap == 0:
                consider_ops(sub_r)
            elif gap in active_set or de.has(gap):
                consider_ops(sub_r + [(sgn, prod, gap, v)])
            elif _can_beat_with_missing(sub_r, gap):
                g_added = _synthesize_best_marginal(gap, active_defs, active_sorted, de, depth=1)
                if g_added is not None:
                    consider_ops(
                        list(sub_r)
                        + [(op, ax, bx, rx) for rx, (op, ax, bx) in g_added.items()]
                        + [(sgn, prod, gap, v)]
                    )

    # 6. Scaled ~14..28-bit multiplier split for >= 42-bit targets
    if enable_heavy and (not lns_fast or best_added is None) and depth >= 2 and v.bit_length() >= 42 and de.split_muls and (best_added is None or len(best_added) > 5):
        q_cands = []
        for m in de.split_muls[:8]:
            q, r = divmod(v, m)
            if r > m // 2 and (q + 1) * m <= vl:
                q += 1
                r = q * m - v
                sgn = "-"
            else:
                sgn = "+"
            if q > 100:
                tp_q = de.two_pointer(q, K=2, fast=True)
                if tp_q:
                    d1q, d2q, pq, gq, sgq = tp_q[0]
                    q_cands.append((gq.bit_length() + r.bit_length(), m, q, r, sgn, tp_q[0]))
        q_cands.sort(key=lambda x: x[0])
        for _, m, q, r, sgn, (d1q, d2q, pq, gq, sgq) in q_cands[:3]:
            sub_q: Optional[list[tuple[str, int, int, int]]] = (
                [("*", d1q, d2q, pq)] if not de.has(pq) else []
            )
            if gq > 0:
                if de.has(gq):
                    sub_q.append(("+" if sgq == 1 else "-", pq, gq, q))
                else:
                    ga = _synthesize_best_marginal(gq, active_defs, active_sorted, de, depth=0)
                    if ga is not None:
                        sub_q.extend((op, ax, bx, rx) for rx, (op, ax, bx) in ga.items())
                        sub_q.append(("+" if sgq == 1 else "-", pq, gq, q))
                    else:
                        sub_q = None
            if sub_q is not None and q * m <= vl:
                prod = m * q
                sub_q.append(("*", m, q, prod))
                if r == 0:
                    consider_ops(sub_q)
                elif de.has(r) or r in active_set:
                    consider_ops(sub_q + [(sgn, prod, r, v)])
                else:
                    ra = _synthesize_best_marginal(r, active_defs, active_sorted, de, depth=0)
                    if ra is not None:
                        consider_ops(
                            sub_q
                            + [(op, ax, bx, rx) for rx, (op, ax, bx) in ra.items()]
                            + [(sgn, prod, r, v)]
                        )

    # 7. Bidirectional C99 MITM quotient-remainder probe over D_local + Universal U
    if depth >= 2 and v > 100:
        mitm_hits = de.mitm_probe(v, active_sorted, K=(12 if lns_fast else 16), fast=lns_fast)
        seen_mh: set[tuple[int, int]] = set()
        mh_rec = 0
        for a, q, r, sgn, _ in mitm_hits:
            if (a, q) in seen_mh:
                continue
            seen_mh.add((a, q))
            prod = a * q
            if prod <= 0 or prod > vl:
                continue
            op_r = "+" if sgn == 1 else "-"
            sub_m: list[tuple[str, int, int, int]] = [] if prod in active_set else [("*", a, q, prod)]
            if r == 0:
                consider_ops(sub_m if sub_m else [("*", a, q, prod)])
            elif r in active_set or de.has(r):
                consider_ops(sub_m + [(op_r, prod, r, v)])
            elif mh_rec < (1 if lns_fast else 2) and _can_beat_with_missing(sub_m, r):
                mh_rec += 1
                rec_d_m = 1 if (best_added is None or len(best_added) > 6) else 0
                r_added = _synthesize_best_marginal(r, active_defs, active_sorted, de, depth=rec_d_m)
                if r_added is not None:
                    consider_ops(
                        list(sub_m)
                        + [(op, ax, bx, rx) for rx, (op, ax, bx) in r_added.items()]
                        + [(op_r, prod, r, v)]
                    )

    # 8. Two-Pointer Product Residual (C99 or Python; union pure D_local cached hits under allow_u=True)
    if v > 100:
        is_fast_tp = (depth <= 1)
        tp_k = 16 if depth >= 2 else 6
        tp_hits = list(de.two_pointer(v, K=tp_k, fast=is_fast_tp))
        if de.univ_ctx is not None:
            local_tp = de._tp_cache.get((v, False, is_fast_tp))
            if local_tp:
                tp_hits = tp_hits + list(local_tp[:tp_k])
        seen_tp: set[int] = set()
        unresolved_tp: list[tuple[int, int, str, int, list[tuple[str, int, int, int]]]] = []
        for d1, d2, prod, gap, sgn in tp_hits:
            if prod in seen_tp:
                continue
            seen_tp.add(prod)
            op_r = "+" if sgn == 1 else "-"
            sub = [("*", d1, d2, prod)] if not (prod in active_set or prod in seeds) else []
            if gap == 0:
                consider_ops(sub if sub else [("*", d1, d2, prod)])
            elif gap in active_set or de.has(gap):
                consider_ops(sub + [(op_r, prod, gap, v)])
            elif depth >= 2 and _can_beat_with_missing(sub, gap):
                unresolved_tp.append((gap.bit_length(), len(unresolved_tp), op_r, gap, sub))
        if unresolved_tp:
            unresolved_tp.sort(key=lambda x: (x[0], x[1]))
            rec_d_tp = 1 if (best_added is None or len(best_added) > 6) else 0
            for _, _, op_r, gap, sub in unresolved_tp[:(1 if lns_fast else 3)]:
                if not _can_beat_with_missing(sub, gap):
                    continue
                g_added = _synthesize_best_marginal(gap, active_defs, active_sorted, de, depth=rec_d_tp)
                if g_added is not None:
                    consider_ops(
                        list(sub)
                        + [(op, ax, bx, rx) for rx, (op, ax, bx) in g_added.items()]
                        + [(op_r, gap + v if op_r == "-" else v - gap, gap, v)]
                    )

    # 8b. C99 Dynamic Active-Pair Bridge (E = a OP b; T ~ E +- gap | E*q +- gap | E*d +- gap)
    if depth >= 2 and v > 100 and len(active_sorted) >= 2:
        ap_hits = de.act_probe(v, active_sorted, K=(10 if lns_fast else 12), fast=lns_fast)
        seen_ap: set[tuple[int, int]] = set()
        ap_rec = 0
        for op_ab, ax, bx, comb, mul_d, prod, gap, sgn, _ in ap_hits:
            if (comb, prod) in seen_ap:
                continue
            seen_ap.add((comb, prod))
            op_r = "+" if sgn == 1 else "-"
            if mul_d == 1:
                sub_ap = [] if comb in active_set else [(op_ab, ax, bx, comb)]
            elif prod in active_set or prod in seeds:
                sub_ap = []
            else:
                sub_ap = ([] if comb in active_set else [(op_ab, ax, bx, comb)]) + [("*", comb, mul_d, prod)]
            if gap == 0:
                if sub_ap:
                    consider_ops(sub_ap)
            elif gap in active_set or de.has(gap):
                consider_ops(sub_ap + [(op_r, prod, gap, v)])
            elif gap < (1 << 28) and ap_rec < (1 if lns_fast else 2) and _can_beat_with_missing(sub_ap, gap):
                ap_rec += 1
                rec_d_ap = 1 if (best_added is None or len(best_added) > 6) else 0
                g_added = _synthesize_best_marginal(gap, active_defs, active_sorted, de, depth=rec_d_ap)
                if g_added is not None:
                    consider_ops(
                        list(sub_ap)
                        + [(op, gx, gy, gr) for gr, (op, gx, gy) in g_added.items()]
                        + [(op_r, prod, gap, v)]
                    )

    # 9. C99 Bidirectional Forward-P2 x Backward-Shift/Divisor 3-factor (after shared engines)
    if enable_heavy and (not lns_fast or best_added is None) and depth >= 2 and v.bit_length() >= 28 and de.p2_size > 0 and (best_added is None or len(best_added) > 4):
        allow_rec = (best_added is None or len(best_added) > 7)
        bi_hits = de.bidir_probe(v, active_sorted, K=(10 if lns_fast else 14), fast=lns_fast)
        bi_rec = 0
        bi_lim = 1 if lns_fast else 3
        rec_d_bi = 1 if (best_added is None or len(best_added) > 6) else 0
        for d1, d2, pv, gq, sgn_q, d3, r, sgn_r, sh, sgn_sh, _ in bi_hits:
            gq_known = (gq == 0 or gq in active_set or gq in seeds or de.has(gq))
            r_known = (d3 <= 1 or r == 0 or r in active_set or r in seeds or de.has(r))
            used_rec = not (gq_known and r_known)
            if used_rec and not allow_rec:
                continue
            sub_b: list[tuple[str, int, int, int]] = []
            ok_b = True
            if pv not in active_set and pv not in seeds and not de.has(pv):
                sub_b.append(("*", d1, d2, pv))
            t2 = v if sgn_sh == 2 else (v - sh if sgn_sh == 1 else v + sh)
            if t2 <= 0 or t2 > vl:
                continue
            q = (pv + gq) if sgn_q == 1 else (pv - gq)
            if q <= 0 or q > vl:
                continue
            if gq > 0:
                op_q = "+" if sgn_q == 1 else "-"
                if gq_known:
                    if q not in active_set and q not in seeds:
                        sub_b.append((op_q, pv, gq, q))
                elif bi_rec < bi_lim:
                    bi_rec += 1
                    ga = _synthesize_best_marginal(gq, active_defs, active_sorted, de, depth=rec_d_bi)
                    if ga is None:
                        ok_b = False
                    else:
                        sub_b.extend((op, ax, bx, rx) for rx, (op, ax, bx) in ga.items())
                        if q not in active_set and q not in seeds:
                            sub_b.append((op_q, pv, gq, q))
                else:
                    ok_b = False
            if not ok_b:
                continue
            if d3 > 1:
                prod3 = q * d3
                if prod3 <= 0 or prod3 > vl:
                    continue
                if prod3 not in active_set and prod3 not in seeds:
                    sub_b.append(("*", q, d3, prod3))
                if r > 0:
                    op_r = "+" if sgn_r == 1 else "-"
                    if r_known:
                        if t2 not in active_set and t2 not in seeds:
                            sub_b.append((op_r, prod3, r, t2))
                    elif bi_rec < bi_lim:
                        bi_rec += 1
                        ra = _synthesize_best_marginal(r, active_defs, active_sorted, de, depth=rec_d_bi)
                        if ra is None:
                            ok_b = False
                        else:
                            sub_b.extend((op, ax, bx, rx) for rx, (op, ax, bx) in ra.items())
                            if t2 not in active_set and t2 not in seeds:
                                sub_b.append((op_r, prod3, r, t2))
                    else:
                        ok_b = False
                if not ok_b:
                    continue
            if sgn_sh != 2 and sh > 0:
                op_sh = "+" if sgn_sh == 1 else "-"
                sub_b.append((op_sh, t2, sh, v))
            if sub_b:
                consider_ops(sub_b)
                if best_added is not None and len(best_added) <= 3 and recipe_collector is None:
                    break

    # 10. C99 Multi-Layer Pruned Bidirectional BFS Tree (depth 0..5 meeting active / D / U / P2 / isqrt)
    if not _in_bypass and enable_heavy and depth >= 2 and v.bit_length() >= 34 and de.ctx is not None and (best_added is None or len(best_added) > 5):
        def _resolve_small_val(val_x: int, *, use_d1: bool = False) -> Optional[list[tuple[str, int, int, int]]]:
            if val_x == 0 or val_x in seeds or val_x in active_set or de.has(val_x):
                return []
            if val_x <= 1024:
                nx = _naf_ops(val_x, vl, de.powers)
                if nx:
                    return nx
            rx = _synthesize_best_marginal(
                val_x, active_defs, active_sorted, de,
                depth=(1 if (use_d1 and 1024 < val_x < (1 << 28)) else 0),
                _in_bypass=True,
            )
            if rx is not None:
                return [(op_r, ax, bx, rx_v) for rx_v, (op_r, ax, bx) in rx.items()]
            return None

        db_max_d = 5 if (not lns_fast and v.bit_length() >= 48 and (best_added is None or len(best_added) > 10)) else 4
        db_hits = de.deep_bidir_probe(
            v, active_sorted,
            beam_w=(20 if lns_fast else 34),
            max_depth=db_max_d,
            K=(4 if lns_fast else 5),
            fast=lns_fast,
        )
        for db_i, dbh in enumerate(db_hits):
            leaf = dbh["leaf"]
            ops_d: list[tuple[str, int, int, int]] = []
            ok_d = True
            allow_d1 = (db_i == 0 and (best_added is None or len(best_added) > 7))
            p2_info = dbh["p2"]
            if p2_info is not None:
                d1, d2, gq, sgq = p2_info
                pv = d1 * d2
                if pv > vl:
                    continue
                if pv not in active_set and pv not in seeds:
                    ops_d.append(("*", d1, d2, pv))
                if gq > 0:
                    g_ops = _resolve_small_val(gq, use_d1=allow_d1)
                    if g_ops is None:
                        continue
                    ops_d.extend(g_ops)
                    if leaf not in active_set and leaf not in seeds:
                        ops_d.append(("+" if sgq == 1 else "-", pv, gq, leaf))
            elif leaf not in active_set and leaf not in seeds and not de.has(leaf):
                l_ops = _resolve_small_val(leaf, use_d1=allow_d1)
                if l_ops is None:
                    continue
                ops_d.extend(l_ops)

            cur_v = leaf
            for kind, sgn, mul_v, rem_v, par_v in dbh["steps"]:
                if par_v <= 0 or par_v > vl:
                    ok_d = False
                    break
                if kind == 1:
                    if mul_v > 1:
                        m_ops = _resolve_small_val(mul_v, use_d1=allow_d1)
                        if m_ops is None:
                            ok_d = False
                            break
                        ops_d.extend(m_ops)
                    prod = cur_v * mul_v
                    if prod <= 0 or prod > vl:
                        ok_d = False
                        break
                    if rem_v == 0:
                        if prod != par_v:
                            ok_d = False
                            break
                        if par_v not in active_set and par_v not in seeds:
                            ops_d.append(("*", cur_v, mul_v, par_v))
                    else:
                        if prod not in active_set and prod not in seeds:
                            ops_d.append(("*", cur_v, mul_v, prod))
                        r_ops = _resolve_small_val(rem_v, use_d1=allow_d1)
                        if r_ops is None:
                            ok_d = False
                            break
                        ops_d.extend(r_ops)
                        if par_v not in active_set and par_v not in seeds:
                            ops_d.append(("+" if sgn == 1 else "-", prod, rem_v, par_v))
                elif kind == 2:
                    sq = mul_v * mul_v
                    if sq <= 0 or sq > vl:
                        ok_d = False
                        break
                    if rem_v == 0:
                        if sq != par_v:
                            ok_d = False
                            break
                        if par_v not in active_set and par_v not in seeds:
                            ops_d.append(("*", mul_v, mul_v, par_v))
                    else:
                        if sq not in active_set and sq not in seeds:
                            ops_d.append(("*", mul_v, mul_v, sq))
                        r_ops = _resolve_small_val(rem_v, use_d1=allow_d1)
                        if r_ops is None:
                            ok_d = False
                            break
                        ops_d.extend(r_ops)
                        if par_v not in active_set and par_v not in seeds:
                            ops_d.append(("+" if sgn == 1 else "-", sq, rem_v, par_v))
                elif kind == 3:
                    sh_ops = _resolve_small_val(mul_v, use_d1=allow_d1)
                    if sh_ops is None:
                        ok_d = False
                        break
                    ops_d.extend(sh_ops)
                    if par_v not in active_set and par_v not in seeds:
                        ops_d.append(("+" if sgn == 1 else "-", cur_v, mul_v, par_v))
                else:
                    ok_d = False
                    break
                cur_v = par_v

            if ok_d and cur_v == v and ops_d:
                consider_ops(ops_d)

            # Stage F: Top-step intermediate bypass (re-synthesize top-level child via full depth=1/2)
            # Fixes e.g. isqrt root `435269` taking 12 ops in greedy C99 walk vs 9 ops via TP/smooth.
            stps = dbh["steps"]
            if db_i < (1 if lns_fast else 3) and stps and (best_added is None or len(best_added) >= 7):
                top_cut = stps[-1]
                lk, lsgn, lmul, lrem, lpar = top_cut
                if lpar == v:
                    lprev = stps[-2][4] if len(stps) >= 2 else leaf
                    if lk == 2 and lmul < v:
                        sub_reqs = [lmul] + ([lrem] if lrem > 0 else [])
                    elif lk == 1 and lprev < v:
                        sub_reqs = [lprev, lmul] + ([lrem] if lrem > 0 else [])
                    elif lk == 3 and lprev < v:
                        sub_reqs = [lprev, lmul]
                    else:
                        sub_reqs = []
                    if sub_reqs:
                        sim_d = dict(active_defs)
                        sim_s = list(active_sorted)
                        ok_bp = True
                        for rvi, rv in enumerate(sub_reqs):
                            if rv == 0 or rv in sim_d or rv in seeds:
                                continue
                            rv_d = 2 if (rvi == 0 and 16 <= rv.bit_length() <= 42) else 1
                            add_rv = _synthesize_best_marginal(
                                rv, sim_d, sim_s, de, depth=rv_d, enable_heavy=False, _in_bypass=True
                            )
                            if add_rv is None:
                                ok_bp = False
                                break
                            sim_d.update(add_rv)
                            sim_s = sorted(set(sim_d.keys()) | seeds)
                            if len(sim_d) - len(active_defs) >= (len(best_added) if best_added is not None else 28):
                                ok_bp = False
                                break
                        if ok_bp:
                            tail_ops: list[tuple[str, int, int, int]] = []
                            if lk == 2:
                                sq = lmul * lmul
                                if 0 < sq <= vl:
                                    if lrem == 0 and sq == v:
                                        tail_ops.append(("*", lmul, lmul, v))
                                    elif lrem > 0:
                                        tail_ops.append(("*", lmul, lmul, sq))
                                        tail_ops.append(("+" if lsgn == 1 else "-", sq, lrem, v))
                            elif lk == 1:
                                pr = lprev * lmul
                                if 0 < pr <= vl:
                                    if lrem == 0 and pr == v:
                                        tail_ops.append(("*", lprev, lmul, v))
                                    elif lrem > 0:
                                        tail_ops.append(("*", lprev, lmul, pr))
                                        tail_ops.append(("+" if lsgn == 1 else "-", pr, lrem, v))
                            elif lk == 3:
                                tail_ops.append(("+" if lsgn == 1 else "-", lprev, lmul, v))
                            if tail_ops:
                                bp_ops = [
                                    (op_x, ax_x, bx_x, rx_x)
                                    for rx_x, (op_x, ax_x, bx_x) in sim_d.items()
                                    if rx_x not in active_defs
                                ] + tail_ops
                                consider_ops(bp_ops)

    return _finish(best_added)


# ---------------------------------------------------------------------------
# Optional Tight Bounded HiGHS MILP Polish
# ---------------------------------------------------------------------------

def _build_hypergraph_lp_data(
    req_targets: list[int],
    free_set: set[int],
    edges: list[tuple[str, int, int, int]],
    banned_cycles: list[list[int]],
):
    """Build sparse CSC LP/MILP matrices for directed hypergraph extraction."""
    import numpy as np
    import scipy.sparse as sp

    all_vals: set[int] = set(req_targets)
    for _, a, b, res in edges:
        all_vals.add(a)
        all_vals.add(b)
        all_vals.add(res)
    non_free = sorted(all_vals - free_set)
    val_to_idx = {v: i for i, v in enumerate(non_free)}
    nv = len(non_free)
    ne = len(edges)
    if nv == 0 or ne == 0 or any(t not in val_to_idx for t in req_targets):
        return None

    out_edges: dict[int, list[int]] = defaultdict(list)
    for ei, (_, _, _, res) in enumerate(edges):
        vi = val_to_idx.get(res)
        if vi is not None:
            out_edges[vi].append(ei)

    n_vars = nv + ne
    c = np.zeros(n_vars, dtype=float)
    c[:nv] = 1.0
    c[nv:] = 0.001

    lb_v = np.zeros(n_vars, dtype=float)
    ub_v = np.ones(n_vars, dtype=float)
    for t in req_targets:
        lb_v[val_to_idx[t]] = 1.0

    rows: list[int] = []
    cols: list[int] = []
    vals_sp: list[float] = []
    b_u: list[float] = []
    cov_row: dict[int, int] = {}
    rc = 0

    for vi in range(nv):
        elist = out_edges.get(vi, [])
        if not elist:
            ub_v[vi] = 0.0
            continue
        cov_row[vi] = rc
        rows.append(rc)
        cols.append(vi)
        vals_sp.append(1.0)
        for ei in elist:
            rows.append(rc)
            cols.append(nv + ei)
            vals_sp.append(-1.0)
        b_u.append(0.0)
        rc += 1

    for ei, (_, a, b, _) in enumerate(edges):
        ia = val_to_idx.get(a)
        if ia is not None:
            rows.extend([rc, rc])
            cols.extend([nv + ei, ia])
            vals_sp.extend([1.0, -1.0])
            b_u.append(0.0)
            rc += 1
        ib = val_to_idx.get(b)
        if ib is not None and b != a:
            rows.extend([rc, rc])
            cols.extend([nv + ei, ib])
            vals_sp.extend([1.0, -1.0])
            b_u.append(0.0)
            rc += 1

    for cyc in banned_cycles:
        for ei in cyc:
            rows.append(rc)
            cols.append(nv + ei)
            vals_sp.append(1.0)
        b_u.append(float(len(cyc) - 1))
        rc += 1

    A = sp.csc_matrix((vals_sp, (rows, cols)), shape=(rc, n_vars))
    b_l = np.full(rc, -np.inf, dtype=float)
    b_u_arr = np.asarray(b_u, dtype=float)
    return non_free, val_to_idx, out_edges, c, lb_v, ub_v, A, b_l, b_u_arr, cov_row


def _solve_hypergraph_milp(
    req_targets: list[int],
    free_set: set[int],
    edge_set: set[tuple[str, int, int, int]],
    cur_sub_len: int,
    *,
    base_defs: Optional[dict[int, tuple[str, int, int]]] = None,
    cpsat_workers: Optional[int] = None,
    time_limit: float = 1.0,
    mip_rel_gap: float = 0.005,
    max_cut_iters: int = 8,
    skip_cpsat: bool = False,
) -> Optional[dict[int, tuple[str, int, int]]]:
    """
    Exact directed hypergraph extraction over `edge_set` relative to `free_set`.
    Uses Warm-Started Multi-Worker OR-Tools CP-SAT with native acyclic rank
    constraints directly (no lazy cycle-cut overhead), keeping SciPy HiGHS only
    when OR-Tools is unavailable in non-strict mode.
    """
    t_hm0 = time.monotonic()
    filt_edges = sorted(e for e in edge_set if e[3] not in free_set)
    if not filt_edges:
        return None
    req = [t for t in req_targets if t not in free_set]
    if not req:
        return {}

    # Primary: Warm-Started Multi-Worker OR-Tools CP-SAT
    if not skip_cpsat:
        try:
            from ortools.sat.python import cp_model  # type: ignore

            reachable = set(free_set)
            ch = True
            while ch:
                ch = False
                for _, a, b, rv in filt_edges:
                    if rv not in reachable and a in reachable and b in reachable:
                        reachable.add(rv)
                        ch = True
            cp_edges = [
                e for e in filt_edges
                if e[0] in ("+", "-", "*", "/") and e[1] in reachable and e[2] in reachable and e[3] in reachable
            ]
            if not all(t in reachable for t in req):
                return None
            non_free = sorted({e[3] for e in cp_edges} | set(req))
            if not non_free:
                return {}
            v2i = {v: i for i, v in enumerate(non_free)}
            nv = len(non_free)
            m = cp_model.CpModel()
            use_v = [m.NewBoolVar(f"v{i}") for i in range(nv)]
            rank = [m.NewIntVar(0, nv, f"r{i}") for i in range(nv)]
            ine: list[list[int]] = [[] for _ in range(nv)]
            use_e = [m.NewBoolVar(f"e{ei}") for ei in range(len(cp_edges))]

            base_edges_n: set[tuple[str, int, int, int]] = set()
            topo_r: dict[int, int] = {s: 0 for s in free_set}
            if base_defs:
                base_edges_n = {
                    (op, min(a, b) if op in ("+", "*") else a, max(a, b) if op in ("+", "*") else b, rv)
                    for rv, (op, a, b) in base_defs.items()
                }
                rem_t = {k: v for k, v in base_defs.items() if k not in free_set}
                while rem_t:
                    prog = False
                    for rv, (_, a, b) in list(rem_t.items()):
                        if a in topo_r and b in topo_r:
                            topo_r[rv] = 1 + max(topo_r[a], topo_r[b])
                            del rem_t[rv]
                            prog = True
                    if not prog:
                        break

            for ei, (op, a, b, rv) in enumerate(cp_edges):
                ri = v2i[rv]
                ine[ri].append(ei)
                if a not in free_set:
                    ai = v2i[a]
                    m.AddImplication(use_e[ei], use_v[ai])
                    m.Add(rank[ri] >= rank[ai] + 1).OnlyEnforceIf(use_e[ei])
                if b not in free_set and b != a:
                    bi = v2i[b]
                    m.AddImplication(use_e[ei], use_v[bi])
                    m.Add(rank[ri] >= rank[bi] + 1).OnlyEnforceIf(use_e[ei])
                if base_edges_n:
                    en = (op, min(a, b) if op in ("+", "*") else a, max(a, b) if op in ("+", "*") else b, rv)
                    m.AddHint(use_e[ei], 1 if (en in base_edges_n or (op, a, b, rv) in base_edges_n) else 0)

            for i, v in enumerate(non_free):
                if not ine[i]:
                    m.Add(use_v[i] == 0)
                else:
                    m.Add(sum(use_e[ei] for ei in ine[i]) == use_v[i])
                if base_defs:
                    m.AddHint(use_v[i], 1 if v in base_defs else 0)
                    if v in topo_r:
                        m.AddHint(rank[i], topo_r[v])

            for t in req:
                m.Add(use_v[v2i[t]] == 1)
            if base_defs and all(t in base_defs or t in free_set for t in req):
                m.Add(sum(use_v) <= len(base_defs))
            m.Minimize(sum(use_v))

            rem_cp_m = float(time_limit) - (time.monotonic() - t_hm0)
            if rem_cp_m > 0.02:
                sv = cp_model.CpSolver()
                sv.parameters.max_time_in_seconds = max(0.05, rem_cp_m)
                env_w = os.environ.get("SANTA_CPSAT_WORKERS")
                nw = cpsat_workers if cpsat_workers is not None else (
                    int(env_w) if env_w and env_w.isdigit() else (1 if len(cp_edges) <= 800 else min(16, max(2, os.cpu_count() or 4)))
                )
                sv.parameters.num_search_workers = max(1, int(nw))
                status = sv.Solve(m)
                if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                    chosen: dict[int, tuple[str, int, int]] = {}
                    for ei, (op, a, b, rv) in enumerate(cp_edges):
                        if sv.BooleanValue(use_e[ei]):
                            chosen[rv] = (op, a, b)
                    keep: dict[int, tuple[str, int, int]] = {}
                    stk = list(req)
                    vis = set(free_set)
                    ok = True
                    while stk:
                        u = stk.pop()
                        if u in vis:
                            continue
                        if u not in chosen:
                            ok = False
                            break
                        vis.add(u)
                        keep[u] = chosen[u]
                        _, pa, pb = chosen[u]
                        if pa not in vis:
                            stk.append(pa)
                        if pb not in vis:
                            stk.append(pb)
                    if ok and len(keep) < cur_sub_len:
                        return keep
                    if status == cp_model.OPTIMAL:
                        return None
                if status in (cp_model.INFEASIBLE,):
                    return None
        except ImportError as exc_cp:
            diag_warn(
                "dag_cpsat",
                "ortools unavailable; install ortools for fast exact hypergraph extraction",
                exc_cp,
                fatal_in_strict=True,
            )
        except Exception as exc_cp2:
            diag_warn("dag_cpsat", "CP-SAT hypergraph solve failed; trying SciPy HiGHS backup", exc_cp2)

    if (float(time_limit) - (time.monotonic() - t_hm0)) <= 0.05:
        return None
    try:
        import numpy as np
        from scipy.optimize import milp, LinearConstraint, Bounds
    except ImportError as exc_sp:
        diag_warn("dag_highs", "Neither ortools nor scipy is available", exc_sp, fatal_in_strict=True)
        return None

    banned_cycles: list[list[int]] = []
    t0 = t_hm0
    for _ in range(max_cut_iters):
        rem_t = time_limit - (time.monotonic() - t0)
        if rem_t <= 0.02:
            break
        built = _build_hypergraph_lp_data(req, free_set, filt_edges, banned_cycles)
        if built is None:
            return None
        non_free, val_to_idx, _, c, lb_v, ub_v, A, b_l, b_u_arr, _ = built
        nv = len(non_free)
        ne = len(filt_edges)
        n_vars = nv + ne

        res = milp(
            c=c,
            integrality=np.ones(n_vars),
            bounds=Bounds(lb_v, ub_v),
            constraints=LinearConstraint(A, b_l, b_u_arr),
            options={"time_limit": max(0.05, rem_t), "mip_rel_gap": mip_rel_gap},
        )
        if res.x is None:
            return None

        sel_edges = [ei for ei in range(ne) if res.x[nv + ei] > 0.5]
        adj: dict[int, tuple[str, int, int]] = {}
        edge_by_res: dict[int, int] = {}
        for ei in sel_edges:
            op, a, b, rv = filt_edges[ei]
            if rv not in adj and rv not in free_set:
                adj[rv] = (op, a, b)
                edge_by_res[rv] = ei

        state: dict[int, int] = {}
        found_cyc: Optional[list[int]] = None
        path_vals: list[int] = []

        def dfs(u: int) -> bool:
            nonlocal found_cyc
            if u in free_set or state.get(u) == 1:
                return False
            if state.get(u) == 0:
                idx0 = path_vals.index(u)
                found_cyc = [edge_by_res[w] for w in path_vals[idx0:]]
                return True
            if u not in adj:
                return False
            state[u] = 0
            path_vals.append(u)
            _, pa, pb = adj[u]
            if dfs(pa) or dfs(pb):
                return True
            path_vals.pop()
            state[u] = 1
            return False

        for t in req:
            if dfs(t):
                break

        if found_cyc is None:
            keep: dict[int, tuple[str, int, int]] = {}
            stk = list(req)
            vis = set(free_set)
            ok = True
            while stk:
                u = stk.pop()
                if u in vis:
                    continue
                if u not in adj:
                    ok = False
                    break
                vis.add(u)
                keep[u] = adj[u]
                _, pa, pb = adj[u]
                if pa not in vis:
                    stk.append(pa)
                if pb not in vis:
                    stk.append(pb)
            if ok and len(keep) < cur_sub_len:
                return keep
            return None
        banned_cycles.append(found_cyc)
    return None


def _milp_polish(
    targets: list[int],
    seeds_set: set[int],
    cur_defs: dict[int, tuple[str, int, int]],
    candidate_recipes: dict[int, list[dict[int, tuple[str, int, int]]]],
    *,
    max_edges: int = 3500,
    time_limit: float = 2.0,
    cpsat_workers: Optional[int] = None,
) -> Optional[dict[int, tuple[str, int, int]]]:
    """
    Formulate a bounded MILP over the union of `cur_defs` and top compact
    target recipes (up to `max_edges` candidate edges) via `scipy.optimize.milp` (HiGHS).
    Returns an improved acyclic `defs` dict, or None if unavailable / slower / larger.
    """
    base_edges: set[tuple[str, int, int, int]] = set()
    for res, (op, a, b) in cur_defs.items():
        base_edges.add((op, a, b, res))
    if len(base_edges) > max_edges:
        return None

    sorted_recs_by_t = {
        t: sorted(candidate_recipes.get(t, []), key=len)
        for t in targets
    }
    edge_set: set[tuple[str, int, int, int]] = set(base_edges)
    for rec_cap in (7, 5, 4, 3, 2, 1):
        cand_edges = set(base_edges)
        for t in targets:
            for rmap in sorted_recs_by_t[t][:rec_cap]:
                for res, (op, a, b) in rmap.items():
                    cand_edges.add((op, a, b, res))
        if len(cand_edges) <= max_edges:
            edge_set = cand_edges
            break

    if len(edge_set) > max_edges or len(edge_set) <= len(cur_defs):
        return None

    return _solve_hypergraph_milp(
        targets, seeds_set, edge_set, len(cur_defs),
        base_defs=cur_defs, cpsat_workers=cpsat_workers, time_limit=time_limit, mip_rel_gap=0.0,
    )


def _hypergraph_colgen(
    targets: list[int],
    seeds_set: set[int],
    cur_defs: dict[int, tuple[str, int, int]],
    cand_recipes: dict[int, list[dict[int, tuple[str, int, int]]]],
    de: DictEngine,
    smooth_map: dict[int, list[list[tuple[str, int, int, int]]]],
    *,
    max_edges: int = 3600,
    time_limit: float = 2.4,
    cpsat_workers: Optional[int] = None,
) -> Optional[dict[int, tuple[str, int, int]]]:
    """
    Dual/LP-Support Guided Directed Steiner Hypergraph Column Generation + exact MILP.
    Alternates LP relaxation (`scipy.optimize.linprog` HiGHS) with marginal/bidir
    pricing over active LP hub support `S_lp`, then extracts an optimal cycle-free DAG.
    """
    try:
        import numpy as np
        from scipy.optimize import linprog
    except ImportError:
        return _milp_polish(
            targets, seeds_set, cur_defs, cand_recipes,
            max_edges=max_edges, time_limit=time_limit, cpsat_workers=cpsat_workers,
        )

    base_edges: set[tuple[str, int, int, int]] = {
        (op, a, b, res) for res, (op, a, b) in cur_defs.items()
    }
    if len(base_edges) > max_edges:
        return None

    sorted_recs_by_t = {
        t: sorted(cand_recipes.get(t, []), key=len)
        for t in targets
    }
    init_cap = max(len(base_edges) + 128, int(max_edges * 0.72))
    edge_set: set[tuple[str, int, int, int]] = set(base_edges)
    for rec_cap in (7, 5, 4, 3, 2, 1):
        cand_edges = set(base_edges)
        for t in targets:
            for rmap in sorted_recs_by_t[t][:rec_cap]:
                for res, (op, a, b) in rmap.items():
                    cand_edges.add((op, a, b, res))
        if len(cand_edges) <= init_cap:
            edge_set = cand_edges
            break

    t0 = time.monotonic()
    req_targets = [t for t in targets if t not in seeds_set]
    if not req_targets:
        return None

    # Pricing rounds guided by HiGHS LP relaxation
    for _ in range(3):
        elapsed = time.monotonic() - t0
        if elapsed > time_limit * 0.55 or len(edge_set) >= max_edges:
            break
        edges = sorted(edge_set)
        built = _build_hypergraph_lp_data(req_targets, seeds_set, edges, [])
        if built is None:
            break
        non_free, val_to_idx, out_edges, c, lb_v, ub_v, A, _, b_u_arr, cov_row = built
        nv = len(non_free)
        ne = len(edges)
        res_lp = linprog(
            c=c,
            A_ub=A,
            b_ub=b_u_arr,
            bounds=list(zip(lb_v.tolist(), ub_v.tolist())),
            method="highs",
            options={"time_limit": min(0.30, max(0.05, time_limit * 0.25))},
        )
        if res_lp.x is None:
            break

        y_lp = res_lp.x[:nv]
        x_lp = res_lp.x[nv:]

        # Build cycle-free LP hub support basis via Kahn topological order from seeds
        cand_by_res: dict[int, list[tuple[float, tuple[str, int, int, int]]]] = defaultdict(list)
        for ei, (op, a, b, res) in enumerate(edges):
            vi = val_to_idx.get(res)
            yw = float(y_lp[vi]) if vi is not None else 0.0
            xw = float(x_lp[ei])
            score_w = xw + 0.5 * yw + (0.25 if res in cur_defs and cur_defs[res] == (op, a, b) else 0.0)
            if yw >= 0.15 or xw >= 0.15 or res in cur_defs:
                cand_by_res[res].append((score_w, (op, a, b, res)))

        scored_edges: list[tuple[float, tuple[str, int, int, int]]] = []
        for res, el in cand_by_res.items():
            best_w, best_e = max(el, key=lambda it: it[0])
            scored_edges.append((best_w, best_e))
        scored_edges.sort(key=lambda it: -it[0])

        basis_defs: dict[int, tuple[str, int, int]] = {}
        known: set[int] = set(seeds_set)
        for _pass in range(max(32, len(cur_defs))):
            progressed = False
            for sw, (op, a, b, res) in scored_edges:
                if res in known:
                    continue
                if a in known and b in known and (sw >= 0.22 or res in cur_defs):
                    basis_defs[res] = (op, a, b)
                    known.add(res)
                    progressed = True
            if not progressed:
                break

        # Reverse adjacency on basis_defs so removing target `t` excludes its dependents cleanly
        rev_children: dict[int, list[int]] = defaultdict(list)
        for u, (_, pa, pb) in basis_defs.items():
            if pa in basis_defs:
                rev_children[pa].append(u)
            if pb in basis_defs and pb != pa:
                rev_children[pb].append(u)

        # Rank pricing targets by fractional splitting + dual marginal + out-degree
        ineq_marg = getattr(getattr(res_lp, "ineqlin", None), "marginals", None)
        tgt_rank: list[tuple[float, int]] = []
        for t in req_targets:
            ti = val_to_idx[t]
            elist = out_edges.get(ti, [])
            frac_cnt = sum(1 for ei in elist if 0.04 < x_lp[ei] < 0.96)
            dual_p = 0.0
            if ineq_marg is not None and ti in cov_row:
                dual_p = abs(float(ineq_marg[cov_row[ti]]))
            tgt_rank.append((frac_cnt * 2.0 + dual_p + 0.05 * t.bit_length(), t))
        tgt_rank.sort(key=lambda it: (-it[0], it[1]))

        added_edges = 0
        for _, pt in tgt_rank[:12]:
            if (time.monotonic() - t0) > time_limit * 0.55 or len(edge_set) >= max_edges:
                break
            excl: set[int] = {pt}
            stk_e = [pt]
            while stk_e:
                u = stk_e.pop()
                for ch in rev_children.get(u, ()):
                    if ch not in excl:
                        excl.add(ch)
                        stk_e.append(ch)
            sub_basis = {u: e for u, e in basis_defs.items() if u not in excl}
            sub_sorted = sorted(set(sub_basis.keys()) | seeds_set)
            col_cg: list[dict[int, tuple[str, int, int]]] = []
            add_pt = _synthesize_best_marginal(
                pt, sub_basis, sub_sorted, de, depth=2,
                extra_cands=smooth_map.get(pt), recipe_collector=col_cg, enable_heavy=True,
            )
            cands_pool = list(col_cg[:4])
            if add_pt is not None:
                cands_pool.append(add_pt)
            for rmap in cands_pool:
                if len(edge_set) >= max_edges:
                    break
                full_r = dict(sub_basis)
                full_r.update(rmap)
                # Keep only transitive ancestors of pt not exceeding compact limit
                keep_pt: dict[int, tuple[str, int, int]] = {}
                stk_p = [pt]
                vis_p = set(seeds_set)
                ok_p = True
                while stk_p:
                    u = stk_p.pop()
                    if u in vis_p:
                        continue
                    if u not in full_r:
                        ok_p = False
                        break
                    vis_p.add(u)
                    op_u, a_u, b_u = full_r[u]
                    keep_pt[u] = (op_u, a_u, b_u)
                    if a_u not in vis_p:
                        stk_p.append(a_u)
                    if b_u not in vis_p:
                        stk_p.append(b_u)
                if ok_p:
                    new_cnt = 0
                    for ru, (rop, ra, rb) in keep_pt.items():
                        ed = (rop, ra, rb, ru)
                        if ed not in edge_set:
                            edge_set.add(ed)
                            added_edges += 1
                            new_cnt += 1
                    if new_cnt > 0 and len(keep_pt) <= 32:
                        cand_recipes[pt].append(keep_pt)
        if added_edges == 0:
            break

    rem_t = max(0.35, time_limit - (time.monotonic() - t0))
    return _solve_hypergraph_milp(
        targets, seeds_set, edge_set, len(cur_defs),
        base_defs=cur_defs, cpsat_workers=cpsat_workers, time_limit=rem_t, mip_rel_gap=0.0,
    )


def _prune_dag_local(
    dmap: dict[int, tuple[str, int, int]],
    req: list[int],
    seeds_set: set[int],
) -> dict[int, tuple[str, int, int]]:
    """Prune `dmap` to only nodes backward-reachable from `req` outside `seeds_set`."""
    keep: dict[int, tuple[str, int, int]] = {}
    stk = list(req)
    vis = set(seeds_set)
    while stk:
        u = stk.pop()
        if u in vis or u not in dmap:
            continue
        vis.add(u)
        op, a, b = dmap[u]
        keep[u] = (op, a, b)
        if a not in vis:
            stk.append(a)
        if b not in vis:
            stk.append(b)
    return keep


def _can_merge_acyclic(
    base_defs: dict[int, tuple[str, int, int]],
    rc: dict[int, tuple[str, int, int]],
    seeds_set: set[int],
) -> bool:
    """
    Return True iff adding only the new (non-existing) keys of `rc` into `base_defs`
    yields a closed, strictly acyclic DAG (never overwriting existing `base_defs` entries).
    """
    if not rc:
        return True
    base_keys = set(base_defs.keys()) | seeds_set
    rc_new = {k: v for k, v in rc.items() if k not in base_keys}
    if not rc_new:
        return True
    all_known = base_keys | set(rc_new.keys())
    for k, (_, a, b) in rc_new.items():
        if a not in all_known or b not in all_known or a == k or b == k:
            return False
    # 3-color iterative DFS on rc_new (0=unvisited, 1=visiting, 2=done)
    state: dict[int, int] = {}
    for root in rc_new:
        if state.get(root, 0) == 2:
            continue
        stk: list[tuple[int, int]] = [(root, 0)]
        while stk:
            u, phase = stk.pop()
            if phase == 1:
                state[u] = 2
                continue
            st = state.get(u, 0)
            if st == 2:
                continue
            if st == 1:
                return False
            state[u] = 1
            stk.append((u, 1))
            _, a, b = rc_new[u]
            for par in (a, b):
                if par in rc_new:
                    pst = state.get(par, 0)
                    if pst == 1:
                        return False
                    if pst == 0:
                        stk.append((par, 0))
    return True


def _compress_private_glue_hubs(
    cur_defs: dict[int, tuple[str, int, int]],
    targets: list[int],
    seeds_set: set[int],
    de: DictEngine,
    cand_recipes: dict[int, list[dict[int, tuple[str, int, int]]]],
    *,
    accept_fn: Callable[[dict[int, tuple[str, int, int]]], bool],
    time_budget: float = 0.45,
) -> dict[int, tuple[str, int, int]]:
    """
    Mine single-owner intermediate glue nodes (`14..52b`) across distinct target cones for
    near-differences, small affine multiples (`dst = q * src +- d`), shifted-window collisions,
    and shared divisors (`gcd >= 2^12`), collapsing private chains into shared multi-target hubs.
    """
    if time_budget < 0.08 or len(cur_defs) < 12 or len(targets) < 3:
        return cur_defs

    t0 = time.monotonic()
    t_set = set(targets)
    vl = de.vl
    work_d = dict(cur_defs)

    def _compute_users(dmap: dict[int, tuple[str, int, int]]) -> dict[int, set[int]]:
        u_map: dict[int, set[int]] = defaultdict(set)
        for tk in targets:
            stk = [tk]
            vis = set(seeds_set)
            while stk:
                node = stk.pop()
                if node in vis or node not in dmap:
                    continue
                vis.add(node)
                u_map[node].add(tk)
                _, pa, pb = dmap[node]
                stk.append(pa)
                stk.append(pb)
        return u_map

    def _strip_subtrees(dmap: dict[int, tuple[str, int, int]], stop_nodes: set[int]) -> dict[int, tuple[str, int, int]]:
        keep: dict[int, tuple[str, int, int]] = {}
        stk = [tk for tk in targets if tk not in stop_nodes]
        vis = set(seeds_set)
        while stk:
            node = stk.pop()
            if node in vis or node in stop_nodes or node not in dmap:
                continue
            vis.add(node)
            op, pa, pb = dmap[node]
            keep[node] = (op, pa, pb)
            if pa not in vis and pa not in stop_nodes:
                stk.append(pa)
            if pb not in vis and pb not in stop_nodes:
                stk.append(pb)
        return keep

    def _synth_small(val: int, base_d: dict[int, tuple[str, int, int]], base_srt: list[int], max_n: int = 10) -> Optional[dict[int, tuple[str, int, int]]]:
        if val <= 0 or val > vl:
            return None
        if val in base_d or val in seeds_set:
            return {}
        if val <= 65536 or de.has(val):
            nops = _naf_ops(val, vl, de.powers) if not de.has(val) else None
            if nops and len(nops) <= max_n:
                nd = _sub_dag_new_nodes(nops, base_d, de, max_nodes=max_n)
                if nd is not None and val in nd:
                    return nd
        added = _synthesize_best_marginal(
            val, base_d, base_srt, de, depth=1, enable_heavy=False, lns_fast=True,
        )
        if added is not None and len(added) <= max_n and val in added:
            return added
        return None

    for _round in range(2):
        if (time.monotonic() - t0) > time_budget * 0.78:
            break
        users = _compute_users(work_d)
        glue_nodes: list[tuple[int, int, int]] = []  # (val, priv_est, owner_target)
        src_pool: list[tuple[int, int]] = []         # (val, single_owner_or_-1)
        for u, us in users.items():
            if u in t_set or not (14 <= u.bit_length() <= 52):
                continue
            if len(us) == 1:
                own_t = next(iter(us))
                src_pool.append((u, own_t))
                # Quick bound on exclusive single-owner subtree under u
                seen_p = {u}
                stk_p = [u]
                while stk_p and len(seen_p) < 16:
                    cur_p = stk_p.pop()
                    d_p = work_d.get(cur_p)
                    if d_p is None:
                        continue
                    for ch_p in (d_p[1], d_p[2]):
                        if ch_p not in seen_p and ch_p in users and len(users[ch_p]) == 1:
                            seen_p.add(ch_p)
                            stk_p.append(ch_p)
                if len(seen_p) >= 3:
                    glue_nodes.append((u, len(seen_p), own_t))
            else:
                src_pool.append((u, -1))

        if not glue_nodes:
            break

        owner_map = {u: own for u, _, own in glue_nodes}
        priv_map = {u: pv for u, pv, _ in glue_nodes}
        src_pool.sort(key=lambda x: x[0])

        # 1. Affine / differential cross-cone glue candidates
        aff_cands: list[tuple[int, int, int, int, int, str]] = []
        n_sp = len(src_pool)
        for i in range(n_sp):
            a_v, own_a = src_pool[i]
            a_bl = a_v.bit_length()
            for j in range(i + 1, min(n_sp, i + 10)):
                b_v, own_b = src_pool[j]
                if own_a != -1 and own_b == own_a:
                    continue
                b_bl = b_v.bit_length()
                diff = b_v - a_v
                if b_v in priv_map and diff.bit_length() <= b_bl - 7:
                    sv = priv_map[b_v] - max(1, diff.bit_length() // 3)
                    if sv >= 2:
                        aff_cands.append((sv, a_v, b_v, 1, diff, "+"))
                if a_v in priv_map and diff.bit_length() <= a_bl - 7 and (own_b == -1 or own_b != own_a):
                    sv = priv_map[a_v] - max(1, diff.bit_length() // 3)
                    if sv >= 2:
                        aff_cands.append((sv, b_v, a_v, 1, diff, "-"))

            # Small multiples b_v ≈ q * a_v +- d across private targets
            if own_a == -1 or a_v in priv_map:
                for j in range(i + 1, n_sp):
                    b_v, own_b = src_pool[j]
                    if b_v not in priv_map or (own_a != -1 and own_b == own_a):
                        continue
                    q_est = (b_v + (a_v >> 1)) // a_v
                    if q_est > 64:
                        break
                    if q_est >= 2 and q_est * a_v <= vl:
                        d_m = abs(b_v - q_est * a_v)
                        if d_m == 0 or d_m.bit_length() <= b_v.bit_length() - 9:
                            sv = priv_map[b_v] - (0 if d_m == 0 else max(1, d_m.bit_length() // 3)) - (0 if (q_est & (q_est - 1) == 0) else 2)
                            if sv >= 2:
                                aff_cands.append((sv, a_v, b_v, q_est, d_m, "+" if b_v >= q_est * a_v else "-"))

        # Shifted window buckets across private/shared pool
        for sh_g in (14, 18, 22):
            bkt_g: dict[int, list[tuple[int, int]]] = defaultdict(list)
            for u_g, own_g in src_pool:
                if u_g.bit_length() > sh_g + 4:
                    bkt_g[u_g >> sh_g].append((u_g, own_g))
            for grp_g in bkt_g.values():
                if len(grp_g) >= 2:
                    a_g, oa_g = grp_g[0]
                    for b_g, ob_g in grp_g[1:5]:
                        if oa_g != -1 and oa_g == ob_g:
                            continue
                        d_g = b_g - a_g
                        if b_g in priv_map and 0 < d_g.bit_length() <= b_g.bit_length() - 7:
                            sv = priv_map[b_g] - max(1, d_g.bit_length() // 3)
                            if sv >= 2:
                                aff_cands.append((sv, a_g, b_g, 1, d_g, "+"))

        aff_cands.sort(key=lambda x: (-x[0], x[4], x[2]))
        seen_dst: set[int] = set()
        committed_any = False

        for _, src_u, dst_u, q_m, diff_v, sgn in aff_cands[:36]:
            if (time.monotonic() - t0) > time_budget:
                break
            if dst_u in seen_dst or dst_u not in work_d or src_u not in work_d:
                continue
            seen_dst.add(dst_u)
            base_wo = _strip_subtrees(work_d, {dst_u})
            if src_u not in base_wo or len(work_d) - len(base_wo) < 3:
                continue
            base_srt = sorted(set(base_wo.keys()) | seeds_set)
            bridge: dict[int, tuple[str, int, int]] = {}
            ok_br = True
            if q_m > 1:
                if q_m not in base_wo and q_m not in seeds_set:
                    add_q = _synth_small(q_m, base_wo, base_srt, max_n=5)
                    if add_q is None:
                        ok_br = False
                    else:
                        bridge.update(add_q)
                if ok_br:
                    prod_v = src_u * q_m
                    if prod_v > vl:
                        ok_br = False
                    elif prod_v not in base_wo and prod_v not in seeds_set and prod_v != dst_u:
                        bridge[prod_v] = ("*", src_u, q_m)
            else:
                prod_v = src_u
            if not ok_br:
                continue
            if diff_v > 0:
                if diff_v not in base_wo and diff_v not in bridge and diff_v not in seeds_set:
                    cur_b = dict(base_wo)
                    cur_b.update(bridge)
                    add_d = _synth_small(diff_v, cur_b, sorted(set(cur_b) | seeds_set), max_n=max(2, len(work_d) - len(base_wo) - len(bridge) - 2))
                    if add_d is None:
                        ok_br = False
                    else:
                        bridge.update(add_d)
                if ok_br and dst_u not in base_wo:
                    bridge[dst_u] = (sgn, prod_v, diff_v)
            elif dst_u not in base_wo and q_m > 1:
                bridge[dst_u] = ("*", src_u, q_m)
            if not ok_br or dst_u not in bridge:
                continue
            cand_all = dict(base_wo)
            cand_all.update(bridge)
            cand_p = _prune_dag_local(cand_all, targets, seeds_set)
            if (
                len(cand_p) < len(work_d)
                and all(t in cand_p or t in seeds_set for t in targets)
                and _can_merge_acyclic({}, cand_p, seeds_set)
                and accept_fn(cand_p)
            ):
                work_d = cand_p
                committed_any = True
                own_t = owner_map.get(dst_u)
                if own_t is not None and own_t in work_d:
                    cone_t = _prune_dag_local(work_d, [own_t], seeds_set)
                    if cone_t:
                        cand_recipes.setdefault(own_t, []).append(cone_t)

        # 2. Cross-cone Glue GCD extraction on heaviest remaining private glue nodes
        heavy_glue = sorted((it for it in glue_nodes if it[0] in work_d and it[1] >= 4), key=lambda x: (-x[1], x[0]))[:48]
        gcd_cands: list[tuple[int, int, int, int, int]] = []
        for ia in range(len(heavy_glue)):
            ua, pva, oa = heavy_glue[ia]
            for ib in range(ia + 1, len(heavy_glue)):
                ub, pvb, ob = heavy_glue[ib]
                if oa == ob:
                    continue
                g_uv = math.gcd(ua, ub)
                if g_uv >= 4096 and g_uv < ua and g_uv < ub:
                    qa_g, qb_g = ua // g_uv, ub // g_uv
                    if qa_g >= 4 and qb_g >= 4 and qa_g.bit_length() <= ua.bit_length() - 10 and qb_g.bit_length() <= ub.bit_length() - 10:
                        gcd_cands.append((pva + pvb + g_uv.bit_length(), g_uv, ua, ub, oa))
        gcd_cands.sort(reverse=True)
        for _, g_uv, ua, ub, oa in gcd_cands[:8]:
            if (time.monotonic() - t0) > time_budget:
                break
            if ua not in work_d or ub not in work_d:
                continue
            base_wo = _strip_subtrees(work_d, {ua, ub})
            if len(work_d) - len(base_wo) < 6:
                continue
            cur_b = dict(base_wo)
            ok_g = True
            for val_n in (g_uv, ua // g_uv, ub // g_uv):
                if val_n not in cur_b and val_n not in seeds_set:
                    add_v = _synth_small(val_n, cur_b, sorted(set(cur_b) | seeds_set), max_n=8)
                    if add_v is None:
                        ok_g = False
                        break
                    cur_b.update(add_v)
            if not ok_g:
                continue
            cur_b[ua] = ("*", g_uv, ua // g_uv)
            cur_b[ub] = ("*", g_uv, ub // g_uv)
            cand_p = _prune_dag_local(cur_b, targets, seeds_set)
            if (
                len(cand_p) < len(work_d)
                and all(t in cand_p or t in seeds_set for t in targets)
                and _can_merge_acyclic({}, cand_p, seeds_set)
                and accept_fn(cand_p)
            ):
                work_d = cand_p
                committed_any = True
                if oa in work_d:
                    cone_t = _prune_dag_local(work_d, [oa], seeds_set)
                    if cone_t:
                        cand_recipes.setdefault(oa, []).append(cone_t)

        if not committed_any:
            break

    return work_d


def _merge_recipe_delta(
    active_defs: dict[int, tuple[str, int, int]],
    active_keys: frozenset[int],
    rc: dict[int, tuple[str, int, int]],
) -> dict[int, tuple[str, int, int]]:
    """Extract strictly new nodes `{k: v}` in `rc` not already in `active_keys`."""
    return {k: v for k, v in rc.items() if k not in active_keys and k not in active_defs}


def _extend_collected(
    dest: list[dict[int, tuple[str, int, int]]],
    col: list[dict[int, tuple[str, int, int]]],
    limit: int = 6,
) -> None:
    """Append compact sorted + diverse recipes from `col` (shortest first, never raw append order)."""
    if not col:
        return
    if len(col) <= limit:
        dest.extend(col)
        return
    ordered = sorted(col, key=len)
    # Keep shortest (limit - 2) + 2 distinct slightly larger hub candidates
    keep = list(ordered[: max(1, limit - 2)])
    tail_step = max(1, (len(ordered) - len(keep)) // 2)
    for idx in range(len(keep), len(ordered), tail_step):
        if len(keep) >= limit:
            break
        keep.append(ordered[idx])
    dest.extend(keep)


def _collect_target_pair_bridges(
    targets: list[int],
    seeds_set: set[int],
    de: "DictEngine",
    cur_defs: dict[int, tuple[str, int, int]],
    cand_recipes: dict[int, list[dict[int, tuple[str, int, int]]]],
    *,
    max_pairs: int = 40,
    deadline: Optional[float] = None,
    max_synth_calls: int = 48,
) -> int:
    """
    Stage F: Populate direct target-to-target and shared-factor bridge recipes
    into `cand_recipes` so both ML beams and hypergraph MILP can reverse orderings
    or connect nearby targets (`tb = ta + d`, `q*ta +- r`, `tb / q`, `gcd(ta, tb)`).
    """
    ts = sorted(set(targets) - seeds_set)
    if len(ts) > 56:
        ts = ts[:56]
    if len(ts) < 2:
        return 0

    vl = de.vl
    seed_sorted = sorted(seeds_set)
    dict_dag_cache: dict[tuple[int, bool], Optional[dict[int, tuple[str, int, int]]]] = {}
    synth_used = 0

    def _dict_dag(v: int, max_n: int = 10, allow_synth: bool = False) -> Optional[dict[int, tuple[str, int, int]]]:
        nonlocal synth_used
        if v <= 0 or v > vl:
            return None
        if v in seeds_set:
            return {}
        ck = (v, False)
        if ck in dict_dag_cache and dict_dag_cache[ck] is not None:
            return dict_dag_cache[ck]
        if (v, True) in dict_dag_cache:
            return dict_dag_cache[(v, True)]
        if ck not in dict_dag_cache:
            if de.has(v):
                d = de.get_dict_def(v)
                if d is not None:
                    res = _sub_dag_new_nodes([(d[0], d[1], d[2], v)], {}, de, max_nodes=max_n)
                    dict_dag_cache[ck] = res
                    if res is not None:
                        return res
            dict_dag_cache[ck] = None
        if (
            allow_synth
            and v <= (1 << 20)
            and synth_used < max_synth_calls
            and (deadline is None or time.monotonic() < deadline)
        ):
            synth_used += 1
            res_s = _synthesize_best_marginal(
                v, {}, seed_sorted, de, depth=1, enable_heavy=False
            )
            if res_s is not None and len(res_s) > max_n:
                res_s = None
            dict_dag_cache[(v, True)] = res_s
            return res_s
        return None

    seen_sigs: dict[int, set[tuple[tuple[int, str, int, int], ...]]] = {}
    for t in ts:
        seen_sigs[t] = {
            tuple(sorted((k, op, a, b) for k, (op, a, b) in rc.items()))
            for rc in cand_recipes.get(t, [])
        }

    added_cnt = 0

    def _push(tgt: int, rmap: dict[int, tuple[str, int, int]]) -> None:
        nonlocal added_cnt
        if tgt not in rmap or len(rmap) > 28:
            return
        sig = tuple(sorted((k, op, a, b) for k, (op, a, b) in rmap.items()))
        s_set = seen_sigs.setdefault(tgt, set())
        if sig not in s_set:
            s_set.add(sig)
            cand_recipes.setdefault(tgt, []).append(rmap)
            added_cnt += 1

    # 1. Exact algebraic bridges over all target pairs (ta < tb)
    close_pairs: list[tuple[int, int, int, int]] = []
    for i in range(len(ts)):
        if deadline is not None and time.monotonic() >= deadline:
            break
        ta = ts[i]
        b_ta = ta.bit_length()
        for j in range(i + 1, len(ts)):
            if deadline is not None and time.monotonic() >= deadline:
                break
            tb = ts[j]
            diff = tb - ta
            close_pairs.append((abs(tb.bit_length() - b_ta), diff, ta, tb))

            # Difference bridge (tb = ta + diff, ta = tb - diff)
            if diff > 0 and ((de.has(diff) and de.lookup_cost(diff) <= 6) or diff <= (1 << 16)):
                d_dag = _dict_dag(diff, 7, allow_synth=(diff <= (1 << 16)))
                if d_dag is not None:
                    if tb not in d_dag and ta not in d_dag:
                        _push(tb, {**d_dag, tb: ("+", ta, diff)})
                    if ta not in d_dag and tb not in d_dag:
                        _push(ta, {**d_dag, ta: ("-", tb, diff)})

            # Exact multiple bridge (tb = ta * q, ta = tb / q)
            if tb % ta == 0:
                q = tb // ta
                if q > 1 and de.has(q) and de.lookup_cost(q) <= 6:
                    q_dag = _dict_dag(q, 8)
                    if q_dag is not None:
                        if tb not in q_dag and ta not in q_dag:
                            _push(tb, {**q_dag, tb: ("*", ta, q)})
                        if ta not in q_dag and tb not in q_dag:
                            _push(ta, {**q_dag, ta: ("/", tb, q)})
            else:
                q0 = tb // ta
                for qv, op_r, rv in ((q0, "+", tb % ta), (q0 + 1, "-", (q0 + 1) * ta - tb)):
                    if qv >= 2 and rv > 0 and qv * ta <= vl and (
                        (de.has(qv) and de.lookup_cost(qv) <= 8)
                        or qv <= 65536
                    ):
                        if (de.has(rv) and de.lookup_cost(rv) <= 8) or (qv <= 4096 and rv <= (1 << 17)):
                            p = qv * ta
                            if p != ta and p != tb:
                                q_dag = _dict_dag(qv, 8, allow_synth=(qv <= 4096))
                                r_dag = _dict_dag(rv, 8, allow_synth=(rv <= (1 << 17)))
                                if q_dag is not None and r_dag is not None:
                                    rec = {**q_dag, **r_dag}
                                    if ta not in rec and p not in rec and tb not in rec and (op_r != "-" or p > rv):
                                        rec[p] = ("*", ta, qv)
                                        rec[tb] = (op_r, p, rv)
                                        _push(tb, rec)

            # Shared nontrivial GCD hub
            g = math.gcd(ta, tb)
            if 100 < g < ta and g not in seeds_set:
                q1, q2 = ta // g, tb // g
                if de.has(q1) and de.has(q2) and de.lookup_cost(q1) <= 5 and de.lookup_cost(q2) <= 5:
                    g_dag = _dict_dag(g, 8)
                    if g_dag is None:
                        g_dag = _synthesize_best_marginal(
                            g, {}, seed_sorted, de, depth=1, enable_heavy=False
                        )
                    if g_dag is not None and len(g_dag) <= 10:
                        q1_dag = _dict_dag(q1, 8)
                        q2_dag = _dict_dag(q2, 8)
                        if q1_dag is not None:
                            rec1 = {**g_dag, **q1_dag}
                            if ta not in rec1:
                                rec1[ta] = ("*", g, q1)
                                _push(ta, rec1)
                        if q2_dag is not None:
                            rec2 = {**g_dag, **q2_dag}
                            if tb not in rec2:
                                rec2[tb] = ("*", g, q2)
                                _push(tb, rec2)

            # Pre-multiplication & Overshoot-Division Target Bridges:
            # Check tb = k * (p' * ta +- pre_d) +- rem and tb = (p * ta +- err) / q
            q_rnd = max(1, (tb + (ta >> 1)) // ta)
            if 2 <= q_rnd <= 250 and q_rnd * ta <= vl:
                delta_ex = tb - q_rnd * ta
                cand_facs: set[int] = set()
                if delta_ex != 0:
                    g_qd = math.gcd(q_rnd, abs(delta_ex))
                    if g_qd > 1:
                        cand_facs.add(g_qd)
                for s_f in seed_sorted:
                    if 2 <= s_f <= 64 and (q_rnd % s_f) == 0:
                        cand_facs.add(s_f)
                for dv_f in range(2, min(33, q_rnd)):
                    if (q_rnd % dv_f) == 0:
                        cand_facs.add(dv_f)
                for k_f in sorted(cand_facs):
                    pp = q_rnd // k_f
                    pre_d = iround_div(delta_ex, k_f)
                    if pre_d == 0:
                        continue
                    base_in = pp * ta if pp > 1 else ta
                    inner = base_in + pre_d
                    if inner <= 0 or inner > vl:
                        continue
                    rem_post = tb - k_f * inner
                    if abs(rem_post) > max(64, k_f) or (abs(pre_d) > (1 << 18) and not de.has(abs(pre_d))):
                        continue
                    k_d = _dict_dag(k_f, 6, allow_synth=(k_f <= 1024))
                    pp_d = (_dict_dag(pp, 6, allow_synth=(pp <= 1024)) if pp > 1 else {})
                    pd_d = _dict_dag(abs(pre_d), 8, allow_synth=(abs(pre_d) <= (1 << 16)))
                    rp_d = (_dict_dag(abs(rem_post), 6, allow_synth=True) if rem_post != 0 else {})
                    if k_d is not None and pp_d is not None and pd_d is not None and rp_d is not None:
                        rec_pm = {**k_d, **pp_d, **pd_d, **rp_d}
                        if pp > 1 and base_in not in rec_pm and base_in not in seeds_set and base_in != tb:
                            rec_pm[base_in] = ("*", ta, pp)
                        op_in = "+" if pre_d > 0 else "-"
                        if (op_in != "-" or base_in > abs(pre_d)) and inner not in rec_pm and inner not in seeds_set and inner != ta and inner != tb:
                            rec_pm[inner] = (op_in, base_in, abs(pre_d))
                        outer = k_f * inner
                        if rem_post == 0:
                            if tb not in rec_pm and ta not in rec_pm and apply_op("*", inner, k_f, vl) == tb:
                                rec_pm[tb] = ("*", inner, k_f)
                                _push(tb, rec_pm)
                        elif outer <= vl and outer != tb and outer not in rec_pm and outer not in seeds_set:
                            rec_pm[outer] = ("*", inner, k_f)
                            op_out = "+" if rem_post > 0 else "-"
                            if (op_out != "-" or outer > abs(rem_post)) and tb not in rec_pm and ta not in rec_pm:
                                rec_pm[tb] = (op_out, outer, abs(rem_post))
                                _push(tb, rec_pm)

            # Perturbed rational convergent bridges: tb = (p * ta +- err) / q and symmetric reverse
            if ta > 1000 and tb > ta:
                p0, q_0, p1, q_1 = 0, 1, 1, 0
                x_cf, y_cf = tb, ta
                cf_added = 0
                while y_cf > 0 and cf_added < 3:
                    k_cf = x_cf // y_cf
                    p2, q2 = k_cf * p1 + p0, k_cf * q_1 + q_0
                    if q2 > 24 or p2 > 250:
                        break
                    p0, q_0, p1, q_1 = p1, q_1, p2, q2
                    x_cf, y_cf = y_cf, x_cf - k_cf * y_cf
                    if q_1 >= 2 and p1 >= 2 and max(p1 * ta, q_1 * tb) <= vl:
                        err_cf = abs(q_1 * tb - p1 * ta)
                        if err_cf * 200 <= q_1 * tb and (err_cf <= (1 << 17) or de.has(err_cf)):
                            p_d = _dict_dag(p1, 6, allow_synth=True)
                            q_d = _dict_dag(q_1, 6, allow_synth=True)
                            e_d = (_dict_dag(err_cf, 8, allow_synth=(err_cf <= (1 << 16))) if err_cf > 0 else {})
                            if p_d is not None and q_d is not None and e_d is not None:
                                rec_cf = {**p_d, **q_d, **e_d}
                                lhs = p1 * ta
                                rhs = q_1 * tb
                                if ta not in rec_cf and tb not in rec_cf and lhs != ta and lhs != tb:
                                    if lhs not in rec_cf and lhs not in seeds_set:
                                        rec_cf[lhs] = ("*", ta, p1)
                                    if err_cf == 0:
                                        if tb not in rec_cf:
                                            rec_cf[tb] = ("/", lhs, q_1)
                                            _push(tb, rec_cf)
                                            cf_added += 1
                                    elif rhs != lhs and rhs not in rec_cf and rhs not in seeds_set:
                                        op_cf = "+" if rhs > lhs else "-"
                                        if op_cf != "-" or lhs > err_cf:
                                            rec_cf[rhs] = (op_cf, lhs, err_cf)
                                            if tb not in rec_cf:
                                                rec_cf[tb] = ("/", rhs, q_1)
                                                _push(tb, rec_cf)
                                                cf_added += 1

    # 2. C99 1-op probe against close-bitlength neighbor targets
    close_pairs.sort()
    for _, _, ta, tb in close_pairs[:max_pairs]:
        for src, dst in ((ta, tb), (tb, ta)):
            hits = de.find_active_1ops(dst, [src], max_hits=6)
            for op, a, b, res in hits[:3]:
                if res != dst or (a != src and b != src):
                    continue
                other = b if a == src else a
                if other <= 0 or other > vl or other == src or other == dst:
                    continue
                if op == "-" and a <= b:
                    continue
                if op == "/" and (b == 0 or a % b != 0):
                    continue
                o_dag = _dict_dag(other, 8)
                if o_dag is not None and dst not in o_dag and src not in o_dag:
                    _push(dst, {**o_dag, dst: (op, a, b)})

    return added_cnt


def _ml_multi_route_beam_search(
    targets: list[int],
    seeds_set: set[int],
    de: "DictEngine",
    cand_recipes: dict[int, list[dict[int, tuple[str, int, int]]]],
    smooth_map: dict[int, list],
    cur_defs: dict[int, tuple[str, int, int]],
    *,
    orderings: Optional[list[list[int]]] = None,
    beam_width: int = 24,
    branch_k: int = 5,
    time_budget: float = 3.0,
    puzzle_aff: float = 0.0,
) -> Optional[dict[int, tuple[str, int, int]]]:
    """
    Stage F: Fixed-order multi-route ML-guided beam search.
    Maintains `beam_width` diverse partial DAGs along each promising target
    ordering, branching up to `branch_k` acyclic recipe routes per target
    without permutation explosion. Always preserves minimum-size greedy frontier.
    """
    t0 = time.monotonic()
    req_all = [t for t in targets if t not in seeds_set]
    if not req_all:
        return {}
    req_set = set(req_all)

    ords: list[list[int]] = []
    seen_ords: set[tuple[int, ...]] = set()
    for raw_ord in (orderings or [req_all]):
        cleaned = [x for x in raw_ord if x in req_set]
        seen_c = set(cleaned)
        if len(seen_c) < len(req_set):
            cleaned.extend(x for x in req_all if x not in seen_c)
        # Deduplicate preserving order
        uniq_ord: list[int] = []
        uo_set: set[int] = set()
        for x in cleaned:
            if x not in uo_set:
                uo_set.add(x)
                uniq_ord.append(x)
        tup = tuple(uniq_ord)
        if tup not in seen_ords:
            seen_ords.add(tup)
            ords.append(uniq_ord)

    best_defs: Optional[dict[int, tuple[str, int, int]]] = None
    best_len = len(cur_defs) if cur_defs else 10**9

    for ord_idx, ord_targets in enumerate(ords):
        if (time.monotonic() - t0) >= time_budget:
            break
        # Beam entry: (rank_key, len_defs, ml_acc, act_defs, act_keys)
        beam: list[tuple[float, int, float, dict[int, tuple[str, int, int]], frozenset[int]]] = [
            (0.0, 0, 0.0, {}, frozenset(seeds_set))
        ]

        for step_i, t in enumerate(ord_targets):
            if (time.monotonic() - t0) >= time_budget:
                break
            rem_t_all = [x for x in ord_targets[step_i + 1 :] if x not in seeds_set]
            next_map: dict[
                frozenset[int],
                tuple[float, int, float, dict[int, tuple[str, int, int]], frozenset[int]],
            ] = {}

            def _record_state(rk: float, ln: int, mla: float, ad: dict[int, tuple[str, int, int]], ak: frozenset[int]) -> None:
                prev = next_map.get(ak)
                if prev is None or (ln, rk) < (prev[1], prev[0]):
                    next_map[ak] = (rk, ln, mla, ad, ak)

            for b_i, (_, cur_len, ml_acc, act_defs, act_keys) in enumerate(beam):
                if t in act_keys:
                    _record_state(cur_len + 0.18 * ml_acc, cur_len, ml_acc, act_defs, act_keys)
                    continue
                rem_t = [x for x in rem_t_all if x not in act_keys]

                pool_cands: list[tuple[int, int, float, dict[int, tuple[str, int, int]]]] = []
                seen_deltas: set[frozenset[int]] = set()
                for rc in cand_recipes.get(t, [])[:24]:
                    rc_new = _merge_recipe_delta(act_defs, act_keys, rc)
                    if t not in rc_new:
                        continue
                    if not _can_merge_acyclic(act_defs, rc_new, seeds_set):
                        continue
                    dk = frozenset(rc_new.keys())
                    if dk in seen_deltas:
                        continue
                    seen_deltas.add(dk)
                    mc = len(rc_new)
                    ext_r = sum(1 for _, (_, ax, bx) in rc_new.items() for x in (ax, bx) if x in act_keys)
                    pool_cands.append((mc, ext_r, 0.0, rc_new))

                # Ensure fresh relative synthesis is tried on sparse pools or alternating steps of primary order
                if (len(pool_cands) < 2 or (b_i == 0 and ord_idx == 0 and (step_i & 1) == 0)) and (time.monotonic() - t0) < time_budget:
                    fresh = _synthesize_best_marginal(
                        t,
                        act_defs,
                        sorted(act_keys),
                        de,
                        depth=1,
                        extra_cands=smooth_map.get(t),
                        enable_heavy=False,
                        rem_targets=rem_t,
                        rank_mode="ml",
                        puzzle_aff=puzzle_aff,
                    )
                    if fresh:
                        rc_new = _merge_recipe_delta(act_defs, act_keys, fresh)
                        if t in rc_new and _can_merge_acyclic(act_defs, rc_new, seeds_set):
                            dk = frozenset(rc_new.keys())
                            if dk not in seen_deltas:
                                seen_deltas.add(dk)
                                mc = len(rc_new)
                                ext_r = sum(1 for _, (_, ax, bx) in rc_new.items() for x in (ax, bx) if x in act_keys)
                                pool_cands.append((mc, ext_r, 0.0, rc_new))

                if not pool_cands:
                    n_bk = _naf_ops(t, de.vl, de.powers)
                    if n_bk:
                        fallback = _sub_dag_new_nodes(n_bk, act_defs, de)
                        if fallback and t in fallback and _can_merge_acyclic(act_defs, fallback, seeds_set):
                            ext_fb = sum(1 for _, (_, ax, bx) in fallback.items() for x in (ax, bx) if x in act_keys)
                            pool_cands.append((len(fallback), ext_fb, 0.0, fallback))

                if not pool_cands:
                    continue

                min_mc = min(it[0] for it in pool_cands)
                # Batch-score compact candidates (mc <= min_mc + 1) using vectorized ML ranker
                if b_i < 6 and rem_t:
                    compact_idxs = [idx_c for idx_c, it_c in enumerate(pool_cands) if it_c[0] <= min_mc + 1]
                    ml_scores_c: dict[int, float] = {}
                    if compact_idxs:
                        try:
                            b_res = score_future_delta_batch(
                                [(t, pool_cands[idx_c][3]) for idx_c in compact_idxs],
                                act_defs, seeds_set, rem_t, puzzle_aff=puzzle_aff,
                            )
                            ml_scores_c = {idx_c: sc_v for idx_c, sc_v in zip(compact_idxs, b_res)}
                        except Exception:
                            ml_scores_c = {}
                    pool_cands = [
                        (mc, ex_r, ml_scores_c.get(idx_c, 0.0), rc_new)
                        for idx_c, (mc, ex_r, _, rc_new) in enumerate(pool_cands)
                    ]
                # Diverse top branch_k: shortest+ML+low-ext + ML-favored total-tradeoff within +1 op
                chosen: list[tuple[int, int, float, dict[int, tuple[str, int, int]]]] = []
                by_short = sorted(pool_cands, key=lambda it: (it[0], it[2], it[1]))
                by_ml = sorted(
                    (it for it in pool_cands if it[0] <= min_mc + 1),
                    key=lambda it: (it[2], it[0], it[1]),
                )
                used_sigs: set[frozenset[int]] = set()
                for cand in (by_short[:2] + by_ml[:3] + by_short[2:]):
                    if len(chosen) >= branch_k:
                        break
                    ck = frozenset(cand[3].keys())
                    if ck not in used_sigs:
                        used_sigs.add(ck)
                        chosen.append(cand)

                for mc, _, ml_s, rc_new in chosen:
                    new_len = cur_len + mc
                    if new_len >= best_len + 16:
                        continue
                    new_defs = dict(act_defs)
                    new_defs.update(rc_new)
                    new_keys = act_keys | frozenset(rc_new.keys())
                    new_mla = ml_acc + ml_s
                    _record_state(new_len + 0.16 * new_mla, new_len, new_mla, new_defs, new_keys)

            if not next_map:
                beam = []
                break
            vals = list(next_map.values())
            min_len_state = min(vals, key=lambda s: (s[1], s[0]))
            vals.sort(key=lambda s: (s[0], s[1]))
            if len(vals) > beam_width and rem_t_all and ((step_i & 3) == 3 or len(rem_t_all) <= 6) and (time.monotonic() - t0) < time_budget * 0.85:
                reranked = []
                for idx_v, s_cand in enumerate(vals[: beam_width * 2]):
                    rem_v = [x for x in rem_t_all if x not in s_cand[4]]
                    if rem_v:
                        try:
                            v_rem = predict_remaining_steps(s_cand[3], rem_v, seeds_set, de, puzzle_aff=puzzle_aff)
                            v_rk = float(s_cand[1]) + 0.35 * v_rem + 0.10 * s_cand[2]
                        except Exception:
                            v_rk = s_cand[0]
                    else:
                        v_rk = float(s_cand[1])
                    reranked.append((v_rk, s_cand[1], s_cand[2], s_cand[3], s_cand[4]))
                reranked.sort(key=lambda s: (s[0], s[1]))
                kept = reranked[:beam_width]
            else:
                kept = vals[:beam_width]
            if not any(s[4] == min_len_state[4] for s in kept):
                kept[-1] = min_len_state
            beam = kept
        else:
            for _, _, _, cand_defs, cand_keys in beam:
                if not all(t in cand_keys for t in req_all):
                    continue
                pruned = _prune_dag_local(cand_defs, targets, seeds_set)
                if len(pruned) < best_len and all(t in pruned or t in seeds_set for t in req_all):
                    best_len = len(pruned)
                    best_defs = pruned

    return best_defs


def _ordering_beam_synthesis(
    targets: list[int],
    seeds_set: set[int],
    de: "DictEngine",
    cand_recipes: dict[int, list[dict[int, tuple[str, int, int]]]],
    smooth_map: dict[int, list],
    beam_width: int = 24,
    time_budget: float = 6.0,
    *,
    initial_ub: Optional[int] = None,
    puzzle_aff: float = 0.0,
) -> Optional[dict[int, tuple[str, int, int]]]:
    """
    Stage F: Acyclic ML-guided A*/beam search over target synthesis orderings.

    - Checks `_can_merge_acyclic` on every state expansion (never overwrites `active_defs`)
    - Collapses already-covered targets immediately in zero-cost steps
    - Branches over top-5 high-leverage next targets × up to 2 diverse recipes
    - Uses fast O(|rem|) pool heuristic without O(|T|^2) ML overhead in priority queue
    """
    import heapq

    t0 = time.monotonic()
    req_all = [t for t in targets if t not in seeds_set]
    if not req_all:
        return {}

    local_pool: dict[int, list[dict[int, tuple[str, int, int]]]] = {
        t: cand_recipes.get(t, [])[:24] for t in req_all
    }
    base_lb: dict[int, int] = {}
    for t in req_all:
        if local_pool[t]:
            base_lb[t] = min(len(rc) for rc in local_pool[t])
        else:
            c_l = de.lookup_cost(t)
            base_lb[t] = c_l if c_l is not None and c_l > 0 else max(2, t.bit_length() // 3)

    best_new_cost = initial_ub if initial_ub is not None else (sum(base_lb.values()) + 24)
    best_defs: Optional[dict[int, tuple[str, int, int]]] = None
    counter = [0]

    def _fast_min_mc(t: int, act_defs: dict[int, tuple[str, int, int]], act_keys: frozenset[int]) -> int:
        best_m = 10**9
        for rc in local_pool[t]:
            # Fast count of nodes in rc not already active
            mc = 0
            for k in rc:
                if k not in act_keys:
                    mc += 1
            if mc >= best_m:
                continue
            rc_new = _merge_recipe_delta(act_defs, act_keys, rc)
            if t in rc_new and _can_merge_acyclic(act_defs, rc_new, seeds_set):
                l_rn = len(rc_new)
                if l_rn < best_m:
                    best_m = l_rn
                    if best_m <= 1:
                        break
        return best_m

    def _valid_options_for(
        t: int,
        act_defs: dict[int, tuple[str, int, int]],
        act_keys: frozenset[int],
        rem_list: list[int],
        allow_synth: bool = False,
    ) -> list[tuple[int, int, float, dict[int, tuple[str, int, int]]]]:
        opts: list[tuple[int, int, float, dict[int, tuple[str, int, int]]]] = []
        seen_d: set[frozenset[int]] = set()
        for rc in local_pool[t]:
            rc_new = _merge_recipe_delta(act_defs, act_keys, rc)
            if t not in rc_new:
                continue
            if not _can_merge_acyclic(act_defs, rc_new, seeds_set):
                continue
            dk = frozenset(rc_new.keys())
            if dk in seen_d:
                continue
            seen_d.add(dk)
            mc = len(rc_new)
            ext_r = sum(1 for _, (_, ax, bx) in rc_new.items() for x in (ax, bx) if x in act_keys)
            opts.append((mc, ext_r, 0.0, rc_new))

        min_pool_mc = min((o[0] for o in opts), default=999)
        if (not opts or allow_synth or min_pool_mc > 6) and (time.monotonic() - t0) < time_budget * 0.85:
            fresh = _synthesize_best_marginal(
                t,
                act_defs,
                sorted(act_keys),
                de,
                depth=1,
                extra_cands=smooth_map.get(t),
                enable_heavy=False,
                rem_targets=rem_list,
                rank_mode="ml",
                puzzle_aff=puzzle_aff,
            )
            if fresh:
                rc_new = _merge_recipe_delta(act_defs, act_keys, fresh)
                if t in rc_new and _can_merge_acyclic(act_defs, rc_new, seeds_set):
                    dk = frozenset(rc_new.keys())
                    if dk not in seen_d:
                        mc = len(rc_new)
                        ext_r = sum(1 for _, (_, ax, bx) in rc_new.items() for x in (ax, bx) if x in act_keys)
                        opts.append((mc, ext_r, 0.0, rc_new))

        if not opts:
            return []
        min_mc = min(o[0] for o in opts)
        # Only run ML tiebreak among top compact candidates
        scored: list[tuple[int, int, float, dict[int, tuple[str, int, int]]]] = []
        for mc, pos_ext, _, rc_new in opts:
            if mc <= min_mc + 2 and rem_list:
                try:
                    ms = score_future_delta(
                        t, rc_new, act_defs, seeds_set, rem_list, puzzle_aff=puzzle_aff
                    )
                except Exception:
                    ms = 0.0
            else:
                ms = 0.0
            scored.append((mc, pos_ext, ms, rc_new))
        scored.sort(key=lambda o: (o[0], o[2], o[1]))
        out = [scored[0]]
        for cand in scored[1:]:
            if cand[0] <= scored[0][0] + 1 and (cand[2] < scored[0][2] - 0.15 or len(cand[3]) != len(scored[0][3])):
                out.append(cand)
                break
        return out

    def _fast_h(rem_tup: tuple[int, ...], act_keys: frozenset[int]) -> float:
        h = 0.0
        for t in rem_tup:
            if t in act_keys:
                continue
            best_m = base_lb[t]
            for rc in local_pool[t][:2]:
                mc = 0
                ok = True
                for k, (_, a, b) in rc.items():
                    if k not in act_keys:
                        if (a not in act_keys and a not in rc) or (b not in act_keys and b not in rc):
                            ok = False
                            break
                        mc += 1
                if ok and mc < best_m:
                    best_m = mc
                    if best_m <= 1:
                        break
            h += best_m
        return h

    def _push(
        cost: int,
        ml_acc: float,
        rem_tup: tuple[int, ...],
        act_keys: frozenset[int],
        act_defs: dict[int, tuple[str, int, int]],
    ) -> None:
        h = _fast_h(rem_tup, act_keys)
        if cost + h >= best_new_cost:
            return
        counter[0] += 1
        est = cost + 1.35 * h + 0.05 * ml_acc
        heapq.heappush(heap, (est, counter[0], cost, ml_acc, rem_tup, act_keys, act_defs))

    heap: list[tuple] = []
    init_ak = frozenset(seeds_set)
    init_rem = tuple(req_all)
    _push(0, 0.0, init_rem, init_ak, {})
    seen: dict[tuple[frozenset[int], tuple[int, ...]], int] = {}

    while heap and (time.monotonic() - t0) < time_budget:
        _, _, cost, ml_acc, remaining, act_keys, act_defs = heapq.heappop(heap)
        if cost >= best_new_cost:
            continue

        # Collapse zero-cost already-covered targets immediately
        uncovered = tuple(t for t in remaining if t not in act_keys)
        state_id = (act_keys, uncovered)
        if state_id in seen and seen[state_id] <= cost:
            continue
        seen[state_id] = cost

        if not uncovered:
            if cost < best_new_cost:
                best_new_cost = cost
                best_defs = dict(act_defs)
            continue

        unc_list = list(uncovered)
        # Pre-select top <=5 targets via cheap integer cost check before running ML scoring
        if len(unc_list) > 5:
            ranked_u = sorted(
                unc_list,
                key=lambda tx: (
                    (mm := _fast_min_mc(tx, act_defs, act_keys)) - base_lb[tx],
                    mm,
                    -base_lb[tx],
                    tx,
                ),
            )
            probe_targs = ranked_u[:5]
        else:
            probe_targs = unc_list

        cand_evals: list[tuple[int, float, int, list[tuple[int, int, float, dict[int, tuple[str, int, int]]]]]] = []
        for t in probe_targs:
            if (time.monotonic() - t0) >= time_budget:
                break
            rem_other = [x for x in unc_list if x != t]
            opts = _valid_options_for(t, act_defs, act_keys, rem_other, allow_synth=False)
            if not opts:
                opts = _valid_options_for(t, act_defs, act_keys, rem_other, allow_synth=True)
            if not opts:
                continue
            mc0, _, ms0, _ = opts[0]
            cand_evals.append((mc0, ms0, t, opts))

        if not cand_evals and len(unc_list) > 5:
            for t in unc_list:
                if t in probe_targs or (time.monotonic() - t0) >= time_budget:
                    continue
                rem_other = [x for x in unc_list if x != t]
                opts = _valid_options_for(t, act_defs, act_keys, rem_other, allow_synth=True)
                if opts:
                    mc0, _, ms0, _ = opts[0]
                    cand_evals.append((mc0, ms0, t, opts))
                    if len(cand_evals) >= 3:
                        break

        cand_evals.sort(key=lambda it: (it[0] + 0.4 * it[1], it[2]))
        top_branches = cand_evals if len(unc_list) <= 4 else cand_evals[:3]

        for _, _, t, opts in top_branches:
            new_rem = tuple(x for x in unc_list if x != t)
            for mc, _, ml_s, rc_new in opts:
                new_cost = cost + mc
                if new_cost >= best_new_cost:
                    continue
                new_defs = dict(act_defs)
                new_defs.update(rc_new)
                new_keys = act_keys | frozenset(rc_new.keys())
                final_rem = tuple(x for x in new_rem if x not in new_keys)
                nid = (new_keys, final_rem)
                if nid in seen and seen[nid] <= new_cost:
                    continue
                _push(new_cost, ml_acc + ml_s, final_rem, new_keys, new_defs)

        if len(heap) > beam_width * 6:
            heap = heapq.nsmallest(beam_width * 3, heap)
            heapq.heapify(heap)

    if best_defs is None:
        return None
    pruned = _prune_dag_local(best_defs, targets, seeds_set)
    if not all(t in pruned or t in seeds_set for t in req_all):
        return None
    return pruned


def _joint_cluster_beam(
    cluster_targets: list[int],
    seeds_set: set[int],
    base_defs: dict[int, tuple[str, int, int]],
    de: "DictEngine",
    cand_recipes: dict[int, list[dict[int, tuple[str, int, int]]]],
    smooth_map: dict[int, list],
    beam_width: int = 24,
    time_budget: float = 1.5,
    *,
    puzzle_aff: float = 0.0,
    all_targets: Optional[list[int]] = None,
) -> Optional[dict[int, tuple[str, int, int]]]:
    """
    Stage F: Acyclic joint ML-guided beam synthesis for a 2–8 target cluster
    relative to fixed `base_defs` (charging 0 for nodes already in `base_defs`).
    Returns complete pruned DAG `{**base_defs, **best_delta}` if valid, else None.
    """
    import heapq

    t0 = time.monotonic()
    cl_req = [t for t in cluster_targets if t not in seeds_set and t not in base_defs]
    if not cl_req:
        return None

    base_keys = frozenset(base_defs.keys()) | seeds_set
    # Seed cluster-local candidates relative to base_defs right away
    cl_pool: dict[int, list[dict[int, tuple[str, int, int]]]] = {}
    base_sorted = sorted(base_keys)
    for t in cl_req:
        recs = list(cand_recipes.get(t, [])[:12])
        add_b = _synthesize_best_marginal(
            t, base_defs, base_sorted, de, depth=2, extra_cands=smooth_map.get(t),
            enable_heavy=True, rem_targets=[x for x in cl_req if x != t],
            rank_mode="ml", puzzle_aff=puzzle_aff,
        )
        if add_b:
            recs.insert(0, add_b)
        cl_pool[t] = recs

    best_delta: Optional[dict[int, tuple[str, int, int]]] = None
    best_delta_cost = 10**9
    counter = [0]
    heap: list[tuple] = [(0.0, 0, 0, 0.0, tuple(cl_req), {})]
    seen: dict[tuple[frozenset[int], tuple[int, ...]], int] = {}

    while heap and (time.monotonic() - t0) < time_budget:
        _, _, cost, ml_acc, rem, delta_defs = heapq.heappop(heap)
        if cost >= best_delta_cost:
            continue

        act_keys = base_keys | frozenset(delta_defs.keys())
        unc = tuple(x for x in rem if x not in act_keys)
        sid = (frozenset(delta_defs.keys()), unc)
        if sid in seen and seen[sid] <= cost:
            continue
        seen[sid] = cost

        if not unc:
            best_delta_cost = cost
            best_delta = dict(delta_defs)
            continue

        cur_full = {**base_defs, **delta_defs}
        unc_list = list(unc)
        branches = unc_list if len(unc_list) <= 5 else unc_list[:5]
        cur_sorted = sorted(act_keys) if len(unc_list) <= 5 else []

        for t in branches:
            if (time.monotonic() - t0) >= time_budget:
                break
            rem_o = [x for x in unc_list if x != t]
            opts: list[tuple[int, float, dict[int, tuple[str, int, int]]]] = []
            seen_dk: set[frozenset[int]] = set()
            for rc in cl_pool.get(t, []):
                rc_new = _merge_recipe_delta(cur_full, act_keys, rc)
                if t not in rc_new or not _can_merge_acyclic(cur_full, rc_new, seeds_set):
                    continue
                dk = frozenset(rc_new.keys())
                if dk not in seen_dk:
                    seen_dk.add(dk)
                    mc = len(rc_new)
                    try:
                        ms = score_recipe_delta(
                            t, rc_new, mc, cur_full, seeds_set, rem_o, puzzle_aff=puzzle_aff
                        ) if rem_o else 0.0
                    except Exception:
                        ms = 0.0
                    opts.append((mc, ms, rc_new))

            if len(delta_defs) > 0 and (time.monotonic() - t0) < time_budget * 0.85:
                fresh = _synthesize_best_marginal(
                    t, cur_full, cur_sorted or sorted(act_keys), de, depth=1,
                    extra_cands=smooth_map.get(t), enable_heavy=False,
                    rem_targets=rem_o, rank_mode="ml", puzzle_aff=puzzle_aff,
                )
                if fresh:
                    rc_new = _merge_recipe_delta(cur_full, act_keys, fresh)
                    if t in rc_new and _can_merge_acyclic(cur_full, rc_new, seeds_set):
                        dk = frozenset(rc_new.keys())
                        if dk not in seen_dk:
                            mc = len(rc_new)
                            try:
                                ms = score_recipe_delta(
                                    t, rc_new, mc, cur_full, seeds_set, rem_o, puzzle_aff=puzzle_aff
                                ) if rem_o else 0.0
                            except Exception:
                                ms = 0.0
                            opts.append((mc, ms, rc_new))

            if not opts:
                continue
            opts.sort(key=lambda o: (o[0], o[1]))
            new_rem_base = tuple(rem_o)
            for mc, ms, rc_new in opts[:2]:
                nc = cost + mc
                if nc >= best_delta_cost:
                    continue
                nd = dict(delta_defs)
                nd.update(rc_new)
                nk = act_keys | frozenset(rc_new.keys())
                f_rem = tuple(x for x in new_rem_base if x not in nk)
                counter[0] += 1
                if 1 <= len(f_rem) <= 8 and counter[0] <= 48:
                    try:
                        v_est = predict_remaining_steps(
                            {**base_defs, **nd}, list(f_rem), seeds_set, de, puzzle_aff=puzzle_aff
                        )
                        est = nc + 0.72 * v_est + 0.06 * (ml_acc + ms)
                    except Exception:
                        est = nc + len(f_rem) * 1.5 + 0.08 * (ml_acc + ms)
                else:
                    est = nc + len(f_rem) * 1.5 + 0.08 * (ml_acc + ms)
                heapq.heappush(heap, (est, counter[0], nc, ml_acc + ms, f_rem, nd))

        if len(heap) > beam_width * 4:
            heap = heapq.nsmallest(beam_width * 2, heap)
            heapq.heapify(heap)

    if best_delta is None:
        return None
    merged = dict(base_defs)
    merged.update(best_delta)
    if all_targets is not None:
        return _prune_dag_local(merged, all_targets, seeds_set)
    keep_list = list(cluster_targets) + list(base_defs.keys())
    return _prune_dag_local(merged, keep_list, seeds_set)


def _window_hypergraph_lns(
    targets: list[int],
    seeds_set: set[int],
    cur_defs: dict[int, tuple[str, int, int]],
    cand_recipes: dict[int, list[dict[int, tuple[str, int, int]]]],
    de: DictEngine,
    smooth_map: dict[int, list[list[tuple[str, int, int, int]]]],
    *,
    time_budget: float = 4.5,
    max_clusters: int = 10,
) -> dict[int, tuple[str, int, int]]:
    """
    Exact 3..6-Target Neighborhood MILP Large-Neighborhood Search.
    Re-optimizes small target neighborhoods simultaneously relative to fixed
    rest-of-DAG nodes `keep_other`, resolving shared hubs exactly via HiGHS.
    """
    if len(targets) < 3:
        return cur_defs
    has_exact_solver = False
    try:
        from ortools.sat.python import cp_model  # noqa: F401
        has_exact_solver = True
    except ImportError:
        try:
            import scipy.optimize  # noqa: F401
            has_exact_solver = True
        except ImportError:
            has_exact_solver = False
    has_scipy = has_exact_solver

    def prune_req(dmap: dict[int, tuple[str, int, int]], req: list[int]) -> dict[int, tuple[str, int, int]]:
        return _prune_dag_local(dmap, req, seeds_set)

    val_users: dict[int, set[int]] = defaultdict(set)
    for t in targets:
        stk = [t]
        vis = set(seeds_set)
        while stk:
            u = stk.pop()
            if u in vis or u not in cur_defs:
                continue
            vis.add(u)
            val_users[u].add(t)
            _, pa, pb = cur_defs[u]
            stk.append(pa)
            stk.append(pb)

    seen_cl: set[frozenset[int]] = set()
    cl_cands: list[tuple[int, list[int]]] = []
    for cl in val_users.values():
        if 2 <= len(cl) <= 10:
            fs = frozenset(cl)
            if fs not in seen_cl:
                seen_cl.add(fs)
                ko = prune_req(cur_defs, [x for x in targets if x not in fs])
                cl_cands.append((len(cur_defs) - len(ko), sorted(fs)))

    ts_by_bits = sorted(targets, key=lambda x: (x.bit_length(), x))
    for w_sz in (3, 4, 6):
        for wi in range(0, max(0, len(ts_by_bits) - w_sz + 1), 2):
            fs = frozenset(ts_by_bits[wi : wi + w_sz])
            if fs not in seen_cl:
                seen_cl.add(fs)
                ko = prune_req(cur_defs, [x for x in targets if x not in fs])
                cl_cands.append((len(cur_defs) - len(ko), sorted(fs)))

    cl_cands.sort(key=lambda it: (-it[0], it[1]))
    t_start = time.monotonic()

    if not has_scipy:
        for _, cl_list in cl_cands[: min(4, max_clusters)]:
            if (time.monotonic() - t_start) > time_budget:
                break
            cl_set = set(cl_list)
            keep_other = prune_req(cur_defs, [x for x in targets if x not in cl_set])
            cand_j = _joint_cluster_beam(
                cl_list,
                seeds_set,
                keep_other,
                de,
                cand_recipes,
                smooth_map,
                beam_width=24,
                time_budget=min(1.5, max(0.3, time_budget - (time.monotonic() - t_start))),
                all_targets=targets,
            )
            if cand_j is not None and len(cand_j) < len(cur_defs) and all(
                t in cand_j or t in seeds_set for t in targets
            ):
                cur_defs = cand_j
        return cur_defs

    no_improve = 0
    for _, cl_list in cl_cands[:max_clusters]:
        elapsed = time.monotonic() - t_start
        if elapsed > time_budget:
            break
        if no_improve >= 5 and elapsed > min(2.5, time_budget * 0.65):
            break
        cl_set = set(cl_list)
        keep_other = prune_req(cur_defs, [x for x in targets if x not in cl_set])
        free_set = set(keep_other.keys()) | seeds_set
        baseline_sub = {u: e for u, e in cur_defs.items() if u not in keep_other}
        cur_sub_len = len(baseline_sub)
        if cur_sub_len <= 3:
            continue

        free_sorted = sorted(free_set)
        pool_edges: set[tuple[str, int, int, int]] = {
            (op, a, b, res) for res, (op, a, b) in baseline_sub.items()
        }

        def add_recipe_map(rmap: dict[int, tuple[str, int, int]], cap_n: int = 28) -> None:
            if len(rmap) <= cap_n:
                for res, (op, a, b) in rmap.items():
                    if res not in free_set:
                        pool_edges.add((op, a, b, res))

        # 1. Existing compact recipes (including ML/bridge buckets) + direct synthesis relative to keep_other
        for t in cl_list:
            for rmap in cand_recipes.get(t, [])[:7]:
                add_recipe_map(rmap, cap_n=30)
            col_w: list[dict[int, tuple[str, int, int]]] = []
            add_t = _synthesize_best_marginal(
                t, keep_other, free_sorted, de, depth=2,
                extra_cands=smooth_map.get(t), recipe_collector=col_w, enable_heavy=True,
            )
            for rmap in col_w[:5]:
                add_recipe_map(rmap, cap_n=30)
            if add_t is not None:
                add_recipe_map(add_t, cap_n=32)

        # 2. Sequential co-target bridge pricing (captures cross-target hubs within the cluster!)
        cl_mst = _target_mst_order(cl_list, de)
        for seq_ord in (cl_list, cl_mst):
            if (time.monotonic() - t_start) > time_budget:
                break
            seq_defs = dict(keep_other)
            seq_set = set(free_set)
            seq_sorted = list(free_sorted)
            for t in seq_ord:
                if t in seq_set:
                    continue
                col_s: list[dict[int, tuple[str, int, int]]] = []
                add_s = _synthesize_best_marginal(
                    t, seq_defs, seq_sorted, de, depth=2,
                    extra_cands=smooth_map.get(t), recipe_collector=col_s, enable_heavy=True,
                )
                for rmap in col_s[:4]:
                    add_recipe_map(rmap, cap_n=28)
                if add_s is not None:
                    add_recipe_map(add_s, cap_n=32)
                    seq_defs.update(add_s)
                    seq_set.update(add_s.keys())
                    seq_sorted = sorted(seq_set)

        if len(pool_edges) <= cur_sub_len:
            no_improve += 1
            continue
        if len(pool_edges) > 2200:
            base_sub_edges = {(op, a, b, res) for res, (op, a, b) in baseline_sub.items()}
            extras_w = sorted(
                (e for e in pool_edges if e not in base_sub_edges),
                key=lambda e: (0 if e[3] in cl_set else 1, e[3].bit_length(), e),
            )
            pool_edges = base_sub_edges | set(extras_w[: max(0, 2200 - len(base_sub_edges))])

        win_opt = _solve_hypergraph_milp(
            cl_list, free_set, pool_edges, cur_sub_len,
            base_defs=baseline_sub, time_limit=0.30, mip_rel_gap=0.0,
        )
        improved_this = False
        if win_opt is not None and len(win_opt) < cur_sub_len:
            cand_full = dict(keep_other)
            cand_full.update(win_opt)
            cand_pruned = prune_req(cand_full, targets)
            if len(cand_pruned) < len(cur_defs) and all(t in cand_pruned or t in seeds_set for t in targets):
                p_cur, r_cur = _dag_peak_pressure(cur_defs, targets, seeds_set, de.puzzle.registers)
                p_new, r_new = _dag_peak_pressure(cand_pruned, targets, seeds_set, de.puzzle.registers)
                n_save = len(cur_defs) - len(cand_pruned)
                if r_new <= r_cur + max(0, n_save // 2) and p_new <= p_cur + 4:
                    cur_defs = cand_pruned
                    improved_this = True
        no_improve = 0 if improved_this else (no_improve + 1)

    return cur_defs


def _superopt_windows(
    puzzle: Puzzle,
    program: list[Instruction],
    de: DictEngine,
    *,
    time_budget: float = 1.8,
    use_univ: Optional[bool] = None,
    max_windows: int = 48,
) -> list[Instruction]:
    """
    Targeted C99 Sliding-Window Superoptimizer (`STOKE`-style) using the open
    `DictEngine` (`D_local` + `U`). Prioritizes rematerialization/duplicate sites
    and strictly verifies every replacement before accepting.
    """
    from src.solvers.fast_engine import solve_value_beam
    from src.verifier import verify_program
    from src.postpass import remove_dead_ops

    t0 = time.monotonic()
    cur = list(program)
    n_regs = puzzle.registers
    vl = puzzle.value_limit
    all_targets = set(puzzle.targets)
    has_u = (de.univ_ctx is not None) if use_univ is None else use_univ

    for _pass in range(3):
        if (time.monotonic() - t0) >= time_budget or len(cur) < 10:
            break
        n = len(cur)
        states: list[list[Optional[int]]] = []
        hits_before: list[set[int]] = []
        regs: list[Optional[int]] = [None] * n_regs
        for i, s in enumerate(puzzle.seeds):
            regs[i] = s
        hit_set = set(puzzle.seeds) & all_targets
        states.append(list(regs))
        hits_before.append(set(hit_set))
        val_positions: dict[int, list[int]] = defaultdict(list)
        for idx_i, ins in enumerate(cur):
            va, vb = regs[ins.src1], regs[ins.src2]
            rv = apply_op(ins.op, va, vb, vl) if (va is not None and vb is not None) else None
            if rv is None:
                return cur
            regs[ins.dst] = rv
            val_positions[rv].append(idx_i)
            if rv in all_targets:
                hit_set.add(rv)
            states.append(list(regs))
            hits_before.append(set(hit_set))

        needed_after: list[set[int]] = [set() for _ in range(n + 1)]
        need: set[int] = set()
        for j in range(n - 1, -1, -1):
            needed_after[j + 1] = set(need)
            ins = cur[j]
            need.discard(ins.dst)
            need.add(ins.src1)
            need.add(ins.src2)
        needed_after[0] = set(need)

        # Prioritize indices near rematerialized (duplicate-computed) instructions first
        dup_starts: list[int] = []
        seen_starts: set[int] = set()
        for pos_list in val_positions.values():
            if len(pos_list) >= 2:
                for p_idx in pos_list[1:]:
                    for off in (-6, -3, 0):
                        st_i = p_idx + off
                        if 0 <= st_i < n - 4 and st_i not in seen_starts:
                            seen_starts.add(st_i)
                            dup_starts.append(st_i)
        scan_starts = (dup_starts + [si for si in range(0, n - 4, 3) if si not in seen_starts])[:max_windows]

        from src.sa_engine import exact_window_superopt_steps
        did_any = False
        for i in scan_starts:
            if (time.monotonic() - t0) >= time_budget:
                break
            for w in (4, 6, 9, 12, 16, 20):
                j = i + w
                if j > n:
                    continue
                in_regs = states[i]
                out_regs = states[j]
                need_regs_exit = needed_after[j]
                mod_regs = {cur[k].dst for k in range(i, j)}
                preserved_regs: set[int] = set()
                req_exit_map: dict[int, int] = {}
                out_vals_needed = set(hits_before[j] - hits_before[i])
                for r_idx in need_regs_exit:
                    v_out = out_regs[r_idx]
                    if v_out is not None:
                        if r_idx in mod_regs or in_regs[r_idx] != v_out:
                            out_vals_needed.add(v_out)
                            req_exit_map[r_idx] = v_out
                        else:
                            preserved_regs.add(r_idx)

                in_vals = sorted({v for v in in_regs if v is not None and v > 0})
                req_vals = sorted(out_vals_needed - set(in_vals))
                if not req_vals or len(req_vals) > 6 or len(in_vals) > max(n_regs, 64):
                    continue
                if len([r for r in range(n_regs) if r not in preserved_regs]) < len(req_exit_map) + 2:
                    continue

                chron = exact_window_superopt_steps(in_vals, req_vals, vl, max_steps=min(w - 1, 6))
                if chron is None and w >= 6:
                    win_puz = Puzzle(puzzle.id, in_vals, req_vals, vl, registers=n_regs)
                    bw_use = 48 if len(req_vals) >= 4 else 64
                    sub_prog = solve_value_beam(
                        win_puz, beam_w=bw_use, max_steps=w - 1, local_ctx=de.ctx, use_univ=has_u
                    )
                    if sub_prog is None or len(sub_prog) >= w:
                        continue
                    w_regs: list[Optional[int]] = [None] * n_regs
                    for si, sv in enumerate(in_vals):
                        w_regs[si] = sv
                    chron_b: list[tuple[str, int, int, int]] = []
                    valid_w = True
                    for ins_s in sub_prog:
                        va, vb = w_regs[ins_s.src1], w_regs[ins_s.src2]
                        vr = apply_op(ins_s.op, va, vb, vl) if (va is not None and vb is not None) else None
                        if va is None or vb is None or vr is None:
                            valid_w = False
                            break
                        w_regs[ins_s.dst] = vr
                        chron_b.append((ins_s.op, va, vb, vr))
                    if not valid_w:
                        continue
                    chron = chron_b
                if chron is None or len(chron) >= w:
                    continue

                last_v_use: dict[int, int] = {}
                for ci, (_, va, vb, _) in enumerate(chron):
                    last_v_use[va] = ci
                    last_v_use[vb] = ci
                for rv in req_vals:
                    last_v_use[rv] = len(chron) + 1
                for rv in req_exit_map.values():
                    last_v_use[rv] = len(chron) + 1

                sim_phys = list(in_regs)
                repl_insts: list[Instruction] = []
                ok_map = True
                for ci, (op, va, vb, vr) in enumerate(chron):
                    ra = next((r for r, v in enumerate(sim_phys) if v == va), None)
                    rb = next((r for r, v in enumerate(sim_phys) if v == vb), None)
                    if ra is None or rb is None:
                        ok_map = False
                        break
                    dst = None
                    for tr, tv in req_exit_map.items():
                        if tv == vr and sim_phys[tr] != tv and tr not in preserved_regs:
                            old_v = sim_phys[tr]
                            safe_tr = (
                                old_v is None
                                or last_v_use.get(old_v, -1) <= ci
                                or sum(1 for vv in sim_phys if vv == old_v) >= 2
                            )
                            if safe_tr and old_v not in req_exit_map.values():
                                dst = tr
                                break
                    if dst is None:
                        for r in range(n_regs):
                            if r in preserved_regs:
                                continue
                            if r in req_exit_map and sim_phys[r] == req_exit_map[r]:
                                continue
                            cv = sim_phys[r]
                            if cv is None or (last_v_use.get(cv, -1) <= ci and cv not in req_exit_map.values()):
                                dst = r
                                break
                    if dst is None:
                        ok_map = False
                        break
                    repl_insts.append(Instruction(op, ra, rb, dst))
                    sim_phys[dst] = vr

                if ok_map and all(sim_phys[tr] == tv for tr, tv in req_exit_map.items()):
                    cand_full = remove_dead_ops(puzzle, cur[:i] + repl_insts + cur[j:])
                    if len(cand_full) < len(cur) and verify_program(puzzle, cand_full).valid:
                        cur = cand_full
                        did_any = True
                        break
            if did_any:
                break
        if not did_any:
            break
    return cur


def _egraph_eval_valid(op: str, a: int, b: int, expected: int, vl: int) -> bool:
    """Verify binary op on `(a, b)` validly yields `expected` within `[1, vl]`."""
    if a <= 0 or b <= 0 or expected <= 0 or expected > vl:
        return False
    if op == "+":
        return a + b == expected
    if op == "-":
        return a > b and a - b == expected
    if op == "*":
        return a * b == expected
    if op == "/":
        return b != 0 and a % b == 0 and a // b == expected
    return False


def _egraph_find_1op_in_pool(
    target_val: int, pool_list: list[int], pool_set: set[int], vl: int
) -> Optional[tuple[str, int, int]]:
    """Find any single valid op over `pool_set` producing `target_val`, or None."""
    if target_val <= 0 or target_val > vl:
        return None
    for p in pool_list:
        if p < target_val:
            q = target_val - p
            if q in pool_set:
                return ("+", p, q)
            if p > 1 and target_val % p == 0:
                m = target_val // p
                if m in pool_set:
                    return ("*", p, m)
        elif p > target_val:
            d = p - target_val
            if d in pool_set:
                return ("-", p, d)
            if p % target_val == 0:
                q = p // target_val
                if q in pool_set:
                    return ("/", p, q)
        if target_val + p <= vl and (target_val + p) in pool_set:
            return ("-", target_val + p, p)
    return None


def _egraph_downstream(node: int, children_users: dict[int, list[int]]) -> set[int]:
    """Return all DAG nodes that transitively depend on `node` (excluding `node`)."""
    down: set[int] = set()
    stk = list(children_users.get(node, ()))
    while stk:
        u = stk.pop()
        if u in down:
            continue
        down.add(u)
        stk.extend(children_users.get(u, ()))
    return down


def _egraph_private_cone(
    root: int,
    dmap: dict[int, tuple[str, int, int]],
    children_users: dict[int, list[int]],
    targets_set: set[int],
    seeds_set: set[int],
) -> set[int]:
    """Exact exclusive dominated subgraph below `root` with zero external consumers."""
    cone = {root}
    while True:
        added = False
        frontier = {
            opnd
            for c in cone
            for opnd in dmap[c][1:]
            if opnd in dmap and opnd not in cone and opnd not in seeds_set and opnd not in targets_set
        }
        for cand_n in frontier:
            if all(usr in cone for usr in children_users.get(cand_n, ())):
                cone.add(cand_n)
                added = True
        if not added:
            break
    return cone


def _egraph_rewrite_pass(
    puzzle: Puzzle,
    defs_in: dict[int, tuple[str, int, int]],
    targets: list[int],
    seeds_set: set[int],
    *,
    max_sweeps: int = 4,
    time_budget: float = 1.5,
) -> dict[int, tuple[str, int, int]]:
    """
    Liveness-Gated Global E-Graph + Distributive Factoring & Algebraic Fold Pass:
      1. Private associative/constant folds (`(a*b)*w`, `(a+b)+-w`, `(a*b)+-a`, `(a*b)/w`)
      2. Distributive sibling factoring (`x*k1 +- x*k2 -> x*(k1 +- k2)`)
      3. E-class 1-op and 2-op private-cone collapse against non-dependent pool
    Every candidate shortening strictly checks acyclicity and gates peak register
    pressure via `_dag_peak_pressure` (+ exact `compile_dag` verification near limit).
    """
    from src.verifier import verify_program
    from src.postpass import remove_dead_ops

    t0 = time.monotonic()
    vl = puzzle.value_limit
    n_regs = puzzle.registers
    targets_set = set(targets)

    def _prune(dm: dict[int, tuple[str, int, int]]) -> dict[int, tuple[str, int, int]]:
        return _prune_dag_local(dm, targets, seeds_set)

    cur = _prune(defs_in)
    if len(cur) < 4:
        return cur
    compiled_ref_len: Optional[int] = None
    live_check_cnt = 0

    def _liveness_accept(cand_d: dict[int, tuple[str, int, int]]) -> bool:
        nonlocal compiled_ref_len, live_check_cnt
        if len(cand_d) >= len(cur) or not all(t in cand_d or t in seeds_set for t in targets):
            return False
        pk_cur, _ = _dag_peak_pressure(cur, targets, seeds_set, n_regs)
        pk_new, _ = _dag_peak_pressure(cand_d, targets, seeds_set, n_regs)
        if pk_new <= n_regs - 5 and pk_new <= pk_cur:
            return True
        if live_check_cnt >= 12 or pk_new > pk_cur + 4:
            return False
        live_check_cnt += 1
        try:
            if compiled_ref_len is None:
                rem_eg_c = max(0.06, time_budget - (time.monotonic() - t0))
                c0 = remove_dead_ops(puzzle, compile_dag(puzzle, cur, n_trials=16, max_time_s=min(0.24, rem_eg_c)))
                compiled_ref_len = len(c0)
            rem_eg_c = max(0.06, time_budget - (time.monotonic() - t0))
            c_new = remove_dead_ops(puzzle, compile_dag(puzzle, cand_d, n_trials=16, max_time_s=min(0.24, rem_eg_c)))
            if len(c_new) <= compiled_ref_len and verify_program(puzzle, c_new).valid:
                compiled_ref_len = len(c_new)
                return True
        except Exception as exc_egc:
            diag_warn("egraph_liveness", f"{puzzle.id} compile_dag check failed", exc_egc)
            return False
        return False

    # Deterministic private-cone distributive/associative sweeps first (preserves canonical factorings)
    max_py_sweeps = min(max_sweeps, 4)

    for _sweep in range(max_py_sweeps):
        if (time.monotonic() - t0) >= time_budget:
            break
        improved = False
        children_users: dict[int, list[int]] = defaultdict(list)
        for nk, (_, oa, ob) in cur.items():
            children_users[oa].append(nk)
            if ob != oa:
                children_users[ob].append(nk)

        nodes_snap = sorted(cur.keys())
        for z in nodes_snap:
            if (time.monotonic() - t0) >= time_budget:
                break
            if z not in cur or z in seeds_set:
                continue
            op_z, uz, vz = cur[z]
            down_z = _egraph_downstream(z, children_users)
            avail_safe = (set(cur.keys()) | seeds_set) - (down_z | {z})
            cone_z = _egraph_private_cone(z, cur, children_users, targets_set, seeds_set)

            rewrites: list[dict[int, tuple[str, int, int]]] = []

            # Rule A: Private-parent algebraic rewrites (reassociation, constant folding, div cancel, a*b +- a)
            for y, w, y_is_left in ((uz, vz, True), (vz, uz, False)):
                if y not in cur or y == w or y in targets_set or len(children_users.get(y, ())) != 1:
                    continue
                op_y, ay, by = cur[y]
                pool_y = avail_safe - {y}
                # A1. Product reassociation & division cancellation
                if op_y == "*" and ay in pool_y and by in pool_y and w in pool_y:
                    if op_z == "*":
                        bw = by * w
                        if bw <= vl and bw in pool_y:
                            rewrites.append({z: ("*", ay, bw)})
                        aw = ay * w
                        if aw <= vl and aw in pool_y:
                            rewrites.append({z: ("*", aw, by)})
                    elif op_z == "/" and y_is_left and w != 0:
                        if by % w == 0 and (by // w) in pool_y:
                            rewrites.append({z: ("*", ay, by // w)})
                        if ay % w == 0 and (ay // w) in pool_y:
                            rewrites.append({z: ("*", ay // w, by)})
                    elif op_z in ("+", "-"):
                        # (a * b) +- a == a * (b +- 1)
                        if w == ay:
                            kc = (by + 1) if op_z == "+" else (by - 1 if y_is_left else 0)
                            if kc in pool_y and _egraph_eval_valid("*", ay, kc, z, vl):
                                rewrites.append({z: ("*", ay, kc)})
                        if w == by:
                            kc = (ay + 1) if op_z == "+" else (ay - 1 if y_is_left else 0)
                            if kc in pool_y and _egraph_eval_valid("*", by, kc, z, vl):
                                rewrites.append({z: ("*", by, kc)})
                # A2. Additive reassociation / signed linear combination
                if op_y in ("+", "-") and op_z in ("+", "-") and w in pool_y:
                    for p in (ay, by, w):
                        if p not in pool_y:
                            continue
                        if z > p and (z - p) in pool_y and (z - p) != y:
                            rewrites.append({z: ("+", p, z - p)})
                        if p > z and (p - z) in pool_y and (p - z) != y:
                            rewrites.append({z: ("-", p, p - z)})
                        if z + p <= vl and (z + p) in pool_y and (z + p) != y:
                            rewrites.append({z: ("-", z + p, p)})

            # Rule B: Distributive sibling factoring `x*k1 +- x*k2 -> x*(k1 +- k2)`
            if op_z in ("+", "-") and uz in cur and vz in cur:
                uz_op, ua, ub = cur[uz]
                vz_op, va, vb = cur[vz]
                if uz_op == "*" and vz_op == "*":
                    u_priv = (uz not in targets_set and len(children_users.get(uz, ())) == 1)
                    v_priv = (vz not in targets_set and len(children_users.get(vz, ())) == 1)
                    if u_priv or v_priv:
                        for x_u, k1 in ((ua, ub), (ub, ua)):
                            for x_v, k2 in ((va, vb), (vb, va)):
                                if x_u != x_v or x_u not in avail_safe:
                                    continue
                                if k1 not in avail_safe or k2 not in avail_safe:
                                    continue
                                kc = (k1 + k2) if op_z == "+" else (k1 - k2 if k1 > k2 else 0)
                                if kc <= 0 or kc > vl:
                                    continue
                                if kc in avail_safe and kc not in (uz if u_priv else 0, vz if v_priv else 0):
                                    if _egraph_eval_valid("*", x_u, kc, z, vl):
                                        rewrites.append({z: ("*", x_u, kc)})
                                elif u_priv and v_priv and k1 != k2 and kc not in down_z and kc not in cur:
                                    if _egraph_eval_valid(op_z, k1, k2, kc, vl) and _egraph_eval_valid("*", x_u, kc, z, vl):
                                        rewrites.append({kc: (op_z, k1, k2), z: ("*", x_u, kc)})

            # Rule C: Private-cone 1-op & 2-op collapse against safe non-dependent pool
            if len(cone_z) >= 2:
                safe_pool = avail_safe - cone_z
                pool_sorted = sorted(safe_pool)
                r1 = _egraph_find_1op_in_pool(z, pool_sorted, safe_pool, vl)
                if r1 is not None and _egraph_eval_valid(r1[0], r1[1], r1[2], z, vl):
                    rewrites.append({z: r1})
                elif len(cone_z) >= 3 and len(pool_sorted) <= 450:
                    anchors = [p for p in pool_sorted if p <= 256 or (p & (p - 1)) == 0]
                    for p in pool_sorted[:40] + pool_sorted[-40:]:
                        anchors.append(p)
                    seen_a: set[int] = set()
                    for p in anchors:
                        if p in seen_a:
                            continue
                        seen_a.add(p)
                        if len(seen_a) > 96:
                            break
                        rem_cands: list[tuple[int, str, bool]] = []
                        if z > p:
                            rem_cands.append((z - p, "+", True))
                        if p > z:
                            rem_cands.append((p - z, "-", False))
                        if z + p <= vl:
                            rem_cands.append((z + p, "-", True))
                        if p > 1 and z % p == 0:
                            rem_cands.append((z // p, "*", True))
                        for w_val, zop, w_left in rem_cands:
                            if w_val <= 0 or w_val > vl or w_val in cur or w_val in down_z or w_val in seeds_set:
                                continue
                            r_w = _egraph_find_1op_in_pool(w_val, pool_sorted, safe_pool, vl)
                            if r_w is not None and _egraph_eval_valid(r_w[0], r_w[1], r_w[2], w_val, vl):
                                z_rhs = (zop, w_val, p) if w_left else (zop, p, w_val)
                                if _egraph_eval_valid(z_rhs[0], z_rhs[1], z_rhs[2], z, vl):
                                    rewrites.append({w_val: r_w, z: z_rhs})
                                    break
                        if rewrites:
                            break

            accepted_here = False
            for rw in rewrites:
                cand_raw = dict(cur)
                cand_raw.update(rw)
                if not _can_merge_acyclic({k: v for k, v in cur.items() if k not in rw}, rw, seeds_set):
                    continue
                cand_pruned = _prune(cand_raw)
                if _liveness_accept(cand_pruned):
                    cur = cand_pruned
                    improved = True
                    accepted_here = True
                    break
            if accepted_here:
                break
        if not improved:
            break

    # Multi-hop Rust egglog e-graph equality saturation + Warm-Started CP-SAT extraction
    rem_budget = time_budget - (time.monotonic() - t0)
    if len(cur) >= 4 and rem_budget > 0.08:
        try:
            eg_sat = egraph_compress_defs(
                puzzle, cur, targets, seeds_set, max_iters=2, time_budget=min(0.45, rem_budget)
            )
            if len(eg_sat) < len(cur):
                eg_pruned = _prune(eg_sat)
                if _liveness_accept(eg_pruned):
                    cur = eg_pruned
        except Exception as exc_eg:
            diag_warn("egraph_compress", f"{puzzle.id} egglog compression failed", exc_eg, fatal_in_strict=True)
    return cur


def _generate_diverse_trace_portfolio(
    puzzle: Puzzle,
    targets: list[int],
    seeds_set: set[int],
    de: DictEngine,
    cur_defs: dict[int, tuple[str, int, int]],
    cand_recipes: dict[int, list[dict[int, tuple[str, int, int]]]],
    smooth_map: dict[int, list[list[tuple[str, int, int, int]]]],
    cur_topo_targets: list[int],
    *,
    n_traces: int = 36,
    time_budget: float = 0.95,
    sa_threads: int = 1,
) -> list[dict[int, tuple[str, int, int]]]:
    """
    Generate a diverse portfolio of valid acyclic DAG traces (`24-48` structures)
    in bounded wall time by:
      1. Closing cached `cand_recipes` & `smooth_map` cones down to `seeds_set` via `cur_defs`/`de`
      2. Generating hub-exclusion perturbations dropping shared hubs from `cur_defs`
      3. Sampling stochastic recipe-jittered orderings over closed cones (<1ms/trace)
      4. Running fast randomized SetWalk restarts when budget permits
    """
    import random

    t0 = time.monotonic()
    req_all = [t for t in targets if t not in seeds_set]
    if len(req_all) < 2 or time_budget < 0.10:
        return []

    max_keep_len = len(cur_defs) + 32
    seen_sigs: set[tuple[tuple[int, str, int, int], ...]] = {
        tuple(sorted((k, op, a, b) for k, (op, a, b) in cur_defs.items()))
    }
    traces: list[dict[int, tuple[str, int, int]]] = []

    def _add_trace(d_raw: Optional[dict[int, tuple[str, int, int]]]) -> None:
        if not d_raw or len(d_raw) > max_keep_len:
            return
        d_p = _prune_dag_local(d_raw, targets, seeds_set)
        if len(d_p) > max_keep_len or not all(t in d_p or t in seeds_set for t in targets):
            return
        sig = tuple(sorted((k, op, a, b) for k, (op, a, b) in d_p.items()))
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            traces.append(d_p)

    # Pre-close all target recipes to `seeds_set` so any target permutation recombines in O(|rc|)
    closed_pool: dict[int, list[dict[int, tuple[str, int, int]]]] = {}
    pool_sigs: dict[int, set[tuple[tuple[int, str, int, int], ...]]] = {}
    seed_sorted_dp = sorted(seeds_set)
    gap_synth_cache: dict[int, Optional[dict[int, tuple[str, int, int]]]] = {}

    def _close_to_seeds(
        tgt: int, raw_rc: dict[int, tuple[str, int, int]], max_sz: int = 44
    ) -> Optional[dict[int, tuple[str, int, int]]]:
        cone = dict(raw_rc)
        stk = [u for _, (_, a, b) in raw_rc.items() for u in (a, b) if u not in seeds_set and u not in cone]
        vis = set(cone.keys()) | seeds_set
        while stk:
            u = stk.pop()
            if u in vis:
                continue
            vis.add(u)
            ddef = cur_defs.get(u) or de.get_dict_def(u)
            if ddef is None or ddef[1] == u or ddef[2] == u:
                return None
            cone[u] = ddef
            if len(cone) > max_sz:
                return None
            if ddef[1] not in vis:
                stk.append(ddef[1])
            if ddef[2] not in vis:
                stk.append(ddef[2])
        cone_p = _prune_dag_local(cone, [tgt], seeds_set)
        if tgt not in cone_p or len(cone_p) > max_sz:
            return None
        return cone_p if _can_merge_acyclic({}, cone_p, seeds_set) else None

    for t in req_all:
        base_c = _prune_dag_local(cur_defs, [t], seeds_set)
        lst_c: list[dict[int, tuple[str, int, int]]] = []
        sigs_c: set[tuple[tuple[int, str, int, int], ...]] = set()
        if t in base_c:
            lst_c.append(base_c)
            sigs_c.add(tuple(sorted((k, op, a, b) for k, (op, a, b) in base_c.items())))
        lim_c = max(36, len(base_c) + 18) if base_c else 44
        for rc in cand_recipes.get(t, [])[:16]:
            cl = _close_to_seeds(t, rc, max_sz=lim_c)
            if cl is not None:
                sg = tuple(sorted((k, op, a, b) for k, (op, a, b) in cl.items()))
                if sg not in sigs_c:
                    sigs_c.add(sg)
                    lst_c.append(cl)
        for ops_s in smooth_map.get(t, [])[:4]:
            nd_s = _sub_dag_new_nodes(ops_s, {}, de, max_nodes=lim_c)
            if nd_s is not None:
                cl = _close_to_seeds(t, nd_s, max_sz=lim_c)
                if cl is not None:
                    sg = tuple(sorted((k, op, a, b) for k, (op, a, b) in cl.items()))
                    if sg not in sigs_c:
                        sigs_c.add(sg)
                        lst_c.append(cl)
        # Harvest distinct factor/quotient decompositions already cached in de._tp_cache / _mitm_cache
        for cache_key in ((t, de.univ_ctx is not None, False), (t, de.univ_ctx is not None, True), (t, False, False)):
            for tp_item in (de._tp_cache.get(cache_key) or ())[:8]:
                d1, d2, prod, gap, sgn = tp_item
                ops_tp = [("*", d1, d2, prod)] if prod not in seeds_set and not de.has(prod) else []
                if gap == 0:
                    if not ops_tp:
                        ddef_p = de.get_dict_def(t)
                        if ddef_p is not None:
                            ops_tp = [(ddef_p[0], ddef_p[1], ddef_p[2], t)]
                elif gap in seeds_set or gap in cur_defs or de.has(gap):
                    ops_tp.append(("+" if sgn == 1 else "-", prod, gap, t))
                elif gap <= (1 << 28):
                    if gap not in gap_synth_cache:
                        ng = _naf_ops(gap, de.vl, de.powers) if gap <= 65536 else None
                        if ng:
                            gap_synth_cache[gap] = _sub_dag_new_nodes(ng, {}, de, max_nodes=16)
                        else:
                            gap_synth_cache[gap] = _synthesize_best_marginal(
                                gap, {}, seed_sorted_dp, de, depth=1, enable_heavy=False, lns_fast=True
                            )
                    gd_tp = gap_synth_cache[gap]
                    if not gd_tp:
                        continue
                    ops_tp.extend((opg, ag, bg, rg) for rg, (opg, ag, bg) in gd_tp.items())
                    ops_tp.append(("+" if sgn == 1 else "-", prod, gap, t))
                else:
                    continue
                if ops_tp:
                    nd_tp = _sub_dag_new_nodes(ops_tp, {}, de, max_nodes=lim_c)
                    if nd_tp is not None:
                        cl = _close_to_seeds(t, nd_tp, max_sz=lim_c)
                        if cl is not None:
                            sg = tuple(sorted((k, op, a, b) for k, (op, a, b) in cl.items()))
                            if sg not in sigs_c:
                                sigs_c.add(sg)
                                lst_c.append(cl)
                                if len(lst_c) >= 12:
                                    break
            if len(lst_c) >= 12:
                break
        for mitm_item in (de._mitm_cache.get((t, de.univ_ctx is not None)) or ())[:6]:
            if len(lst_c) >= 14:
                break
            ma, mq, mr, msgn, _ = mitm_item
            mprod = ma * mq
            if mprod <= 0 or mprod > de.vl:
                continue
            ops_m = [("*", ma, mq, mprod)]
            if mr > 0:
                if not (mr in seeds_set or mr in cur_defs or de.has(mr)):
                    if mr > (1 << 28):
                        continue
                    if mr not in gap_synth_cache:
                        nm = _naf_ops(mr, de.vl, de.powers) if mr <= 65536 else None
                        if nm:
                            gap_synth_cache[mr] = _sub_dag_new_nodes(nm, {}, de, max_nodes=16)
                        else:
                            gap_synth_cache[mr] = _synthesize_best_marginal(
                                mr, {}, seed_sorted_dp, de, depth=1, enable_heavy=False, lns_fast=True
                            )
                    gd_m = gap_synth_cache[mr]
                    if not gd_m:
                        continue
                    ops_m.extend((opg, ag, bg, rg) for rg, (opg, ag, bg) in gd_m.items())
                ops_m.append(("+" if msgn == 1 else "-", mprod, mr, t))
            nd_m = _sub_dag_new_nodes(ops_m, {}, de, max_nodes=lim_c)
            if nd_m is not None:
                cl = _close_to_seeds(t, nd_m, max_sz=lim_c)
                if cl is not None:
                    sg = tuple(sorted((k, op, a, b) for k, (op, a, b) in cl.items()))
                    if sg not in sigs_c:
                        sigs_c.add(sg)
                        lst_c.append(cl)
        closed_pool[t] = lst_c
        pool_sigs[t] = sigs_c

    # 1. Hub-exclusion perturbed DAGs (only re-synthesizes direct consumers of banned hub)
    req_set = set(req_all)
    hub_use: Counter[int] = Counter()
    for _, (_, ax, bx) in cur_defs.items():
        if ax not in seeds_set and ax not in req_set:
            hub_use[ax] += 1
        if bx not in seeds_set and bx not in req_set and bx != ax:
            hub_use[bx] += 1
    ban_cands = [h for h, cnt in hub_use.most_common(6) if cnt >= 2]
    for h_ban in ban_cands[:4]:
        if (time.monotonic() - t0) > time_budget * 0.45 or len(traces) >= n_traces:
            break
        act_defs: dict[int, tuple[str, int, int]] = {}
        act_keys: set[int] = set(seeds_set)
        ok_b = True
        for t in (cur_topo_targets or req_all):
            if t in act_keys:
                continue
            picked: Optional[dict[int, tuple[str, int, int]]] = None
            best_sc = (10**9, 0)
            for rc in closed_pool.get(t, ()):
                if h_ban in rc:
                    continue
                rc_new = {k: v for k, v in rc.items() if k not in act_keys}
                if t in rc_new and _can_merge_acyclic(act_defs, rc_new, seeds_set):
                    sc = (len(rc_new), -sum(1 for _, (_, a, b) in rc_new.items() for x in (a, b) if x in act_defs))
                    if sc < best_sc:
                        best_sc = sc
                        picked = rc_new
            if picked is None:
                ban_sorted = sorted(k for k in act_keys if k != h_ban)
                syn_b = _synthesize_best_marginal(
                    t, act_defs, ban_sorted, de, depth=1,
                    extra_cands=smooth_map.get(t), enable_heavy=False, lns_fast=True,
                )
                if syn_b and h_ban not in syn_b and _can_merge_acyclic(act_defs, syn_b, seeds_set):
                    picked = syn_b
            if not picked:
                ok_b = False
                break
            act_defs.update(picked)
            act_keys.update(picked.keys())
        if ok_b:
            _add_trace(act_defs)

    # 2. Fast stochastic recipe-jittered orderings over closed cones (<1ms per trace)
    rng = random.Random(202607 + len(req_all) * 31 + (sum(req_all) & 0xFFFF))
    by_bits = sorted(req_all, key=lambda x: (x.bit_length(), x))
    base_orders = [
        list(cur_topo_targets or req_all),
        by_bits,
        list(reversed(by_bits)),
        by_bits[::2] + by_bits[1::2],
    ]
    n_stoch_lim = min(n_traces, len(traces) + 30)
    for tr_i in range(60):
        if (time.monotonic() - t0) > time_budget * 0.78 or len(traces) >= n_stoch_lim:
            break
        if tr_i < len(base_orders):
            ord_t = list(base_orders[tr_i])
        else:
            ord_t = list(base_orders[tr_i % len(base_orders)])
            win_k = max(2, min(6, len(ord_t) // 3))
            for _ in range(max(2, len(ord_t) // 2)):
                ia = rng.randrange(len(ord_t))
                ib = min(len(ord_t) - 1, max(0, ia + rng.randint(-win_k, win_k)))
                ord_t[ia], ord_t[ib] = ord_t[ib], ord_t[ia]

        act_defs = {}
        act_keys = set(seeds_set)
        ok_t = True
        for t in ord_t:
            if t in act_keys:
                continue
            opts_t: list[tuple[int, dict[int, tuple[str, int, int]]]] = []
            for rc in closed_pool.get(t, ()):
                rc_new = {k: v for k, v in rc.items() if k not in act_keys}
                if t in rc_new and _can_merge_acyclic(act_defs, rc_new, seeds_set):
                    opts_t.append((len(rc_new), rc_new))
            if not opts_t:
                base_c = _prune_dag_local(cur_defs, [t], seeds_set)
                rc_new = {k: v for k, v in base_c.items() if k not in act_keys}
                if t in rc_new and _can_merge_acyclic(act_defs, rc_new, seeds_set):
                    opts_t.append((len(rc_new), rc_new))
            if not opts_t:
                ok_t = False
                break
            opts_t.sort(key=lambda x: x[0])
            top_lim = opts_t[0][0] + (3 if tr_i % 3 == 2 else 2)
            pool_c = [rc_o for c_o, rc_o in opts_t if c_o <= top_lim][:4]
            pick_rc = pool_c[0] if (len(pool_c) == 1 or rng.random() < 0.40) else rng.choice(pool_c)
            act_defs.update(pick_rc)
            act_keys.update(pick_rc.keys())
        if ok_t:
            _add_trace(act_defs)

    # 3. Fast SetWalk structural restarts on top distinct traces
    rem_sw = time_budget - (time.monotonic() - t0)
    if rem_sw >= 0.14 and len(cur_defs) <= 420 and len(traces) < n_traces:
        try:
            from src.setwalk_engine import setwalk_optimize_defs
            seed_pool = [cur_defs] + traces[:3]
            for d_seed in seed_pool:
                rem_s = time_budget - (time.monotonic() - t0)
                if rem_s < 0.12 or len(traces) >= n_traces:
                    break
                sw_res = setwalk_optimize_defs(
                    puzzle, d_seed, time_budget=min(0.18, rem_s),
                    enable_pass3=False, n_threads=max(1, int(sa_threads)),
                )
                _add_trace(sw_res)
        except Exception:
            pass

    return traces


def _solve_u_mode(
    puzzle: Puzzle,
    de: DictEngine,
    *,
    allow_u: bool,
    compact_u: bool = False,
    targets: list[int],
    seeds_set: set[int],
    latent_roots: list[int],
    bidir_hubs: list[int],
    shared_muls: Optional[list[int]] = None,
    steiner_bridges: list[dict],
    puzzle_aff: float,
    _superopt_s: Optional[float] = None,
    gpu_seed_recipes: Optional[dict[int, list[dict[int, tuple[str, int, int]]]]] = None,
    live_gpu_edges: Optional[list[tuple[str, int, int, int]]] = None,
    initial_gpu_edge_count: int = 0,
    out_variants: Optional[list[dict[int, tuple[str, int, int]]]] = None,
    out_progs: Optional[list[list[Instruction]]] = None,
    sa_threads: int = 1,
    skip_internal_gpu: bool = False,
    t_deadline: Optional[float] = None,
    warm_init_defs: Optional[dict[int, tuple[str, int, int]]] = None,
) -> Optional[list[Instruction]]:
    """Run one complete synthesis, LNS, hypergraph MILP, compiler, and superopt pass for `allow_u`."""
    from src.verifier import verify_program
    from src.postpass import remove_dead_ops

    de.set_allow_univ(allow_u)
    st_pair_cost, st_hubs, st_lns_pairs = _build_steiner_plan(targets, steiner_bridges, de)
    live_gpu_seen_n = [int(initial_gpu_edge_count)]

    def _inject_gpu_seed_recs(
        g_recs: Optional[dict[int, list[dict[int, tuple[str, int, int]]]]],
        dst_crec: dict[int, list[dict[int, tuple[str, int, int]]]],
        dst_smap: dict[int, list[list[tuple[str, int, int, int]]]],
    ) -> None:
        if not g_recs:
            return
        for gt, gl in g_recs.items():
            # Only inject ultra-compact GPU seed recipes (<=8 ops in pool, <=6 ops in smooth shortcuts)
            # so isolated BFS trees never suppress cross-target active-DAG sharing in _ordering_beam_synthesis.
            gl_s = sorted((rc for rc in gl if len(rc) <= 8), key=len)[:2]
            for rdict in gl_s:
                dst_crec[gt].append(rdict)
            inj_s = 0
            for rdict in gl_s:
                if len(rdict) <= 6:
                    ops_g: list[tuple[str, int, int, int]] = []
                    rem_g = dict(rdict)
                    seen_g = set(seeds_set)
                    while rem_g:
                        prog_g = False
                        for gk, (gop, ga, gb) in list(rem_g.items()):
                            if ga in seen_g and gb in seen_g:
                                ops_g.append((gop, ga, gb, gk))
                                seen_g.add(gk)
                                del rem_g[gk]
                                prog_g = True
                        if not prog_g:
                            break
                    if not rem_g and gt in seen_g and ops_g and len(ops_g) <= 6:
                        dst_smap.setdefault(gt, []).append(ops_g)
                        inj_s += 1
                        if inj_s >= 2:
                            break

    t_mode0 = time.monotonic()
    mode_span = max(0.5, t_deadline - t_mode0) if t_deadline is not None else 999.0
    t_synth_dl = (t_mode0 + mode_span * (0.38 if compact_u else 0.40)) if t_deadline is not None else None
    tail_reserve = (
        min(3.4, max(1.6, mode_span * 0.20)) if (t_deadline is not None and mode_span >= 8.0)
        else (min(2.0, mode_span * 0.20) if t_deadline is not None else 0.0)
    )

    def _dl_rem(default_s: float = 999.0, min_s: float = 0.0) -> float:
        if t_deadline is None:
            return default_s
        rem_v = t_deadline - time.monotonic()
        if rem_v <= 0.0:
            return 0.0
        return max(min(min_s, rem_v), min(default_s, rem_v))

    def _dl_stage(default_s: float, *, reserve_s: float = 0.0) -> float:
        if t_deadline is None:
            return default_s
        avail = (t_deadline - reserve_s) - time.monotonic()
        return max(0.0, min(default_s, avail))

    def _past_dl(pad_s: float = 0.0) -> bool:
        return t_deadline is not None and (time.monotonic() + pad_s) >= t_deadline

    def _past_synth_dl(pad_s: float = 0.0) -> bool:
        return t_synth_dl is not None and (time.monotonic() + pad_s) >= t_synth_dl

    if True:
        def prune_dag(dmap: dict[int, tuple[str, int, int]], req: list[int] = targets) -> dict[int, tuple[str, int, int]]:
            keep: dict[int, tuple[str, int, int]] = {}
            stk = list(req)
            vis = set(seeds_set)
            while stk:
                u = stk.pop()
                if u in vis or u not in dmap:
                    continue
                vis.add(u)
                op, a, b = dmap[u]
                keep[u] = (op, a, b)
                if a not in vis:
                    stk.append(a)
                if b not in vis:
                    stk.append(b)
            return keep

        univ_modes = (allow_u,)
        best_by_u: dict[bool, dict[int, tuple[str, int, int]]] = {}
        alt_init_defs: Optional[dict[int, tuple[str, int, int]]] = None
        alt_init_univ: Optional[bool] = None
        low_press_defs: Optional[dict[int, tuple[str, int, int]]] = None
        low_press_univ: Optional[bool] = None
        low_press_key: Optional[tuple[int, int, int]] = None
        smooth_by_u: dict[bool, dict[int, list[list[tuple[str, int, int, int]]]]] = {}
        beam_orders_by_u: dict[bool, list[list[int]]] = {}
        cand_recipes_by_u: dict[bool, dict[int, list[dict[int, tuple[str, int, int]]]]] = {
            False: defaultdict(list),
            True: defaultdict(list),
        }
        collected_ord_by_u: dict[bool, list[dict[int, tuple[str, int, int]]]] = {
            False: [],
            True: [],
        }

        def _record_ord_candidate(cand_raw: dict[int, tuple[str, int, int]], u_flag: bool) -> None:
            nonlocal low_press_defs, low_press_univ, low_press_key, alt_init_defs, alt_init_univ
            pruned_act = prune_dag(cand_raw)
            coll_u = collected_ord_by_u[u_flag]
            if len(coll_u) < 8 and not any(pruned_act == cd for cd in coll_u):
                coll_u.append(pruned_act)
            pk_a, ov_a = _dag_peak_pressure(pruned_act, targets, seeds_set, puzzle.registers)
            lp_key = (ov_a, pk_a, len(pruned_act))
            if low_press_key is None or lp_key < low_press_key:
                low_press_key = lp_key
                low_press_defs = pruned_act
                low_press_univ = u_flag
            prev_u = best_by_u.get(u_flag)
            if prev_u is None or len(pruned_act) < len(prev_u):
                if prev_u is not None and (alt_init_defs is None or len(prev_u) < len(alt_init_defs)):
                    alt_init_defs = prev_u
                    alt_init_univ = u_flag
                best_by_u[u_flag] = pruned_act
            elif pruned_act != prev_u and (alt_init_defs is None or len(pruned_act) < len(alt_init_defs)):
                alt_init_defs = pruned_act
                alt_init_univ = u_flag

        for allow_u in univ_modes:
            de.set_allow_univ(allow_u)
            crec = cand_recipes_by_u[allow_u]
            if len(targets) >= 3:
                split_tp_qs: list[int] = list(targets)
                seen_tp_q: set[int] = set(targets)
                tp_shifts = tuple(sh for sh in (30, 32, 28, 24) if (1 << sh) in de.powers)
                for _t_tp in targets:
                    if len(split_tp_qs) >= 320:
                        break
                    for _sh_tp in tp_shifts:
                        _bp_tp = 1 << _sh_tp
                        if _t_tp <= _bp_tp:
                            continue
                        _q_tp, _r_tp = divmod(_t_tp, _bp_tp)
                        _q_rnd, _r_rnd = _q_tp, _r_tp
                        if _r_rnd > _bp_tp // 2 and (_q_rnd + 1) * _bp_tp <= de.vl:
                            _q_rnd += 1
                            _r_rnd = _q_rnd * _bp_tp - _t_tp
                        for _cand_tp in (_q_rnd, _r_rnd, _q_tp):
                            if (
                                _cand_tp > 100
                                and 12 <= _cand_tp.bit_length() <= 38
                                and _cand_tp not in seen_tp_q
                                and not de.has(_cand_tp)
                            ):
                                seen_tp_q.add(_cand_tp)
                                split_tp_qs.append(_cand_tp)
                                if len(split_tp_qs) >= 320:
                                    break
                de.batch_two_pointer(split_tp_qs, K=16)
            s_map = _precompute_smooth_bpe(targets, de)
            lll_deps_map: dict[int, set[int]] = {}
            joint_hubs, trunk_recs, trunk_ops = _discover_joint_trunks_and_anchors(
                targets, de, latent_roots, out_lll_deps=lll_deps_map,
            )
            for jt_t, jr_list in trunk_recs.items():
                crec[jt_t].extend(jr_list)
            for jt_t, jo_list in trunk_ops.items():
                s_map.setdefault(jt_t, []).extend(jo_list)
            base_s_map = {k_sm: list(v_sm) for k_sm, v_sm in s_map.items()}
            _inject_gpu_seed_recs(gpu_seed_recipes, crec, s_map)
            smooth_by_u[allow_u] = s_map
            mst_order = _target_mst_order(targets, de, steiner_pair_cost=st_pair_cost)
            base_orderings = [
                sorted(targets, key=lambda t: (t.bit_length(), t)),
                sorted(targets, key=lambda t: (0 if t in s_map else 1, t.bit_length(), t)),
                mst_order,
                sorted(targets, key=lambda t: (-t.bit_length(), t)),
            ]
            if lll_deps_map:
                # Place LLL dependency sources ahead of LLL-derived targets cleanly
                lll_src_set = {u for ds_u in lll_deps_map.values() for u in ds_u}
                lll_ord = sorted(
                    targets,
                    key=lambda t: (0 if t in lll_src_set else (2 if t in lll_deps_map else 1), t.bit_length(), t),
                )
                if lll_ord not in base_orderings:
                    base_orderings.append(lll_ord)
            gpu_hub_freq: Counter[int] = Counter()
            if gpu_seed_recipes:
                t_set_loc = set(targets)
                for _, gl in gpu_seed_recipes.items():
                    for rdict in gl:
                        for _, (_, ga, gb) in rdict.items():
                            if ga not in seeds_set and ga not in t_set_loc:
                                gpu_hub_freq[ga] += 1
                            if gb not in seeds_set and gb not in t_set_loc:
                                gpu_hub_freq[gb] += 1
            gpu_shared_hubs = [h for h, cnt in gpu_hub_freq.most_common(4) if cnt >= 2]
            hub_prefix = [
                h for h in (joint_hubs[:4] + gpu_shared_hubs[:3] + st_hubs[:3] + bidir_hubs[:3] + (shared_muls[:3] if shared_muls else []))
                if h not in seeds_set
            ]
            # Deduplicate hub_prefix preserving priority
            seen_hp: set[int] = set()
            hub_prefix = [h for h in hub_prefix if not (h in seen_hp or seen_hp.add(h))][:8]
            b_ords = [mst_order, base_orderings[0], base_orderings[1], base_orderings[3]]
            if hub_prefix:
                b_ords.append(hub_prefix + mst_order)
            if latent_roots:
                b_ords.append(latent_roots + base_orderings[0])
            beam_orders_by_u[allow_u] = b_ords

            has_heavy = (de.p2_size > 0 or bool(de.split_muls))
            # Portfolio over rank_modes: "ml" (structured hubs), "ext" (entropy/random guard),
            # and "ml_explore" (+1 op shared hub gamble on clustered puzzles).
            if compact_u:
                ords = [
                    (base_orderings[0], True, "ml"),
                    (base_orderings[1], True, "ml"),
                    (mst_order, True, "ml"),
                    (base_orderings[3], True, "ml"),
                    (base_orderings[0], True, "ext"),
                ]
                if puzzle_aff >= 0.30 or (puzzle_aff >= 0.15 and (len(st_hubs) >= 2 or len(shared_muls) >= 2)):
                    ords.append((base_orderings[0], True, "ml_explore"))
                if hub_prefix:
                    ords.append((hub_prefix + mst_order, True, "ml"))
                if latent_roots:
                    ords.append((latent_roots + base_orderings[0], True, "ml"))
            else:
                ords = [(o, True, "ml") for o in base_orderings]
                ords.extend((o, True, "ext") for o in (base_orderings[0], base_orderings[1], mst_order, base_orderings[3]))
                if puzzle_aff >= 0.30 or (puzzle_aff >= 0.15 and (len(st_hubs) >= 2 or len(shared_muls) >= 2)):
                    ords.append((base_orderings[0], True, "ml_explore"))
                    ords.append((mst_order, True, "ml_explore"))
                    if hub_prefix:
                        ords.append((hub_prefix + mst_order, True, "ml_explore"))
                if latent_roots:
                    ords.append((latent_roots + base_orderings[0], True, "ml"))
                if hub_prefix:
                    ords.append((hub_prefix + mst_order, True, "ml"))
                if len(targets) >= 6:
                    ords.append((list(reversed(mst_order)), True, "ml"))
                    ords.append((base_orderings[0][::2] + base_orderings[0][1::2], True, "ml"))
                if has_heavy:
                    ords.append((base_orderings[0], False, "ext"))
                    ords.append((mst_order, False, "ml"))

            # Deduplicate identical (order, use_heavy, rmode) runs (common when s_map is empty)
            seen_ords: set[tuple[tuple[int, ...], bool, str]] = set()
            dedup_ords: list[tuple[list[int], bool, str]] = []
            for o_lst, uh, rm in ords:
                ok_o = (tuple(o_lst), uh, rm)
                if ok_o not in seen_ords:
                    seen_ords.add(ok_o)
                    dedup_ords.append((o_lst, uh, rm))

            if dedup_ords:
                base_ord_u = dedup_ords[0][0]
                ext_h_key = (tuple(base_ord_u), True, "ext")
                if ext_h_key not in seen_ords:
                    seen_ords.add(ext_h_key)
                    dedup_ords.append((base_ord_u, True, "ext"))

            t_ord_start = time.monotonic()
            ord_min_runs = 1 if (compact_u or t_deadline is not None) else 3
            ord_time_lim = (4.5 if compact_u else 9.0)
            if t_deadline is not None:
                ord_time_lim = min(ord_time_lim, max(2.0, mode_span * 0.36))
            collected_ord_defs = collected_ord_by_u[allow_u]
            if (
                warm_init_defs is not None
                and all(t in warm_init_defs or t in seeds_set for t in targets)
            ):
                _record_ord_candidate(warm_init_defs, allow_u)
                # When warm-started in compact/bounded mode, skip redundant cold rebuilds and focus budget on LNS + ColGen.
                if compact_u or not allow_u:
                    if t_deadline is not None and (t_deadline - time.monotonic()) < 6.5:
                        dedup_ords = []
                    else:
                        dedup_ords = dedup_ords[:1]
            for ord_cnt_i, (order, use_heavy, rmode) in enumerate(dedup_ords):
                if ord_cnt_i >= ord_min_runs and allow_u in best_by_u and (
                    (time.monotonic() - t_ord_start) > ord_time_lim
                    or _past_synth_dl()
                    or _past_dl()
                ):
                    break
                active_defs: dict[int, tuple[str, int, int]] = {}
                active_sorted = sorted(de.seeds)
                active_set = set(active_sorted)

                aborted_ord = False
                for ord_i, item in enumerate(order):
                    if ord_cnt_i >= ord_min_runs and allow_u in best_by_u and (
                        (time.monotonic() - t_ord_start) > ord_time_lim * 1.35
                        or _past_synth_dl()
                        or _past_dl()
                    ):
                        aborted_ord = True
                        break
                    col: Optional[list[dict[int, tuple[str, int, int]]]] = [] if item in targets else None
                    rem_t = [
                        x for x in order[ord_i + 1 :]
                        if x not in active_set and x not in seeds_set
                    ]
                    _tight_ord_dl = _past_synth_dl() or _past_dl(2.5)
                    added = _synthesize_best_marginal(
                        item,
                        active_defs,
                        active_sorted,
                        de,
                        depth=2,
                        extra_cands=(base_s_map.get(item) if ord_cnt_i == 0 else s_map.get(item)),
                        recipe_collector=col,
                        enable_heavy=(use_heavy and not _tight_ord_dl),
                        lns_fast=((ord_cnt_i >= 1) or _tight_ord_dl),
                        rem_targets=rem_t,
                        rank_mode=rmode,
                        puzzle_aff=puzzle_aff,
                    )
                    if added is None and item in targets:
                        # Guaranteed single-target NAF/binary rescue so 1 hard target never drops the whole DAG
                        n_bk = _naf_ops(item, de.vl, de.powers)
                        if n_bk:
                            added = _sub_dag_new_nodes(n_bk, active_defs, de)
                    if col:
                        _extend_collected(crec[item], col, limit=6)
                    if added:
                        active_defs.update(added)
                        active_set.update(added.keys())
                        active_sorted = sorted(active_set)

                if (not aborted_ord) and all(t in active_defs or t in seeds_set for t in targets):
                    _record_ord_candidate(active_defs, allow_u)

        if not best_by_u:
            return None

        def _update_low_press(cand_d: dict[int, tuple[str, int, int]]) -> None:
            nonlocal low_press_key, low_press_defs, low_press_univ
            pk_c, ov_c = _dag_peak_pressure(cand_d, targets, seeds_set, puzzle.registers)
            kp_c = (ov_c, pk_c, len(cand_d))
            if low_press_key is None or kp_c < low_press_key:
                low_press_key = kp_c
                low_press_defs = cand_d
                low_press_univ = best_univ

        def _accept_pair(cand_d: dict[int, tuple[str, int, int]], ref_d: dict[int, tuple[str, int, int]]) -> bool:
            if len(cand_d) < len(ref_d):
                if (len(ref_d) - len(cand_d)) == 1:
                    pk_old, ov_old = _dag_peak_pressure(ref_d, targets, seeds_set, puzzle.registers)
                    if pk_old > puzzle.registers - 2:
                        pk_new, ov_new = _dag_peak_pressure(cand_d, targets, seeds_set, puzzle.registers)
                        if pk_new > puzzle.registers - 2 and ov_new > ov_old + 24:
                            _update_low_press(ref_d)
                            return False
                return True
            if len(cand_d) == len(ref_d):
                pk_old, ov_old = _dag_peak_pressure(ref_d, targets, seeds_set, puzzle.registers)
                if pk_old > puzzle.registers - 2:
                    pk_new, ov_new = _dag_peak_pressure(cand_d, targets, seeds_set, puzzle.registers)
                    return (ov_new, pk_new) < (ov_old, pk_old)
            return False

        def _single_lns_pass(
            start_d: dict[int, tuple[str, int, int]],
            u_flag: bool,
            *,
            max_sweeps: int = 3,
        ) -> dict[int, tuple[str, int, int]]:
            de.set_allow_univ(u_flag)
            s_m = smooth_by_u[u_flag]
            cr_m = cand_recipes_by_u[u_flag]
            res_d = prune_dag(start_d)
            prev_ko_s: dict[int, dict[int, tuple[str, int, int]]] = {}
            for sweep_i in range(max_sweeps):
                if _past_synth_dl() or _past_dl():
                    break
                improved = False
                for t in reversed(targets):
                    if _past_synth_dl() or _past_dl():
                        break
                    keep_other = prune_dag(res_d, [x for x in targets if x != t])
                    if t in keep_other or t in seeds_set:
                        if len(keep_other) < len(res_d):
                            res_d = keep_other
                            improved = True
                        continue
                    if sweep_i > 0 and prev_ko_s.get(t) == keep_other:
                        continue
                    prev_ko_s[t] = keep_other
                    other_sorted = sorted(set(keep_other.keys()) | seeds_set)
                    col_r: list[dict[int, tuple[str, int, int]]] = []
                    new_add = _synthesize_best_marginal(
                        t, keep_other, other_sorted, de, depth=2,
                        extra_cands=s_m.get(t), recipe_collector=col_r, lns_fast=(sweep_i >= 1 or t_deadline is not None),
                    )
                    if col_r:
                        _extend_collected(cr_m[t], col_r, limit=5)
                    if new_add is not None:
                        cand_defs = dict(keep_other)
                        cand_defs.update(new_add)
                        cand_defs = prune_dag(cand_defs)
                        if _accept_pair(cand_defs, res_d):
                            res_d = cand_defs
                            improved = True
                if not improved:
                    break
            return res_d

        # Choose between allow_u=False and allow_u=True; only promote U to primary when it clearly wins >= 6 ops
        best_defs: Optional[dict[int, tuple[str, int, int]]] = None
        best_univ: bool = False
        did_dual_lns = False
        if len(best_by_u) == 1:
            best_univ, best_defs = next(iter(best_by_u.items()))
        else:
            d_false = best_by_u[False]
            d_true = best_by_u[True]
            try:
                c_false = len(remove_dead_ops(puzzle, compile_dag(puzzle, d_false, n_trials=12, max_time_s=0.30)))
            except Exception:
                c_false = len(d_false) + 999
            try:
                c_true = len(remove_dead_ops(puzzle, compile_dag(puzzle, d_true, n_trials=12, max_time_s=0.30)))
            except Exception:
                c_true = len(d_true) + 999
            if len(d_true) <= len(d_false) - 3 and c_true <= c_false - 4:
                best_univ, best_defs = True, d_true
                if alt_init_defs is None or len(d_false) <= len(d_true) + 12:
                    alt_init_defs = d_false
                    alt_init_univ = False
            else:
                best_univ, best_defs = False, d_false
                if alt_init_defs is None or len(d_true) <= len(d_false):
                    alt_init_defs = d_true
                    alt_init_univ = True

        de.set_allow_univ(best_univ)
        smooth_map = smooth_by_u[best_univ]
        cand_recipes = cand_recipes_by_u[best_univ]
        cur_defs = prune_dag(best_defs)
        pre_single_defs = dict(cur_defs)
        _cur_compiled_cache: list[Optional[int]] = [None]

        def _accept_lns_dag(cand_d: dict[int, tuple[str, int, int]]) -> bool:
            return _accept_pair(cand_d, cur_defs)

        cur_defs = _single_lns_pass(
            cur_defs, best_univ, max_sweeps=(1 if compact_u else (2 if did_dual_lns else 3))
        )

        pre_pair_defs = dict(cur_defs)

        # 2-Target Pair Rip-and-Reroute LNS (adjacent bit-lengths + non-adjacent Steiner forest pairs)
        ts_by_bits = sorted(targets, key=lambda x: (x.bit_length(), x))
        pair_budget = min(len(ts_by_bits) - 1, 10 if compact_u else 20)
        pair_list: list[tuple[int, int]] = [(ts_by_bits[pi], ts_by_bits[pi + 1]) for pi in range(pair_budget)]
        seen_pl = {(min(a, b), max(a, b)) for a, b in pair_list}
        for sa, sb in st_lns_pairs:
            k_p = (min(sa, sb), max(sa, sb))
            if k_p not in seen_pl:
                seen_pl.add(k_p)
                pair_list.append((sa, sb))
        for ta, tb in pair_list:
            if _past_synth_dl() or _past_dl():
                break
            keep_other = prune_dag(cur_defs, [x for x in targets if x != ta and x != tb])
            g_ab = math.gcd(ta, tb)
            pair_orders = [(ta, tb), (tb, ta)]
            for ord_i_p, ord_pair in enumerate(pair_orders):
                c_defs = dict(keep_other)
                c_set = set(c_defs.keys()) | seeds_set
                c_sorted = sorted(c_set)
                seq_items = ([g_ab] + list(ord_pair)) if (100 < g_ab < min(ta, tb) and g_ab not in c_set) else list(ord_pair)
                ok_pair = True
                for x in seq_items:
                    if x in c_set:
                        continue
                    col_p: list[dict[int, tuple[str, int, int]]] = [] if x in targets else None  # type: ignore[assignment]
                    add_x = _synthesize_best_marginal(
                        x, c_defs, c_sorted, de, depth=2, extra_cands=smooth_map.get(x),
                        recipe_collector=col_p, rank_mode="ext", lns_fast=(ord_i_p > 0 or t_deadline is not None),
                    )
                    if col_p:
                        _extend_collected(cand_recipes[x], col_p, limit=4)
                    if add_x is None:
                        ok_pair = False
                        break
                    c_defs.update(add_x)
                    c_set.update(add_x.keys())
                    c_sorted = sorted(c_set)
                if ok_pair and ta in c_set and tb in c_set:
                    c_pruned = prune_dag(c_defs)
                    if _accept_lns_dag(c_pruned):
                        cur_defs = c_pruned

        pre_block_defs = dict(cur_defs)

        # Bridge-Releasing Subtree-Cluster Block-LNS (deterministic bounded clusters)
        if len(targets) >= 3:
            val_users: dict[int, set[int]] = defaultdict(set)
            for t in targets:
                stk = [t]
                vis = set(seeds_set)
                while stk:
                    u = stk.pop()
                    if u in vis or u not in cur_defs:
                        continue
                    vis.add(u)
                    val_users[u].add(t)
                    _, pa, pb = cur_defs[u]
                    stk.append(pa)
                    stk.append(pb)

            seen_clusters: set[frozenset[int]] = set()
            cluster_cands: list[tuple[int, list[int]]] = []
            for cl in val_users.values():
                if 2 <= len(cl) <= 5:
                    fs = frozenset(cl)
                    if fs not in seen_clusters:
                        seen_clusters.add(fs)
                        ko = prune_dag(cur_defs, [x for x in targets if x not in fs])
                        cluster_cands.append((len(cur_defs) - len(ko), sorted(fs)))
            for wi in range(min(len(ts_by_bits) - 2, 16)):
                seed_win = {ts_by_bits[wi], ts_by_bits[wi + 1], ts_by_bits[wi + 2]}
                exp_cl = set(seed_win)
                for wt in seed_win:
                    if len(val_users.get(wt, set())) <= 4:
                        exp_cl.update(val_users.get(wt, set()))
                if 2 <= len(exp_cl) <= 5:
                    fs = frozenset(exp_cl)
                    if fs not in seen_clusters:
                        seen_clusters.add(fs)
                        ko = prune_dag(cur_defs, [x for x in targets if x not in fs])
                        cluster_cands.append((len(cur_defs) - len(ko), sorted(fs)))

            cluster_cands.sort(key=lambda x: (-x[0], x[1]))
            t_blk = time.monotonic()
            gpu_cl_used = 0
            try:
                from src.mitm2_engine import has_gpu_mitm, gpu_probe_cluster_targets
                _has_gpu_blk = False if skip_internal_gpu else has_gpu_mitm()
            except Exception:
                _has_gpu_blk = False
            _gpu_cl_pool = min(64_000_000, int(de.profile.get("gpu_mitm2_pool", 64_000_000)))
            for _, cl_list in cluster_cands[:(8 if compact_u else 16)]:
                if (time.monotonic() - t_blk) > (2.5 if compact_u else 5.0) or _past_synth_dl() or _past_dl():
                    break
                cl_set = set(cl_list)
                keep_other = prune_dag(cur_defs, [x for x in targets if x not in cl_set])
                if all(x in keep_other or x in seeds_set for x in cl_list):
                    if len(keep_other) < len(cur_defs):
                        cur_defs = keep_other
                        _cur_compiled_cache[0] = None
                    continue
                g_cl = 0
                for ia in range(len(cl_list)):
                    for ib in range(ia + 1, len(cl_list)):
                        gv = math.gcd(cl_list[ia], cl_list[ib])
                        if 100 < gv < min(cl_list) and gv > g_cl:
                            g_cl = gv
                cl_mst = _target_mst_order(cl_list, de)
                cl_orders = [cl_list, list(reversed(cl_list)), cl_mst]
                if g_cl > 100 and g_cl not in keep_other and g_cl not in seeds_set:
                    cl_orders.append([g_cl] + cl_mst)
                for ord_i_b, ord_cl in enumerate(cl_orders):
                    c_defs = dict(keep_other)
                    c_set = set(c_defs.keys()) | seeds_set
                    c_sorted = sorted(c_set)
                    ok_cl = True
                    for x in ord_cl:
                        if x in c_set:
                            continue
                        col_b: list[dict[int, tuple[str, int, int]]] = [] if x in cl_set else None  # type: ignore[assignment]
                        add_x = _synthesize_best_marginal(
                            x, c_defs, c_sorted, de, depth=2, extra_cands=smooth_map.get(x),
                            recipe_collector=col_b, rank_mode="ext", lns_fast=(ord_i_b > 0 or t_deadline is not None),
                        )
                        if col_b:
                            _extend_collected(cand_recipes[x], col_b, limit=4)
                        if add_x is None:
                            ok_cl = False
                            break
                        c_defs.update(add_x)
                        c_set.update(add_x.keys())
                        c_sorted = sorted(c_set)
                    if ok_cl and all(x in c_set for x in cl_list):
                        c_pruned = prune_dag(c_defs)
                        if _accept_lns_dag(c_pruned):
                            cur_defs = c_pruned
                            _cur_compiled_cache[0] = None

                # Joint cluster beam relative to keep_other (resolves cross-target orderings inside cluster)
                cl_keep_now = prune_dag(cur_defs, [x for x in targets if x not in cl_set])
                if len(cl_list) >= 3 and (len(cur_defs) - len(cl_keep_now)) >= 4 and (time.monotonic() - t_blk) < 5.5 and not _past_synth_dl(0.15) and not _past_dl(0.25):
                    _j_bud = _dl_stage(min(1.2, 6.2 - (time.monotonic() - t_blk)), reserve_s=tail_reserve)
                    if _j_bud >= 0.15:
                        j_pruned = _joint_cluster_beam(
                            cl_list,
                            seeds_set,
                            cl_keep_now,
                            de,
                            cand_recipes,
                            smooth_map,
                            beam_width=24,
                            time_budget=_j_bud,
                            puzzle_aff=puzzle_aff,
                            all_targets=targets,
                        )
                        if j_pruned is not None and _accept_lns_dag(j_pruned):
                            cur_defs = j_pruned
                            _cur_compiled_cache[0] = None

                # C99 Anchored Joint Cluster Value-Set Beam (searches jointly across D_local U U!)
                cl_keep_vb = prune_dag(cur_defs, [x for x in targets if x not in cl_set])
                if (
                    de.ctx is not None
                    and not compact_u
                    and 3 <= len(cl_list) <= 10
                    and (len(cur_defs) - len(cl_keep_vb)) >= 5
                    and (time.monotonic() - t_blk) < (2.5 if t_deadline is not None else 5.5)
                    and not _past_synth_dl(0.1)
                    and not _past_dl(0.35)
                ):
                    try:
                        from src.solvers.fast_engine import solve_value_beam_defs
                        cl_base = sorted(seeds_set | {v for v in cl_keep_vb if v <= (1 << 40)})
                        if len(cl_base) > 48:
                            cl_base = sorted(seeds_set | set(cl_base[:20]) | set(cl_base[-24:]))
                        rem_cl_lim = max(2, len(cur_defs) - len(cl_keep_vb) - 1)
                        if len(cl_base) + rem_cl_lim < 120:
                            vb_cl = solve_value_beam_defs(
                                cl_base, cl_list, puzzle.value_limit,
                                beam_w=192, max_steps=min(48, rem_cl_lim),
                                local_ctx=de.ctx, use_univ=best_univ,
                            )
                            if vb_cl:
                                vb_delta = {k: v for k, v in vb_cl.items() if k not in cl_keep_vb and k not in seeds_set}
                                if vb_delta and _can_merge_acyclic(cl_keep_vb, vb_delta, seeds_set):
                                    vb_defs = dict(cl_keep_vb)
                                    vb_defs.update(vb_delta)
                                    vb_pruned = prune_dag(vb_defs)
                                    if all(tx in vb_pruned or tx in seeds_set for tx in cl_list) and _accept_lns_dag(vb_pruned):
                                        cur_defs = vb_pruned
                                        _cur_compiled_cache[0] = None
                    except Exception:
                        pass

                # GPU-Assisted Heavy Block-LNS Cluster Probe (bounded so Stage F / RangeTree / Superopt are never starved)
                cl_keep_g = prune_dag(cur_defs, [x for x in targets if x not in cl_set])
                if (
                    _has_gpu_blk
                    and not compact_u
                    and gpu_cl_used < 1
                    and de.vl >= (1 << 40)
                    and (len(cur_defs) - len(cl_keep_g)) >= 8
                    and (time.monotonic() - t_mode0) < mode_span * 0.34
                    and (time.monotonic() - t_blk) < 2.2
                    and not _past_dl(max(4.5, tail_reserve + 2.5))
                ):
                    gpu_cl_used += 1
                    try:
                        gd = gpu_probe_cluster_targets(
                            cl_list, cl_keep_g, puzzle.seeds, de.vl, max_s2=_gpu_cl_pool
                        )
                        if gd is not None:
                            gp = prune_dag(gd)
                            if all(tx in gp or tx in seeds_set for tx in cl_list) and _accept_lns_dag(gp):
                                cur_defs = gp
                                _cur_compiled_cache[0] = None
                    except Exception:
                        pass

        # Merge compact alternate dictionary pools cleanly when `best_univ` or strong `U` win
        other_u = not best_univ
        if best_univ and other_u in cand_recipes_by_u:
            for t_u, u_recs in cand_recipes_by_u[other_u].items():
                if u_recs:
                    cand_recipes[t_u].extend(rc for rc in u_recs if len(rc) <= 24)

        # Include standalone seed-rooted compact recipes strictly within active `best_univ` mode
        seed_sorted = sorted(de.seeds)
        pool_u_modes = (best_univ,)
        if not _past_dl(0.45):
            for u_mode in pool_u_modes:
                de.set_allow_univ(u_mode)
                s_m_u = smooth_by_u.get(u_mode, smooth_map)
                for t in targets:
                    if _past_dl(0.45):
                        break
                    col_s: list[dict[int, tuple[str, int, int]]] = []
                    _synthesize_best_marginal(
                        t, {}, seed_sorted, de, depth=2, extra_cands=s_m_u.get(t),
                        recipe_collector=col_s, rank_mode="ml", puzzle_aff=puzzle_aff, lns_fast=True,
                    )
                    if col_s:
                        col_s.sort(key=len)
                        cand_recipes[t] = col_s[:3] + cand_recipes[t]
        de.set_allow_univ(best_univ)

        if steiner_bridges and not _past_dl(0.45):
            q1_cache: dict[int, Optional[dict[int, tuple[str, int, int]]]] = {}
            for hb in steiner_bridges[:16]:
                if _past_dl(0.45):
                    break
                q1, q2 = hb["q1"], hb["q2"]
                if q1 not in q1_cache:
                    q1_cache[q1] = _synthesize_best_marginal(q1, {}, seed_sorted, de, depth=2)
                q1_defs = q1_cache[q1]
                if not q1_defs:
                    continue
                for ti_key, qv, dv, rv, sv in (
                    (hb["t1"], q1, hb["d1"], hb["r1"], hb["s1"]),
                    (hb["t2"], q2, hb["d2"], hb["r2"], hb["s2"]),
                ):
                    if ti_key not in targets or ti_key in seeds_set:
                        continue
                    ext_ops: list[tuple[str, int, int, int]] = []
                    if qv != q1:
                        df_q = abs(qv - q1)
                        ext_ops.append(("+" if qv > q1 else "-", q1, df_q, qv))
                    prod_qv = qv * dv
                    if prod_qv > de.vl:
                        continue
                    if rv == 0:
                        ext_ops.append(("*", qv, dv, ti_key))
                    else:
                        ext_ops.append(("*", qv, dv, prod_qv))
                        ext_ops.append((sv, prod_qv, rv, ti_key))
                    nd_st = _sub_dag_new_nodes(ext_ops, q1_defs, de, max_nodes=24)
                    if nd_st is not None and ti_key in nd_st:
                        full_st = dict(q1_defs)
                        full_st.update(nd_st)
                        if len(full_st) <= 36:
                            cand_recipes[ti_key].append(full_st)

        # Stage F: Target-pair, 2D-Gauss rational, & GCD algebraic bridge recipes for Beam + Hypergraph MILP
        if not _past_dl(0.45):
            _collect_target_pair_bridges(targets, seeds_set, de, cur_defs, cand_recipes, max_pairs=40)
            if len(targets) >= 2:
                find_gauss_bridge_recipes(
                    puzzle, cur_defs, targets, de, seeds_set, _synthesize_best_marginal,
                    cand_recipes, puzzle_aff=puzzle_aff, max_pairs=16,
                )

        # Seed Stage D & Stage F beams with cur_defs's incremental topological target cones
        cur_topo_targets: list[int] = []
        if len(targets) >= 2 and cur_defs:
            t_anc_cur: dict[int, set[int]] = {}
            for t_c in targets:
                if t_c in seeds_set or t_c not in cur_defs:
                    continue
                anc_c: set[int] = set()
                stk_c = [t_c]
                while stk_c:
                    u_c = stk_c.pop()
                    if u_c in seeds_set or u_c in anc_c or u_c not in cur_defs:
                        continue
                    anc_c.add(u_c)
                    _, ca_c, cb_c = cur_defs[u_c]
                    stk_c.append(ca_c)
                    stk_c.append(cb_c)
                t_anc_cur[t_c] = anc_c
            rem_c = set(t_anc_cur.keys())
            cov_c: set[int] = set(seeds_set)
            while rem_c:
                nxt_c = min(rem_c, key=lambda x: (len(t_anc_cur[x] - cov_c), len(t_anc_cur[x]), x))
                rem_c.remove(nxt_c)
                cur_topo_targets.append(nxt_c)
                inc_nodes = t_anc_cur[nxt_c] - cov_c
                if inc_nodes and len(inc_nodes) <= 40:
                    cand_recipes[nxt_c].append({u_k: cur_defs[u_k] for u_k in inc_nodes})
                cov_c.update(inc_nodes)

        # Ingest any asynchronous Stage 2 GPU discovery edges that arrived mid-pass before Stage D/F
        if live_gpu_edges is not None:
            snap_live = list(live_gpu_edges)
            if len(snap_live) > live_gpu_seen_n[0]:
                live_gpu_seen_n[0] = len(snap_live)
                _inject_gpu_seed_recs(_build_gpu_seed_recipes(targets, seeds_set, de.vl, snap_live), cand_recipes, smooth_map)

        # Stage D: Deduplicate & diverse GBDT-prioritize (short+ML+low-ext, ML-favored, bridge buckets)
        targets_set_f = set(targets)
        for t_key in targets:
            raw_list = cand_recipes.get(t_key)
            if raw_list and len(raw_list) > 1:
                uniq_map: dict[tuple[tuple[int, str, int, int], ...], dict[int, tuple[str, int, int]]] = {}
                for rmap in raw_list:
                    sig = tuple(sorted((k, op, a, b) for k, (op, a, b) in rmap.items()))
                    if sig not in uniq_map:
                        uniq_map[sig] = rmap
                rem_other = [x for x in targets if x != t_key]
                uniq_list = list(uniq_map.values())
                try:
                    batch_ml = (
                        score_future_delta_batch(
                            [(t_key, rc) for rc in uniq_list],
                            cur_defs, seeds_set, rem_other, puzzle_aff=puzzle_aff,
                        )
                        if rem_other else [0.0] * len(uniq_list)
                    )
                except Exception:
                    batch_ml = [0.0] * len(uniq_list)
                scored_recs: list[tuple[int, int, float, bool, int, dict[int, tuple[str, int, int]]]] = []
                for idx_r, (rc, ml_s) in enumerate(zip(uniq_list, batch_ml)):
                    ext_r = sum(1 for _, (_, ax, bx) in rc.items() for x in (ax, bx) if x in cur_defs)
                    is_t_bridge = any(
                        (ax in targets_set_f and ax != t_key) or (bx in targets_set_f and bx != t_key)
                        for _, (_, ax, bx) in rc.items()
                    )
                    scored_recs.append((len(rc), -ext_r, ml_s, is_t_bridge, idx_r, rc))

                min_rlen = min(it[0] for it in scored_recs)
                by_short = sorted(scored_recs, key=lambda it: (it[0], it[1], it[2]))
                by_ml = sorted(
                    (it for it in scored_recs if it[0] <= min_rlen + 2),
                    key=lambda it: (it[2], it[0], it[1]),
                )
                by_bridge = sorted(
                    (it for it in scored_recs if it[3] or (it[0] <= min_rlen + 2 and -it[1] > 0)),
                    key=lambda it: (0 if it[3] else 1, it[0], it[1], it[2]),
                )
                diverse_recs: list[dict[int, tuple[str, int, int]]] = []
                seen_idx: set[int] = set()
                for bucket in (by_short[:2], by_ml[:2], by_bridge[:2], by_short):
                    for it in bucket:
                        if it[4] not in seen_idx:
                            seen_idx.add(it[4])
                            diverse_recs.append(it[5])
                cand_recipes[t_key] = diverse_recs

        # Stage F: Multi-route ML Beam + Acyclic Ordering Beam BEFORE Stage C1/C2 hypergraph MILP
        _rt_hold = (
            min(1.4, max(0.7, mode_span * 0.065))
            if ((not compact_u) and len(targets) >= 6 and max(targets).bit_length() >= 26 and len(cur_defs) >= 50)
            else 0.0
        )
        _sf_stage_res = tail_reserve + _rt_hold
        _mr_bud_rem = _dl_stage(2.0 if len(cur_defs) >= 200 else (1.5 if len(cur_defs) >= 100 else 1.0), reserve_s=_sf_stage_res)
        if len(targets) >= 3 and _mr_bud_rem >= 0.25:
            _mr_orders = ([cur_topo_targets] if cur_topo_targets else []) + (
                beam_orders_by_u.get(best_univ) or [
                    targets,
                    sorted(targets, key=lambda t: (t.bit_length(), t)),
                ]
            )
            _mr_defs = _ml_multi_route_beam_search(
                targets,
                seeds_set,
                de,
                cand_recipes,
                smooth_map,
                cur_defs,
                orderings=_mr_orders,
                beam_width=10,
                branch_k=3,
                time_budget=_mr_bud_rem,
                puzzle_aff=puzzle_aff,
            )
            if _mr_defs is not None and _accept_lns_dag(_mr_defs):
                cur_defs = _mr_defs
                _cur_compiled_cache[0] = None

        _n_cur = len(cur_defs)
        _sf_budget = _dl_stage(0.9 if puzzle_aff < 0.15 else (1.4 if _n_cur >= 200 else (1.1 if _n_cur >= 100 else 0.7)), reserve_s=_sf_stage_res)
        if len(targets) >= 4 and _sf_budget >= 0.25:
            _sf_beam_w = 10 if _n_cur >= 150 else 8
            _sf_defs = _ordering_beam_synthesis(
                targets,
                seeds_set,
                de,
                cand_recipes,
                smooth_map,
                beam_width=_sf_beam_w,
                time_budget=_sf_budget,
                initial_ub=len(cur_defs),
                puzzle_aff=puzzle_aff,
            )
            if _sf_defs is not None and _accept_lns_dag(_sf_defs):
                cur_defs = _sf_defs
                _cur_compiled_cache[0] = None

        # Private-Glue Cross-Cone Hub Refactorizer (runs before VTree/RangeTree/C1 in both modes)
        _pg_bud = _dl_stage(0.45 if len(cur_defs) >= 120 else 0.25, reserve_s=tail_reserve)
        if len(targets) >= 4 and len(cur_defs) >= 40 and _pg_bud >= 0.12:
            _pg_defs = _compress_private_glue_hubs(
                cur_defs, targets, seeds_set, de, cand_recipes,
                accept_fn=_accept_lns_dag, time_budget=_pg_bud,
            )
            if _pg_defs is not cur_defs and len(_pg_defs) < len(cur_defs):
                cur_defs = _pg_defs
                _cur_compiled_cache[0] = None

        # Range-Pruned Multi-Target Value-Decision Tree + Cluster VTree BEFORE MILP
        if not compact_u and 4 <= len(targets) <= 36 and len(cur_defs) <= 440 and _dl_stage(1.0, reserve_s=tail_reserve) >= 0.45:
            for _cr in find_cluster_vtree_recipes(
                puzzle, cur_defs, targets, de, seeds_set, max_clusters=(3 if len(targets) >= 20 else 2), beam_w=96
            ):
                for _tk in targets:
                    if _tk in _cr:
                        cand_recipes.setdefault(_tk, []).append(_cr)
        pre_rt_defs = dict(cur_defs)
        _rt_budget = _dl_stage(1.8 if len(cur_defs) >= 200 else 1.2, reserve_s=tail_reserve)
        if (not compact_u) and len(targets) >= 6 and max(targets).bit_length() >= 26 and len(cur_defs) >= 50 and _rt_budget >= 0.30:
            _rt_defs = macro_range_decision_tree(
                puzzle, targets, seeds_set, de, cur_defs, cand_recipes,
                _synthesize_best_marginal,
                puzzle_aff=puzzle_aff, time_budget=_rt_budget, beam_width=5,
            )
            if _rt_defs is not None and _accept_lns_dag(_rt_defs):
                cur_defs = _rt_defs
                _cur_compiled_cache[0] = None

        pre_eg_defs = dict(cur_defs)
        # Stage D: Rust egglog multi-hop e-graph saturation + algebraic fold pass
        _eg_bud_s = _dl_stage((0.45 if compact_u else 0.70), reserve_s=tail_reserve)
        if len(cur_defs) >= 8 and _eg_bud_s >= 0.20:
            _eg_defs = _egraph_rewrite_pass(
                puzzle, cur_defs, targets, seeds_set,
                max_sweeps=(1 if compact_u else 2),
                time_budget=_eg_bud_s,
            )
            if len(_eg_defs) < len(cur_defs) and _accept_lns_dag(_eg_defs):
                cur_defs = _eg_defs
                _cur_compiled_cache[0] = None

        pre_c1_defs = dict(cur_defs)
        # Stage C1: Exact 2..10-target hub-neighborhood MILP re-optimization
        n_defs_now = len(cur_defs)
        c1_raw = (3.5 if compact_u else 5.5) if n_defs_now >= 250 else ((2.5 if compact_u else 4.0) if n_defs_now >= 150 else (1.5 if n_defs_now >= 60 else 1.0))
        if t_deadline is not None:
            c1_raw = min(c1_raw, 2.4 if compact_u else 3.0)
        c1_budget = _dl_stage(c1_raw, reserve_s=tail_reserve)
        c1_clusters = (6 if compact_u else 12) if n_defs_now >= 250 else ((6 if compact_u else 10) if n_defs_now >= 150 else (4 if compact_u else 6))
        if len(targets) >= 3 and n_defs_now >= 24 and c1_budget >= 0.30:
            cur_defs = _window_hypergraph_lns(
                targets,
                seeds_set,
                cur_defs,
                cand_recipes,
                de,
                smooth_map,
                time_budget=c1_budget,
                max_clusters=c1_clusters,
            )

        # Value-Set Walk (R1/R2/R3/OpenMP SA-Triwalk) full-DAG shortcut compression before compilation
        pre_sw_defs = None
        sw_raw_u = 0.75 if compact_u else min(2.0, max(1.1, float(de.profile.get("setwalk_time", 1.2))))
        sw_bud_u = _dl_stage(sw_raw_u, reserve_s=tail_reserve * 0.75)
        if len(cur_defs) >= 16 and sw_bud_u >= 0.20:
            try:
                from src.setwalk_engine import setwalk_optimize_defs
                sw_cand = setwalk_optimize_defs(
                    puzzle, cur_defs, time_budget=sw_bud_u,
                    enable_pass3=(len(cur_defs) <= 420), n_threads=sa_threads,
                )
                if len(sw_cand) < len(cur_defs):
                    pre_sw_defs = cur_defs
                    cur_defs = sw_cand
            except Exception as exc_sw:
                diag_warn("dag_setwalk", f"{puzzle.id} setwalk_optimize_defs failed", exc_sw)

        win_univ = best_univ
        n_trials = int(de.profile.get("compiler_trials", 64))
        so_budget = float(de.profile.get("superopt_time", 1.5)) if _superopt_s is None else _superopt_s

        # Stage C2: Run Dual/LP-Support Guided Directed Steiner Hypergraph ColGen BEFORE full compile_dag
        c2_base_edges = int(de.profile.get("milp_max_edges", 3500))
        c2_base_time = float(de.profile.get("milp_time", 2.0))
        c2_edges = max(c2_base_edges, 5000 if len(cur_defs) >= 200 else (4000 if len(cur_defs) >= 120 else 2400))
        c2_time = max(c2_base_time, 3.8 if len(cur_defs) >= 200 else (2.8 if len(cur_defs) >= 120 else 1.5))
        if compact_u or (t_deadline is not None and mode_span <= 14.0):
            c2_time = min(c2_time, 1.8)
        pre_c2_defs = None
        _post_c2_reserve = min(3.6, tail_reserve * 0.65) if t_deadline is not None else 0.0
        c2_run_bud = _dl_stage(c2_time, reserve_s=_post_c2_reserve)
        if c2_run_bud >= 0.40 and not _past_dl(2.2):
            milp_defs = _hypergraph_colgen(
                targets,
                seeds_set,
                cur_defs,
                cand_recipes,
                de,
                smooth_map,
                max_edges=c2_edges,
                time_limit=c2_run_bud,
                cpsat_workers=max(1, int(sa_threads)),
            )
            if milp_defs is not None and milp_defs != cur_defs and len(milp_defs) < len(cur_defs) and _accept_lns_dag(milp_defs):
                pre_c2_defs = cur_defs
                cur_defs = milp_defs

        div_traces: list[dict[int, tuple[str, int, int]]] = []
        if out_variants is not None:
            div_bud = _dl_stage(0.95, reserve_s=(2.2 if t_deadline is not None else 0.0)) if t_deadline is not None else 1.25
            if div_bud < 0.25 and t_deadline is not None:
                div_bud = _dl_rem(0.75, 0.25)
            if div_bud >= 0.15:
                div_traces = _generate_diverse_trace_portfolio(
                    puzzle, targets, seeds_set, de, cur_defs, cand_recipes,
                    smooth_map, cur_topo_targets, n_traces=36, time_budget=div_bud,
                    sa_threads=sa_threads,
                )
                for dt_cand in div_traces:
                    if len(dt_cand) < len(cur_defs) and _accept_lns_dag(dt_cand):
                        cur_defs = dt_cand

        _e_tail_res = min(1.6, tail_reserve * 0.26) if (t_deadline is not None and so_budget > 0.0 and len(cur_defs) >= 80) else (0.5 if t_deadline is not None else 0.0)
        if t_deadline is not None:
            _comp_target_b = 4.5 if len(cur_defs) >= 200 else 3.6
            _comp_min_b = 2.6 if (len(cur_defs) >= 200 and mode_span >= 12.0) else 1.6
            _comp_bud0 = _dl_stage(_comp_target_b, reserve_s=_e_tail_res)
            if len(cur_defs) >= 80 and mode_span >= 8.0 and _comp_bud0 < _comp_min_b:
                _comp_bud0 = max(_comp_min_b, _dl_rem(_comp_target_b, _comp_min_b))
            elif _comp_bud0 < 0.45:
                _comp_bud0 = _dl_rem(1.8, 0.35)
        else:
            _comp_bud0 = None
        eff_n_trials = n_trials if (_comp_bud0 is None or _comp_bud0 >= 1.2) else min(24, n_trials)
        best_prog = remove_dead_ops(puzzle, compile_dag(puzzle, cur_defs, n_trials=eff_n_trials, max_time_s=_comp_bud0, n_threads=sa_threads))
        if len(best_prog) > len(cur_defs) and _dl_stage(0.5, reserve_s=_e_tail_res) >= 0.35:
            tested_dags = [cur_defs]
            alt_checks = 0
            for alt_d, alt_u in (
                (pre_c2_defs, best_univ),
                (pre_sw_defs, best_univ),
                (pre_c1_defs, best_univ),
                (pre_eg_defs, best_univ),
                (pre_rt_defs, best_univ),
                (pre_block_defs, best_univ),
                (pre_pair_defs, best_univ),
                (pre_single_defs, best_univ),
                (low_press_defs, low_press_univ),
                (alt_init_defs, alt_init_univ),
                *[(cd, best_univ) for cd in collected_ord_by_u.get(best_univ, [])[:4]],
            ):
                if alt_checks >= (2 if t_deadline is not None else 4) or _dl_stage(0.35, reserve_s=_e_tail_res) < 0.25:
                    break
                if alt_d is None or len(alt_d) >= len(best_prog):
                    continue
                if any(alt_d == td for td in tested_dags):
                    continue
                tested_dags.append(alt_d)
                alt_checks += 1
                try:
                    alt_fast = remove_dead_ops(puzzle, compile_dag(puzzle, alt_d, n_trials=16, max_time_s=0.30, n_threads=sa_threads))
                    _alt_full_b = _dl_stage(1.2, reserve_s=_e_tail_res) if t_deadline is not None else None
                    alt_prog = (
                        remove_dead_ops(puzzle, compile_dag(puzzle, alt_d, n_trials=eff_n_trials, max_time_s=_alt_full_b, n_threads=sa_threads))
                        if (len(alt_fast) <= len(best_prog) + 2 and (_alt_full_b is None or _alt_full_b >= 0.45))
                        else alt_fast
                    )
                    if verify_program(puzzle, alt_prog).valid:
                        if out_progs is not None and len(alt_prog) <= len(best_prog) + 16:
                            out_progs.append(alt_prog)
                        if len(alt_prog) < len(best_prog):
                            best_prog = alt_prog
                            cur_defs = alt_d
                            if alt_u is not None:
                                win_univ = alt_u
                except Exception as exc_alt:
                    diag_warn("dag_alt_compile", f"{puzzle.id} alt compile failed", exc_alt)

        def _spilled_relief(prog_in: list[Instruction], defs_in: dict[int, tuple[str, int, int]], *, max_rel_s: float = 2.0) -> tuple[list[Instruction], dict[int, tuple[str, int, int]]]:
            if len(prog_in) < len(defs_in) + 2 or len(targets) < 4:
                return prog_in, defs_in
            from src.dag_compiler import _compute_ershov
            er_map = _compute_ershov(set(defs_in.keys()), seeds_set, defs_in)
            # Find actual values computed >1 times (eviction/remat sites) in prog_in
            regs_s: list[Optional[int]] = [None] * puzzle.registers
            for si_s, sv_s in enumerate(puzzle.seeds):
                regs_s[si_s] = sv_s
            seen_s: set[int] = set(puzzle.seeds)
            remat_vals: set[int] = set()
            for ins_s in prog_in:
                va_s, vb_s = regs_s[ins_s.src1], regs_s[ins_s.src2]
                rv_s = apply_op(ins_s.op, va_s, vb_s, de.vl) if (va_s is not None and vb_s is not None) else None
                if rv_s is not None:
                    if rv_s in seen_s:
                        remat_vals.add(rv_s)
                    seen_s.add(rv_s)
                    regs_s[ins_s.dst] = rv_s
            sp_cnt_t: dict[int, int] = {}
            for t_s in targets:
                stk_s = [t_s]
                vis_s = set(seeds_set)
                cnt_s = 0
                while stk_s:
                    u_s = stk_s.pop()
                    if u_s in vis_s or u_s not in defs_in:
                        continue
                    vis_s.add(u_s)
                    if u_s in remat_vals:
                        cnt_s += 1
                    _, pa_s, pb_s = defs_in[u_s]
                    stk_s.append(pa_s)
                    stk_s.append(pb_s)
                sp_cnt_t[t_s] = cnt_s
            spill_tgts = sorted(
                targets,
                key=lambda x: (-sp_cnt_t.get(x, 0), -er_map.get(x, 0), -x.bit_length()),
            )[:5]
            t_rel = time.monotonic()
            rel_lim = min(float(max_rel_s), _dl_rem(float(max_rel_s), 0.15)) if t_deadline is not None else float(max_rel_s)
            out_p, out_d = prog_in, defs_in
            seen_rel_dags: set[tuple[int, ...]] = {tuple(sorted(out_d.keys()))}
            for rt in spill_tgts:
                if (time.monotonic() - t_rel) > rel_lim or len(out_p) <= len(out_d) or _past_dl(0.15):
                    break
                keep_other = prune_dag(out_d, [x for x in targets if x != rt])
                if rt in keep_other or rt in seeds_set:
                    continue
                keep_keys = set(keep_other.keys())
                ranked_rcands = sorted(
                    cand_recipes.get(rt, []),
                    key=lambda rc: (len(rc), -len(rc.keys() & keep_keys)),
                )[:4]
                for rcand in ranked_rcands:
                    if (time.monotonic() - t_rel) > rel_lim or len(out_p) <= len(out_d) or _past_dl(0.15):
                        break
                    c_defs = dict(keep_other)
                    c_defs.update(rcand)
                    ok_c = all((v in seeds_set or v in c_defs) for _, (__, va, vb) in c_defs.items() for v in (va, vb))
                    if not ok_c or rt not in c_defs:
                        continue
                    c_pruned = prune_dag(c_defs)
                    if len(c_pruned) >= len(out_p):
                        continue
                    ckey = tuple(sorted(c_pruned.keys()))
                    if ckey in seen_rel_dags:
                        continue
                    seen_rel_dags.add(ckey)
                    try:
                        c_prog = remove_dead_ops(puzzle, compile_dag(puzzle, c_pruned, n_trials=6, max_time_s=0.18, n_threads=sa_threads))
                        if len(c_prog) < len(out_p) and verify_program(puzzle, c_prog).valid:
                            if not _past_dl(0.35):
                                c_prog2 = remove_dead_ops(puzzle, compile_dag(puzzle, c_pruned, n_trials=24, max_time_s=0.30, n_threads=sa_threads))
                                if len(c_prog2) < len(c_prog) and verify_program(puzzle, c_prog2).valid:
                                    c_prog = c_prog2
                            out_p = c_prog
                            out_d = c_pruned
                    except Exception as exc_rel1:
                        diag_warn("dag_relief_cand", f"{puzzle.id} compile failed", exc_rel1)
                # Also try fresh re-synthesis avoiding spilled/remat hubs if still remat-heavy
                if sp_cnt_t.get(rt, 0) > 0 and (time.monotonic() - t_rel) < rel_lim * 0.85 and len(out_p) > len(out_d):
                    fresh_sorted = sorted((set(keep_other.keys()) | seeds_set) - remat_vals)
                    fresh_add = _synthesize_best_marginal(
                        rt, keep_other, fresh_sorted, de, depth=2, extra_cands=smooth_map.get(rt), lns_fast=True
                    )
                    if fresh_add is not None and (time.monotonic() - t_rel) < rel_lim:
                        f_defs = dict(keep_other)
                        f_defs.update(fresh_add)
                        f_pruned = prune_dag(f_defs)
                        fkey = tuple(sorted(f_pruned.keys()))
                        if len(f_pruned) < len(out_p) and fkey not in seen_rel_dags:
                            seen_rel_dags.add(fkey)
                            try:
                                f_prog = remove_dead_ops(puzzle, compile_dag(puzzle, f_pruned, n_trials=12, max_time_s=0.25, n_threads=sa_threads))
                                if len(f_prog) < len(out_p) and verify_program(puzzle, f_prog).valid:
                                    out_p = f_prog
                                    out_d = f_pruned
                            except Exception as exc_rel2:
                                diag_warn("dag_relief_fresh", f"{puzzle.id} compile failed", exc_rel2)
            return out_p, out_d

        _rel_b0 = _dl_stage(1.0, reserve_s=_e_tail_res)
        if _rel_b0 >= 0.35:
            best_prog, cur_defs = _spilled_relief(best_prog, cur_defs, max_rel_s=_rel_b0)

        _so_bud_rem = _dl_stage(max(so_budget, 5.0 if len(best_prog) >= 250 else (3.5 if len(best_prog) >= 180 else 2.0)), reserve_s=(0.95 if out_progs is not None else 0.0)) if t_deadline is not None else max(so_budget, 5.0 if len(best_prog) >= 250 else (3.5 if len(best_prog) >= 180 else 2.0))
        if so_budget > 0.0 and len(best_prog) >= 80 and _so_bud_rem >= 0.35:
            # Stage E: Adaptive superopt – scale window count and time with puzzle hardness
            prog_len = len(best_prog)
            is_big = prog_len >= 250
            is_heavy = prog_len >= 180
            so_max_windows = 128 if is_big else (80 if is_heavy else 36)
            if compact_u:
                so_max_windows = min(48, so_max_windows)
                _so_bud_rem = min(_so_bud_rem, 2.2)
            try:
                so_prog = _superopt_windows(
                    puzzle,
                    best_prog,
                    de,
                    time_budget=_so_bud_rem,
                    use_univ=win_univ,
                    max_windows=so_max_windows,
                )
                if len(so_prog) < len(best_prog) and verify_program(puzzle, so_prog).valid:
                    best_prog = so_prog
            except Exception as exc_so:
                diag_warn("dag_superopt", f"{puzzle.id} superopt failed", exc_so)

        # Stage E: Second spilled-relief pass after superopt to fix any new remat hotspots
        if len(best_prog) > len(cur_defs) + 1 and len(targets) >= 4 and not _past_dl(0.65):
            best_prog, cur_defs = _spilled_relief(best_prog, cur_defs, max_rel_s=_dl_rem(0.7, 0.15))

        # Late monotone spill-elimination compiler polish when remat persists
        if len(best_prog) > len(cur_defs) and not _past_dl(0.65):
            try:
                _hi_bud = _dl_rem(1.6, 0.25) if t_deadline is not None else None
                hi_prog = remove_dead_ops(puzzle, compile_dag(puzzle, cur_defs, n_trials=max(128, n_trials * 2), max_time_s=_hi_bud, n_threads=sa_threads))
                if len(hi_prog) < len(best_prog) and verify_program(puzzle, hi_prog).valid:
                    best_prog = hi_prog
                if len(best_prog) > len(cur_defs) and not _past_dl(0.35):
                    n_sub = _extract_needed_subgraph(puzzle, cur_defs)
                    h_sub = _compute_heights(n_sub, seeds_set, cur_defs)
                    e_sub = _compute_ershov(n_sub, seeds_set, cur_defs)
                    for pf_opt in (True, False):
                        if _past_dl(0.20):
                            break
                        for b_sched in _schedule_min_live_beam(
                            n_sub, cur_defs, h_sub, e_sub, seeds_set, puzzle.registers,
                            beam_w=32, pressure_first=pf_opt,
                        )[:3]:
                            if _past_dl(0.15):
                                break
                            bp_try = remove_dead_ops(
                                puzzle, _allocate_schedule(puzzle, b_sched, cur_defs, soft_remat=True)
                            )
                            if len(bp_try) < len(best_prog) and verify_program(puzzle, bp_try).valid:
                                best_prog = bp_try
            except Exception as exc_pol:
                diag_warn("dag_late_polish", f"{puzzle.id} spill polish failed", exc_pol)

        if out_variants is not None:
            raw_v = [
                cur_defs, pre_c2_defs, pre_sw_defs, pre_c1_defs, pre_eg_defs, pre_rt_defs,
                pre_block_defs, pre_pair_defs, pre_single_defs, low_press_defs, alt_init_defs,
                *collected_ord_by_u.get(best_univ, []),
                *div_traces,
            ]
            max_v_len = len(cur_defs) + 32
            for d_c in raw_v:
                if (
                    d_c
                    and len(d_c) <= max_v_len
                    and all(t in d_c or t in seeds_set for t in targets)
                    and not any(d_c == ev for ev in out_variants)
                ):
                    out_variants.append(dict(d_c))
                    if len(out_variants) >= 48:
                        break
        if out_progs is not None and verify_program(puzzle, best_prog).valid:
            out_progs.append(best_prog)
            # Ensure Stage 3 recombiner receives genuine compiled topological diversity from runner-up variants
            if out_variants and not _past_dl(0.05):
                compiled_sigs = {tuple((ins.op, ins.src1, ins.src2, ins.dst) for ins in p_e) for p_e in out_progs}
                added_div = 0
                max_div_p = 6 if len(out_variants) >= 12 else 4
                for d_alt in out_variants:
                    if added_div >= max_div_p or _past_dl(0.05):
                        break
                    if d_alt == cur_defs or len(d_alt) > len(cur_defs) + 16:
                        continue
                    try:
                        _div_b = _dl_rem(0.28, 0.10) if t_deadline is not None else 0.30
                        p_alt = remove_dead_ops(puzzle, compile_dag(puzzle, d_alt, n_trials=12, max_time_s=_div_b, n_threads=sa_threads))
                        sig_a = tuple((ins.op, ins.src1, ins.src2, ins.dst) for ins in p_alt)
                        if sig_a not in compiled_sigs and len(p_alt) <= len(best_prog) + 16 and verify_program(puzzle, p_alt).valid:
                            compiled_sigs.add(sig_a)
                            out_progs.append(p_alt)
                            added_div += 1
                            if len(p_alt) < len(best_prog):
                                best_prog = p_alt
                    except Exception:
                        pass

        return best_prog if verify_program(puzzle, best_prog).valid else None


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def _build_gpu_seed_recipes(
    targets: list[int],
    seeds_set: set[int],
    vl: int,
    gpu_pre_edges: Optional[list[tuple[str, int, int, int]]],
) -> Optional[dict[int, list[dict[int, tuple[str, int, int]]]]]:
    """Extract multiple valid acyclic per-target seed recipes from upstream GPU edges in O(|E|) bounded time."""
    if not gpu_pre_edges:
        return None
    valid_edges: list[tuple[str, int, int, int]] = []
    seen_e: set[tuple[str, int, int, int]] = set()
    by_in: dict[int, list[tuple[str, int, int, int]]] = defaultdict(list)
    for op, a, b, rv in gpu_pre_edges:
        if rv not in seeds_set and 0 < a <= vl and 0 < b <= vl and 0 < rv <= vl:
            e = (op, a, b, rv)
            if e not in seen_e and apply_op(op, a, b, vl) == rv:
                seen_e.add(e)
                valid_edges.append(e)
                by_in[a].append(e)
                if b != a:
                    by_in[b].append(e)
    if not valid_edges:
        return None

    # Forward BFS reachability & minimum topological depth from seeds_set (prunes cycles & unreachable subgraphs cleanly)
    depth_s: dict[int, int] = {s: 0 for s in seeds_set}
    q_nodes: list[int] = list(seeds_set)
    in_q: set[int] = set(seeds_set)
    qi_idx = 0
    while qi_idx < len(q_nodes):
        u = q_nodes[qi_idx]
        qi_idx += 1
        in_q.discard(u)
        du = depth_s[u]
        if du >= 22:
            continue
        for _, ea, eb, erv in by_in.get(u, ()):
            da = depth_s.get(ea)
            if da is None:
                continue
            db = depth_s.get(eb)
            if db is None:
                continue
            nd = (da if da >= db else db) + 1
            if nd <= 22 and nd < depth_s.get(erv, 99):
                depth_s[erv] = nd
                if erv not in in_q:
                    in_q.add(erv)
                    q_nodes.append(erv)

    rev_edges: dict[int, list[tuple[str, int, int]]] = {}
    for op, a, b, rv in valid_edges:
        if rv in depth_s and a in depth_s and b in depth_s:
            lst = rev_edges.setdefault(rv, [])
            cand = (op, a, b)
            if len(lst) < 12:
                lst.append(cand)
    if not rev_edges:
        return None

    for rv, lst in rev_edges.items():
        dr = depth_s[rv]
        lst.sort(key=lambda e: (0 if (depth_s[e[1]] < dr and depth_s[e[2]] < dr) else 1, max(depth_s[e[1]], depth_s[e[2]]), depth_s[e[1]] + depth_s[e[2]]))

    def _trace_recipe(root_val: int, root_def: tuple[str, int, int]) -> Optional[dict[int, tuple[str, int, int]]]:
        sub: dict[int, tuple[str, int, int]] = {}
        visiting: set[int] = set()
        dead: set[tuple[int, int]] = set()
        calls = [0]

        def _fill(u: int, rem_cap: int, forced: Optional[tuple[str, int, int]] = None) -> bool:
            if u in seeds_set or u in sub:
                return True
            if rem_cap <= 0 or u in visiting or u not in rev_edges or len(sub) >= 22:
                return False
            if forced is None and (u, rem_cap) in dead:
                return False
            calls[0] += 1
            if calls[0] > 1536:
                return False
            du = depth_s[u]
            cands = [forced] if forced is not None else rev_edges[u]
            visiting.add(u)
            for op_u, ua, ub in cands:
                if calls[0] > 1536:
                    break
                if forced is None and max(depth_s[ua], depth_s[ub]) >= du:
                    continue
                if depth_s[ua] > rem_cap - 1 or depth_s[ub] > rem_cap - 1:
                    continue
                added_before = list(sub.keys())
                if _fill(ua, rem_cap - 1) and _fill(ub, rem_cap - 1) and len(sub) < 22:
                    sub[u] = (op_u, ua, ub)
                    visiting.remove(u)
                    return True
                for k_rm in list(sub.keys()):
                    if k_rm not in added_before:
                        del sub[k_rm]
            visiting.remove(u)
            if forced is None:
                dead.add((u, rem_cap))
            return False

        if not _fill(root_val, 22, root_def) or root_val not in sub:
            return None
        ok_s = all((va in seeds_set or va in sub) and (vb in seeds_set or vb in sub) for _, (_, va, vb) in sub.items())
        if ok_s and len(sub) <= 22 and _can_merge_acyclic({}, sub, seeds_set):
            return sub
        return None

    out: dict[int, list[dict[int, tuple[str, int, int]]]] = {}
    for t in targets:
        if t not in rev_edges:
            continue
        recs_t: list[dict[int, tuple[str, int, int]]] = []
        seen_sigs: set[tuple[tuple[int, str, int, int], ...]] = set()
        for root_def in rev_edges[t][:6]:
            sub = _trace_recipe(t, root_def)
            if sub is not None:
                sig = tuple(sorted((k, v[0], v[1], v[2]) for k, v in sub.items()))
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    recs_t.append(sub)
                    if len(recs_t) >= 3:
                        break
        if recs_t:
            out[t] = recs_t
    return out or None


def solve(
    puzzle: Puzzle,
    *,
    force_python: bool = False,
    ram_gb: str | float = "auto",
    _diag_out: Optional[dict] = None,
    _superopt_s: Optional[float] = None,
    gpu_pre_edges: Optional[list[tuple[str, int, int, int]]] = None,
    sa_threads: int = 1,
    skip_internal_gpu: bool = False,
    max_time_s: Optional[float] = None,
    warm_init_prog: Optional[list[Instruction]] = None,
) -> list[Instruction]:
    """
    Solve `puzzle` using the 6-engine shared-DAG synthesizer, Rip-and-Reroute +
    Pair-Rip LNS, bounded HiGHS MILP polish, Min-Cut/Sethi-Ullman compiler,
    and dead-op cleanup.
    """
    if puzzle.value_limit < 40:
        from src.solvers import tiny_bfs
        return tiny_bfs.solve(puzzle)

    from src.verifier import verify_program

    seeds_set = set(puzzle.seeds)
    targets = sorted(set(puzzle.targets) - seeds_set)
    if not targets:
        return []

    t_enter = time.monotonic()

    with DictEngine(puzzle, force_python=force_python, ram_gb=ram_gb) as de:
        has_univ = de.univ_ctx is not None
        de.set_allow_univ(False)
        de_dt = time.monotonic() - t_enter
        if max_time_s is not None:
            # Exclude up to 5s of high-RAM D_local+P2 allocation overhead on real multi-second solves
            # while keeping short deadline tests (< 6s) strictly bounded end-to-end.
            pad_s = min(5.0, de_dt * 0.85) if float(max_time_s) >= 6.0 else 0.0
            t_solve_dl = t_enter + float(max_time_s) + pad_s
            rem_synth = max(1.0, t_solve_dl - time.monotonic())
            if has_univ:
                mode0_share = (
                    0.80 if (max_time_s is not None and float(max_time_s) >= 60.0 and (len(targets) >= 18 or de.vl >= (1 << 48)))
                    else (0.86 if (len(targets) >= 18 or de.vl >= (1 << 48)) else 0.72)
                )
            else:
                mode0_share = 0.78 if (len(targets) >= 18 or de.vl >= (1 << 48)) else 0.70
            t_dl_mode0 = (time.monotonic() + max(1.8, rem_synth * mode0_share)) if rem_synth > 3.5 else t_solve_dl
        else:
            t_solve_dl = None
            t_dl_mode0 = None
        latent_roots = _discover_latent_roots(targets, de.vl)
        bidir_hubs = de.discover_bidir_hubs(targets, K=6)
        shared_muls = de.discover_shared_muls(targets, K=8)
        steiner_bridges = de.discover_steiner_bridges(targets, max_diff=65536, K=24)
        puzzle_aff = compute_puzzle_affinity(targets)
        snap_gpu0 = list(gpu_pre_edges) if gpu_pre_edges else []
        seen_gpu_n = len(snap_gpu0)
        gpu_seed_recipes = _build_gpu_seed_recipes(targets, seeds_set, de.vl, snap_gpu0)

        ext_warm_defs: Optional[dict[int, tuple[str, int, int]]] = None
        if warm_init_prog is not None:
            try:
                from src.sa_engine import extract_program_defs
                ext_warm_defs = extract_program_defs(puzzle, warm_init_prog) or None
            except Exception:
                ext_warm_defs = None
        ext_warm_compact = bool(ext_warm_defs is not None and max_time_s is not None and float(max_time_s) < 6.0)

        u_false_variants: list[dict[int, tuple[str, int, int]]] = []
        u_false_progs: list[list[Instruction]] = []
        best_prog = _solve_u_mode(
            puzzle, de, allow_u=False, compact_u=ext_warm_compact,
            targets=targets, seeds_set=seeds_set,
            latent_roots=latent_roots, bidir_hubs=bidir_hubs,
            shared_muls=shared_muls,
            steiner_bridges=steiner_bridges, puzzle_aff=puzzle_aff,
            _superopt_s=_superopt_s,
            gpu_seed_recipes=gpu_seed_recipes,
            live_gpu_edges=gpu_pre_edges,
            initial_gpu_edge_count=seen_gpu_n,
            out_variants=u_false_variants,
            out_progs=u_false_progs,
            sa_threads=sa_threads,
            skip_internal_gpu=skip_internal_gpu,
            t_deadline=(t_dl_mode0 if has_univ else t_solve_dl),
            warm_init_defs=ext_warm_defs,
        )
        win_univ = False

        first_prog = best_prog
        u_prog = None
        u_true_variants: list[dict[int, tuple[str, int, int]]] = []
        u_true_progs: list[list[Instruction]] = []
        if has_univ and (t_solve_dl is None or time.monotonic() + (2.0 if (max_time_s is not None and float(max_time_s) >= 8.0) else 0.9) < t_solve_dl) and (
            best_prog is None
            or (len(best_prog) / max(1, len(targets))) >= 3.75
            or puzzle_aff >= 0.15
            or len(steiner_bridges) >= 2
            or (puzzle.seeds and max(puzzle.seeds) <= 50 and len(best_prog) >= 32)
        ):
            use_compact_u = (
                best_prog is not None
                and _superopt_s is None
                and (t_solve_dl is not None and (t_solve_dl - time.monotonic()) < 9.5)
            )
            snap_gpu1 = list(gpu_pre_edges) if gpu_pre_edges else []
            if len(snap_gpu1) > seen_gpu_n:
                seen_gpu_n = len(snap_gpu1)
                fresh_recs = _build_gpu_seed_recipes(targets, seeds_set, de.vl, snap_gpu1)
                if fresh_recs:
                    gpu_seed_recipes = fresh_recs
            u_seed_recipes = dict(gpu_seed_recipes) if gpu_seed_recipes else {}
            fp_defs: Optional[dict[int, tuple[str, int, int]]] = None
            if first_prog is not None:
                from src.sa_engine import extract_program_defs
                fp_defs = extract_program_defs(puzzle, first_prog)
                if fp_defs:
                    for t_fp in targets:
                        if t_fp in fp_defs:
                            sub_fp: dict[int, tuple[str, int, int]] = {}
                            stk_fp = [t_fp]
                            while stk_fp and len(sub_fp) <= 18:
                                u_f = stk_fp.pop()
                                if u_f in seeds_set or u_f in sub_fp or u_f not in fp_defs:
                                    continue
                                e_f = fp_defs[u_f]
                                sub_fp[u_f] = e_f
                                stk_fp.append(e_f[1])
                                stk_fp.append(e_f[2])
                            if not stk_fp and t_fp in sub_fp:
                                u_seed_recipes.setdefault(t_fp, []).append(sub_fp)
            merge_reserve = 1.6 if (t_solve_dl is not None and max_time_s is not None and float(max_time_s) >= 8.0 and len(targets) >= 3) else 0.0
            u_prog = _solve_u_mode(
                puzzle, de, allow_u=True, compact_u=use_compact_u,
                targets=targets, seeds_set=seeds_set,
                latent_roots=latent_roots, bidir_hubs=bidir_hubs,
                shared_muls=shared_muls,
                steiner_bridges=steiner_bridges, puzzle_aff=puzzle_aff,
                _superopt_s=_superopt_s,
                gpu_seed_recipes=u_seed_recipes or None,
                live_gpu_edges=gpu_pre_edges,
                initial_gpu_edge_count=seen_gpu_n,
                out_variants=u_true_variants,
                out_progs=u_true_progs,
                sa_threads=sa_threads,
                skip_internal_gpu=skip_internal_gpu,
                t_deadline=((t_solve_dl - merge_reserve) if (t_solve_dl is not None and (t_solve_dl - time.monotonic()) > merge_reserve + 2.5) else t_solve_dl),
                warm_init_defs=fp_defs,
            )
            if u_prog is not None and (best_prog is None or len(u_prog) < len(best_prog)):
                best_prog = u_prog
                win_univ = True
            if (
                len(targets) >= 3
                and u_false_progs
                and u_true_progs
                and best_prog is not None
                and (t_solve_dl is None or (t_solve_dl - time.monotonic()) >= 0.60)
            ):
                try:
                    from src.recombiner import recombine_variants
                    rec_m_bud = 1.5 if t_solve_dl is None else min(1.8, max(0.55, (t_solve_dl - time.monotonic()) * 0.85))
                    pool_m = sorted(
                        [p for p in (u_false_progs + u_true_progs) if p and verify_program(puzzle, p).valid],
                        key=len,
                    )[:12]
                    defs_m = sorted((u_false_variants + u_true_variants), key=len)[:12]
                    merged_u = recombine_variants(
                        puzzle, pool_m, extra_defs=defs_m or None,
                        extra_recipes=(list(gpu_pre_edges) if gpu_pre_edges else None),
                        cpsat_workers=max(1, int(sa_threads)), time_limit=rec_m_bud, compile_trials=96,
                    )
                    if merged_u is not None and len(merged_u) < len(best_prog) and verify_program(puzzle, merged_u).valid:
                        best_prog = merged_u
                        # Check whether winning merged DAG uses values exclusively from Universal U
                        de.set_allow_univ(False)
                        from src.sa_engine import extract_program_defs
                        m_defs_chk = extract_program_defs(puzzle, merged_u) or {}
                        fp_defs_chk = (extract_program_defs(puzzle, first_prog) or {}) if first_prog is not None else {}
                        if any((not de.has(k)) and (k not in fp_defs_chk) for k in m_defs_chk):
                            win_univ = True
                except Exception as exc_um:
                    diag_warn("dag_u_merge", f"{puzzle.id} U/local recombine failed", exc_um)

        if best_prog is None:
            diag_warn("dag_synth_fallback", f"{puzzle.id} Stage 2 modes exhausted without valid DAG; using binary_shared fallback")
            from src.solvers import binary_shared
            best_prog = binary_shared.solve(puzzle)

        vb_alt_progs: list[list[Instruction]] = []
        # C99 Value-Set Beam Search using already-built D_local + U for compact <= 36-bit puzzles
        if (
            1 <= len(targets) <= 24
            and max(targets) <= (1 << 36)
            and 2 < len(best_prog) <= 84
            and de.ctx is not None
            and (t_solve_dl is None or time.monotonic() + 0.35 < t_solve_dl)
        ):
            try:
                from src.solvers.fast_engine import solve_value_beam
                vb_opts = (win_univ, not win_univ) if has_univ else (win_univ,)
                for u_opt in vb_opts:
                    vb_prog = solve_value_beam(
                        puzzle,
                        beam_w=384,
                        max_steps=len(best_prog) + 1,
                        local_ctx=de.ctx,
                        use_univ=u_opt,
                    )
                    if vb_prog is not None and verify_program(puzzle, vb_prog).valid:
                        vb_alt_progs.append(vb_prog)
                        if len(vb_prog) < len(best_prog):
                            best_prog = vb_prog
            except Exception as exc_vb:
                diag_warn("dag_value_beam", f"{puzzle.id} solve_value_beam failed", exc_vb)

        if _diag_out is not None:
            de.set_allow_univ(win_univ)
            regs_t: list[Optional[int]] = [None] * puzzle.registers
            for idx_s, s_val in enumerate(puzzle.seeds):
                regs_t[idx_s] = s_val
            dvals: set[int] = set()
            for inst in best_prog:
                va = regs_t[inst.src1]
                vb = regs_t[inst.src2]
                rv = apply_op(inst.op, va, vb, puzzle.value_limit) if (va is not None and vb is not None) else None
                if rv is not None:
                    regs_t[inst.dst] = rv
                    if de.has(rv):
                        dvals.add(rv)
            _diag_out["dict_vals"] = dvals
            _diag_out["best_univ"] = win_univ

            uniq_alt_progs: list[list[Instruction]] = []
            seen_prog_keys: set[tuple[tuple[str, int, int, int], ...]] = set()
            for p_cand in (best_prog, first_prog, u_prog, *u_false_progs, *u_true_progs, *vb_alt_progs):
                if p_cand is None:
                    continue
                pk_p = tuple((ins.op, ins.dst, ins.src1, ins.src2) for ins in p_cand)
                if pk_p not in seen_prog_keys:
                    seen_prog_keys.add(pk_p)
                    uniq_alt_progs.append(p_cand)
                    if len(uniq_alt_progs) >= 16:
                        break
            _diag_out["alt_progs"] = uniq_alt_progs

            uniq_alt_defs: list[dict[int, tuple[str, int, int]]] = []
            for d_cand in sorted(u_false_variants + u_true_variants, key=len):
                if not any(d_cand == ed for ed in uniq_alt_defs):
                    uniq_alt_defs.append(d_cand)
                    if len(uniq_alt_defs) >= 64:
                        break
            _diag_out["alt_defs"] = uniq_alt_defs

        if warm_init_prog is not None and verify_program(puzzle, warm_init_prog).valid and (best_prog is None or len(warm_init_prog) < len(best_prog)):
            best_prog = list(warm_init_prog)

        return best_prog


def solve_multiplicative_rational_trunks(
    puzzle: Puzzle,
    *,
    ram_gb: str | float = "auto",
    sa_threads: int = 1,
    time_budget_s: float = 3.5,
    audit: Optional[object] = None,
    extra_recipes: Optional[list[tuple[str, int, int, int]]] = None,
    out_diag: Optional[dict] = None,
) -> Optional[list[Instruction]]:
    """
    Dedicated Rational-Trunk, Pre-Multiplication Compression & Depth-4 Cone Specialist (`MUL-RT`)
    for `multiplicative`, `mixed`, and `shared` puzzles:
      1. Fast local `DictEngine` + multi-target CF / bilinear latent root discovery (`rel_err < 0.5%`).
      2. Pre-multiplied `(k * (p'*t +- d) +- r)` + target-anchored trunk `H = (t_a -+ d_a)/q_a` + LLL mining.
      3. C++17 `Mitm2Context` offset/bridge consolidation + global OR-Tools CP-SAT acyclic cover.
      4. Depth-4 joint cone & cluster LNS (`mitm2_lns_optimize`) + `recombine_variants` + Slack-SA.
    """
    from src.verifier import verify_program
    from src.postpass import remove_dead_ops, postprocess
    from src.solvers import binary_shared
    from src.solvers.algebraic_peel import (
        _emit_def_closure,
        build_seed_constant_bank,
        peel_smooth_and_shifted_targets,
        recursive_preadd_fold,
        strip_seed_divisors_peel,
        synthesize_vals_with_u,
    )
    from src.recombiner import _solve_recombine_cpsat, prune_edges_ancestor_safe, recombine_variants
    from src.sa_engine import extract_program_defs
    from src.mitm2_engine import Mitm2Context, mitm2_lns_optimize

    t0 = time.monotonic()
    vl = int(puzzle.value_limit)
    seeds_set = {s for s in puzzle.seeds if 0 < s <= vl}
    targets = sorted(set(puzzle.targets) - seeds_set)
    if not targets:
        return []
    if vl < 40 or len(targets) < 3:
        return None

    eff_thr = max(1, int(sa_threads))
    de = DictEngine(
        puzzle, ram_gb=ram_gb, max_nodes=800_000, per_bucket=16_000,
    )
    best_prog: Optional[list[Instruction]] = None
    crec: dict[int, list[dict[int, tuple[str, int, int]]]] = defaultdict(list)

    try:
        de.set_allow_univ(de.univ_ctx is not None)
        pool_edges: list[tuple[str, int, int, int]] = []
        edge_freq: Counter[tuple[str, int, int, int]] = Counter()

        def _add_edge_rt(op: str, a: int, b: int, rv: int, w: int = 1) -> None:
            if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
                ed = (op, min(a, b) if op in ("+", "*") else a, max(a, b) if op in ("+", "*") else b, rv)
                pool_edges.append(ed)
                edge_freq[ed] += w

        def _add_ed_dict(dmap: dict[int, tuple[str, int, int]], w: int = 1) -> None:
            for rv, (op, a, b) in dmap.items():
                _add_edge_rt(op, a, b, rv, w=w)

        # Stage 0 (`SEED-DIV-PEEL`): strip S_{<=3}(seeds) exact/shifted divisors lazily (no unused bank flood!)
        c_cost, c_defs, _ = build_seed_constant_bank(seeds_set, vl)
        virt_qs, _, used_divs = strip_seed_divisors_peel(
            targets, seeds_set, vl, c_cost, c_defs, _add_edge_rt, de=de,
        )
        for dv in used_divs:
            _emit_def_closure(dv, c_defs, seeds_set, vl, _add_edge_rt, w=3)
        # Keep pairwise loops focused on targets + top 20 smallest stripped quotients (<0.1s!)
        virt_top = sorted(virt_qs, key=lambda q: (q.bit_length(), q))[:20]
        ext_targets = sorted(set(targets) | set(virt_top))

        latent_roots = _discover_latent_roots(ext_targets, vl)
        if audit is not None and getattr(audit, "latent_hubs", None):
            seen_lr = set(latent_roots)
            for lh in getattr(audit, "latent_hubs", ()):
                if lh not in seen_lr and 16 <= lh <= vl // 2:
                    seen_lr.add(lh)
                    latent_roots.append(lh)

        eff_bud = min(float(time_budget_s), 3.8)
        # Keep early fast-exit under ~0.85s on non-multiplicative 55b+ puzzles (0255/0183)
        p1_dl = t0 + min(0.75 if vl >= (1 << 54) else 1.45, max(0.45, eff_bud * 0.28))
        s_map = _precompute_smooth_bpe(ext_targets, de, deadline=min(p1_dl, t0 + min(0.28 if vl >= (1 << 54) else 0.50, eff_bud * 0.14)))
        joint_hubs, trunk_recs, trunk_ops = _discover_joint_trunks_and_anchors(
            ext_targets, de, latent_roots, deadline=p1_dl,
        )
        for jt, rl in trunk_recs.items():
            crec[jt].extend(rl)
        if time.monotonic() < p1_dl:
            _collect_target_pair_bridges(
                ext_targets, seeds_set, de, {}, crec, max_pairs=64, deadline=p1_dl, max_synth_calls=32,
            )

        # Build fast small-base + trunk Mitm2Context for small perturbation & bridge synthesis
        small_basis = list(seeds_set) + [v for v in de.D_sorted[:48] if 1 <= v <= 1024] + [
            h for h in (used_divs[:8] + joint_hubs[:8] + latent_roots[:8]) if 1 < h <= vl
        ]
        small_basis = sorted(set(small_basis) | {v for v, c in c_cost.items() if c <= 2 and v <= 512})[:96]

        if audit is not None and getattr(audit, "latent_edges", None):
            for op, a, b, rv in getattr(audit, "latent_edges", ()):
                if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
                    ed = (op, min(a, b) if op in ("+", "*") else a, max(a, b) if op in ("+", "*") else b, rv)
                    pool_edges.append(ed)
                    edge_freq[ed] += 2
        if extra_recipes:
            for op, a, b, rv in extra_recipes[:4000]:
                if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
                    ed = (op, min(a, b) if op in ("+", "*") else a, max(a, b) if op in ("+", "*") else b, rv)
                    pool_edges.append(ed)
                    edge_freq[ed] += 2

        for t in ext_targets:
            for op_seq in s_map.get(t, ())[:4]:
                for op, a, b, rv in op_seq:
                    _add_edge_rt(op, a, b, rv, w=1)
            for op_seq in trunk_ops.get(t, ())[:6]:
                for op, a, b, rv in op_seq:
                    _add_edge_rt(op, a, b, rv, w=2)
            for rdict in crec.get(t, ())[:24]:
                _add_ed_dict(rdict, w=3)

        # Early exit check for non-multiplicative 55b+ puzzles (s_map hits random 60b integers; count trunk/bridge links only!)
        trunk_links = sum(1 for t in targets if crec.get(t) or trunk_ops.get(t))
        multi_cycl_hits = sum(
            1 for d in set(used_divs)
            if d >= 64 and sum(1 for t in targets if (t % d) == 0) >= 3
        )
        if vl >= (1 << 54) and trunk_links <= 3 and multi_cycl_hits == 0:
            if out_diag is not None:
                out_diag.clear()
                out_diag.update({
                    "latent_roots": len(latent_roots),
                    "joint_hubs": len(joint_hubs),
                    "edges_pooled": 0,
                    "pathway_edges": [],
                    "best_len": -1,
                    "dt_s": time.monotonic() - t0,
                })
            return None

        # MUL-RT v2 Stage 2-4:
        #   1. Recursive multi-level pre-add folding across affine links (M = m_1 * m_2)
        #   2. U-backed 1-hop MitM2 synthesis for extracted 22-36b trunk roots & quotients
        #   3. C++17 Montgomery smooth-shift <= 26b U-chunk peeling on stragglers
        #   4. CPU-local Mitm2Context + fast greedy _solve_u_mode fallback
        p2_dl = t0 + eff_bud * 0.48
        with Mitm2Context(small_basis, vl, max_nodes=350_000) as mc_rt:
            roots_u = sorted(
                set(latent_roots + joint_hubs + virt_top + [v for v in ext_targets if v <= (1 << 36)])
            )[:64]
            synthesize_vals_with_u(
                roots_u, de, mc_rt, small_basis, seeds_set, vl, _add_edge_rt,
                defs_cache=c_defs, max_beam_steps=7, deadline=min(p2_dl, t0 + eff_bud * 0.40),
                mc_steps=4, max_mc_calls=18,
            )

            # Recursive nested folding across close multiplicative pairs (including `M <= 100k`, top-2 per anchor)
            anchor_nodes = sorted(set(ext_targets) | set(latent_roots) | set(joint_hubs))[:96]
            for b_val in anchor_nodes:
                if time.monotonic() >= p2_dl:
                    break
                if b_val < 100:
                    continue
                fold_cands: list[tuple[float, int, int, int]] = []
                for a_val in anchor_nodes:
                    if a_val >= b_val or a_val < 16:
                        continue
                    m_est = (b_val + (a_val >> 1)) // a_val
                    if m_est < 2 or m_est > 100_000:
                        continue
                    res = b_val - m_est * a_val
                    lim_r = max(65536 * m_est, b_val // 500) if m_est <= 4096 else (b_val // 2000)
                    if abs(res) <= lim_r:
                        sc_f = m_est.bit_length() + (0 if res == 0 else abs(res).bit_length())
                        fold_cands.append((float(sc_f), a_val, m_est, res))
                fold_cands.sort(key=lambda it: it[0])
                for _, a_val, m_est, res in fold_cands[:3]:
                    if time.monotonic() >= p2_dl:
                        break
                    recursive_preadd_fold(
                        a_val, m_est, res, b_val, vl, c_cost, c_defs, _add_edge_rt,
                        de=de, mc=mc_rt, max_depth=3,
                    )

            rem_sm = max(0.0, min(eff_bud * 0.52 - (time.monotonic() - t0), 0.55))
            if rem_sm >= 0.12:
                peel_smooth_and_shifted_targets(
                    targets, de, mc_rt, c_cost, c_defs, small_basis, seeds_set, vl, _add_edge_rt,
                    time_budget_s=rem_sm,
                )

            for t in targets:
                if (time.monotonic() - t0) >= eff_bud * 0.55:
                    break
                if t > (1 << 30):
                    continue
                st_m = mc_rt.solve_target(t, max_steps=5, allow_anchor=False)
                if st_m:
                    for op, a, b, rv in st_m:
                        _add_edge_rt(op, a, b, rv, w=1)

        # Add greedy DAG synthesis baseline + binary safety fallback so every target is reachable
        rem_fd = max(0.45, min(1.5, eff_bud * 0.66 - (time.monotonic() - t0)))
        fast_dag = _solve_u_mode(
            puzzle, de, allow_u=(de.univ_ctx is not None), compact_u=True,
            targets=targets, seeds_set=seeds_set, latent_roots=latent_roots,
            bidir_hubs=de.discover_bidir_hubs(targets, K=8),
            shared_muls=de.discover_shared_muls(targets, K=12),
            steiner_bridges=[], puzzle_aff=0.8,
            sa_threads=eff_thr, skip_internal_gpu=True,
            t_deadline=(time.monotonic() + rem_fd),
        )
        var_progs: list[list[Instruction]] = []
        if fast_dag is not None and verify_program(puzzle, fast_dag).valid:
            best_prog = fast_dag
            var_progs.append(fast_dag)
            d_fd = extract_program_defs(puzzle, fast_dag)
            if d_fd:
                _add_ed_dict(d_fd, w=1)
        try:
            bin_p = binary_shared.solve(puzzle)
            if bin_p is not None and verify_program(puzzle, bin_p).valid:
                var_progs.append(bin_p)
                if best_prog is None or len(bin_p) < len(best_prog):
                    best_prog = bin_p
        except Exception:
            pass

        # Prune edge pool preserving transitive ancestors cleanly (`<= 1,500` edges) and run CP-SAT (< 0.5s!)
        prio_rt = set(targets) | set(latent_roots) | set(joint_hubs) | set(virt_top)
        dedup_edges = prune_edges_ancestor_safe(
            targets, seeds_set, pool_edges,
            edge_freq=edge_freq,
            priority_vals=prio_rt,
            base_defs=(extract_program_defs(puzzle, best_prog) if (best_prog and len(best_prog) <= len(targets) * 14) else None),
            max_edges=1500,
            vl=vl,
        )
        cur_best_len = len(best_prog) if best_prog is not None else 10**9
        rem_cp = max(0.35, min(0.95, eff_bud - (time.monotonic() - t0)))
        cp_defs = _solve_recombine_cpsat(
            targets, seeds_set, dedup_edges, cur_best_len,
            base_defs=(extract_program_defs(puzzle, best_prog) if (best_prog and len(best_prog) <= len(targets) * 14) else None),
            num_workers=eff_thr,
            time_limit=rem_cp,
            max_cand_edges=1500,
        )
        if cp_defs and all(t in cp_defs or t in seeds_set for t in targets):
            try:
                p_cp = remove_dead_ops(
                    puzzle, compile_dag(puzzle, cp_defs, n_trials=128, n_threads=eff_thr)
                )
                if p_cp and verify_program(puzzle, p_cp).valid:
                    var_progs.append(p_cp)
                    if best_prog is None or len(p_cp) < len(best_prog):
                        best_prog = p_cp
            except Exception:
                pass

        # Recombine variants (runs upgraded rational bridges + span-guarding + CP-SAT)
        rem_rec = eff_bud - (time.monotonic() - t0)
        if var_progs and rem_rec >= 0.45:
            try:
                p_rec = recombine_variants(
                    puzzle,
                    var_progs,
                    extra_recipes=dedup_edges[:1800],
                    cpsat_workers=eff_thr,
                    time_limit=min(0.9, rem_rec * 0.55),
                    compile_trials=112,
                )
                if p_rec and verify_program(puzzle, p_rec).valid and (best_prog is None or len(p_rec) < len(best_prog)):
                    best_prog = p_rec
            except Exception:
                pass

        # C++ Depth-4/5 Cone & Cluster LNS + Slack-SA polish
        rem_lns = eff_bud - (time.monotonic() - t0)
        if best_prog is not None and rem_lns >= 0.30:
            try:
                p_lns = mitm2_lns_optimize(
                    puzzle, best_prog, max_nodes=450_000, max_hubs=10, time_budget=min(0.65, rem_lns * 0.65),
                )
                if p_lns and verify_program(puzzle, p_lns).valid and len(p_lns) < len(best_prog):
                    best_prog = p_lns
            except Exception:
                pass
        rem_sa = eff_bud - (time.monotonic() - t0)
        if best_prog is not None and rem_sa >= 0.20:
            try:
                p_sa = postprocess(
                    puzzle, best_prog, run_annealing=True, annealing_budget=min(0.45, rem_sa), sa_threads=eff_thr,
                )
                if p_sa and verify_program(puzzle, p_sa).valid and len(p_sa) < len(best_prog):
                    best_prog = p_sa
            except Exception:
                pass

        if out_diag is not None:
            out_diag.clear()
            out_diag.update({
                "latent_roots": len(latent_roots),
                "joint_hubs": len(joint_hubs),
                "edges_pooled": len(dedup_edges),
                "pathway_edges": dedup_edges,
                "best_len": len(best_prog) if best_prog is not None else -1,
                "dt_s": time.monotonic() - t0,
            })
        return best_prog
    finally:
        de.close()
