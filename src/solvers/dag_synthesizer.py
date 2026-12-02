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

from src.utils import Puzzle, Instruction, apply_op, diag_info, diag_warn, record_stage_time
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
from src.solvers.range_tree import macro_range_decision_tree, find_cluster_vtree_recipes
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

def _precompute_smooth_bpe(
    targets: list[int], de: DictEngine
) -> dict[int, list[list[tuple[str, int, int, int]]]]:
    """
    Find smooth-neighbor factorizations (`t + k` with C99-screened shifts |k|<=256
    plus seeds) and run BPE factor-multiset CSE so targets sharing prime blocks reuse them.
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

    target_cands: dict[int, list[tuple[int, int, Counter[int], list[tuple[str, int, int, int]]]]] = defaultdict(list)
    must_k = [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5] + [
        kv for s in de.seeds for kv in (s, -s) if s > off_lim
    ]
    for t in targets:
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
            if rem > 1 and rem not in de.seeds_set and not de.has(rem) and rem > 10**8:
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
            cands.append((sc, k, cand, facs, rem))
        if not cands:
            continue
        cands.sort(key=lambda x: x[0])
        for _, k, cand, facs, rem in cands[:2]:
            counts = Counter(facs)
            parts: list[int] = []
            ops: list[tuple[str, int, int, int]] = []
            ok = True
            for p, e in counts.items():
                if not de.has(p) and p not in de.seeds_set:
                    tp_p = de.two_pointer(p, K=3, fast=True) if p.bit_length() >= 14 else []
                    got_p = False
                    for d1p, d2p, pp, gp, sgp in tp_p:
                        if gp == 0:
                            ops.append(("*", d1p, d2p, pp))
                            got_p = True
                            break
                        if gp in de.seeds_set or de.has(gp):
                            if not de.has(pp):
                                ops.append(("*", d1p, d2p, pp))
                            ops.append(("+" if sgp == 1 else "-", pp, gp, p))
                            got_p = True
                            break
                    if not got_p:
                        np = _naf_ops(p, vl, de.powers)
                        if not np:
                            ok = False
                            break
                        ops.extend(np)
                pe = p ** e
                if pe > vl:
                    ok = False
                    break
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
                                    ok = False
                                    break
                                if not de.has(nv):
                                    ops.append(("*", res_p, base, nv))
                                res_p = nv
                        kk >>= 1
                        if kk > 0:
                            nb = base * base
                            if nb > vl:
                                ok = False
                                break
                            if not de.has(nb):
                                ops.append(("*", base, base, nb))
                            base = nb
                    if not ok:
                        break
                parts.append(pe)
            if not ok or not parts:
                continue
            if rem > 1:
                if not de.has(rem) and rem not in de.seeds_set:
                    tp = de.two_pointer(rem, K=4, fast=True)
                    added_rem = False
                    for d1, d2, prod, gap, sgn in tp:
                        if gap == 0 or de.has(gap):
                            if not de.has(prod):
                                ops.append(("*", d1, d2, prod))
                            if gap > 0:
                                ops.append(("+" if sgn == 1 else "-", prod, gap, rem))
                            added_rem = True
                            break
                    if not added_rem:
                        nr = _naf_ops(rem, vl, de.powers)
                        if not nr:
                            continue
                        ops.extend(nr)
                parts.append(rem)
            target_cands[t].append((k, cand, Counter(parts), ops))

    # Byte-Pair Encoding CSE over factor multisets (primary candidate per target + emit all)
    multisets: dict[tuple[int, int], Counter[int]] = {}
    for t, clist in target_cands.items():
        for ci, info in enumerate(clist):
            multisets[(t, ci)] = info[2].copy()
    bpe_ops: dict[int, tuple[str, int, int, int]] = {}
    for _ in range(25):
        pair_freq: Counter[tuple[int, int]] = Counter()
        for ms in multisets.values():
            elems = sorted(ms.keys())
            for i, a in enumerate(elems):
                if ms[a] >= 2 and a * a <= vl:
                    pair_freq[(a, a)] += 1
                for b in elems[i + 1 :]:
                    if a * b <= vl:
                        pair_freq[(a, b)] += 1
        if not pair_freq:
            break
        (pa, pb), freq = pair_freq.most_common(1)[0]
        if freq < 2:
            break
        merged = pa * pb
        bpe_ops[merged] = ("*", pa, pb, merged)
        for ms in multisets.values():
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
    for t, clist in target_cands.items():
        for ci, (k, cand, _, base_ops) in enumerate(clist):
            ms = multisets[(t, ci)]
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


# ---------------------------------------------------------------------------
# Latent Common Root Discovery
# ---------------------------------------------------------------------------

def _discover_latent_roots(targets: list[int], vl: int) -> list[int]:
    """
    Discover high-leverage shared roots H across ALL target pairs:
      1. Common nontrivial GCDs `gcd(A +- k1, B +- k2) > 100` (weighted by bit-savings).
      2. Gauss/CF rational multiples A ≈ d*H, B ≈ n*H (1 <= d, n <= 24).
    """
    roots: Counter[int] = Counter()
    ts = sorted(targets)
    n_t = len(ts)
    for i, A in enumerate(ts):
        if A <= 200:
            continue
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
            for k_eq in (-8, -7, -6, -5, -4, -3, 3, 4, 5, 6, 7, 8):
                ga = math.gcd(A + k_eq, B + k_eq)
                if 100 < ga < A:
                    roots[ga] += max(2, ga.bit_length() // 2)
            if B > A:
                # Quick continued-fraction convergent check for n*A ≈ d*B
                x, y = B, A
                p0, p1 = 0, 1
                q0, q1 = 1, 0
                while y > 0:
                    qt = x // y
                    p2, q2 = qt * p1 + p0, qt * q1 + q0
                    if q2 > 24:
                        break
                    p0, p1 = p1, p2
                    q0, q1 = q1, q2
                    x, y = y, x - qt * y
                for n_c, d_c in ((p1, q1), (p0, q0)):
                    if d_c >= 2 and n_c > d_c:
                        H = (A + (d_c >> 1)) // d_c
                        if H > 100 and d_c * H <= vl and n_c * H <= vl:
                            if abs(A - d_c * H) + abs(B - n_c * H) < max(5000, A // 1000):
                                roots[H] += max(2, H.bit_length() // 4)
    return [h for h, _ in roots.most_common(6)]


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
    rel = [
        x for x in active_sorted
        if (
            x <= 4096
            or x == v
            or abs(x.bit_length() - v_bl) <= 1
            or (x > 1 and v % x == 0)
            or (v > 1 and x > v and x % v == 0)
            or abs(v - x) <= (1 << 18)
        )
    ]
    return tuple(rel)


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
            if rank_mode != "ext" and rem_targets:
                if best_ml is None:
                    best_ml = score_future_delta(
                        v, best_added, active_defs, seeds, rem_targets, puzzle_aff=puzzle_aff
                    )
                ml_sc = score_future_delta(
                    v, nd, active_defs, seeds, rem_targets, puzzle_aff=puzzle_aff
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
    elif de.powers:
        S = max(p.bit_length() - 1 for p in de.powers)
        split_shifts: list[int] = [max(1, S - 1)]
        if depth >= 1 and v.bit_length() >= 40:
            for sh in (20, 24, 28, 32, 36):
                if sh not in split_shifts:
                    split_shifts.append(sh)
        seen_sq: set[int] = set()
        for sh in split_shifts:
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
                qo = [] if q_ok else _naf_ops(q, vl, de.powers)
                if not q_ok and not qo and depth >= 2 and q.bit_length() <= 32:
                    tp_q = de.two_pointer(q, K=1, fast=True)
                    if tp_q:
                        d1q, d2q, pq, gq, sgq = tp_q[0]
                        if gq == 0:
                            qo = [("*", d1q, d2q, pq)]
                            q_ok = True
                        elif gq in active_set or de.has(gq):
                            qo = ([("*", d1q, d2q, pq)] if pq not in active_set else []) + [
                                ("+" if sgq == 1 else "-", pq, gq, q)
                            ]
                            q_ok = True
                r_ok = (r == 0 or r in active_set or de.has(r))
                ro = [] if r_ok else _naf_ops(r, vl, de.powers)
                if not r_ok and not ro and depth >= 2 and 14 <= r.bit_length() <= 38:
                    tp_r = de.two_pointer(r, K=2, fast=True)
                    for d1r, d2r, pr, gr, sgr in tp_r:
                        if gr == 0:
                            ro = [("*", d1r, d2r, pr)]
                            r_ok = True
                            break
                        if gr in active_set or de.has(gr):
                            ro = ([("*", d1r, d2r, pr)] if (pr not in active_set and not de.has(pr)) else []) + [
                                ("+" if sgr == 1 else "-", pr, gr, r)
                            ]
                            r_ok = True
                            break
                if (q_ok or qo) and (r_ok or ro):
                    sub = list(qo)
                    if q > 1:
                        sub.append(("*", q, bp, q * bp))
                    if r > 0:
                        sub.extend(ro)
                        sub.append((sgn, q * bp, r, v))
                    consider_ops(sub)

    if depth <= 0 or (best_added is not None and len(best_added) <= 2):
        return _finish(best_added)

    # 5. Active-node * D via C99 full-pool anchor_scan + active rational bridges (a // d) * q +- r
    if depth >= 2 or v.bit_length() >= 24:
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
            if qq == 1:
                sub = []
            elif de.has(qq) or qq in active_set:
                sub = [("*", a, qq, prod)] if prod not in active_set else []
            else:
                qops = _naf_ops(qq, vl, de.powers)
                if not qops and depth >= 2 and 14 <= qq.bit_length() <= 36:
                    for d1q, d2q, pq, gq, sgq in de.two_pointer(qq, K=2, fast=True):
                        if gq == 0:
                            qops = [("*", d1q, d2q, pq)]
                            break
                        if gq in active_set or de.has(gq):
                            qops = ([("*", d1q, d2q, pq)] if (pq not in active_set and not de.has(pq)) else []) + [
                                ("+" if sgq == 1 else "-", pq, gq, qq)
                            ]
                            break
                if not qops:
                    continue
                sub = qops + [("*", a, qq, prod)]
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
                    qops = _naf_ops(q, vl, de.powers)
                    if not qops:
                        continue
                    sub_r.extend(qops)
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
            elif mh_rec < 4 and _can_beat_with_missing(sub_m, r):
                mh_rec += 1
                r_added = _synthesize_best_marginal(r, active_defs, active_sorted, de, depth=1)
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
            for _, _, op_r, gap, sub in unresolved_tp[:5]:
                if not _can_beat_with_missing(sub, gap):
                    continue
                g_added = _synthesize_best_marginal(gap, active_defs, active_sorted, de, depth=1)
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
            elif gap < (1 << 28) and ap_rec < 3 and _can_beat_with_missing(sub_ap, gap):
                ap_rec += 1
                g_added = _synthesize_best_marginal(gap, active_defs, active_sorted, de, depth=1)
                if g_added is not None:
                    consider_ops(
                        list(sub_ap)
                        + [(op, gx, gy, gr) for gr, (op, gx, gy) in g_added.items()]
                        + [(op_r, prod, gap, v)]
                    )

    # 9. C99 Bidirectional Forward-P2 x Backward-Shift/Divisor 3-factor (after shared engines)
    if enable_heavy and (not lns_fast or best_added is None) and depth >= 2 and v.bit_length() >= 28 and de.p2_size > 0 and (best_added is None or len(best_added) > 4):
        allow_rec = (best_added is None or len(best_added) > 7)
        bi_hits = de.bidir_probe(v, active_sorted, K=14)
        bi_rec = 0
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
                elif bi_rec < 6:
                    bi_rec += 1
                    ga = _synthesize_best_marginal(gq, active_defs, active_sorted, de, depth=1)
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
                    elif bi_rec < 6:
                        bi_rec += 1
                        ra = _synthesize_best_marginal(r, active_defs, active_sorted, de, depth=1)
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

        db_hits = de.deep_bidir_probe(
            v, active_sorted,
            beam_w=(36 if lns_fast else 72),
            max_depth=(4 if lns_fast else 5),
            K=(6 if lns_fast else 8),
            fast=lns_fast,
        )
        for db_i, dbh in enumerate(db_hits):
            leaf = dbh["leaf"]
            ops_d: list[tuple[str, int, int, int]] = []
            ok_d = True
            allow_d1 = (db_i < 2 and (best_added is None or len(best_added) > 7))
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
            if db_i < 4 and stps and (best_added is None or len(best_added) >= 7):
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
                    int(env_w) if env_w and env_w.isdigit() else (1 if len(cp_edges) <= 800 else min(4, max(2, os.cpu_count() or 4)))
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
        base_defs=cur_defs, time_limit=time_limit, mip_rel_gap=0.005,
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
            targets, seeds_set, cur_defs, cand_recipes, max_edges=max_edges, time_limit=time_limit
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
        for _pass in range(6):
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
        base_defs=cur_defs, time_limit=rem_t, mip_rel_gap=0.005,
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
) -> int:
    """
    Stage F: Populate direct target-to-target and shared-factor bridge recipes
    into `cand_recipes` so both ML beams and hypergraph MILP can reverse orderings
    or connect nearby targets (`tb = ta + d`, `q*ta +- r`, `tb / q`, `gcd(ta, tb)`).
    """
    ts = sorted(set(targets) - seeds_set)
    if len(ts) < 2:
        return 0

    vl = de.vl
    seed_sorted = sorted(seeds_set)
    dict_dag_cache: dict[tuple[int, bool], Optional[dict[int, tuple[str, int, int]]]] = {}

    def _dict_dag(v: int, max_n: int = 10, allow_synth: bool = False) -> Optional[dict[int, tuple[str, int, int]]]:
        if v <= 0 or v > vl:
            return None
        if v in seeds_set:
            return {}
        ck = (v, False)
        if ck in dict_dag_cache and dict_dag_cache[ck] is not None:
            return dict_dag_cache[ck]
        if allow_synth and (v, True) in dict_dag_cache:
            return dict_dag_cache[(v, True)]
        if de.has(v):
            d = de.get_dict_def(v)
            if d is not None:
                res = _sub_dag_new_nodes([(d[0], d[1], d[2], v)], {}, de, max_nodes=max_n)
                dict_dag_cache[ck] = res
                if res is not None:
                    return res
        dict_dag_cache[ck] = None
        if allow_synth and v <= (1 << 28):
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
        ta = ts[i]
        b_ta = ta.bit_length()
        for j in range(i + 1, len(ts)):
            tb = ts[j]
            diff = tb - ta
            close_pairs.append((abs(tb.bit_length() - b_ta), diff, ta, tb))

            # Difference bridge (tb = ta + diff, ta = tb - diff)
            if diff > 0 and ((de.has(diff) and de.lookup_cost(diff) <= 6) or diff <= (1 << 24)):
                d_dag = _dict_dag(diff, 7, allow_synth=(diff <= (1 << 24)))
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
                    if qv >= 2 and rv > 0 and qv * ta <= vl and de.has(qv) and de.lookup_cost(qv) <= 6:
                        if (de.has(rv) and de.lookup_cost(rv) <= 6) or (qv <= 65536 and rv <= (1 << 28)):
                            p = qv * ta
                            if p != ta and p != tb:
                                q_dag = _dict_dag(qv, 7)
                                r_dag = _dict_dag(rv, 7, allow_synth=(rv <= (1 << 28)))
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

        if (not opts or allow_synth) and (time.monotonic() - t0) < time_budget * 0.85:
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

        if len(pool_edges) <= cur_sub_len or len(pool_edges) > 2200:
            no_improve += 1
            continue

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

        did_any = False
        for i in scan_starts:
            if (time.monotonic() - t0) >= time_budget:
                break
            for w in (6, 9, 12, 16):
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
                if not req_vals or len(req_vals) > 6 or len(in_vals) >= 110:
                    continue
                if len([r for r in range(n_regs) if r not in preserved_regs]) < len(req_exit_map) + 2:
                    continue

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
                chron: list[tuple[str, int, int, int]] = []
                valid_w = True
                for ins_s in sub_prog:
                    va, vb = w_regs[ins_s.src1], w_regs[ins_s.src2]
                    vr = apply_op(ins_s.op, va, vb, vl) if (va is not None and vb is not None) else None
                    if va is None or vb is None or vr is None:
                        valid_w = False
                        break
                    w_regs[ins_s.dst] = vr
                    chron.append((ins_s.op, va, vb, vr))
                if not valid_w:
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
                            if r in preserved_regs or r in req_exit_map:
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
        if live_check_cnt >= 6 or pk_new > pk_cur + 3:
            return False
        live_check_cnt += 1
        try:
            if compiled_ref_len is None:
                rem_eg_c = max(0.06, time_budget - (time.monotonic() - t0))
                c0 = remove_dead_ops(puzzle, compile_dag(puzzle, cur, n_trials=8, max_time_s=min(0.16, rem_eg_c)))
                compiled_ref_len = len(c0)
            rem_eg_c = max(0.06, time_budget - (time.monotonic() - t0))
            c_new = remove_dead_ops(puzzle, compile_dag(puzzle, cand_d, n_trials=8, max_time_s=min(0.16, rem_eg_c)))
            if len(c_new) <= compiled_ref_len and verify_program(puzzle, c_new).valid:
                compiled_ref_len = len(c_new)
                return True
        except Exception as exc_egc:
            diag_warn("egraph_liveness", f"{puzzle.id} compile_dag check failed", exc_egc)
            return False
        return False

    # Deterministic private-cone distributive/associative sweeps first (preserves canonical factorings)
    max_py_sweeps = min(max_sweeps, 2)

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
    out_variants: Optional[list[dict[int, tuple[str, int, int]]]] = None,
    out_progs: Optional[list[list[Instruction]]] = None,
    sa_threads: int = 1,
    skip_internal_gpu: bool = False,
    t_deadline: Optional[float] = None,
) -> Optional[list[Instruction]]:
    """Run one complete synthesis, LNS, hypergraph MILP, compiler, and superopt pass for `allow_u`."""
    from src.verifier import verify_program
    from src.postpass import remove_dead_ops

    de.set_allow_univ(allow_u)
    st_pair_cost, st_hubs, st_lns_pairs = _build_steiner_plan(targets, steiner_bridges, de)

    t_mode0 = time.monotonic()
    mode_span = max(0.5, t_deadline - t_mode0) if t_deadline is not None else 999.0
    t_synth_dl = (t_mode0 + mode_span * (0.36 if compact_u else 0.38)) if t_deadline is not None else None
    tail_reserve = (
        min(6.2, max(2.2, mode_span * 0.38)) if (t_deadline is not None and mode_span >= 8.0)
        else (min(3.2, mode_span * 0.32) if t_deadline is not None else 0.0)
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

        for allow_u in univ_modes:
            de.set_allow_univ(allow_u)
            crec = cand_recipes_by_u[allow_u]
            if len(targets) >= 4:
                de.batch_two_pointer(targets, K=16)
            s_map = _precompute_smooth_bpe(targets, de)
            if gpu_seed_recipes:
                for gt, gl in gpu_seed_recipes.items():
                    for rdict in gl:
                        crec[gt].append(rdict)
                        if len(rdict) <= 18:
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
                            if not rem_g and gt in seen_g and ops_g:
                                s_map.setdefault(gt, []).append(ops_g)
            smooth_by_u[allow_u] = s_map
            mst_order = _target_mst_order(targets, de, steiner_pair_cost=st_pair_cost)
            base_orderings = [
                sorted(targets, key=lambda t: (t.bit_length(), t)),
                sorted(targets, key=lambda t: (0 if t in s_map else 1, t.bit_length(), t)),
                mst_order,
                sorted(targets, key=lambda t: (-t.bit_length(), t)),
            ]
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
                h for h in (gpu_shared_hubs[:3] + st_hubs[:3] + bidir_hubs[:3] + (shared_muls[:3] if shared_muls else []))
                if h not in seeds_set
            ]
            # Deduplicate hub_prefix preserving priority
            seen_hp: set[int] = set()
            hub_prefix = [h for h in hub_prefix if not (h in seen_hp or seen_hp.add(h))][:6]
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
            ord_time_lim = (4.5 if compact_u else 8.0)
            if t_deadline is not None:
                ord_time_lim = min(ord_time_lim, max(1.2, mode_span * 0.25))
            collected_ord_defs: list[dict[int, tuple[str, int, int]]] = []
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

                for ord_i, item in enumerate(order):
                    col: Optional[list[dict[int, tuple[str, int, int]]]] = [] if item in targets else None
                    rem_t = [
                        x for x in order[ord_i + 1 :]
                        if x not in active_set and x not in seeds_set
                    ]
                    added = _synthesize_best_marginal(
                        item,
                        active_defs,
                        active_sorted,
                        de,
                        depth=2,
                        extra_cands=s_map.get(item),
                        recipe_collector=col,
                        enable_heavy=use_heavy,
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

                if all(t in active_defs or t in seeds_set for t in targets):
                    pruned_act = prune_dag(active_defs)
                    if len(collected_ord_defs) < 8 and not any(pruned_act == cd for cd in collected_ord_defs):
                        collected_ord_defs.append(pruned_act)
                    pk_a, ov_a = _dag_peak_pressure(pruned_act, targets, seeds_set, puzzle.registers)
                    lp_key = (ov_a, pk_a, len(pruned_act))
                    if low_press_key is None or lp_key < low_press_key:
                        low_press_key = lp_key
                        low_press_defs = pruned_act
                        low_press_univ = allow_u
                    prev_u = best_by_u.get(allow_u)
                    if prev_u is None or len(pruned_act) < len(prev_u):
                        if prev_u is not None and (alt_init_defs is None or len(prev_u) < len(alt_init_defs)):
                            alt_init_defs = prev_u
                            alt_init_univ = allow_u
                        best_by_u[allow_u] = pruned_act
                    elif pruned_act != prev_u and (alt_init_defs is None or len(pruned_act) < len(alt_init_defs)):
                        alt_init_defs = pruned_act
                        alt_init_univ = allow_u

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
                        extra_cands=s_m.get(t), recipe_collector=col_r, lns_fast=(sweep_i >= 1),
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
                        recipe_collector=col_p, rank_mode="ext", lns_fast=(ord_i_p > 0),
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
                            recipe_collector=col_b, rank_mode="ext", lns_fast=(ord_i_b > 0),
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
                    and (time.monotonic() - t_blk) < 5.5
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

                # GPU-Assisted Heavy Block-LNS Cluster Probe (>= 42b targets, active on T4 GPU instances)
                cl_keep_g = prune_dag(cur_defs, [x for x in targets if x not in cl_set])
                if (
                    _has_gpu_blk
                    and not compact_u
                    and gpu_cl_used < 3
                    and de.vl >= (1 << 40)
                    and (len(cur_defs) - len(cl_keep_g)) >= 8
                    and (time.monotonic() - t_blk) < 5.5
                    and not _past_dl(0.4)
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

        # Stage F: Target-pair & GCD algebraic bridge recipes for Beam + Hypergraph MILP
        if not _past_dl(0.45):
            _collect_target_pair_bridges(targets, seeds_set, de, cur_defs, cand_recipes, max_pairs=40)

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
        _mr_bud_rem = _dl_stage(2.0 if len(cur_defs) >= 200 else (1.5 if len(cur_defs) >= 100 else 1.0), reserve_s=tail_reserve)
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
        _sf_budget = _dl_stage(0.9 if puzzle_aff < 0.15 else (1.4 if _n_cur >= 200 else (1.1 if _n_cur >= 100 else 0.7)), reserve_s=tail_reserve)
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

        # Range-Pruned Multi-Target Value-Decision Tree + Cluster VTree BEFORE MILP
        if not compact_u and 4 <= len(targets) <= 24 and len(cur_defs) <= 210 and _dl_stage(1.0, reserve_s=tail_reserve) >= 0.45:
            for _cr in find_cluster_vtree_recipes(
                puzzle, cur_defs, targets, de, seeds_set, max_clusters=2, beam_w=96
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
        c2_time = max(c2_base_time, 4.5 if len(cur_defs) >= 200 else (3.0 if len(cur_defs) >= 120 else 1.5))
        if compact_u or (t_deadline is not None and mode_span <= 24.0):
            c2_time = min(c2_time, 1.8)
        pre_c2_defs = None
        _post_c2_reserve = min(5.4, tail_reserve * 0.72) if t_deadline is not None else 0.0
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
            )
            if milp_defs is not None and milp_defs != cur_defs and len(milp_defs) < len(cur_defs) and _accept_lns_dag(milp_defs):
                pre_c2_defs = cur_defs
                cur_defs = milp_defs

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
        best_prog = remove_dead_ops(puzzle, compile_dag(puzzle, cur_defs, n_trials=eff_n_trials, max_time_s=_comp_bud0))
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
                *[(cd, best_univ) for cd in collected_ord_defs[:4]],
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
                    alt_fast = remove_dead_ops(puzzle, compile_dag(puzzle, alt_d, n_trials=16, max_time_s=0.30))
                    _alt_full_b = _dl_stage(1.2, reserve_s=_e_tail_res) if t_deadline is not None else None
                    alt_prog = (
                        remove_dead_ops(puzzle, compile_dag(puzzle, alt_d, n_trials=eff_n_trials, max_time_s=_alt_full_b))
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
            )[:8]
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
                )[:6]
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
                        c_prog = remove_dead_ops(puzzle, compile_dag(puzzle, c_pruned, n_trials=6, max_time_s=0.18))
                        if len(c_prog) < len(out_p) and verify_program(puzzle, c_prog).valid:
                            if not _past_dl(0.35):
                                c_prog2 = remove_dead_ops(puzzle, compile_dag(puzzle, c_pruned, n_trials=24, max_time_s=0.30))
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
                                f_prog = remove_dead_ops(puzzle, compile_dag(puzzle, f_pruned, n_trials=12, max_time_s=0.25))
                                if len(f_prog) < len(out_p) and verify_program(puzzle, f_prog).valid:
                                    out_p = f_prog
                                    out_d = f_pruned
                            except Exception as exc_rel2:
                                diag_warn("dag_relief_fresh", f"{puzzle.id} compile failed", exc_rel2)
            return out_p, out_d

        _rel_b0 = _dl_stage(1.0, reserve_s=_e_tail_res)
        if _rel_b0 >= 0.35:
            best_prog, cur_defs = _spilled_relief(best_prog, cur_defs, max_rel_s=_rel_b0)

        _so_bud_rem = _dl_stage(max(so_budget, 5.0 if len(best_prog) >= 250 else (3.5 if len(best_prog) >= 180 else 2.0)), reserve_s=(0.45 if out_progs is not None else 0.0)) if t_deadline is not None else max(so_budget, 5.0 if len(best_prog) >= 250 else (3.5 if len(best_prog) >= 180 else 2.0))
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
                hi_prog = remove_dead_ops(puzzle, compile_dag(puzzle, cur_defs, n_trials=max(128, n_trials * 2), max_time_s=_hi_bud))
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
                *collected_ord_defs,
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
                    if len(out_variants) >= 12:
                        break
        if out_progs is not None and verify_program(puzzle, best_prog).valid:
            out_progs.append(best_prog)
            # Ensure Stage 3 recombiner receives genuine compiled topological diversity from runner-up variants
            if out_variants and not _past_dl(0.15):
                compiled_sigs = {tuple((ins.op, ins.src1, ins.src2, ins.dst) for ins in p_e) for p_e in out_progs}
                added_div = 0
                for d_alt in out_variants:
                    if added_div >= 2 or _past_dl(0.12):
                        break
                    if d_alt == cur_defs or len(d_alt) > len(cur_defs) + 16:
                        continue
                    try:
                        _div_b = _dl_rem(0.28, 0.10) if t_deadline is not None else 0.30
                        p_alt = remove_dead_ops(puzzle, compile_dag(puzzle, d_alt, n_trials=12, max_time_s=_div_b))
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
    """Extract multiple valid acyclic per-target seed recipes from upstream GPU edges."""
    if not gpu_pre_edges:
        return None
    rev_edges: dict[int, list[tuple[str, int, int]]] = {}
    for op, a, b, rv in gpu_pre_edges:
        if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
            lst = rev_edges.setdefault(rv, [])
            cand = (op, a, b)
            if cand not in lst and len(lst) < 12:
                lst.append(cand)
    if not rev_edges:
        return None

    def _trace_recipe(root_val: int, root_def: tuple[str, int, int]) -> Optional[dict[int, tuple[str, int, int]]]:
        sub: dict[int, tuple[str, int, int]] = {}
        visiting: set[int] = set()

        def _fill(u: int, forced: Optional[tuple[str, int, int]] = None) -> bool:
            if u in seeds_set or u in sub:
                return True
            if u in visiting or u not in rev_edges or len(sub) >= 24:
                return False
            cands = [forced] if forced is not None else rev_edges[u]
            visiting.add(u)
            for op_u, ua, ub in cands:
                snap = dict(sub)
                if _fill(ua) and _fill(ub) and len(sub) < 24:
                    sub[u] = (op_u, ua, ub)
                    visiting.remove(u)
                    return True
                sub.clear()
                sub.update(snap)
            visiting.remove(u)
            return False

        if not _fill(root_val, root_def) or root_val not in sub:
            return None
        ok_s = all((va in seeds_set or va in sub) and (vb in seeds_set or vb in sub) for _, (_, va, vb) in sub.items())
        if ok_s and len(sub) <= 24 and _can_merge_acyclic({}, sub, seeds_set):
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
                    if len(recs_t) >= 4:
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
            t_dl_mode0 = (time.monotonic() + max(1.8, rem_synth * 0.62)) if rem_synth > 3.5 else t_solve_dl
        else:
            t_solve_dl = None
            t_dl_mode0 = None
        latent_roots = _discover_latent_roots(targets, de.vl)
        bidir_hubs = de.discover_bidir_hubs(targets, K=6)
        shared_muls = de.discover_shared_muls(targets, K=8)
        steiner_bridges = de.discover_steiner_bridges(targets, max_diff=65536, K=24)
        puzzle_aff = compute_puzzle_affinity(targets)
        gpu_seed_recipes = _build_gpu_seed_recipes(targets, seeds_set, de.vl, gpu_pre_edges)

        u_false_variants: list[dict[int, tuple[str, int, int]]] = []
        u_false_progs: list[list[Instruction]] = []
        best_prog = _solve_u_mode(
            puzzle, de, allow_u=False, compact_u=False,
            targets=targets, seeds_set=seeds_set,
            latent_roots=latent_roots, bidir_hubs=bidir_hubs,
            shared_muls=shared_muls,
            steiner_bridges=steiner_bridges, puzzle_aff=puzzle_aff,
            _superopt_s=_superopt_s,
            gpu_seed_recipes=gpu_seed_recipes,
            out_variants=u_false_variants,
            out_progs=u_false_progs,
            sa_threads=sa_threads,
            skip_internal_gpu=skip_internal_gpu,
            t_deadline=(t_dl_mode0 if has_univ else t_solve_dl),
        )
        win_univ = False

        first_prog = best_prog
        u_prog = None
        u_true_variants: list[dict[int, tuple[str, int, int]]] = []
        u_true_progs: list[list[Instruction]] = []
        if has_univ and (t_solve_dl is None or time.monotonic() + (4.2 if (max_time_s is not None and float(max_time_s) >= 8.0) else 1.2) < t_solve_dl) and (
            best_prog is None
            or (len(best_prog) / max(1, len(targets))) >= 3.75
            or puzzle_aff >= 0.15
            or len(steiner_bridges) >= 2
            or (puzzle.seeds and max(puzzle.seeds) <= 50 and len(best_prog) >= 32)
        ):
            use_compact_u = (
                best_prog is not None
                and _superopt_s is None
                and (
                    (len(best_prog) / max(1, len(targets))) < 9.5
                    or bool(gpu_seed_recipes)
                    or (puzzle.seeds and max(puzzle.seeds) > 34)
                    or (t_solve_dl is not None)
                )
            )
            u_prog = _solve_u_mode(
                puzzle, de, allow_u=True, compact_u=use_compact_u,
                targets=targets, seeds_set=seeds_set,
                latent_roots=latent_roots, bidir_hubs=bidir_hubs,
                shared_muls=shared_muls,
                steiner_bridges=steiner_bridges, puzzle_aff=puzzle_aff,
                _superopt_s=_superopt_s,
                gpu_seed_recipes=gpu_seed_recipes,
                out_variants=u_true_variants,
                out_progs=u_true_progs,
                sa_threads=sa_threads,
                skip_internal_gpu=skip_internal_gpu,
                t_deadline=t_solve_dl,
            )
            if u_prog is not None and (best_prog is None or len(u_prog) < len(best_prog)):
                best_prog = u_prog
                win_univ = True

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
                    if len(uniq_alt_progs) >= 8:
                        break
            _diag_out["alt_progs"] = uniq_alt_progs

            uniq_alt_defs: list[dict[int, tuple[str, int, int]]] = []
            for d_cand in sorted(u_false_variants + u_true_variants, key=len):
                if not any(d_cand == ed for ed in uniq_alt_defs):
                    uniq_alt_defs.append(d_cand)
                    if len(uniq_alt_defs) >= 16:
                        break
            _diag_out["alt_defs"] = uniq_alt_defs

        return best_prog
