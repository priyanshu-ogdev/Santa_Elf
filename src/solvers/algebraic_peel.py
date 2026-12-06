"""
src/solvers/algebraic_peel.py
Shared CPU Algebraic Peeling Primitives (Stage 0 `SEED-DIV-PEEL`, Recursive Multi-Level
Pre-Add Folding, `U`-Backed 1-Hop Synthesis for 22–36b Trunks, and Montgomery Smooth-Shift
`<= 26b` `U`-Chunk Factorization) shared uniformly by `MUL-RT v2`, `SHD-BT`, `MIX-HYB`, and Stage 0.
"""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from typing import Optional

from src.utils import Instruction, Puzzle, apply_op, diag_warn, iround_div
from src.verifier import verify_program
from src.dag_compiler import compile_dag
from src.postpass import remove_dead_ops


def build_seed_constant_bank(
    seeds_set: set[int],
    vl: int,
    *,
    max_val: int = 1_000_000,
) -> tuple[dict[int, int], dict[int, tuple[str, int, int]], list[tuple[str, int, int, int]]]:
    """
    Generate verified low-cost constants `S_{<=3..4}(seeds)` up to `max_val` (`10^6` default)
    using DAG level progression (`L_0 -> L_1 -> L_2 -> L_3` + compact small-multiplier `L_4`
    closure) so multi-step cyclotomic/seed constants (`101 = 4*25+1`, `808 = 8*101`,
    `9999 = 100*100-1`, `606 = 6*101`, `1332 = 36*37`, `8100 = 90^2`, `23400 = 9*2600`)
    are all captured with exact minimal DAG subtree op counts `cost_map[v]`.
    Returns `(dag_cost, val_defs, verified_edges)`.
    """
    cap = min(int(vl), int(max_val))
    lvl: dict[int, int] = {s: 0 for s in seeds_set if 0 < s <= cap}
    cost: dict[int, int] = {s: 0 for s in lvl}
    defs: dict[int, tuple[str, int, int]] = {}

    def _subtree_ops(op: str, a: int, b: int) -> int:
        # Clean estimate preferring shared small nodes without exploding into deep chains
        return 1 + max(cost[a], cost[b]) if a == b else 1 + min(cost[a] + cost[b], cost[a] + lvl[b] + 1)

    def _try_add(op: str, a: int, b: int, lv_new: int, v_lim: int) -> Optional[int]:
        rv = apply_op(op, a, b, vl)
        if rv is None or rv <= 0 or rv > v_lim or rv in seeds_set:
            return None
        sc = 1 + cost[a] + (0 if a == b else cost[b])
        prev_lv = lvl.get(rv)
        prev_sc = cost.get(rv)
        if prev_lv is None or sc < prev_sc or (sc == prev_sc and lv_new < prev_lv):
            lvl[rv] = lv_new
            cost[rv] = sc
            defs[rv] = (op, a, b)
            return rv
        return None

    # Level 1: seeds x seeds (cap <= max_val)
    s0 = sorted(lvl.keys())
    for i, a in enumerate(s0):
        for b in s0[i:]:
            for op in ("+", "*", "-", "/"):
                pairs = ((a, b), (b, a)) if (op in ("-", "/") and a != b) else ((a, b),)
                for x, y in pairs:
                    _try_add(op, x, y, 1, cap)

    # Level 2: (L <= 1) x (L <= 1) up to `min(cap, 262_144)` (builds `101`, `1332`, `1250`, `2`, `5`, `9`, `100`, ...)
    l1_pool = sorted(v for v, l in lvl.items() if l <= 1 and v <= min(cap, 65_536))[:80]
    cap2 = min(cap, 262_144)
    for i, a in enumerate(l1_pool):
        for b in l1_pool[i:]:
            nl = 1 + max(lvl[a], lvl[b])
            if nl > 2:
                continue
            for op in ("+", "*", "-", "/"):
                pairs = ((a, b), (b, a)) if (op in ("-", "/") and a != b) else ((a, b),)
                for x, y in pairs:
                    _try_add(op, x, y, nl, cap2)

    # Level 3: small `(L <= 2)` x `(L <= 2)` capturing `606`, `808`, `9999 = 100^2 - 1`, `2600`, ...
    l2_small = sorted(v for v, l in lvl.items() if l <= 2 and v <= 20_000)[:220]
    l2_mults = sorted(v for v, l in lvl.items() if l <= 2 and v <= 4096)[:120]
    for a in l2_small:
        for b in l2_mults:
            for op in ("*", "+", "-"):
                pairs = ((a, b), (b, a)) if (op == "-" and a != b) else ((a, b),)
                for x, y in pairs:
                    _try_add(op, x, y, 3, cap)
            if b <= 64 and a > b and (a % b) == 0:
                _try_add("/", a, b, 3, cap)

    # Squares `a * a +- 1` (`100*100 - 1 = 9999`) for `L <= 2` values
    for a in sorted(v for v, l in lvl.items() if l <= 2 and v <= 1000)[:80]:
        sq = _try_add("*", a, a, 3, cap)
        if sq is not None and 1 in lvl:
            _try_add("-", sq, 1, 4, cap)
            _try_add("+", sq, 1, 4, cap)

    # Level 4 compact small-hub closure (`v <= 400` in L<=3 times `v <= 2500` in L<=3 -> e.g. `8100`, `23400`)
    l3_tiny = sorted(v for v, l in lvl.items() if l <= 3 and 2 <= v <= 400)[:60]
    l3_mid = sorted(v for v, l in lvl.items() if l <= 3 and 2 <= v <= 3000)[:140]
    for a in l3_tiny:
        for b in l3_mid:
            _try_add("*", a, b, 4, cap)
        sq4 = _try_add("*", a, a, 4, cap)
        if sq4 is not None and 1 in lvl:
            _try_add("-", sq4, 1, 4, cap)

    clean_edges: list[tuple[str, int, int, int]] = []
    for rv, (op, a, b) in sorted(defs.items(), key=lambda it: (lvl.get(it[0], 9), cost.get(it[0], 99), it[0])):
        if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
            clean_edges.append((op, a, b, rv))
    return cost, defs, clean_edges


def _emit_def_closure(
    val: int,
    defs: dict[int, tuple[str, int, int]],
    seeds_set: set[int],
    vl: int,
    add_edge_fn,
    w: int = 3,
) -> bool:
    """Emit minimal verified DAG closure for `val` using `defs` back to `seeds_set`."""
    if val in seeds_set:
        return True
    stk = [val]
    vis: set[int] = set(seeds_set)
    out_e: list[tuple[str, int, int, int]] = []
    while stk:
        u = stk.pop()
        if u in vis:
            continue
        sp = defs.get(u)
        if sp is None:
            return False
        op, a, b = sp
        if apply_op(op, a, b, vl) != u:
            return False
        vis.add(u)
        out_e.append((op, a, b, u))
        if a not in vis:
            stk.append(a)
        if b not in vis and b != a:
            stk.append(b)
    for op, a, b, rv in out_e:
        add_edge_fn(op, a, b, rv, w=w)
    return True


def strip_seed_divisors_peel(
    targets: list[int],
    seeds_set: set[int],
    vl: int,
    cost_map: dict[int, int],
    defs_map: dict[int, tuple[str, int, int]],
    add_edge_fn,
    *,
    de=None,
    max_div_scan: int = 12_000,
) -> tuple[list[int], dict[int, tuple[int, int]], list[int]]:
    """
    Stage 0 (`SEED-DIV-PEEL`):
      1. Tests exact divisibility `t_i % d == 0` for `d in S_{<=3}(seeds)` (up to `10^6`,
         such as `101`, `9,999`, `414`, `606`, `808`, `1,250`, `1,332`, `8,100`, `324`, `72`, `50`).
      2. Strips recursive secondary seed-divisor factors (`q = t_i // d` -> `q // d2`).
      3. Tests shifted divisibility `(t_i +- s) % d == 0` for `cost(s) <= 1` small constants
         (when bit reduction >= 6 bits and `(t_i + s)` stays `<= vl`).
      4. Checks cross-target nested divisor folds `q_i = d_2 * (node +- r0) +- r1` across
         existing targets and quotients (recovering e.g. `t_32 = 808 * (101 * (t_12 - 260) - 26)`).

    Returns `(virtual_quotients, q_to_target_map, exact_divisors_used)`.
    """
    # Rank candidate divisors prioritizing high bit-drop per instruction cost
    div3_cnt = sum(1 for t in targets if t not in seeds_set and (t % 3) == 0)
    allow_d3 = (3 in cost_map and cost_map[3] <= 3 and div3_cnt >= max(6, len(targets) // 3))
    cands = [
        d for d, dc in cost_map.items()
        if ((d == 3 and allow_d3) or (4 <= d <= min(vl, 1_000_000) and (dc <= 4 or d >= 50)))
    ]
    cands.sort(key=lambda d: (-(d.bit_length() / float(max(0.6, cost_map[d] * 0.45 + 0.5))), -d))
    cands = cands[:max_div_scan]

    ts = sorted(set(targets) - seeds_set)
    q_to_target: dict[int, tuple[int, int]] = {}  # cofactor q -> (target t, outer d)
    virt_qs: set[int] = set()
    used_divs: list[int] = []

    # Count exact divisibility frequency across targets so shared cyclotomic factors (`101`, `9999`, `8100`)
    # are never displaced by random large multiples like `20200` on a single target.
    div_freq: Counter[int] = Counter()
    for t in ts:
        for d in cands:
            if d * 2 <= t and (t % d) == 0:
                div_freq[d] += 1

    for t in ts:
        exact_hits: list[tuple[float, int, int, int]] = []
        shift_hits: list[tuple[float, int, int, int]] = []
        for d in cands:
            if d * 2 > t:
                continue
            rem = t % d
            if rem == 0:
                q = t // d
                sh_bon = 6.0 if div_freq[d] >= 2 else 0.0
                exact_hits.append((sh_bon + math.log2(d) * 3.0 - cost_map[d] * 0.35, -cost_map[d], d, q))
            elif d >= 256 and cost_map[d] <= 4 and (rem <= 32 or (d - rem) <= 32):
                for cand_s in (-rem, d - rem):
                    sc_s = cost_map.get(abs(cand_s))
                    if sc_s is not None and sc_s <= 2 and abs(cand_s) <= 32 and 1 < t + cand_s <= vl:
                        q = (t + cand_s) // d
                        if q >= 16:
                            shift_hits.append((math.log2(d) * 2.0 - (cost_map[d] + sc_s + 1) * 0.85, d, cand_s, q))

        exact_hits.sort(reverse=True)
        low_cost_hits = sorted((it for it in exact_hits if it[2] >= 64), key=lambda it: (-it[1], -it[2]))
        chosen_map: dict[int, tuple[float, int, int, int]] = {}
        for _, _, d1, q1 in exact_hits[:3] + low_cost_hits[:4]:
            if d1 not in chosen_map:
                chosen_map[d1] = (0.0, d1, 0, q1)
        chosen_t = list(chosen_map.values())
        if not chosen_t and shift_hits:
            shift_hits.sort(reverse=True)
            chosen_t = shift_hits[:1]

        for _, d1, s_off, q1 in chosen_t:
            if not _emit_def_closure(d1, defs_map, seeds_set, vl, add_edge_fn, w=4):
                continue
            if s_off != 0 and not _emit_def_closure(abs(s_off), defs_map, seeds_set, vl, add_edge_fn, w=3):
                continue
            n_val = t + s_off
            if n_val != d1 * q1 or n_val > vl:
                continue
            add_edge_fn("*", d1, q1, n_val, w=4)
            if s_off != 0:
                add_edge_fn("-" if s_off > 0 else "+", n_val, abs(s_off), t, w=4)
            used_divs.append(d1)
            if s_off == 0 and q1 >= 100 and (d1 >= 16 or (d1 == 3 and allow_d3)) and q1 not in seeds_set:
                q_to_target.setdefault(q1, (t, d1))
                virt_qs.add(q1)

            # Second greedy strip over ALL exact divisors `d2` (captures e.g. `216 * 9999 * q2`)
            if q1 >= 8 and de is not None and de.has(q1):
                continue
            ex2: list[tuple[float, int, int]] = []
            for d2 in cands:
                if d2 * 2 > q1:
                    continue
                if (q1 % d2) == 0:
                    ex2.append((d2.bit_length() - cost_map[d2] * 0.20, d2, q1 // d2))
            if ex2:
                ex2.sort(reverse=True)
                _, d2, q2 = ex2[0]
                if q2 >= 2 and _emit_def_closure(d2, defs_map, seeds_set, vl, add_edge_fn, w=4):
                    add_edge_fn("*", d2, q2, q1, w=4)
                    used_divs.append(d2)
                    if q2 >= 100 and d2 >= 16 and q2 not in seeds_set:
                        virt_qs.add(q2)
                        q_to_target.setdefault(q2, (q1, d2))

    # Cross-target nested divisor fold over `(targets U virt_qs)`:
    # Detect `qv = d_in * (node + r0) + r1` (captures e.g. `q_32 = 101 * (t_12 - 260) - 26`)
    all_anchors = sorted(set(ts) | virt_qs)
    for qv in sorted(virt_qs):
        if qv < 100:
            continue
        for anc in all_anchors:
            if anc >= qv or anc < 16:
                continue
            d_est = (qv + (anc >> 1)) // anc
            if d_est < 2 or d_est > 4096 or d_est not in cost_map or cost_map[d_est] > 6:
                continue
            diff = qv - d_est * anc
            if abs(diff) > d_est * 4096:
                continue
            r0 = iround_div(diff, d_est)
            r1 = diff - d_est * r0
            if abs(r0) <= 4096 and abs(r1) <= 256:
                mid = anc + r0
                if 0 < mid <= vl and d_est * mid <= vl:
                    if not _emit_def_closure(d_est, defs_map, seeds_set, vl, add_edge_fn, w=4):
                        continue
                    ok0 = (r0 == 0) or (abs(r0) in cost_map and _emit_def_closure(abs(r0), defs_map, seeds_set, vl, add_edge_fn, w=3))
                    ok1 = (r1 == 0) or (abs(r1) in cost_map and _emit_def_closure(abs(r1), defs_map, seeds_set, vl, add_edge_fn, w=3))
                    if ok0 and ok1:
                        if r0 != 0:
                            add_edge_fn("+" if r0 > 0 else "-", anc, abs(r0), mid, w=4)
                        else:
                            mid = anc
                        pr = d_est * mid
                        add_edge_fn("*", d_est, mid, pr, w=4)
                        if r1 != 0:
                            add_edge_fn("+" if r1 > 0 else "-", pr, abs(r1), qv, w=4)

    return sorted(virt_qs), q_to_target, sorted(set(used_divs))


def recursive_preadd_fold(
    root: int,
    mult: int,
    res: int,
    target: int,
    vl: int,
    cost_map: dict[int, int],
    defs_map: dict[int, tuple[str, int, int]],
    add_edge_fn,
    de=None,
    mc=None,
    *,
    max_depth: int = 3,
) -> Optional[list[tuple[str, int, int, int]]]:
    """
    Recursively fold `target == mult * root + res` through divisor chains of `mult` (`M = m_1 * m_2`):
      t = m_1 * (m_2 * (root + d_0) + d_1) + d_2
    minimizing residual magnitudes (`d_0, d_1, d_2`) and synthesizing small multipliers/offsets cleanly.
    Returns verified topological edge list or `None`.
    """
    if mult <= 1 or root <= 0 or target != mult * root + res or target > vl:
        return None

    def _small_edge_solve(val: int) -> Optional[list[tuple[str, int, int, int]]]:
        av = abs(val)
        if av == 0:
            return []
        if av in cost_map:
            ed_buf: list[tuple[str, int, int, int]] = []
            stk = [av]
            vis: set[int] = {s for s, c in cost_map.items() if c == 0}
            while stk:
                u = stk.pop()
                if u in vis:
                    continue
                sp = defs_map.get(u)
                if sp is None:
                    return None
                op, a, b = sp
                if apply_op(op, a, b, vl) != u:
                    return None
                vis.add(u)
                ed_buf.append((op, a, b, u))
                if a not in vis:
                    stk.append(a)
                if b not in vis and b != a:
                    stk.append(b)
            return ed_buf
        if de is not None and de.has(av):
            ed_buf = []
            stk = [av]
            vis = set(s for s, c in cost_map.items() if c == 0)
            for _ in range(48):
                if not stk:
                    return ed_buf
                u = stk.pop()
                if u in vis:
                    continue
                sp = de.get_dict_def(u)
                if sp is None:
                    return None
                op, a, b = sp
                if apply_op(op, a, b, vl) != u:
                    return None
                vis.add(u)
                ed_buf.append((op, a, b, u))
                if a not in vis:
                    stk.append(a)
                if b not in vis and b != a:
                    stk.append(b)
            return None
        if mc is not None:
            return mc.solve_target(av, max_steps=5, allow_anchor=False)
        return None

    best_seq: Optional[list[tuple[str, int, int, int]]] = None
    best_cost = 10**9

    def _dfs(cur_node: int, cur_m: int, cur_r: int, d_left: int) -> Optional[list[tuple[str, int, int, int]]]:
        if cur_m <= 1:
            if cur_node + cur_r != target and cur_m == 1:
                pass
            return [] if cur_r == 0 else None
        # Direct leaf `cur_m * cur_node + cur_r`
        seq_direct: Optional[list[tuple[str, int, int, int]]] = None
        em = _small_edge_solve(cur_m)
        if em is not None:
            pr = cur_m * cur_node
            if 0 < pr <= vl:
                if cur_r == 0:
                    seq_direct = em + [("*", cur_m, cur_node, pr)]
                else:
                    er = _small_edge_solve(cur_r)
                    if er is not None and 0 < pr + cur_r <= vl:
                        op_r = "+" if cur_r > 0 else "-"
                        seq_direct = em + er + [("*", cur_m, cur_node, pr), (op_r, pr, abs(cur_r), pr + cur_r)]
        best_here = seq_direct
        if d_left <= 0 or cur_m < 4 or abs(cur_r) < 4:
            return best_here

        # Try splitting `cur_m = outer * inner` (prefer balanced / small-cost divisors)
        lim = min(cur_m - 1, math.isqrt(cur_m))
        div_pairs: list[tuple[int, int]] = []
        for d in range(2, lim + 1):
            if (cur_m % d) == 0:
                div_pairs.append((d, cur_m // d))
                if d != cur_m // d:
                    div_pairs.append((cur_m // d, d))
        div_pairs.sort(key=lambda pr: (cost_map.get(pr[0], 4) + cost_map.get(pr[1], 4), pr[0]))

        for m_out, m_in in div_pairs[:10]:
            em_out = _small_edge_solve(m_out)
            if em_out is None:
                continue
            q_in = iround_div(cur_r, m_out)
            r_out = cur_r - m_out * q_in
            if q_in == 0:
                continue
            # Also try `m_in` inner recursion on `(cur_node, m_in, q_in)`
            inner_val = m_in * cur_node + q_in
            if inner_val <= 0 or inner_val > vl or m_out * inner_val > vl:
                continue
            sub_seq = _dfs(cur_node, m_in, q_in, d_left - 1)
            if sub_seq is None:
                continue
            cand_seq = list(em_out) + list(sub_seq) + [("*", m_out, inner_val, m_out * inner_val)]
            if r_out != 0:
                er_out = _small_edge_solve(r_out)
                if er_out is None:
                    continue
                cand_seq.extend(er_out)
                cand_seq.append(("+" if r_out > 0 else "-", m_out * inner_val, abs(r_out), m_out * inner_val + r_out))
            if best_here is None or len(cand_seq) < len(best_here):
                best_here = cand_seq
        return best_here

    res_seq = _dfs(root, mult, res, max_depth)
    if res_seq:
        for op, a, b, rv in res_seq:
            add_edge_fn(op, a, b, rv, w=4)
        best_seq = res_seq
        best_cost = len(res_seq)
    return best_seq if best_cost < 10**9 else None


def synthesize_vals_with_u(
    vals: list[int],
    de,
    mc,
    beam_spine: list[int],
    seeds_set: set[int],
    vl: int,
    add_edge_fn,
    *,
    defs_cache: Optional[dict[int, tuple[str, int, int]]] = None,
    max_beam_steps: int = 7,
    allow_beam: bool = True,
    deadline: Optional[float] = None,
    mc_steps: int = 5,
    max_mc_calls: int = 24,
) -> dict[int, bool]:
    """
    Multi-tier synthesizer tailored for `22–36b` extracted trunk roots, cofactors, and `<= 26b` chunks:
      1. `seeds_set` & precomputed `defs_cache` (`S_{<=3}`)
      2. Direct `DictEngine` (`U` + `D_local`) lookup
      3. **`U`-backed 1-hop `de.mitm_probe(val, beam_spine)`** (`a * q +- r`)
      4. C++17 `Mitm2Context(spine)` up to 6 steps
      5. Progressive `solve_value_beam_defs(..., use_univ=(de.univ_ctx is not None))`
    """
    from src.solvers.fast_engine import solve_value_beam_defs

    status: dict[int, bool] = {}
    missing_beam: list[int] = []
    seen_miss: set[int] = set()

    def _trace_de(v: int) -> bool:
        if v in seeds_set:
            return True
        if defs_cache and v in defs_cache:
            return _emit_def_closure(v, defs_cache, seeds_set, vl, add_edge_fn, w=3)
        if de is None or not de.has(v):
            return False
        stk = [v]
        vis: set[int] = set(seeds_set)
        local_e: list[tuple[str, int, int, int]] = []
        for _ in range(72):
            if not stk:
                for op, a, b, rv in local_e:
                    add_edge_fn(op, a, b, rv, w=2)
                return True
            u = stk.pop()
            if u in vis:
                continue
            sp = de.get_dict_def(u)
            if sp is None:
                return False
            op, a, b = sp
            if apply_op(op, a, b, vl) != u:
                return False
            vis.add(u)
            local_e.append((op, a, b, u))
            if a not in vis:
                stk.append(a)
            if b not in vis and b != a:
                stk.append(b)
        return False

    spine_set = set(beam_spine) | seeds_set
    uniq_vals: list[int] = []
    seen_u: set[int] = set()
    for raw_v in vals:
        v = int(raw_v)
        if v <= 0 or v > vl:
            status[v] = False
            continue
        if v not in seen_u:
            seen_u.add(v)
            uniq_vals.append(v)

    # Pass 1 (< 2ms): instant seeds / defs_cache / DictEngine (U + D_local) resolution
    unresolved: list[int] = []
    for v in uniq_vals:
        if _trace_de(v):
            status[v] = True
        else:
            unresolved.append(v)

    # Pass 2 & 3 (bounded by deadline & max_mc_calls): U-backed 1-hop MitM2 & C++ MitM2
    mc_used = 0
    for v in unresolved:
        if deadline is not None and time.monotonic() >= deadline:
            status.setdefault(v, False)
            continue
        if de is not None and 100 < v <= (1 << 38):
            mh = de.mitm_probe(v, beam_spine[:192], K=8, fast=True)
            hit_u = False
            for a, q, r, sgn, _ in mh:
                prod = int(a) * int(q)
                if prod <= 0 or prod > vl:
                    continue
                if _trace_de(int(a)) and _trace_de(int(q)):
                    if r == 0 and prod == v:
                        add_edge_fn("*", int(a), int(q), v, w=4)
                        hit_u = True
                        break
                    op_r = "+" if sgn == 1 else "-"
                    if r > 0 and apply_op(op_r, prod, int(r), vl) == v:
                        ok_r = _trace_de(int(r))
                        if not ok_r and mc is not None and int(r) <= (1 << 22) and mc_used < max_mc_calls:
                            if deadline is None or time.monotonic() < deadline:
                                sr = mc.solve_target(int(r), max_steps=4, allow_anchor=False)
                                mc_used += 1
                                if sr:
                                    for e in sr:
                                        add_edge_fn(*e, w=3)
                                    ok_r = True
                        if ok_r:
                            add_edge_fn("*", int(a), int(q), prod, w=3)
                            add_edge_fn(op_r, prod, int(r), v, w=3)
                            hit_u = True
                            break
            if hit_u:
                status[v] = True
                continue
        if mc is not None and v <= (1 << 28) and mc_used < max_mc_calls:
            if deadline is None or time.monotonic() < deadline:
                st_m = mc.solve_target(v, max_steps=min(5, int(mc_steps)), allow_anchor=False)
                mc_used += 1
                if st_m:
                    for e in st_m:
                        add_edge_fn(*e, w=3)
                    status[v] = True
                    continue
        if allow_beam and v <= (1 << 34) and v not in seen_miss:
            seen_miss.add(v)
            missing_beam.append(v)
        else:
            status[v] = False

    # Pass 4: batched solve_value_beam_defs (1-2 joint calls instead of 64 sequential misses)
    if missing_beam and allow_beam and (deadline is None or time.monotonic() < deadline):
        spine_b = sorted(spine_set)[:96]
        for off in range(0, min(24, len(missing_beam)), 12):
            if deadline is not None and time.monotonic() >= deadline:
                break
            chunk_b = missing_beam[off : off + 12]
            vb = solve_value_beam_defs(
                spine_b, chunk_b, vl,
                beam_w=192, max_steps=min(12, max(int(max_beam_steps) * 2, 10)),
                local_ctx=(de.ctx if de is not None else None),
                use_univ=(de is not None and de.univ_ctx is not None),
            )
            if vb:
                # Ensure any non-seed dependencies of vb (e.g. from U/D_local) have ancestor edges emitted!
                vb_ok: set[int] = set()
                for rv_b, (op_b, ba, bb) in vb.items():
                    if ba not in vb and not _trace_de(ba):
                        continue
                    if bb not in vb and not _trace_de(bb):
                        continue
                    add_edge_fn(op_b, ba, bb, rv_b, w=3)
                    vb_ok.add(rv_b)
                for rv in chunk_b:
                    status[rv] = rv in vb_ok
            else:
                for rv in chunk_b:
                    status[rv] = False
    for rv in missing_beam:
        status.setdefault(rv, False)
    return status


def pack_smooth_u_chunks(factors: list[tuple[int, int]], vl: int, max_chunk_bits: int = 26) -> list[int]:
    """
    Greedily bin-pack prime factors `[(p, e), ...]` into minimal chunks `<= (1 << max_chunk_bits)`
    so each chunk hits Host-RAM `U` / 1-hop MitM2 directly (`<= 2^26`, e.g. 2 chunks for 40–48b,
    3 chunks for 52–59b targets).
    """
    atoms: list[int] = []
    for p, e in factors:
        atoms.extend([int(p)] * int(e))
    atoms.sort(reverse=True)
    lim = min(int(vl), (1 << int(max_chunk_bits)) - 1)
    bins: list[int] = []
    for a in atoms:
        best_i = -1
        best_prod = 0
        for i, cur in enumerate(bins):
            nxt = cur * a
            if nxt <= lim and nxt > best_prod:
                best_prod = nxt
                best_i = i
        if best_i >= 0:
            bins[best_i] = best_prod
        else:
            bins.append(a)
    bins.sort(reverse=True)
    return bins


def balanced_factor_halves(factors: list[tuple[int, int]], vl: int) -> tuple[int, int]:
    """Partition `factors` into a balanced product pair `(a, b)` with `a * b == prod`."""
    atoms: list[int] = []
    for p, e in factors:
        pe = p ** e
        if pe <= (1 << 28):
            atoms.append(pe)
        else:
            atoms.extend([p] * e)
    atoms.sort(reverse=True)
    a, b = 1, 1
    for v in atoms:
        if a <= b and a * v <= vl:
            a *= v
        elif b * v <= vl:
            b *= v
        else:
            a *= v
    return (min(a, b), max(a, b))


def build_power_edges(
    base: int,
    exp: int,
    vl: int,
    out_edges: list[tuple[str, int, int, int]],
) -> Optional[int]:
    """Compute `base ** exp <= vl` via binary squaring, appending verified ValueOp edges."""
    if exp <= 0 or base <= 0 or base > vl:
        return None
    if exp == 1:
        return base
    if base == 1:
        return 1
    pows: dict[int, int] = {1: base}
    k = 1
    while (k << 1) <= exp:
        cur = pows[k]
        sq = apply_op("*", cur, cur, vl)
        if sq is None:
            return None
        out_edges.append(("*", cur, cur, sq))
        k <<= 1
        pows[k] = sq
    acc = 0
    bit = 1
    rem = exp
    while rem > 0:
        if rem & 1:
            pv = pows[bit]
            if acc == 0:
                acc = pv
            else:
                nxt = apply_op("*", acc, pv, vl)
                if nxt is None:
                    return None
                out_edges.append(("*", acc, pv, nxt))
                acc = nxt
        rem >>= 1
        bit <<= 1
    return acc if acc > 0 else None


def peel_smooth_and_shifted_targets(
    targets: list[int],
    de,
    mc,
    cost_map: dict[int, int],
    defs_map: dict[int, tuple[str, int, int]],
    beam_spine: list[int],
    seeds_set: set[int],
    vl: int,
    add_edge_fn,
    *,
    time_budget_s: float = 1.6,
) -> set[int]:
    """
    C++17 Montgomery-REDC Brent-Rho smooth & tiny-shift peel:
      - Factors `t` (`rho_cap=49152`) and `t + s` for `s` in `+- ([1..32] U low cost <= 2)` (`rho_cap=4096`).
      - Emits BOTH shared prime-power chains AND **`<= 26b` `U`-chunk bin-packed folds**,
        balanced 2-halves, and `(n // max_p) * max_p`.
    Returns set of targets covered by smooth/shifted factorizations.
    """
    from src.mitm2_engine import rb_factor_u64

    t0 = time.monotonic()
    shift_vals: set[int] = {0}
    for s in list(range(1, 33)) + sorted(v for v, c in cost_map.items() if c <= 2 and 1 <= v <= 144):
        shift_vals.add(s)
        shift_vals.add(-s)
    ordered_shifts = sorted(shift_vals, key=lambda x: (abs(x), 0 if x >= 0 else 1))

    chosen_peels: dict[int, list[tuple[int, list[tuple[int, int]]]]] = {}
    prime_need: Counter[int] = Counter()
    prime_pow_need: Counter[tuple[int, int]] = Counter()
    all_chunks_need: list[int] = []

    for t in targets:
        if (time.monotonic() - t0) > time_budget_s:
            break
        if t in seeds_set or t <= 16:
            continue
        best_sh: list[tuple[int, int, list[tuple[int, int]]]] = []
        f0, ok0 = rb_factor_u64(t, rho_cap=49152)
        if ok0 and f0:
            mp0 = f0[-1][0]
            if mp0 <= (1 << 32) or (de is not None and de.has(mp0)):
                chunks0 = pack_smooth_u_chunks(f0, vl, 26)
                sc0 = min(sum(e + (2 if p > 1000 else 1) for p, e in f0), len(chunks0) * 3)
                best_sh.append((sc0, 0, f0))
        if not best_sh or best_sh[0][0] > 7:
            for sh in ordered_shifts:
                if sh == 0 or (time.monotonic() - t0) > time_budget_s:
                    continue
                nc = t + sh
                if nc <= 1 or nc > vl:
                    continue
                f_s, ok_s = rb_factor_u64(nc, rho_cap=4096)
                if not ok_s or not f_s:
                    continue
                mps = f_s[-1][0]
                if mps <= (1 << 32) or (de is not None and de.has(mps)):
                    ch_s = pack_smooth_u_chunks(f_s, vl, 26)
                    sh_cost = cost_map.get(abs(sh), 2)
                    sc_s = sh_cost + 1 + min(sum(e + (2 if p > 1000 else 1) for p, e in f_s), len(ch_s) * 3)
                    best_sh.append((sc_s, sh, f_s))
                    if len(best_sh) >= 4:
                        best_sh.sort(key=lambda it: it[0])
                        del best_sh[3:]
        if best_sh:
            best_sh.sort(key=lambda it: it[0])
            chosen_peels[t] = [(sh, fl) for _, sh, fl in best_sh[:2]]
            for sh, fl in chosen_peels[t]:
                if sh != 0:
                    all_chunks_need.append(abs(sh))
                for c_u in pack_smooth_u_chunks(fl, vl, 26):
                    if c_u > 1:
                        all_chunks_need.append(c_u)
                ha, hb = balanced_factor_halves(fl, vl)
                if ha > 1:
                    all_chunks_need.append(ha)
                if hb > 1:
                    all_chunks_need.append(hb)
                if len(fl) >= 1 and fl[-1][0] > 1:
                    all_chunks_need.append(fl[-1][0])
                    cof = (t + sh) // fl[-1][0]
                    if 1 < cof <= (1 << 32) or (cof > 1 and de is not None and de.has(cof)):
                        all_chunks_need.append(cof)
                for p, e in fl:
                    prime_need[p] += 1
                    all_chunks_need.append(p)
                    if e >= 2:
                        prime_pow_need[(p, e)] += 1

    # Batch synthesize all distinct primes + <=26b U-chunks + balanced halves once (strictly bounded by time_budget_s)!
    ch_freq = Counter(all_chunks_need)
    uniq_chunks = sorted(
        ch_freq.keys(),
        key=lambda v: (-ch_freq[v], v.bit_length(), v),
    )
    synth_dl = t0 + max(0.25, float(time_budget_s))
    synth_ok = synthesize_vals_with_u(
        uniq_chunks,
        de, mc, beam_spine, seeds_set, vl, add_edge_fn,
        defs_cache=defs_map, max_beam_steps=7, allow_beam=True,
        deadline=synth_dl, mc_steps=4, max_mc_calls=20,
    )
    pow_cache: dict[tuple[int, int], int] = {}
    for p, e in sorted(prime_pow_need.keys()):
        if synth_ok.get(p):
            pe_l: list[tuple[str, int, int, int]] = []
            pv = build_power_edges(p, e, vl, pe_l)
            if pv is not None:
                for edge_u in pe_l:
                    add_edge_fn(*edge_u, w=3)
                pow_cache[(p, e)] = pv
                synth_ok[pv] = True

    peeled_set: set[int] = set()
    for t, sh_list in chosen_peels.items():
        t_done = False
        for sh, factors in sh_list:
            n_val = t + sh
            if n_val <= 1 or n_val > vl:
                continue
            if sh != 0 and not synth_ok.get(abs(sh), False):
                continue
            op_close = "-" if sh > 0 else "+"

            # Strategy 1: <= 26b U-chunk product fold (2–3 hops direct from U!)
            u_chunks = pack_smooth_u_chunks(factors, vl, 26)
            if u_chunks and all(synth_ok.get(c, False) for c in u_chunks):
                cur = u_chunks[0]
                ok_u = True
                for nxt in u_chunks[1:]:
                    pr = cur * nxt
                    if pr > vl:
                        ok_u = False
                        break
                    add_edge_fn("*", cur, nxt, pr, w=5)
                    cur = pr
                if ok_u and cur == n_val:
                    if sh != 0:
                        add_edge_fn(op_close, cur, abs(sh), t, w=5)
                    t_done = True

            # Strategy 2: balanced halves `n = ha * hb`
            ha, hb = balanced_factor_halves(factors, vl)
            if ha > 1 and hb > 1 and ha * hb == n_val and synth_ok.get(ha, False) and synth_ok.get(hb, False):
                add_edge_fn("*", ha, hb, n_val, w=4)
                if sh != 0:
                    add_edge_fn(op_close, n_val, abs(sh), t, w=4)
                t_done = True

            # Strategy 3: `(n // max_p) * max_p`
            max_p = factors[-1][0]
            cof = n_val // max_p
            if cof > 1 and cof * max_p == n_val and synth_ok.get(cof, False) and synth_ok.get(max_p, False):
                add_edge_fn("*", cof, max_p, n_val, w=4)
                if sh != 0:
                    add_edge_fn(op_close, n_val, abs(sh), t, w=4)
                t_done = True

            # Strategy 4: shared prime-power chain fold
            p_chunks: list[int] = []
            ok_p = True
            for p, e in factors:
                if not synth_ok.get(p, False):
                    ok_p = False
                    break
                if e == 1:
                    p_chunks.append(p)
                elif (p, e) in pow_cache:
                    p_chunks.append(pow_cache[(p, e)])
                else:
                    pe_l2: list[tuple[str, int, int, int]] = []
                    pv2 = build_power_edges(p, e, vl, pe_l2)
                    if pv2 is None:
                        ok_p = False
                        break
                    for edge_u in pe_l2:
                        add_edge_fn(*edge_u, w=3)
                    p_chunks.append(pv2)
            if ok_p and p_chunks:
                p_chunks.sort(key=lambda c: (-prime_need.get(c, 0), c))
                cur_p = p_chunks[0]
                for nxt_p in p_chunks[1:]:
                    pr_p = cur_p * nxt_p
                    if pr_p > vl:
                        cur_p = 0
                        break
                    add_edge_fn("*", cur_p, nxt_p, pr_p, w=3)
                    cur_p = pr_p
                if cur_p == n_val:
                    if sh != 0:
                        add_edge_fn(op_close, cur_p, abs(sh), t, w=3)
                    t_done = True
        if t_done:
            peeled_set.add(t)

    return peeled_set


def _iroot(n: int, k: int) -> int:
    """Return exact integer `floor(n ** (1 / k))` for `n >= 0, k >= 2`."""
    if n <= 1:
        return n
    if k == 2:
        return math.isqrt(n)
    lo, hi = 1, 1 << ((n.bit_length() + k - 1) // k + 1)
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if mid ** k <= n:
            lo = mid
        else:
            hi = mid - 1
    return lo


def peel_delta_poly_power(
    targets: list[int],
    de,
    mc,
    cost_map: dict[int, int],
    defs_map: dict[int, tuple[str, int, int]],
    beam_spine: list[int],
    seeds_set: set[int],
    vl: int,
    add_edge_fn,
) -> set[int]:
    """
    Stage 1B.2 (`DELTA + POLY + POWER`, < 50 ms CPU):
      - MST delta-chains across nearby targets (`0 < t_j - t_i <= 2^28`).
      - 2nd-order finite differences & small linear combinations (`a*t_i + b*t_j +- r = t_k`).
      - k-th power proximity (`c * m^k +- r`, `k in {2, 3, 4, 5}`, `c in [1..12]`).
    """
    ts = sorted(v for v in targets if v not in seeds_set and v > 0)
    if len(ts) < 2:
        return set()
    covered: set[int] = set()
    req_vals: set[int] = set()

    # 1. MST delta chains
    delta_freq: Counter[int] = Counter()
    delta_pairs: list[tuple[int, int, int]] = []
    for i in range(len(ts)):
        ti = ts[i]
        for j in range(i + 1, min(len(ts), i + 7)):
            d = ts[j] - ti
            if 0 < d <= (1 << 28):
                delta_freq[d] += 1
                delta_pairs.append((d, ti, ts[j]))
    top_deltas = sorted(
        delta_freq.keys(),
        key=lambda d: (0 if d in cost_map else 1, -delta_freq[d], d.bit_length()),
    )[:32]
    req_vals.update(top_deltas)

    # 2. Finite differences & small weighted linear relations `a * t_i + b * t_j +- r = t_k`
    raw_lin_by_t: dict[int, list[tuple[int, int, int, int, int, int]]] = defaultdict(list)
    coeffs = ((1, 1), (2, -1), (-1, 2), (2, 1), (1, 2), (3, -2), (-2, 3), (3, -1), (-1, 3))
    n_ts = len(ts)
    lim_lin = min(n_ts, 24)
    for i in range(lim_lin):
        ti = ts[i]
        for j in range(i + 1, min(n_ts, i + 10)):
            tj = ts[j]
            for a, b in coeffs:
                val = a * ti + b * tj
                if val <= 16 or val > vl:
                    continue
                for tk in ts:
                    if tk <= tj or tk == ti:
                        continue
                    r = tk - val
                    if abs(r) <= 4096:
                        raw_lin_by_t[tk].append((tk, a, ti, b, tj, r))
    lin_cands: list[tuple[int, int, int, int, int, int]] = []
    for tk, cl_l in raw_lin_by_t.items():
        cl_l.sort(key=lambda it: (0 if it[5] == 0 else 1, abs(it[5]), abs(it[1]) + abs(it[3])))
        for item in cl_l[:3]:
            _, a, _, b, _, r = item
            lin_cands.append(item)
            if r != 0:
                req_vals.add(abs(r))
            for cf in (abs(a), abs(b)):
                if cf >= 2:
                    req_vals.add(cf)

    # 3. k-th power proximity `c * m^k +- r` (k in {2, 3, 4, 5}, exact integer _iroot!)
    raw_pow_by_t: dict[int, list[tuple[int, int, int, int, int]]] = defaultdict(list)
    for tk in ts:
        if tk < 64:
            continue
        tol = max(16_384, tk >> 18)
        for k in (2, 3, 4, 5):
            if (1 << k) > tk:
                continue
            for c in (1, 2, 3, 4, 5, 6, 8, 9, 10, 12):
                q_c = tk // c
                if q_c < 9:
                    continue
                m0 = _iroot(q_c, k)
                for m in (m0, m0 + 1):
                    if m < 3:
                        continue
                    pk = m ** k
                    prod = c * pk
                    if prod > vl:
                        continue
                    r = tk - prod
                    if abs(r) <= tol:
                        raw_pow_by_t[tk].append((tk, c, m, k, r))
    pow_cands: list[tuple[int, int, int, int, int]] = []
    for tk, cp_l in raw_pow_by_t.items():
        cp_l.sort(key=lambda it: (0 if it[4] == 0 else 1, abs(it[4]), it[3], it[1]))
        for item in cp_l[:4]:
            _, c, m, _, r = item
            pow_cands.append(item)
            req_vals.add(m)
            if c >= 2:
                req_vals.add(c)
            if r != 0:
                req_vals.add(abs(r))

    if not req_vals:
        return covered

    dep_edges_map: dict[int, list[tuple[str, int, int, int, int]]] = defaultdict(list)

    def _stage_add(op: str, a: int, b: int, rv: int, w: int = 1) -> None:
        if rv in seeds_set or rv <= 0 or rv > vl or a <= 0 or b <= 0:
            return
        if apply_op(op, a, b, vl) != rv:
            return
        ed5 = (op, min(a, b) if op in ("+", "*") else a, max(a, b) if op in ("+", "*") else b, rv, int(w))
        lst = dep_edges_map[rv]
        if not any(x[:4] == ed5[:4] for x in lst):
            if len(lst) < 6:
                lst.append(ed5)
            elif int(w) > lst[-1][4]:
                lst[-1] = ed5
                lst.sort(key=lambda it: -it[4])

    synth_ok = synthesize_vals_with_u(
        sorted(req_vals), de, mc, beam_spine, seeds_set, vl, _stage_add,
        defs_cache=defs_map, max_beam_steps=6, allow_beam=(len(req_vals) <= 64),
    )

    def _trace_req(val: int) -> list[tuple[str, int, int, int, int]]:
        out: list[tuple[str, int, int, int, int]] = []
        vis: set[int] = set(seeds_set)
        stk = [val]
        while stk and len(out) < 16:
            u = stk.pop()
            if u in vis or u <= 0:
                continue
            vis.add(u)
            if u in defs_map:
                op, a, b = defs_map[u]
                if apply_op(op, a, b, vl) == u:
                    out.append((op, a, b, u, 2))
                    if a not in vis:
                        stk.append(a)
                    if b != a and b not in vis:
                        stk.append(b)
                continue
            lst = dep_edges_map.get(u)
            if lst:
                e0 = lst[0]
                out.append(e0)
                if e0[1] not in vis:
                    stk.append(e0[1])
                if e0[2] != e0[1] and e0[2] not in vis:
                    stk.append(e0[2])
        out.reverse()
        return out

    # Score candidate chains per target and emit at most top-16 lowest-cost edges/target (<= 512 total)
    cands_by_t: dict[int, list[tuple[int, int, list[tuple[str, int, int, int, int]]]]] = defaultdict(list)

    top_d_set = set(top_deltas)
    for d, ti, tj in delta_pairs:
        if d in top_d_set and synth_ok.get(d):
            d_tr = _trace_req(d)
            c_est = 1 + min(cost_map.get(d, 4), max(1, len(d_tr)))
            cands_by_t[tj].append((c_est, 1, d_tr + [("+", ti, d, tj, 3)]))
            cands_by_t[ti].append((c_est + 1, 2, d_tr + [("-", tj, d, ti, 2)]))

    for tk, a, ti, b, tj, r in lin_cands:
        if (r != 0 and not synth_ok.get(abs(r))) or (abs(a) >= 2 and not synth_ok.get(abs(a))) or (abs(b) >= 2 and not synth_ok.get(abs(b))):
            continue
        ta_v = ti if abs(a) == 1 else (abs(a) * ti)
        tb_v = tj if abs(b) == 1 else (abs(b) * tj)
        if ta_v <= 0 or tb_v <= 0 or ta_v > vl or tb_v > vl:
            continue
        chain: list[tuple[str, int, int, int, int]] = []
        if abs(a) >= 2:
            chain.extend(_trace_req(abs(a)))
            chain.append(("*", abs(a), ti, ta_v, 3))
        if abs(b) >= 2:
            chain.extend(_trace_req(abs(b)))
            chain.append(("*", abs(b), tj, tb_v, 3))
        if a > 0 and b > 0:
            comb = ta_v + tb_v
            if comb > vl:
                continue
            chain.append(("+", ta_v, tb_v, comb, 3))
        elif a > 0 and b < 0:
            if ta_v <= tb_v:
                continue
            comb = ta_v - tb_v
            chain.append(("-", ta_v, tb_v, comb, 3))
        else:
            if tb_v <= ta_v:
                continue
            comb = tb_v - ta_v
            chain.append(("-", tb_v, ta_v, comb, 3))
        if r == 0 and comb == tk:
            cands_by_t[tk].append((len(chain), 0, chain))
        elif r != 0 and comb + r == tk:
            chain.extend(_trace_req(abs(r)))
            chain.append(("+" if r > 0 else "-", comb, abs(r), tk, 3))
            cands_by_t[tk].append((len(chain), 1, chain))

    for tk, c, m, k, r in pow_cands:
        if not synth_ok.get(m) or (c >= 2 and not synth_ok.get(c)) or (r != 0 and not synth_ok.get(abs(r))):
            continue
        pe_l: list[tuple[str, int, int, int]] = []
        pk = build_power_edges(m, k, vl, pe_l)
        if pk is None:
            continue
        prod = pk if c == 1 else c * pk
        if prod > vl:
            continue
        chain = _trace_req(m) + [(op, aa, bb, rr, 3) for (op, aa, bb, rr) in pe_l]
        if c >= 2:
            chain.extend(_trace_req(c))
            chain.append(("*", c, pk, prod, 3))
        if r == 0 and prod == tk:
            cands_by_t[tk].append((len(chain), 0, chain))
        elif r != 0 and prod + r == tk:
            chain.extend(_trace_req(abs(r)))
            chain.append(("+" if r > 0 else "-", prod, abs(r), tk, 4))
            cands_by_t[tk].append((len(chain), 1, chain))

    global_emitted: set[tuple[str, int, int, int]] = set()
    max_total_edges = 512
    for tk in ts:
        if len(global_emitted) >= max_total_edges:
            break
        tcands = cands_by_t.get(tk)
        if not tcands:
            continue
        tcands.sort(key=lambda it: (it[0], it[1], len(it[2])))
        t_emitted: set[tuple[str, int, int, int]] = set()
        for _, _, chain in tcands:
            if len(t_emitted) >= 16 or len(global_emitted) >= max_total_edges:
                break
            valid_new: list[tuple[str, int, int, int, int]] = []
            for op, aa, bb, rr, ww in chain:
                key4 = (op, aa, bb, rr)
                if key4 in t_emitted:
                    continue
                if rr not in seeds_set and 0 < rr <= vl and apply_op(op, aa, bb, vl) == rr:
                    valid_new.append((op, aa, bb, rr, ww))
            if not valid_new:
                continue
            rem_t = 16 - len(t_emitted)
            rem_g = max_total_edges - len(global_emitted)
            if len(valid_new) > rem_t or len(valid_new) > rem_g:
                continue
            for op, aa, bb, rr, ww in valid_new:
                key4 = (op, aa, bb, rr)
                t_emitted.add(key4)
                if key4 not in global_emitted:
                    global_emitted.add(key4)
                    add_edge_fn(op, aa, bb, rr, w=ww)
            if any(x[3] == tk for x in valid_new):
                covered.add(tk)

    return covered


def compute_peeled_partition(
    targets: list[int],
    seeds_set: set[int],
    edges: list[tuple[str, int, int, int]],
    bl_targets: set[int],
    vl: int,
    *,
    time_budget_s: float = 0.85,
    threads: int = 1,
    strict_100k_rule: bool = True,
    edge_freq: Optional[Counter[tuple[str, int, int, int]]] = None,
) -> tuple[dict[int, tuple[str, int, int]], set[int], list[int], dict[int, float]]:
    """
    Solve compact CP-SAT cover over peeled edges and partition targets into:
      `(peeled_defs, peeled_certain, hard_targets, t_amort_costs)`.
    When `strict_100k_rule=True`, implements exact demand-gated escalation:
      T_hard = { t_i | uncovered OR (b_i <= 45 and c_i >= 7) OR (b_i >= 46 and c_i >= 8) }.
    """
    from src.recombiner import _solve_recombine_cpsat, prune_edges_ancestor_safe

    valid_edges = [e for e in edges if e[3] not in seeds_set and apply_op(e[0], e[1], e[2], vl) == e[3]]
    if not valid_edges:
        return {}, set(), list(targets), {}

    prod_edges: dict[int, list[tuple[str, int, int, int]]] = defaultdict(list)
    for e in dict.fromkeys(valid_edges):
        prod_edges[e[3]].append(e)

    depth_est: dict[int, int] = {s: 0 for s in seeds_set}
    cost_est: dict[int, int] = {s: 0 for s in seeds_set}
    for _ in range(28):
        changed = False
        for rv, elist in prod_edges.items():
            best_d = depth_est.get(rv, 10**9)
            best_c = cost_est.get(rv, 10**9)
            for _, a, b, _ in elist:
                da = depth_est.get(a)
                db = depth_est.get(b)
                if da is not None and db is not None:
                    cand_d = 1 + (da if da >= db else db)
                    if cand_d < best_d:
                        best_d = cand_d
                    cand_c = 1 + cost_est[a] + (0 if b == a else cost_est[b])
                    if cand_c < best_c:
                        best_c = cand_c
            if best_d < depth_est.get(rv, 10**9):
                depth_est[rv] = best_d
                changed = True
            if best_c < cost_est.get(rv, 10**9):
                cost_est[rv] = best_c
                changed = True
        if not changed:
            break

    reach_tgts = [t for t in targets if t in depth_est]
    if not reach_tgts:
        return {}, set(), list(targets), {}

    sub_edges = prune_edges_ancestor_safe(
        reach_tgts,
        seeds_set,
        valid_edges,
        edge_freq=edge_freq,
        priority_vals=set(reach_tgts) | bl_targets,
        max_edges=1800,
        vl=vl,
    )
    if not sub_edges:
        return {}, set(), list(targets), {}

    peeled_defs = _solve_recombine_cpsat(
        reach_tgts,
        seeds_set,
        sub_edges,
        10**9,
        num_workers=max(1, int(threads)),
        time_limit=max(0.35, float(time_budget_s)),
        max_cand_edges=1800,
    )
    if not peeled_defs:
        # Fallback: extract grounded minimal-depth DAG across sub_edges so partial peels never collapse to 0!
        best_e_sub: dict[int, tuple[str, int, int, int]] = {}
        sub_by_prod: dict[int, list[tuple[str, int, int, int]]] = defaultdict(list)
        for e in sub_edges:
            sub_by_prod[e[3]].append(e)
        for rv, elist in sub_by_prod.items():
            dr = depth_est.get(rv, 10**9)
            best_e_sub[rv] = min(
                elist,
                key=lambda e: (
                    0 if max(depth_est.get(e[1], 10**9), depth_est.get(e[2], 10**9)) < dr else 1,
                    cost_est.get(e[1], 10**6) + (0 if e[2] == e[1] else cost_est.get(e[2], 10**6)),
                    e,
                ),
            )
        peeled_defs = {}
        vis_g: set[int] = set(seeds_set)
        for t in reach_tgts:
            stk_g = [(t, 0)]
            vis_loc: set[int] = set()
            while stk_g:
                u, ph = stk_g.pop()
                if u in vis_g:
                    continue
                if ph == 0:
                    if u in vis_loc or u not in best_e_sub:
                        continue
                    vis_loc.add(u)
                    _, pa, pb, _ = best_e_sub[u]
                    stk_g.append((u, 1))
                    if pa not in vis_g and pa not in vis_loc:
                        stk_g.append((pa, 0))
                    if pb not in vis_g and pb != pa and pb not in vis_loc:
                        stk_g.append((pb, 0))
                else:
                    eu = best_e_sub.get(u)
                    if eu is not None:
                        vis_g.add(u)
                        peeled_defs[u] = (eu[0], eu[1], eu[2])
        if not peeled_defs:
            return {}, set(), list(targets), {}

    cone_map: dict[int, set[int]] = {}

    def _get_cone(u: int) -> set[int]:
        if u in seeds_set:
            return set()
        if u in cone_map:
            return cone_map[u]
        if u not in peeled_defs:
            return {u}
        _, a, b = peeled_defs[u]
        c = {u} | _get_cone(a)
        if b != a:
            c |= _get_cone(b)
        cone_map[u] = c
        return c

    node_users: Counter[int] = Counter()
    t_cones: dict[int, set[int]] = {}
    for t in reach_tgts:
        if t in peeled_defs:
            cn = _get_cone(t)
            t_cones[t] = cn
            for v in cn:
                node_users[v] += 1

    peeled_certain: set[int] = set()
    t_costs: dict[int, float] = {}
    for t in targets:
        if t not in t_cones:
            continue
        amort = sum(1.0 / float(max(1, node_users[v])) for v in t_cones[t])
        t_costs[t] = amort
        if strict_100k_rule:
            max_allow = 7.2 if t.bit_length() <= 45 else (8.5 if t in bl_targets else 7.8)
        else:
            bl_t = t.bit_length()
            if bl_t >= 54:
                max_allow = 15.5 if (t in bl_targets or bl_targets) else 13.0
            elif bl_t >= 46:
                max_allow = 13.5 if t in bl_targets else 12.6
            elif bl_t >= 34:
                max_allow = 11.8 if t in bl_targets else 11.4
            else:
                max_allow = 9.0 if (t in bl_targets or t <= (1 << 38)) else 8.6
        if amort <= max_allow:
            peeled_certain.add(t)

    hard_targets = [t for t in targets if t not in peeled_certain]
    if not strict_100k_rule and len(hard_targets) > 20 and t_costs:
        for t, amort in sorted(t_costs.items(), key=lambda it: it[1]):
            if t not in peeled_certain and amort <= 9.2:
                peeled_certain.add(t)
            if len(targets) - len(peeled_certain) <= 18:
                break
        hard_targets = [t for t in targets if t not in peeled_certain]

    return peeled_defs, peeled_certain, hard_targets, t_costs


def extract_compact_fixed_basis(
    peeled_defs: dict[int, tuple[str, int, int]],
    peeled_certain: set[int],
    seed_hubs: list[int],
    seeds_set: set[int],
    vl: int,
    max_nodes: int = 14,
) -> tuple[dict[int, tuple[str, int, int]], list[int]]:
    """
    Extract a strictly closed acyclic DAG sub-basis (`<= max_nodes` nodes above `seeds_set`)
    for absorption into `RB-SMitM` / `MID-40B-PEEL` (`<= 40`-node Resident Basis `B`).
    """
    if not peeled_defs:
        return {}, []
    usage: Counter[int] = Counter()
    for t in peeled_certain:
        stk = [t]
        vis: set[int] = set(seeds_set)
        while stk:
            u = stk.pop()
            if u in vis or u not in peeled_defs:
                continue
            vis.add(u)
            usage[u] += 1
            _, a, b = peeled_defs[u]
            stk.append(a)
            if b != a:
                stk.append(b)

    ranked_roots: list[int] = []
    seen_r: set[int] = set(seeds_set)
    for h in seed_hubs + [v for v, _ in usage.most_common(24)]:
        if h not in seen_r and h in peeled_defs and h <= min(vl, 1 << 36):
            seen_r.add(h)
            ranked_roots.append(h)

    fixed: dict[int, tuple[str, int, int]] = {}
    forced: list[int] = []
    for root in ranked_roots:
        if len(fixed) >= max_nodes:
            break
        stk = [(root, 0)]
        closure: list[tuple[int, str, int, int]] = []
        ok = True
        vis_local: set[int] = set(seeds_set) | set(fixed.keys())
        while stk:
            u, ph = stk.pop()
            if u in vis_local:
                continue
            if ph == 0:
                spec = peeled_defs.get(u)
                if spec is None or apply_op(spec[0], spec[1], spec[2], vl) != u:
                    ok = False
                    break
                stk.append((u, 1))
                if spec[1] not in vis_local:
                    stk.append((spec[1], 0))
                if spec[2] not in vis_local and spec[2] != spec[1]:
                    stk.append((spec[2], 0))
            else:
                if u not in vis_local:
                    vis_local.add(u)
                    op, a, b = peeled_defs[u]
                    closure.append((u, op, a, b))
        if ok and len(fixed) + len(closure) <= max_nodes:
            for rv, op, a, b in closure:
                fixed[rv] = (op, a, b)
            forced.append(root)
    return fixed, forced


def run_stage1b_peeling_cascade(
    puzzle: Puzzle,
    *,
    ram_gb: str | float = "auto",
    sa_threads: int = 1,
    time_budget_s: float = 3.8,
    extra_recipes: Optional[list[tuple[str, int, int, int]]] = None,
    audit: Optional[object] = None,
    out_diag: Optional[dict] = None,
) -> dict:
    """
    Unified `SANTA-100K` Stage 1B CPU Compositional Cascade (`<= 3.8s`, family-agnostic, zero GPU):
      Runs ONE shared `DictEngine` (`allow_univ=True`) across:
        1. `SEED-DIV-PEEL` (`S_{<=3..4} <= 10^6`)
        2. `DELTA + POLY + POWER` (MST deltas, finite diffs, linear relations, k-th powers)
        3. `SHD-BT` (latent rank-1 bilinear trunks + nested folding + Stage 0 Q-lifting)
        4. `MUL-RT v2` (CF rational trunks + joint anchors + pair bridges + recursive pre-add folding)
        5. `SHIFT-SMOOTH-UBIN` + `U` 1-hop root synthesis (`<= 26b` chunks, ungated from `use_gpu`)
        6. Fast greedy `_solve_u_mode` + `binary_shared` safety cover -> Stage 1B CP-SAT & `T_hard` audit.
    """
    from src.solvers.fast_engine import DictEngine
    from src.solvers.shared_bilinear import _recover_bilinear_trunks
    from src.solvers.dag_synthesizer import (
        _discover_latent_roots,
        _precompute_smooth_bpe,
        _discover_joint_trunks_and_anchors,
        _collect_target_pair_bridges,
        _solve_u_mode,
    )
    from src.solvers import binary_shared
    from src.mitm2_engine import Mitm2Context
    from src.sa_engine import extract_program_defs
    from src.recombiner import prune_edges_ancestor_safe

    t0 = time.monotonic()
    vl = int(puzzle.value_limit)
    seeds_set = {s for s in puzzle.seeds if 0 < s <= vl}
    targets = sorted(set(puzzle.targets) - seeds_set)
    eff_thr = max(1, int(sa_threads))
    if not targets:
        return {
            "best_prog": [],
            "var_progs": [[]],
            "edges": [],
            "peeled_defs": {},
            "peeled_certain": set(),
            "hard_targets": [],
            "spine_hubs": [],
            "fixed_defs": {},
            "forced_roots": [],
        }

    pool_edges: list[tuple[str, int, int, int]] = []
    edge_freq: Counter[tuple[str, int, int, int]] = Counter()
    var_progs: list[list[Instruction]] = []

    def _add_edge(op: str, a: int, b: int, rv: int, w: int = 1) -> None:
        if rv in seeds_set or rv <= 0 or rv > vl or a <= 0 or b <= 0:
            return
        if apply_op(op, a, b, vl) != rv:
            return
        ed = (op, min(a, b) if op in ("+", "*") else a, max(a, b) if op in ("+", "*") else b, rv)
        pool_edges.append(ed)
        edge_freq[ed] += w

    if audit is not None and getattr(audit, "latent_edges", None):
        for op, a, b, rv in getattr(audit, "latent_edges", ()):
            _add_edge(op, a, b, rv, w=2)
    if extra_recipes:
        for op, a, b, rv in extra_recipes[:4000]:
            _add_edge(op, a, b, rv, w=2)

    # 1. Stage 0 constant bank & exact/shifted divisor strip (emit closures lazily via used divisors)
    c_cost, c_defs, _ = build_seed_constant_bank(seeds_set, vl)

    de = DictEngine(puzzle, ram_gb=ram_gb, max_nodes=1_200_000, per_bucket=24_000)
    peeled_defs: dict[int, tuple[str, int, int]] = {}
    peeled_certain: set[int] = set()
    hard_targets: list[int] = list(targets)
    bl_targets: set[int] = set()
    bl_hubs: list[int] = []
    joint_hubs: list[int] = []
    latent_roots: list[int] = []
    best_prog: Optional[list[Instruction]] = None

    try:
        de.set_allow_univ(de.univ_ctx is not None)
        virt_qs, _, used_divs = strip_seed_divisors_peel(
            targets, seeds_set, vl, c_cost, c_defs, _add_edge, de=de,
        )
        virt_top = sorted(virt_qs, key=lambda q: (q.bit_length(), q))[:20]
        ext_targets = sorted(set(targets) | set(virt_top))

        # 2. Unconditional SHD-BT bilinear recovery on original `targets` + lifting onto `virt_top`
        bl_xs, bl_qmap, bl_matches = _recover_bilinear_trunks(targets, seeds_set, vl, max_k=5, max_m=12_000_000)
        tight_bl = sum(1 for t in targets if t in bl_matches and (bl_matches[t][1] <= 4096 or abs(bl_matches[t][2]) <= 65_536))
        req_bl_cov = max(4, len(targets) // 3) if len(targets) < 15 else max(5, len(targets) // 5)
        req_tight = max(3, len(targets) // 4) if len(targets) < 15 else max(4, len(targets) // 5)
        if len(targets) >= 15 and not (len(bl_xs) >= 2 and len(bl_matches) >= req_bl_cov and tight_bl >= req_tight):
            bl_xs, bl_qmap, bl_matches = _recover_bilinear_trunks(
                targets, seeds_set, vl, max_k=5, max_m=12_000_000, min_cov=5,
            )
            tight_bl = sum(1 for t in targets if t in bl_matches and (bl_matches[t][1] <= 4096 or abs(bl_matches[t][2]) <= 100_000))
        bl_hubs = list(bl_xs) + sorted(bl_qmap.values())
        if len(bl_xs) >= 2 and len(bl_matches) >= req_bl_cov and tight_bl >= req_tight:
            bl_targets = {t for t in bl_matches.keys() if t in set(targets)}
            for (ii, jj), qv in bl_qmap.items():
                if qv == bl_xs[ii] * bl_xs[jj] and qv <= vl:
                    _add_edge("*", bl_xs[ii], bl_xs[jj], qv, w=6)
            for qv in virt_top:
                if qv in bl_matches:
                    continue
                for pair, q_base in bl_qmap.items():
                    if qv * 2 < q_base:
                        continue
                    M = max(1, (qv + (q_base >> 1)) // q_base)
                    if M <= 4096 and M * q_base <= vl and abs(qv - M * q_base) <= 100_000:
                        bl_matches[qv] = (pair, M, qv - M * q_base)
                        break
        else:
            bl_xs, bl_qmap, bl_matches = [], {}, {}
            bl_hubs = []

        # 3. Unconditional MUL-RT v2 rational/affine trunks & anchors (bounded deadline!)
        latent_roots = _discover_latent_roots(ext_targets, vl)
        if audit is not None and getattr(audit, "latent_hubs", None):
            seen_lr = set(latent_roots)
            for lh in getattr(audit, "latent_hubs", ()):
                if lh not in seen_lr and 16 <= lh <= vl // 2:
                    seen_lr.add(lh)
                    latent_roots.append(lh)

        p1b_dl = t0 + min(1.4, float(time_budget_s) * 0.36)
        s_map = _precompute_smooth_bpe(ext_targets, de, deadline=t0 + min(0.55, float(time_budget_s) * 0.16))
        joint_hubs, trunk_recs, trunk_ops = _discover_joint_trunks_and_anchors(
            ext_targets, de, latent_roots, deadline=p1b_dl,
        )
        crec: dict[int, list[dict[int, tuple[str, int, int]]]] = defaultdict(list)
        for jt, rl in trunk_recs.items():
            crec[jt].extend(rl)
            for rd in rl[:4]:
                for rv, (op, a, b) in rd.items():
                    _add_edge(op, a, b, rv, w=3)
        if time.monotonic() < p1b_dl:
            _collect_target_pair_bridges(
                ext_targets, seeds_set, de, {}, crec, max_pairs=64, deadline=p1b_dl, max_synth_calls=40,
            )
        for cr_list in crec.values():
            for rd in cr_list[:4]:
                for rv, (op, a, b) in rd.items():
                    _add_edge(op, a, b, rv, w=3)
        for t in ext_targets:
            for op_seq in s_map.get(t, ())[:4]:
                for e in op_seq:
                    _add_edge(*e, w=2)
            for op_seq in trunk_ops.get(t, ())[:6]:
                for e in op_seq:
                    _add_edge(*e, w=3)

        c_small = {v for v, c in c_cost.items() if c <= 2 and v <= 512}
        small_basis = sorted(
            seeds_set
            | c_small
            | {v for v in de.D_sorted[:40] if 1 <= v <= 2048}
            | {h for h in (used_divs[:8] + bl_hubs[:8] + joint_hubs[:8] + latent_roots[:8]) if 1 < h <= vl}
        )[:96]

        with Mitm2Context(small_basis, vl, max_nodes=320_000) as mc_1b:
            # 4. DELTA + POLY + POWER (< 50 ms CPU)
            peel_delta_poly_power(
                targets, de, mc_1b, c_cost, c_defs, small_basis, seeds_set, vl, _add_edge,
            )

            # 5. Synthesize bilinear trunks, M==1 offsets, 22-36b extracted roots & Stage-0 quotients via U
            bl_m1_offs = [abs(rv_off) for _, mv, rv_off in bl_matches.values() if mv == 1 and rv_off != 0] if bl_matches else []
            mid_roots = sorted(
                set(bl_xs) | set(bl_m1_offs) | set(latent_roots) | set(joint_hubs) | set(virt_qs)
                | {v for v in ext_targets if v <= (1 << 36)}
            )[:80]
            bl_root_ok = synthesize_vals_with_u(
                mid_roots, de, mc_1b, small_basis, seeds_set, vl, _add_edge, defs_cache=c_defs,
                deadline=min(p1b_dl + 0.6, t0 + float(time_budget_s) * 0.55), mc_steps=4, max_mc_calls=18,
            )

            # Apply recursive multi-level pre-add folding on bilinear & multiplicative links
            if bl_matches:
                for tv, (pair, mv, rv_off) in bl_matches.items():
                    qv_b = bl_qmap[pair]
                    if mv == 1:
                        if rv_off == 0 and qv_b == tv:
                            continue
                        if bl_root_ok.get(abs(rv_off)) and apply_op("+" if rv_off > 0 else "-", qv_b, abs(rv_off), vl) == tv:
                            _add_edge("+" if rv_off > 0 else "-", qv_b, abs(rv_off), tv, w=5)
                    else:
                        recursive_preadd_fold(
                            qv_b, mv, rv_off, tv, vl, c_cost, c_defs, _add_edge, de=de, mc=mc_1b,
                        )
            anchor_nodes = sorted(set(ext_targets) | set(latent_roots) | set(joint_hubs))[:80]
            for b_val in anchor_nodes:
                if (time.monotonic() - t0) >= time_budget_s * 0.48:
                    break
                if b_val < 100:
                    continue
                for a_val in anchor_nodes:
                    if (time.monotonic() - t0) >= time_budget_s * 0.48:
                        break
                    if a_val >= b_val or a_val < 16:
                        continue
                    m_est = (b_val + (a_val >> 1)) // a_val
                    if 2 <= m_est <= 4096:
                        res = b_val - m_est * a_val
                        if abs(res) <= max(65_536 * m_est, b_val // 500):
                            recursive_preadd_fold(
                                a_val, m_est, res, b_val, vl, c_cost, c_defs, _add_edge,
                                de=de, mc=mc_1b, max_depth=3,
                            )

            # 6. SHIFT-SMOOTH-UBIN (Montgomery rb_factor_u64 + <=26b U-chunks, ungated from use_gpu)
            peel_smooth_and_shifted_targets(
                targets + [q for q in virt_qs if q > (1 << 24)][:12],
                de, mc_1b, c_cost, c_defs, small_basis, seeds_set, vl, _add_edge,
                time_budget_s=max(0.35, min(1.2, time_budget_s * 0.30)),
            )

        # 7. Fast greedy `_solve_u_mode` when bilinear clique doesn't dominate targets
        rem_u = float(time_budget_s) - (time.monotonic() - t0)
        if rem_u >= 0.7 and len(bl_targets) < max(10, len(targets) // 2):
            fast_p = _solve_u_mode(
                puzzle, de, allow_u=(de.univ_ctx is not None), compact_u=True,
                targets=targets, seeds_set=seeds_set, latent_roots=latent_roots + bl_hubs[:6],
                bidir_hubs=de.discover_bidir_hubs(targets, K=8),
                shared_muls=de.discover_shared_muls(targets, K=10),
                steiner_bridges=[], puzzle_aff=0.80,
                sa_threads=eff_thr, skip_internal_gpu=True,
                t_deadline=time.monotonic() + min(1.3, rem_u * 0.55),
            )
            if fast_p is not None and verify_program(puzzle, fast_p).valid:
                best_prog = fast_p
                var_progs.append(fast_p)
                d_fp = extract_program_defs(puzzle, fast_p)
                if d_fp:
                    for rv, (op, a, b) in d_fp.items():
                        _add_edge(op, a, b, rv, w=2)
    finally:
        de.close()

    # 7b. Run SHD-BT bilinear specialist when a verified bilinear trunk clique exists (`0599`, `0162`, `0217`)
    if len(bl_targets) >= max(5, len(targets) // 5):
        try:
            from src.solvers.shared_bilinear import solve_shared_bilinear_trunks
            sb_1b_diag: dict = {}
            rem_sb = float(time_budget_s) - (time.monotonic() - t0)
            sb_bud = min(2.6, max(1.2, max(rem_sb * 0.60, float(time_budget_s) * 0.45))) if len(bl_targets) >= max(10, len(targets) // 2) else min(1.5, max(0.8, rem_sb * 0.50))
            sb_p = solve_shared_bilinear_trunks(
                puzzle, ram_gb=ram_gb, sa_threads=eff_thr,
                time_budget_s=sb_bud, audit=audit,
                extra_recipes=pool_edges[:2500], out_diag=sb_1b_diag,
            )
            for op, a, b, rv in sb_1b_diag.get("pathway_edges") or ():
                _add_edge(op, a, b, rv, w=5)
            if sb_p is not None and verify_program(puzzle, sb_p).valid:
                var_progs.append(sb_p)
                if best_prog is None or len(sb_p) < len(best_prog):
                    best_prog = sb_p
                d_sb = extract_program_defs(puzzle, sb_p)
                if d_sb:
                    for rv, (op, a, b) in d_sb.items():
                        _add_edge(op, a, b, rv, w=5)
        except Exception:
            pass

    if best_prog is None or len(best_prog) > len(targets) * 12:
        try:
            bin_p = binary_shared.solve(puzzle)
            if bin_p is not None and verify_program(puzzle, bin_p).valid:
                var_progs.append(bin_p)
                if best_prog is None or len(bin_p) < len(best_prog):
                    best_prog = bin_p
                d_bn = extract_program_defs(puzzle, bin_p)
                if d_bn:
                    for rv, (op, a, b) in d_bn.items():
                        _add_edge(op, a, b, rv, w=1)
        except Exception:
            pass

    # Pruned Ancestor-Safe CP-SAT partition (`T_hard` vs `peeled_certain`)
    prio_1b = set(targets) | set(bl_hubs) | set(joint_hubs) | set(latent_roots) | set(virt_top)
    dedup_edges = prune_edges_ancestor_safe(
        targets, seeds_set, pool_edges,
        edge_freq=edge_freq,
        priority_vals=prio_1b,
        base_defs=(extract_program_defs(puzzle, best_prog) if best_prog else None),
        max_edges=2000,
        vl=vl,
    )

    peeled_defs, peeled_certain, hard_targets, t_costs = compute_peeled_partition(
        targets, seeds_set, dedup_edges, bl_targets, vl,
        time_budget_s=max(0.4, min(0.9, float(time_budget_s) * 0.25)),
        threads=eff_thr,
        strict_100k_rule=True,
    )
    if peeled_defs and all(t in peeled_defs or t in seeds_set for t in targets):
        try:
            c_trials_1b = 48 if len(peeled_defs) > 220 else 72
            c_bud_1b = min(0.85, max(0.35, float(time_budget_s) * 0.25))
            p_cp = remove_dead_ops(
                puzzle, compile_dag(puzzle, peeled_defs, n_trials=c_trials_1b, max_time_s=c_bud_1b, n_threads=eff_thr)
            )
            if p_cp and verify_program(puzzle, p_cp).valid:
                var_progs.append(p_cp)
                if best_prog is None or len(p_cp) < len(best_prog):
                    best_prog = p_cp
        except Exception as exc_1b:
            diag_warn("stage1b_compile", f"{puzzle.id} compile failed", exc_1b)

    spine_hubs = list(dict.fromkeys(
        bl_hubs[:8] + joint_hubs[:6] + latent_roots[:6]
        + [d for d in sorted(c_cost.keys(), key=lambda x: (c_cost[x], x))[:10]]
    ))
    fixed_defs, forced_roots = extract_compact_fixed_basis(
        peeled_defs, peeled_certain, spine_hubs, seeds_set, vl, max_nodes=14,
    )
    if out_diag is not None:
        out_diag.clear()
        out_diag.update({
            "stage1b_targets": len(targets),
            "stage1b_peeled": len(peeled_certain),
            "stage1b_hard": len(hard_targets),
            "stage1b_edges": len(dedup_edges),
            "stage1b_len": len(best_prog) if best_prog is not None else -1,
            "stage1b_dt_s": time.monotonic() - t0,
        })

    return {
        "best_prog": best_prog,
        "var_progs": var_progs,
        "edges": dedup_edges,
        "peeled_defs": peeled_defs,
        "peeled_certain": peeled_certain,
        "hard_targets": hard_targets,
        "spine_hubs": spine_hubs,
        "fixed_defs": fixed_defs,
        "forced_roots": forced_roots,
        "bl_targets": bl_targets,
        "t_costs": t_costs,
    }
