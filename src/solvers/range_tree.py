"""
src/solvers/range_tree.py
Range-Pruned Multi-Target Value-Decision Tree & Shared-Lattice Hub Search.

Addresses the core limitations of greedy per-target DAG synthesis on 30-60 bit puzzles:
  1. Range-bounded shared pivots (`10..36b` GCD/Gauss/shifted-prefix hubs with real bit saving),
  2. 2D Gauss / small-ratio inter-target bridges (`c2 * T_b = c1 * T_a +- r`),
  3. Differential + C99 joint cluster solving (`solve_value_beam_defs` up to 60b via delta trees),
  4. Best-First Branch-and-Bound Macro Decision Tree (`f(S) = g(S) + V*(S, T_rem)`) combined with
     full-pool surgical tail-cone compression (`cur_defs - private_cone(t)`) and amortized
     `cand_recipes` curation for global Steiner MILP (`_hypergraph_colgen`).
"""
from __future__ import annotations

import heapq
import math
import time
from collections import Counter, defaultdict
from typing import Callable, Optional

from src.utils import Puzzle

try:
    _ml_predict_rem = None
    from src.ml_tree_policy import predict_remaining_steps as _ml_predict_rem
except ImportError:
    _ml_predict_rem = None  # Overridden in bundled single-file mode if present


def _get_ml_value_fn(override_fn: Optional[Callable]) -> Optional[Callable]:
    if override_fn is not None:
        return override_fn
    if _ml_predict_rem is not None:
        return _ml_predict_rem
    g_fn = globals().get("predict_remaining_steps")
    return g_fn if callable(g_fn) else None


def _gauss_2d_reduce(a: int, b: int, max_coef: int = 20) -> list[tuple[int, int, int]]:
    """
    Fast bounded 2D Euclidean/Gauss lattice reduction on `(a, b)` with `0 < a < b`.
    Returns candidate short vectors `(abs_val, abs_c1, abs_c2)` such that
    `abs_val = |c1 * a - c2 * b|` with `1 <= max(|c1|, |c2|) <= max_coef`.
    """
    if a <= 0 or b <= a:
        return []
    out: list[tuple[int, int, int]] = []
    q0 = b // a
    for q in (q0, q0 + 1):
        if 1 <= q <= max_coef:
            rem = abs(b - q * a)
            if rem > 0:
                out.append((rem, q, 1))
    u0, u1, u2 = a, 1, 0
    v0, v1, v2 = b, 0, 1
    for _ in range(18):
        if u0 == 0 or v0 == 0:
            break
        if u0 > v0:
            u0, v0 = v0, u0
            u1, v1 = v1, u1
            u2, v2 = v2, u2
        mu = (v0 + (u0 >> 1)) // u0
        v0 = v0 - mu * u0
        v1 = v1 - mu * u1
        v2 = v2 - mu * u2
        av0 = abs(v0)
        mc = max(abs(v1), abs(v2))
        if 0 < av0 < a and 1 <= mc <= max_coef:
            out.append((av0, abs(v1), abs(v2)))
        if av0 >= u0:
            break
    out.sort(key=lambda x: (x[0], x[1] + x[2]))
    seen_r: set[tuple[int, int, int]] = set()
    uniq: list[tuple[int, int, int]] = []
    for item in out:
        if item not in seen_r:
            seen_r.add(item)
            uniq.append(item)
            if len(uniq) >= 4:
                break
    return uniq


def _extract_cone(
    target: int, defs: dict[int, tuple[str, int, int]], seeds_set: set[int]
) -> Optional[dict[int, tuple[str, int, int]]]:
    """Extract strictly valid acyclic transitive cone for `target` from `defs`."""
    if target in seeds_set:
        return {}
    if target not in defs:
        return None
    cone: dict[int, tuple[str, int, int]] = {}
    stk = [target]
    vis = set(seeds_set)
    in_deg_seen: set[int] = set()
    while stk:
        u = stk.pop()
        if u in vis:
            continue
        if u not in defs:
            return None
        vis.add(u)
        op, a, b = defs[u]
        cone[u] = (op, a, b)
        in_deg_seen.add(u)
        if a not in vis:
            stk.append(a)
        if b not in vis:
            stk.append(b)
    return cone


def _is_acyclic(defs: dict[int, tuple[str, int, int]], seeds_set: set[int]) -> bool:
    """Verify via Kahn's BFS that every node in `defs` evaluates cleanly from `seeds_set`."""
    if not defs:
        return True
    known = set(seeds_set)
    rem = dict(defs)
    progressed = True
    while rem and progressed:
        progressed = False
        ready = [k for k, (_, a, b) in rem.items() if a in known and b in known]
        if ready:
            progressed = True
            for k in ready:
                known.add(k)
                del rem[k]
    return not rem


def _compute_uses_and_priv_cones(
    defs: dict[int, tuple[str, int, int]], targets_set: set[int], seeds_set: set[int]
) -> tuple[Counter[int], dict[int, set[int]]]:
    """Count operand out-degrees across `defs` and return strictly private node set per target."""
    uses: Counter[int] = Counter()
    for _, a, b in defs.values():
        uses[a] += 1
        uses[b] += 1

    # Iterative private-ownership peel starting at each target t: a node u belongs uniquely
    # to target t's replaceable cone iff u != other_target and all users of u are in priv[t].
    priv_map: dict[int, set[int]] = {}
    users_of: dict[int, set[int]] = defaultdict(set)
    for node, (_, a, b) in defs.items():
        users_of[a].add(node)
        users_of[b].add(node)

    for t in targets_set:
        if t not in defs or t in seeds_set:
            continue
        priv: set[int] = {t}
        op_t, ta, tb = defs[t]
        cand_q = [ta, tb]
        while cand_q:
            u = cand_q.pop()
            if u in priv or u in seeds_set or u in targets_set or u not in defs:
                continue
            if all(usr in priv for usr in users_of[u]):
                priv.add(u)
                _, pa, pb = defs[u]
                cand_q.append(pa)
                cand_q.append(pb)
        priv_map[t] = priv
    return uses, priv_map


def discover_range_pivots(
    targets: list[int],
    seeds_set: set[int],
    de,
    active_defs: dict[int, tuple[str, int, int]],
    *,
    max_pivots: int = 24,
) -> list[tuple[int, float, list[int]]]:
    """
    Shorten 30-60 bit target ranges into high-leverage multi-target shared pivots:
      [(pivot_val, utility_score, helped_targets), ...]
    Enforces strict bit-compression bounds (`10 <= h.bit_length() <= 36`, real `raw_save >= 5`)
    so oversized 50+ bit hubs cannot outrank genuine shared 12-28b divisors/lattice trunks.
    """
    rem = sorted(t for t in targets if t not in seeds_set and t not in active_defs)
    if len(rem) < 2:
        return []

    vl = de.vl
    cand_targets: Counter[int] = Counter()
    cand_helped: dict[int, set[int]] = defaultdict(set)

    # 1. Pairwise differences, exact GCDs, and 2D Gauss lattice differences
    n_r = len(rem)
    for i in range(n_r):
        ti = rem[i]
        bl_i = ti.bit_length()
        for j in range(i + 1, min(n_r, i + 16)):
            tj = rem[j]
            diff = tj - ti
            if 16 < diff <= vl and diff not in seeds_set and diff.bit_length() <= 36:
                sv_bits = tj.bit_length() - diff.bit_length()
                if sv_bits >= 8:
                    cand_targets[diff] += sv_bits + (4 if de.has(diff) else 0)
                    cand_helped[diff].add(ti)
                    cand_helped[diff].add(tj)
            if ti > 256:
                g = math.gcd(ti, tj)
                if 256 < g <= vl and g < ti and g.bit_length() <= 38:
                    cand_targets[g] += g.bit_length() + 8
                    cand_helped[g].add(ti)
                    cand_helped[g].add(tj)
                for r_val, c1, c2 in _gauss_2d_reduce(ti, tj, max_coef=16):
                    if 64 < r_val <= vl and r_val.bit_length() <= min(36, bl_i - 8):
                        gain = (bl_i - r_val.bit_length()) - 2 * (c1.bit_length() + c2.bit_length())
                        if gain >= 5:
                            cand_targets[r_val] += gain + 3
                            cand_helped[r_val].add(ti)
                            cand_helped[r_val].add(tj)

    # 2. Shifted upper-bit trunks `(T >> s)` when >=2 targets share close prefix bands
    for shift in (12, 16, 20, 24, 28, 32):
        buckets: dict[int, list[int]] = defaultdict(list)
        for t in rem:
            if t.bit_length() > shift + 8:
                buckets[t >> shift].append(t)
        for pref, grp in buckets.items():
            if len(grp) >= 2 and 256 < pref <= vl and pref.bit_length() <= 38:
                cand_targets[pref] += 5 * len(grp) + pref.bit_length() // 3
                cand_helped[pref].update(grp)
        # Adjacent sorted shifted prefixes `(t >> shift)` capture near-prefix clusters even when exact collisions == 0
        if shift >= 28 and len(buckets) >= 2:
            sorted_prefs = sorted(buckets.items(), key=lambda kv: kv[0])
            for idx_p in range(len(sorted_prefs) - 1):
                pa, grp_a = sorted_prefs[idx_p]
                pb, grp_b = sorted_prefs[idx_p + 1]
                diff_p = pb - pa
                if 1024 <= pa <= vl and pa.bit_length() <= 36 and 0 < diff_p.bit_length() <= pb.bit_length() - 7:
                    sv_p = pb.bit_length() - diff_p.bit_length()
                    cand_targets[pa] += sv_p + 3
                    cand_helped[pa].update(grp_a)
                    cand_helped[pa].update(grp_b)

    # Harvest repeated 14..36b two-pointer factors cached across rem targets and split halves
    tp_cache = getattr(de, "_tp_cache", None)
    if tp_cache:
        has_u_rt = getattr(de, "univ_ctx", None) is not None
        tp_f_cnt: Counter[int] = Counter()
        tp_f_help: dict[int, set[int]] = defaultdict(set)
        for t in rem:
            q_checks = [t]
            for sh_q in (28, 30, 32):
                if t.bit_length() > sh_q + 8:
                    bp_q = 1 << sh_q
                    qv, rv = divmod(t, bp_q)
                    if rv > bp_q // 2 and (qv + 1) * bp_q <= vl:
                        qv += 1
                        rv = qv * bp_q - t
                    q_checks.extend((qv, rv))
            seen_f_t: set[int] = set()
            for qx in q_checks:
                for hit_tp in (tp_cache.get((qx, has_u_rt, True)) or tp_cache.get((qx, False, True)) or ())[:4]:
                    for fv in (hit_tp[0], hit_tp[1]):
                        if 14 <= fv.bit_length() <= 36 and fv not in seeds_set and fv not in seen_f_t:
                            seen_f_t.add(fv)
                            tp_f_cnt[fv] += 1
                            tp_f_help[fv].add(t)
        for fv, cnt_f in tp_f_cnt.most_common(24):
            if cnt_f >= 2:
                cand_targets[fv] += cnt_f * 4 + fv.bit_length() // 4
                cand_helped[fv].update(tp_f_help[fv])

    # 3. Evaluate mid-band anchors (`10..36` bits, or exact GCDs/small targets) by true bit compression
    anchor_pool: list[int] = [v for v, _ in cand_targets.most_common(36) if v >= 1024]
    for t in rem:
        if 12 <= t.bit_length() <= 36:
            anchor_pool.append(t)
    if active_defs:
        anchor_pool.extend(v for v in sorted(active_defs) if 12 <= v.bit_length() <= 34)[:24]
    if getattr(de, "scan_vals", None):
        sv_list = [v for v in de.scan_vals if 13 <= v.bit_length() <= 30]
        if sv_list:
            step = max(1, len(sv_list) // 48)
            anchor_pool.extend(sv_list[::step][:48])

    seen_a: set[int] = set()
    scored_pivots: list[tuple[int, float, list[int]]] = []
    for h in anchor_pool:
        h_bl = h.bit_length()
        if h < 1024 or h > vl or h_bl > 36 or h in seen_a or h in seeds_set or h in active_defs:
            continue
        seen_a.add(h)
        h_cost = max(1.0, float(de.lookup_cost(h))) if de.has(h) else max(3.0, h_bl / 3.2 + 2.0)

        helped: list[int] = []
        tot_save_bits = 0.0
        for t in rem:
            t_bl = t.bit_length()
            if h > t:
                if (h - t).bit_length() <= t_bl - 8:
                    helped.append(t)
                    tot_save_bits += float(t_bl - (h - t).bit_length())
                continue
            if (t - h).bit_length() <= t_bl - 8:
                helped.append(t)
                tot_save_bits += float(t_bl - (t - h).bit_length())
                continue
            q, r0 = divmod(t, h)
            r_best = r0 if r0 <= h - r0 else h - r0
            q_eff = q + (1 if h - r0 < r0 else 0)
            r_bl = r_best.bit_length() if r_best > 0 else 0
            q_bl = q_eff.bit_length() if q_eff > 1 else 0
            # Strict compression gate: product decomposition must shrink operand bit-sum substantially!
            raw_save = t_bl - (q_bl + (0 if r_best == 0 else r_bl + 2))
            if r_best == 0:
                bit_save = t_bl - q_bl + 6
            elif raw_save >= 5 or (q_eff <= 256 and r_bl <= t_bl - 10) or (r_best <= 8192 and r_bl <= h_bl - 5):
                d_bonus = 4 if (r_best <= 4096 or (r_best < (1 << 22) and de.has(r_best))) else 0
                if q_eff <= 4096 or (q_eff < (1 << 22) and de.has(q_eff)):
                    d_bonus += 4
                bit_save = max(0, raw_save) + d_bonus
            else:
                bit_save = 0
            if bit_save >= 6:
                helped.append(t)
                tot_save_bits += float(bit_save)

        if len(helped) >= 2 and tot_save_bits > 3.2 * h_cost:
            util = (tot_save_bits / 3.3) + 1.35 * len(helped) - h_cost
            if util > 2.5:
                scored_pivots.append((h, util, helped))

    for h, base_sc in cand_targets.most_common(max_pivots):
        if h not in seen_a and h.bit_length() <= 36 and len(cand_helped[h]) >= 2:
            util = float(base_sc) / 2.8 + 1.2 * len(cand_helped[h])
            scored_pivots.append((h, util, sorted(cand_helped[h])))

    scored_pivots.sort(key=lambda it: (-it[1], -len(it[2]), it[0]))
    return scored_pivots[:max_pivots]


def find_gauss_bridge_recipes(
    puzzle: Puzzle,
    active_defs: dict[int, tuple[str, int, int]],
    targets: list[int],
    de,
    seeds_set: set[int],
    synth_fn: Callable,
    cand_recipes: dict[int, list[dict[int, tuple[str, int, int]]]],
    *,
    puzzle_aff: float = 0.0,
    max_pairs: int = 24,
) -> list[tuple[int, int, dict[int, tuple[str, int, int]], int]]:
    """
    Discover strong 2D-Gauss / small-quotient bridges across targets `c2 * t_b = c1 * t_a +- r`:
    - Expresses `t_b` directly from `t_a` when `c1 * t_a <= vl` and `(c1, c2, r)` cuts bitlength by >=10 bits.
    - Injects valid transitive cones into `cand_recipes[t_b]` and returns sorted candidate bridge edges
      `[(t_a, t_b, full_bridge_cone, saved_bits), ...]`.
    """
    vl = puzzle.value_limit
    ts = sorted(t for t in targets if t not in seeds_set)
    if len(ts) < 2:
        return []

    raw_edges: list[tuple[int, int, int, int, int, int, str]] = []
    # Check both sorted neighbors and all pairs within max_coef=20 for strong bit reduction
    n_t = len(ts)
    for i in range(n_t):
        ti = ts[i]
        if ti < 1024:
            continue
        ti_bl = ti.bit_length()
        for j in range(i + 1, n_t):
            tj = ts[j]
            tj_bl = tj.bit_length()
            # Direct difference / small multiple c1*ti +- r
            q0 = tj // ti
            for q in (q0, q0 + 1):
                if 1 <= q <= 256 and q * ti <= vl:
                    if tj >= q * ti:
                        r, sgn = tj - q * ti, "+"
                    else:
                        r, sgn = q * ti - tj, "-"
                    if 0 <= r < (tj >> 8):
                        sv = tj_bl - (r.bit_length() if r > 0 else 0) - (0 if q == 1 else q.bit_length() + 1)
                        if sv >= 10:
                            raw_edges.append((sv, ti, tj, q, 1, r, sgn))
            # 2D Gauss reduction |c1*ti - c2*tj| = r
            for r_val, c1, c2 in _gauss_2d_reduce(ti, tj, max_coef=20):
                if c1 * ti <= vl and c2 * tj <= vl and r_val.bit_length() <= tj_bl - 10:
                    # tj = (c1 * ti +- r_val) / c2 (if divisible!)
                    if c1 * ti + r_val == c2 * tj:
                        sgn = "+"
                    elif c1 * ti >= r_val and c1 * ti - r_val == c2 * tj:
                        sgn = "-"
                    else:
                        continue
                    sv = tj_bl - r_val.bit_length() - (c1.bit_length() + c2.bit_length())
                    if sv >= 9:
                        raw_edges.append((sv, ti, tj, c1, c2, r_val, sgn))

    raw_edges.sort(key=lambda x: (-x[0], x[5], x[2]))
    pool_base = dict(active_defs)
    results: list[tuple[int, int, dict[int, tuple[str, int, int]], int]] = []
    seen_tb: Counter[int] = Counter()

    for sv, ta, tb, c1, c2, r_val, sgn in raw_edges:
        if len(results) >= max_pairs or seen_tb[tb] >= 2:
            continue
        cur_a = ta if c1 == 1 else c1 * ta
        mid_v = cur_a + r_val if sgn == "+" else cur_a - r_val
        if mid_v <= 0 or mid_v > vl or (r_val == 0 and c1 == 1 and c2 == 1):
            continue

        # Build compact incremental bridge delta rooted at {ta} | seeds_set (so <=24-node LNS & pre-beam never drop it)
        inc_work: dict[int, tuple[str, int, int]] = {}
        ok_inc = True
        for need in (c1, c2, r_val):
            if need <= 0 or need in inc_work or need in seeds_set:
                continue
            if need == 1:
                add_inc = synth_fn(
                    1, inc_work, sorted(set(inc_work.keys()) | seeds_set),
                    de, depth=0, enable_heavy=False, _in_bypass=True,
                )
            else:
                add_inc = synth_fn(
                    need, inc_work, sorted(set(inc_work.keys()) | seeds_set), de,
                    depth=(1 if need.bit_length() <= 28 else 0),
                    enable_heavy=False, _in_bypass=True, puzzle_aff=puzzle_aff,
                )
            if add_inc is None:
                ok_inc = False
                break
            inc_work.update(add_inc)
        inc_cone: Optional[dict[int, tuple[str, int, int]]] = None
        if ok_inc:
            inc_full = dict(inc_work)
            if c1 > 1 and cur_a not in inc_full and cur_a not in seeds_set:
                inc_full[cur_a] = ("*", c1, ta)
            if r_val > 0 and mid_v not in seeds_set and (c2 == 1 or mid_v not in inc_full):
                inc_full[mid_v] = (sgn, cur_a, r_val)
            if c2 > 1 and tb not in seeds_set:
                inc_full[tb] = ("/", mid_v, c2)
            ext_ic = _extract_cone(tb, inc_full, seeds_set | {ta})
            if ext_ic and ta not in ext_ic and len(ext_ic) <= 24 and _is_acyclic(ext_ic, seeds_set | {ta}):
                inc_cone = ext_ic
                cand_recipes.setdefault(tb, []).insert(0, inc_cone)

        cone_ta = _extract_cone(ta, pool_base, seeds_set)
        if cone_ta is None or tb in cone_ta:
            if inc_cone is not None:
                seen_tb[tb] += 1
                results.append((ta, tb, inc_cone, sv))
            continue
        work = dict(cone_ta)
        # Ensure ta's cone is present, then build c1, c2, r_val cleanly
        ok = True
        for need in (c1, c2, r_val):
            if need <= 1 or need in work or need in seeds_set:
                if need == 1 and 1 not in work and 1 not in seeds_set:
                    add1 = synth_fn(
                        1, work, sorted(set(work.keys()) | seeds_set),
                        de, depth=0, enable_heavy=False, _in_bypass=True,
                    )
                    if add1 is None:
                        ok = False
                        break
                    work.update(add1)
                continue
            add_n = synth_fn(
                need, work, sorted(set(work.keys()) | seeds_set), de,
                depth=(1 if need.bit_length() <= 28 else 0),
                enable_heavy=False, _in_bypass=True, puzzle_aff=puzzle_aff,
            )
            if add_n is None:
                ok = False
                break
            work.update(add_n)
        if not ok:
            if inc_cone is not None:
                seen_tb[tb] += 1
                results.append((ta, tb, inc_cone, sv))
            continue

        if c1 > 1 and cur_a not in work and cur_a not in seeds_set:
            work[cur_a] = ("*", c1, ta)
        if r_val > 0 and mid_v not in seeds_set:
            if c2 == 1 or mid_v not in work:
                work[mid_v] = (sgn, cur_a, r_val)
        if c2 > 1 and tb not in seeds_set:
            work[tb] = ("/", mid_v, c2)

        cone = _extract_cone(tb, work, seeds_set)
        if cone and _is_acyclic(cone, seeds_set):
            if inc_cone is None or len(cone) <= 28:
                cand_recipes.setdefault(tb, []).append(cone)
            seen_tb[tb] += 1
            results.append((ta, tb, cone, sv))
    return results


def find_lattice_3target_recipes(
    puzzle: Puzzle,
    active_defs: dict[int, tuple[str, int, int]],
    targets: list[int],
    de,
    seeds_set: set[int],
    synth_fn: Callable,
    cand_recipes: dict[int, list[dict[int, tuple[str, int, int]]]],
    *,
    puzzle_aff: float = 0.0,
    max_hits: int = 12,
) -> list[tuple[int, dict[int, tuple[str, int, int]], int]]:
    """
    Discover sparse 3-target small-coefficient integer lattice combinations:
    `t_c = c_a * t_a +- c_b * t_b +- r` (`1 <= c_a <= 3`, `1 <= |c_b| <= 3`) where `r`
    compresses `t_c` by >=14 bits (or `r == 0` / in `D/active`). Injects valid cones cleanly.
    """
    import bisect

    vl = puzzle.value_limit
    ts = sorted(t for t in targets if t not in seeds_set and t >= 1024)
    if len(ts) < 3:
        return []

    raw_cands: list[tuple[int, int, int, int, int, int, int]] = []
    coefs = (
        (1, 1), (1, -1), (2, 1), (2, -1), (1, 2), (1, -2),
        (3, 1), (3, -1), (1, 3), (1, -3), (2, 3), (3, 2),
    )
    n_t = len(ts)
    for i in range(n_t):
        ta = ts[i]
        for j in range(i + 1, n_t):
            tb = ts[j]
            for ca, cb in coefs:
                pa = ta * ca
                if pa <= 0 or pa > vl:
                    continue
                ab_cb = abs(cb)
                pb = tb * ab_cb
                if pb <= 0 or pb > vl:
                    continue
                comb_cands = [pa + pb] if cb > 0 else [pa - pb, pb - pa]
                for comb in comb_cands:
                    if comb <= 0 or comb > vl:
                        continue
                    idx = bisect.bisect_left(ts, comb)
                    for p_idx in (idx - 1, idx):
                        if 0 <= p_idx < n_t:
                            tc = ts[p_idx]
                            if tc == ta or tc == tb:
                                continue
                            r = comb - tc if comb >= tc else tc - comb
                            r_bl = r.bit_length() if r > 0 else 0
                            tc_bl = tc.bit_length()
                            sv = tc_bl - r_bl - (ca + ab_cb)
                            if r == 0 or r_bl <= tc_bl - 14 or (r < (1 << 22) and de.has(r) and sv >= 8):
                                if sv >= 10:
                                    # Encode sign bit for (pa - pb vs pb - pa): ca>0, cb>0 => +; else cb<0 means pa-pb, negative ca means pb-pa
                                    enc_ca = ca if (cb > 0 or comb == pa - pb) else -ca
                                    raw_cands.append((sv, ta, tb, tc, enc_ca, cb, r))

    if not raw_cands:
        return []
    raw_cands.sort(key=lambda x: (-x[0], x[6], x[3]))
    pool_base = dict(active_defs)
    out: list[tuple[int, dict[int, tuple[str, int, int]], int]] = []
    seen_tc: Counter[int] = Counter()

    for sv, ta, tb, tc, ca, cb, r in raw_cands:
        if len(out) >= max_hits or seen_tc[tc] >= 2:
            continue
        cone_a = _extract_cone(ta, pool_base, seeds_set)
        cone_b = _extract_cone(tb, pool_base, seeds_set)
        if not cone_a or not cone_b or tc in cone_a or tc in cone_b:
            continue
        work = dict(cone_a)
        work.update(cone_b)
        ab_ca = abs(ca)
        ab_cb = abs(cb)
        ok = True
        for need in (ab_ca, ab_cb, r):
            if need <= 1 or need in work or need in seeds_set:
                if need == 1 and 1 not in work and 1 not in seeds_set:
                    add1 = synth_fn(
                        1, work, sorted(set(work.keys()) | seeds_set),
                        de, depth=0, enable_heavy=False, _in_bypass=True,
                    )
                    if add1 is None:
                        ok = False
                        break
                    work.update(add1)
                continue
            add_n = synth_fn(
                need, work, sorted(set(work.keys()) | seeds_set), de,
                depth=1, enable_heavy=False, _in_bypass=True, puzzle_aff=puzzle_aff,
            )
            if add_n is None:
                ok = False
                break
            work.update(add_n)
        if not ok:
            continue

        pa = ta if ab_ca == 1 else ta * ab_ca
        if ab_ca > 1 and pa not in work and pa not in seeds_set:
            work[pa] = ("*", ta, ab_ca)
        pb = tb if ab_cb == 1 else tb * ab_cb
        if ab_cb > 1 and pb not in work and pb not in seeds_set:
            work[pb] = ("*", tb, ab_cb)
        if pa == pb:
            continue
        if cb > 0:
            comb = pa + pb
            op_c, op_l, op_r = "+", pa, pb
        elif ca < 0:
            if pb <= pa:
                continue
            comb = pb - pa
            op_c, op_l, op_r = "-", pb, pa
        else:
            if pa <= pb:
                continue
            comb = pa - pb
            op_c, op_l, op_r = "-", pa, pb
        if comb <= 0 or comb > vl:
            continue
        if comb not in work and comb not in seeds_set:
            work[comb] = (op_c, op_l, op_r)
        if r > 0 and tc not in seeds_set and tc != comb:
            if tc > comb:
                work[tc] = ("+", comb, r)
            else:
                work[tc] = ("-", comb, r)

        cone = _extract_cone(tc, work, seeds_set)
        if cone and _is_acyclic(cone, seeds_set):
            cand_recipes.setdefault(tc, []).append(cone)
            seen_tc[tc] += 1
            out.append((tc, cone, sv))
    return out


def find_cluster_vtree_recipes(
    puzzle: Puzzle,
    active_defs: dict[int, tuple[str, int, int]],
    rem_targets: list[int],
    de,
    seeds_set: set[int],
    *,
    max_clusters: int = 4,
    beam_w: int = 256,
) -> list[dict[int, tuple[str, int, int]]]:
    """
    Partition uncovered targets into tight bit/difference clusters and solve jointly via C99 `solve_value_beam_defs`:
      1. Direct multi-target C99 beam up to 44-bit targets (`vl < 2^60`),
      2. Differential Steiner delta clusters (`{t_i - t_0}` <= 30 bits) up to 60-bit targets,
         chaining cleanly off already-built or jointly synthesized anchors `t_0`.
    """
    if len(rem_targets) < 2 or puzzle.value_limit >= (1 << 62):
        return []
    from src.solvers.fast_engine import solve_value_beam_defs

    ts = sorted(rem_targets)
    act_sorted = sorted(set(active_defs.keys()) | seeds_set)
    if len(act_sorted) > 108:
        core = [v for v in act_sorted if v in seeds_set or v <= 4096]
        tail = [v for v in act_sorted if v > 4096]
        base_seeds = sorted(set(core[:44] + tail[-64:]))
    else:
        base_seeds = act_sorted
    base_seed_set = set(base_seeds)

    recipes: list[dict[int, tuple[str, int, int]]] = []

    # Part A: Direct C99 Value Beam for <= 44-bit tight clusters
    clusters: list[list[int]] = []
    used: set[int] = set()
    for i, t0 in enumerate(ts):
        if t0 in used or t0.bit_length() > 44:
            continue
        grp = [t0]
        bl0 = t0.bit_length()
        for t1 in ts[i + 1 :]:
            if t1 in used or t1.bit_length() > 44:
                continue
            if abs(t1.bit_length() - bl0) <= 4 or (t1 - grp[-1]).bit_length() <= 24:
                grp.append(t1)
                if len(grp) >= 8:
                    break
        if len(grp) >= 2:
            used.update(grp)
            clusters.append(grp)
        if len(clusters) >= max_clusters:
            break

    for grp in clusters:
        sub_vl = puzzle.value_limit
        fit_seeds = [s for s in base_seeds if s <= sub_vl]
        if not fit_seeds or len(fit_seeds) >= 120:
            continue
        defs_c = solve_value_beam_defs(
            fit_seeds, grp, sub_vl, beam_w=beam_w,
            max_steps=min(64, max(16, len(grp) * 7)),
            local_ctx=de.ctx, use_univ=(de.univ_ctx is not None),
        )
        if not defs_c:
            continue
        merged = dict(active_defs)
        ok_m = True
        for k_v, (op, a, b) in defs_c.items():
            if k_v in seeds_set:
                continue
            if (a not in seeds_set and a not in active_defs and a not in defs_c) or (
                b not in seeds_set and b not in active_defs and b not in defs_c
            ):
                ok_m = False
                break
            if k_v not in merged:
                merged[k_v] = (op, a, b)
        if ok_m and all(gt in merged or gt in base_seed_set for gt in grp):
            for gt in grp:
                cone = _extract_cone(gt, merged, seeds_set)
                if cone:
                    recipes.append(cone)

    # Part B: Differential close-pair / tight-band delta clusters for ANY bitlength up to 60b
    diff_groups: list[list[int]] = []
    d_used: set[int] = set()
    for i, t0 in enumerate(ts):
        if t0 in d_used:
            continue
        grp = [t0]
        for t1 in ts[i + 1 :]:
            if t1 in d_used:
                continue
            if (t1 - t0).bit_length() <= 28:
                grp.append(t1)
                if len(grp) >= 6:
                    break
        if len(grp) >= 3:
            d_used.update(grp)
            diff_groups.append(grp)
            if len(diff_groups) >= max_clusters:
                break

    for grp in diff_groups:
        anchor = grp[0]
        if anchor not in active_defs and anchor not in seeds_set:
            continue
        deltas = sorted(set(t - anchor for t in grp[1:] if (t - anchor) > 0))
        if not deltas:
            continue
        fit_seeds = [s for s in base_seeds if s <= puzzle.value_limit]
        if not fit_seeds or len(fit_seeds) >= 120:
            continue
        defs_d = solve_value_beam_defs(
            fit_seeds, deltas, puzzle.value_limit, beam_w=192,
            max_steps=min(48, max(12, len(deltas) * 6)),
            local_ctx=de.ctx, use_univ=(de.univ_ctx is not None),
        )
        if not defs_d:
            continue
        merged = dict(active_defs)
        ok_m = True
        for k_v, (op, a, b) in defs_d.items():
            if k_v in seeds_set:
                continue
            if (a not in seeds_set and a not in merged and a not in defs_d) or (
                b not in seeds_set and b not in merged and b not in defs_d
            ):
                ok_m = False
                break
            if k_v not in merged:
                merged[k_v] = (op, a, b)
        if ok_m:
            for ti in grp[1:]:
                di = ti - anchor
                if di in merged or di in seeds_set:
                    if ti not in merged or len(merged.get(ti, ())) == 0:
                        pass
                    merged_ti = dict(merged)
                    merged_ti[ti] = ("+", anchor, di)
                    cone = _extract_cone(ti, merged_ti, seeds_set)
                    if cone and _is_acyclic(cone, seeds_set):
                        recipes.append(cone)
    return recipes


def estimate_remaining_steps_steiner(
    rem_targets: list[int],
    active_defs: dict[int, tuple[str, int, int]],
    seeds_set: set[int],
    de,
) -> tuple[float, float]:
    """Fast Steiner-amortized remaining-steps estimate `lb, h_est` for uncovered targets."""
    if not rem_targets:
        return 0.0, 0.0
    pool = set(active_defs.keys()) | seeds_set
    pool_sorted = sorted(pool)
    n_rem = len(rem_targets)
    lb = float(n_rem)
    est = 0.0
    diff_credits = 0
    prev_t = None
    for t in sorted(rem_targets):
        if t in pool:
            continue
        t_bl = t.bit_length()
        if prev_t is not None and (t - prev_t).bit_length() <= 16:
            est += 2.6
            diff_credits += 1
            prev_t = t
            continue
        prev_t = t
        if de.has(t):
            est += min(float(de.lookup_cost(t)), t_bl / 3.5 + 1.5)
        else:
            best_c = max(2.0, t_bl / 3.3 + 2.0)
            for u in reversed(pool_sorted[-18:]):
                if u <= 1:
                    continue
                if u > t:
                    d_bl = (u - t).bit_length()
                    c_cand = 1.0 + (0.0 if (u - t) in pool else d_bl / 3.5 + 1.0)
                else:
                    q, r0 = divmod(t, u)
                    r = r0 if r0 <= u - r0 else u - r0
                    c_cand = 1.0 + (0.0 if r == 0 else (1.0 + (0.0 if r in pool else r.bit_length() / 3.5 + 1.0)))
                    if q > 1 and q not in pool:
                        c_cand += (de.lookup_cost(q) if de.has(q) else q.bit_length() / 3.5 + 1.2)
                if c_cand < best_c:
                    best_c = c_cand
            est += best_c
    if n_rem >= 6 and diff_credits == 0:
        est *= 0.94
    return lb, max(lb, est)


def _curate_cand_recipes(
    cand_recipes: dict[int, list[dict[int, tuple[str, int, int]]]],
    seeds_set: set[int],
    cap_per_target: int = 7,
) -> None:
    """
    Re-rank `cand_recipes[t]` in-place so shared-hub / Gauss-bridge cones with slightly larger
    standalone lengths are NOT evicted by `_hypergraph_colgen`'s `[:rec_cap]` cutoff.
    """
    node_freq: Counter[int] = Counter()
    for rlist in cand_recipes.values():
        seen_per_t: set[int] = set()
        for rmap in rlist:
            seen_per_t.update(rmap.keys())
        for u in seen_per_t:
            if u not in seeds_set:
                node_freq[u] += 1

    for t, rlist in list(cand_recipes.items()):
        if len(rlist) <= cap_per_target:
            continue
        uniq: list[dict[int, tuple[str, int, int]]] = []
        seen_sig: set[frozenset] = set()
        for rmap in rlist:
            sig = frozenset(rmap.keys())
            if sig not in seen_sig:
                seen_sig.add(sig)
                uniq.append(rmap)
        if len(uniq) <= cap_per_target:
            cand_recipes[t] = uniq
            continue
        by_len = sorted(uniq, key=lambda rm: len(rm))
        # Amortized cost subtracts credit for intermediate nodes heavily shared across target recipes
        by_amort = sorted(
            uniq,
            key=lambda rm: (
                sum(1.0 / min(6, max(1, node_freq[u])) for u in rm),
                len(rm),
            ),
        )
        kept: list[dict[int, tuple[str, int, int]]] = []
        kept_sigs: set[frozenset] = set()
        for src in (by_len[:5], by_amort[:2], by_len, by_amort):
            for rm in src:
                if len(kept) >= cap_per_target:
                    break
                sig = frozenset(rm.keys())
                if sig not in kept_sigs:
                    kept_sigs.add(sig)
                    kept.append(rm)
        cand_recipes[t] = kept


def macro_range_decision_tree(
    puzzle: Puzzle,
    targets: list[int],
    seeds_set: set[int],
    de,
    baseline_defs: dict[int, tuple[str, int, int]],
    cand_recipes: dict[int, list[dict[int, tuple[str, int, int]]]],
    synth_fn: Callable,
    *,
    ml_value_fn: Optional[Callable] = None,
    puzzle_aff: float = 0.0,
    time_budget: float = 2.6,
    beam_width: int = 5,
) -> Optional[dict[int, tuple[str, int, int]]]:
    """
    Range-Pruned Multi-Target Macro Decision Tree & Tail-Cone Surgical Compressor:
      1. Discovers 2D-Gauss inter-target bridges (`c2 * t_b = c1 * t_a +- r`) and injects valid recipes.
      2. Re-synthesizes costliest private target cones against the FULL live shared pool
         `best_defs \\ private_cone(t)` (catching shortcuts unavailable at Stage B start).
      3. Branches over top shared range pivots (`10..36b`) via Best-First Search evaluated with
         `f(S) = g(S) + V*(S, T_rem)` (ML policy/value model when available).
      4. Curates `cand_recipes` with amortized shared-hub priority before `_hypergraph_colgen`.
    """
    t_start = time.monotonic()
    req_targets = sorted(t for t in targets if t not in seeds_set)
    t_req_set = set(req_targets)
    if len(req_targets) < 6:
        return None

    active_ml_fn = _get_ml_value_fn(ml_value_fn)
    best_defs = dict(baseline_defs)
    best_len = len(best_defs)

    # Always preserve current baseline cones in cand_recipes before mutating/curating
    for tk in req_targets:
        cone_b = _extract_cone(tk, baseline_defs, seeds_set)
        if cone_b:
            cand_recipes.setdefault(tk, []).append(cone_b)

    def _add_valid_cone(t_key: int, cone_dict: Optional[dict[int, tuple[str, int, int]]], *, max_extra: int = 2) -> None:
        if not cone_dict or t_key not in cone_dict:
            return
        cur_list = cand_recipes.setdefault(t_key, [])
        sig = frozenset(cone_dict.keys())
        if any(frozenset(rm.keys()) == sig for rm in cur_list):
            return
        if cur_list:
            min_l = min(len(rm) for rm in cur_list)
            if len(cone_dict) > min_l + max_extra:
                return
        cur_list.append(cone_dict)

    def eval_rem(ad: dict[int, tuple[str, int, int]], rem_t: list[int]) -> tuple[float, float]:
        lb, h_st = estimate_remaining_steps_steiner(rem_t, ad, seeds_set, de)
        if active_ml_fn is not None:
            try:
                h_ml = float(active_ml_fn(ad, rem_t, seeds_set, de, puzzle_aff))
                if h_ml >= lb:
                    return lb, 0.55 * h_ml + 0.45 * h_st
            except Exception:
                pass
        return lb, h_st

    # Phase 1: 2D Gauss & Quotient Bridges + Sparse 3-Target Lattice + Tail Surgical Compression
    for _, tb_g, cone_g, _ in find_gauss_bridge_recipes(
        puzzle, best_defs, req_targets, de, seeds_set, synth_fn, {},
        puzzle_aff=puzzle_aff, max_pairs=20,
    ):
        _add_valid_cone(tb_g, cone_g, max_extra=2)
    for tc_l, cone_l, _ in find_lattice_3target_recipes(
        puzzle, best_defs, req_targets, de, seeds_set, synth_fn, {},
        puzzle_aff=puzzle_aff, max_hits=10,
    ):
        _add_valid_cone(tc_l, cone_l, max_extra=2)

    # Phase 1b: Shifted-30b Gauss bridges across upper halves of >=48b targets
    if len(req_targets) >= 6 and max(req_targets).bit_length() >= 48 and (1 << 30) in getattr(de, "powers", ()):
        bp30 = 1 << 30
        q_pairs: list[tuple[int, int, int, str]] = []
        for t_s in req_targets:
            if t_s.bit_length() >= 48:
                qt, rt = divmod(t_s, bp30)
                if rt > bp30 // 2 and (qt + 1) * bp30 <= puzzle.value_limit:
                    q_pairs.append((qt + 1, t_s, (qt + 1) * bp30 - t_s, "-"))
                else:
                    q_pairs.append((qt, t_s, rt, "+"))
        q_pairs.sort()
        g_added_sh = 0
        for ia in range(len(q_pairs)):
            if g_added_sh >= 8 or (time.monotonic() - t_start) > time_budget * 0.25:
                break
            qa, ta_s, _, _ = q_pairs[ia]
            if qa < 4096:
                continue
            for ib in range(ia + 1, min(len(q_pairs), ia + 10)):
                qb, tb_s, low_b, sgn_b = q_pairs[ib]
                for r_g, c1_g, c2_g in _gauss_2d_reduce(qa, qb, max_coef=16):
                    if c1_g * qa + r_g == c2_g * qb:
                        sg_q = "+"
                    elif c1_g * qa >= r_g and c1_g * qa - r_g == c2_g * qb:
                        sg_q = "-"
                    else:
                        continue
                    sv_q = qb.bit_length() - (r_g.bit_length() if r_g > 0 else 0) - (c1_g.bit_length() + c2_g.bit_length())
                    if sv_q < 9 or c1_g * qa > puzzle.value_limit:
                        continue
                    work_sh = synth_fn(qa, {}, sorted(seeds_set), de, depth=1, enable_heavy=False, puzzle_aff=puzzle_aff)
                    if not work_sh or len(work_sh) > 12:
                        continue
                    ok_sh = True
                    for nd_s in (c1_g, c2_g, r_g, low_b, bp30):
                        if nd_s > 0 and nd_s not in work_sh and nd_s not in seeds_set:
                            add_s = synth_fn(nd_s, work_sh, sorted(set(work_sh) | seeds_set), de, depth=1, enable_heavy=False, puzzle_aff=puzzle_aff)
                            if not add_s:
                                ok_sh = False
                                break
                            work_sh.update(add_s)
                    if not ok_sh:
                        continue
                    prod_a = qa if c1_g == 1 else c1_g * qa
                    if c1_g > 1 and prod_a not in work_sh and prod_a not in seeds_set:
                        work_sh[prod_a] = ("*", c1_g, qa)
                    mid_q = prod_a + r_g if sg_q == "+" else prod_a - r_g
                    if r_g > 0 and mid_q not in work_sh and mid_q not in seeds_set:
                        work_sh[mid_q] = (sg_q, prod_a, r_g)
                    if c2_g > 1 and qb not in work_sh and qb not in seeds_set:
                        work_sh[qb] = ("/", mid_q, c2_g)
                    shifted_qb = qb * bp30
                    if shifted_qb <= puzzle.value_limit and shifted_qb not in work_sh and shifted_qb not in seeds_set:
                        work_sh[shifted_qb] = ("*", qb, bp30)
                    if low_b == 0:
                        if tb_s not in work_sh:
                            work_sh[tb_s] = ("*", qb, bp30)
                    elif tb_s not in work_sh:
                        work_sh[tb_s] = (sgn_b, shifted_qb, low_b)
                    cone_sh = _extract_cone(tb_s, work_sh, seeds_set)
                    if cone_sh and len(cone_sh) <= 26 and _is_acyclic(cone_sh, seeds_set):
                        _add_valid_cone(tb_s, cone_sh, max_extra=3)
                        g_added_sh += 1
                        break

    for _pass in range(2):
        if (time.monotonic() - t_start) > time_budget * 0.42:
            break
        improved_pass = False
        _, priv_map = _compute_uses_and_priv_cones(best_defs, t_req_set, seeds_set)
        ranked_tails = sorted(
            ((len(priv), tk, priv) for tk, priv in priv_map.items() if len(priv) >= 6),
            reverse=True,
        )
        for old_sz, tk, priv_nodes in ranked_tails[:10]:
            if (time.monotonic() - t_start) > time_budget * 0.48:
                break
            base_wo = {k: v for k, v in best_defs.items() if k not in priv_nodes}
            base_sorted = sorted(set(base_wo.keys()) | seeds_set)
            add_new = synth_fn(
                tk, base_wo, base_sorted, de,
                depth=2, enable_heavy=True,
                rem_targets=req_targets, puzzle_aff=puzzle_aff,
            )
            if add_new is None:
                continue
            cand_d = dict(base_wo)
            cand_d.update(add_new)
            if tk in cand_d and all(t in cand_d or t in seeds_set for t in req_targets) and len(cand_d) < best_len:
                if _is_acyclic(cand_d, seeds_set):
                    best_defs = cand_d
                    best_len = len(cand_d)
                    improved_pass = True
                    _add_valid_cone(tk, _extract_cone(tk, best_defs, seeds_set), max_extra=4)
            elif add_new:
                cone_n = _extract_cone(tk, cand_d, seeds_set)
                if cone_n and _is_acyclic(cone_n, seeds_set):
                    _add_valid_cone(tk, cone_n, max_extra=0)
        if not improved_pass:
            break

    # Phase 2: Shared Range Pivot Discovery + Pivot-Amortized Cone Harvest & Rollouts
    pivots = discover_range_pivots(req_targets, seeds_set, de, {}, max_pivots=16)
    seed_states: list[tuple[dict[int, tuple[str, int, int]], list[int]]] = [({}, list(req_targets))]

    for h_val, util, helped in pivots[:5]:
        if (time.monotonic() - t_start) > time_budget * 0.72:
            break
        add_h = synth_fn(
            h_val, {}, sorted(seeds_set), de, depth=2, enable_heavy=True,
            rem_targets=req_targets, puzzle_aff=puzzle_aff,
        )
        if not add_h or len(add_h) > (12 if len(helped) >= 4 else 10):
            continue
        rem_after = [t for t in req_targets if t not in add_h]
        seed_states.append((dict(add_h), rem_after))

        # Build explicit shared-pivot quotient/remainder transitive cones
        for th in helped[:10]:
            if th in add_h or th in seeds_set:
                continue
            if h_val > th:
                diff_h = h_val - th
                add_d = synth_fn(
                    diff_h, add_h, sorted(set(add_h.keys()) | seeds_set), de,
                    depth=1, enable_heavy=False, rem_targets=helped, puzzle_aff=puzzle_aff,
                )
                if add_d is not None and th not in add_d:
                    tmp_d = dict(add_h)
                    tmp_d.update(add_d)
                    tmp_d[th] = ("-", h_val, diff_h)
                    cone = _extract_cone(th, tmp_d, seeds_set)
                    if cone and _is_acyclic(cone, seeds_set):
                        _add_valid_cone(th, cone, max_extra=2)
            else:
                q_h, r0_h = divmod(th, h_val)
                if h_val - r0_h < r0_h and h_val * (q_h + 1) <= puzzle.value_limit:
                    r_best, sgn_h, q_eff = h_val - r0_h, "-", q_h + 1
                else:
                    r_best, sgn_h, q_eff = r0_h, "+", q_h
                tmp_d = dict(add_h)
                ok_qh = True
                if q_eff > 1 and q_eff not in tmp_d and q_eff not in seeds_set:
                    add_q = synth_fn(
                        q_eff, tmp_d, sorted(set(tmp_d.keys()) | seeds_set), de,
                        depth=1, enable_heavy=False, rem_targets=helped, puzzle_aff=puzzle_aff,
                    )
                    if add_q is None:
                        ok_qh = False
                    else:
                        tmp_d.update(add_q)
                if ok_qh and r_best > 0 and r_best not in tmp_d and r_best not in seeds_set:
                    add_r = synth_fn(
                        r_best, tmp_d, sorted(set(tmp_d.keys()) | seeds_set), de,
                        depth=1, enable_heavy=False, rem_targets=helped, puzzle_aff=puzzle_aff,
                    )
                    if add_r is None:
                        ok_qh = False
                    else:
                        tmp_d.update(add_r)
                if ok_qh:
                    prod_v = h_val * q_eff
                    if prod_v <= puzzle.value_limit:
                        if q_eff > 1 and prod_v not in tmp_d and prod_v not in seeds_set:
                            tmp_d[prod_v] = ("*", h_val, q_eff)
                        if r_best == 0:
                            if th not in tmp_d:
                                tmp_d[th] = ("*", h_val, q_eff)
                        elif th not in tmp_d:
                            tmp_d[th] = (sgn_h, prod_v, r_best)
                        cone = _extract_cone(th, tmp_d, seeds_set)
                        if cone and _is_acyclic(cone, seeds_set):
                            _add_valid_cone(th, cone, max_extra=2)

    # Best-First Search rollouts over macro-root pivot cores using f(S) = g(S) + V*(S, T_rem)
    pq: list[tuple[float, int, int, dict[int, tuple[str, int, int]], list[int]]] = []
    uid = 0
    for st_defs, st_rem in seed_states:
        lb, h_est = eval_rem(st_defs, st_rem)
        if len(st_defs) + lb < best_len:
            heapq.heappush(pq, (float(len(st_defs)) + h_est, len(st_defs), uid, st_defs, st_rem))
            uid += 1

    expansions = 0
    while pq and expansions < beam_width and (time.monotonic() - t_start) < time_budget:
        _, g_cur, _, cur_d, rem_t = heapq.heappop(pq)
        expansions += 1
        if g_cur + len(rem_t) >= best_len:
            continue

        work_d = dict(cur_d)
        work_rem = list(rem_t)
        work_sorted = sorted(set(work_d.keys()) | seeds_set)
        aborted = False

        while work_rem:
            if (time.monotonic() - t_start) > time_budget * 1.1 or len(work_d) + len(work_rem) >= best_len:
                aborted = True
                break
            cands_t = work_rem[:3]
            if len(work_rem) > 4:
                cands_t.append(work_rem[len(work_rem) // 2])

            best_step = None
            best_f = 1e18
            for tc in cands_t:
                add_tc = synth_fn(
                    tc, work_d, work_sorted, de,
                    depth=(2 if len(work_rem) <= 6 else 1),
                    enable_heavy=(len(work_rem) <= 10),
                    rem_targets=work_rem, puzzle_aff=puzzle_aff,
                )
                if add_tc is None:
                    continue
                nd_len = len(work_d) + len(add_tc)
                hub_reuse = sum(1 for v in add_tc.values() for opd in (v[1], v[2]) if opd in work_d)
                if len(work_rem) <= 6:
                    f_val = float(nd_len + len(work_rem) - 1) - 0.15 * float(hub_reuse)
                elif active_ml_fn is not None:
                    rem_next = [x for x in work_rem if x != tc and x not in add_tc]
                    tmp_d = dict(work_d)
                    tmp_d.update(add_tc)
                    _, h_nx = eval_rem(tmp_d, rem_next)
                    f_val = float(nd_len) + h_nx - 0.18 * float(hub_reuse)
                else:
                    f_val = float(len(add_tc)) - 0.22 * float(hub_reuse) + 0.04 * float(tc.bit_length())
                if f_val < best_f:
                    best_f = f_val
                    best_step = (tc, add_tc)

            if best_step is None:
                tc0 = work_rem[0]
                add_fb = synth_fn(
                    tc0, work_d, work_sorted, de, depth=2, enable_heavy=True,
                    rem_targets=work_rem, puzzle_aff=puzzle_aff,
                )
                if add_fb is None:
                    aborted = True
                    break
                best_step = (tc0, add_fb)

            tc_chosen, add_chosen = best_step
            work_d.update(add_chosen)
            work_rem = [x for x in work_rem if x != tc_chosen and x not in work_d]
            work_sorted = sorted(set(work_d.keys()) | seeds_set)

        if not aborted and not work_rem and len(work_d) < best_len and _is_acyclic(work_d, seeds_set):
            best_defs = work_d
            best_len = len(work_d)
            for tk in req_targets:
                _add_valid_cone(tk, _extract_cone(tk, best_defs, seeds_set), max_extra=2)

    return best_defs if best_len < len(baseline_defs) else None
