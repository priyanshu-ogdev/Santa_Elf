"""
src/solvers/shared_bilinear.py
Bilinear-Trunk & Recursive Nested-Horner Specialist (`SHD-BT`) for `shared`
(and bilinear-structured `mixed`) puzzles.

Recovers latent low-rank trunk factors X_1..X_K forming outer products Q_ij = X_i * X_j,
extracts quotient multipliers M and residuals r (t_m = M * Q_ij + r), applies recursive
2-/3-factor nested pre-multiplication folding:
    t_m = m_1 * (m_2 * (Q_ij + d_0) + d_1) + d_2
maximizing shared multiplier & residual backbone reuse, and solves the reduced small-value
DAG jointly with Universal `U`, Value-Beam, MitM2, OR-Tools CP-SAT, and Depth-4 Cone LNS.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from typing import Optional

from src.utils import Instruction, Puzzle, apply_op, diag_warn, iround_div
from src.verifier import verify_program
from src.dag_compiler import compile_dag
from src.postpass import postprocess, remove_dead_ops


def _factor_small_m(n: int) -> list[tuple[int, int]]:
    """Return sorted factor pairs `(m1, m2)` with `2 <= m1 <= n // 2` cleanly for `n >= 4`."""
    if n < 4:
        return []
    pairs: list[tuple[int, int]] = []
    lim = min(n - 1, math.isqrt(n))
    for d in range(2, lim + 1):
        if (n % d) == 0:
            q = n // d
            pairs.append((d, q))
            if d != q:
                pairs.append((q, d))
    return pairs


def _factor_all_divisors(n: int, max_divs: int = 48) -> list[int]:
    """Return nontrivial divisors `2 <= d < n` of `n` (sorted ascending)."""
    if n < 4:
        return []
    lo: list[int] = []
    hi: list[int] = []
    lim = math.isqrt(n)
    for d in range(2, lim + 1):
        if (n % d) == 0:
            lo.append(d)
            if d != n // d:
                hi.append(n // d)
    divs = lo + hi[::-1]
    if len(divs) > max_divs:
        step = max(1, len(divs) // max_divs)
        divs = sorted(set(divs[:16] + divs[::step] + divs[-8:]))
    return divs


def _recover_bilinear_trunks(
    targets: list[int],
    seeds_set: set[int],
    vl: int,
    *,
    max_k: int = 5,
    max_m: int = 12_000_000,
    min_cov: Optional[int] = None,
) -> tuple[list[int], dict[tuple[int, int], int], dict[int, tuple[tuple[int, int], int, int]]]:
    """
    Stage 1 & 2: General Rank-1 Bilinear Trunk Recovery + Coordinate Polish + Match Extraction.
    Returns `(X_list, Q_map, matches)` where `matches[t] = ((i, j), M, r)` satisfies
    `t == M * Q_map[(i, j)] + r` with relative error `< 5e-4`.
    """
    ts = sorted(set(targets) - seeds_set)
    if len(ts) < 5 or vl < (1 << 20):
        return [], {}, {}

    # Candidate trunk scalars from integer square roots of bottom/mid targets & small-c quotients
    bot = ts[:min(18, len(ts))]
    raw_roots: set[int] = set()
    for t in bot:
        r1 = math.isqrt(t)
        if r1 > 100:
            raw_roots.add(r1)
        for c in (2, 3, 4, 5, 6, 8, 9, 10, 12, 16):
            if t // c >= 10_000:
                rc = math.isqrt((t + (c >> 1)) // c)
                if rc > 100:
                    raw_roots.add(rc)

    # Deduplicate close candidates and drop clear geometric-mean phantoms sqrt(xa * xb)
    diag_roots = sorted(
        x for x in raw_roots
        if any(abs(t - x * x) * 1000 <= t for t in bot)
    )
    if len(diag_roots) < 2:
        cand_list = sorted(raw_roots)
        pair_roots: set[int] = set(diag_roots)
        for i, xa in enumerate(cand_list):
            for xb in cand_list[i:]:
                pr = xa * xb
                if pr <= vl and any(abs(t - pr) * 2000 <= t for t in bot):
                    pair_roots.add(xa)
                    pair_roots.add(xb)
        diag_roots = sorted(pair_roots)
    if len(diag_roots) < 2:
        return [], {}, {}

    def _clean_trunk_pool(cands_in: list[int], extra_tight: list[int] = ()) -> list[int]:
        filt: list[int] = []
        for x in cands_in:
            if any(abs(x - y) <= max(6, x // 1000) for y in filt):
                continue
            if any(abs(x - k * y) <= max(10, x // 500) for y in filt for k in range(2, 20)):
                continue
            bx = min(
                range(max(2, x - 4), x + 5),
                key=lambda vx: min(abs(t - vx * vx) for t in bot),
            )
            filt.append(bx)
        cpool: list[int] = []
        for x in filt:
            is_gm = any(
                abs(xa * xb - x * x) * 500 <= x * x
                for i, xa in enumerate(filt)
                for xb in filt[i + 1 :]
                if xa != x and xb != x
            )
            if not is_gm:
                cpool.append(x)
        base_p = (cpool if len(cpool) >= 2 else filt)[:24]
        for ex in extra_tight:
            if ex not in base_p and not any(abs(ex - y) <= max(6, ex // 1000) for y in base_p):
                base_p.append(ex)
        return base_p[:28]

    pool = _clean_trunk_pool(diag_roots)

    req_min_cov = max(4, len(ts) // 3) if min_cov is None else max(3, int(min_cov))
    need_tight = (min_cov is not None)

    # Pre-filter pool via MDL Greedy Set Cover over K <= max_k trunks
    def _eval_trunk_set(xs: list[int]) -> tuple[float, dict[int, tuple[tuple[int, int], int, int]]]:
        qs = [
            ((i, j), xs[i] * xs[j])
            for i in range(len(xs))
            for j in range(i, len(xs))
            if xs[i] * xs[j] <= vl
        ]
        m_map: dict[int, tuple[tuple[int, int], int, int]] = {}
        score = 0.0
        for t in ts:
            best_t = None
            for pair, qv in qs:
                if t * 2 < qv:
                    continue
                M = max(1, (t + (qv >> 1)) // qv)
                if M > max_m or M * qv > vl + (t >> 3):
                    continue
                r = t - M * qv
                if need_tight and abs(r) > 200_000:
                    continue
                if abs(r) * 2000 > t:
                    continue
                if M > 1 and abs(r) > max(2_000_000, M * 32_768):
                    continue
                # Strongly reward true small-residual bilinear hits (`|r| <= 50,000`) over coarse ratios
                r_pen = 0.0 if r == 0 else (1.0 + max(0, abs(r).bit_length() - 2) * 0.40 + (9.0 if abs(r) > 65_536 else 0.0))
                cost_est = (
                    (0.0 if M == 1 else (1.5 + max(0, M.bit_length() - 2) * 0.45))
                    + r_pen
                )
                if best_t is None or cost_est < best_t[0]:
                    best_t = (cost_est, pair, M, r)
            if best_t is not None:
                m_map[t] = (best_t[1], best_t[2], best_t[3])
                score += max(0.5, 28.0 - best_t[0])
        # Penalize extra trunk setup cost so K stays minimal (e.g. K=3 vs K=6)
        score -= len(xs) * 4.5 + len(qs) * 0.4
        return score, m_map

    def _greedy_select_trunks(cand_pool: list[int]) -> tuple[list[int], int, float]:
        ch: list[int] = []
        b_cov = 0
        b_sc = -1e18
        for _ in range(max_k):
            b_nxt = None
            b_nxt_sc = b_sc
            b_nxt_cov = b_cov
            for cx in cand_pool:
                if cx in ch:
                    continue
                cand_xs = sorted(ch + [cx])
                sc_c, mm_c = _eval_trunk_set(cand_xs)
                if (len(mm_c) > b_cov and sc_c > b_sc - 2.0) or (len(mm_c) == b_cov and sc_c > b_nxt_sc + 0.5):
                    if len(mm_c) > b_nxt_cov or (len(mm_c) == b_nxt_cov and sc_c > b_nxt_sc):
                        b_nxt = cx
                        b_nxt_sc = sc_c
                        b_nxt_cov = len(mm_c)
            if b_nxt is None or (b_nxt_cov - b_cov <= 1 and b_nxt_sc <= b_sc):
                break
            ch.append(b_nxt)
            ch.sort()
            b_sc = b_nxt_sc
            b_cov = b_nxt_cov
            if b_cov == len(ts):
                break
        return ch, b_cov, b_sc

    chosen, best_cov_n, best_score = _greedy_select_trunks(pool)
    def _count_tight_hits(xs_chk: list[int]) -> int:
        if not xs_chk or len(xs_chk) < 2:
            return 0
        _, mm_chk = _eval_trunk_set(xs_chk)
        return sum(1 for (_, _, rv_c) in mm_chk.values() if abs(rv_c) <= 100_000)

    tight_ok = (not need_tight) or (_count_tight_hits(chosen) >= max(4, req_min_cov - 1))
    if len(chosen) < 2 or best_cov_n < req_min_cov or not tight_ok:
        # Tight off-diagonal fallback (`0217`-style clique: 1 exact square `x0^2 + r` + off-diag `x0*x1 + r`)
        tight_d = [
            x for x in pool
            if any(abs(t - x * x) <= 65_536 for t in bot)
        ]
        off_q: list[int] = []
        for x0 in tight_d[:4]:
            for t in bot[:16]:
                if t > x0 * 2:
                    q_off = iround_div(t, x0)
                    if x0 // 4 <= q_off <= x0 * 4 and abs(t - x0 * q_off) <= 65_536:
                        off_q.append(q_off)
        chosen, best_cov_n = [], 0
        if off_q:
            alt_pool = _clean_trunk_pool(diag_roots, extra_tight=sorted(set(off_q)))
            alt_ch, alt_cov, _ = _greedy_select_trunks(alt_pool)
            if len(alt_ch) >= 2 and alt_cov >= req_min_cov and ((not need_tight) or _count_tight_hits(alt_ch) >= max(4, req_min_cov - 1)):
                chosen, best_cov_n = alt_ch, alt_cov
        if len(chosen) < 2 or best_cov_n < req_min_cov:
            return [], {}, {}

    # Exact integer coordinate polish (`X_i in [X_i - 5 .. X_i + 5]`) minimizing aggregate |r| & boosting small factors
    for _pass in range(2):
        improved = False
        for idx_x in range(len(chosen)):
            base_val = chosen[idx_x]
            cur_cand_vals = sorted({max(2, base_val + d) for d in range(-5, 6)})
            best_vx = base_val
            best_obj = None
            for vx in cur_cand_vals:
                trial = list(chosen)
                trial[idx_x] = vx
                _, mm_t = _eval_trunk_set(trial)
                n_cov_t = len(mm_t)
                r_bits = sum(0 if rr == 0 else abs(rr).bit_length() for (_, _, rr) in mm_t.values())
                r_sum = sum(abs(rr) for (_, _, rr) in mm_t.values())
                obj = (-n_cov_t, r_bits, r_sum)
                if best_obj is None or obj < best_obj:
                    best_obj = obj
                    best_vx = vx
            if best_vx != base_val:
                chosen[idx_x] = best_vx
                improved = True
        if not improved:
            break

    chosen = sorted(set(chosen))
    _, final_matches = _eval_trunk_set(chosen)
    q_map = {
        (i, j): chosen[i] * chosen[j]
        for i in range(len(chosen))
        for j in range(i, len(chosen))
        if chosen[i] * chosen[j] <= vl
    }
    return chosen, q_map, final_matches


def solve_shared_bilinear_trunks(
    puzzle: Puzzle,
    *,
    ram_gb: str | float = "auto",
    sa_threads: int = 1,
    time_budget_s: float = 4.5,
    audit: Optional[object] = None,
    extra_recipes: Optional[list[tuple[str, int, int, int]]] = None,
    out_diag: Optional[dict] = None,
) -> Optional[list[Instruction]]:
    """
    Bilinear-Trunk & Nested-Horner Specialist (`SHD-BT`):
      1. Recovers minimal rank-1 bilinear basis `{X_1..X_K}` with coordinate polish.
      2. Extracts `t_m = M * Q_{ij} + r` and cross-target multipliers `t_m = k * t_n + r`.
      3. Recursively factors `M` (2- and 3-factor splits) preferring globally shared factors,
         evaluating nested pre-add folding `m_1 * (m_2 * (Q + d_0) + d_1) + d_2` vs flat post-add.
      4. Jointly synthesizes reduced small-integer backbone (`<= 22` bits) with `DictEngine` (`U`)
         + C99 `solve_value_beam_defs` + C++17 `Mitm2Context`, selects global DAG via CP-SAT,
         and polishes with Depth-4 Cone/Cluster LNS & Slack-SA.
    """
    from src.solvers.fast_engine import DictEngine, solve_value_beam_defs
    from src.solvers import binary_shared
    from src.solvers.algebraic_peel import (
        _emit_def_closure,
        build_seed_constant_bank,
        peel_smooth_and_shifted_targets,
        strip_seed_divisors_peel,
        synthesize_vals_with_u,
    )
    from src.solvers.dag_synthesizer import _solve_u_mode, _discover_joint_trunks_and_anchors
    from src.recombiner import _solve_recombine_cpsat, prune_edges_ancestor_safe, recombine_variants
    from src.sa_engine import extract_program_defs
    from src.mitm2_engine import Mitm2Context, mitm2_lns_optimize

    t0 = time.monotonic()
    vl = int(puzzle.value_limit)
    seeds_set = {s for s in puzzle.seeds if 0 < s <= vl}
    targets = sorted(set(puzzle.targets) - seeds_set)
    if len(targets) < 5 or vl < (1 << 20):
        return None

    eff_thr = max(1, int(sa_threads))
    pool_edges: list[tuple[str, int, int, int]] = []
    edge_freq: Counter[tuple[str, int, int, int]] = Counter()

    def _add_edge(op: str, a: int, b: int, rv: int, w: int = 1) -> None:
        if rv in seeds_set or rv <= 0 or rv > vl or a <= 0 or b <= 0:
            return
        if apply_op(op, a, b, vl) != rv:
            return
        ed = (op, min(a, b) if op in ("+", "*") else a, max(a, b) if op in ("+", "*") else b, rv)
        pool_edges.append(ed)
        edge_freq[ed] += w

    # Stage 0 (`SEED-DIV-PEEL`): extract cost <= 3..4 cyclotomic/seed divisors cleanly WITHOUT flooding raw 100%-covered bilinear cliques (`0599`)
    c_cost, c_defs, _ = build_seed_constant_bank(seeds_set, vl)
    strip_pool: list[tuple[str, int, int, int, int]] = []
    def _add_strip_edge(op: str, a: int, b: int, rv: int, w: int = 1) -> None:
        if rv in seeds_set or rv <= 0 or rv > vl or a <= 0 or b <= 0:
            return
        if apply_op(op, a, b, vl) == rv:
            strip_pool.append((op, min(a, b) if op in ("+", "*") else a, max(a, b) if op in ("+", "*") else b, rv, w))

    virt_qs, _, used_divs = strip_seed_divisors_peel(targets, seeds_set, vl, c_cost, c_defs, _add_strip_edge)

    # Recover bilinear trunks on raw `targets` AND merge shared-cyclotomic peeled targets (`0162` 101/9999)
    def _score_trunks(t_in: list[int]) -> tuple[int, int, list[int], dict[tuple[int, int], int], dict[int, tuple[tuple[int, int], int, int]]]:
        xs_c, qm_c, m_c = _recover_bilinear_trunks(t_in, seeds_set, vl)
        tc_c = sum(1 for tv in t_in if tv in m_c and (m_c[tv][1] <= 4096 or abs(m_c[tv][2]) <= 65_536))
        return tc_c, len(m_c), xs_c, qm_c, m_c

    tc_raw, _, X, q_map, matches = _score_trunks(targets)
    cycl_divs = sorted([d for d in set(used_divs) if d >= 100 and sum(1 for t in targets if t % d == 0) >= 2], reverse=True)
    if tc_raw < len(targets) - 2:
        for op, a, b, rv, w_s in strip_pool:
            _add_edge(op, a, b, rv, w=w_s)
    if cycl_divs and tc_raw < len(targets) - 4:
        cycl_map: dict[int, tuple[int, int]] = {}
        cycl_tgts: list[int] = []
        for t in targets:
            rep = t
            for d in cycl_divs:
                if t % d == 0 and (t // d) >= 10_000:
                    rep = t // d
                    cycl_map[rep] = (t, d)
                    break
            cycl_tgts.append(rep)
        tc_cy, len_cy, xs_cy, qm_cy, m_cy = _score_trunks(cycl_tgts)
        if xs_cy and (not X or tc_cy > tc_raw or (tc_cy == tc_raw and len_cy > len(matches))):
            X, q_map, matches = xs_cy, qm_cy, m_cy
            tc_raw = tc_cy
            for rep in list(matches.keys()):
                if rep in cycl_map:
                    orig_t, d_cy = cycl_map[rep]
                    _emit_def_closure(d_cy, c_defs, seeds_set, vl, _add_edge, w=5)
                    _add_edge("*", rep, d_cy, orig_t, w=6)
        elif xs_cy and tc_cy >= 4:
            idx_of = {vx: i for i, vx in enumerate(X)}
            added_rep = False
            for rep, (pair_c, mv_c, rv_c) in m_cy.items():
                orig_t, d_cy = cycl_map.get(rep, (rep, 0))
                if d_cy == 0 or rep in matches:
                    continue
                if orig_t in matches and abs(matches[orig_t][2]) <= max(100_000, abs(rv_c) * 4):
                    continue
                if orig_t in matches and abs(rv_c) <= 100_000:
                    del matches[orig_t]
                added_rep = True
                for k_i in pair_c:
                    vx = xs_cy[k_i]
                    if vx not in idx_of:
                        idx_of[vx] = len(X)
                        X.append(vx)
                ia, ib = idx_of[xs_cy[pair_c[0]]], idx_of[xs_cy[pair_c[1]]]
                np_pair = (ia, ib) if ia <= ib else (ib, ia)
                q_map.setdefault(np_pair, xs_cy[pair_c[0]] * xs_cy[pair_c[1]])
                matches[rep] = (np_pair, mv_c, rv_c)
                _emit_def_closure(d_cy, c_defs, seeds_set, vl, _add_edge, w=5)
                _add_edge("*", rep, d_cy, orig_t, w=6)
            if not added_rep:
                X = X[:len(idx_of)]

    tight_cov = sum(1 for tv, (_, Mv, rv) in matches.items() if Mv <= 4096 or abs(rv) <= 65_536)
    if not X or len(matches) < max(4, len(targets) // 3) or tight_cov < max(3, len(targets) // 4):
        if out_diag is not None:
            out_diag.clear()
            out_diag.update({"trunks_k": 0, "cov": 0, "targets": len(targets), "dt_s": time.monotonic() - t0})
        return None

    # Lift any stripped Stage-0 quotients `q = t // d` ONLY when raw targets didn't already get 100% covered!
    if len(matches) < len(targets):
        for qv in virt_qs:
            if qv in matches:
                continue
            best_q = None
            for pair, q_base in q_map.items():
                if qv * 2 < q_base:
                    continue
                M = max(1, (qv + (q_base >> 1)) // q_base)
                if M > 4096 or M * q_base > vl:
                    continue
                r = qv - M * q_base
                if abs(r) <= 100_000 and (best_q is None or abs(r) + M.bit_length() * 8 < best_q[0]):
                    best_q = (abs(r) + M.bit_length() * 8, pair, M, r)
            if best_q is not None:
                matches[qv] = (best_q[1], best_q[2], best_q[3])

    ext_targets = sorted(set(targets) | (set(sorted(virt_qs)[:24]) if len(matches) < len(targets) else set()))
    small_reqs: set[int] = (
        {x for x in X if x not in seeds_set}
        | ({v for v in used_divs if v not in seeds_set} if len(matches) < len(targets) else set())
        | ({q for q in virt_qs if q not in seeds_set and q <= (1 << 34)} if len(matches) < len(targets) else set())
    )

    # Emit Q_ij = X_i * X_j products
    for (i, j), qv in q_map.items():
        _add_edge("*", X[i], X[j], qv, w=6)

    # Precompute multiplier factor frequencies AND intra-multiplier DAG chains (`2162370 = 735 * 2942`, `2942 = 2940 + 2`)
    m_vals = sorted({M for (_, M, _) in matches.values() if M >= 2})
    factor_freq: Counter[int] = Counter()
    divs_by_m: dict[int, list[int]] = {}
    for _, (_, M, _) in matches.items():
        if M < 2:
            continue
        ds = divs_by_m.get(M)
        if ds is None:
            ds = _factor_all_divisors(M, max_divs=48)
            divs_by_m[M] = ds
        for d in ds:
            if d <= 50_000:
                factor_freq[d] += 1
        if M <= 50_000:
            factor_freq[M] += 2

    m_small_seeds = sorted(set(m_vals) | seeds_set)
    for idx_mb, mb in enumerate(m_vals):
        # Product of two smaller multipliers in m_vals (`2162370 = 735 * 2942`)
        for ma in m_vals[:idx_mb]:
            if mb % ma == 0:
                mcof = mb // ma
                _add_edge("*", ma, mcof, mb, w=7)
                if mcof not in seeds_set:
                    small_reqs.add(mcof)
        # Affine chain from any smaller multiplier/seed (`2942 = 2940 + 2`, `1076772 = 366 * 2942`, `671610 = 915 * 734`)
        for ma in m_small_seeds:
            if ma >= mb or ma < 4:
                continue
            k_m = (mb + (ma >> 1)) // ma
            if 1 <= k_m <= 2048:
                r_m = mb - k_m * ma
                if abs(r_m) <= 64 and apply_op("*", k_m, ma, vl) is not None:
                    base_p = ma if k_m == 1 else k_m * ma
                    if k_m > 1:
                        _add_edge("*", k_m, ma, base_p, w=6)
                        if k_m not in seeds_set:
                            small_reqs.add(k_m)
                    if r_m == 0:
                        if k_m > 1:
                            _add_edge("*", k_m, ma, mb, w=7)
                    else:
                        op_m = "+" if r_m > 0 else "-"
                        if apply_op(op_m, base_p, abs(r_m), vl) == mb:
                            _add_edge(op_m, base_p, abs(r_m), mb, w=6)
                            if abs(r_m) not in seeds_set:
                                small_reqs.add(abs(r_m))
        if mb not in seeds_set:
            small_reqs.add(mb)

    def _small_pen(v: int) -> float:
        av = abs(v)
        if av == 0 or av in seeds_set:
            return 0.0
        if av in factor_freq and factor_freq[av] >= 2:
            return 0.6 + av.bit_length() * 0.12
        return 1.2 + av.bit_length() * 0.45

    # Stage 3: Recursive 2- and 3-Factor Pre-Multiplication Folding & Direct Target-to-Target Links
    for t_m, (pair, M, r) in matches.items():
        qv = q_map[pair]
        if M == 1:
            if r == 0:
                _add_edge("*", X[pair[0]], X[pair[1]], t_m, w=8)
            else:
                ar = abs(r)
                op_r = "+" if r > 0 else "-"
                if op_r != "-" or qv > ar:
                    _add_edge(op_r, qv, ar, t_m, w=6)
                    if ar <= (1 << 28):
                        small_reqs.add(ar)
            continue

        cands_folded: list[tuple[float, list[tuple[str, int, int, int]], set[int]]] = []
        # Option A: Direct post-add `M * qv +- r` (plus `M * (qv + d0) + rem` quotient split for large r!)
        if M * qv <= vl:
            eds_a: list[tuple[str, int, int, int]] = [("*", qv, M, M * qv)]
            reqs_a: set[int] = {M}
            ok_a = True
            if r != 0:
                ar = abs(r)
                op_a = "+" if r > 0 else "-"
                if op_a == "-" and M * qv <= ar:
                    ok_a = False
                else:
                    eds_a.append((op_a, M * qv, ar, t_m))
                    if ar <= (1 << 28):
                        reqs_a.add(ar)
            if ok_a:
                cands_folded.append((_small_pen(M) + (_small_pen(r) if r != 0 else 0.0), eds_a, reqs_a))
        if r != 0 and abs(r) > 64:
            d0_q = iround_div(r, M)
            rem_q = r - M * d0_q
            in_q = qv + d0_q
            if d0_q != 0 and 0 < in_q <= vl and M * in_q <= vl and abs(d0_q) <= (1 << 20):
                eds_q: list[tuple[str, int, int, int]] = [
                    ("+" if d0_q > 0 else "-", qv, abs(d0_q), in_q),
                    ("*", in_q, M, M * in_q),
                ]
                reqs_q: set[int] = {M, abs(d0_q)}
                ok_q = True
                if rem_q != 0:
                    op_rq = "+" if rem_q > 0 else "-"
                    if op_rq == "-" and M * in_q <= abs(rem_q):
                        ok_q = False
                    else:
                        eds_q.append((op_rq, M * in_q, abs(rem_q), t_m))
                        if abs(rem_q) <= (1 << 28):
                            reqs_q.add(abs(rem_q))
                if ok_q:
                    cands_folded.append((sum(_small_pen(v) for v in reqs_q) + 0.25 * len(eds_q), eds_q, reqs_q))

        # Option B: 2-factor splits `M = m1 * m2` with `d0 in {0, round(r/M)}`, `d1 in {0, round(r1/m1)}`
        for m1 in divs_by_m.get(M, ()):
            m2 = M // m1
            for d0 in ({0, iround_div(r, M)} if r != 0 else {0}):
                in0 = qv + d0
                if in0 <= 0 or in0 > vl or m2 * in0 > vl:
                    continue
                r1 = r - M * d0
                for d1 in ({0, iround_div(r1, m1)} if r1 != 0 else {0}):
                    d2 = r1 - m1 * d1
                    in1 = m2 * in0 + d1
                    if in1 <= 0 or in1 > vl or m1 * in1 > vl:
                        continue
                    out_p = m1 * in1
                    if d2 != 0 and out_p + d2 != t_m:
                        continue
                    if d2 == 0 and out_p != t_m:
                        continue
                    eds_b: list[tuple[str, int, int, int]] = []
                    if d0 != 0:
                        eds_b.append(("+" if d0 > 0 else "-", qv, abs(d0), in0))
                    eds_b.append(("*", in0, m2, m2 * in0))
                    if d1 != 0:
                        eds_b.append(("+" if d1 > 0 else "-", m2 * in0, abs(d1), in1))
                    eds_b.append(("*", in1, m1, out_p))
                    if d2 != 0:
                        eds_b.append(("+" if d2 > 0 else "-", out_p, abs(d2), t_m))
                    if any(abs(v) > (1 << 26) for v in (m1, m2, d0, d1, d2)):
                        continue
                    reqs_b = {abs(v) for v in (m1, m2, d0, d1, d2) if abs(v) > 0}
                    sc_b = sum(_small_pen(v) for v in reqs_b) + 0.35 * len(eds_b)
                    # Extra preference for shared factors appearing in >= 2 targets
                    sc_b -= 0.4 * ((1 if factor_freq.get(m1, 0) >= 2 else 0) + (1 if factor_freq.get(m2, 0) >= 2 else 0))
                    cands_folded.append((sc_b, eds_b, reqs_b))

        # Option C: 3-factor splits `M = m1 * m2 * m3` when composite (`M >= 1000`), prioritizing shared spine factors
        if M >= 1000:
            ranked_m1 = sorted(
                divs_by_m.get(M, ()),
                key=lambda d: (-factor_freq.get(d, 0), d),
            )[:24]
            for m1 in ranked_m1:
                m_rem = M // m1
                if m_rem < 4:
                    continue
                f23 = sorted(
                    _factor_small_m(m_rem),
                    key=lambda ab: (-(factor_freq.get(ab[0], 0) + factor_freq.get(ab[1], 0)), ab[0], ab[1]),
                )[:14]
                for m2, m3 in f23:
                    for d0 in ({0, iround_div(r, M)} if r != 0 else {0}):
                        in0 = qv + d0
                        if in0 <= 0 or in0 > vl or m3 * in0 > vl:
                            continue
                        r1 = r - M * d0
                        m12 = m1 * m2
                        for d1 in ({0, iround_div(r1, m12)} if r1 != 0 else {0}):
                            r2_rem = r1 - m12 * d1
                            in1 = m3 * in0 + d1
                            if in1 <= 0 or in1 > vl or m2 * in1 > vl:
                                continue
                            for d2 in ({0, iround_div(r2_rem, m1)} if r2_rem != 0 else {0}):
                                d3 = r2_rem - m1 * d2
                                in2 = m2 * in1 + d2
                                if in2 <= 0 or in2 > vl or m1 * in2 > vl:
                                    continue
                                out3 = m1 * in2
                                if out3 + d3 != t_m:
                                    continue
                                if any(abs(v) > (1 << 24) for v in (m1, m2, m3, d0, d1, d2, d3)):
                                    continue
                                eds_c: list[tuple[str, int, int, int]] = []
                                if d0 != 0:
                                    eds_c.append(("+" if d0 > 0 else "-", qv, abs(d0), in0))
                                eds_c.append(("*", in0, m3, m3 * in0))
                                if d1 != 0:
                                    eds_c.append(("+" if d1 > 0 else "-", m3 * in0, abs(d1), in1))
                                eds_c.append(("*", in1, m2, m2 * in1))
                                if d2 != 0:
                                    eds_c.append(("+" if d2 > 0 else "-", m2 * in1, abs(d2), in2))
                                eds_c.append(("*", in2, m1, out3))
                                if d3 != 0:
                                    eds_c.append(("+" if d3 > 0 else "-", out3, abs(d3), t_m))
                                reqs_c = {abs(v) for v in (m1, m2, m3, d0, d1, d2, d3) if abs(v) > 0}
                                sc_c = sum(_small_pen(v) for v in reqs_c) + 0.35 * len(eds_c)
                                sc_c -= 0.45 * sum(1 for mx in (m1, m2, m3) if factor_freq.get(mx, 0) >= 2)
                                cands_folded.append((sc_c, eds_c, reqs_c))

        cands_folded.sort(key=lambda it: (it[0], len(it[1])))
        for _, eds_f, reqs_f in cands_folded[:3]:
            for op, a, b, rv in eds_f:
                _add_edge(op, a, b, rv, w=5)
            for rq in reqs_f:
                if rq not in seeds_set and rq <= (1 << 28):
                    small_reqs.add(rq)

    # Also add tight direct target-to-target links `tb = k * (ta +- pre_d) +- r` (`0162` & `0599` bridges)
    for i, ta in enumerate(ext_targets):
        if ta < 16:
            continue
        for tb in ext_targets[i + 1 :]:
            diff_ab = tb - ta
            if 0 < diff_ab <= 16_384:
                _add_edge("+", ta, diff_ab, tb, w=6)
                small_reqs.add(diff_ab)
            q_ab = max(1, (tb + (ta >> 1)) // ta)
            if 2 <= q_ab <= 65_536 and q_ab * ta <= vl:
                del_ab = tb - q_ab * ta
                if abs(del_ab) <= 16_384:
                    if del_ab == 0:
                        _add_edge("*", ta, q_ab, tb, w=7)
                        small_reqs.add(q_ab)
                    elif (del_ab % q_ab) == 0:
                        pd = del_ab // q_ab
                        in_ab = ta + pd
                        if in_ab > 0 and in_ab <= vl and abs(pd) <= (1 << 20):
                            _add_edge("+" if pd > 0 else "-", ta, abs(pd), in_ab, w=6)
                            _add_edge("*", in_ab, q_ab, tb, w=7)
                            small_reqs.add(q_ab)
                            small_reqs.add(abs(pd))
                    else:
                        pr = q_ab * ta
                        _add_edge("*", ta, q_ab, pr, w=5)
                        op_ab = "+" if del_ab > 0 else "-"
                        if op_ab != "-" or pr > abs(del_ab):
                            _add_edge(op_ab, pr, abs(del_ab), tb, w=5)
                            small_reqs.add(q_ab)
                            small_reqs.add(abs(del_ab))

    # Stage 4: Jointly synthesize trunks X + multipliers + small offsets via C++ MitM2 + U FIRST (< 0.5s!)
    for sv in sorted(set(small_reqs) | set(m_vals) | set(used_divs)):
        if sv in c_defs:
            _emit_def_closure(sv, c_defs, seeds_set, vl, _add_edge, w=4)
    small_list = sorted(v for v in small_reqs if 0 < v <= vl and v not in seeds_set)
    de = DictEngine(puzzle, ram_gb=ram_gb, max_nodes=350_000, per_bucket=8_000)
    best_prog: Optional[list[Instruction]] = None
    var_progs: list[list[Instruction]] = []
    miss_nodes_all: set[int] = set()
    eff_cap_s = min(float(time_budget_s), 3.8)
    t_spine_dl = time.monotonic() + min(1.25, max(0.65, eff_cap_s * 0.34))
    try:
        de.set_allow_univ(de.univ_ctx is not None)

        spine_vals_built: set[int] = set(seeds_set)
        shared_muls_list = sorted(
            [v for v in small_list if v not in X and factor_freq.get(v, 0) >= 2],
            key=lambda v: (-factor_freq[v], v.bit_length(), v),
        )[:32]
        basis_m2 = sorted(
            seeds_set | {v for v, c in c_cost.items() if c <= 2 and v <= 512} | {v for v in de.D_sorted[:48] if 1 <= v <= 4096}
        )[:96]
        with Mitm2Context(basis_m2, vl, max_nodes=350_000) as mc_sm:
            # 4a. Build trunks X first using C++ MitM2 (takes < 5ms for 18-22b trunks!), falling back to Beam only on misses
            for xv in X:
                st_x = mc_sm.solve_target(xv, max_steps=6, allow_anchor=False)
                if st_x:
                    for op, a, b, rv in st_x:
                        _add_edge(op, a, b, rv, w=8)
                        spine_vals_built.add(rv)
            miss_x = [xv for xv in X if xv not in spine_vals_built]
            if miss_x and time.monotonic() < t_spine_dl:
                synthesize_vals_with_u(
                    miss_x, de, mc_sm, basis_m2, seeds_set, vl, _add_edge,
                    defs_cache=c_defs, deadline=t_spine_dl, mc_steps=6, max_mc_calls=8,
                )
                for e_op, ea, eb, erv in pool_edges:
                    if erv in X:
                        spine_vals_built.add(erv)

            # 4b. Synthesize all multipliers, offsets & Stage-0 quotients with bounded U + MitM2 + batched Beam
            for mv in m_vals:
                if mv in spine_vals_built or mv > (1 << 30) or time.monotonic() >= t_spine_dl:
                    continue
                if mv in c_defs and _emit_def_closure(mv, c_defs, seeds_set, vl, _add_edge, w=5):
                    spine_vals_built.add(mv)
                    continue
                st_mv = mc_sm.solve_target(mv, max_steps=6, allow_anchor=False)
                if st_mv:
                    for op, a, b, rv in st_mv:
                        _add_edge(op, a, b, rv, w=6)
                        spine_vals_built.add(rv)
            prio_small = sorted(
                (set(shared_muls_list) | set(m_vals) | {v for v in small_list if v <= (1 << 24)}) - spine_vals_built,
                key=lambda v: (-factor_freq.get(v, 0), v.bit_length(), v),
            )
            synth_vals = synthesize_vals_with_u(
                prio_small + [v for v in small_list if v > (1 << 24) and v not in spine_vals_built][:28],
                de, mc_sm, sorted(spine_vals_built | set(basis_m2)), seeds_set, vl, _add_edge,
                defs_cache=c_defs, deadline=t_spine_dl, mc_steps=5, max_mc_calls=40,
            )
            for v, ok in synth_vals.items():
                if ok:
                    spine_vals_built.add(v)

            mid_qs = [q for q in virt_qs if q not in matches and q <= (1 << 38) and q not in spine_vals_built]
            if mid_qs and time.monotonic() < t_spine_dl:
                synthesize_vals_with_u(
                    mid_qs[:24], de, mc_sm, sorted(spine_vals_built), seeds_set, vl, _add_edge,
                    defs_cache=c_defs, deadline=t_spine_dl, mc_steps=4, max_mc_calls=12,
                )

            # Shared-hub composition MitM2 over trunks X + frequent multipliers (`<= 0.22s`)
            if time.monotonic() < t0 + eff_cap_s * 0.44:
                comp_basis = sorted(
                    seeds_set
                    | set(X)
                    | {v for v in shared_muls_list[:12] if v <= vl}
                    | {v for v, c in c_cost.items() if c <= 2 and v <= 256}
                )[:64]
                with Mitm2Context(comp_basis, vl, max_nodes=250_000) as mc_comp:
                    cb_dl = min(t0 + eff_cap_s * 0.46, time.monotonic() + 0.22)
                    for tv in targets + [q for q in virt_qs if q <= (1 << 40)][:8]:
                        if time.monotonic() >= cb_dl:
                            break
                        if tv <= (1 << 42):
                            st_c = mc_comp.solve_target(tv, max_steps=5, allow_anchor=False)
                            if st_c:
                                for op, a, b, rv in st_c:
                                    _add_edge(op, a, b, rv, w=5)

            # Check exact BFS reachability through spine + Q_ij + folded edges BEFORE optional fallbacks!
            reach_core = set(seeds_set)
            ch_core = True
            uniq_pool_cur = list(dict.fromkeys(pool_edges))
            while ch_core:
                ch_core = False
                for _, ea, eb, erv in uniq_pool_cur:
                    if erv not in reach_core and ea in reach_core and eb in reach_core:
                        reach_core.add(erv)
                        ch_core = True
            uncov_core = [t for t in targets if t not in reach_core]

            # 4c. Run smooth-shift peel & joint trunks / bridges ONLY for uncovered targets (`0162` non-bilinear half!)
            if uncov_core and (time.monotonic() - t0) < eff_cap_s * 0.72:
                peel_dl = t0 + min(eff_cap_s * 0.78, (time.monotonic() - t0) + 1.15)
                peel_smooth_and_shifted_targets(
                    uncov_core + mid_qs[:12], de, mc_sm, c_cost, c_defs, sorted(spine_vals_built),
                    seeds_set, vl, _add_edge, time_budget_s=max(0.85, min(1.10, peel_dl - time.monotonic())),
                )
                if time.monotonic() < peel_dl:
                    _, jt_sm_recs, jt_sm_ops = _discover_joint_trunks_and_anchors(
                        (uncov_core + sorted(virt_qs)[:16])[:40], de, X[:6],
                        deadline=peel_dl,
                    )
                    for jl in jt_sm_recs.values():
                        for rd in jl[:4]:
                            for rv, (op, a, b) in rd.items():
                                _add_edge(op, a, b, rv, w=4)
                    for jops in jt_sm_ops.values():
                        for oplist in jops[:4]:
                            for op, a, b, rv in oplist:
                                _add_edge(op, a, b, rv, w=4)

        # 4d. Run fast `_solve_u_mode` ONLY when any target remains uncovered (or partial raw coverage needs U-DAG warm start)
        reach_chk2 = set(seeds_set)
        ch_chk2 = True
        uniq_pool2 = list(dict.fromkeys(pool_edges))
        while ch_chk2:
            ch_chk2 = False
            for _, ea, eb, erv in uniq_pool2:
                if erv not in reach_chk2 and ea in reach_chk2 and eb in reach_chk2:
                    reach_chk2.add(erv)
                    ch_chk2 = True
        uncov_after = [t for t in targets if t not in reach_chk2]
        if uncov_after and (time.monotonic() - t0) < eff_cap_s * 0.58:
            # First try solving remaining uncovered targets via binary/U synthesis ONLY for uncov_after, avoiding 4.6s whole-puzzle U-mode stall!
            if len(uncov_after) <= 12:
                synthesize_vals_with_u(
                    uncov_after, de, None, sorted(reach_chk2)[:64], seeds_set, vl, _add_edge,
                    defs_cache=c_defs, max_beam_steps=8, deadline=min(t0 + eff_cap_s * 0.62, time.monotonic() + 0.55),
                    mc_steps=4, max_mc_calls=8,
                )
            reach_chk3 = set(reach_chk2)
            ch_chk3 = True
            while ch_chk3:
                ch_chk3 = False
                for _, ea, eb, erv in pool_edges:
                    if erv not in reach_chk3 and ea in reach_chk3 and eb in reach_chk3:
                        reach_chk3.add(erv)
                        ch_chk3 = True
            uncov_after = [t for t in targets if t not in reach_chk3]
        if len(uncov_after) >= 6 and (time.monotonic() - t0) < eff_cap_s * 0.58:
            fast_bud = max(0.35, min(0.95, eff_cap_s * 0.70 - (time.monotonic() - t0)))
            fast_dag = _solve_u_mode(
                puzzle, de, allow_u=(de.univ_ctx is not None), compact_u=True,
                targets=targets, seeds_set=seeds_set, latent_roots=X,
                bidir_hubs=de.discover_bidir_hubs(targets, K=8),
                shared_muls=sorted(m for m, cnt in factor_freq.most_common(12) if cnt >= 2),
                steiner_bridges=[], puzzle_aff=0.85,
                sa_threads=eff_thr, skip_internal_gpu=True,
                t_deadline=(time.monotonic() + fast_bud),
            )
            if fast_dag is not None and verify_program(puzzle, fast_dag).valid:
                best_prog = fast_dag
                var_progs.append(fast_dag)
                d_fd = extract_program_defs(puzzle, fast_dag)
                if d_fd and uncov_after:
                    vis_u: set[int] = set(seeds_set)
                    stk_u = list(uncov_after)
                    while stk_u:
                        u_n = stk_u.pop()
                        if u_n in vis_u or u_n not in d_fd:
                            continue
                        vis_u.add(u_n)
                        op_u, ua, ub = d_fd[u_n]
                        _add_edge(op_u, ua, ub, u_n, w=3)
                        if ua not in vis_u:
                            stk_u.append(ua)
                        if ub not in vis_u:
                            stk_u.append(ub)
        if uncov_after:
            # Emit grounded binary_shared subtrees ONLY for targets STILL missing from pool_edges
            reach_chk4 = set(seeds_set)
            ch4 = True
            while ch4:
                ch4 = False
                for _, ea, eb, erv in pool_edges:
                    if erv not in reach_chk4 and ea in reach_chk4 and eb in reach_chk4:
                        reach_chk4.add(erv)
                        ch4 = True
            still_miss = [t for t in targets if t not in reach_chk4]
            if still_miss:
                try:
                    bin_fb = binary_shared.solve(puzzle)
                    if bin_fb is not None and verify_program(puzzle, bin_fb).valid:
                        var_progs.append(bin_fb)
                        if best_prog is None or len(bin_fb) < len(best_prog):
                            best_prog = bin_fb
                        d_bn = extract_program_defs(puzzle, bin_fb)
                        if d_bn:
                            vis_b: set[int] = set(seeds_set)
                            stk_b = list(still_miss)
                            miss_nodes: set[int] = set()
                            while stk_b:
                                u_b = stk_b.pop()
                                if u_b in vis_b or u_b not in d_bn:
                                    continue
                                vis_b.add(u_b)
                                miss_nodes_all.add(u_b)
                                op_b, ba, bb = d_bn[u_b]
                                _add_edge(op_b, ba, bb, u_b, w=8)
                                if ba not in vis_b:
                                    stk_b.append(ba)
                                if bb not in vis_b:
                                    stk_b.append(bb)
                except Exception:
                    pass
    finally:
        de.close()

    if extra_recipes:
        for op, a, b, rv in extra_recipes[:2000]:
            _add_edge(op, a, b, rv, w=2)

    q_set = set(q_map.values()) | set(X) | set(targets) | miss_nodes_all
    cap_e = 950 if uncov_after else 750
    dedup_edges = prune_edges_ancestor_safe(
        targets, seeds_set, pool_edges,
        edge_freq=edge_freq,
        priority_vals=q_set,
        base_defs=(extract_program_defs(puzzle, best_prog) if (best_prog and len(best_prog) <= len(targets) * 12) else None),
        max_edges=cap_e,
        vl=vl,
    )
    # Verify all targets reachable inside dedup_edges; if not, widen cap once to ensure CP-SAT feasibility
    r_d = set(seeds_set)
    ch_d = True
    while ch_d:
        ch_d = False
        for _, ea, eb, erv in dedup_edges:
            if erv not in r_d and ea in r_d and eb in r_d:
                r_d.add(erv)
                ch_d = True
    if any(t not in r_d for t in targets) and len(pool_edges) > len(dedup_edges):
        dedup_edges = prune_edges_ancestor_safe(
            targets, seeds_set, pool_edges,
            edge_freq=edge_freq,
            priority_vals=q_set,
            base_defs=(extract_program_defs(puzzle, best_prog) if best_prog else None),
            max_edges=1500,
            vl=vl,
        )
        cap_e = max(cap_e, len(dedup_edges))

    rem_cp = max(0.95, min(1.5, eff_cap_s - (time.monotonic() - t0)))
    cur_best_len = len(best_prog) if best_prog is not None else 10**9
    cp_defs = _solve_recombine_cpsat(
        targets, seeds_set, dedup_edges, cur_best_len,
        base_defs=(extract_program_defs(puzzle, best_prog) if (best_prog and len(best_prog) <= len(targets) * 12) else None),
        num_workers=eff_thr,
        time_limit=rem_cp,
        max_cand_edges=cap_e,
    )
    if (not cp_defs or not all(t in cp_defs or t in seeds_set for t in targets)) and best_prog is None:
        try:
            bin_fb = binary_shared.solve(puzzle)
            if bin_fb is not None and verify_program(puzzle, bin_fb).valid:
                var_progs.append(bin_fb)
                best_prog = bin_fb
        except Exception:
            pass
    if cp_defs and all(t in cp_defs or t in seeds_set for t in targets):
        try:
            c_bud_sb = min(1.0, max(0.35, eff_cap_s - (time.monotonic() - t0)))
            p_cp = remove_dead_ops(
                puzzle, compile_dag(puzzle, cp_defs, n_trials=96, max_time_s=c_bud_sb, n_threads=eff_thr)
            )
            if p_cp and verify_program(puzzle, p_cp).valid:
                var_progs.append(p_cp)
                if best_prog is None or len(p_cp) < len(best_prog):
                    best_prog = p_cp
        except Exception as exc_c:
            diag_warn("shd_bt_compile", f"{puzzle.id} CP-SAT compile failed", exc_c)

    rem_rec = eff_cap_s - (time.monotonic() - t0)
    if var_progs and rem_rec >= 0.45:
        try:
            p_rec = recombine_variants(
                puzzle,
                var_progs,
                extra_recipes=dedup_edges[:2000],
                cpsat_workers=eff_thr,
                time_limit=min(1.0, rem_rec * 0.50),
                compile_trials=112,
            )
            if p_rec and verify_program(puzzle, p_rec).valid and (best_prog is None or len(p_rec) < len(best_prog)):
                best_prog = p_rec
        except Exception:
            pass

    rem_lns = eff_cap_s - (time.monotonic() - t0)
    if best_prog is not None and (rem_lns >= 0.15 or len(best_prog) <= len(targets) * 8):
        try:
            p_lns = mitm2_lns_optimize(
                puzzle, best_prog, max_nodes=450_000, max_hubs=12, time_budget=max(0.35, min(0.8, rem_lns * 0.65)),
            )
            if p_lns and verify_program(puzzle, p_lns).valid and len(p_lns) < len(best_prog):
                best_prog = p_lns
        except Exception:
            pass

    rem_sa = eff_cap_s - (time.monotonic() - t0)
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
            "trunks_k": len(X),
            "cov": len(matches),
            "targets": len(targets),
            "edges_pooled": len(dedup_edges),
            "pathway_edges": dedup_edges,
            "best_len": len(best_prog) if best_prog is not None else -1,
            "dt_s": time.monotonic() - t0,
        })
    return best_prog
