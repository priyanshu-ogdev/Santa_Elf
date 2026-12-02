"""
src/recombiner.py
Global Multi-Variant Recipe Pool & Liveness-Guarded Exact Hypergraph Recombiner.

Pools valid ValueOp recipes `(op, a, b, res)` from one or more candidate programs,
augments them with rank-free All-Pairs `V op V -> V` closure, Distributive Sibling
Factoring `x*k1 +- x*k2`, Non-Div Reassociation, Continued-Fraction Rational
Target Bridges `t_j = (b * t_i +- err) / a`, and bounded Multi-Hit `R1(V) -> V`
shortcuts, then extracts the minimum acyclic DAG via OR-Tools CP-SAT (or HiGHS)
with automatic span-filtering / spill-edge banning so 48-register `compile_dag`
strictly retains improvements without rematerialization spikes.
"""
from __future__ import annotations

import os
import time
from collections import defaultdict
from typing import Optional

from src.utils import Instruction, Puzzle, apply_op, diag_info, diag_warn, record_stage_time
from src.verifier import verify_program
from src.dag_compiler import compile_dag
from src.postpass import remove_dead_ops
from src.sa_engine import extract_all_program_recipes, extract_program_defs
from src.setwalk_engine import setwalk_optimize_defs
from src.egraph_engine import extract_egglog_edges


def _solve_recombine_cpsat(
    req_targets: list[int],
    free_set: set[int],
    edges: list[tuple[str, int, int, int]],
    cur_best_len: int,
    *,
    base_defs: Optional[dict[int, tuple[str, int, int]]] = None,
    edge_penalties: Optional[dict[tuple[str, int, int, int], int]] = None,
    num_workers: Optional[int] = None,
    time_limit: float = 2.0,
    out_status: Optional[list[str]] = None,
) -> Optional[dict[int, tuple[str, int, int]]]:
    """Exact acyclic hypergraph cover via Warm-Started Multi-Worker OR-Tools CP-SAT."""
    def _set_st(tag: str) -> None:
        if out_status is not None:
            out_status[:] = [tag]

    try:
        from ortools.sat.python import cp_model  # type: ignore
    except ImportError as exc:
        diag_warn(
            "recombiner_cpsat",
            "ortools is missing (install via: pip install ortools)",
            exc,
            fatal_in_strict=True,
        )
        _set_st("unavailable")
        return None
    t_cp0 = time.monotonic()

    filt_edges = [e for e in edges if e[3] not in free_set]
    if not filt_edges:
        return None

    reachable = set(free_set)
    changed = True
    while changed:
        changed = False
        for _, a, b, rv in filt_edges:
            if rv not in reachable and a in reachable and b in reachable:
                reachable.add(rv)
                changed = True
    filt_edges = [
        e for e in filt_edges
        if e[0] in ("+", "-", "*", "/") and e[1] in reachable and e[2] in reachable and e[3] in reachable
    ]
    if not all(t in reachable for t in req_targets):
        return None

    non_free = sorted({e[3] for e in filt_edges} | (set(req_targets) - free_set))
    val_to_idx = {v: i for i, v in enumerate(non_free)}
    nv = len(non_free)
    if nv == 0:
        return {}

    model = cp_model.CpModel()
    use_v = [model.NewBoolVar(f"v{i}") for i in range(nv)]
    rank = [model.NewIntVar(0, nv, f"r{i}") for i in range(nv)]
    in_edges: list[list[int]] = [[] for _ in range(nv)]
    use_e = [model.NewBoolVar(f"e{ei}") for ei in range(len(filt_edges))]

    base_edges_norm: set[tuple[str, int, int, int]] = set()
    topo_rank: dict[int, int] = {s: 0 for s in free_set}
    if base_defs:
        base_edges_norm = {_norm_edge(op, a, b, rv) for rv, (op, a, b) in base_defs.items()}
        rem_t = {k: v for k, v in base_defs.items() if k not in free_set}
        while rem_t:
            prog = False
            for rv, (_, a, b) in list(rem_t.items()):
                if a in topo_rank and b in topo_rank:
                    topo_rank[rv] = 1 + max(topo_rank[a], topo_rank[b])
                    del rem_t[rv]
                    prog = True
            if not prog:
                break

    for ei, (op, a, b, rv) in enumerate(filt_edges):
        ri = val_to_idx[rv]
        in_edges[ri].append(ei)
        if a not in free_set:
            ai = val_to_idx[a]
            model.AddImplication(use_e[ei], use_v[ai])
            model.Add(rank[ri] >= rank[ai] + 1).OnlyEnforceIf(use_e[ei])
        if b not in free_set and b != a:
            bi = val_to_idx[b]
            model.AddImplication(use_e[ei], use_v[bi])
            model.Add(rank[ri] >= rank[bi] + 1).OnlyEnforceIf(use_e[ei])
        if base_edges_norm:
            is_b = (op, a, b, rv) in base_edges_norm or _norm_edge(op, a, b, rv) in base_edges_norm
            model.AddHint(use_e[ei], 1 if is_b else 0)

    for i, v in enumerate(non_free):
        if not in_edges[i]:
            model.Add(use_v[i] == 0)
        else:
            model.Add(sum(use_e[ei] for ei in in_edges[i]) == use_v[i])
        if base_defs:
            model.AddHint(use_v[i], 1 if v in base_defs else 0)
            if v in topo_rank:
                model.AddHint(rank[i], topo_rank[v])

    for t in req_targets:
        if t not in free_set:
            model.Add(use_v[val_to_idx[t]] == 1)

    if base_defs and all(t in base_defs or t in free_set for t in req_targets):
        # When best_prog has register spills (cur_best_len > len(base_defs)), allow
        # spill-eliminating DAGs up to cur_best_len - 1 nodes so higher-node / zero-spill
        # solutions remain reachable instead of being blocked at <= len(base_defs).
        max_cpsat_nodes = len(base_defs) if cur_best_len <= len(base_defs) else (cur_best_len - 1)
        model.Add(sum(use_v) <= max_cpsat_nodes)

    if edge_penalties:
        # Lexicographic objective for sub-node span tie-breakers (pw in {1, 2}, sum <= 2*nv < tie_scale),
        # while spill-relief penalties (pw >= 3) trade off linearly in DAG-node equivalents.
        tie_scale = 2 * nv + 1
        pen_terms = []
        for ei, e_tup in enumerate(filt_edges):
            pw = int(edge_penalties.get(e_tup, edge_penalties.get(_norm_edge(*e_tup), 0)))
            if pw >= 3:
                pen_terms.append((pw * tie_scale) * use_e[ei])
            elif pw > 0:
                pen_terms.append((2 if pw >= 2 else 1) * use_e[ei])
        if pen_terms:
            model.Minimize(tie_scale * sum(use_v) + sum(pen_terms))
        else:
            model.Minimize(sum(use_v))
    else:
        model.Minimize(sum(use_v))
    rem_cp = float(time_limit) - (time.monotonic() - t_cp0)
    if rem_cp <= 0.02:
        _set_st("timeout")
        return None
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.05, rem_cp)
    if num_workers is None:
        env_w = os.environ.get("SANTA_CPSAT_WORKERS")
        if env_w and env_w.isdigit():
            nw = int(env_w)
        elif len(filt_edges) <= 1200 or rem_cp < 0.65:
            nw = 1
        else:
            nw = min(4, max(2, os.cpu_count() or 4))
    else:
        nw = 1 if (len(filt_edges) <= 1200 and rem_cp < 0.55) or rem_cp < 0.35 else max(1, int(num_workers))
    solver.parameters.num_search_workers = nw
    status = solver.Solve(model)
    if status == cp_model.OPTIMAL:
        _set_st("optimal")
    elif status == cp_model.FEASIBLE:
        _set_st("feasible")
    elif status == cp_model.INFEASIBLE:
        _set_st("infeasible")
    else:
        _set_st("timeout")
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        diag_info("recombiner_cpsat", f"CP-SAT status={status} (edges={len(filt_edges)}, nw={nw})")
        return None

    chosen: dict[int, tuple[str, int, int]] = {}
    for ei, (op, a, b, rv) in enumerate(filt_edges):
        if solver.BooleanValue(use_e[ei]):
            chosen[rv] = (op, a, b)

    keep: dict[int, tuple[str, int, int]] = {}
    stk = [t for t in req_targets if t not in free_set]
    vis = set(free_set)
    while stk:
        u = stk.pop()
        if u in vis:
            continue
        if u not in chosen:
            return None
        vis.add(u)
        keep[u] = chosen[u]
        _, pa, pb = chosen[u]
        stk.append(pa); stk.append(pb)
    return keep if len(keep) <= cur_best_len else None


def _inject_cross_variant_and_rational_bridges(
    puzzle: Puzzle,
    edge_set: set[tuple[str, int, int, int]],
    targets: list[int],
) -> None:
    """
    Add Continued-Fraction Rational Target Bridges `t_j = (b*t_i +- err)/a`
    and cross-variant 1-op target shortcuts using values already present in `edge_set`.
    """
    all_vals = set(puzzle.seeds) | {e[3] for e in edge_set}
    small_vals = {v for v in all_vals if v <= 2_000_000}
    vl = puzzle.value_limit

    small_sorted = sorted(small_vals)[:192]
    t_set = set(targets) - set(puzzle.seeds)
    for tv in t_set:
        for sv in small_sorted:
            if sv > 1 and tv % sv == 0 and (tv // sv) in all_vals:
                edge_set.add(("*", sv, tv // sv, tv))
            if tv + sv in all_vals:
                edge_set.add(("-", tv + sv, sv, tv))
            if tv > sv and (tv - sv) in all_vals:
                edge_set.add(("+", tv - sv, sv, tv))

    t_sorted = sorted(t_set)
    edge_deg: dict[int, int] = defaultdict(int)
    for _, ea, eb, _ in edge_set:
        edge_deg[ea] += 1
        edge_deg[eb] += 1
    shared_hubs = [
        v for v, deg in sorted(edge_deg.items(), key=lambda kv: (-kv[1], -kv[0]))
        if deg >= 2 and 1000 <= v <= vl and v not in t_set
    ][:18]
    src_pool = sorted(set(t_sorted) | set(shared_hubs))
    for tj in t_sorted:
        for ti in src_pool:
            if ti >= tj:
                break
            q0 = tj // ti
            for q in (q0, q0 + 1):
                if 1 <= q <= 128 and q * ti <= vl and (q == 1 or q in small_vals):
                    prod = q * ti
                    err = abs(tj - prod)
                    if err == 0 and q > 1:
                        edge_set.add(("*", ti, q, tj))
                    elif err > 0 and err in all_vals:
                        if q > 1:
                            edge_set.add(("*", ti, q, prod))
                        edge_set.add(("+" if tj > prod else "-", prod, err, tj))
            p0, q_0, p1, q_1 = 0, 1, 1, 0
            x, y = tj, ti
            while y:
                k = x // y
                p2, q2 = k * p1 + p0, k * q_1 + q_0
                if q2 > 256:
                    break
                p0, q_0, p1, q_1 = p1, q_1, p2, q2
                x, y = y, x - k * y
                if q_1 <= 1 or p1 <= 0 or p1 > 512:
                    continue
                if q_1 not in small_vals or (p1 > 1 and p1 not in small_vals):
                    continue
                lhs = p1 * ti
                rhs = q_1 * tj
                if max(lhs, rhs) > vl:
                    continue
                if lhs == rhs:
                    if p1 > 1:
                        edge_set.add(("*", ti, p1, lhs))
                    edge_set.add(("/", lhs, q_1, tj))
                else:
                    err = abs(rhs - lhs)
                    if err in all_vals:
                        if p1 > 1:
                            edge_set.add(("*", ti, p1, lhs))
                        edge_set.add(("+" if rhs > lhs else "-", lhs, err, rhs))
                        edge_set.add(("/", rhs, q_1, tj))


def _inject_global_closure_edges(
    puzzle: Puzzle,
    ref_defs: dict[int, tuple[str, int, int]],
    edge_set: set[tuple[str, int, int, int]],
    targets: list[int],
    *,
    max_r1_multi: int = 180,
) -> None:
    """
    Expand `edge_set` with rank-free algebraic & global structural edges:
      1. Exhaustive All-Pairs `V op V -> V` closure across existing pool values.
      2. Distributive sibling factoring `x*k1 +- x*k2 -> x*(k1 +- k2)` and
         associative non-div reassociations `(a op1 b) op2 c -> (a op2 c) op1 b`.
      3. Bounded Multi-Hit `R1(V) -> V` bridge shortcuts (`len(hits) >= 2` or deep cones).
    """
    vl = puzzle.value_limit
    ss = set(puzzle.seeds)
    vals = sorted(ss | {e[3] for e in edge_set})
    vset = set(vals)
    ref_set = ss | set(targets) | set(ref_defs.keys())
    if len(vals) > 260:
        small_hi = sorted(v for v in vals if v <= 4096)[:100]
        rem_ap = max(1, 280 - min(200, len(ref_set) + len(small_hi)))
        step_v = max(1, len(vals) // rem_ap)
        vals_ap = sorted(((ref_set | set(small_hi) | set(vals[::step_v])) & vset))[:280]
    else:
        vals_ap = vals

    # 1. Rank-free All-Pairs V op V -> V closure (bounded so noisy pools cannot bloat CP-SAT)
    ap_added = 0
    ap_budget = 1600
    vals_prio = [x for x in vals_ap if x in ref_set] + [x for x in vals_ap if x not in ref_set]
    for i, x in enumerate(vals_prio):
        if ap_added >= ap_budget:
            break
        for y in vals_prio[i:]:
            s = x + y
            if s <= vl and s in vset:
                e_p = ("+", min(x, y), max(x, y), s)
                if e_p not in edge_set:
                    edge_set.add(e_p)
                    ap_added += 1
            p = x * y
            if p <= vl and p in vset:
                e_m = ("*", min(x, y), max(x, y), p)
                if e_m not in edge_set:
                    edge_set.add(e_m)
                    ap_added += 1
            if x != y:
                hi, lo = (x, y) if x > y else (y, x)
                if (hi - lo) in vset:
                    e_sub = ("-", hi, lo, hi - lo)
                    if e_sub not in edge_set:
                        edge_set.add(e_sub)
                        ap_added += 1
                if lo > 1 and hi % lo == 0 and (hi // lo) in vset:
                    e_div = ("/", hi, lo, hi // lo)
                    if e_div not in edge_set:
                        edge_set.add(e_div)
                        ap_added += 1
            if ap_added >= ap_budget:
                break

    # 2. Distributive sibling factoring & associative reassociation
    for z, (op_z, uz, vz) in ref_defs.items():
        if op_z in ("+", "-") and uz in ref_defs and vz in ref_defs:
            ou, ua, ub = ref_defs[uz]
            ov, va, vb = ref_defs[vz]
            if ou == "*" and ov == "*":
                for xu, k1 in ((ua, ub), (ub, ua)):
                    for xv, k2 in ((va, vb), (vb, va)):
                        if xu != xv:
                            continue
                        kc = (k1 + k2) if op_z == "+" else (k1 - k2 if k1 > k2 else 0)
                        if 0 < kc <= vl and apply_op("*", xu, kc, vl) == z:
                            if kc in vset:
                                edge_set.add(("*", xu, kc, z))
                            elif apply_op(op_z, k1, k2, vl) == kc:
                                ka, kb = (min(k1, k2), max(k1, k2)) if op_z == "+" else (k1, k2)
                                edge_set.add((op_z, ka, kb, kc))
                                edge_set.add(("*", xu, kc, z))
        if op_z in ("+", "-") and 1 in vset:
            pairs_mul1 = ((uz, vz), (vz, uz)) if op_z == "+" else ((uz, vz),)
            for pmul, px in pairs_mul1:
                if pmul in ref_defs:
                    om, ma, mb = ref_defs[pmul]
                    if om == "*" and px in (ma, mb):
                        k_f = mb if px == ma else ma
                        kc_1 = (k_f + 1) if op_z == "+" else (k_f - 1 if k_f > 2 else 0)
                        if 1 < kc_1 <= vl and apply_op("*", px, kc_1, vl) == z:
                            if kc_1 in vset:
                                edge_set.add(("*", px, kc_1, z))
                            elif apply_op(op_z, k_f, 1, vl) == kc_1:
                                edge_set.add(("+" if op_z == "+" else "-", 1 if op_z == "+" else k_f, k_f if op_z == "+" else 1, kc_1))
                                edge_set.add(("*", px, kc_1, z))
        for y, c in ((uz, vz), (vz, uz)):
            if y not in ref_defs:
                continue
            oy, a, b = ref_defs[y]
            for na, nb, nc in ((a, b, c), (b, a, c)):
                if oy == "+" and op_z == "+":
                    u = na + nc
                    if u <= vl and apply_op("+", u, nb, vl) == z:
                        edge_set.add(("+", min(na, nc), max(na, nc), u))
                        edge_set.add(("+", min(u, nb), max(u, nb), z))
                elif oy == "*" and op_z == "*":
                    u = na * nc
                    if u <= vl and apply_op("*", u, nb, vl) == z:
                        edge_set.add(("*", min(na, nc), max(na, nc), u))
                        edge_set.add(("*", min(u, nb), max(u, nb), z))
                elif oy == "+" and op_z == "-" and y == uz and na > nc:
                    u = na - nc
                    if apply_op("+", u, nb, vl) == z:
                        edge_set.add(("-", na, nc, u))
                        edge_set.add(("+", min(u, nb), max(u, nb), z))

    # 3. High-leverage Multi-Hit Rank-Free R1(V) -> V shortcuts
    if max_r1_multi <= 0 or len(vals) < 6:
        return
    children: dict[int, list[int]] = defaultdict(list)
    for res, (_, oa, ob) in ref_defs.items():
        children[oa].append(res)
        if ob != oa:
            children[ob].append(res)
    ts_set = set(targets) - ss
    cone_sz: dict[int, int] = {}
    for k in ref_defs:
        q = [k]
        vis = {k}
        while q:
            u = q.pop()
            _, pa, pb = ref_defs[u]
            for pr in (pa, pb):
                if pr in ref_defs and pr not in vis and pr not in ts_set and len(children[pr]) == 1:
                    vis.add(pr)
                    q.append(pr)
        cone_sz[k] = len(vis)

    step_b = max(1, len(vals) // 60)
    base_sub = sorted(set(vals[:50]) | set(vals[::step_b]) | set(vals[-50:]))[:140]
    r1_map: dict[int, tuple[str, int, int]] = {}
    for i, a in enumerate(base_sub):
        for b in base_sub[i:]:
            s = a + b
            if s <= vl and s not in vset and s not in r1_map:
                r1_map[s] = ("+", a, b)
            p = a * b
            if p <= vl and p not in vset and p not in r1_map:
                r1_map[p] = ("*", a, b)
            if b > a and (b - a) not in vset and (b - a) not in r1_map:
                r1_map[b - a] = ("-", b, a)
            if a > 1 and b % a == 0 and (b // a) not in vset and (b // a) not in r1_map:
                r1_map[b // a] = ("/", b, a)
            if len(r1_map) >= 90_000:
                break
        if len(r1_map) >= 90_000:
            break

    r1_hits: dict[int, list[tuple[str, int, int, int]]] = defaultdict(list)
    probe_targets = [k for k, cs in cone_sz.items() if cs >= 3 or k in ts_set]
    for tv in probe_targets:
        for c in vals:
            if c == tv:
                continue
            if tv > c and (tv - c) in r1_map:
                r1_hits[tv - c].append(("+", tv - c, c, tv))
            if tv + c <= vl and (tv + c) in r1_map:
                r1_hits[tv + c].append(("-", tv + c, c, tv))
            if c > tv and (c - tv) in r1_map:
                r1_hits[c - tv].append(("-", c, c - tv, tv))
            if c > 1 and tv % c == 0 and (tv // c) in r1_map:
                r1_hits[tv // c].append(("*", tv // c, c, tv))
            if c > 1 and tv * c <= vl and (tv * c) in r1_map:
                r1_hits[tv * c].append(("/", tv * c, c, tv))

    ranked_u = sorted(
        r1_hits.items(),
        key=lambda kv: (-len(kv[1]), -max(cone_sz.get(e[3], 1) for e in kv[1]), kv[0]),
    )
    for u, elist in ranked_u[:max_r1_multi]:
        if len(elist) >= 2 or max(cone_sz.get(e[3], 1) for e in elist) >= 4:
            op1, a1, b1 = r1_map[u]
            edge_set.add((op1, a1, b1, u))
            for e2 in elist:
                edge_set.add(e2)


def _solve_hypergraph_cover(
    targets: list[int],
    seeds_set: set[int],
    edges: set[tuple[str, int, int, int]],
    cur_best_len: int,
    *,
    base_defs: Optional[dict[int, tuple[str, int, int]]] = None,
    edge_penalties: Optional[dict[tuple[str, int, int, int], int]] = None,
    cpsat_workers: Optional[int] = None,
    time_limit: float = 1.5,
) -> Optional[dict[int, tuple[str, int, int]]]:
    """Solve exact minimum acyclic DAG cover via Warm-Started Multi-Worker OR-Tools CP-SAT."""
    t_cov0 = time.monotonic()
    st_box: list[str] = []
    sol = _solve_recombine_cpsat(
        targets, seeds_set, sorted(edges), cur_best_len,
        base_defs=base_defs, edge_penalties=edge_penalties,
        num_workers=cpsat_workers, time_limit=time_limit,
        out_status=st_box,
    )
    if sol is not None:
        return sol
    cp_st = st_box[0] if st_box else "unknown"
    if cp_st in ("optimal", "infeasible"):
        return None
    rem_cov = float(time_limit) - (time.monotonic() - t_cov0)
    if cp_st in ("timeout", "feasible") and rem_cov < 0.35:
        return None
    try:
        from src.solvers.dag_synthesizer import _solve_hypergraph_milp
        diag_warn("recombiner", f"CP-SAT returned None (status={cp_st}); invoking bounded HiGHS backup")
        return _solve_hypergraph_milp(
            targets, seeds_set, edges, cur_best_len,
            time_limit=max(0.10, rem_cov),
            skip_cpsat=(cp_st in ("timeout", "feasible")),
        )
    except Exception as exc:
        diag_warn("recombiner", "hypergraph cover solver failed", exc, fatal_in_strict=isinstance(exc, ImportError))
        return None


def _norm_edge(op: str, a: int, b: int, rv: int) -> tuple[str, int, int, int]:
    return (op, a, b, rv) if op not in ("+", "*") or a <= b else (op, b, a, rv)


def _filter_edges_by_span(
    edges: set[tuple[str, int, int, int]],
    base_edges: set[tuple[str, int, int, int]],
    orig_order: dict[int, int],
    seeds_set: set[int],
    max_span: int,
    banned: set[tuple[str, int, int, int]],
) -> set[tuple[str, int, int, int]]:
    """Restrict non-base edges to bounded topological step span to suppress register spills."""
    out: set[tuple[str, int, int, int]] = set()
    for e in edges:
        if e in banned or _norm_edge(*e) in banned:
            continue
        if e in base_edges or _norm_edge(*e) in base_edges:
            out.add(e)
            continue
        oa = orig_order.get(e[1], -99)
        ob = orig_order.get(e[2], -99)
        orv = orig_order.get(e[3], -99)
        if orv < 0:
            sa = 0 if (e[1] in seeds_set or e[2] in seeds_set or oa < 0 or ob < 0) else abs(oa - ob)
            if sa <= max_span:
                out.add(e)
        else:
            sa = 0 if (e[1] in seeds_set or oa < 0) else abs(orv - oa)
            sb = 0 if (e[2] in seeds_set or ob < 0) else abs(orv - ob)
            if sa <= max_span and sb <= max_span:
                out.add(e)
    return out


def _reach_prune(
    edges: set[tuple[str, int, int, int]], seeds_set: set[int], targets: list[int]
) -> Optional[set[tuple[str, int, int, int]]]:
    """Filter edges to seed-reachable acyclic cover candidates."""
    reachable = set(seeds_set)
    changed = True
    while changed:
        changed = False
        for _, a, b, rv in edges:
            if rv not in reachable and a in reachable and b in reachable:
                reachable.add(rv)
                changed = True
    if not all(t in reachable for t in targets):
        return None
    return {_norm_edge(*e) for e in edges if e[1] in reachable and e[2] in reachable and e[3] in reachable}


def _compile_fast_then_full(
    puzzle: Puzzle,
    d_cand: dict[int, tuple[str, int, int]],
    best_len: int,
    compile_trials: int,
    *,
    max_time_s: Optional[float] = None,
) -> list[Instruction]:
    """Screen spills cheaply at `<=24` compiler trials before spending full trials."""
    t_fast = min(24, max(4, int(compile_trials)))
    t_f_bud = min(0.35, max_time_s * 0.35) if max_time_s is not None else 0.35
    p_fast = remove_dead_ops(puzzle, compile_dag(puzzle, d_cand, n_trials=t_fast, max_time_s=t_f_bud))
    if compile_trials <= t_fast or len(p_fast) > best_len + 6 or (max_time_s is not None and max_time_s < 0.45):
        return p_fast
    t_full_bud = min(1.8, max(0.35, (max_time_s - t_f_bud))) if max_time_s is not None else 2.2
    p_full = remove_dead_ops(puzzle, compile_dag(puzzle, d_cand, n_trials=compile_trials, max_time_s=t_full_bud))
    return p_full if (len(p_full) < len(p_fast) and verify_program(puzzle, p_full).valid) else p_fast


def recombine_variants(
    puzzle: Puzzle,
    programs: list[list[Instruction]],
    *,
    extra_defs: Optional[list[dict[int, tuple[str, int, int]]]] = None,
    extra_recipes: Optional[list[tuple[str, int, int, int]]] = None,
    cpsat_workers: Optional[int] = None,
    time_limit: float = 2.0,
    compile_trials: int = 96,
) -> Optional[list[Instruction]]:
    """
    Globally optimize/recombine candidate programs, upstream GPU/solver hyperedges,
    Rust `egglog` e-graph saturation equivalences, Rational/Distributive/R1 bridges,
    and Warm-Started Multi-Worker OR-Tools CP-SAT + SetWalk.
    """
    valid_progs = [p for p in programs if p and verify_program(puzzle, p).valid]
    if not valid_progs:
        return None
    best_prog = min(valid_progs, key=len)
    seeds_set = set(puzzle.seeds)
    targets = sorted(set(puzzle.targets) - seeds_set)
    if not targets:
        return []

    t0 = time.monotonic()
    for pass_idx in range(2):
        rem_t = time_limit - (time.monotonic() - t0)
        if pass_idx > 0 and rem_t < 1.0:
            break
        cur_best_len = len(best_prog)
        best_defs = extract_program_defs(puzzle, best_prog)
        if not best_defs or len(best_defs) <= 1:
            break

        base_edges = {
            (op, min(a, b) if op in ("+", "*") else a, max(a, b) if op in ("+", "*") else b, rv)
            for rv, (op, a, b) in best_defs.items()
        }
        edge_set: set[tuple[str, int, int, int]] = set(base_edges)
        variant_defs: list[dict[int, tuple[str, int, int]]] = [best_defs]
        if pass_idx == 0:
            for p in valid_progs:
                if p is not best_prog:
                    d_v = extract_program_defs(puzzle, p)
                    if d_v and len(d_v) <= len(best_defs) + 32:
                        variant_defs.append(d_v)
                for op, a, b, rv in extract_all_program_recipes(puzzle, p):
                    if apply_op(op, a, b, puzzle.value_limit) == rv:
                        edge_set.add(_norm_edge(op, a, b, rv))
            if extra_defs:
                for dmap in extra_defs:
                    if dmap:
                        variant_defs.append(dmap)
                    for rv, (op, a, b) in dmap.items():
                        if rv not in seeds_set and apply_op(op, a, b, puzzle.value_limit) == rv:
                            edge_set.add(_norm_edge(op, a, b, rv))
            if extra_recipes:
                for op, a, b, rv in extra_recipes:
                    if rv not in seeds_set and apply_op(op, a, b, puzzle.value_limit) == rv:
                        edge_set.add(_norm_edge(op, a, b, rv))

            # Deduplicate variant DAGs before passing up to 6 distinct structures into Rust egglog
            uniq_vdefs: list[dict[int, tuple[str, int, int]]] = []
            for d_cand_v in sorted(variant_defs, key=len):
                if not any(d_cand_v == prev_d for prev_d in uniq_vdefs):
                    uniq_vdefs.append(d_cand_v)
                    if len(uniq_vdefs) >= 6:
                        break
            try:
                eg_edges = extract_egglog_edges(
                    puzzle,
                    uniq_vdefs,
                    max_iters=(3 if len(best_defs) <= 220 else 2),
                    time_budget=min(0.55, max(0.20, time_limit * 0.28)),
                )
                edge_set.update(eg_edges)
            except Exception as exc:
                diag_warn("recombiner_egglog", f"egglog pass failed on {puzzle.id}", exc, fatal_in_strict=isinstance(exc, ImportError))

        _inject_cross_variant_and_rational_bridges(puzzle, edge_set, targets)
        if (time.monotonic() - t0) < time_limit * 0.85:
            _inject_global_closure_edges(
                puzzle, best_defs, edge_set, targets,
                max_r1_multi=(200 if pass_idx == 0 else 90),
            )
        clean_edges = _reach_prune(edge_set, seeds_set, targets)
        if not clean_edges or len(clean_edges) <= len(base_edges):
            break

        # Compute step positions in current best_prog for exact liveness-span guarding
        regs_s: list[Optional[int]] = [None] * puzzle.registers
        for i_s, sv in enumerate(puzzle.seeds):
            regs_s[i_s] = sv
        orig_order: dict[int, int] = {s: -1 for s in seeds_set}
        for step_i, ins in enumerate(best_prog):
            va, vb = regs_s[ins.src1], regs_s[ins.src2]
            rv = apply_op(ins.op, va, vb, puzzle.value_limit) if (va is not None and vb is not None) else None
            if rv is not None:
                regs_s[ins.dst] = rv
                if rv not in orig_order:
                    orig_order[rv] = step_i

        # Build edge register-span penalties so equal-size DAG ties favor zero-spill locality,
        # without adding hundreds of weak penalty terms that slow CP-SAT cardinality bounds.
        edge_pen_map: dict[tuple[str, int, int, int], int] = {}
        high_span_cands: list[tuple[int, tuple[str, int, int, int]]] = []
        spill_risk = len(best_defs) >= max(24, puzzle.registers - len(seeds_set) - 8) or len(best_prog) > len(best_defs)
        for e_p in clean_edges:
            en_p = _norm_edge(*e_p)
            if e_p in base_edges or en_p in base_edges:
                edge_pen_map[en_p] = 0
                continue
            if not spill_risk:
                continue
            oa = orig_order.get(e_p[1], -99)
            ob = orig_order.get(e_p[2], -99)
            orv = orig_order.get(e_p[3], -99)
            if orv < 0:
                sp_d = 0 if (e_p[1] in seeds_set or e_p[2] in seeds_set or oa < 0 or ob < 0) else abs(oa - ob)
            else:
                sa = 0 if (e_p[1] in seeds_set or oa < 0) else abs(orv - oa)
                sb = 0 if (e_p[2] in seeds_set or ob < 0) else abs(orv - ob)
                sp_d = max(sa, sb)
            if sp_d >= 38:
                high_span_cands.append((sp_d, en_p))
        if high_span_cands:
            high_span_cands.sort(key=lambda it: -it[0])
            for sp_d, en_p in high_span_cands[:32]:
                edge_pen_map[en_p] = 2 if sp_d >= 52 else 1

        improved_pass = False
        banned: set[tuple[str, int, int, int]] = set()
        for span_lim in (None, 55, 30):
            rem_s = time_limit - (time.monotonic() - t0)
            if span_lim is not None and rem_s < 0.35:
                break
            if pass_idx > 0 and span_lim is None and rem_s < 0.12:
                break
            pool_e = (
                clean_edges if span_lim is None
                else _filter_edges_by_span(clean_edges, base_edges, orig_order, seeds_set, span_lim, banned)
            )
            pool_reach = _reach_prune(pool_e, seeds_set, targets)
            if not pool_reach:
                continue
            cov_lim = min(0.95, max(0.35 if (pass_idx == 0 and span_lim is None) else 0.10, rem_s))
            sol_defs = _solve_hypergraph_cover(
                targets, seeds_set, pool_reach, cur_best_len,
                base_defs=best_defs,
                edge_penalties=edge_pen_map,
                cpsat_workers=cpsat_workers,
                time_limit=cov_lim,
            )
            if sol_defs is None:
                continue
            if len(sol_defs) >= cur_best_len:
                if span_lim is None and len(best_prog) <= len(best_defs):
                    break
                continue

            cands_d = [sol_defs]
            if (time_limit - (time.monotonic() - t0)) >= 0.45:
                sw_s = setwalk_optimize_defs(
                    puzzle, sol_defs, time_budget=0.40, enable_pass3=True, n_threads=(cpsat_workers or 1)
                )
                if len(sw_s) < len(sol_defs):
                    cands_d.append(sw_s)

            accepted_c = False
            for d_cand in cands_d:
                try:
                    c_prog = _compile_fast_then_full(
                        puzzle, d_cand, len(best_prog), compile_trials,
                        max_time_s=max(0.25, time_limit - (time.monotonic() - t0)),
                    )
                    if len(c_prog) < len(best_prog) and verify_program(puzzle, c_prog).valid:
                        best_prog = c_prog
                        improved_pass = True
                        accepted_c = True
                except Exception as exc:
                    diag_warn("recombiner_compile", f"{puzzle.id} compile candidate failed", exc)
            if accepted_c or (time.monotonic() - t0) >= time_limit:
                break

            # Unguarded solve cut DAG nodes but spilled on 48 registers: ban worst newly added long-span edges
            if span_lim is None and (time.monotonic() - t0) < time_limit * 0.90:
                for rv, (op, a, b) in sol_defs.items():
                    e_cur = (op, min(a, b) if op in ("+", "*") else a, max(a, b) if op in ("+", "*") else b, rv)
                    if e_cur in base_edges:
                        continue
                    oa = orig_order.get(a, -1)
                    ob = orig_order.get(b, -1)
                    orv = orig_order.get(rv, -1)
                    if orv < 0:
                        if a not in seeds_set and b not in seeds_set and oa >= 0 and ob >= 0 and abs(oa - ob) >= 35:
                            banned.add((op, a, b, rv))
                            banned.add(e_cur)
                        continue
                    da = 0 if (a in seeds_set or oa < 0) else abs(orv - oa)
                    db = 0 if (b in seeds_set or ob < 0) else abs(orv - ob)
                    if da >= 35 or db >= 35:
                        banned.add((op, a, b, rv))
                        banned.add(e_cur)
                if banned and (time.monotonic() - t0) < time_limit * 0.90:
                    pool_ban = _reach_prune(clean_edges - banned, seeds_set, targets)
                    if pool_ban:
                        sol_ban = _solve_hypergraph_cover(
                            targets, seeds_set, pool_ban, cur_best_len,
                            base_defs=best_defs,
                            edge_penalties=edge_pen_map,
                            cpsat_workers=cpsat_workers,
                            time_limit=min(0.75, max(0.2, time_limit - (time.monotonic() - t0))),
                        )
                        if sol_ban is not None and len(sol_ban) < cur_best_len:
                            try:
                                p_ban = _compile_fast_then_full(
                                    puzzle, sol_ban, len(best_prog), compile_trials,
                                    max_time_s=max(0.25, time_limit - (time.monotonic() - t0)),
                                )
                                if len(p_ban) < len(best_prog) and verify_program(puzzle, p_ban).valid:
                                    best_prog = p_ban
                                    improved_pass = True
                                    break
                            except Exception as exc:
                                diag_warn("recombiner_compile_ban", f"{puzzle.id} span-ban compile failed", exc)

        # If best_prog currently incurs register spills and shrinking passes stalled,
        # penalize long-span base edges AND inject local zero-penalty bypass/recompute edges
        # so CP-SAT can trade extra local nodes for a zero-spill compile.
        if (
            not improved_pass
            and len(best_prog) > len(best_defs)
            and (time.monotonic() - t0) < time_limit * 0.90
        ):
            spill_excess = len(best_prog) - len(best_defs)
            spill_pen_map = dict(edge_pen_map)
            high_span_base = 0
            vl_sp = puzzle.value_limit
            all_known_vals = set(seeds_set) | {e[3] for e in clean_edges}
            local_by_step = sorted((pos, val) for val, pos in orig_order.items() if val not in seeds_set and pos >= 0)
            local_clone_edges: set[tuple[str, int, int, int]] = set()
            for e_b in base_edges:
                oa = orig_order.get(e_b[1], -99)
                ob = orig_order.get(e_b[2], -99)
                orv = orig_order.get(e_b[3], -99)
                da = 0 if (e_b[1] in seeds_set or oa < 0 or orv < 0) else abs(orv - oa)
                db = 0 if (e_b[2] in seeds_set or ob < 0 or orv < 0) else abs(orv - ob)
                if max(da, db) >= 24:
                    spill_pen_map[_norm_edge(*e_b)] = max(3, min(12, spill_excess + 2))
                    high_span_base += 1
                    rv_b = e_b[3]
                    if orv > 0 and len(local_clone_edges) < 512:
                        near_ws = [w for p_w, w in local_by_step if 0 < (orv - p_w) <= 18]
                        for w in near_ws:
                            if rv_b > w and (rv_b - w) in all_known_vals:
                                d_w = rv_b - w
                                o_dw = orig_order.get(d_w, -1)
                                if d_w in seeds_set or (o_dw >= 0 and abs(orv - o_dw) <= 22):
                                    ed_l = _norm_edge("+", w, d_w, rv_b)
                                    local_clone_edges.add(ed_l)
                                    spill_pen_map[ed_l] = 0
                            elif w > rv_b and (w - rv_b) in all_known_vals:
                                d_w = w - rv_b
                                o_dw = orig_order.get(d_w, -1)
                                if d_w in seeds_set or (o_dw >= 0 and abs(orv - o_dw) <= 22):
                                    ed_l = ("-", w, d_w, rv_b)
                                    local_clone_edges.add(ed_l)
                                    spill_pen_map[ed_l] = 0
                            if w > 1 and (rv_b % w) == 0:
                                q_w = rv_b // w
                                o_qw = orig_order.get(q_w, -1)
                                if q_w in seeds_set or (q_w in all_known_vals and o_qw >= 0 and abs(orv - o_qw) <= 22):
                                    ed_l = _norm_edge("*", w, q_w, rv_b)
                                    local_clone_edges.add(ed_l)
                                    spill_pen_map[ed_l] = 0
            if high_span_base > 0:
                spill_pool = clean_edges | local_clone_edges
                sol_sp = _solve_hypergraph_cover(
                    targets, seeds_set, spill_pool, len(best_prog),
                    base_defs=best_defs,
                    edge_penalties=spill_pen_map,
                    cpsat_workers=cpsat_workers,
                    time_limit=min(0.85, max(0.20, time_limit - (time.monotonic() - t0))),
                )
                if sol_sp is not None and len(sol_sp) < len(best_prog):
                    try:
                        p_sp = _compile_fast_then_full(
                            puzzle, sol_sp, len(best_prog), compile_trials,
                            max_time_s=max(0.25, time_limit - (time.monotonic() - t0)),
                        )
                        if len(p_sp) < len(best_prog) and verify_program(puzzle, p_sp).valid:
                            best_prog = p_sp
                            improved_pass = True
                    except Exception as exc:
                        diag_warn("recombiner_compile_spill", f"{puzzle.id} spill-relief compile failed", exc)

        if not improved_pass:
            break

    return best_prog
