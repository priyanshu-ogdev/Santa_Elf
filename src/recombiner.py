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

import math
import os
import time
from collections import Counter, defaultdict, deque
from typing import Optional

from src.utils import Instruction, Puzzle, apply_op, diag_info, diag_warn, iround_div, record_stage_time
from src.verifier import verify_program
from src.dag_compiler import compile_dag, register_aware_pebble_schedule
from src.postpass import remove_dead_ops
from src.sa_engine import extract_all_program_recipes, extract_program_defs
from src.setwalk_engine import setwalk_optimize_defs
from src.egraph_engine import extract_egglog_edges


def _backward_prune_to_targets(
    edges: list[tuple[str, int, int, int]] | set[tuple[str, int, int, int]],
    req_targets: list[int] | set[int],
    extra_roots: Optional[set[int]] = None,
) -> list[tuple[str, int, int, int]]:
    """Keep only edges whose outputs can reach at least one target (or `extra_roots`)."""
    by_rv: dict[int, list[tuple[str, int, int, int]]] = defaultdict(list)
    for e in edges:
        by_rv[e[3]].append(e)
    useful: set[int] = set(req_targets)
    if extra_roots:
        useful.update(extra_roots)
    q = deque(v for v in useful if v in by_rv)
    while q:
        rv = q.popleft()
        for _, a, b, _ in by_rv.get(rv, ()):
            if a not in useful:
                useful.add(a)
                if a in by_rv:
                    q.append(a)
            if b not in useful:
                useful.add(b)
                if b in by_rv:
                    q.append(b)
    return [e for e in edges if e[3] in useful]


def prune_edges_ancestor_safe(
    targets: list[int],
    free_set: set[int],
    edges: list[tuple[str, int, int, int]] | set[tuple[str, int, int, int]],
    *,
    edge_freq: Optional[Counter[tuple[str, int, int, int]] | dict[tuple[str, int, int, int], int]] = None,
    priority_vals: Optional[set[int] | list[int] | tuple[int, ...]] = None,
    base_defs: Optional[dict[int, tuple[str, int, int]]] = None,
    max_edges: int = 5500,
    per_prod_cap: int = 8,
    vl: Optional[int] = None,
) -> list[tuple[str, int, int, int]]:
    """
    Prune candidate hyperedges to `<= max_edges` while strictly preserving transitive
    acyclic ancestor closure back to `free_set` for all retained target, priority,
    and candidate intermediate recipes (zero orphaned high-weight target edges).
    """
    valid: list[tuple[str, int, int, int]] = []
    seen_raw: set[tuple[str, int, int, int]] = set()
    for e in edges:
        if e[3] in free_set or e[0] not in ("+", "-", "*", "/"):
            continue
        en = _norm_edge(*e)
        if en in seen_raw:
            continue
        if vl is not None and apply_op(en[0], en[1], en[2], vl) != en[3]:
            continue
        seen_raw.add(en)
        valid.append(en)
    if not valid:
        return []

    depth_v: dict[int, int] = {s: 0 for s in free_set}
    cost_v: dict[int, int] = {s: 0 for s in free_set}
    for _ in range(36):
        ch = False
        for _, a, b, rv in valid:
            da = depth_v.get(a)
            db = depth_v.get(b)
            if da is not None and db is not None:
                nd = 1 + (da if da >= db else db)
                if nd < depth_v.get(rv, 10**9):
                    depth_v[rv] = nd
                    ch = True
                mc = 1 + cost_v[a] + (0 if b == a else cost_v[b])
                if mc < cost_v.get(rv, 10**9):
                    cost_v[rv] = mc
                    ch = True
        if not ch:
            break

    base_keep = set(base_defs.keys()) if base_defs else None
    reach_valid = _backward_prune_to_targets(
        [e for e in valid if e[1] in depth_v and e[2] in depth_v and e[3] in depth_v],
        targets,
        extra_roots=base_keep,
    )
    if len(reach_valid) <= max_edges:
        return reach_valid

    freq_map = edge_freq or {}
    t_set = set(targets)
    prio_set = (set(priority_vals) | t_set) if priority_vals else set(t_set)

    def _get_freq(e: tuple[str, int, int, int]) -> int:
        op, a, b, rv = e
        f = int(freq_map.get(e, 0))
        if f == 0 and op in ("+", "*"):
            f = max(int(freq_map.get((op, b, a, rv), 0)), f)
        return f

    by_prod: dict[int, list[tuple[str, int, int, int]]] = defaultdict(list)
    for e in reach_valid:
        by_prod[e[3]].append(e)

    # Cheapest strictly-lower-depth acyclic producer per reachable value (prevents cycle traps)
    best_in: dict[int, tuple[str, int, int, int]] = {}
    for rv, elist in by_prod.items():
        dr = depth_v[rv]
        best_in[rv] = min(
            elist,
            key=lambda e: (
                0 if max(depth_v[e[1]], depth_v[e[2]]) < dr else 1,
                cost_v.get(e[1], 999) + (0 if e[2] == e[1] else cost_v.get(e[2], 999)),
                -_get_freq(e),
                e,
            ),
        )

    kept_set: set[tuple[str, int, int, int]] = set()
    kept_list: list[tuple[str, int, int, int]] = []
    closed_nodes: set[int] = set(free_set)

    def _ensure_node_closure(node: int) -> None:
        if node in closed_nodes:
            return
        stk: list[tuple[int, int]] = [(node, 0)]
        vis_local: set[int] = set()
        while stk:
            u, ph = stk.pop()
            if u in closed_nodes:
                continue
            if ph == 0:
                if u in vis_local or u not in best_in:
                    continue
                vis_local.add(u)
                _, pa, pb, _ = best_in[u]
                stk.append((u, 1))
                if pa not in closed_nodes and pa not in vis_local:
                    stk.append((pa, 0))
                if pb not in closed_nodes and pb != pa and pb not in vis_local:
                    stk.append((pb, 0))
            else:
                eu = best_in.get(u)
                closed_nodes.add(u)
                if eu is not None and eu not in kept_set:
                    kept_set.add(eu)
                    kept_list.append(eu)

    def _add_with_closure(e: tuple[str, int, int, int]) -> None:
        _ensure_node_closure(e[1])
        if e[2] != e[1]:
            _ensure_node_closure(e[2])
        if e not in kept_set and e[1] in closed_nodes and e[2] in closed_nodes:
            kept_set.add(e)
            kept_list.append(e)
            closed_nodes.add(e[3])

    # 1. Unconditionally pin the full transitive closure of reachable base_defs FIRST
    reach_set = set(reach_valid)
    pinned_base_n = 0
    if base_defs:
        rem_b = {rv: spec for rv, spec in base_defs.items() if rv not in free_set}
        prog_b = True
        while rem_b and prog_b:
            prog_b = False
            for rv in sorted(rem_b.keys()):
                op, a, b = rem_b[rv]
                en = _norm_edge(op, a, b, rv)
                if a in closed_nodes and b in closed_nodes and en in reach_set:
                    if en not in kept_set:
                        kept_set.add(en)
                        kept_list.append(en)
                        pinned_base_n += 1
                    closed_nodes.add(rv)
                    del rem_b[rv]
                    prog_b = True

    # 2. Ground every target & priority backbone node strictly back to free_set
    for tv in sorted(prio_set):
        if tv in depth_v and tv not in closed_nodes:
            _ensure_node_closure(tv)

    # 3. Fill remaining budget up to max_edges with top-ranked edges while preserving transitive closure
    eff_max_e = max(int(max_edges), len(kept_list) if pinned_base_n > 0 and len(kept_list) <= max(int(max_edges), pinned_base_n) else int(max_edges))
    if pinned_base_n > int(max_edges):
        eff_max_e = pinned_base_n
    ranked = sorted(
        reach_valid,
        key=lambda e: (
            0 if e[3] in t_set else (1 if e[3] in prio_set else 2),
            -_get_freq(e),
            cost_v.get(e[1], 999) + (0 if e[2] == e[1] else cost_v.get(e[2], 999)),
            e[3].bit_length(),
            e,
        ),
    )
    prod_cnt: Counter[int] = Counter(e[3] for e in kept_list)
    for e in ranked:
        if len(kept_list) >= eff_max_e:
            break
        if e in kept_set:
            continue
        rv = e[3]
        cap_rv = 3 if rv <= 32 else (per_prod_cap + 4 if rv in t_set else per_prod_cap)
        if prod_cnt[rv] >= cap_rv:
            continue
        _add_with_closure(e)
        if e in kept_set:
            prod_cnt[rv] += 1

    return kept_list[:eff_max_e]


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
    max_cand_edges: int = 5500,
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
    filt_edges = _backward_prune_to_targets(
        [
            e for e in filt_edges
            if e[0] in ("+", "-", "*", "/") and e[1] in reachable and e[2] in reachable and e[3] in reachable
        ],
        req_targets,
    )
    if all(t in free_set for t in req_targets):
        return {}
    if not all(t in reachable for t in req_targets) or not filt_edges:
        return None

    eff_cand = int(max_cand_edges)
    if float(time_limit) <= 0.85:
        eff_cand = min(eff_cand, 3200)
    elif float(time_limit) <= 1.7:
        eff_cand = min(eff_cand, 4500)

    # Extract exact acyclic reachable transitive closure of base_defs grounded in free_set
    base_closure: dict[int, tuple[str, int, int]] = {}
    base_closure_edges: set[tuple[str, int, int, int]] = set()
    filt_norm_pre = {_norm_edge(*e) for e in filt_edges}
    if base_defs:
        cand_b_reach: dict[int, tuple[str, int, int]] = {}
        b_reach: set[int] = set(free_set)
        rem_bc = {rv: spec for rv, spec in base_defs.items() if rv not in free_set}
        prog_bc = True
        while rem_bc and prog_bc:
            prog_bc = False
            for rv in list(rem_bc.keys()):
                op, a, b = rem_bc[rv]
                if a in b_reach and b in b_reach and _norm_edge(op, a, b, rv) in filt_norm_pre:
                    cand_b_reach[rv] = (op, a, b)
                    b_reach.add(rv)
                    del rem_bc[rv]
                    prog_bc = True
        if all(t in b_reach for t in req_targets):
            stk_bc = [t for t in req_targets if t not in free_set]
            vis_bc = set(free_set)
            while stk_bc:
                u = stk_bc.pop()
                if u in vis_bc or u not in cand_b_reach:
                    continue
                vis_bc.add(u)
                op, a, b = cand_b_reach[u]
                base_closure[u] = (op, a, b)
                base_closure_edges.add(_norm_edge(op, a, b, u))
                stk_bc.append(a)
                if b != a:
                    stk_bc.append(b)

    if len(filt_edges) > eff_cand:
        # Compute shortest tree depth, optimistic marginal cost, and multi-target reuse bitmasks;
        # retain base_defs closure + ancestor-closed Top-24/producer <= max_cand_edges.
        depth_v: dict[int, int] = {s: 0 for s in free_set}
        cost_v: dict[int, int] = {s: 0 for s in free_set}
        for _ in range(36):
            ch_d = False
            for _, a, b, rv in filt_edges:
                da, db = depth_v.get(a), depth_v.get(b)
                if da is not None and db is not None:
                    cd = 1 + (da if da >= db else db)
                    if cd < depth_v.get(rv, 10**9):
                        depth_v[rv] = cd
                        ch_d = True
                    mc = 1 + cost_v[a] + (0 if b == a else cost_v[b])
                    if mc < cost_v.get(rv, 10**9):
                        cost_v[rv] = mc
                        ch_d = True
            if not ch_d:
                break
        base_set_e: set[tuple[str, int, int, int]] = set(base_closure_edges)
        if base_defs and not base_set_e:
            for rv, (op, a, b) in base_defs.items():
                en_b = _norm_edge(op, a, b, rv)
                base_set_e.add((op, a, b, rv))
                base_set_e.add(en_b)
        t_req_set = set(req_targets)
        by_prod: dict[int, list[tuple[str, int, int, int]]] = defaultdict(list)
        prod_freq: Counter[int] = Counter()
        for e in filt_edges:
            by_prod[e[3]].append(e)
            prod_freq[e[1]] += 1
            if e[2] != e[1]:
                prod_freq[e[2]] += 1

        # Downward target-cone bitmasks across lowest-cost edges give exact multi-target reuse counts
        t_mask: dict[int, int] = {t: (1 << i) for i, t in enumerate(req_targets)}
        sorted_prods = sorted(by_prod.keys(), key=lambda rv: (-depth_v.get(rv, 0), -cost_v.get(rv, 0)))
        for rv in sorted_prods:
            tm = t_mask.get(rv, 0)
            if tm == 0:
                continue
            top_in = sorted(
                by_prod[rv],
                key=lambda e: (
                    0 if e in base_set_e else 1,
                    1 + cost_v.get(e[1], 999) + (0 if e[2] == e[1] else cost_v.get(e[2], 999)),
                ),
            )[:4]
            for _, a, b, _ in top_in:
                if a not in free_set:
                    t_mask[a] = t_mask.get(a, 0) | tm
                if b != a and b not in free_set:
                    t_mask[b] = t_mask.get(b, 0) | tm

        def _edge_rank_key(e: tuple[str, int, int, int]) -> tuple[int, int, int, int, int, tuple[str, int, int, int]]:
            op, a, b, rv = e
            is_b = 0 if e in base_set_e else 1
            pen = edge_penalties.get(e, 1) if edge_penalties else 1
            marg_c = 1 + cost_v.get(a, 999) + (0 if b == a else cost_v.get(b, 999)) + max(0, pen - 1)
            t_ru = t_mask.get(rv, 0).bit_count() if rv in t_mask else 0
            reuse_sc = t_ru * 64 + min(63, prod_freq.get(rv, 0))
            d_e = max(depth_v.get(a, 999), depth_v.get(b, 999))
            return (is_b, marg_c, -reuse_sc, 0 if rv in t_req_set else 1, d_e, e)

        top_per_prod: list[tuple[str, int, int, int]] = []
        for rv, el in by_prod.items():
            el_sorted = sorted(el, key=_edge_rank_key)
            top_per_prod.extend(el_sorted[:24])
        ranked_cand = sorted(dict.fromkeys(top_per_prod), key=_edge_rank_key)
        kept_e: set[tuple[str, int, int, int]] = set()
        closed_r: set[int] = set(free_set)
        # Unconditionally lock full base_closure first in topological order from free_set
        for rv_b, (op_b, a_b, b_b) in base_closure.items():
            en_b = _norm_edge(op_b, a_b, b_b, rv_b)
            for fe in by_prod.get(rv_b, ()):
                if fe == en_b or _norm_edge(*fe) == en_b:
                    kept_e.add(fe)
                    break
            closed_r.add(rv_b)
        best_prod_e = {
            rv: min(
                el,
                key=lambda e: (
                    0 if max(depth_v.get(e[1], 999), depth_v.get(e[2], 999)) < depth_v.get(rv, 999) else 1,
                    *_edge_rank_key(e),
                ),
            )
            for rv, el in by_prod.items()
        }

        def _add_closure_e(node_v: int) -> None:
            if node_v in closed_r:
                return
            stk_c: list[tuple[int, int]] = [(node_v, 0)]
            vis_c: set[int] = set()
            while stk_c:
                u, ph = stk_c.pop()
                if u in closed_r:
                    continue
                if ph == 0:
                    eu = best_prod_e.get(u)
                    if eu is None or u in vis_c:
                        continue
                    vis_c.add(u)
                    stk_c.append((u, 1))
                    if eu[1] not in closed_r and eu[1] not in vis_c:
                        stk_c.append((eu[1], 0))
                    if eu[2] not in closed_r and eu[2] != eu[1] and eu[2] not in vis_c:
                        stk_c.append((eu[2], 0))
                else:
                    eu = best_prod_e.get(u)
                    closed_r.add(u)
                    if eu is not None:
                        kept_e.add(eu)

        for t in req_targets:
            _add_closure_e(t)
        eff_cand_tot = max(eff_cand, len(kept_e))
        for e in ranked_cand:
            if len(kept_e) >= eff_cand_tot:
                break
            _add_closure_e(e[1])
            if e[2] != e[1]:
                _add_closure_e(e[2])
            if len(kept_e) < eff_cand_tot and e[1] in closed_r and e[2] in closed_r:
                kept_e.add(e)
                closed_r.add(e[3])
        # Re-verify reachability from free_set on pruned set
        r_pr = set(free_set)
        ch_r = True
        kept_list = list(kept_e)
        while ch_r:
            ch_r = False
            for _, a, b, rv in kept_list:
                if rv not in r_pr and a in r_pr and b in r_pr:
                    r_pr.add(rv)
                    ch_r = True
        pruned_filt = [e for e in kept_list if e[1] in r_pr and e[2] in r_pr and e[3] in r_pr]
        if all(t in r_pr for t in req_targets):
            filt_edges = pruned_filt
            reachable = r_pr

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

    # Build fast greedy warm-start defs if base_closure is absent/incomplete so CP-SAT starts feasible at t=0
    base_all_present = bool(base_closure) and all(t in base_closure or t in free_set for t in req_targets)
    hint_defs = base_closure if base_all_present else None
    warm_defs: Optional[dict[int, tuple[str, int, int]]] = None
    if not hint_defs:
        dv_w: dict[int, int] = {s: 0 for s in free_set}
        cv_w: dict[int, int] = {s: 0 for s in free_set}
        for _ in range(36):
            chw = False
            for _, a, b, rv in filt_edges:
                da, db = dv_w.get(a), dv_w.get(b)
                if da is not None and db is not None:
                    cd = 1 + (da if da >= db else db)
                    if cd < dv_w.get(rv, 10**9):
                        dv_w[rv] = cd
                        chw = True
                    mc = 1 + cv_w[a] + (0 if b == a else cv_w[b])
                    if mc < cv_w.get(rv, 10**9):
                        cv_w[rv] = mc
                        chw = True
            if not chw:
                break
        by_p_w: dict[int, list[tuple[str, int, int, int]]] = defaultdict(list)
        use_deg_w: Counter[int] = Counter()
        for e in filt_edges:
            by_p_w[e[3]].append(e)
            use_deg_w[e[1]] += 1
            if e[2] != e[1]:
                use_deg_w[e[2]] += 1
        best_pw: dict[int, tuple[str, int, int, int]] = {}
        for rv, el in by_p_w.items():
            dr = dv_w.get(rv, 10**9)
            best_pw[rv] = min(
                el,
                key=lambda e: (
                    0 if max(dv_w.get(e[1], 10**9), dv_w.get(e[2], 10**9)) < dr else 1,
                    1 + (0 if e[1] in free_set else max(1, cv_w.get(e[1], 999)) // min(4, max(1, use_deg_w[e[1]])))
                    + (0 if (e[2] == e[1] or e[2] in free_set) else max(1, cv_w.get(e[2], 999)) // min(4, max(1, use_deg_w[e[2]]))),
                    e,
                ),
            )
        w_dict: dict[int, tuple[str, int, int]] = {}
        vis_w: set[int] = set(free_set)
        ok_w = True
        for t in req_targets:
            if t in vis_w:
                continue
            stk_w: list[tuple[int, int]] = [(t, 0)]
            vis_loc_w: set[int] = set()
            while stk_w:
                u, ph = stk_w.pop()
                if u in vis_w:
                    continue
                if ph == 0:
                    eu = best_pw.get(u)
                    if eu is None or u in vis_loc_w:
                        ok_w = False
                        break
                    vis_loc_w.add(u)
                    stk_w.append((u, 1))
                    if eu[1] not in vis_w:
                        stk_w.append((eu[1], 0))
                    if eu[2] != eu[1] and eu[2] not in vis_w:
                        stk_w.append((eu[2], 0))
                else:
                    eu = best_pw.get(u)
                    if eu is not None:
                        vis_w.add(u)
                        w_dict[u] = (eu[0], eu[1], eu[2])
            if not ok_w:
                break
        if ok_w and all(t in w_dict or t in free_set for t in req_targets):
            warm_defs = w_dict
            if not hint_defs:
                hint_defs = warm_defs

    base_edges_norm: set[tuple[str, int, int, int]] = set()
    topo_rank: dict[int, int] = {s: 0 for s in free_set}
    if hint_defs:
        base_edges_norm = {_norm_edge(op, a, b, rv) for rv, (op, a, b) in hint_defs.items()}
        rem_t = {k: v for k, v in hint_defs.items() if k not in free_set}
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
        if hint_defs:
            model.AddHint(use_v[i], 1 if v in hint_defs else 0)
            if v in topo_rank:
                model.AddHint(rank[i], topo_rank[v])

    for t in req_targets:
        if t not in free_set:
            model.Add(use_v[val_to_idx[t]] == 1)

    if base_all_present:
        max_cpsat_nodes = len(base_closure) if cur_best_len <= len(base_closure) else (cur_best_len - 1)
        model.Add(sum(use_v) <= max_cpsat_nodes)
    elif warm_defs is not None and len(warm_defs) < cur_best_len:
        model.Add(sum(use_v) <= len(warm_defs))
    elif cur_best_len < 10**8:
        model.Add(sum(use_v) <= int(cur_best_len))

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
        elif len(filt_edges) <= 1800 or rem_cp < 1.15:
            nw = 1
        else:
            nw = min(8, max(2, os.cpu_count() or 4))
    else:
        nw = 1 if (len(filt_edges) <= 1800 or rem_cp < 1.15) else max(1, int(num_workers))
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
        if warm_defs is not None and len(warm_defs) <= cur_best_len:
            return warm_defs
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
    *,
    deadline: Optional[float] = None,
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

    # Fast 1-op synthesis lookup map over `small_sorted` for missing p1 / q1 / err
    sm_synth: dict[int, list[tuple[str, int, int, int]]] = {}
    sm_base = set(small_sorted[:64])
    for ia_s, va_s in enumerate(small_sorted[:48]):
        for vb_s in small_sorted[ia_s:48]:
            for op_s, x_s, y_s in (("+", va_s, vb_s), ("*", va_s, vb_s)):
                rv_s = apply_op(op_s, x_s, y_s, vl)
                if rv_s is not None and 2 <= rv_s <= 2_000_000 and rv_s not in sm_base and rv_s not in sm_synth:
                    sm_synth[rv_s] = [(op_s, x_s, y_s, rv_s)]
            if va_s != vb_s:
                hi_s, lo_s = (va_s, vb_s) if va_s > vb_s else (vb_s, va_s)
                if (hi_s - lo_s) not in sm_base and (hi_s - lo_s) not in sm_synth:
                    sm_synth[hi_s - lo_s] = [("-", hi_s, lo_s, hi_s - lo_s)]

    def _emit_small(val_s: int) -> bool:
        if val_s <= 1 or val_s in all_vals:
            return True
        if val_s in sm_synth:
            for e_s in sm_synth[val_s]:
                edge_set.add(e_s)
            return True
        return False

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
        if deadline is not None and time.monotonic() >= deadline:
            break
        for ti in src_pool:
            if ti >= tj:
                break
            q0 = tj // ti
            for q in (q0, q0 + 1):
                if 1 <= q <= 250 and q * ti <= vl:
                    prod = q * ti
                    err = abs(tj - prod)
                    if err == 0 and q > 1 and _emit_small(q):
                        edge_set.add(("*", ti, q, tj))
                    elif err > 0 and err * 200 <= tj and (err in all_vals or err in sm_synth) and (q == 1 or _emit_small(q)):
                        if q > 1:
                            edge_set.add(("*", ti, q, prod))
                        _emit_small(err)
                        edge_set.add(("+" if tj > prod else "-", prod, err, tj))
                    if q >= 2 and err > 0:
                        delta_s = tj - prod
                        g_q = math.gcd(q, abs(delta_s))
                        k_cands = [g_q] if g_q > 1 else []
                        for kf in (2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 22, 23, 27, 31, 50):
                            if kf not in k_cands and (q % kf) == 0 and kf < q:
                                k_cands.append(kf)
                        for kf in k_cands[:3]:
                            qp = q // kf
                            pre_d = iround_div(delta_s, kf)
                            if pre_d == 0:
                                continue
                            base_in = qp * ti if qp > 1 else ti
                            inner = base_in + pre_d
                            rem_p = tj - kf * inner
                            if inner <= 0 or inner > vl or abs(rem_p) > max(32, kf):
                                continue
                            if (qp == 1 or _emit_small(qp)) and _emit_small(kf) and _emit_small(abs(pre_d)) and (rem_p == 0 or _emit_small(abs(rem_p))):
                                if qp > 1:
                                    edge_set.add(("*", ti, qp, base_in))
                                edge_set.add(("+" if pre_d > 0 else "-", base_in, abs(pre_d), inner))
                                if rem_p == 0:
                                    edge_set.add(("*", inner, kf, tj))
                                else:
                                    outer = kf * inner
                                    if outer <= vl:
                                        edge_set.add(("*", inner, kf, outer))
                                        edge_set.add(("+" if rem_p > 0 else "-", outer, abs(rem_p), tj))
            p0, q_0, p1, q_1 = 0, 1, 1, 0
            x, y = tj, ti
            while y:
                k = x // y
                p2, q2 = k * p1 + p0, k * q_1 + q_0
                if q2 > 24 or p2 > 250:
                    break
                p0, q_0, p1, q_1 = p1, q_1, p2, q2
                x, y = y, x - k * y
                if q_1 <= 1 or p1 <= 0:
                    continue
                lhs = p1 * ti
                rhs = q_1 * tj
                if max(lhs, rhs) > vl:
                    continue
                err = abs(rhs - lhs)
                if err * 200 > rhs:
                    continue
                if lhs == rhs and _emit_small(q_1) and (p1 == 1 or _emit_small(p1)):
                    if p1 > 1:
                        edge_set.add(("*", ti, p1, lhs))
                    edge_set.add(("/", lhs, q_1, tj))
                elif err > 0 and (err in all_vals or err in sm_synth) and _emit_small(q_1) and (p1 == 1 or _emit_small(p1)):
                    if p1 > 1:
                        edge_set.add(("*", ti, p1, lhs))
                    _emit_small(err)
                    edge_set.add(("+" if rhs > lhs else "-", lhs, err, rhs))
                    edge_set.add(("/", rhs, q_1, tj))


def _inject_global_closure_edges(
    puzzle: Puzzle,
    ref_defs: dict[int, tuple[str, int, int]],
    edge_set: set[tuple[str, int, int, int]],
    targets: list[int],
    *,
    max_r1_multi: int = 180,
    deadline: Optional[float] = None,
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

    # 1. Rank-free All-Pairs V op V -> V closure (scaled to DAG size so compact puzzles never bloat)
    ap_added = 0
    ap_budget = min(1600, max(160, len(ref_defs) * 20))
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
        if deadline is not None and (i & 7) == 0 and time.monotonic() >= deadline:
            break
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

    # Cap R1 scan operands to core DAG nodes, small multipliers, and diverse value quantiles
    # so large external GPU edge pools never trigger O(|ref| * 60k) Python stalls.
    vals_r1_set = (ref_set & vset) | set(vals[:140]) | set(vals[-80:])
    if len(vals) > len(vals_r1_set):
        rem_r1 = max(1, 760 - min(520, len(vals_r1_set)))
        step_r1 = max(1, len(vals) // rem_r1)
        vals_r1_set.update(vals[::step_r1])
    vals_r1 = sorted(vals_r1_set)[:900]

    r1_hits: dict[int, list[tuple[str, int, int, int]]] = defaultdict(list)
    probe_targets = [k for k, cs in cone_sz.items() if cs >= 3 or k in ts_set]
    for p_idx, tv in enumerate(probe_targets):
        if deadline is not None and (p_idx & 7) == 0 and time.monotonic() >= deadline:
            break
        for c in vals_r1:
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
    useful = _backward_prune_to_targets(
        {_norm_edge(*e) for e in edges if e[1] in reachable and e[2] in reachable and e[3] in reachable},
        targets,
    )
    return set(useful)


def _compile_fast_then_full(
    puzzle: Puzzle,
    d_cand: dict[int, tuple[str, int, int]],
    best_len: int,
    compile_trials: int,
    *,
    max_time_s: Optional[float] = None,
    n_threads: Optional[int] = None,
) -> list[Instruction]:
    """Screen spills cheaply at `<=24` compiler trials before spending full trials."""
    t_fast = min(24, max(4, int(compile_trials)))
    t_f_bud = min(0.35, max_time_s * 0.35) if max_time_s is not None else 0.35
    p_fast = remove_dead_ops(puzzle, compile_dag(puzzle, d_cand, n_trials=t_fast, max_time_s=t_f_bud, n_threads=n_threads))
    if compile_trials <= t_fast or len(p_fast) > best_len + 6 or (max_time_s is not None and max_time_s < 0.45):
        return p_fast
    t_full_bud = min(1.8, max(0.35, (max_time_s - t_f_bud))) if max_time_s is not None else 2.2
    p_full = remove_dead_ops(puzzle, compile_dag(puzzle, d_cand, n_trials=compile_trials, max_time_s=t_full_bud, n_threads=n_threads))
    return p_full if (len(p_full) < len(p_fast) and verify_program(puzzle, p_full).valid) else p_fast


def _prune_global_hyperedge_pool(
    clean_edges: set[tuple[str, int, int, int]],
    base_edges: set[tuple[str, int, int, int]],
    edge_freq: Counter[tuple[str, int, int, int]],
    seeds_set: set[int],
    targets: list[int],
    max_edges: int = 5500,
    priority_edges: Optional[set[tuple[str, int, int, int]]] = None,
    base_defs: Optional[dict[int, tuple[str, int, int]]] = None,
) -> set[tuple[str, int, int, int]]:
    """Trim huge multi-trace edge pools down to ancestor-closed high-sharing hyperedges."""
    if len(clean_edges) <= max_edges:
        return clean_edges
    prio_vals: set[int] = {e[3] for e in (priority_edges or ())} | {e[3] for e in base_edges}
    eff_freq: Counter[tuple[str, int, int, int]] = Counter(edge_freq)
    for e in base_edges & clean_edges:
        eff_freq[e] += 1_000_000
    if priority_edges:
        for e in priority_edges & clean_edges:
            eff_freq[e] += 50_000
    b_map = base_defs if base_defs is not None else {e[3]: e[:3] for e in base_edges if e[3] not in seeds_set}
    pruned_list = prune_edges_ancestor_safe(
        targets, seeds_set, clean_edges,
        edge_freq=eff_freq, priority_vals=prio_vals, base_defs=b_map, max_edges=max_edges,
    )
    pruned = _reach_prune(set(pruned_list), seeds_set, targets) if pruned_list else None
    return pruned if pruned else clean_edges


def _windowed_cross_trace_milp(
    puzzle: Puzzle,
    best_defs: dict[int, tuple[str, int, int]],
    best_prog: list[Instruction],
    clean_edges: set[tuple[str, int, int, int]],
    edge_freq: Counter[tuple[str, int, int, int]],
    targets: list[int],
    seeds_set: set[int],
    *,
    cpsat_workers: Optional[int] = None,
    time_budget: float = 1.5,
    compile_trials: int = 96,
) -> tuple[dict[int, tuple[str, int, int]], list[Instruction]]:
    """
    Windowed Cross-Trace Exact CP-SAT MILP over overlapping 4-8 target neighborhoods.
    For each target window W, freezes rest-of-DAG nodes `keep_other`, admits every
    alternative trace hyperedge reaching W plus 1-op reuse bridges across `free_set`,
    and solves exact minimum acyclic cover on the focused subproblem.
    """
    if len(targets) < 3 or time_budget < 0.15:
        return best_defs, best_prog

    # Warm lazy OR-Tools C++ solver / egglog once per process before starting wall-clock budget
    if not globals().get("_RECOMB_WARMED"):
        try:
            from ortools.sat.python import cp_model as _cp_warm
            _m_w = _cp_warm.CpModel()
            _x_w = _m_w.NewBoolVar("w")
            _m_w.Add(_x_w == 1)
            _s_w = _cp_warm.CpSolver()
            _s_w.parameters.max_time_in_seconds = 0.05
            _s_w.Solve(_m_w)
            from src.egraph_engine import _get_egglog_arith
            _get_egglog_arith()
            globals()["_RECOMB_WARMED"] = True
        except Exception:
            pass

    t0 = time.monotonic()
    vl = puzzle.value_limit
    cur_defs = dict(best_defs)
    cur_prog = list(best_prog)

    def _prune_req(dmap: dict[int, tuple[str, int, int]], req: list[int]) -> dict[int, tuple[str, int, int]]:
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
            stk.append(a)
            stk.append(b)
        return keep

    ts_bits = sorted(targets, key=lambda t: (t.bit_length(), t))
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

    seen_w: set[frozenset[int]] = set()
    windows: list[tuple[int, list[int]]] = []
    for cl in val_users.values():
        if 2 <= len(cl) <= 8:
            fs = frozenset(cl)
            if fs not in seen_w:
                seen_w.add(fs)
                ko = _prune_req(cur_defs, [x for x in targets if x not in fs])
                windows.append((len(cur_defs) - len(ko), sorted(fs)))
    for w_sz in (3, 4, 6, 8):
        if len(ts_bits) < w_sz or (w_sz == 3 and len(ts_bits) > 6):
            continue
        step_w = max(2, w_sz // 2)
        for wi in range(0, len(ts_bits) - w_sz + 1, step_w):
            fs = frozenset(ts_bits[wi : wi + w_sz])
            if fs not in seen_w:
                seen_w.add(fs)
                ko = _prune_req(cur_defs, [x for x in targets if x not in fs])
                windows.append((len(cur_defs) - len(ko), sorted(fs)))

    windows.sort(key=lambda it: (-it[0], it[1]))
    no_imp = 0
    for _, win_ts in windows[:16]:
        rem_t = time_budget - (time.monotonic() - t0)
        if rem_t < 0.16 or (no_imp >= 6 and rem_t < time_budget * 0.55):
            break
        w_set = set(win_ts)
        keep_other = _prune_req(cur_defs, [x for x in targets if x not in w_set])
        free_set = seeds_set | set(keep_other.keys())
        base_sub = {u: e for u, e in cur_defs.items() if u not in keep_other}
        cur_sub_len = len(base_sub)
        if cur_sub_len <= 2:
            continue

        # Collect window-reachable edges from ALL trace variants
        win_edges: set[tuple[str, int, int, int]] = {
            (op, a, b, rv) for rv, (op, a, b) in base_sub.items()
        }
        cand_pool = [e for e in clean_edges if e[3] not in free_set]
        if len(cand_pool) > 1200:
            cand_pool.sort(key=lambda e: (-edge_freq.get(e, 0), 0 if e[3] in w_set else 1, e[3]))
            cand_pool = cand_pool[:1200]
        reach_w = set(free_set)
        for _ in range(4):
            prog = False
            for op, a, b, rv in cand_pool:
                if a in reach_w and b in reach_w:
                    win_edges.add((op, a, b, rv))
                    if rv not in reach_w:
                        reach_w.add(rv)
                        prog = True
            if not prog:
                break

        # Also admit direct 1-op reuse shortcuts from existing free_set intermediates into win_ts
        free_small = sorted(v for v in free_set if v <= 65536)[:48]
        for wt in win_ts:
            for sv in free_small:
                if sv > 1 and wt % sv == 0 and (wt // sv) in free_set:
                    win_edges.add(("*", sv, wt // sv, wt))
                if wt > sv and (wt - sv) in free_set:
                    win_edges.add(("+", sv, wt - sv, wt))
                if wt + sv <= vl and (wt + sv) in free_set:
                    win_edges.add(("-", wt + sv, sv, wt))

        win_pruned = _reach_prune(win_edges, free_set, win_ts)
        if not win_pruned or len(win_pruned) <= cur_sub_len:
            no_imp += 1
            continue

        sol_w = _solve_recombine_cpsat(
            win_ts, free_set, sorted(win_pruned), cur_sub_len,
            base_defs=base_sub, num_workers=cpsat_workers,
            time_limit=min(0.28, rem_t * 0.75),
        )
        if sol_w is not None and len(sol_w) < cur_sub_len:
            cand_defs = dict(keep_other)
            cand_defs.update(sol_w)
            cand_pruned = _prune_req(cand_defs, targets)
            if len(cand_pruned) < len(cur_defs) and all(t in cand_pruned or t in seeds_set for t in targets):
                try:
                    c_prog = _compile_fast_then_full(
                        puzzle, cand_pruned, len(cur_prog), compile_trials,
                        max_time_s=min(0.45, max(0.15, time_budget - (time.monotonic() - t0))),
                        n_threads=cpsat_workers,
                    )
                    if len(c_prog) < len(cur_prog) and verify_program(puzzle, c_prog).valid:
                        cur_defs = cand_pruned
                        cur_prog = c_prog
                        no_imp = 0
                        continue
                except Exception:
                    pass
        no_imp += 1
    return cur_defs, cur_prog


def _program_value_order(
    puzzle: Puzzle,
    prog: list[Instruction],
    seeds_set: set[int],
) -> dict[int, int]:
    """Return first instruction step index producing each value in `prog` (-1 for seeds)."""
    regs_s: list[Optional[int]] = [None] * puzzle.registers
    for i_s, sv in enumerate(puzzle.seeds):
        regs_s[i_s] = sv
    order_map: dict[int, int] = {s: -1 for s in seeds_set}
    vl = puzzle.value_limit
    for step_i, ins in enumerate(prog):
        va, vb = regs_s[ins.src1], regs_s[ins.src2]
        rv = apply_op(ins.op, va, vb, vl) if (va is not None and vb is not None) else None
        if rv is not None:
            regs_s[ins.dst] = rv
            if rv not in order_map:
                order_map[rv] = step_i
    return order_map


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

    # Warm lazy OR-Tools C++ solver / egglog once per process before starting wall-clock budget
    if not globals().get("_RECOMB_WARMED"):
        try:
            from ortools.sat.python import cp_model as _cp_warm
            _m_w = _cp_warm.CpModel()
            _x_w = _m_w.NewBoolVar("w")
            _m_w.Add(_x_w == 1)
            _s_w = _cp_warm.CpSolver()
            _s_w.parameters.max_time_in_seconds = 0.05
            _s_w.Solve(_m_w)
            from src.egraph_engine import _get_egglog_arith
            _get_egglog_arith()
            globals()["_RECOMB_WARMED"] = True
        except Exception:
            pass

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
        edge_freq: Counter[tuple[str, int, int, int]] = Counter(base_edges)
        alg_edges: set[tuple[str, int, int, int]] = set()
        variant_defs: list[dict[int, tuple[str, int, int]]] = [best_defs]
        if pass_idx == 0:
            for p in valid_progs:
                if p is not best_prog:
                    d_v = extract_program_defs(puzzle, p)
                    if d_v and len(d_v) <= len(best_defs) + 48:
                        variant_defs.append(d_v)
                for op, a, b, rv in extract_all_program_recipes(puzzle, p):
                    if apply_op(op, a, b, puzzle.value_limit) == rv:
                        ne = _norm_edge(op, a, b, rv)
                        edge_set.add(ne)
                        edge_freq[ne] += 1
            if extra_defs:
                for dmap in extra_defs:
                    if dmap:
                        variant_defs.append(dmap)
                    for rv, (op, a, b) in dmap.items():
                        if rv not in seeds_set and apply_op(op, a, b, puzzle.value_limit) == rv:
                            ne = _norm_edge(op, a, b, rv)
                            edge_set.add(ne)
                            edge_freq[ne] += 1
            if extra_recipes:
                tgt_set_ext = set(targets)
                ref_vals_ext: set[int] = set(seeds_set) | tgt_set_ext
                for dmap in variant_defs:
                    ref_vals_ext.update(dmap.keys())
                ext_counts: Counter[tuple[str, int, int, int]] = Counter()
                for op, a, b, rv in extra_recipes:
                    if rv not in seeds_set and apply_op(op, a, b, puzzle.value_limit) == rv:
                        ext_counts[_norm_edge(op, a, b, rv)] += 1
                if len(ext_counts) > 6000:
                    kept_ext = prune_edges_ancestor_safe(
                        targets, seeds_set, list(ext_counts.keys()),
                        edge_freq=ext_counts,
                        priority_vals=ref_vals_ext,
                        base_defs=best_defs,
                        max_edges=6000,
                        vl=puzzle.value_limit,
                    )
                    for ne in kept_ext:
                        edge_set.add(ne)
                        edge_freq[ne] += min(ext_counts.get(ne, 1), 3)
                else:
                    for ne, cnt in ext_counts.items():
                        edge_set.add(ne)
                        edge_freq[ne] += min(cnt, 3)

            fast_gpu_mode = bool(extra_recipes and len(extra_recipes) >= 200 and time_limit <= 2.4)
            # Deduplicate variant DAGs before passing up to 8 distinct structures into Rust egglog
            uniq_vdefs: list[dict[int, tuple[str, int, int]]] = []
            for d_cand_v in sorted(variant_defs, key=len):
                if not any(d_cand_v == prev_d for prev_d in uniq_vdefs):
                    uniq_vdefs.append(d_cand_v)
                    if len(uniq_vdefs) >= 8:
                        break
            try:
                eg_tbud = min(0.24, time_limit * 0.14) if fast_gpu_mode else min(0.55, max(0.20, time_limit * 0.25))
                eg_edges = extract_egglog_edges(
                    puzzle,
                    uniq_vdefs,
                    max_iters=(3 if len(best_defs) <= 220 else 2),
                    time_budget=eg_tbud,
                )
                for eg_e in eg_edges:
                    ne_eg = _norm_edge(*eg_e)
                    edge_set.add(ne_eg)
                    alg_edges.add(ne_eg)
                    edge_freq[ne_eg] = max(edge_freq.get(ne_eg, 0), 3)
            except Exception as exc:
                diag_warn("recombiner_egglog", f"egglog pass failed on {puzzle.id}", exc, fatal_in_strict=isinstance(exc, ImportError))

        fast_br_cap = bool(pass_idx == 0 and extra_recipes and len(extra_recipes) >= 200 and time_limit <= 2.4)
        bridge_dl = t0 + (max(0.20, min(time_limit * 0.26, 0.52)) if fast_br_cap else max(0.25, min(time_limit * 0.45, 1.6)))
        pre_br = set(edge_set)
        if time.monotonic() < bridge_dl:
            _inject_cross_variant_and_rational_bridges(puzzle, edge_set, targets, deadline=bridge_dl)
        if time.monotonic() < bridge_dl and (time.monotonic() - t0) < (time_limit * 0.35 if fast_br_cap else time_limit * 0.65):
            _inject_global_closure_edges(
                puzzle, best_defs, edge_set, targets,
                max_r1_multi=(200 if pass_idx == 0 else 90),
                deadline=bridge_dl,
            )
        for br_e in (edge_set - pre_br):
            ne_br = _norm_edge(*br_e)
            alg_edges.add(ne_br)
            edge_freq[ne_br] = max(edge_freq.get(ne_br, 0), 3)
        clean_edges = _reach_prune(edge_set, seeds_set, targets)
        if not clean_edges or len(clean_edges) <= len(base_edges):
            break

        # Compute step positions in current best_prog for exact liveness-span guarding
        orig_order = _program_value_order(puzzle, best_prog, seeds_set)

        # Build edge register-span penalties so equal-size DAG ties favor zero-spill locality,
        # without adding hundreds of weak penalty terms that slow CP-SAT cardinality bounds.
        edge_pen_map: dict[tuple[str, int, int, int], int] = {}
        high_span_cands: list[tuple[int, tuple[str, int, int, int]]] = []
        has_spills = len(best_prog) > len(best_defs)
        spill_risk = len(best_defs) >= max(24, puzzle.registers - len(seeds_set) - 8) or has_spills
        for e_p in clean_edges:
            en_p = _norm_edge(*e_p)
            is_base_e = (e_p in base_edges or en_p in base_edges)
            if is_base_e and not has_spills:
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
            if is_base_e and has_spills:
                if sp_d >= 36:
                    high_span_cands.append((sp_d, en_p))
                else:
                    edge_pen_map[en_p] = 0
            elif sp_d >= 38:
                high_span_cands.append((sp_d, en_p))
        if high_span_cands:
            high_span_cands.sort(key=lambda it: -it[0])
            for sp_d, en_p in high_span_cands[:128]:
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
            pool_max_e = min(5500, max(360, len(best_defs) * 32))
            pool_global = _prune_global_hyperedge_pool(
                pool_reach, base_edges, edge_freq, seeds_set, targets, max_edges=pool_max_e,
                priority_edges=alg_edges, base_defs=best_defs,
            )
            cov_cap = max(0.95, min(2.8, time_limit * 0.40))
            cov_lim = min(cov_cap, max(0.42 if (pass_idx == 0 and span_lim is None) else 0.10, rem_s * 0.65))
            sol_defs = _solve_hypergraph_cover(
                targets, seeds_set, pool_global, cur_best_len,
                base_defs=best_defs,
                edge_penalties=edge_pen_map,
                cpsat_workers=cpsat_workers,
                time_limit=cov_lim,
            )
            if sol_defs is None and len(pool_global) > 2500 and (time_limit - (time.monotonic() - t0)) >= 0.25:
                pool_compact = _prune_global_hyperedge_pool(
                    pool_global, base_edges, edge_freq, seeds_set, targets, max_edges=2200,
                    priority_edges=alg_edges, base_defs=best_defs,
                )
                sol_defs = _solve_hypergraph_cover(
                    targets, seeds_set, pool_compact, cur_best_len,
                    base_defs=best_defs,
                    edge_penalties=edge_pen_map,
                    cpsat_workers=cpsat_workers,
                    time_limit=min(0.65, max(0.22, time_limit - (time.monotonic() - t0))),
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
                        n_threads=cpsat_workers,
                    )
                    if (
                        len(c_prog) >= len(best_prog)
                        and len(d_cand) <= len(best_defs) - 2
                        and (time_limit - (time.monotonic() - t0)) >= 0.30
                    ):
                        try:
                            from src.sa_engine import slack_anneal_program
                            c_sa = slack_anneal_program(
                                puzzle, c_prog, time_budget=0.22,
                                n_threads=max(1, int(cpsat_workers or 1)),
                            )
                            if len(c_sa) < len(c_prog) and verify_program(puzzle, c_sa).valid:
                                c_prog = c_sa
                        except Exception:
                            pass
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
                        pool_ban = _prune_global_hyperedge_pool(
                            pool_ban, base_edges, edge_freq, seeds_set, targets, max_edges=5500,
                            priority_edges=alg_edges, base_defs=best_defs,
                        )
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
                                    n_threads=cpsat_workers,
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
        # Spill-relief local cloning pass: run whenever best_prog still exceeds DAG def count (spills > 0),
        # even if the primary global pass already trimmed >= 1 op.
        sp_defs = (extract_program_defs(puzzle, best_prog) or best_defs) if improved_pass else best_defs
        if (
            len(best_prog) > len(sp_defs)
            and (time.monotonic() - t0) < time_limit * 0.90
        ):
            sp_order = _program_value_order(puzzle, best_prog, seeds_set) if improved_pass else orig_order
            sp_base_edges = (
                {_norm_edge(op, a, b, rv) for rv, (op, a, b) in sp_defs.items()}
                if improved_pass else base_edges
            )
            spill_excess = len(best_prog) - len(sp_defs)
            spill_pen_map = dict(edge_pen_map)
            high_span_base = 0
            vl_sp = puzzle.value_limit
            all_known_vals = set(seeds_set) | {e[3] for e in clean_edges}
            local_by_step = sorted((pos, val) for val, pos in sp_order.items() if val not in seeds_set and pos >= 0)
            local_clone_edges: set[tuple[str, int, int, int]] = set()
            for e_b in sp_base_edges:
                oa = sp_order.get(e_b[1], -99)
                ob = sp_order.get(e_b[2], -99)
                orv = sp_order.get(e_b[3], -99)
                da = 0 if (e_b[1] in seeds_set or oa < 0 or orv < 0) else abs(orv - oa)
                db = 0 if (e_b[2] in seeds_set or ob < 0 or orv < 0) else abs(orv - ob)
                if max(da, db) >= 24:
                    spill_pen_map[_norm_edge(*e_b)] = max(3, min(12, spill_excess + 2))
                    high_span_base += 1
                    rv_b = e_b[3]
                    if orv > 0 and len(local_clone_edges) < 1024:
                        near_ws = [w for p_w, w in local_by_step if 0 < (orv - p_w) <= 18]
                        for w in near_ws:
                            if rv_b > w and (rv_b - w) in all_known_vals:
                                d_w = rv_b - w
                                o_dw = sp_order.get(d_w, -1)
                                if d_w in seeds_set or (o_dw >= 0 and abs(orv - o_dw) <= 22):
                                    ed_l = _norm_edge("+", w, d_w, rv_b)
                                    local_clone_edges.add(ed_l)
                                    spill_pen_map[ed_l] = 0
                            elif w > rv_b and (w - rv_b) in all_known_vals:
                                d_w = w - rv_b
                                o_dw = sp_order.get(d_w, -1)
                                if d_w in seeds_set or (o_dw >= 0 and abs(orv - o_dw) <= 22):
                                    ed_l = ("-", w, d_w, rv_b)
                                    local_clone_edges.add(ed_l)
                                    spill_pen_map[ed_l] = 0
                            if w > 1 and (rv_b % w) == 0:
                                q_w = rv_b // w
                                o_qw = sp_order.get(q_w, -1)
                                if q_w in seeds_set or (q_w in all_known_vals and o_qw >= 0 and abs(orv - o_qw) <= 22):
                                    ed_l = _norm_edge("*", w, q_w, rv_b)
                                    local_clone_edges.add(ed_l)
                                    spill_pen_map[ed_l] = 0
                            if w > 1 and rv_b > 0 and (rv_b * w) <= vl_sp and (rv_b * w) in all_known_vals:
                                p_w = rv_b * w
                                o_pw = sp_order.get(p_w, -1)
                                if p_w in seeds_set or (o_pw >= 0 and abs(orv - o_pw) <= 22):
                                    ed_l = ("/", p_w, w, rv_b)
                                    local_clone_edges.add(ed_l)
                                    spill_pen_map[ed_l] = 0
            if high_span_base > 0:
                spill_pool = _prune_global_hyperedge_pool(
                    clean_edges | local_clone_edges,
                    sp_base_edges, edge_freq, seeds_set, targets, max_edges=5500,
                    priority_edges=alg_edges | local_clone_edges, base_defs=sp_defs,
                )
                sol_sp = _solve_hypergraph_cover(
                    targets, seeds_set, spill_pool, len(best_prog),
                    base_defs=sp_defs,
                    edge_penalties=spill_pen_map,
                    cpsat_workers=cpsat_workers,
                    time_limit=min(0.85, max(0.20, time_limit - (time.monotonic() - t0))),
                )
                if sol_sp is not None and len(sol_sp) < len(best_prog):
                    try:
                        p_sp = _compile_fast_then_full(
                            puzzle, sol_sp, len(best_prog), compile_trials,
                            max_time_s=max(0.25, time_limit - (time.monotonic() - t0)),
                            n_threads=cpsat_workers,
                        )
                        if len(p_sp) < len(best_prog) and verify_program(puzzle, p_sp).valid:
                            best_prog = p_sp
                            improved_pass = True
                    except Exception as exc:
                        diag_warn("recombiner_compile_spill", f"{puzzle.id} spill-relief compile failed", exc)

        rem_win_t = time_limit - (time.monotonic() - t0)
        if pass_idx == 0 and len(targets) >= 3 and (len(variant_defs) >= 2 or len(clean_edges) > len(base_edges) + 4) and rem_win_t >= 0.15:
            cur_defs_w = extract_program_defs(puzzle, best_prog) or best_defs
            w_defs, w_prog = _windowed_cross_trace_milp(
                puzzle, cur_defs_w, best_prog, clean_edges, edge_freq, targets, seeds_set,
                cpsat_workers=cpsat_workers,
                time_budget=min(1.6, max(0.20, rem_win_t * 0.80)),
                compile_trials=compile_trials,
            )
            if len(w_prog) < len(best_prog) and verify_program(puzzle, w_prog).valid:
                best_prog = w_prog
                best_defs = w_defs
                improved_pass = True

        if not improved_pass:
            break

    return best_prog


def joint_spine_compress(
    puzzle: Puzzle,
    prog: list[Instruction],
    *,
    max_small_val: int = 1 << 20,
    time_budget_s: float = 2.0,
    cpsat_workers: int = 1,
    compile_trials: int = 128,
) -> list[Instruction]:
    """
    Closer 3 (`joint_spine_compress`):
      1. Extract the pure `<= 2^20` sub-DAG closure rooted ONLY in `seeds_set`.
      2. Collect boundary outputs `O_small` consumed by `> 2^20` nodes (or `<= 2^20` targets).
      3. Jointly re-synthesize `O_small` via ValueBeam (`500M U` when live) + Mitm2 + egglog + Top-24 CP-SAT (`<= 1.5s`).
      4. Splice strictly shorter small-constant spine into global DAG and lower via `compile_dag` (+ `register_aware_pebble_schedule` if spilled).
    """
    t0 = time.monotonic()
    best = list(prog)
    if len(best) < 8:
        return best
    vl = int(puzzle.value_limit)
    seeds_set = {s for s in puzzle.seeds if 0 < s <= vl}
    targets_set = set(puzzle.targets)
    defs = extract_program_defs(puzzle, best) or {}
    if not defs:
        return best

    # Closed `<= max_small_val` prefix reachable purely from seeds (immune to `t_a - t_b` small residuals)
    pure_small: set[int] = set(seeds_set)
    ch_ps = True
    while ch_ps:
        ch_ps = False
        for rv, (_, a, b) in defs.items():
            if rv not in pure_small and rv <= max_small_val and a in pure_small and b in pure_small:
                pure_small.add(rv)
                ch_ps = True

    old_small_nodes = pure_small - seeds_set
    if len(old_small_nodes) < 4:
        return best
    old_small_defs = {v: defs[v] for v in old_small_nodes}
    o_small = sorted(
        v for v in old_small_nodes
        if (v in targets_set) or any((v == a or v == b) and rv not in old_small_nodes for rv, (_, a, b) in defs.items())
    )
    if not o_small:
        return best

    sub_vl = min(vl, max(max(o_small) * 8, max(seeds_set, default=1) * 4, 1 << 22))
    sub_puz = Puzzle(f"{puzzle.id}_spine", puzzle.seeds, o_small, sub_vl, registers=puzzle.registers)
    pool_e: list[tuple[str, int, int, int]] = [(op, a, b, rv) for rv, (op, a, b) in old_small_defs.items()]
    alt_small_progs: list[list[Instruction]] = []

    try:
        from src.solvers.fast_engine import solve_value_beam, get_live_univ_ctx
        use_u = get_live_univ_ctx() is not None
        for uo in ((True, False) if use_u else (False,)):
            if (time.monotonic() - t0) >= float(time_budget_s) * 0.45:
                break
            vb_p = solve_value_beam(sub_puz, beam_w=256, max_steps=min(48, len(old_small_defs) + 8), use_univ=uo)
            if vb_p is not None and verify_program(sub_puz, vb_p).valid:
                alt_small_progs.append(vb_p)
                for rv, (op, a, b) in (extract_program_defs(sub_puz, vb_p) or {}).items():
                    if rv not in seeds_set and rv <= sub_vl:
                        pool_e.append((op, a, b, rv))
    except Exception:
        pass

    if (time.monotonic() - t0) < float(time_budget_s) * 0.60:
        try:
            from src.mitm2_engine import Mitm2Context
            with Mitm2Context(sorted(seeds_set), sub_vl, max_nodes=180_000) as mc_sp:
                for ov in o_small[:16]:
                    if (time.monotonic() - t0) >= float(time_budget_s) * 0.65:
                        break
                    st_o = mc_sp.solve_target(ov, max_steps=6, allow_anchor=False)
                    if st_o:
                        pool_e.extend(st_o)
        except Exception:
            pass

    if (time.monotonic() - t0) < float(time_budget_s) * 0.72:
        try:
            eg_defs_list: list[dict[int, tuple[str, int, int]]] = [dict(old_small_defs)]
            for pr_sp in alt_small_progs:
                df_sp = extract_program_defs(sub_puz, pr_sp)
                if df_sp:
                    eg_defs_list.append(df_sp)
            eg_e = extract_egglog_edges(
                sub_puz, eg_defs_list, time_budget=min(0.30, float(time_budget_s) * 0.25),
            )
            if eg_e:
                pool_e.extend(eg_e)
        except Exception:
            pass

    dedup_small = list(dict.fromkeys(
        (op, min(a, b) if op in ("+", "*") else a, max(a, b) if op in ("+", "*") else b, rv)
        for op, a, b, rv in pool_e
        if rv not in seeds_set and 0 < rv <= sub_vl and apply_op(op, a, b, sub_vl) == rv
    ))
    rem_cp = max(0.25, min(1.0, float(time_budget_s) * 0.85 - (time.monotonic() - t0)))
    new_small_defs = _solve_recombine_cpsat(
        o_small, seeds_set, dedup_small, len(old_small_defs),
        base_defs=old_small_defs,
        num_workers=cpsat_workers,
        time_limit=rem_cp,
        max_cand_edges=5500,
    )
    if not new_small_defs or len(new_small_defs) >= len(old_small_defs):
        return best
    if not all(ov in new_small_defs or ov in seeds_set for ov in o_small):
        return best

    merged_defs: dict[int, tuple[str, int, int]] = {
        rv: df for rv, df in defs.items() if rv not in old_small_nodes
    }
    for rv, df in new_small_defs.items():
        if rv not in seeds_set and apply_op(df[0], df[1], df[2], vl) == rv:
            merged_defs[rv] = df

    try:
        comp_dl = max(0.35, min(1.1, float(time_budget_s) - (time.monotonic() - t0)))
        cand = remove_dead_ops(
            puzzle,
            compile_dag(puzzle, merged_defs, n_trials=int(compile_trials), max_time_s=comp_dl, n_threads=cpsat_workers),
        )
        cand_defs = extract_program_defs(puzzle, cand) or merged_defs
        if cand and len(cand) > len(cand_defs):
            p_peb = register_aware_pebble_schedule(
                puzzle, cand_defs, best_prog=cand, time_budget_s=0.9, n_threads=(cpsat_workers or 1),
            )
            if p_peb is not None and len(p_peb) < len(cand):
                cand = remove_dead_ops(puzzle, p_peb)
        if cand and len(cand) < len(best) and verify_program(puzzle, cand).valid:
            return cand
    except Exception:
        pass
    return best
