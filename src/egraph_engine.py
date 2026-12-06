"""
src/egraph_engine.py
Rust `egglog` E-Graph Equality Saturation + Verified Hyperedge Extraction +
Warm-Started Multi-Worker OR-Tools CP-SAT Compression Engine.

Replaces single-user manual AST rewrite loops with true multi-hop associative,
commutative, distributive, factoring, and cancellation e-graph saturation:
  1. Loads one or more value DAGs (`defs_list`) into `egglog.EGraph`, unifying
     identical computed values (`eg.union`) across multiple solver variants.
  2. Runs equality saturation rewrites (`a+b <-> b+a`, `a*b <-> b*a`, associativity,
     distributive expansion & factoring `a*b +- a*c <-> a*(b +- c)`, cancellation).
  3. Serializes saturated e-classes/e-nodes, runs exact bounded positive-integer
     fixpoint evaluation under `apply_op(op, a, b, vl)`, and emits verified
     commutative-normalized ValueOp hyperedges `(op, a, b, res)`.
  4. Extracts minimum acyclic DAGs via warm-started multi-worker OR-Tools CP-SAT
     with liveness-pressure gating.
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from typing import Optional

from src.utils import Puzzle, apply_op, diag_info, diag_warn, record_stage_time

_EGGLOG_CTX = None


def _get_egglog_arith():
    """Lazily define and cache the `egglog` Expr class and arithmetic rewrite ruleset."""
    global _EGGLOG_CTX
    if _EGGLOG_CTX is not None:
        return _EGGLOG_CTX
    try:
        from egglog import EGraph, Expr, i64, rewrite, ruleset, var  # type: ignore
    except ImportError as exc:
        diag_warn(
            "egglog_init",
            "egglog is not installed (install via: pip install egglog)",
            exc,
            fatal_in_strict=True,
        )
        return None

    class _ValExpr(Expr):
        def __init__(self, v: i64) -> None: ...
        def __add__(self, o: "_ValExpr") -> "_ValExpr": ...
        def __sub__(self, o: "_ValExpr") -> "_ValExpr": ...
        def __mul__(self, o: "_ValExpr") -> "_ValExpr": ...
        def __truediv__(self, o: "_ValExpr") -> "_ValExpr": ...

    a, b, c = var("a", _ValExpr), var("b", _ValExpr), var("c", _ValExpr)

    @ruleset
    def _arith_rules():
        yield rewrite(a + b).to(b + a)
        yield rewrite(a * b).to(b * a)
        yield rewrite((a + b) + c).to(a + (b + c))
        yield rewrite((a * b) * c).to(a * (b * c))
        yield rewrite((a - b) - c).to(a - (b + c))
        yield rewrite(a - (b + c)).to((a - b) - c)
        yield rewrite(a - (b - c)).to((a + c) - b)
        yield rewrite((a / b) / c).to(a / (b * c))
        yield rewrite((a * b) / b).to(a)
        yield rewrite((a * b) / c).to(a * (b / c))
        yield rewrite((a + b) / c).to((a / c) + (b / c))
        yield rewrite((a - b) / c).to((a / c) - (b / c))
        yield rewrite((a / c) + (b / c)).to((a + b) / c)
        yield rewrite((a / c) - (b / c)).to((a - b) / c)
        yield rewrite(a * (b + c)).to(a * b + a * c)
        yield rewrite(a * (b - c)).to(a * b - a * c)
        yield rewrite(a * b + a * c).to(a * (b + c))
        yield rewrite(a * b - a * c).to(a * (b - c))
        yield rewrite((a * a) - (b * b)).to((a + b) * (a - b))
        yield rewrite((a + b) * (a - b)).to((a * a) - (b * b))
        yield rewrite(a + a).to(a * _ValExpr(2))
        yield rewrite(a * _ValExpr(2)).to(a + a)
        yield rewrite((a + b) - b).to(a)
        yield rewrite((a - b) + b).to(a)
        yield rewrite((a * b) + a).to(a * (b + _ValExpr(1)))
        yield rewrite((a * b) - a).to(a * (b - _ValExpr(1)))

    _EGGLOG_CTX = (EGraph, _ValExpr, _arith_rules)
    return _EGGLOG_CTX


def _norm_eg_edge(op: str, a: int, b: int, rv: int) -> tuple[str, int, int, int]:
    return (op, a, b, rv) if op not in ("+", "*") or a <= b else (op, b, a, rv)


def extract_egglog_edges(
    puzzle: Puzzle,
    defs_list: list[dict[int, tuple[str, int, int]]],
    *,
    max_iters: int = 2,
    max_nodes: int = 1600,
    time_budget: float = 0.45,
) -> set[tuple[str, int, int, int]]:
    """
    Saturate one or more acyclic DAG `defs` maps via Rust `egglog`, propagate exact
    positive integer values `[1..puzzle.value_limit]`, and return all newly
    discovered `apply_op`-verified hyperedges `(op, a, b, rv)`.
    """
    ctx = _get_egglog_arith()
    if ctx is None:
        return set()
    t0 = time.perf_counter()
    vl = puzzle.value_limit
    if vl >= (1 << 62):
        # Signed 64-bit i64 leaves require < 2^63; keep safe headroom
        diag_info("egglog", f"{puzzle.id}: skipping egglog because vl={vl} >= 2^62")
        return set()

    EGraph, ValExpr, arith_rules = ctx
    seeds_set = set(puzzle.seeds)
    existing_edges: set[tuple[str, int, int, int]] = set()
    for dm in defs_list:
        for rv, (op, oa, ob) in dm.items():
            existing_edges.add(_norm_eg_edge(op, oa, ob, rv))

    eg = EGraph()
    val_exprs: dict[int, object] = {}
    for s in sorted(seeds_set):
        if 0 < s < (1 << 62):
            val_exprs[s] = eg.let(f"s_{s}", ValExpr(s))

    # Build topological nodes across all variants; unify equal-valued e-classes cleanly
    inserted_vals = set(val_exprs.keys())
    step_idx = 0
    for dm_idx, dm in enumerate(defs_list):
        rem = {k: v for k, v in dm.items() if k not in seeds_set and 0 < k < (1 << 62)}
        if len(inserted_vals) + len(rem) > max_nodes and dm_idx > 0:
            continue
        ready = set(val_exprs.keys())
        while rem and step_idx < max_nodes:
            prog = False
            for k in list(rem.keys()):
                op, oa, ob = rem[k]
                if oa in ready and ob in ready:
                    ea = val_exprs[oa]
                    eb = val_exprs[ob]
                    if op == "+":
                        ex = ea + eb  # type: ignore[operator]
                    elif op == "-":
                        ex = ea - eb  # type: ignore[operator]
                    elif op == "*":
                        ex = ea * eb  # type: ignore[operator]
                    elif op == "/":
                        ex = ea / eb  # type: ignore[operator]
                    else:
                        del rem[k]
                        continue
                    name = f"n_{dm_idx}_{step_idx}"
                    step_idx += 1
                    node_ref = eg.let(name, ex)
                    if k in val_exprs:
                        try:
                            from egglog import union as _eg_union  # type: ignore
                            eg.register(_eg_union(val_exprs[k]).with_(node_ref))  # type: ignore[arg-type]
                        except Exception as exc_u:
                            diag_warn("egglog_union", f"union failed for val={k}", exc_u)
                    else:
                        val_exprs[k] = node_ref
                    ready.add(k)
                    del rem[k]
                    prog = True
                    if (time.perf_counter() - t0) > max(0.35, time_budget * 0.8):
                        break
            if not prog or (time.perf_counter() - t0) > max(0.35, time_budget * 0.8):
                break

    if step_idx == 0:
        return set()

    n_iters = max(1, min(4 if step_idx <= 650 else 2, max(max_iters, 3 if step_idx <= 650 else max_iters)))
    eg.run(arith_rules * n_iters)
    ser = json.loads(eg._serialize().to_json())
    nodes = ser.get("nodes", {})

    ec_val: dict[str, int] = {}
    for nd in nodes.values():
        if nd.get("op") == "_ValExpr" and len(nd.get("children", ())) == 1:
            child = nodes.get(nd["children"][0])
            if child is not None:
                try:
                    val = int(child["op"])
                    if 0 < val <= vl:
                        ec_val[nd["eclass"]] = val
                except (ValueError, TypeError):
                    pass

    op_nodes: list[tuple[str, str, str, str]] = []
    for nd in nodes.values():
        os_op = nd.get("op", "")
        ch = nd.get("children", ())
        if len(ch) != 2:
            continue
        if "+" in os_op:
            oc = "+"
        elif "-" in os_op:
            oc = "-"
        elif "*" in os_op:
            oc = "*"
        elif "/" in os_op:
            oc = "/"
        else:
            continue
        n0 = nodes.get(ch[0])
        n1 = nodes.get(ch[1])
        if n0 is None or n1 is None:
            continue
        op_nodes.append((oc, n0["eclass"], n1["eclass"], nd["eclass"]))

    t_fix_lim = max(0.35, time_budget * 1.4)
    changed = True
    while changed and (time.perf_counter() - t0) < t_fix_lim:
        changed = False
        for oc, c0, c1, ec in op_nodes:
            if ec in ec_val:
                continue
            va = ec_val.get(c0)
            vb = ec_val.get(c1)
            if va is not None and vb is not None:
                rv = apply_op(oc, va, vb, vl)
                if rv is not None:
                    ec_val[ec] = rv
                    changed = True

    new_edges: set[tuple[str, int, int, int]] = set()
    for oc, c0, c1, ec in op_nodes:
        va = ec_val.get(c0)
        vb = ec_val.get(c1)
        vp = ec_val.get(ec)
        if va is not None and vb is not None and vp is not None:
            if apply_op(oc, va, vb, vl) == vp:
                ed = _norm_eg_edge(oc, va, vb, vp)
                if ed not in existing_edges:
                    new_edges.add(ed)

    dt = time.perf_counter() - t0
    record_stage_time("egglog", dt)
    diag_info("egglog", f"{puzzle.id}: saturated {len(val_exprs)} vals -> +{len(new_edges)} edges in {dt:.3f}s")
    return new_edges


def egraph_compress_defs(
    puzzle: Puzzle,
    defs_in: dict[int, tuple[str, int, int]],
    targets: list[int],
    seeds_set: set[int],
    *,
    max_iters: int = 2,
    time_budget: float = 0.65,
    cpsat_workers: Optional[int] = None,
) -> dict[int, tuple[str, int, int]]:
    """
    Saturate `defs_in` with Rust `egglog` + distributive sibling factoring,
    then extract a smaller acyclic DAG via warm-started multi-worker OR-Tools CP-SAT.
    Returns strictly smaller valid `defs` covering `targets`, else `defs_in`.
    """
    if len(defs_in) < 4:
        return defs_in
    req = [t for t in targets if t not in seeds_set]
    if not req:
        return defs_in

    t0 = time.perf_counter()
    eg_edges = extract_egglog_edges(
        puzzle, [defs_in], max_iters=max_iters, time_budget=min(0.35, time_budget * 0.5)
    )
    if not eg_edges:
        return defs_in

    base_edges = {_norm_eg_edge(op, a, b, rv) for rv, (op, a, b) in defs_in.items()}
    edge_set = set(base_edges) | eg_edges

    # Solve exact minimum acyclic DAG using OR-Tools CP-SAT warm-started with defs_in
    try:
        from ortools.sat.python import cp_model  # type: ignore
    except ImportError as exc:
        diag_warn("egraph_cpsat", "ortools is missing for egraph extraction", exc, fatal_in_strict=True)
        return defs_in

    filt = sorted(e for e in edge_set if e[3] not in seeds_set)
    reach = set(seeds_set)
    ch = True
    while ch:
        ch = False
        for _, a, b, rv in filt:
            if rv not in reach and a in reach and b in reach:
                reach.add(rv)
                ch = True
    filt = [e for e in filt if e[1] in reach and e[2] in reach and e[3] in reach]
    if not all(t in reach for t in req):
        return defs_in

    non_free = sorted({e[3] for e in filt} | set(req))
    v2i = {v: i for i, v in enumerate(non_free)}
    nv = len(non_free)
    if nv == 0:
        return {}

    topo_rank: dict[int, int] = {s: 0 for s in seeds_set}
    rem_t = dict(defs_in)
    while rem_t:
        prog = False
        for rv, (_, a, b) in list(rem_t.items()):
            if a in topo_rank and b in topo_rank:
                topo_rank[rv] = 1 + max(topo_rank[a], topo_rank[b])
                del rem_t[rv]
                prog = True
        if not prog:
            break

    m = cp_model.CpModel()
    use_v = [m.NewBoolVar(f"v{i}") for i in range(nv)]
    rank = [m.NewIntVar(0, nv, f"r{i}") for i in range(nv)]
    ine: list[list[int]] = [[] for _ in range(nv)]
    use_e = [m.NewBoolVar(f"e{ei}") for ei in range(len(filt))]
    for ei, (op, a, b, rv) in enumerate(filt):
        ri = v2i[rv]
        ine[ri].append(ei)
        if a not in seeds_set:
            ai = v2i[a]
            m.AddImplication(use_e[ei], use_v[ai])
            m.Add(rank[ri] >= rank[ai] + 1).OnlyEnforceIf(use_e[ei])
        if b not in seeds_set and b != a:
            bi = v2i[b]
            m.AddImplication(use_e[ei], use_v[bi])
            m.Add(rank[ri] >= rank[bi] + 1).OnlyEnforceIf(use_e[ei])
        m.AddHint(use_e[ei], 1 if _norm_eg_edge(op, a, b, rv) in base_edges else 0)

    for i, v in enumerate(non_free):
        if not ine[i]:
            m.Add(use_v[i] == 0)
        else:
            m.Add(sum(use_e[ei] for ei in ine[i]) == use_v[i])
        m.AddHint(use_v[i], 1 if v in defs_in else 0)
        if v in topo_rank:
            m.AddHint(rank[i], topo_rank[v])

    for t in req:
        m.Add(use_v[v2i[t]] == 1)
    m.Add(sum(use_v) <= len(defs_in))
    m.Minimize(sum(use_v))

    rem_t_s = max(0.15, time_budget - (time.perf_counter() - t0))
    sv = cp_model.CpSolver()
    sv.parameters.max_time_in_seconds = rem_t_s
    if cpsat_workers is not None:
        w = int(cpsat_workers)
    elif nv <= 64:
        # Small e-graphs solve faster and deterministically on 1 worker without thread spin-up
        w = 1
    else:
        w = min(16, max(2, os.cpu_count() or 4))
    sv.parameters.num_search_workers = max(1, int(w))
    st = sv.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return defs_in

    chosen: dict[int, tuple[str, int, int]] = {}
    for ei, (op, a, b, rv) in enumerate(filt):
        if sv.BooleanValue(use_e[ei]):
            chosen[rv] = (op, a, b)

    keep: dict[int, tuple[str, int, int]] = {}
    stk = list(req)
    vis = set(seeds_set)
    while stk:
        u = stk.pop()
        if u in vis:
            continue
        if u not in chosen:
            return defs_in
        vis.add(u)
        keep[u] = chosen[u]
        _, pa, pb = chosen[u]
        stk.append(pa)
        stk.append(pb)
    return keep if len(keep) < len(defs_in) else defs_in
