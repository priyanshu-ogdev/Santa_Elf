"""
src/dag_compiler.py
Register-minimal topological scheduler and allocator for arbitrary value DAGs.

Given a value-level acyclic DAG `defs: {val: (op, a, b)}` rooted at `puzzle.seeds`
covering all `puzzle.targets`, compiles it to valid 48-register `Instruction`s:
  1. Verifies strict acyclicity and reachability of all targets.
  2. Evaluates multiple Sethi-Ullman / subtree-affinity / shared-hub topological
     schedules to minimize peak register liveness.
  3. Allocates registers r0..r(N-1) with:
     - Safe seed reclamation once every downstream scheduled node needing a seed
       has completed (`seed_last_needed`).
     - In-place Read-Before-Write destination reuse when an operand dies on step `i`.
     - Cost-aware Belady eviction + recursive re-materialization only if live > N_REGS,
       never evicting a value whose remat path depends on an already-overwritten seed.
"""
from __future__ import annotations
import random
import time
from collections import defaultdict
from typing import Optional
from src.utils import Puzzle, Instruction

# ---------------------------------------------------------------------------
# Sound compile_dag fingerprint cache: keyed by exact puzzle params + exact
# subgraph definitions `(node, (op, a, b))` and stores `(best_trials, best_prog)`.
# ---------------------------------------------------------------------------
_COMPILE_CACHE: dict[tuple, tuple[int, list[Instruction]]] = {}
_COMPILE_CACHE_MAX = 512


def _extract_needed_subgraph(
    puzzle: Puzzle, defs: dict[int, tuple[str, int, int]]
) -> set[int]:
    """Return the exact set of non-seed nodes reachable from puzzle.targets."""
    seeds = set(puzzle.seeds)
    needed: set[int] = set()
    stk = [t for t in puzzle.targets if t not in seeds]
    vis = set(seeds)
    while stk:
        v = stk.pop()
        if v in vis:
            continue
        if v not in defs:
            raise KeyError(f"Value {v} missing from DAG definitions")
        vis.add(v)
        needed.add(v)
        _, a, b = defs[v]
        if a not in vis:
            stk.append(a)
        if b not in vis:
            stk.append(b)
    return needed


def _compute_heights(
    needed: set[int], seeds: set[int], defs: dict[int, tuple[str, int, int]]
) -> dict[int, int]:
    """Compute topological height of every node; raises ValueError on cycle."""
    height: dict[int, int] = {s: 0 for s in seeds}
    state: dict[int, int] = {}  # 1 = visiting, 2 = done

    for root in needed:
        if root in height:
            continue
        stk: list[tuple[int, int]] = [(root, 0)]
        while stk:
            v, phase = stk.pop()
            if v in seeds:
                continue
            if phase == 0:
                st = state.get(v, 0)
                if st == 2:
                    continue
                if st == 1:
                    raise ValueError(f"Cycle detected involving value {v}")
                state[v] = 1
                stk.append((v, 1))
                _, a, b = defs[v]
                if a not in seeds and state.get(a, 0) != 2:
                    stk.append((a, 0))
                if b not in seeds and b != a and state.get(b, 0) != 2:
                    stk.append((b, 0))
            else:
                _, a, b = defs[v]
                height[v] = max(height.get(a, 0), height.get(b, 0)) + 1
                state[v] = 2
    return height


def _compute_ershov(
    needed: set[int], seeds: set[int], defs: dict[int, tuple[str, int, int]]
) -> dict[int, int]:
    """Compute exact Sethi-Ullman Ershov register pressure numbers for DAG nodes."""
    er: dict[int, int] = {s: 1 for s in seeds}
    post: list[int] = []
    seen: set[int] = set(seeds)
    for root in needed:
        if root in seen:
            continue
        stk: list[tuple[int, int]] = [(root, 0)]
        while stk:
            v, ph = stk.pop()
            if v in seen:
                continue
            if ph == 0:
                stk.append((v, 1))
                _, a, b = defs[v]
                if a not in seen:
                    stk.append((a, 0))
                if b not in seen and b != a:
                    stk.append((b, 0))
            else:
                if v not in seen:
                    seen.add(v)
                    post.append(v)
    for v in post:
        _, a, b = defs[v]
        ea, eb = er.get(a, 1), er.get(b, 1)
        if a == b:
            er[v] = max(2, ea)
        elif ea == eb:
            er[v] = ea + 1
        else:
            er[v] = ea if ea > eb else eb
    return er


def _schedule_dfs(
    target_order: list[int],
    seeds: set[int],
    defs: dict[int, tuple[str, int, int]],
    metric: dict[int, int],
    *,
    lighter_first_on_tie: bool = False,
) -> list[int]:
    """Sethi-Ullman post-order DFS emission (heavier child evaluated first)."""
    emitted: set[int] = set(seeds)
    schedule: list[int] = []

    def emit(root: int) -> None:
        if root in emitted:
            return
        stk: list[tuple[int, int]] = [(root, 0)]
        while stk:
            v, phase = stk.pop()
            if v in emitted:
                continue
            if phase == 0:
                stk.append((v, 1))
                _, a, b = defs[v]
                ha, hb = metric.get(a, 0), metric.get(b, 0)
                eval_a_first = (ha > hb) if lighter_first_on_tie else (ha >= hb)
                # Push second child FIRST so first-to-eval child is popped and evaluated FIRST
                if eval_a_first:
                    if b not in emitted:
                        stk.append((b, 0))
                    if a not in emitted:
                        stk.append((a, 0))
                else:
                    if a not in emitted:
                        stk.append((a, 0))
                    if b not in emitted:
                        stk.append((b, 0))
            else:
                if v not in emitted:
                    emitted.add(v)
                    schedule.append(v)

    for t in target_order:
        emit(t)
    return schedule


def _target_ancestors(
    t: int, seeds: set[int], defs: dict[int, tuple[str, int, int]]
) -> set[int]:
    anc: set[int] = set()
    stk = [t]
    while stk:
        u = stk.pop()
        if u in seeds or u in anc:
            continue
        anc.add(u)
        _, a, b = defs[u]
        stk.append(a)
        stk.append(b)
    return anc


def _affinity_target_order(
    targets: list[int],
    seeds: set[int],
    defs: dict[int, tuple[str, int, int]],
    height: dict[int, int],
) -> list[int]:
    """
    Order targets greedily so consecutive targets share maximum common ancestors,
    reducing long-range liveness across unrelated targets.
    """
    if len(targets) <= 2:
        return sorted(targets, key=lambda x: (height.get(x, 0), x))

    anc_map = {t: _target_ancestors(t, seeds, defs) for t in targets}
    # Start with smallest subtree
    unscheduled = set(targets)
    covered: set[int] = set()
    order: list[int] = []

    first = min(unscheduled, key=lambda t: (len(anc_map[t]), height.get(t, 0), t))
    order.append(first)
    unscheduled.remove(first)
    covered.update(anc_map[first])

    while unscheduled:
        # Pick target minimizing number of NEW nodes needed, tie-broken by overlap size & small height
        nxt = min(
            unscheduled,
            key=lambda t: (len(anc_map[t] - covered), -len(anc_map[t] & covered), height.get(t, 0), t),
        )
        order.append(nxt)
        unscheduled.remove(nxt)
        covered.update(anc_map[nxt])

    return order


def _mincut_target_order(
    targets: list[int],
    seeds: set[int],
    defs: dict[int, tuple[str, int, int]],
    height: dict[int, int],
) -> list[int]:
    """
    Order targets to minimize peak live register cut: greedily pick the next target
    maximizing (shared live nodes freed minus new unmaterialized nodes opened).
    """
    if len(targets) <= 2:
        return sorted(targets, key=lambda x: (height.get(x, 0), x))

    anc_map = {t: _target_ancestors(t, seeds, defs) for t in targets}
    rem_refs: dict[int, int] = defaultdict(int)
    for t in targets:
        for u in anc_map[t]:
            rem_refs[u] += 1

    unscheduled = set(targets)
    covered: set[int] = set()
    order: list[int] = []

    first = min(unscheduled, key=lambda t: (len(anc_map[t]), height.get(t, 0), t))
    order.append(first)
    unscheduled.remove(first)
    covered.update(anc_map[first])
    for u in anc_map[first]:
        rem_refs[u] -= 1

    while unscheduled:
        best_t = min(
            unscheduled,
            key=lambda t: (
                len(anc_map[t] - covered) - sum(1 for u in anc_map[t] if rem_refs[u] == 1),
                len(anc_map[t] - covered),
                height.get(t, 0),
                t,
            ),
        )
        order.append(best_t)
        unscheduled.remove(best_t)
        covered.update(anc_map[best_t])
        for u in anc_map[best_t]:
            rem_refs[u] -= 1

    return order


def _hub_cluster_target_order(
    targets: list[int],
    seeds: set[int],
    defs: dict[int, tuple[str, int, int]],
    ershov: dict[int, int],
) -> list[int]:
    """
    Order targets to evaluate target-to-target dependencies right before their
    consumers and keep heavy shared hubs tight in cache before eviction.
    """
    if len(targets) <= 2:
        return sorted(targets, key=lambda x: (ershov.get(x, 1), x))

    anc_map = {t: _target_ancestors(t, seeds, defs) for t in targets}
    rem_refs: dict[int, int] = defaultdict(int)
    for t in targets:
        for u in anc_map[t]:
            rem_refs[u] += 1

    # Weight nodes by Ershov/reuse so freeing a high-cost shared node ranks highest
    unscheduled = set(targets)
    covered: set[int] = set()
    order: list[int] = []

    first = min(unscheduled, key=lambda t: (ershov.get(t, 1), len(anc_map[t]), t))
    order.append(first)
    unscheduled.remove(first)
    covered.update(anc_map[first])
    for u in anc_map[first]:
        rem_refs[u] -= 1

    while unscheduled:
        best_t = min(
            unscheduled,
            key=lambda t: (
                len(anc_map[t] - covered) - sum(2 for u in (anc_map[t] & covered) if rem_refs[u] == 1),
                ershov.get(t, 1),
                len(anc_map[t] - covered),
                t,
            ),
        )
        order.append(best_t)
        unscheduled.remove(best_t)
        covered.update(anc_map[best_t])
        for u in anc_map[best_t]:
            rem_refs[u] -= 1
    return order


def _community_target_order(
    targets: list[int],
    seeds: set[int],
    defs: dict[int, tuple[str, int, int]],
    height: dict[int, int],
    n_regs: int = 48,
    heavy_hub_weight: int = 3,
) -> list[int]:
    """
    Partition targets via Kernighan-Lin recursive min-cut into register-sized communities
    weighted by >12-bit shared hub lifetimes so heavy shared hubs close before
    opening the next community (eliminating cross-community rematerialization spills).
    """
    if len(targets) <= 4:
        return _mincut_target_order(targets, seeds, defs, height)

    anc_map = {t: _target_ancestors(t, seeds, defs) for t in targets}
    w_node: dict[int, int] = {}
    for t in targets:
        for u in anc_map[t]:
            if u not in w_node:
                w_node[u] = heavy_hub_weight if u.bit_length() > 12 else 1

    max_comm_nodes = max(18, n_regs - 10)

    def _cut_cost(set_a: set[int], set_b: set[int]) -> int:
        anc_a: set[int] = set()
        for t in set_a:
            anc_a.update(anc_map[t])
        anc_b: set[int] = set()
        for t in set_b:
            anc_b.update(anc_map[t])
        return sum(w_node[u] for u in (anc_a & anc_b))

    def _partition_kl(sub: list[int]) -> list[list[int]]:
        if len(sub) <= 3:
            return [sub]
        union_anc: set[int] = set()
        for t in sub:
            union_anc.update(anc_map[t])
        if len(union_anc) <= max_comm_nodes:
            return [sub]

        # Seed bisection with two targets having minimum weighted shared overlap (furthest apart)
        best_pair = (sub[0], sub[1])
        best_sep = (1 << 60, 0)
        for i, ta in enumerate(sub):
            aa = anc_map[ta]
            for tb in sub[i + 1 :]:
                ab = anc_map[tb]
                shared_w = sum(w_node[u] for u in (aa & ab))
                sep = (shared_w, -abs(len(aa) - len(ab)))
                if sep < best_sep:
                    best_sep = sep
                    best_pair = (ta, tb)

        ta0, tb0 = best_pair
        part_a: set[int] = {ta0}
        part_b: set[int] = {tb0}
        anc_a = set(anc_map[ta0])
        anc_b = set(anc_map[tb0])
        max_side = max(1, (len(sub) * 7 + 9) // 10)

        rest = [t for t in sub if t != ta0 and t != tb0]
        rest.sort(key=lambda t: (-len(anc_map[t]), height.get(t, 0), t))
        for t in rest:
            at = anc_map[t]
            gain_a = sum(w_node[u] for u in (at & anc_a)) - sum(w_node[u] for u in (at & anc_b))
            if len(part_a) >= max_side:
                put_a = False
            elif len(part_b) >= max_side:
                put_a = True
            elif gain_a > 0:
                put_a = True
            elif gain_a < 0:
                put_a = False
            else:
                put_a = len(part_a) <= len(part_b)
            if put_a:
                part_a.add(t)
                anc_a.update(at)
            else:
                part_b.add(t)
                anc_b.update(at)

        # Kernighan-Lin refinement sweeps (move or pair-swap minimizing weighted cut)
        min_side = max(1, len(sub) // 4)
        cur_cut = _cut_cost(part_a, part_b)
        for _ in range(4):
            improved = False
            for t in list(sub):
                if t in part_a and len(part_a) > min_side:
                    na, nb = part_a - {t}, part_b | {t}
                elif t in part_b and len(part_b) > min_side:
                    na, nb = part_a | {t}, part_b - {t}
                else:
                    continue
                nc = _cut_cost(na, nb)
                if nc < cur_cut:
                    part_a, part_b, cur_cut = na, nb, nc
                    improved = True
            if not improved:
                # Try one 1-for-1 KL swap per pass
                best_sw = None
                for ua in list(part_a):
                    for ub in list(part_b):
                        na = (part_a - {ua}) | {ub}
                        nb = (part_b - {ub}) | {ua}
                        nc = _cut_cost(na, nb)
                        if nc < cur_cut:
                            cur_cut = nc
                            best_sw = (na, nb)
                if best_sw is not None:
                    part_a, part_b = best_sw
                    improved = True
            if not improved:
                break

        list_a = [t for t in sub if t in part_a]
        list_b = [t for t in sub if t in part_b]
        if not list_a or not list_b:
            return [sub]
        return _partition_kl(list_a) + _partition_kl(list_b)

    comms = _partition_kl(list(targets))
    rem_refs: dict[int, int] = defaultdict(int)
    for t in targets:
        for u in anc_map[t]:
            rem_refs[u] += 1

    # Order communities sequentially minimizing newly opened registers minus freed hubs,
    # keeping target-to-target producer communities before consumer communities.
    t_set_all = set(targets)
    comm_idx_of: dict[int, int] = {}
    for ci, cm in enumerate(comms):
        for t in cm:
            comm_idx_of[t] = ci
    comm_deps: list[set[int]] = [set() for _ in comms]
    for ci, cm in enumerate(comms):
        for t in cm:
            for u in anc_map[t]:
                if u in t_set_all and u != t and comm_idx_of[u] != ci:
                    comm_deps[ci].add(comm_idx_of[u])

    done_comms: set[int] = set()
    covered: set[int] = set()
    order: list[int] = []
    rem_cids = set(range(len(comms)))

    while rem_cids:
        ready_cids = [ci for ci in rem_cids if comm_deps[ci].issubset(done_comms)]
        if not ready_cids:
            ready_cids = list(rem_cids)

        def _comm_key(ci: int) -> tuple[int, int, int]:
            c_anc: set[int] = set()
            for t in comms[ci]:
                c_anc.update(anc_map[t])
            new_n = c_anc - covered
            open_w = sum(w_node[u] for u in new_n)
            # Count how many community nodes stay needed AFTER this community
            in_comm = defaultdict(int)
            for t in comms[ci]:
                for u in anc_map[t]:
                    in_comm[u] += 1
            freed_w = sum(w_node[u] for u in (c_anc & covered) if rem_refs[u] == in_comm[u])
            return (open_w - freed_w, len(new_n), min(height.get(t, 0) for t in comms[ci]))

        best_ci = min(ready_cids, key=_comm_key)
        rem_cids.remove(best_ci)
        done_comms.add(best_ci)

        # Schedule targets inside best_ci greedily by local min-cut respecting global covered/rem_refs
        unsch = set(comms[best_ci])
        while unsch:
            nxt = min(
                unsch,
                key=lambda t: (
                    sum(w_node[u] for u in (anc_map[t] - covered))
                    - sum(w_node[u] for u in (anc_map[t] & covered) if rem_refs[u] == 1),
                    len(anc_map[t] - covered),
                    height.get(t, 0),
                    t,
                ),
            )
            order.append(nxt)
            unsch.remove(nxt)
            covered.update(anc_map[nxt])
            for u in anc_map[nxt]:
                rem_refs[u] -= 1

    return order


def _compute_live_curve(
    defs: dict[int, tuple[str, int, int]],
    sched: list[int],
    n_regs: int,
    n_seeds: int,
) -> tuple[int, int, int, int, dict[int, int], list[tuple[int, int]]]:
    """
    Compute exact single-pass topological register pressure curve for `sched`.
    Returns `(ov_sum, ov_steps, peak_val, peak_i, last_use_s, ov_points)` where `ov_points`
    lists `(step_pk, idx)` for steps exceeding `n_regs`.
    """
    pos_in_s = {v: i for i, v in enumerate(sched)}
    last_use_s: dict[int, int] = {}
    for idx, v in enumerate(sched):
        _, a, b = defs[v]
        if a in pos_in_s:
            last_use_s[a] = idx
        if b in pos_in_s:
            last_use_s[b] = idx

    cur_live = n_seeds
    peak_i = 0
    peak_val = cur_live
    ov_sum = 0
    ov_steps = 0
    ov_points: list[tuple[int, int]] = []
    for idx, v in enumerate(sched):
        _, a, b = defs[v]
        dead = (1 if a in pos_in_s and last_use_s.get(a, -1) <= idx else 0) + (
            1 if b in pos_in_s and b != a and last_use_s.get(b, -1) <= idx else 0
        )
        step_pk = cur_live + (0 if dead > 0 else 1)
        if step_pk > peak_val:
            peak_val = step_pk
            peak_i = idx
        if step_pk > n_regs:
            ov_steps += 1
            ov_sum += step_pk - n_regs
            ov_points.append((step_pk, idx))
        cur_live = cur_live + (1 if v in last_use_s else 0) - dead
    return ov_sum, ov_steps, peak_val, peak_i, last_use_s, ov_points


def _find_disjoint_spill_peaks(
    defs: dict[int, tuple[str, int, int]],
    sched: list[int],
    n_regs: int,
    n_seeds: int,
    *,
    min_sep: int = 18,
    max_peaks: int = 3,
) -> list[int]:
    """Return up to `max_peaks` highest register-overflow step indices separated by >= `min_sep`."""
    _, _, _, _, _, ov_points = _compute_live_curve(defs, sched, n_regs, n_seeds)
    if not ov_points:
        return []
    ov_points.sort(key=lambda it: (-it[0], it[1]))
    chosen: list[int] = []
    for _, idx in ov_points:
        if all(abs(idx - p0) >= min_sep for p0 in chosen):
            chosen.append(idx)
            if len(chosen) >= max_peaks:
                break
    return chosen


def _cpsat_spill_window_schedule(
    needed: set[int],
    defs: dict[int, tuple[str, int, int]],
    sched: list[int],
    n_regs: int,
    n_seeds: int,
    *,
    win_len: int = 32,
    time_limit_s: float = 0.25,
    cpsat_workers: int = 1,
    target_peak: Optional[int] = None,
) -> Optional[list[int]]:
    """
    Bounded OR-Tools CP-SAT topological rescheduler on the highest-spill contiguous
    sub-window `[w_lo, w_hi)` of `sched`, directly minimizing live-register excess above `n_regs`.
    """
    n = len(sched)
    if n < 8:
        return None
    try:
        from ortools.sat.python import cp_model  # type: ignore
    except ImportError:
        return None

    _, _, peak_val, peak_i_auto, last_use_s, _ = _compute_live_curve(defs, sched, n_regs, n_seeds)
    if peak_val <= n_regs:
        return None
    peak_i = peak_i_auto if target_peak is None else max(0, min(n - 1, int(target_peak)))

    eff_w = min(win_len, n)
    w_lo = max(0, min(n - eff_w, peak_i - eff_w // 2))
    w_hi = w_lo + eff_w
    win_nodes = sched[w_lo:w_hi]
    win_set = set(win_nodes)
    w_idx = {v: i for i, v in enumerate(win_nodes)}
    W = len(win_nodes)

    # Identify live-in values produced in prefix that are still consumed in win or suffix
    live_in_nodes: list[int] = []
    live_in_last: list[int] = []
    # Count how many already-live values stay alive through the entire window into suffix
    pinned_through_cnt = 0
    for u in sched[:w_lo]:
        lu_u = last_use_s.get(u, -1)
        if lu_u >= w_hi:
            pinned_through_cnt += 1
        elif lu_u >= w_lo:
            cons = [w_idx[c] for c in win_nodes if defs[c][1] == u or defs[c][2] == u]
            if cons:
                live_in_nodes.append(u)
                live_in_last.append(max(cons))

    # Consumers inside window and suffix for each window node
    w_parents: list[list[int]] = [[] for _ in range(W)]
    w_children: list[list[int]] = [[] for _ in range(W)]
    w_out_to_suffix = [False] * W
    for i, v in enumerate(win_nodes):
        _, a, b = defs[v]
        if a in w_idx:
            pa = w_idx[a]
            w_parents[i].append(pa)
            w_children[pa].append(i)
        if b in w_idx and b != a:
            pb = w_idx[b]
            w_parents[i].append(pb)
            w_children[pb].append(i)
        if last_use_s.get(v, -1) >= w_hi:
            w_out_to_suffix[i] = True

    cap_live = max(2, n_regs - n_seeds - pinned_through_cnt)

    m = cp_model.CpModel()
    x = [[m.new_bool_var(f"x_{i}_{t}") for t in range(W)] for i in range(W)]
    for i in range(W):
        m.add_exactly_one(x[i])
        m.add_hint(x[i][i], 1)
        for t in range(W):
            if t != i:
                m.add_hint(x[i][t], 0)
    for t in range(W):
        m.add_exactly_one([x[i][t] for i in range(W)])

    # done[i][t] == 1 iff node i is scheduled at step <= t
    done = [[m.new_bool_var(f"d_{i}_{t}") for t in range(W)] for i in range(W)]
    for i in range(W):
        m.add(done[i][0] == x[i][0])
        for t in range(1, W):
            m.add(done[i][t] == done[i][t - 1] + x[i][t])

    # DAG precedence inside window
    for i in range(W):
        for p in w_parents[i]:
            for t in range(W):
                if t == 0:
                    m.add(x[i][0] == 0)
                else:
                    m.add(x[i][t] <= done[p][t - 1])

    # Track live window nodes after step t
    live_terms: list[list] = [[] for _ in range(W)]
    for i in range(W):
        if w_out_to_suffix[i]:
            for t in range(W):
                live_terms[t].append(done[i][t])
        elif w_children[i]:
            for t in range(W):
                # Live after step t if produced <= t and some child is not yet done <= t
                lv_t = m.new_bool_var(f"lv_{i}_{t}")
                any_pend = m.new_bool_var(f"ap_{i}_{t}")
                for c in w_children[i]:
                    m.add(any_pend >= 1 - done[c][t])
                m.add(lv_t >= done[i][t] + any_pend - 1)
                m.add(lv_t <= done[i][t])
                m.add(lv_t <= any_pend)
                live_terms[t].append(lv_t)

    # Track live-in prefix nodes consumed only inside window
    for li_idx in range(len(live_in_nodes)):
        u = live_in_nodes[li_idx]
        u_cons = [w_idx[c] for c in win_nodes if defs[c][1] == u or defs[c][2] == u]
        for t in range(W):
            li_t = m.new_bool_var(f"lin_{li_idx}_{t}")
            for c in u_cons:
                m.add(li_t >= 1 - done[c][t])
            live_terms[t].append(li_t)

    excess_vars = []
    for t in range(W):
        ex_t = m.new_int_var(0, W + len(live_in_nodes), f"ex_{t}")
        m.add(ex_t >= sum(live_terms[t]) - cap_live)
        excess_vars.append(ex_t)
    m.minimize(sum(excess_vars))

    sv = cp_model.CpSolver()
    sv.parameters.max_time_in_seconds = time_limit_s
    sv.parameters.num_search_workers = max(1, min(16, int(cpsat_workers)))
    st = sv.solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    new_win = [-1] * W
    for t in range(W):
        for i in range(W):
            if sv.boolean_value(x[i][t]):
                new_win[t] = win_nodes[i]
                break
        if new_win[t] == -1:
            return None
    if new_win == win_nodes:
        return None
    return sched[:w_lo] + new_win + sched[w_hi:]


def _allocate_schedule(
    puzzle: Puzzle,
    schedule: list[int],
    defs: dict[int, tuple[str, int, int]],
    *,
    soft_remat: bool = False,
    free_dead_seeds: bool = False,
    rem_weight: Optional[float] = None,
    pinned_seeds: Optional[frozenset[int]] = None,
) -> list[Instruction]:
    """
    Allocate `schedule` onto `puzzle.registers` registers cleanly.
    """
    seeds = set(puzzle.seeds)
    n_regs = puzzle.registers

    # Compute last direct consumer index and all future consumer positions
    import bisect
    last_use: dict[int, int] = {}
    use_positions: dict[int, list[int]] = defaultdict(list)
    for idx, v in enumerate(schedule):
        _, a, b = defs[v]
        last_use[a] = idx
        if b != a:
            last_use[b] = idx
        use_positions[a].append(idx)
        if b != a:
            use_positions[b].append(idx)

    # Compute seed transitive liveness (seed_last_needed[s]):
    # Conservative mode keeps a seed alive until its transitive cone finishes so any
    # intermediate can rematerialize; `free_dead_seeds=True` frees seeds at direct `last_use`
    # while barring eviction/remat paths needing an already-freed seed.
    seed_deps: dict[int, frozenset[int]] = {s: frozenset([s]) for s in seeds}
    for v in schedule:
        _, a, b = defs[v]
        seed_deps[v] = seed_deps.get(a, frozenset()) | seed_deps.get(b, frozenset())

    seed_last_needed: dict[int, int] = {}
    for idx, v in enumerate(schedule):
        for s in seed_deps[v]:
            seed_last_needed[s] = idx

    # Map register assignments (first handle duplicate seeds cleanly)
    val_to_reg: dict[int, int] = {}
    reg_to_val: dict[int, int] = {}
    free_regs: list[int] = []
    for i, s in enumerate(puzzle.seeds):
        if s not in val_to_reg:
            val_to_reg[s] = i
            reg_to_val[i] = s
        else:
            free_regs.append(i)
    for r in range(n_regs - 1, len(puzzle.seeds) - 1, -1):
        free_regs.append(r)

    instructions: list[Instruction] = []

    # Precompute node expiration indices once per schedule pass to avoid per-node lookups.
    _empty_fs: frozenset[int] = frozenset()
    _pin_s = pinned_seeds if pinned_seeds is not None else _empty_fs
    death_step: dict[int, int] = {
        lv: (
            (seed_last_needed.get(lv, -1) if (not free_dead_seeds or lv in _pin_s) else last_use.get(lv, -1))
            if lv in seeds else last_use.get(lv, -1)
        )
        for lv in defs
    }
    for lv in seeds:
        death_step[lv] = last_use.get(lv, -1) if (free_dead_seeds and lv not in _pin_s) else seed_last_needed.get(lv, -1)
    death_get = death_step.get
    live_seeds: set[int] = set(seeds)

    def _free_reg_val(lv: int) -> int:
        r_f = val_to_reg.pop(lv)
        del reg_to_val[r_f]
        if lv in seeds:
            live_seeds.discard(lv)
        return r_f

    def is_dead(lv: int, step_idx: int, protect: set[int]) -> bool:
        if lv in protect:
            return False
        return death_get(lv, -1) < step_idx

    def alloc_reg(step_idx: int, protect: set[int]) -> int:
        dead_lvs = [
            lv for lv in val_to_reg
            if lv not in protect and death_get(lv, -1) < step_idx
        ]
        if dead_lvs:
            for lv in dead_lvs:
                free_regs.append(_free_reg_val(lv))
        if free_regs:
            return free_regs.pop()

        # Must evict one live rematerializable value; sort by optimistic upper bound first.
        eff_rw = float(rem_weight) if rem_weight is not None else (0.15 if soft_remat else 1.0)
        cands: list[tuple[float, int, float, int]] = []
        for lv in val_to_reg:
            if lv in protect or lv in seeds:
                continue
            if free_dead_seeds and not seed_deps.get(lv, _empty_fs).issubset(live_seeds):
                continue
            up = use_positions.get(lv)
            if up:
                p0 = bisect.bisect_right(up, step_idx)
                rem_uses = len(up) - p0
                if rem_uses < 1:
                    rem_uses = 1
                nxt = up[p0] if p0 < len(up) else 10**9
            else:
                rem_uses = 1
                nxt = 10**9
            rem_factor = float(rem_uses) if eff_rw >= 0.999 else (1.0 + eff_rw * float(rem_uses - 1))
            upper_sc = (nxt - step_idx) / rem_factor
            cands.append((upper_sc, nxt, rem_factor, lv))

        cands.sort(key=lambda it: it[0], reverse=True)
        best_lv = None
        best_score = -1.0
        for upper_sc, nxt, rem_factor, lv in cands:
            if upper_sc <= best_score:
                break
            max_rc = int(upper_sc / best_score + 1e-6) if best_score > 0.0 else 1_000_000_000
            if max_rc < 1:
                break
            # Iterative remat check + future-death-aware cost weighting
            seen = {lv}
            rc = 1
            dying_pen = 0.0
            ok = True
            _, pa0, pb0 = defs[lv]
            stk = [pb0, pa0]
            while stk:
                u = stk.pop()
                if u != lv and u in val_to_reg:
                    if u not in seeds and death_get(u, 10**9) < nxt:
                        dying_pen += 0.65
                    continue
                if u in seen:
                    continue
                if u in seeds:
                    ok = False
                    break
                seen.add(u)
                rc += 1
                if rc > max_rc:
                    ok = False
                    break
                _, pa, pb = defs[u]
                stk.append(pb)
                stk.append(pa)
            if not ok:
                continue
            denom = max(1.0, (float(rc) + dying_pen) * rem_factor)
            sc = (nxt - step_idx) / denom
            if sc > best_score:
                best_score = sc
                best_lv = lv

        if best_lv is None:
            raise RuntimeError("Register allocator exhausted: all 48 registers live & non-rematerializable")
        if free_dead_seeds:
            lv_death = last_use.get(best_lv, -1)
            for s_dep in seed_deps.get(best_lv, _empty_fs):
                if lv_death > death_step.get(s_dep, -1):
                    death_step[s_dep] = lv_death
        return _free_reg_val(best_lv)

    def ensure_live(v: int, step_idx: int, protect: set[int]) -> int:
        if v in val_to_reg:
            return val_to_reg[v]
        if v in seeds:
            raise RuntimeError(f"Seed {v} missing when needed at step {step_idx}")
        op, a, b = defs[v]
        ensure_live(a, step_idx, protect | {b})
        ensure_live(b, step_idx, protect | {a})
        ra = val_to_reg[a]
        rb = val_to_reg[b]
        dst = None
        if a != v and is_dead(a, step_idx, protect | {b}):
            dst = ra
            _free_reg_val(a)
        elif b != v and is_dead(b, step_idx, protect | {a}):
            dst = rb
            _free_reg_val(b)
        else:
            dst = alloc_reg(step_idx, protect | {a, b})
        instructions.append(Instruction(op=op, src1=ra, src2=rb, dst=dst))
        if dst in reg_to_val and reg_to_val[dst] != v:
            ov = reg_to_val[dst]
            del val_to_reg[ov]
            if ov in seeds:
                live_seeds.discard(ov)
        val_to_reg[v] = dst
        reg_to_val[dst] = v
        return dst

    for idx, v in enumerate(schedule):
        op, a, b = defs[v]
        for lv in list(val_to_reg.keys()):
            if is_dead(lv, idx, {a, b}):
                free_regs.append(_free_reg_val(lv))

        ensure_live(a, idx, {b})
        ensure_live(b, idx, {a})
        ra = val_to_reg[a]
        rb = val_to_reg[b]

        # In-place overwrite if operand dies at this exact step (and isn't needed for seed deps)
        dst = None
        if a != v and (death_get(a, -1) <= idx if a in seeds else last_use.get(a, -1) <= idx):
            dst = ra
            _free_reg_val(a)
        elif b != v and (death_get(b, -1) <= idx if b in seeds else last_use.get(b, -1) <= idx):
            dst = rb
            _free_reg_val(b)
        else:
            dst = alloc_reg(idx, {a, b})

        if dst in reg_to_val and reg_to_val[dst] != v:
            ov = reg_to_val[dst]
            del val_to_reg[ov]
            if ov in seeds:
                live_seeds.discard(ov)
        val_to_reg[v] = dst
        reg_to_val[dst] = v
        instructions.append(Instruction(op=op, src1=ra, src2=rb, dst=dst))

    return instructions


def _schedule_min_live(
    needed: set[int],
    defs: dict[int, tuple[str, int, int]],
    height: dict[int, int],
) -> list[int]:
    """
    Topological Kahn list scheduler minimizing live register pressure:
    picks the ready node producing the steepest reduction in live registers
    (freeing operands at their last consumer).
    """
    deps_rem: dict[int, int] = {}
    children: dict[int, list[int]] = defaultdict(list)
    out_rem: dict[int, int] = defaultdict(int)

    for v in needed:
        _, a, b = defs[v]
        need_p = 0
        if a in needed:
            need_p += 1
            children[a].append(v)
            out_rem[a] += 1
        if b in needed and b != a:
            need_p += 1
            children[b].append(v)
            out_rem[b] += 1
        deps_rem[v] = need_p

    ready = {v for v, c in deps_rem.items() if c == 0}
    sched: list[int] = []
    while ready:
        best_v = min(
            ready,
            key=lambda v: (
                1
                - (1 if defs[v][1] in needed and out_rem[defs[v][1]] == 1 else 0)
                - (1 if defs[v][2] in needed and defs[v][2] != defs[v][1] and out_rem[defs[v][2]] == 1 else 0),
                out_rem.get(v, 0),
                height.get(v, 0),
                v,
            ),
        )
        ready.remove(best_v)
        sched.append(best_v)
        _, a, b = defs[best_v]
        if a in needed:
            out_rem[a] -= 1
        if b in needed and b != a:
            out_rem[b] -= 1
        for ch in children.get(best_v, ()):
            deps_rem[ch] -= 1
            if deps_rem[ch] == 0:
                ready.add(ch)
    return sched


def _schedule_min_live_beam(
    needed: set[int],
    defs: dict[int, tuple[str, int, int]],
    height: dict[int, int],
    ershov: dict[int, int],
    seeds: set[int],
    n_regs: int,
    *,
    beam_w: int = 16,
    pressure_first: bool = False,
) -> list[list[int]]:
    """
    Topological Kahn beam search minimizing register spills and peak/cumulative live
    register pressure across the entire DAG without cloning state per transition.
    """
    nodes = sorted(needed, key=lambda v: (height.get(v, 0), v))
    n = len(nodes)
    if n == 0:
        return []
    idx_of = {v: i for i, v in enumerate(nodes)}

    pa = [-1] * n
    pb = [-1] * n
    init_deps = [0] * n
    init_out = [0] * n
    children: list[list[int]] = [[] for _ in range(n)]
    h_arr = [height.get(v, 0) for v in nodes]
    e_arr = [ershov.get(v, 1) for v in nodes]

    for i, v in enumerate(nodes):
        _, a, b = defs[v]
        d = 0
        ia = idx_of.get(a, -1)
        if ia >= 0:
            pa[i] = ia
            d += 1
            children[ia].append(i)
            init_out[ia] += 1
        ib = idx_of.get(b, -1)
        if ib >= 0 and ib != ia:
            pb[i] = ib
            d += 1
            children[ib].append(i)
            init_out[ib] += 1
        init_deps[i] = d

    ch_tup = [tuple(c) for c in children]
    eff_cap = max(4, n_regs - len(seeds))
    soft_cap = max(2, eff_cap - 4)
    init_ready = [i for i in range(n) if init_deps[i] == 0]

    # State: (spills, cum_excess, peak, live_cnt, mask, deps_rem, out_rem, ready_set, back_node)
    # Linked list back_node = (prev_back_node_or_None, chosen_idx) avoids O(N^2) path copying.
    beam: list[tuple[int, int, int, int, int, list[int], list[int], list[int], tuple | None]] = [
        (0, 0, 0, 0, 0, init_deps, init_out, init_ready, None)
    ]

    for _step in range(n):
        best_for_mask: dict[int, tuple[tuple[int, int, int, int, int, int, int], int, int, int, int, int, int]] = {}
        for s_idx, (spills, cum_ex, peak, live_cnt, mask, deps_rem, out_rem, ready, _) in enumerate(beam):
            for u in ready:
                nmask = mask | (1 << u)
                ia = pa[u]
                ib = pb[u]
                freed = (1 if ia >= 0 and out_rem[ia] == 1 else 0) + (
                    1 if ib >= 0 and out_rem[ib] == 1 else 0
                )
                peak_step = live_cnt + (0 if freed > 0 else 1)
                keeps = 1 if init_out[u] > 0 else 0
                nlive = live_cnt + keeps - freed
                nspills = spills + (peak_step - eff_cap if peak_step > eff_cap else 0)
                npeak = peak if peak >= peak_step else peak_step
                ncum = cum_ex + (nlive - soft_cap if nlive > soft_cap else 0) + (
                    nlive if pressure_first else 0
                )
                if pressure_first:
                    key = (nspills, nlive, npeak, ncum, init_out[u], e_arr[u], h_arr[u])
                else:
                    key = (nspills, npeak, ncum, nlive, init_out[u], e_arr[u], h_arr[u])
                prev = best_for_mask.get(nmask)
                if prev is None or key < prev[0]:
                    best_for_mask[nmask] = (key, nspills, ncum, npeak, nlive, s_idx, u)

        if not best_for_mask:
            break
        cands = list(best_for_mask.values())
        if len(cands) > beam_w:
            cands.sort(key=lambda x: x[0])
            cands = cands[:beam_w]

        next_beam: list[tuple[int, int, int, int, int, list[int], list[int], list[int], tuple | None]] = []
        for _, nspills, ncum, npeak, nlive, s_idx, u in cands:
            _, _, _, _, mask, deps_rem, out_rem, ready, back = beam[s_idx]
            ndeps = list(deps_rem)
            nout = list(out_rem)
            nready = [r for r in ready if r != u]
            ia = pa[u]
            ib = pb[u]
            if ia >= 0:
                nout[ia] -= 1
            if ib >= 0:
                nout[ib] -= 1
            for ch in ch_tup[u]:
                nv = ndeps[ch] - 1
                ndeps[ch] = nv
                if nv == 0:
                    nready.append(ch)
            next_beam.append((nspills, ncum, npeak, nlive, mask | (1 << u), ndeps, nout, nready, (back, u)))
        beam = next_beam

    schedules: list[list[int]] = []
    for state in beam:
        path: list[int] = []
        cur = state[8]
        while cur is not None:
            path.append(nodes[cur[1]])
            cur = cur[0]
        path.reverse()
        if len(path) == n:
            schedules.append(path)
    return schedules


def _emergency_compile(
    puzzle: Puzzle,
    defs: dict[int, tuple[str, int, int]],
    height: dict[int, int],
) -> list[Instruction]:
    """
    Crash-proof low-pressure Sethi-Ullman subtree compiler fallback.
    Builds targets one-by-one holding only `seeds` + an active evaluation stack
    so any valid acyclic DAG with <= (registers - 4) seeds always compiles cleanly.
    """
    seeds = set(puzzle.seeds)
    n_regs = puzzle.registers
    targets = sorted(set(puzzle.targets) - seeds, key=lambda x: (height.get(x, 0), x))

    val_to_reg: dict[int, int] = {}
    reg_to_val: dict[int, int] = {}
    seed_regs: set[int] = set()
    for i, s in enumerate(puzzle.seeds):
        if s not in val_to_reg:
            val_to_reg[s] = i
            reg_to_val[i] = s
            seed_regs.add(i)

    def _free_reg(protected_regs: set[int]) -> int:
        for r in range(n_regs - 1, -1, -1):
            if r not in reg_to_val and r not in protected_regs and r not in seed_regs:
                return r
        for r in range(n_regs - 1, -1, -1):
            if r not in protected_regs and r not in seed_regs:
                old_v = reg_to_val.pop(r)
                val_to_reg.pop(old_v, None)
                return r
        raise RuntimeError(f"Too many pinned seed registers ({len(seed_regs)}) for {n_regs} regs")

    instructions: list[Instruction] = []
    tree_sz: dict[int, int] = {}

    def tsize(u: int, vis: set[int]) -> int:
        if u in seeds or u in val_to_reg:
            return 0
        if u in tree_sz:
            return tree_sz[u]
        if u in vis:
            return 1
        vis.add(u)
        _, a, b = defs[u]
        sz = 1 + tsize(a, vis) + (tsize(b, vis) if b != a else 0)
        tree_sz[u] = sz
        return sz

    def eval_node(u: int, protected_regs: set[int]) -> int:
        if u in val_to_reg:
            return val_to_reg[u]
        op, a, b = defs[u]
        if a == b:
            ra = eval_node(a, protected_regs)
            dst = _free_reg(protected_regs | {ra})
            val_to_reg[u] = dst
            reg_to_val[dst] = u
            instructions.append(Instruction(op=op, src1=ra, src2=ra, dst=dst))
            return dst
        sa = tsize(a, set())
        sb = tsize(b, set())
        if sa >= sb:
            ra = eval_node(a, protected_regs)
            rb = eval_node(b, protected_regs | {ra})
            ra = val_to_reg[a] if a in val_to_reg else eval_node(a, protected_regs | {rb})
        else:
            rb = eval_node(b, protected_regs)
            ra = eval_node(a, protected_regs | {rb})
            rb = val_to_reg[b] if b in val_to_reg else eval_node(b, protected_regs | {ra})
        dst = _free_reg(protected_regs | {ra, rb})
        val_to_reg[u] = dst
        reg_to_val[dst] = u
        instructions.append(Instruction(op=op, src1=ra, src2=rb, dst=dst))
        return dst

    for t in targets:
        eval_node(t, set())
    return instructions


def _partition_targets_by_live_budget(
    targets: list[int],
    seeds: set[int],
    defs: dict[int, tuple[str, int, int]],
    metric: dict[int, int],
) -> list[list[int]]:
    """
    P3a Kernighan-Lin bipartite community target ordering:
    Recursively bisects `targets` minimizing shared cross-cut intermediate hub weight
    (bit_length + cone sharing) so each partition compiles with <=48 live registers.
    """
    if len(targets) <= 4:
        return [list(targets)]

    ancs: dict[int, set[int]] = {}
    for t in targets:
        vis: set[int] = set()
        stk = [t]
        while stk:
            u = stk.pop()
            if u in vis or u in seeds or u not in defs:
                continue
            vis.add(u)
            _, ca, cb = defs[u]
            stk.append(ca)
            stk.append(cb)
        ancs[t] = vis

    def _kl_bisect(grp: list[int]) -> tuple[list[int], list[int]]:
        if len(grp) <= 3:
            return grp, []
        # Deterministic heavy-cone furthest seed pair as anchors
        g_set = set(grp)
        t_a = max(grp, key=lambda x: (metric.get(x, 0), len(ancs[x]), x))
        t_b = min(
            (x for x in grp if x != t_a),
            key=lambda x: (len(ancs[x] & ancs[t_a]), -len(ancs[x]), x),
        )
        left: list[int] = [t_a]
        right: list[int] = [t_b]
        u_l = set(ancs[t_a])
        u_r = set(ancs[t_b])
        rem = sorted((x for x in grp if x != t_a and x != t_b), key=lambda x: (-len(ancs[x]), x))
        for x in rem:
            ax = ancs[x]
            if len(left) * 3 > len(grp) * 2:
                right.append(x)
                u_r.update(ax)
            elif len(right) * 3 > len(grp) * 2:
                left.append(x)
                u_l.update(ax)
            else:
                gl = sum(h.bit_length() for h in (ax & u_l))
                gr = sum(h.bit_length() for h in (ax & u_r))
                if gl >= gr:
                    left.append(x)
                    u_l.update(ax)
                else:
                    right.append(x)
                    u_r.update(ax)

        # Pairwise KL swaps minimizing cross-partition hub bit-weight
        def _cut_cost(la: set[int], rb: set[int]) -> int:
            ua: set[int] = set()
            for x in la:
                ua.update(ancs[x])
            ub: set[int] = set()
            for x in rb:
                ub.update(ancs[x])
            return sum(h.bit_length() for h in (ua & ub))

        la_s, rb_s = set(left), set(right)
        best_c = _cut_cost(la_s, rb_s)
        for _ in range(min(12, len(grp))):
            best_sw = None
            for xa in list(la_s):
                if xa not in g_set:
                    continue
                for xb in list(rb_s):
                    la_s.remove(xa); rb_s.add(xa)
                    rb_s.remove(xb); la_s.add(xb)
                    c_try = _cut_cost(la_s, rb_s)
                    if c_try < best_c:
                        best_c = c_try
                        best_sw = (xa, xb)
                    rb_s.remove(xa); la_s.add(xa)
                    la_s.remove(xb); rb_s.add(xb)
            if best_sw is None:
                break
            xa, xb = best_sw
            la_s.remove(xa); rb_s.add(xa)
            rb_s.remove(xb); la_s.add(xb)
        out_l = sorted(la_s, key=lambda x: (metric.get(x, 0), len(ancs[x]), x))
        out_r = sorted(rb_s, key=lambda x: (metric.get(x, 0), len(ancs[x]), x))
        return out_l, out_r

    p0, p1 = _kl_bisect(list(targets))
    orders: list[list[int]] = []
    if p0 and p1:
        orders.append(p0 + p1)
        orders.append(p1 + p0)
        if len(targets) >= 12:
            p0a, p0b = _kl_bisect(p0)
            p1a, p1b = _kl_bisect(p1)
            merged_4 = [g for g in (p0a, p0b, p1a, p1b) if g]
            if len(merged_4) >= 3:
                orders.append([x for g in merged_4 for x in g])
    else:
        orders.append(list(targets))
    return orders


def compile_dag(
    puzzle: Puzzle,
    defs: dict[int, tuple[str, int, int]],
    *,
    n_trials: int = 48,
    max_time_s: float | None = None,
    n_threads: int | None = None,
) -> list[Instruction]:
    """
    Compile an acyclic value DAG `defs` covering all `puzzle.targets` into
    valid 48-register `Instruction`s, minimizing register spills via Min-Cut,
    Sethi-Ullman / Subtree-Affinity ordering, min-live Kahn scheduling, and
    local permutation hill-climbing within optional `max_time_s`.
    """
    import os
    t_comp0 = time.monotonic()
    comp_dl = (t_comp0 + float(max_time_s)) if max_time_s is not None else None
    fast_screen = (int(n_trials) <= 24)
    if n_threads is not None:
        eff_nt = max(1, min(16, int(n_threads)))
    else:
        _env_w = os.environ.get("SANTA_WORKER_THREADS")
        if _env_w and _env_w.isdigit():
            eff_nt = max(1, min(16, int(_env_w)))
        elif os.environ.get("OMP_NUM_THREADS") == "1":
            eff_nt = 1
        else:
            eff_nt = max(1, min(16, os.cpu_count() or 1))

    seeds = set(puzzle.seeds)
    targets = sorted(set(puzzle.targets) - seeds)
    if not targets:
        return []

    needed = _extract_needed_subgraph(puzzle, defs)
    if not needed:
        return []

    optimal_len = len(needed)
    _puz_sig = (tuple(puzzle.seeds), tuple(targets), puzzle.value_limit, puzzle.registers)
    _edges_sig = frozenset((k, defs[k]) for k in needed)
    _cache_key = (_puz_sig, _edges_sig)
    _cached = _COMPILE_CACHE.get(_cache_key)
    if _cached is not None:
        _c_trials, _c_prog = _cached
        if _c_trials >= n_trials or len(_c_prog) == optimal_len:
            return list(_c_prog)

    height = _compute_heights(needed, seeds, defs)
    ershov = _compute_ershov(needed, seeds, defs)

    kl_orders: list[list[int]] = []
    if fast_screen:
        raw_orders = [
            _mincut_target_order(targets, seeds, defs, height),
            _community_target_order(targets, seeds, defs, height, n_regs=puzzle.registers, heavy_hub_weight=3),
            _hub_cluster_target_order(targets, seeds, defs, ershov),
            sorted(targets, key=lambda x: (-ershov.get(x, 1), -height.get(x, 0), x)),
            sorted(targets, key=lambda x: (ershov.get(x, 1), height.get(x, 0), x)),
        ]
    else:
        kl_orders = _partition_targets_by_live_budget(targets, seeds, defs, ershov)
        raw_orders = [
            _mincut_target_order(targets, seeds, defs, height),
            _community_target_order(targets, seeds, defs, height, n_regs=puzzle.registers, heavy_hub_weight=3),
            _community_target_order(targets, seeds, defs, height, n_regs=puzzle.registers, heavy_hub_weight=1),
            _hub_cluster_target_order(targets, seeds, defs, ershov),
            _affinity_target_order(targets, seeds, defs, height),
            *kl_orders,
            sorted(targets, key=lambda x: (ershov.get(x, 1), height.get(x, 0), x)),
            sorted(targets, key=lambda x: (height.get(x, 0), x)),
            sorted(targets, key=lambda x: (x.bit_length(), x)),
            sorted(targets, key=lambda x: (-height.get(x, 0), x)),
        ]
    seen_ord_t: set[tuple[int, ...]] = set()
    target_orders: list[list[int]] = []
    for _ro in raw_orders:
        _kt = tuple(_ro)
        if _kt not in seen_ord_t:
            seen_ord_t.add(_kt)
            target_orders.append(_ro)

    best_prog: list[Instruction] | None = None
    best_order: list[int] = target_orders[0]
    best_metric: dict[int, int] = ershov
    best_sched: list[int] | None = None
    top_scheds: list[list[int]] = []
    seen_scheds: set[tuple[int, ...]] = set()

    def try_schedule(
        sched: list[int], order_ref: list[int] | None = None, metric_ref: dict[int, int] | None = None
    ) -> bool:
        nonlocal best_prog, best_order, best_metric, best_sched
        key = tuple(sched)
        if key in seen_scheds:
            return False
        seen_scheds.add(key)
        try:
            prog = _allocate_schedule(puzzle, sched, defs, soft_remat=False)
            if len(prog) > optimal_len and seeds:
                try:
                    prog_fd = _allocate_schedule(puzzle, sched, defs, soft_remat=False, free_dead_seeds=True)
                    if len(prog_fd) < len(prog):
                        prog = prog_fd
                except RuntimeError:
                    pass
            if best_prog is None or len(prog) < len(best_prog):
                best_prog = prog
                best_sched = sched
                top_scheds.append(sched)
                if order_ref is not None:
                    best_order = list(order_ref)
                if metric_ref is not None:
                    best_metric = metric_ref
                return True
        except RuntimeError:
            pass
        return False

    _cpp_sa_fn = None
    if len(needed) >= 12 and puzzle.registers <= 64 and len(seeds) <= 64 and n_trials > 0:
        try:
            from src.sa_engine import get_sa_clib, sa_optimize_topo_schedule
            if get_sa_clib() is not None:
                _cpp_sa_fn = sa_optimize_topo_schedule
        except Exception:
            _cpp_sa_fn = None

    def try_order(
        order: list[int], flip_tie: bool = False, metric: dict[int, int] | None = None
    ) -> bool:
        m = metric if metric is not None else height
        sched = _schedule_dfs(order, seeds, defs, m, lighter_first_on_tie=flip_tie)
        return try_schedule(sched, order, m)

    def _past_comp_dl(min_rem_s: float = 0.0) -> bool:
        return comp_dl is not None and best_prog is not None and (time.monotonic() + min_rem_s) >= comp_dl

    dfs_cands: list[tuple[tuple[int, int, int], list[int], list[int], dict[int, int]]] = []
    seen_dfs_sig: set[tuple[int, ...]] = set()
    n_seeds_base = len(seeds)
    for order in target_orders:
        for m_eval in ((ershov,) if fast_screen else (ershov, height)):
            for flip_tie in (False, True):
                sc_d = _schedule_dfs(order, seeds, defs, m_eval, lighter_first_on_tie=flip_tie)
                sig_d = tuple(sc_d)
                if sig_d in seen_dfs_sig:
                    continue
                seen_dfs_sig.add(sig_d)
                ov_sum, ov_steps, pk_val, _, _, _ = _compute_live_curve(defs, sc_d, puzzle.registers, n_seeds_base)
                dfs_cands.append(((ov_sum, ov_steps, pk_val), sc_d, order, m_eval))
    dfs_cands.sort(key=lambda it: it[0])

    max_py_dfs = (4 if fast_screen else 6) if (_cpp_sa_fn is not None and len(dfs_cands) > 6) else len(dfs_cands)
    for _, sc_d, ord_d, met_d in dfs_cands[:max_py_dfs]:
        if _past_comp_dl():
            break
        try_schedule(sc_d, ord_d, met_d)
        if best_prog is not None and len(best_prog) == optimal_len:
            break

    beam_sched_cache: dict[bool, list[list[int]]] = {}
    if (best_prog is None or len(best_prog) > optimal_len) and not _past_comp_dl():
        try_schedule(_schedule_min_live(needed, defs, height))
    if (best_prog is None or len(best_prog) > optimal_len) and (not fast_screen or best_prog is None) and not _past_comp_dl():
        cur_sp = (len(best_prog) - optimal_len) if best_prog is not None else 99
        bw_live = (12 if fast_screen else 24) if (cur_sp >= 4 and optimal_len <= 440) else (8 if fast_screen else 16)
        n_keep_b = (3 if fast_screen else 6) if cur_sp >= 4 else (2 if fast_screen else 4)
        for pf in (False, True):
            if _past_comp_dl():
                break
            b_list = _schedule_min_live_beam(
                needed, defs, height, ershov, seeds, puzzle.registers, beam_w=bw_live, pressure_first=pf
            )
            beam_sched_cache[pf] = b_list
            for b_sched in b_list[:n_keep_b]:
                if _past_comp_dl():
                    break
                try_schedule(b_sched)
                if best_prog is not None and len(best_prog) == optimal_len:
                    break
            if best_prog is not None and len(best_prog) == optimal_len:
                break

    if _cpp_sa_fn is None and best_prog is not None and len(best_prog) > optimal_len and best_sched is not None and not _past_comp_dl():
        for _sr_init, _fd_init in ((True, False), (False, True), (True, True)):
            if not _fd_init or seeds:
                try:
                    _p_early = _allocate_schedule(puzzle, best_sched, defs, soft_remat=_sr_init, free_dead_seeds=_fd_init)
                    if len(_p_early) < len(best_prog):
                        best_prog = _p_early
                except RuntimeError:
                    pass

    # Primary C++17 OpenMP exact-allocator topological SA (replaces slow Python SA + hill climb when available)
    if (
        _cpp_sa_fn is not None
        and best_prog is not None
        and len(best_prog) > optimal_len
        and (not fast_screen or n_trials >= 6 or (len(best_prog) - optimal_len) >= 2)
        and not _past_comp_dl()
    ):
        try:
            sa_inits: list[list[int]] = []
            seen_sa_t: set[tuple[int, ...]] = set()
            cand_in = []
            if best_sched is not None:
                cand_in.append(best_sched)
            cand_in.extend(reversed(top_scheds[-6:]))
            cand_in.extend(it[1] for it in dfs_cands[:10])
            for sc_in in cand_in:
                tk = tuple(sc_in)
                if len(sc_in) == len(needed) and tk not in seen_sa_t:
                    seen_sa_t.add(tk)
                    sa_inits.append(sc_in)
            for pf_sa in (True, False):
                if len(sa_inits) >= (5 if fast_screen else 10):
                    break
                b_cached = beam_sched_cache.get(pf_sa)
                if b_cached is None:
                    b_cached = _schedule_min_live_beam(
                        needed, defs, height, ershov, seeds, puzzle.registers,
                        beam_w=(10 if fast_screen else 16), pressure_first=pf_sa,
                    )
                for sc_ml in b_cached[:2]:
                    tk = tuple(sc_ml)
                    if len(sc_ml) == len(needed) and tk not in seen_sa_t:
                        seen_sa_t.add(tk)
                        sa_inits.append(sc_ml)
            if sa_inits:
                sp_cur = len(best_prog) - optimal_len
                if fast_screen:
                    sa_bud = 0.18 if sp_cur >= 2 else 0.12
                    sa_iters = 1600
                else:
                    sa_bud = 0.90 if (n_trials >= 120 and sp_cur >= 6) else (0.75 if (n_trials >= 120 and sp_cur >= 4) else (0.50 if sp_cur >= 2 else 0.30))
                    sa_iters = 7500 if sa_bud >= 0.45 else 3500
                if comp_dl is not None:
                    sa_bud = min(sa_bud, max(0.05, (comp_dl - time.monotonic()) * 0.65))
                p_sa_topo = _cpp_sa_fn(
                    puzzle, defs, needed, sa_inits, time_budget=sa_bud, max_iters=sa_iters, n_threads=eff_nt,
                )
                if p_sa_topo is not None and len(p_sa_topo) < len(best_prog):
                    best_prog = p_sa_topo
        except Exception:
            pass

    # Fallback Python liveness SA pre-search + exact-allocator hill-climbing when C++ SA is unavailable or tiny DAG
    sa_pool: list[tuple[list[int], dict[int, int]]] = []
    if _cpp_sa_fn is None and best_prog is not None and len(best_prog) > optimal_len and len(targets) > 2 and n_trials > 0 and not _past_comp_dl():
        nodes_l = sorted(needed)
        n_l = len(nodes_l)
        idx_l = {v: i for i, v in enumerate(nodes_l)}
        pa_l = [idx_l.get(defs[v][1], -1) for v in nodes_l]
        pb_l = [idx_l.get(defs[v][2], -1) for v in nodes_l]
        init_out_l = [0] * n_l
        for i_l in range(n_l):
            if pa_l[i_l] >= 0:
                init_out_l[pa_l[i_l]] += 1
            if pb_l[i_l] >= 0 and pb_l[i_l] != pa_l[i_l]:
                init_out_l[pb_l[i_l]] += 1
        n_regs = puzzle.registers
        n_seeds_base = len(seeds)

        dfs_pair_cache: dict[int, tuple[list[int], list[int]]] = {}

        def _get_dfs_pair(m_ev: dict[int, int]) -> tuple[list[int], list[int]]:
            mid_k = id(m_ev)
            cached = dfs_pair_cache.get(mid_k)
            if cached is not None:
                return cached
            c0 = [-1] * n_l
            c1 = [-1] * n_l
            for u_i, v in enumerate(nodes_l):
                _, a, b = defs[v]
                ia = pa_l[u_i]
                ib = pb_l[u_i]
                if m_ev.get(a, 0) > m_ev.get(b, 0):
                    c0[u_i] = ia
                    c1[u_i] = ib if ib != ia else -1
                else:
                    c0[u_i] = ib
                    c1[u_i] = ia if ia != ib else -1
            dfs_pair_cache[mid_k] = (c0, c1)
            return c0, c1

        def _fast_pressure(ord_i: list[int], c0: list[int], c1: list[int]) -> tuple[int, int, int, int]:
            vis = bytearray(n_l)
            sc_i: list[int] = []
            app = sc_i.append
            for root in ord_i:
                if vis[root]:
                    continue
                stk = [(root, 0)]
                while stk:
                    u, ph = stk.pop()
                    if vis[u]:
                        continue
                    if ph == 0:
                        stk.append((u, 1))
                        u1 = c1[u]
                        if u1 >= 0 and not vis[u1]:
                            stk.append((u1, 0))
                        u0 = c0[u]
                        if u0 >= 0 and not vis[u0]:
                            stk.append((u0, 0))
                    else:
                        vis[u] = 1
                        app(u)
            lu = [-1] * n_l
            for st_i, u_i in enumerate(sc_i):
                a_i = pa_l[u_i]
                b_i = pb_l[u_i]
                if a_i >= 0:
                    lu[a_i] = st_i
                if b_i >= 0:
                    lu[b_i] = st_i
            cur = n_seeds_base
            ov_sum = 0
            ov_steps = 0
            warm_sum = 0
            soft_cap = max(2, n_regs - 4)
            max_l = cur
            for st_i, u_i in enumerate(sc_i):
                a_i = pa_l[u_i]
                b_i = pb_l[u_i]
                dead = (1 if a_i >= 0 and lu[a_i] <= st_i else 0) + (
                    1 if b_i >= 0 and b_i != a_i and lu[b_i] <= st_i else 0
                )
                peak_st = cur + (0 if dead > 0 else 1)
                if peak_st > max_l:
                    max_l = peak_st
                if peak_st > n_regs:
                    ov_steps += 1
                    ov_sum += peak_st - n_regs
                elif peak_st > soft_cap:
                    warm_sum += peak_st - soft_cap
                cur = cur + 1 - dead - (1 if init_out_l[u_i] == 0 else 0)
            return (ov_sum, ov_steps, max_l, warm_sum)

        rng = random.Random(42)
        t_sa = time.monotonic()
        init_spills = len(best_prog) - optimal_len
        if fast_screen:
            eff_trials = max(1, int(n_trials))
            sa_safety_limit = min(0.28, max(0.05, eff_trials * 0.012))
            sa_steps_main = min(320, max(64, eff_trials * 12))
            max_sa_cfgs = 2
            pool_eval_k = 6
        else:
            eff_trials = max(n_trials, 192 if init_spills >= 6 else (144 if init_spills >= 3 else 112)) if (init_spills > 0 and optimal_len <= 640) else n_trials
            sa_safety_limit = 2.4 if init_spills >= 12 else (1.6 if init_spills >= 4 else 0.9)
            sa_steps_main = min(1400, max(320, eff_trials * (10 if init_spills >= 8 else 8)))
            max_sa_cfgs = 4
            pool_eval_k = 14
        if comp_dl is not None:
            _comp_rem_sa = max(0.0, (comp_dl - 0.35) - t_sa)
            sa_safety_limit = min(sa_safety_limit, max(0.03, _comp_rem_sa * 0.45))
        alt_m = height if best_metric is ershov else ershov
        start_configs: list[tuple[list[int], dict[int, int], float, int]] = [
            (
                list(best_order),
                best_metric,
                sa_safety_limit,
                sa_steps_main,
            )
        ]
        seen_start_k: set[tuple[int, ...]] = {tuple(best_order)}
        extra_starts: list[tuple[list[int], dict[int, int]]] = []
        if init_spills >= 4 and max_sa_cfgs > 1:
            if len(target_orders) > 1:
                extra_starts.append((target_orders[1], ershov))
            if kl_orders:
                extra_starts.append((kl_orders[0], alt_m))
            if len(target_orders) > 3:
                extra_starts.append((target_orders[min(3, len(target_orders) - 1)], height))
        for e_ord, e_met in extra_starts:
            ek = tuple(e_ord)
            if ek not in seen_start_k and len(start_configs) < max_sa_cfgs:
                seen_start_k.add(ek)
                start_configs.append((list(e_ord), e_met, sa_safety_limit * 0.5, min(600, max(120, eff_trials * 4))))

        seen_o: set[tuple[int, ...]] = set()
        for start_ord, eval_m, cfg_bud, max_sa_steps in start_configs:
            t_cfg = time.monotonic()
            if comp_dl is not None and t_cfg >= comp_dl:
                break
            c0_m, c1_m = _get_dfs_pair(eval_m)
            cur_i = [idx_l[t] for t in start_ord]
            cur_p = _fast_pressure(cur_i, c0_m, c1_m)
            best_p = cur_p
            for st_sa in range(max_sa_steps):
                now_sa = time.monotonic()
                if (now_sa - t_cfg) > cfg_bud or (now_sa - t_sa) > sa_safety_limit or (comp_dl is not None and now_sa >= comp_dl):
                    break
                cand_i = list(cur_i)
                mv = st_sa & 3
                if mv == 0:
                    i = rng.randrange(len(cand_i) - 1)
                    cand_i[i], cand_i[i + 1] = cand_i[i + 1], cand_i[i]
                elif mv == 1:
                    i, j = rng.sample(range(len(cand_i)), 2)
                    cand_i[i], cand_i[j] = cand_i[j], cand_i[i]
                elif mv == 2:
                    i = rng.randrange(len(cand_i))
                    j = rng.randrange(len(cand_i))
                    val = cand_i.pop(i)
                    cand_i.insert(j, val)
                else:
                    sz = min(3, max(2, len(cand_i) // 6))
                    if len(cand_i) > sz + 1:
                        i = rng.randrange(len(cand_i) - sz + 1)
                        blk = cand_i[i : i + sz]
                        del cand_i[i : i + sz]
                        j = rng.randrange(len(cand_i) + 1)
                        cand_i[j:j] = blk
                p_sc = _fast_pressure(cand_i, c0_m, c1_m)
                allow_w = max(4, cur_p[0] // 25)
                if p_sc <= cur_p or (p_sc[0] - cur_p[0] <= allow_w and rng.random() < 0.08):
                    cur_i, cur_p = cand_i, p_sc
                    if p_sc <= best_p:
                        best_p = p_sc
                        t_k = tuple(cand_i)
                        if t_k not in seen_o:
                            seen_o.add(t_k)
                            sa_pool.append(([nodes_l[ui] for ui in cand_i], eval_m))

        for sa_o, eval_m in sa_pool[-pool_eval_k:]:
            if _past_comp_dl():
                break
            try_order(sa_o, flip_tie=False, metric=eval_m)
            if len(best_prog) == optimal_len or _past_comp_dl():
                break
            try_order(sa_o, flip_tie=True, metric=eval_m)
            if len(best_prog) == optimal_len:
                break

    if _cpp_sa_fn is None and best_prog is not None and len(best_prog) > optimal_len and len(targets) > 2 and n_trials > 0 and not _past_comp_dl():
        rng = random.Random(42)
        t_start = time.monotonic()
        cur_order = list(best_order)
        sp_now = len(best_prog) - optimal_len
        if fast_screen:
            hill_trials = min(max(1, int(n_trials)), 20)
            hill_tlim = min(0.24, max(0.05, int(n_trials) * 0.010))
        else:
            hill_trials = max(n_trials, 192 if sp_now >= 6 else (144 if sp_now >= 3 else 96)) if optimal_len <= 640 else n_trials
            hill_tlim = 3.5 if sp_now >= 6 else 3.0
        if comp_dl is not None:
            _sr_tail = min(0.45, max(0.15, (comp_dl - t_start) * 0.18))
            hill_tlim = min(hill_tlim, max(0.03, (comp_dl - _sr_tail) - t_start))
        alt_metric_h = height if best_metric is ershov else ershov
        for trial in range(hill_trials):
            now_h = time.monotonic()
            if (now_h - t_start) > hill_tlim or (comp_dl is not None and now_h >= comp_dl):
                break
            cand_order = list(cur_order)
            if trial % 4 == 0:
                i = rng.randrange(len(cand_order) - 1)
                cand_order[i], cand_order[i + 1] = cand_order[i + 1], cand_order[i]
            elif trial % 4 == 1:
                i, j = rng.sample(range(len(cand_order)), 2)
                cand_order[i], cand_order[j] = cand_order[j], cand_order[i]
            elif trial % 4 == 2:
                i = rng.randrange(len(cand_order))
                j = rng.randrange(len(cand_order))
                val = cand_order.pop(i)
                cand_order.insert(j, val)
            else:
                # Move a contiguous 2-3 target cluster together
                sz = min(3, max(2, len(cand_order) // 6))
                if len(cand_order) > sz + 1:
                    i = rng.randrange(len(cand_order) - sz + 1)
                    blk = cand_order[i : i + sz]
                    del cand_order[i : i + sz]
                    j = rng.randrange(len(cand_order) + 1)
                    cand_order[j:j] = blk

            ev_m = alt_metric_h if (sp_now >= 4 and trial % 8 == 7) else best_metric
            if try_order(cand_order, flip_tie=(trial % 2 == 1), metric=ev_m):
                cur_order = list(cand_order)
                sp_now = len(best_prog) - optimal_len
                if len(best_prog) == optimal_len:
                    break

    if best_prog is not None and len(best_prog) > optimal_len and not _past_comp_dl():
        cand_sr = list(reversed(top_scheds[-8:]))
        seen_sr = {tuple(s) for s in cand_sr}
        sr_src_ords = [(o, ershov) for o in target_orders[:5]] + [(o, m) for o, m in (sa_pool[-4:] if len(targets) > 2 and n_trials > 0 else [])]
        for sr_ord, sr_m in sr_src_ords:
            if _past_comp_dl():
                break
            sc_try = _schedule_dfs(sr_ord, seeds, defs, sr_m, lighter_first_on_tie=False)
            if tuple(sc_try) not in seen_sr:
                seen_sr.add(tuple(sc_try))
                cand_sr.append(sc_try)
        sc_mlive = _schedule_min_live(needed, defs, height)
        if tuple(sc_mlive) not in seen_sr:
            cand_sr.append(sc_mlive)
        if _cpp_sa_fn is not None:
            cand_sr = cand_sr[:3]
        elif fast_screen or n_trials <= 32:
            cand_sr = cand_sr[:6]
        for sc_try in cand_sr:
            if _past_comp_dl() or len(best_prog) == optimal_len:
                break
            try:
                p_sr = _allocate_schedule(puzzle, sc_try, defs, soft_remat=True)
                if len(p_sr) < len(best_prog):
                    best_prog = p_sr
            except RuntimeError:
                pass

    top_seed: Optional[int] = None
    if best_prog is not None and len(best_prog) > optimal_len and seeds and not _past_comp_dl():
        # Partial + full dead-seed reclamation sweep: pin top-depended seeds for remat while freeing others early
        seed_use_cnt = {s: 0 for s in seeds}
        for v_n in needed:
            _, pa_n, pb_n = defs[v_n]
            if pa_n in seed_use_cnt:
                seed_use_cnt[pa_n] += 1
            if pb_n in seed_use_cnt and pb_n != pa_n:
                seed_use_cnt[pb_n] += 1
        top_seed = max(seed_use_cnt, key=lambda k: (seed_use_cnt[k], -k))
        full_fd = (not fast_screen) and n_trials > 48
        if _cpp_sa_fn is not None:
            # C++ SA already swept free_dead_seeds={0,1} x rw={0.15,0.35,0.65,1.0}; only test pinned top_seed when applicable
            pin_opts: list[Optional[frozenset[int]]] = (
                [frozenset([top_seed])] if (full_fd and len(seeds) >= 2) else []
            )
            rw_opts = (0.15, 0.35)
            max_fd = 2
        else:
            pin_opts = (
                [None, frozenset([top_seed])] if (full_fd and len(seeds) >= 2) else [None]
            )
            rw_opts = (0.15, 0.35, 1.0) if full_fd else (0.15, 0.35)
            max_fd = 3 if full_fd else 2

        fd_cands: list[list[int]] = []
        if best_sched is not None:
            fd_cands.append(best_sched)
        for sc_t in reversed(top_scheds[-4:]):
            if sc_t not in fd_cands:
                fd_cands.append(sc_t)
                if len(fd_cands) >= max_fd:
                    break
        for sc_fd in fd_cands[:max_fd]:
            if _past_comp_dl() or len(best_prog) == optimal_len:
                break
            for pin_opt in pin_opts:
                if _past_comp_dl() or len(best_prog) == optimal_len:
                    break
                for rw_try in rw_opts:
                    if _past_comp_dl() or len(best_prog) == optimal_len:
                        break
                    try:
                        p_fd = _allocate_schedule(
                            puzzle, sc_fd, defs, rem_weight=rw_try, free_dead_seeds=True, pinned_seeds=pin_opt,
                        )
                        if len(p_fd) < len(best_prog):
                            best_prog = p_fd
                            best_sched = sc_fd
                    except RuntimeError:
                        pass

    if (
        not fast_screen
        and n_trials >= 48
        and best_prog is not None
        and len(best_prog) > optimal_len + 1
        and best_sched is not None
        and len(needed) >= 12
        and not _past_comp_dl(0.10)
    ):
        cp_tot_bud = min(0.45, max(0.10, (comp_dl - time.monotonic()) * 0.55)) if comp_dl is not None else 0.45
        cp_end_dl = time.monotonic() + cp_tot_bud
        peak_steps = _find_disjoint_spill_peaks(
            defs, best_sched, puzzle.registers, len(seeds), min_sep=18, max_peaks=3,
        ) or [None]  # type: ignore[list-item]
        for pk_step in peak_steps:
            if len(best_prog) <= optimal_len or _past_comp_dl(0.05):
                break
            rem_cp = cp_end_dl - time.monotonic()
            if rem_cp < 0.06:
                break
            cp_sched = _cpsat_spill_window_schedule(
                needed, defs, best_sched, puzzle.registers, len(seeds),
                win_len=24, time_limit_s=min(0.22, rem_cp), cpsat_workers=eff_nt,
                target_peak=pk_step,
            )
            if cp_sched is not None:
                try_schedule(cp_sched)
                if len(best_prog) > optimal_len and seeds and not _past_comp_dl():
                    for pin_opt in ([None, frozenset([top_seed])] if (top_seed is not None and len(seeds) >= 2) else [None]):
                        try:
                            p_cp = _allocate_schedule(
                                puzzle, cp_sched, defs, rem_weight=0.15, free_dead_seeds=True, pinned_seeds=pin_opt,
                            )
                            if len(p_cp) < len(best_prog):
                                best_prog = p_cp
                                best_sched = cp_sched
                        except RuntimeError:
                            pass

    if best_prog is None:
        best_prog = _emergency_compile(puzzle, defs, height)
    if len(_COMPILE_CACHE) >= _COMPILE_CACHE_MAX:
        _COMPILE_CACHE.pop(next(iter(_COMPILE_CACHE)))
    _eff_cache_tr = (min(n_trials, 16) if (comp_dl is not None and time.monotonic() >= comp_dl and n_trials > 16) else n_trials)
    _prev_c = _COMPILE_CACHE.get(_cache_key)
    if _prev_c is None or len(best_prog) < len(_prev_c[1]) or (len(best_prog) == len(_prev_c[1]) and _eff_cache_tr > _prev_c[0]):
        _COMPILE_CACHE[_cache_key] = (_eff_cache_tr, list(best_prog))
    elif _prev_c is not None and len(best_prog) > len(_prev_c[1]):
        return list(_prev_c[1])
    return best_prog


def _overwrite_kahn_schedule(
    needed: set[int],
    defs: dict[int, tuple[str, int, int]],
    metric: dict[int, int],
    *,
    prefer_leaf_first: bool = True,
) -> list[int]:
    """
    Topological Kahn schedule modeling Read-Before-Write in-place overwrites
    (`dst == src1` or `dst == src2` on operand's last use -> delta_R <= 0) and
    immediate freeing of zero-consumer leaf target registers.
    """
    nodes = sorted(needed)
    n = len(nodes)
    if n == 0:
        return []
    idx_of = {v: i for i, v in enumerate(nodes)}
    pa = [-1] * n
    pb = [-1] * n
    deps_rem = [0] * n
    init_out = [0] * n
    children: list[list[int]] = [[] for _ in range(n)]
    m_arr = [metric.get(v, 0) for v in nodes]

    for i, v in enumerate(nodes):
        _, a, b = defs[v]
        ia = idx_of.get(a, -1)
        ib = idx_of.get(b, -1)
        d = 0
        if ia >= 0:
            pa[i] = ia
            d += 1
            children[ia].append(i)
            init_out[ia] += 1
        if ib >= 0 and ib != ia:
            pb[i] = ib
            d += 1
            children[ib].append(i)
            init_out[ib] += 1
        deps_rem[i] = d

    out_rem = list(init_out)
    ready = [i for i in range(n) if deps_rem[i] == 0]
    order: list[int] = []
    while ready:
        best_pos = 0
        best_key = None
        for ri, u in enumerate(ready):
            ia = pa[u]
            ib = pb[u]
            freed = (1 if ia >= 0 and out_rem[ia] == 1 else 0) + (
                1 if ib >= 0 and ib != ia and out_rem[ib] == 1 else 0
            )
            keeps = 1 if init_out[u] > 0 else 0
            delta_r = keeps - freed
            in_place = 0 if freed >= 1 else 1
            leaf_first = (0 if keeps == 0 else 1) if prefer_leaf_first else 0
            k_u = (leaf_first, in_place, delta_r, init_out[u], m_arr[u], nodes[u])
            if best_key is None or k_u < best_key:
                best_key = k_u
                best_pos = ri
        u = ready.pop(best_pos)
        order.append(nodes[u])
        ia = pa[u]
        ib = pb[u]
        if ia >= 0:
            out_rem[ia] -= 1
        if ib >= 0:
            out_rem[ib] -= 1
        for ch in children[u]:
            deps_rem[ch] -= 1
            if deps_rem[ch] == 0:
                ready.append(ch)
    return order if len(order) == n else []


def register_aware_pebble_schedule(
    puzzle: Puzzle,
    defs: dict[int, tuple[str, int, int]],
    best_prog: Optional[list[Instruction]] = None,
    *,
    time_budget_s: float = 1.5,
    n_threads: int = 1,
) -> Optional[list[Instruction]]:
    """
    Closer 3 Exact 48-Pebble Scheduler (triggered strictly when `spills > 0`):
      Runs overwrite-aware Sethi-Ullman / min-cut ordering + 1.5s CP-SAT spill-window
      rescheduling + C++17 exact-allocator SA and dead-seed sweep.
    """
    t0 = time.monotonic()
    seeds = set(puzzle.seeds)
    targets = sorted(set(puzzle.targets) - seeds)
    needed = _extract_needed_subgraph(puzzle, defs)
    if not needed:
        return []
    optimal_len = len(needed)
    if best_prog is not None and len(best_prog) <= optimal_len:
        return best_prog

    cur_best = list(best_prog) if best_prog is not None else compile_dag(
        puzzle, defs, n_trials=48, max_time_s=min(0.6, time_budget_s * 0.4), n_threads=n_threads,
    )
    if len(cur_best) <= optimal_len:
        return cur_best

    height = _compute_heights(needed, seeds, defs)
    ershov = _compute_ershov(needed, seeds, defs)
    eff_nt = max(1, min(16, int(n_threads)))
    dl = t0 + max(0.3, float(time_budget_s))

    cand_scheds: list[list[int]] = []
    seen_s: set[tuple[int, ...]] = set()

    def _add_sc(sc: list[int]) -> None:
        if len(sc) == optimal_len:
            tk = tuple(sc)
            if tk not in seen_s:
                seen_s.add(tk)
                cand_scheds.append(sc)

    for m_ev in (ershov, height):
        for pf in (True, False):
            _add_sc(_overwrite_kahn_schedule(needed, defs, m_ev, prefer_leaf_first=pf))
        for ord_fn in (
            _mincut_target_order(targets, seeds, defs, height),
            _community_target_order(targets, seeds, defs, height, n_regs=puzzle.registers, heavy_hub_weight=3),
            _hub_cluster_target_order(targets, seeds, defs, ershov),
        ):
            _add_sc(_schedule_dfs(ord_fn, seeds, defs, m_ev, lighter_first_on_tie=False))
            _add_sc(_schedule_dfs(ord_fn, seeds, defs, m_ev, lighter_first_on_tie=True))
    if time.monotonic() < dl:
        for pf in (True, False):
            for b_sc in _schedule_min_live_beam(needed, defs, height, ershov, seeds, puzzle.registers, beam_w=24, pressure_first=pf)[:4]:
                _add_sc(b_sc)

    # Sort initial schedules by lowest register peak/overflow before running exact allocator
    scored_sc: list[tuple[tuple[int, int, int], list[int]]] = []
    for sc in cand_scheds:
        ov_s, ov_st, pk_v, _, _, _ = _compute_live_curve(defs, sc, puzzle.registers, len(seeds))
        scored_sc.append(((ov_s, ov_st, pk_v), sc))
    scored_sc.sort(key=lambda it: it[0])

    top_sched: Optional[list[int]] = scored_sc[0][1] if scored_sc else None
    pin_opts: list[Optional[frozenset[int]]] = [None]
    if seeds:
        seed_cnt: dict[int, int] = {s: 0 for s in seeds}
        for vn in needed:
            _, a, b = defs[vn]
            if a in seed_cnt:
                seed_cnt[a] += 1
            if b in seed_cnt and b != a:
                seed_cnt[b] += 1
        top_s = max(seed_cnt, key=lambda s: (seed_cnt[s], -s))
        if len(seeds) >= 2:
            pin_opts.append(frozenset([top_s]))

    for _, sc in scored_sc[:10]:
        if time.monotonic() >= dl or len(cur_best) <= optimal_len:
            break
        for fd in (True, False):
            if fd and not seeds:
                continue
            for po in (pin_opts if fd else (None,)):
                for rw in (0.15, 0.35, 1.0):
                    try:
                        p_a = _allocate_schedule(puzzle, sc, defs, rem_weight=rw, free_dead_seeds=fd, pinned_seeds=po)
                        if len(p_a) < len(cur_best):
                            cur_best = p_a
                            top_sched = sc
                    except RuntimeError:
                        pass

    if len(cur_best) > optimal_len and puzzle.registers <= 64 and len(seeds) <= 64 and (dl - time.monotonic()) >= 0.25:
        try:
            from src.sa_engine import get_sa_clib, sa_optimize_topo_schedule
            if get_sa_clib() is not None and scored_sc:
                sa_in = [it[1] for it in scored_sc[:8]]
                p_sa = sa_optimize_topo_schedule(
                    puzzle, defs, needed, sa_in,
                    time_budget=min(0.65, max(0.15, (dl - time.monotonic()) * 0.50)),
                    max_iters=6000, n_threads=eff_nt,
                )
                if p_sa is not None and len(p_sa) < len(cur_best):
                    cur_best = p_sa
        except Exception:
            pass

    if len(cur_best) > optimal_len and top_sched is not None and (dl - time.monotonic()) >= 0.18:
        peaks = _find_disjoint_spill_peaks(defs, top_sched, puzzle.registers, len(seeds), min_sep=14, max_peaks=4) or [None]
        for pk_s in peaks:
            if len(cur_best) <= optimal_len or time.monotonic() >= dl - 0.05:
                break
            cp_sc = _cpsat_spill_window_schedule(
                needed, defs, top_sched, puzzle.registers, len(seeds),
                win_len=28, time_limit_s=min(0.35, dl - time.monotonic()), cpsat_workers=eff_nt,
                target_peak=pk_s,
            )
            if cp_sc is not None:
                for fd in (True, False):
                    if fd and not seeds:
                        continue
                    try:
                        p_cp = _allocate_schedule(puzzle, cp_sc, defs, rem_weight=0.15, free_dead_seeds=fd)
                        if len(p_cp) < len(cur_best):
                            cur_best = p_cp
                            top_sched = cp_sc
                    except RuntimeError:
                        pass

    return cur_best
