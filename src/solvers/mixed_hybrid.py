"""
src/solvers/mixed_hybrid.py
3-Phase Peeling Hybrid Specialist (`MIX-HYB`) for `mixed` (and partial-structure
`shared` / `multiplicative`) puzzles.

Architecture:
  Phase 1 (CPU Algebraic & Montgomery Smooth-Shift Peel):
    - Stage 0 `SEED-DIV-PEEL` (`S_{<=3}(seeds)` up to `10^6`, exact + shifted divisors).
    - Bilinear trunk clique peel (`_recover_bilinear_trunks` + `solve_shared_bilinear_trunks`).
    - Rational-trunk, recursive pre-add folding & cross-target bridge peel (`MUL-RT v2`).
    - C++17 Montgomery-REDC Brent-Rho smooth & small-shift peel (`<= 26b` `U`-chunks).
    - Partitions targets into low-marginal-cost `T_peeled` vs unstructured `T_hard`.
  Phase 2 (Basis-Absorbed Dual-T4 `GPU_RB_SMITM` / `MID-40B-PEEL` strictly on `T_hard`):
    - Seeds `|deps(B)| <= 40` with highest-reuse peeled hubs & basis constants (`<= 14` nodes).
    - Concentrates 100% of GPU `DivMod`, L2-HT / `Blocked-Bloom64` capacity onto `T_hard`.
  Phase 3 (Global Unified Hypergraph Consolidation):
    - Top-K OR-Tools CP-SAT cover across `T_peeled U T_hard`, DAG compilation,
      `recombine_variants`, Depth-4 cone LNS (`mitm2_lns_optimize`), and Slack-SA.
"""
from __future__ import annotations

import time
from collections import Counter, defaultdict
from typing import Optional

from src.utils import Instruction, Puzzle, apply_op, diag_warn, iround_div
from src.verifier import verify_program
from src.dag_compiler import compile_dag
from src.postpass import postprocess, remove_dead_ops


def _mine_shifted_ratio_bridges(
    targets: list[int],
    seeds_set: set[int],
    vl: int,
    de,
    mc,
    add_edge_fn,
    *,
    deadline: Optional[float] = None,
) -> None:
    """
    Detect clean shifted multiplicative cross-target bridges:
      t_b = k * (t_a + da) + db
    where multiplier `k <= 4096` and offsets `da, db` build cleanly from seeds/U/MitM2.
    """
    ts = sorted(set(targets) - seeds_set)[:56]
    for i, ta in enumerate(ts):
        if deadline is not None and time.monotonic() >= deadline:
            break
        if ta < 16:
            continue
        for tb in ts[i + 1 :]:
            if deadline is not None and time.monotonic() >= deadline:
                break
            if tb <= ta or tb > vl:
                continue
            k0 = (tb + (ta >> 1)) // ta
            if k0 < 2 or k0 > 4096:
                continue
            diff = tb - k0 * ta
            if abs(diff) <= (1 << 25):
                q_a = iround_div(diff, k0)
                rem_b = diff - k0 * q_a
                if q_a != 0 and abs(rem_b) <= 64:
                    step1_v = ta + q_a
                    if 0 < step1_v <= vl and k0 * step1_v <= vl:
                        ok_k = _solve_small_via_de_or_mc(k0, de, mc, seeds_set, vl, add_edge_fn, 5)
                        ok_qa = _solve_small_via_de_or_mc(abs(q_a), de, mc, seeds_set, vl, add_edge_fn, 4)
                        if ok_k and ok_qa:
                            pr = k0 * step1_v
                            ok_rem = (rem_b == 0 and pr == tb) or _solve_small_via_de_or_mc(
                                abs(rem_b), de, mc, seeds_set, vl, add_edge_fn, 3,
                            )
                            if ok_rem:
                                op1 = "+" if q_a > 0 else "-"
                                add_edge_fn(op1, ta, abs(q_a), step1_v, w=4)
                                add_edge_fn("*", k0, step1_v, pr, w=4)
                                if rem_b != 0:
                                    add_edge_fn("+" if rem_b > 0 else "-", pr, abs(rem_b), tb, w=4)


def _solve_small_via_de_or_mc(
    val: int,
    de,
    mc,
    seeds_set: set[int],
    vl: int,
    add_edge_fn,
    max_mc_steps: int = 5,
) -> bool:
    if val in seeds_set:
        return True
    if de is not None and de.has(val):
        stk = [val]
        vis: set[int] = set(seeds_set)
        buf: list[tuple[str, int, int, int]] = []
        for _ in range(72):
            if not stk:
                for op, a, b, rv in buf:
                    add_edge_fn(op, a, b, rv, w=2)
                return True
            u = stk.pop()
            if u in vis:
                continue
            sp = de.get_dict_def(u)
            if sp is None or apply_op(sp[0], sp[1], sp[2], vl) != u:
                break
            vis.add(u)
            buf.append((sp[0], sp[1], sp[2], u))
            if sp[1] not in vis:
                stk.append(sp[1])
            if sp[2] not in vis and sp[2] != sp[1]:
                stk.append(sp[2])
    if mc is not None:
        st = mc.solve_target(val, max_steps=max_mc_steps, allow_anchor=False)
        if st:
            for e in st:
                add_edge_fn(*e, w=3)
            return True
    return False


def solve_mixed_peeling_hybrid(
    puzzle: Puzzle,
    *,
    ram_gb: str | float = "auto",
    sa_threads: int = 1,
    time_budget_s: float = 42.0,
    audit: Optional[object] = None,
    seed_prog: Optional[list[Instruction]] = None,
    extra_recipes: Optional[list[tuple[str, int, int, int]]] = None,
    use_gpu: Optional[bool] = None,
    gpu_time_budget_s: Optional[float] = None,
    out_diag: Optional[dict] = None,
) -> Optional[list[Instruction]]:
    """
    Execute the 3-Phase Peeling Hybrid (`MIX-HYB`) pipeline on `puzzle`.
    Reuses Stage 0 `SEED-DIV-PEEL`, `SHD-BT`, `MUL-RT v2` (recursive folding + `U` 1-hop),
    and Montgomery `<= 26b` `U`-chunk smooth-shift peeling before handing only `T_hard` to
    basis-absorbed Dual-T4 `GPU_RB_SMITM` / `MID-40B-PEEL`.
    """
    from src.solvers.fast_engine import DictEngine
    from src.solvers.algebraic_peel import (
        _emit_def_closure,
        build_seed_constant_bank,
        compute_peeled_partition,
        extract_compact_fixed_basis,
        peel_smooth_and_shifted_targets,
        recursive_preadd_fold,
        strip_seed_divisors_peel,
        synthesize_vals_with_u,
    )
    from src.solvers.dag_synthesizer import (
        _discover_latent_roots,
        _precompute_smooth_bpe,
        _discover_joint_trunks_and_anchors,
        _collect_target_pair_bridges,
        _solve_u_mode,
    )
    from src.solvers.shared_bilinear import _recover_bilinear_trunks, solve_shared_bilinear_trunks
    from src.solvers import binary_shared
    from src.mitm2_engine import (
        Mitm2Context,
        rb_smitm_solve_puzzle,
        mitm2_lns_optimize,
        has_gpu_mitm,
    )
    from src.recombiner import _solve_recombine_cpsat, prune_edges_ancestor_safe, recombine_variants
    from src.sa_engine import extract_program_defs

    t0 = time.monotonic()
    vl = int(puzzle.value_limit)
    seeds_set = {s for s in puzzle.seeds if 0 < s <= vl}
    targets = sorted(set(puzzle.targets) - seeds_set)
    if not targets:
        return []
    if vl < 40 or len(targets) < 3:
        return None

    eff_thr = max(1, int(sa_threads))
    gpu_active = bool(has_gpu_mitm()) if use_gpu is None else bool(use_gpu and has_gpu_mitm())
    total_bud = max(4.0, float(time_budget_s))

    pool_edges: list[tuple[str, int, int, int]] = []
    edge_freq: Counter[tuple[str, int, int, int]] = Counter()
    var_progs: list[list[Instruction]] = []
    if seed_prog is not None and verify_program(puzzle, seed_prog).valid:
        var_progs.append(seed_prog)
        sd = extract_program_defs(puzzle, seed_prog)
        if sd:
            for rv, (op, a, b) in sd.items():
                if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
                    ed = (op, a, b, rv)
                    pool_edges.append(ed)
                    edge_freq[ed] += 2

    def _add_edge(op: str, a: int, b: int, rv: int, w: int = 1) -> None:
        if rv in seeds_set or rv <= 0 or rv > vl:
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

    # =========================================================================
    # PHASE 1: Stage 0 (`SEED-DIV-PEEL`) -> `SHD-BT` -> `MUL-RT v2` -> `<=26b` Smooth Peel
    # =========================================================================
    p1_bud = min(7.0, total_bud * 0.28) if gpu_active else min(3.2, total_bud * 0.58)
    c_cost, c_defs, _ = build_seed_constant_bank(seeds_set, vl)

    de = DictEngine(puzzle, ram_gb=ram_gb, max_nodes=450_000, per_bucket=10_000)
    peeled_defs: dict[int, tuple[str, int, int]] = {}
    peeled_certain: set[int] = set()
    hard_targets: list[int] = list(targets)
    smooth_peeled_n = 0
    bl_targets: set[int] = set()
    bl_hubs: list[int] = []
    joint_hubs: list[int] = []
    latent_roots: list[int] = []

    try:
        de.set_allow_univ(de.univ_ctx is not None)
        virt_qs, _, used_divs = strip_seed_divisors_peel(
            targets, seeds_set, vl, c_cost, c_defs, _add_edge, de=de,
        )
        for dv in used_divs:
            _emit_def_closure(dv, c_defs, seeds_set, vl, _add_edge, w=4)
        for cv, cc in c_cost.items():
            if cc <= 2 and cv <= 128:
                _emit_def_closure(cv, c_defs, seeds_set, vl, _add_edge, w=2)
        virt_top = sorted(virt_qs, key=lambda q: (q.bit_length(), q))[:24]
        ext_targets = sorted(set(targets) | set(virt_top))

        # Recover bilinear trunks ONLY against original `targets` (prevents 60b quotient false positives!)
        bl_xs, bl_qmap, bl_matches = _recover_bilinear_trunks(
            targets, seeds_set, vl, max_k=5, max_m=12_000_000, min_cov=5,
        )
        tight_bl = sum(1 for t in targets if t in bl_matches and abs(bl_matches[t][2]) <= 100_000)
        if len(bl_xs) >= 2 and len(bl_matches) >= max(5, len(targets) // 5) and tight_bl >= 4:
            bl_targets = {t for t in bl_matches.keys() if t in set(targets)}
            bl_hubs = list(bl_xs) + sorted(bl_qmap.values())
            for (ii, jj), qv in bl_qmap.items():
                if qv == bl_xs[ii] * bl_xs[jj] and qv <= vl:
                    _add_edge("*", bl_xs[ii], bl_xs[jj], qv, w=6)
        else:
            bl_xs, bl_qmap, bl_matches = [], {}, {}
            bl_targets = set()
            bl_hubs = []

        if len(bl_matches) >= max(10, len(targets) // 2):
            sb_diag: dict = {}
            try:
                sb_p = solve_shared_bilinear_trunks(
                    puzzle,
                    ram_gb=ram_gb,
                    sa_threads=eff_thr,
                    time_budget_s=max(1.2, min(2.4, p1_bud * 0.42)),
                    audit=audit,
                    extra_recipes=pool_edges[:3000],
                    out_diag=sb_diag,
                )
                if sb_p is not None and verify_program(puzzle, sb_p).valid:
                    var_progs.append(sb_p)
                    d_sb = extract_program_defs(puzzle, sb_p)
                    if d_sb:
                        for rv, (op, a, b) in d_sb.items():
                            _add_edge(op, a, b, rv, w=4)
                for op, a, b, rv in sb_diag.get("pathway_edges") or ():
                    _add_edge(op, a, b, rv, w=3)
            except Exception as e_sb:
                diag_warn("mix_hyb_bilinear", f"{puzzle.id}", e_sb)

        p1_dl = t0 + min(p1_bud * 0.42, total_bud * 0.22)
        latent_roots = _discover_latent_roots(ext_targets, vl)
        if audit is not None and getattr(audit, "latent_hubs", None):
            seen_lr = set(latent_roots)
            for lh in getattr(audit, "latent_hubs", ()):
                if lh not in seen_lr and 16 <= lh <= vl // 2:
                    seen_lr.add(lh)
                    latent_roots.append(lh)

        s_map = _precompute_smooth_bpe(ext_targets, de, deadline=min(p1_dl, time.monotonic() + 0.35))
        joint_hubs, trunk_recs, trunk_ops = _discover_joint_trunks_and_anchors(
            ext_targets, de, latent_roots, deadline=min(p1_dl, time.monotonic() + 0.40),
        )
        crec: dict[int, list[dict[int, tuple[str, int, int]]]] = defaultdict(list)
        for jt, rl in trunk_recs.items():
            crec[jt].extend(rl)
            for rd in rl[:4]:
                for rv, (op, a, b) in rd.items():
                    _add_edge(op, a, b, rv, w=3)
        if time.monotonic() < p1_dl:
            _collect_target_pair_bridges(
                ext_targets, seeds_set, de, {}, crec, max_pairs=64, deadline=p1_dl, max_synth_calls=40,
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

        with Mitm2Context(small_basis, vl, max_nodes=320_000) as mc_p1:
            t_mc0 = time.monotonic()
            bl_mr = {
                mv for (_, mv, _) in bl_matches.values() if 2 <= mv <= (1 << 30)
            } | {
                abs(rv_off) for (_, _, rv_off) in bl_matches.values() if 1 <= abs(rv_off) <= (1 << 24)
            }
            for bv in list(bl_xs) + sorted(bl_mr):
                if bv <= (1 << 28):
                    st_bx = mc_p1.solve_target(bv, max_steps=6, allow_anchor=False)
                    if st_bx:
                        for e in st_bx:
                            _add_edge(*e, w=6)
            _mine_shifted_ratio_bridges(
                ext_targets, seeds_set, vl, de, mc_p1, _add_edge, deadline=min(t_mc0 + 0.45, t0 + p1_bud * 0.52),
            )

            # Synthesize extracted 22-36b trunk roots, bilinear trunks/multipliers & Stage-0 quotients via U
            for bv in bl_mr:
                _emit_def_closure(bv, c_defs, seeds_set, vl, _add_edge, w=4)
            mid_roots = sorted(
                set(bl_hubs)
                | bl_mr
                | set(latent_roots + joint_hubs + virt_top)
                | {v for v in ext_targets if v <= (1 << 36)}
            )[:80]
            prio_mid = list(dict.fromkeys(list(bl_xs) + sorted(bl_mr) + mid_roots))
            synthesize_vals_with_u(
                prio_mid, de, mc_p1, small_basis, seeds_set, vl, _add_edge, defs_cache=c_defs,
                deadline=min(t_mc0 + 0.90, t0 + p1_bud * 0.72), mc_steps=6, max_mc_calls=28,
            )

            # Complete rank-1 bilinear edges when len(bl_matches) >= 3
            if len(bl_matches) >= 3:
                for (ii, jj), qv in bl_qmap.items():
                    if qv == bl_xs[ii] * bl_xs[jj] and qv <= vl:
                        _add_edge("*", bl_xs[ii], bl_xs[jj], qv, w=5)
                for tv, (pair, mv, rv_off) in bl_matches.items():
                    recursive_preadd_fold(
                        bl_qmap[pair], mv, rv_off, tv, vl, c_cost, c_defs, _add_edge, de=de, mc=mc_p1,
                    )

            # Smooth & tiny-shift peel (`t +- s` -> <=26b U-chunks + balanced halves + prime-power trees)
            sm_bud = max(0.85, min(1.25, (t0 + p1_bud) - time.monotonic()))
            sm_set = peel_smooth_and_shifted_targets(
                targets + [q for q in virt_top if q > (1 << 24)][:20],
                de, mc_p1, c_cost, c_defs, small_basis, seeds_set, vl, _add_edge,
                time_budget_s=sm_bud,
            )
            smooth_peeled_n = sum(1 for t in targets if t in sm_set)

        peeled_defs, peeled_certain, hard_targets, _ = compute_peeled_partition(
            targets, seeds_set, pool_edges, bl_targets, vl,
            time_budget_s=min(0.75, max(0.45, total_bud * 0.12)),
            threads=eff_thr,
            strict_100k_rule=False,
            edge_freq=edge_freq,
        )
        # Retain peeled definitions at high edge priority so Phase 3 consolidation never drops peeled subtrees
        if peeled_defs:
            for rv, (op, a, b) in peeled_defs.items():
                _add_edge(op, a, b, rv, w=5)
        if peeled_defs and all(t in peeled_defs or t in seeds_set for t in targets):
            try:
                p1_prog = remove_dead_ops(
                    puzzle, compile_dag(puzzle, peeled_defs, n_trials=96, n_threads=eff_thr)
                )
                if p1_prog and verify_program(puzzle, p1_prog).valid:
                    var_progs.append(p1_prog)
            except Exception:
                pass
    finally:
        de.close()

    # =========================================================================
    # PHASE 2: Basis-Absorbed Dual-T4 `GPU_RB_SMITM` / `MID-40B-PEEL` on `T_hard`
    # =========================================================================
    best_prog: Optional[list[Instruction]] = min(var_progs, key=len) if var_progs else None
    rb_diag: dict = {}
    rem_after_p1 = total_bud - (time.monotonic() - t0)

    if gpu_active and hard_targets and rem_after_p1 >= 5.0:
        gpu_bud = (
            float(gpu_time_budget_s)
            if gpu_time_budget_s is not None
            else max(6.0, min(rem_after_p1 * 0.72, total_bud * 0.68))
        )
        compact_fixed, forced_roots = extract_compact_fixed_basis(
            peeled_defs,
            peeled_certain,
            bl_hubs + joint_hubs + [d for d in sorted(c_cost.keys(), key=lambda x: (c_cost[x], x))[:10]],
            seeds_set,
            vl,
            max_nodes=14,
        )
        extra_b = (
            list(dict.fromkeys(bl_hubs[:8] + joint_hubs[:6] + latent_roots[:6]))
            + sorted(v for v, c in c_cost.items() if c <= 2 and 2 <= v <= 128)[:8]
        )
        # MID-40B-PEEL: automatically enable L2-HT exact lookup when hard targets <= 45b
        mid40_mode = max(hard_targets) <= (1 << 45)
        try:
            rb_smitm_solve_puzzle(
                puzzle,
                seed_prog=best_prog,
                extra_basis=extra_b,
                extra_recipes=pool_edges[:3500],
                target_subset=hard_targets,
                fixed_defs=compact_fixed or None,
                forced_roots=forced_roots or None,
                skip_compile=True,
                exact_l2_ht=True if mid40_mode else None,
                max_basis_deps=40,
                max_s2=262_144,
                max_s3=44_000_000,
                sa_threads=eff_thr,
                time_budget_s=gpu_bud,
                multi_gpu=True,
                compile_trials=128,
                out_diag=rb_diag,
            )
            for op, a, b, rv in rb_diag.get("pathway_edges") or ():
                _add_edge(op, a, b, rv, w=5)
        except Exception as e_rb:
            diag_warn("mix_hyb_gpu", f"{puzzle.id} GPU phase failed", e_rb)
    elif hard_targets and (rem_after_p1 >= 0.45 or best_prog is None):
        de_cpu = DictEngine(puzzle, ram_gb=ram_gb, max_nodes=450_000, per_bucket=10_000)
        try:
            de_cpu.set_allow_univ(de_cpu.univ_ctx is not None)
            u_prog = _solve_u_mode(
                puzzle, de_cpu, allow_u=(de_cpu.univ_ctx is not None), compact_u=True,
                targets=targets, seeds_set=seeds_set, latent_roots=latent_roots + bl_hubs[:6],
                bidir_hubs=de_cpu.discover_bidir_hubs(hard_targets, K=10),
                shared_muls=[], steiner_bridges=[], puzzle_aff=0.75,
                sa_threads=eff_thr, skip_internal_gpu=True,
                t_deadline=time.monotonic() + max(0.35, min(1.4, rem_after_p1 * 0.38)),
            )
            if u_prog is not None and verify_program(puzzle, u_prog).valid:
                var_progs.append(u_prog)
                d_u = extract_program_defs(puzzle, u_prog)
                if d_u:
                    for rv, (op, a, b) in d_u.items():
                        _add_edge(op, a, b, rv, w=2)
        finally:
            de_cpu.close()

    try:
        bin_fb = binary_shared.solve(puzzle)
        if bin_fb is not None and verify_program(puzzle, bin_fb).valid:
            var_progs.append(bin_fb)
            if best_prog is None or len(bin_fb) < len(best_prog):
                best_prog = bin_fb
    except Exception:
        pass

    # =========================================================================
    # PHASE 3: Unified Global CP-SAT -> `recombine_variants` -> Depth-4 LNS -> SA
    # =========================================================================
    t_set = set(targets)
    best_prog = min(var_progs, key=len) if var_progs else best_prog
    base_d_mh = extract_program_defs(puzzle, best_prog) if (best_prog and len(best_prog) <= len(targets) * 14) else None
    prio_mh = t_set | set(bl_hubs) | set(joint_hubs) | set(latent_roots)
    dedup_edges = prune_edges_ancestor_safe(
        targets,
        seeds_set,
        pool_edges,
        edge_freq=edge_freq,
        priority_vals=prio_mh,
        base_defs=base_d_mh,
        max_edges=1600,
        vl=vl,
    )

    cur_best_len = len(best_prog) if best_prog is not None else 10**9
    rem_cp = total_bud - (time.monotonic() - t0)
    cp_defs = None
    if dedup_edges and (best_prog is None or rem_cp >= 0.35):
        cp_defs = _solve_recombine_cpsat(
            targets,
            seeds_set,
            dedup_edges,
            cur_best_len,
            base_defs=base_d_mh,
            num_workers=eff_thr,
            time_limit=max(0.35, min(1.0, rem_cp)),
            max_cand_edges=1600,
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
        except Exception as exc_c:
            diag_warn("mix_hyb_compile", f"{puzzle.id} CP-SAT compile failed", exc_c)

    rem_rec = total_bud - (time.monotonic() - t0)
    if var_progs and rem_rec >= 0.45:
        try:
            p_rec = recombine_variants(
                puzzle,
                sorted(var_progs, key=len)[:6],
                extra_recipes=dedup_edges[:2000],
                cpsat_workers=eff_thr,
                time_limit=min(0.95, rem_rec * 0.45),
                compile_trials=112,
            )
            if p_rec and verify_program(puzzle, p_rec).valid and (best_prog is None or len(p_rec) < len(best_prog)):
                best_prog = p_rec
        except Exception:
            pass

    rem_lns = total_bud - (time.monotonic() - t0)
    if best_prog is not None and rem_lns >= 0.35:
        try:
            p_lns = mitm2_lns_optimize(
                puzzle, best_prog, max_nodes=450_000, max_hubs=12, time_budget=min(0.75, rem_lns * 0.55),
            )
            if p_lns and verify_program(puzzle, p_lns).valid and len(p_lns) < len(best_prog):
                best_prog = p_lns
        except Exception:
            pass

    rem_sa = total_bud - (time.monotonic() - t0)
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
            "targets_total": len(targets),
            "bilinear_n": len(bl_targets),
            "smooth_peeled_n": smooth_peeled_n,
            "peeled_certain_n": len(peeled_certain),
            "hard_n": len(hard_targets),
            "gpu_used": bool(gpu_active and hard_targets and rb_diag),
            "gpu_hits_hard": rb_diag.get("targets_hit_total", 0),
            "edges_pooled": len(dedup_edges),
            "pathway_edges": dedup_edges,
            "best_len": len(best_prog) if best_prog is not None else -1,
            "dt_s": time.monotonic() - t0,
        })
    return best_prog
