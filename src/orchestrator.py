"""
src/orchestrator.py
Main driver: runs the solver portfolio per puzzle, picks the best program,
applies post-processing, and writes the final submission CSV.

Usage (CLI):
    python -m src.orchestrator \
        --puzzles  data/puzzles.csv \
        --out      submissions/sub_v1.csv \
        --cores    8 \
        --sa-time  2.0

Usage (programmatic):
    from src.orchestrator import run
    total_instructions = run("data/puzzles.csv", "submissions/sub_v1.csv")
"""
from __future__ import annotations
import csv
import json
import math
import os
import subprocess
import sys
import argparse
import multiprocessing
import time
from collections import Counter
from typing import Optional
from src.utils import (
    Puzzle,
    Instruction,
    apply_op,
    load_puzzles,
    program_from_json,
    write_submission,
    diag_warn,
    diag_info,
    record_stage_time,
    check_environment,
    set_debug_mode,
    set_strict_deps,
    get_diag_report,
    reset_diag,
)
from src.verifier import verify_program, quick_verify
from src.classifier import classify, PuzzleClass
from src.mitm2_engine import (
    mitm2_solve_puzzle,
    mitm2_gpu_assist,
    mitm2_lns_optimize,
    gpu_discover_puzzle_edges,
    gpu_native_solve_puzzle,
    has_gpu_mitm,
    has_gpu_rpc_overlap,
    is_gpu_pair_idle,
    set_gpu_multi_active,
    set_gpu_worker_slot,
    set_gpu_rpc_client,
    clear_gpu_rpc_client,
    set_gpu_allow_cupy_init,
    warm_up_cuda_kernels,
    init_persistent_gpu_lattice,
    release_persistent_gpu_lattice,
    probe_persistent_gpu1_lattice,
    start_gpu_servers,
    stop_gpu_servers,
    detect_cuda_devices_safely,
    merge_gpu_peak_stats,
    snapshot_gpu_peak_stats,
    get_cuda_last_error,
    format_gpu_telemetry_line,
    get_gpu_telemetry,
    get_mitm2_clib,
)
from src.solvers.fast_engine import (
    get_live_univ_ctx,
    prepare_shared_univ_arena,
    populate_shared_univ_arena,
    init_universal_dict,
    release_universal_dict,
    get_ram_telemetry,
    get_ram_profile,
    solve_value_beam,
    detect_host_ram_gb,
    get_clib,
)
from src.ml_structural_gbm import (
    audit_puzzle_latent_structure,
    summarize_dataset_audit,
    analyze_resource_utilization,
    format_resource_utilization_summary,
    compute_adaptive_time_multiplier,
    estimate_puzzle_work_weight,
)


# ---------------------------------------------------------------------------
# Path auto-detectors for Kaggle / Local environments
# ---------------------------------------------------------------------------

def find_puzzles_path(preferred: Optional[str] = None) -> str:
    """Find puzzles.csv across common Kaggle and local paths."""
    if preferred and os.path.exists(preferred):
        return os.path.abspath(preferred)

    candidates = [
        "data/puzzles.csv",
        "/kaggle/input/santa-2026/puzzles.csv",
        "/kaggle/input/santa-2026-the-elf-calculator/puzzles.csv",
        "/content/puzzles.csv",
        "/content/data/puzzles.csv",
        "/content/Santa/data/puzzles.csv",
        "puzzles.csv",
    ]
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)

    # Walk /kaggle/input if present
    if os.path.exists("/kaggle/input"):
        for root, dirs, files in os.walk("/kaggle/input"):
            if "puzzles.csv" in files:
                return os.path.abspath(os.path.join(root, "puzzles.csv"))

    # Walk current directory
    for root, dirs, files in os.walk("."):
        if "puzzles.csv" in files and ".git" not in root:
            return os.path.abspath(os.path.join(root, "puzzles.csv"))

    raise FileNotFoundError(
        "Could not find puzzles.csv! Please verify that the competition data is added under Input."
    )


def find_out_path(preferred: Optional[str] = None) -> str:
    """Determine output submission path."""
    if preferred:
        return preferred
    if os.path.exists("/kaggle/working"):
        return "/kaggle/working/submission.csv"
    if os.path.exists("submissions"):
        return "submissions/submission.csv"
    if os.path.exists("/content"):
        return "/content/submission.csv"
    return "submission.csv"


# ---------------------------------------------------------------------------
# Per-puzzle solver dispatcher
# ---------------------------------------------------------------------------

def _attribute_program(
    puzzle: Puzzle, program: list[Instruction], dict_vals: Optional[set[int]] = None
) -> dict[str, int]:
    """Classify each instruction in a valid program into structural attribution buckets."""
    seeds = set(puzzle.seeds)
    targets = set(puzzle.targets) - seeds
    regs: list[Optional[tuple[str, int]]] = [None] * puzzle.registers
    for i, s in enumerate(puzzle.seeds):
        regs[i] = ("SEED", s)

    nodes: list[list] = []
    seen_vals: set[int] = set()
    hits_seen: set[int] = set(seeds)

    for inst in program:
        pa = regs[inst.src1]
        pb = regs[inst.src2]
        va = pa[1] if (pa is not None and pa[0] == "SEED") else (nodes[pa[1]][0] if pa is not None else 0)
        vb = pb[1] if (pb is not None and pb[0] == "SEED") else (nodes[pb[1]][0] if pb is not None else 0)
        val = apply_op(inst.op, va, vb, puzzle.value_limit) or 0
        is_tgt = (val in targets) and (val not in hits_seen)
        if is_tgt:
            hits_seen.add(val)
        is_one = (inst.op == "/" and va == vb and val == 1)
        nid = len(nodes)
        nodes.append([val, pa, pb, is_tgt, 0, is_one])
        seen_vals.add(val)
        regs[inst.dst] = ("STEP", nid)

    for node in nodes:
        for par in (node[1], node[2]):
            if par is not None and par[0] == "STEP":
                nodes[par[1]][4] += 1

    counts = {
        "make_one": 0,
        "target_leaf": 0,
        "shared_hub": 0,
        "dict_anc": 0,
        "glue": 0,
        "remat": max(0, len(nodes) - len(seen_vals)),
        "ops": len(nodes),
        "tgts": len(targets),
    }
    dvals = dict_vals or set()
    for val, _, _, is_tgt, out_deg, is_one in nodes:
        if is_one:
            counts["make_one"] += 1
        elif is_tgt and out_deg == 0:
            counts["target_leaf"] += 1
        elif out_deg >= 2:
            counts["shared_hub"] += 1
        elif val in dvals:
            counts["dict_anc"] += 1
        else:
            counts["glue"] += 1
    return counts


_ACTIVE_WORKERS_VAL = None
_TIME_BUDGET_MULT_VAL = None
_TOTAL_CPUS_CAP: int = 1


def _effective_worker_threads(base_threads: int) -> int:
    """Dynamically allocate idle host CPU threads to heavy workers/tail stragglers."""
    bt = max(1, int(base_threads))
    if _ACTIVE_WORKERS_VAL is not None and _TOTAL_CPUS_CAP > 1:
        try:
            cur_active = max(1, int(_ACTIVE_WORKERS_VAL.value))
            return max(bt, min(4, _TOTAL_CPUS_CAP // cur_active))
        except Exception:
            pass
    return bt


def _effective_gpu_multi() -> bool:
    """Return True when <= 1 active worker runs OR both persistent GPUs are idle."""
    if _ACTIVE_WORKERS_VAL is None:
        return True
    try:
        if int(_ACTIVE_WORKERS_VAL.value) <= 1:
            return True
    except Exception:
        return False
    return is_gpu_pair_idle()


def _effective_budget_mult() -> float:
    """Return shared dynamic Kaggle wall-clock budget multiplier (defaults to 1.0)."""
    if _TIME_BUDGET_MULT_VAL is None:
        return 1.0
    try:
        val = float(_TIME_BUDGET_MULT_VAL.value)
        return max(0.50, min(1.75, val)) if math.isfinite(val) else 1.0
    except Exception:
        return 1.0


def _solve_puzzle_with_telemetry(
    puzzle: Puzzle,
    *,
    sa_time: float = 0.0,
    n_starts: int = 2,
    ram_gb: str | float = "auto",
    archived_prog: Optional[list[Instruction]] = None,
    verbose: bool = False,
    sa_threads: int = 1,
    require_gpu: bool = False,
) -> tuple[list[Instruction], dict]:
    """Run solver portfolio and return `(best_program, telemetry_info)`."""
    from src.solvers import fallback, tiny_bfs, meet_in_middle, delta_cluster, factor_smooth
    from src.solvers import binary_shared, dag_synthesizer
    from src.postpass import postprocess

    label = classify(puzzle)
    candidates: list[tuple[str, list[Instruction]]] = []
    warnings: list[str] = []
    dag_diag: dict = {}

    b_mult = _effective_budget_mult()
    if sa_time > 0.0 and puzzle.targets and len(puzzle.targets) >= 16:
        max_tb = max((t.bit_length() for t in puzzle.targets), default=0)
        if max_tb >= 42:
            sa_time = max(sa_time, min(2.2, sa_time * 1.75))
    if b_mult != 1.0 and sa_time > 0.0:
        sa_time = max(0.15, min(2.4, sa_time * b_mult))

    from src.solvers.fast_engine import get_ram_profile
    prof_w = get_ram_profile(ram_gb)
    mitm_nodes_w = int(prof_w.get("mitm2_max_nodes", 1_000_000 if prof_w["eff_gb"] >= 15.0 else 500_000))
    mitm_lns_w = int(prof_w.get("mitm2_lns_nodes", 700_000 if prof_w["eff_gb"] >= 15.0 else 400_000))

    if archived_prog is not None and verify_program(puzzle, archived_prog).valid:
        candidates.append(("archive_seed", archived_prog))

    # --- Enforce Dual-T4 / GPU availability immediately when require_gpu=True ---
    use_gpu = bool(has_gpu_mitm())
    if require_gpu and not use_gpu:
        raise RuntimeError(get_cuda_last_error() or "CuPy CUDA GPU is required under require_gpu=True")
    if use_gpu:
        set_gpu_multi_active(_effective_gpu_multi())
    gpu_seed_edges: list[tuple[str, int, int, int]] = []

    # --- Fallback (CPU baseline only when CPU paths are enabled) ---
    if not require_gpu:
        fb_prog = fallback.solve(puzzle)
        r = verify_program(puzzle, fb_prog)
        if r.valid:
            candidates.append(("fallback", fb_prog))

    audit = audit_puzzle_latent_structure(puzzle)
    policy = audit.policy
    audit_label = f"{label.name}|{audit.family.upper()}"

    # --- Tiny exact solver ---
    if puzzle.value_limit < (40 if require_gpu else 200) or label == PuzzleClass.TINY or not puzzle.targets:
        try:
            prog = tiny_bfs.solve(puzzle) if puzzle.targets else []
            if verify_program(puzzle, prog).valid:
                candidates.append(("tiny_bfs", prog))
        except Exception as e:
            if require_gpu:
                raise
            warnings.append(f"tiny_bfs failed on {puzzle.id}: {e!r}")

    stage_times: dict[str, float] = {}
    _diag_snap0 = dict(get_diag_report().get("stage_times", {}))
    gn_diag: dict = {}

    if audit.latent_edges:
        gpu_seed_edges.extend(audit.latent_edges)

    # --- Stage 1: Dual-T4 GPU Fast Upstream Pathway + Backward-Cone Discovery ---
    lat_by_target_s1: Optional[dict[int, list]] = None
    if use_gpu and policy.run_gpu_native and gpu_discover_puzzle_edges is not None and puzzle.value_limit >= (1 << 16) and len(puzzle.targets) >= 2:
        t_st_g0 = time.perf_counter()
        try:
            lat_edges_s1: set[tuple[str, int, int, int]] = set()
            lat_bt_s1: dict[int, list] = {}
            probe_persistent_gpu1_lattice(
                puzzle.targets, puzzle.seeds, puzzle.value_limit,
                out_edges=lat_edges_s1, out_by_target=lat_bt_s1,
            )
            lat_by_target_s1 = lat_bt_s1
            up_edges: list[tuple[str, int, int, int]] = []
            if not policy.run_dag_synth:
                up_w = min(40_000_000, policy.gpu_wave0_cap) if require_gpu else min(int(prof_w.get("gpu_mitm2_pool", 40_000_000)), policy.gpu_wave0_cap)
                up_edges = gpu_discover_puzzle_edges(
                    puzzle, [], max_s2=up_w, extra_basis=audit.latent_hubs or None,
                )
            comb_s1 = sorted(lat_edges_s1) + list(up_edges or ())
            if comb_s1:
                gpu_seed_edges = list(dict.fromkeys(gpu_seed_edges + comb_s1))
        except Exception as e_g0:
            warnings.append(f"gpu_pre failed on {puzzle.id}: {e_g0!r}")
            diag_warn("orch_gpu_pre", f"{puzzle.id}", e_g0)
        stage_times["gpu_pre"] = time.perf_counter() - t_st_g0

    # --- Stage 2: Unified Algebraic + Factor/BPE + Cluster Range-Tree DAG Synthesizer ---
    # Overlapped with asynchronous Dual-T4 GPU discovery when dedicated RPC server processes exist.
    async_gpu_ex = None
    async_gpu_fut = None
    if (
        use_gpu
        and policy.run_gpu_native
        and policy.run_dag_synth
        and gpu_discover_puzzle_edges is not None
        and puzzle.value_limit >= (1 << 16)
        and len(puzzle.targets) >= 2
    ):
        try:
            if has_gpu_rpc_overlap():
                from concurrent.futures import ThreadPoolExecutor as _GpuOvExec
                ov_s2 = max(160_000_000, min(240_000_000, int(prof_w.get("gpu_mitm2_pool", 240_000_000))))
                async_gpu_ex = _GpuOvExec(max_workers=1)
                async_gpu_fut = async_gpu_ex.submit(
                    gpu_discover_puzzle_edges,
                    puzzle,
                    [],
                    max_s2=ov_s2,
                    extra_basis=audit.latent_hubs or None,
                )
        except Exception as e_ov_s:
            diag_warn("orch_gpu_ov_start", f"{puzzle.id}", e_ov_s)
            if async_gpu_ex is not None:
                async_gpu_ex.shutdown(wait=False)
                async_gpu_ex = None
                async_gpu_fut = None

    try:
        if policy.run_dag_synth and puzzle.value_limit >= 40:
            t_st = time.perf_counter()
            try:
                prog = dag_synthesizer.solve(
                    puzzle,
                    ram_gb=ram_gb,
                    _diag_out=dag_diag,
                    gpu_pre_edges=gpu_seed_edges or None,
                    sa_threads=_effective_worker_threads(sa_threads),
                    skip_internal_gpu=bool(use_gpu),
                    max_time_s=(
                        max(2.0, policy.dag_time_budget_s * (1.35 if len(puzzle.targets) >= 16 else 1.15) * b_mult)
                        if require_gpu else None
                    ),
                )
                r = verify_program(puzzle, prog)
                if r.valid:
                    candidates.append(("dag_synthesizer+gpu" if gpu_seed_edges else "dag_synthesizer", prog))
                else:
                    warnings.append(f"dag_synthesizer invalid on {puzzle.id}: {r.error}")
            except Exception as e:
                warnings.append(f"dag_synthesizer failed on {puzzle.id}: {e!r}")
                diag_warn("orch_dag_synth", f"{puzzle.id} dag_synthesizer failed", e)
            stage_times["dag_synth"] = time.perf_counter() - t_st
    finally:
        if async_gpu_fut is not None:
            try:
                ov_edges = async_gpu_fut.result()
                if ov_edges:
                    gpu_seed_edges = list(dict.fromkeys(gpu_seed_edges + list(ov_edges)))
            except Exception as e_ov_f:
                diag_warn("orch_gpu_ov_join", f"{puzzle.id}", e_ov_f)
        if async_gpu_ex is not None:
            async_gpu_ex.shutdown(wait=True)

    # --- Stage 2b: Value Beam + Small-Range Exact Solvers ---
    ran_dag_ok = any("dag_synthesizer" in name for name, _ in candidates)
    if (
        policy.use_value_beam
        and 40 <= puzzle.value_limit
        and puzzle.targets
        and max(puzzle.targets) <= (1 << 34)
        and len(puzzle.targets) <= (16 if ran_dag_ok else 20)
    ):
        try:
            from src.solvers.fast_engine import solve_value_beam, get_live_univ_ctx
            vb_lim = min(puzzle.value_limit, max(25_000_000, max(puzzle.targets) * 4))
            vb_puzzle = (
                puzzle
                if vb_lim == puzzle.value_limit
                else Puzzle(puzzle.id, puzzle.seeds, puzzle.targets, vb_lim, registers=puzzle.registers)
            )
            univ_opts = (True, False) if get_live_univ_ctx() is not None else (False,)
            vb_w = 384 if (max(puzzle.targets) <= 25_000_000 and len(puzzle.targets) <= 12) else 224
            for u_opt in univ_opts:
                vb_prog = solve_value_beam(vb_puzzle, beam_w=vb_w, max_steps=72, use_univ=u_opt)
                if vb_prog is not None and verify_program(puzzle, vb_prog).valid:
                    candidates.append(("solve_value_beam", vb_prog))
        except Exception as e:
            warnings.append(f"solve_value_beam failed on {puzzle.id}: {e!r}")

    if puzzle.targets and max(puzzle.targets) < 10**7 and label != PuzzleClass.TINY:
        try:
            s_name = "factor_smooth" if label == PuzzleClass.SMOOTH else ("delta_cluster" if label == PuzzleClass.CLUSTERED else "meet_in_middle")
            prog = (
                factor_smooth.solve(puzzle)
                if label == PuzzleClass.SMOOTH
                else (delta_cluster.solve(puzzle) if label == PuzzleClass.CLUSTERED else meet_in_middle.solve(puzzle))
            )
            if prog is not None and verify_program(puzzle, prog).valid:
                candidates.append((s_name, prog))
        except Exception as e_sm:
            warnings.append(f"small-range solver failed on {puzzle.id}: {e_sm!r}")
            diag_warn("orch_small_solver", f"{puzzle.id}", e_sm)

    if not require_gpu:
        if len(candidates) <= 1:
            try:
                prog = binary_shared.solve(puzzle)
                r = verify_program(puzzle, prog)
                if r.valid:
                    candidates.append(("binary_shared", prog))
            except Exception as e:
                warnings.append(f"binary_shared failed on {puzzle.id}: {e!r}")

        if puzzle.targets and max(puzzle.targets) < 10**7 and label != PuzzleClass.TINY:
            for seed in range(n_starts):
                try:
                    prog = meet_in_middle.solve(puzzle, random_seed=seed)
                    if verify_program(puzzle, prog).valid:
                        candidates.append(("meet_in_middle", prog))
                except Exception as e_mim:
                    diag_warn("orch_mim", f"{puzzle.id} seed={seed}", e_mim)

        best_so_far_len = min((len(p) for _, p in candidates), default=(1 << 30))
        if (
            mitm2_solve_puzzle is not None
            and puzzle.value_limit >= 40
            and puzzle.targets
            and len(puzzle.targets) <= 36
            and max(puzzle.targets) <= (1 << 44)
            and (
                not ran_dag_ok
                or (best_so_far_len / max(1, len(puzzle.targets))) >= 6.8
            )
        ):
            t_st = time.perf_counter()
            try:
                m_prog = mitm2_solve_puzzle(
                    puzzle,
                    max_nodes=mitm_nodes_w,
                    max_steps_per_target=9,
                    allow_anchor_fallback=(not ran_dag_ok),
                )
                if m_prog is not None and verify_program(puzzle, m_prog).valid:
                    candidates.append(("mitm2", m_prog))
            except Exception as e:
                warnings.append(f"mitm2 failed on {puzzle.id}: {e!r}")
                diag_warn("orch_mitm2", f"{puzzle.id}", e)
            stage_times["mitm2_cpu"] = time.perf_counter() - t_st

    alt_pool = list(dag_diag.get("alt_progs") or [])
    alt_defs_pool = [d for d in (dag_diag.get("alt_defs") or []) if d]
    all_var_progs = [p for _, p in candidates if len(p) >= 8] + [p for p in alt_pool if len(p) >= 8]

    # --- Stage 3: Joint Saddle Equilibrium via Egglog + CP-SAT Recombination ---
    combined_gpu_edges: list[tuple[str, int, int, int]] = list(dict.fromkeys(gpu_seed_edges))
    if (all_var_progs or alt_defs_pool or combined_gpu_edges) and len(puzzle.targets) >= 3:
        t_st = time.perf_counter()
        try:
            from src.recombiner import recombine_variants
            rec_budget = (2.8 if (len(alt_defs_pool) >= 3 or len(puzzle.targets) >= 12) else 2.0) * b_mult
            rec_prog = recombine_variants(
                puzzle,
                all_var_progs,
                extra_defs=alt_defs_pool or None,
                extra_recipes=combined_gpu_edges or None,
                cpsat_workers=_effective_worker_threads(sa_threads),
                time_limit=rec_budget,
                compile_trials=96,
            )
            if rec_prog is not None and verify_program(puzzle, rec_prog).valid:
                candidates.append(("recombiner+gpu" if combined_gpu_edges else "recombiner", rec_prog))
        except Exception as e:
            warnings.append(f"recombiner failed on {puzzle.id}: {e!r}")
            diag_warn("orch_recombiner", f"{puzzle.id}", e)
        stage_times["recombiner"] = time.perf_counter() - t_st

    # --- Stage 4: Dual-T4 Dynamic Saddle Minimal-Spanning Pruning (`F_keep -> T_worst`) ---
    if use_gpu and gpu_native_solve_puzzle is not None and policy.run_gpu_native and puzzle.value_limit >= 40 and puzzle.targets:
        t_st_gn = time.perf_counter()
        try:
            # Refresh multi-GPU collaboration flag dynamically so idle T4 pairs or tail workers collaborate
            set_gpu_multi_active(_effective_gpu_multi())
            seed_c = min((p for _, p in candidates), key=len) if candidates else None
            eff_threads = max(1, _effective_worker_threads(sa_threads))
            eff_gpu_bud = max(2.5, policy.gpu_time_budget_s * 0.85 * b_mult)
            eff_wmax_cap = (
                max(policy.gpu_wave_max_cap, int(prof_w.get("gpu_mitm2_pool", policy.gpu_wave_max_cap)))
                if puzzle.value_limit >= (1 << 39)
                else policy.gpu_wave_max_cap
            )
            gn_prog = gpu_native_solve_puzzle(
                puzzle,
                seed_prog=seed_c,
                max_s2=max(eff_wmax_cap, int(prof_w.get("gpu_mitm2_pool", 160_000_000))),
                compile_trials=96,
                max_no_improve_waves=2,
                extra_basis=audit.latent_hubs or None,
                extra_recipes=combined_gpu_edges or None,
                wave0_cap=policy.gpu_wave0_cap,
                wave_max_cap=eff_wmax_cap,
                time_budget_s=eff_gpu_bud,
                max_saddle_cuts=policy.max_saddle_cuts,
                cpsat_workers=eff_threads,
                sa_time=max(0.35, min(1.0, sa_time)),
                sa_threads=eff_threads,
                multi_gpu=None,
                require_nvrtc=require_gpu,
                run_host_sync=(seed_c is None),
                extra_seed_progs=all_var_progs[:5] or None,
                pre_probed_by_target=lat_by_target_s1,
                out_diag=gn_diag,
            )
            r_gn = verify_program(puzzle, gn_prog)
            if r_gn.valid:
                gn_tag = "gpu_native+saddle" if gn_diag.get("saddle_commits", 0) > 0 else "gpu_native"
                if seed_c is None or len(gn_prog) < len(seed_c):
                    candidates.append((gn_tag, gn_prog))
                else:
                    # Preserve gpu_native candidate without hiding true winning stage unless equal under require_gpu
                    candidates.append((gn_tag, gn_prog))
            elif require_gpu:
                raise RuntimeError(f"gpu_native_solve_puzzle failed verification on {puzzle.id}: {r_gn.error}")
        except Exception as e_gn:
            diag_warn("orch_gpu_native", f"{puzzle.id}", e_gn)
            if require_gpu:
                raise
            warnings.append(f"gpu_native failed on {puzzle.id}: {e_gn!r}")
        stage_times["gpu_native"] = time.perf_counter() - t_st_gn

    # --- Stage 4b: Post-GPU Cross-Stage Joint Aggregation (CPU Diverse Variants + GPU Pathways) ---
    gn_edges = list(gn_diag.get("pathway_edges") or ())
    combined_post_edges = list(dict.fromkeys(combined_gpu_edges + gn_edges))
    post_var_progs = [p for _, p in candidates if len(p) >= 3] + [p for p in alt_pool if len(p) >= 3]
    has_new_gn_prog = any("gpu_native" in nm for nm, _ in candidates) and (
        gn_diag.get("saddle_commits", 0) > 0
        or (candidates and len(candidates[-1][1]) < min((len(p) for nm, p in candidates[:-1]), default=10**9))
    )
    if len(puzzle.targets) >= 3 and post_var_progs and (gn_edges or has_new_gn_prog or (len(alt_defs_pool) >= 2 and "recombiner" not in stage_times)):
        t_st_4b = time.perf_counter()
        try:
            from src.recombiner import recombine_variants
            best_pre4b = min((len(p) for _, p in candidates), default=10**9)
            rec_4b_b = (1.8 if len(puzzle.targets) >= 12 else 1.2) * b_mult
            rec_4b = recombine_variants(
                puzzle,
                post_var_progs,
                extra_defs=alt_defs_pool or None,
                extra_recipes=combined_post_edges or None,
                cpsat_workers=_effective_worker_threads(sa_threads),
                time_limit=rec_4b_b,
                compile_trials=96,
            )
            if rec_4b is not None and len(rec_4b) <= best_pre4b and verify_program(puzzle, rec_4b).valid:
                candidates.append(("recombiner+gpu_joint", rec_4b))
        except Exception as e_4b:
            warnings.append(f"recombiner_joint failed on {puzzle.id}: {e_4b!r}")
            diag_warn("orch_recombiner_joint", f"{puzzle.id}", e_4b)
        stage_times["recombiner_joint"] = time.perf_counter() - t_st_4b

    if not candidates:
        raise RuntimeError(f"All solvers failed for puzzle {puzzle.id}")

    # Deduplicate distinct shortest verified topologies; refine tied alternates cleanly so
    # an equal-length spill/hub variant can still unlock SetWalk compression before finalizing.
    best_len_all = min(len(p) for _, p in candidates)
    tied = [(name, p) for name, p in candidates if len(p) == best_len_all]
    gpu_tied = [pair for pair in tied if "gpu_native" in pair[0] or "recombiner+gpu" in pair[0]]
    winner, best = gpu_tied[0] if (require_gpu and gpu_tied) else tied[0]

    uniq_tied: list[tuple[str, list[Instruction]]] = [(winner, best)]
    seen_tied_sigs = {tuple((ins.op, ins.src1, ins.src2, ins.dst) for ins in best)}
    for name_t, prog_t in tied:
        sig_t = tuple((ins.op, ins.src1, ins.src2, ins.dst) for ins in prog_t)
        if sig_t not in seen_tied_sigs:
            seen_tied_sigs.add(sig_t)
            uniq_tied.append((name_t, prog_t))
            if len(uniq_tied) >= 2:
                break

    # --- Full-DAG C++17 SetWalk / OpenMP Parallel TriWalk Compression ---
    sw_cands = [
        (nm_u, pr_u) for nm_u, pr_u in uniq_tied
        if len(pr_u) >= 12 and puzzle.value_limit >= 40
    ]
    if sw_cands:
        t_st = time.perf_counter()
        try:
            from src.setwalk_engine import setwalk_optimize_program
            sw_budget_tot = min(2.6, (0.8 + 0.7 * max(0.0, sa_time)) * b_mult)
            per_sw_b = sw_budget_tot / float(len(sw_cands))
            for nm_u, pr_u in sw_cands:
                use_b = min(per_sw_b, 0.85) if ("gpu_native" in nm_u and nm_u == winner) else per_sw_b
                sw_prog = setwalk_optimize_program(
                    puzzle,
                    pr_u,
                    time_budget=use_b,
                    enable_pass3=(len(pr_u) <= 460),
                    compile_trials=96,
                    n_threads=_effective_worker_threads(sa_threads),
                )
                if verify_program(puzzle, sw_prog).valid and len(sw_prog) < len(best):
                    best = sw_prog
                    winner = f"{nm_u}+setwalk"
        except Exception as e:
            warnings.append(f"setwalk failed on {puzzle.id}: {e!r}")
            diag_warn("orch_setwalk", f"{puzzle.id}", e)
        stage_times["setwalk"] = time.perf_counter() - t_st

    # --- Deep Hub-Cluster MITM2 LNS (bounded CPU fallback polish) ---
    if not require_gpu and sa_time >= 0.35 and len(best) >= 70 and puzzle.value_limit >= 40:
        t_st = time.perf_counter()
        try:
            lns_prog = mitm2_lns_optimize(
                puzzle, best, max_nodes=mitm_lns_w, max_hubs=10, time_budget=min(1.6, max(0.50, sa_time * 0.95))
            )
            if verify_program(puzzle, lns_prog).valid and len(lns_prog) < len(best):
                best = lns_prog
                winner = f"{winner}+mitm2lns"
        except Exception as e_mlns:
            warnings.append(f"mitm2_lns failed on {puzzle.id}: {e_mlns!r}")
            diag_warn("orch_mitm2_lns", f"{puzzle.id}", e_mlns)
        stage_times["mitm2_lns"] = time.perf_counter() - t_st

    # --- Post-processing (DCE + Peephole + C++17 Bit-Parallel Knockout + Slack-SA) ---
    t_st = time.perf_counter()
    try:
        improved = postprocess(puzzle, best, run_annealing=(sa_time > 0),
                               annealing_budget=sa_time, sa_threads=_effective_worker_threads(sa_threads))
        ok, count, err = quick_verify(puzzle, improved)
        if ok and len(improved) < len(best):
            best = improved
            winner = f"{winner}+sa"
    except Exception as e:
        warnings.append(f"postprocess failed on {puzzle.id}: {e!r}")
        diag_warn("orch_postprocess", f"{puzzle.id}", e)
    stage_times["postprocess"] = time.perf_counter() - t_st

    for sk, sv in stage_times.items():
        record_stage_time(sk, sv)

    # Fold internal sub-stage timings (e.g. egglog) into returned stage_times for multi-worker aggregation
    _diag_snap1 = get_diag_report().get("stage_times", {})
    for ik, iv in _diag_snap1.items():
        if ik not in stage_times:
            d_iv = iv - _diag_snap0.get(ik, 0.0)
            if d_iv > 0.0:
                stage_times[ik] = d_iv

    if verbose:
        for w in warnings:
            print(f"  [warn] {w}", flush=True)
        st_str = " ".join(f"{k}={v:.2f}s" for k, v in stage_times.items() if v >= 0.05)
        print(f"  {puzzle.id} [{audit_label}|{winner}]: {len(best)} instructions ({st_str})", flush=True)

    if use_gpu and set_gpu_multi_active is not None:
        set_gpu_multi_active(False)

    attr = _attribute_program(puzzle, best, dag_diag.get("dict_vals"))
    return best, {
        "winner": winner,
        "warnings": warnings,
        "attr": attr,
        "stage_times": stage_times,
        "family": audit.family,
        "gpu_stats": snapshot_gpu_peak_stats(),
        "saddle_stats": {
            "waves_gt0": int(gn_diag.get("waves_gt0", 0)),
            "saddle_commits": int(gn_diag.get("saddle_commits", 0)),
        },
    }


def solve_puzzle(
    puzzle: Puzzle,
    *,
    sa_time: float = 0.0,
    n_starts: int = 2,
    ram_gb: str | float = "auto",
    verbose: bool = False,
    require_gpu: bool = False,
) -> list[Instruction]:
    """
    Run the full solver portfolio for one puzzle. Returns the best valid program.
    """
    best, _ = _solve_puzzle_with_telemetry(
        puzzle, sa_time=sa_time, n_starts=n_starts, ram_gb=ram_gb, verbose=verbose, require_gpu=require_gpu,
    )
    return best


# ---------------------------------------------------------------------------
# Worker function for multiprocessing
# ---------------------------------------------------------------------------

def _init_fork_worker(
    slot_counter,
    active_counter=None,
    total_cpus: int = 1,
    gpu_req_q=None,
    gpu_reply_map=None,
    n_gpus: int = 1,
    gpu_busy=None,
    time_mult_val=None,
) -> None:
    """Assign deterministic worker slot and attach Dual-T4 GPU RPC client cleanly after fork()."""
    global _ACTIVE_WORKERS_VAL, _TOTAL_CPUS_CAP, _TIME_BUDGET_MULT_VAL
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    _ACTIVE_WORKERS_VAL = active_counter
    _TIME_BUDGET_MULT_VAL = time_mult_val
    _TOTAL_CPUS_CAP = max(1, int(total_cpus))
    try:
        with slot_counter.get_lock():
            slot = int(slot_counter.value)
            slot_counter.value += 1
        if gpu_req_q is not None and gpu_reply_map is not None:
            set_gpu_rpc_client(slot, gpu_req_q, gpu_reply_map[slot], n_gpus, busy_arr=gpu_busy)
        else:
            set_gpu_worker_slot(slot)
    except Exception as exc_slot:
        diag_warn("init_fork_worker", "Failed assigning GPU worker slot", exc_slot)


def _init_univ_worker(
    ram_gb: str | float,
    max_cap: Optional[int],
    n_threads: int,
    active_counter=None,
    total_cpus: int = 1,
    time_mult_val=None,
) -> None:
    """Worker pool initializer on Windows spawn so child workers also have Universal `U`."""
    global _ACTIVE_WORKERS_VAL, _TOTAL_CPUS_CAP, _TIME_BUDGET_MULT_VAL
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    _ACTIVE_WORKERS_VAL = active_counter
    _TIME_BUDGET_MULT_VAL = time_mult_val
    _TOTAL_CPUS_CAP = max(1, int(total_cpus))
    try:
        from src.solvers.fast_engine import init_universal_dict
        init_universal_dict(ram_gb=ram_gb, max_cap=max_cap, n_threads=n_threads)
    except Exception as exc_uw:
        diag_warn("init_univ_worker", "Failed initializing worker Universal U", exc_uw, fatal_in_strict=True)


def _worker(args: tuple) -> tuple[str, list[list], int, dict]:
    """
    Multiprocessing worker. Returns (puzzle_id, program_as_list_of_lists, count, info).
    """
    puzzle, sa_time, n_starts, ram_gb, verbose, archived_prog = args[:6]
    sa_threads = int(args[6]) if len(args) > 6 else 1
    require_gpu = bool(args[7]) if len(args) > 7 else False
    if _ACTIVE_WORKERS_VAL is not None:
        try:
            with _ACTIVE_WORKERS_VAL.get_lock():
                _ACTIVE_WORKERS_VAL.value += 1
        except Exception:
            pass
    try:
        prog, info = _solve_puzzle_with_telemetry(
            puzzle,
            sa_time=sa_time,
            n_starts=n_starts,
            ram_gb=ram_gb,
            archived_prog=archived_prog,
            verbose=verbose,
            sa_threads=sa_threads,
            require_gpu=require_gpu,
        )
        return puzzle.id, [inst.to_list() for inst in prog], len(prog), info
    except Exception as e:
        diag_warn("orch_worker_crash", f"Worker crashed on {puzzle.id}", e, fatal_in_strict=True)
        if require_gpu:
            raise
        from src.solvers import fallback
        prog = fallback.solve(puzzle)
        info = {
            "winner": "fallback",
            "warnings": [f"worker crash on {puzzle.id}: {e!r}"],
            "attr": _attribute_program(puzzle, prog),
        }
        return puzzle.id, [inst.to_list() for inst in prog], len(prog), info
    finally:
        if _ACTIVE_WORKERS_VAL is not None:
            try:
                with _ACTIVE_WORKERS_VAL.get_lock():
                    _ACTIVE_WORKERS_VAL.value = max(0, int(_ACTIVE_WORKERS_VAL.value) - 1)
            except Exception:
                pass


def _load_verified_archive(
    archive_path: Optional[str], puzzle_map: dict[str, Puzzle]
) -> dict[str, list[Instruction]]:
    """Load verified programs from an existing archive CSV (skipping missing/invalid rows)."""
    archived: dict[str, list[Instruction]] = {}
    if not archive_path or not os.path.exists(archive_path):
        return archived
    try:
        with open(archive_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pid = row.get("id", "")
                if pid in puzzle_map:
                    prog = program_from_json(row["program"])
                    if verify_program(puzzle_map[pid], prog).valid:
                        if pid not in archived or len(prog) < len(archived[pid]):
                            archived[pid] = prog
    except Exception:
        pass
    return archived


# ---------------------------------------------------------------------------
# Main run function
# ---------------------------------------------------------------------------

def _check_environment_fork_safe(*, strict: bool, require_gpu: bool, use_subprocess: bool) -> dict:
    """Validate dependencies/CUDA cleanly in a child subprocess so parent stays fork-safe."""
    if not use_subprocess:
        return check_environment(strict=strict, require_gpu=require_gpu)
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0.endswith(".py") and os.path.exists(argv0):
        cmd = [sys.executable, argv0, "--check-env"] + (["--require-gpu"] if require_gpu else [])
    else:
        cmd = [
            sys.executable, "-c",
            f"import json; from src.utils import check_environment; print(json.dumps(check_environment(strict={bool(strict)}, require_gpu={bool(require_gpu)})))",
        ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=45.0)
    if r.returncode != 0:
        raise RuntimeError(f"Environment check subprocess failed: {(r.stderr or r.stdout or '').strip()[:400]}")
    rep = json.loads((r.stdout or "{}").strip().splitlines()[-1] if "{" not in (r.stdout or "") else (r.stdout[r.stdout.find("{"):]))
    if strict and rep.get("missing_required"):
        raise RuntimeError(f"Missing required dependencies: {rep['missing_required']}")
    if require_gpu and not (rep.get("cuda") or {}).get("available"):
        raise RuntimeError(f"CUDA GPU unavailable: {(rep.get('cuda') or {}).get('error') or 'no devices'}")
    return rep


def run(
    puzzles_path: str,
    out_path: str,
    *,
    cores: int = 1,
    sa_time: float = 0.0,
    n_starts: int = 2,
    ram_gb: str | float = "auto",
    archive_path: Optional[str] = None,
    verbose: bool = True,
    require_gpu: bool = False,
) -> int:
    """
    Solve all puzzles and write submission CSV. Returns total instruction count.
    """
    cores = max(1, int(cores))
    multi_fork_gpu = bool(require_gpu and cores > 1 and os.name != "nt")
    if require_gpu:
        if multi_fork_gpu:
            set_gpu_allow_cupy_init(False)
            _check_environment_fork_safe(strict=True, require_gpu=True, use_subprocess=True)
        else:
            check_environment(strict=True, require_gpu=True)

    # Prevent SciPy / OpenBLAS / MKL from spawning oversubscribed threads per worker
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    puzzles = load_puzzles(puzzles_path)
    puzzle_map = {p.id: p for p in puzzles}
    archived = _load_verified_archive(archive_path, puzzle_map)
    total_start = time.monotonic()

    backend_name = "Dual-T4 Saddle-MST + Tree-GBM Hybrid [multi_gpu + DAG/CP-SAT/OpenMP]" if require_gpu else "Python fallback"
    host_total_gb = 0.0
    prof0: dict = {}
    try:
        from src.solvers.fast_engine import get_ram_telemetry, get_ram_profile
        t0_mem = get_ram_telemetry()
        host_total_gb = float(t0_mem.get("total_gb", 0.0))
        prof0 = get_ram_profile(ram_gb)
        if verbose:
            if require_gpu:
                gpu_line = ""
                try:
                    from src.mitm2_engine import format_gpu_telemetry_line
                    gpu_line = format_gpu_telemetry_line()
                except Exception:
                    pass
                print(
                    f"Host RAM pre-init: Used {t0_mem['used_gb']:.2f} / {t0_mem['total_gb']:.2f} GB "
                    f"(Avail {t0_mem['avail_gb']:.2f} GB, Proc RSS {t0_mem['proc_rss_gb']:.2f} GB) | "
                    f"Target profile={prof0['mode']} (U_cap={int(prof0['univ_cap']):,}, "
                    f"GPU_pool={int(prof0.get('gpu_mitm2_pool', 260_000_000)):,}/T4)"
                    + (f" | {gpu_line}" if gpu_line else ""),
                    flush=True,
                )
            else:
                print(
                    f"Host RAM pre-init: Used {t0_mem['used_gb']:.2f} / {t0_mem['total_gb']:.2f} GB "
                    f"(Avail {t0_mem['avail_gb']:.2f} GB) | Target profile={prof0['mode']} "
                    f"(U_cap={int(prof0['univ_cap']):,}, D_local={int(prof0['local_cap']):,}/w, "
                    f"P2={int(prof0['p2_cap']):,}/w, Mitm2={int(prof0.get('mitm2_max_nodes', 500_000)):,}/w)",
                    flush=True,
                )
    except Exception:
        pass

    _univ_bg_res: dict[str, object] = {}
    _univ_bg_logged = False
    _defer_shared_u_build = False
    if not require_gpu:
        # Pre-warm C99 acceleration + Shared Universal `{1}`-Dict U BEFORE fork()
        try:
            from src.solvers.fast_engine import init_universal_dict, get_ram_telemetry
            t_u = time.monotonic()
            info = init_universal_dict(ram_gb=ram_gb)
            dt_u = time.monotonic() - t_u
            if info.get("c99"):
                u_n = int(info.get("univ_size", 0))
                u_gb = float(info.get("univ_gb", 0.0))
                mode = info.get("mode", "auto")
                t1_mem = get_ram_telemetry()
                backend_name = f"C99 __int128 [{mode}, U={u_n:,} nodes, {u_gb:.2f} GB CoW]"
                if verbose:
                    print(
                        f"Universal U ready in {dt_u:.1f}s: {u_n:,} nodes ({u_gb:.2f} GB shared CoW) | "
                        f"Host RAM Used {t1_mem['used_gb']:.2f} / {t1_mem['total_gb']:.2f} GB "
                        f"(Avail {t1_mem['avail_gb']:.2f} GB, Proc RSS {t1_mem['proc_rss_gb']:.2f} GB)",
                        flush=True,
                    )
        except Exception as e:
            if verbose:
                print(f"Warning: C99 universal dict init failed ({e!r}); falling back to Python.", flush=True)
    elif multi_fork_gpu and host_total_gb >= 12.0 and len(puzzles) >= 10:
        # Pre-map MAP_SHARED arena BEFORE fork() with 0 page faults; populate via multi-thread OpenMP cleanly before workers
        try:
            get_clib()
            prof_u_cap = int(prof0.get("univ_cap", 380_000_000)) if prof0 else 380_000_000
            sh_cap = (
                prof_u_cap if host_total_gb >= 22.0
                else (160_000_000 if host_total_gb >= 20.0 else (96_000_000 if (cores >= 4 and (multiprocessing.cpu_count() or 4) <= 4) else 120_000_000))
            )
            sh_rep = prepare_shared_univ_arena(ram_gb=ram_gb, max_cap=sh_cap)
            if sh_rep.get("shared"):
                _defer_shared_u_build = True
                if verbose:
                    print(
                        f"Mapped MAP_SHARED Universal U arena ({int(sh_rep['univ_cap']):,} nodes, "
                        f"{float(sh_rep['univ_gb']):.2f} GB) cleanly prior to fork().",
                        flush=True,
                    )
        except Exception as e_sh:
            if verbose:
                print(f"Warning: MAP_SHARED Universal U setup failed ({e_sh!r}); continuing GPU-only.", flush=True)
    elif host_total_gb >= 12.0 and len(puzzles) >= 10:
        # Single-process / Windows async Universal U build
        try:
            import threading as _threading
            from src.solvers.fast_engine import get_clib, init_universal_dict
            get_clib()
            _u_threads = max(1, (multiprocessing.cpu_count() or 4) // 2)

            def _bg_build_u():
                try:
                    _t_ub = time.monotonic()
                    _info_u = init_universal_dict(ram_gb=ram_gb, n_threads=_u_threads, max_cap=96_000_000)
                    _univ_bg_res["done"] = (_info_u, time.monotonic() - _t_ub)
                except Exception as _e_bg:
                    _univ_bg_res["error"] = repr(_e_bg)

            _threading.Thread(target=_bg_build_u, name="univ-u-bg", daemon=True).start()
            if verbose:
                print(f"Building C99 Universal U (<=96M nodes, {_u_threads} threads) alongside Dual-T4 init...", flush=True)
        except Exception as e_u_bg:
            if verbose:
                print(f"Warning: async Universal U launch failed ({e_u_bg!r}); continuing GPU-only.", flush=True)

    # Pre-compile Dual-T4 NVRTC CUDA kernels serially + Persistent GPU1 Lattice ONLY in single-process mode
    # (In multi_fork_gpu mode, dedicated GPU Server child processes own all CUDA init cleanly!)
    if require_gpu and (not multi_fork_gpu) and warm_up_cuda_kernels is not None:
        t_wk = time.monotonic()
        n_warmed = warm_up_cuda_kernels()
        if verbose:
            print(f"Pre-compiled CUDA NVRTC kernels serially on {n_warmed} GPU(s) in {time.monotonic() - t_wk:.1f}s.", flush=True)
        t_lat = time.monotonic()
        lat_rep = init_persistent_gpu_lattice(max_nodes=64_000_000)
        if verbose and lat_rep.get("ready"):
            print(
                f"Persistent GPU{lat_rep['dev_id']} Reference Lattice ready in {time.monotonic() - t_lat:.1f}s: "
                f"{int(lat_rep['n_dict']):,} nodes.",
                flush=True,
            )
    try:
        from src.sa_engine import get_sa_clib
        get_sa_clib()
    except Exception as e_sa_init:
        diag_warn("orch_prebuild_sa", "Failed to prebuild C++17 sa_engine", e_sa_init, fatal_in_strict=True)
    if not require_gpu:
        try:
            get_mitm2_clib()
        except Exception as e_m2_init:
            diag_warn("orch_prebuild_mitm2", "Failed to prebuild C++17 mitm2_engine", e_m2_init, fatal_in_strict=True)
    try:
        from src.setwalk_engine import get_setwalk_clib
        get_setwalk_clib()
    except Exception as e_sw_init:
        diag_warn("orch_prebuild_setwalk", "Failed to prebuild C++17 setwalk_engine", e_sw_init, fatal_in_strict=True)

    # Tree-GBM Pre-Audit across all puzzles (<2ms/puzzle) & queue independent >=40b first while U finishes
    audits_by_id = {p.id: audit_puzzle_latent_structure(p) for p in puzzles}
    if verbose and len(puzzles) >= 4:
        ds_audit = summarize_dataset_audit(list(audits_by_id.values()))
        print(
            f"Tree-GBM Latent Audit ({ds_audit['total']} puzzles): families={ds_audit['families']} | "
            f"mean_hubs={ds_audit['mean_latent_hubs']} | clustered={ds_audit['puzzles_with_clusters']}",
            flush=True,
        )

    def _work_sort_key(p: Puzzle) -> tuple[int, int, int, int, int, str]:
        non_s = set(p.targets) - set(p.seeds)
        max_tb_p = max((t.bit_length() for t in non_s), default=0)
        n_rem_p = len(non_s)
        q_p = audits_by_id[p.id].policy.queue_priority if audits_by_id[p.id].policy is not None else 2
        return (q_p, -(n_rem_p * max_tb_p), -n_rem_p, -max_tb_p, -p.value_limit.bit_length(), p.id)

    work_puzzles = sorted(puzzles, key=_work_sort_key)

    if verbose:
        arch_note = f" | archive={len(archived)} loaded" if archive_path else ""
        print(f"Loaded {len(puzzles)} puzzles. Solving with {cores} core(s) [{backend_name}]{arch_note}...", flush=True)

    # Build arguments for workers (avoid oversubscribing host CPUs when cores > 1; expand dynamically on tail!)
    host_cpus = multiprocessing.cpu_count() or cores
    sa_threads_w = (
        max(1, host_cpus) if (require_gpu and cores <= 1)
        else min(4, max(1, host_cpus // max(1, min(cores, len(work_puzzles)))))
    )
    worker_args = [
        (p, sa_time, n_starts, ram_gb, verbose and cores == 1, archived.get(p.id), sa_threads_w, require_gpu)
        for p in work_puzzles
    ]

    results: dict[str, list[Instruction]] = {}
    puzzle_weights = {p.id: estimate_puzzle_work_weight(audits_by_id[p.id].policy) for p in puzzles}
    total_work_weight = float(sum(puzzle_weights.values()))
    done_work_weight = 0.0
    running_total = 0
    win_counts: Counter[str] = Counter()
    attr_tot: Counter[str] = Counter()
    saddle_tot: Counter[str] = Counter()
    total_warns = 0
    arch_wins = 0
    _last_log_t = total_start
    _time_mult_holder: list[object] = [None]
    _solve_start_holder: list[float] = [total_start]

    def _record_result(pid: str, prog: list[Instruction], info_d: dict) -> None:
        nonlocal running_total, total_warns, arch_wins, _univ_bg_logged, _last_log_t, done_work_weight
        prev = archived.get(pid)
        if prev is not None and len(prev) < len(prog):
            prog = prev
            arch_wins += 1
            win_counts["archive_kept"] += 1
        else:
            win_counts[info_d.get("winner", "unknown")] += 1
        results[pid] = prog
        done_work_weight += float(puzzle_weights.get(pid, 10.0))
        _init_el = max(0.0, _solve_start_holder[0] - total_start)
        tm_v = _time_mult_holder[0]
        if tm_v is not None and len(puzzles) >= 40:
            try:
                tm_v.value = compute_adaptive_time_multiplier(
                    len(results),
                    len(puzzles),
                    time.monotonic() - total_start,
                    done_weight=done_work_weight,
                    total_weight=total_work_weight,
                    init_elapsed_s=_init_el,
                )
            except Exception:
                pass
        count = len(prog)
        running_total += count

        ss_i = info_d.get("saddle_stats") or {}
        saddle_tot["waves_gt0"] += int(ss_i.get("waves_gt0", 0))
        saddle_tot["saddle_commits"] += int(ss_i.get("saddle_commits", 0))
        if info_d.get("gpu_stats"):
            merge_gpu_peak_stats(info_d["gpu_stats"])

        warns = info_d.get("warnings") or []
        total_warns += len(warns)
        if verbose and cores > 1:
            for w in warns:
                print(f"  [warn] {w}", flush=True)

        attr = info_d.get("attr") or {}
        for k, val in attr.items():
            attr_tot[k] += val
        if cores > 1:
            for sk, sv in (info_d.get("stage_times") or {}).items():
                record_stage_time(sk, sv)

        if not verbose:
            return
        if (not _univ_bg_logged) and ("done" in _univ_bg_res):
            _univ_bg_logged = True
            try:
                _u_inf, _u_dt = _univ_bg_res["done"]  # type: ignore[misc]
                if isinstance(_u_inf, dict) and _u_inf.get("c99"):
                    from src.solvers.fast_engine import get_ram_telemetry
                    _tm_u = get_ram_telemetry()
                    print(
                        f"Async Universal U ready in {_u_dt:.1f}s: {int(_u_inf.get('univ_size', 0)):,} nodes "
                        f"({float(_u_inf.get('univ_gb', 0.0)):.2f} GB) | RAM Used {_tm_u['used_gb']:.2f}/{_tm_u['total_gb']:.2f} GB",
                        flush=True,
                    )
            except Exception:
                pass
        done = len(results)
        now_t = time.monotonic()
        if done <= 3 or done % 10 == 0 or done == len(puzzles) or (now_t - _last_log_t) >= 25.0:
            _last_log_t = now_t
            el = now_t - total_start
            eta_s = ""
            if 0 < done < len(puzzles):
                eta_min = (el / done) * (len(puzzles) - done) / 60.0
                eta_s = f" | ETA {eta_min:.0f}m"
            try:
                write_submission(results, f"{out_path}.ckpt.csv")
            except Exception:
                pass
            mem_s = ""
            tm_ckpt: dict = {}
            try:
                from src.solvers.fast_engine import get_ram_telemetry
                tm_ckpt = get_ram_telemetry()
                mem_s = (
                    f" | RAM Used {tm_ckpt['used_gb']:.2f}/{tm_ckpt['total_gb']:.2f} GB "
                    f"(Avail {tm_ckpt['avail_gb']:.2f} GB, RSS {tm_ckpt['proc_rss_gb']:.2f} GB)"
                )
            except Exception:
                pass
            gpu_s = ""
            gpu_ckpt: Optional[dict] = None
            try:
                gpu_ckpt = get_gpu_telemetry()
                gl = format_gpu_telemetry_line(gpu_ckpt)
                if gl:
                    gpu_s = f" | {gl}"
            except Exception:
                pass
            util_s = ""
            if done % 10 == 0 or done == len(puzzles):
                try:
                    u_rep = analyze_resource_utilization(
                        done=done,
                        total_puzzles=len(puzzles),
                        elapsed_s=el,
                        ram_tm=tm_ckpt,
                        gpu_rep=gpu_ckpt,
                        stage_times=get_diag_report().get("stage_times"),
                        win_counts=dict(win_counts),
                        saddle_stats=dict(saddle_tot),
                        init_elapsed_s=max(0.0, _solve_start_holder[0] - total_start),
                    )
                    util_s = f" | {format_resource_utilization_summary(u_rep)}"
                except Exception:
                    pass
            print(
                f"  {pid}: {count} instructions  [{done}/{len(puzzles)} | sum={running_total:,} | {el:.1f}s{eta_s}{mem_s}{gpu_s}{util_s}]",
                flush=True,
            )
        else:
            print(f"  {pid}: {count} instructions", flush=True)

    gpu_srv_handle = None
    if cores > 1:
        # Force Linux `fork` context for true 1x CoW sharing of Universal `U` & Host Pre-Audit.
        # Under `require_gpu` on Linux, start Dedicated Persistent Dual-T4 GPU Server Processes BEFORE fork()!
        try:
            if os.name != "nt":
                mp_ctx = multiprocessing.get_context("fork")
                gpu_slot_counter = mp_ctx.Value("i", 0)
                active_w_counter = mp_ctx.Value("i", 0)
                time_mult_val = mp_ctx.Value("d", 1.0)
                _time_mult_holder[0] = time_mult_val
                if multi_fork_gpu:
                    n_cuda = max(1, detect_cuda_devices_safely())
                    gpu_srv_handle = start_gpu_servers(
                        mp_ctx, num_workers=cores, n_gpus=n_cuda, lat_max_nodes=32_000_000,
                    )
                    if verbose:
                        for rep_g in gpu_srv_handle.get("init_reports", []):
                            did = rep_g.get("dev_id", 0)
                            lat_r = rep_g.get("lat") or {}
                            if lat_r.get("ready"):
                                print(
                                    f"GPU{did} Server ready ({rep_g.get('dt', 0.0):.1f}s): "
                                    f"Persistent Lattice {int(lat_r.get('n_dict', 0)):,} nodes pinned.",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"GPU{did} Server ready ({rep_g.get('dt', 0.0):.1f}s): kernels compiled.",
                                    flush=True,
                                )
                if _defer_shared_u_build:
                    _u_threads_bg = min(8, max(2, host_cpus))
                    if verbose:
                        print(f"Populating MAP_SHARED Universal U ({_u_threads_bg} threads) cleanly before worker pool...", flush=True)
                    try:
                        _t_ub = time.monotonic()
                        _info_u = populate_shared_univ_arena(n_threads=_u_threads_bg)
                        _u_dt = time.monotonic() - _t_ub
                        if verbose and isinstance(_info_u, dict) and _info_u.get("c99"):
                            _tm_u = get_ram_telemetry()
                            print(
                                f"MAP_SHARED Universal U ready in {_u_dt:.1f}s: {int(_info_u.get('univ_size', 0)):,} nodes "
                                f"({float(_info_u.get('univ_gb', 0.0)):.2f} GB) | RAM Used {_tm_u['used_gb']:.2f}/{_tm_u['total_gb']:.2f} GB",
                                flush=True,
                            )
                    except Exception as _e_sh:
                        if verbose:
                            print(f"Warning: MAP_SHARED Universal U populate failed ({_e_sh!r}); continuing.", flush=True)
                pool_cm = mp_ctx.Pool(
                    processes=cores,
                    initializer=_init_fork_worker,
                    initargs=(
                        gpu_slot_counter, active_w_counter, host_cpus,
                        gpu_srv_handle["req_qs"] if gpu_srv_handle else None,
                        gpu_srv_handle["reply_map"] if gpu_srv_handle else None,
                        gpu_srv_handle["n_gpus"] if gpu_srv_handle else 1,
                        gpu_srv_handle["busy_arr"] if gpu_srv_handle else None,
                        time_mult_val,
                    ),
                )
            else:
                from src.solvers.fast_engine import release_universal_dict, detect_host_ram_gb
                release_universal_dict()
                _, avail_win = detect_host_ram_gb()
                win_cap = (
                    8_000_000 if avail_win >= 4.5 else (
                        4_000_000 if avail_win >= 1.2 else (2_000_000 if avail_win >= 0.4 else 0)
                    )
                )
                mp_ctx = multiprocessing.get_context()
                active_w_counter = mp_ctx.Value("i", 0)
                time_mult_val = mp_ctx.Value("d", 1.0)
                _time_mult_holder[0] = time_mult_val
                if win_cap > 0:
                    pool_cm = mp_ctx.Pool(
                        processes=cores,
                        initializer=_init_univ_worker,
                        initargs=(ram_gb, win_cap, 1, active_w_counter, host_cpus, time_mult_val),
                    )
                else:
                    pool_cm = mp_ctx.Pool(processes=cores)
            _solve_start_holder[0] = time.monotonic()
            with pool_cm as pool:
                for pid, prog_lists, _, info_d in pool.imap_unordered(_worker, worker_args, chunksize=1):
                    _record_result(pid, [Instruction(*row) for row in prog_lists], info_d)
        except Exception as e:
            if gpu_srv_handle is not None:
                stop_gpu_servers(gpu_srv_handle)
                gpu_srv_handle = None
            clear_gpu_rpc_client()
            if os.name != "nt" and require_gpu:
                set_gpu_allow_cupy_init(True)
            if verbose:
                print(f"Worker pool encountered {e}; executing remaining on main process...", flush=True)
            for puzzle in work_puzzles:
                if puzzle.id not in results:
                    pid, prog_lists, _, info_d = _worker((puzzle, sa_time, n_starts, ram_gb, verbose, archived.get(puzzle.id), sa_threads_w, require_gpu))
                    _record_result(pid, [Instruction(*row) for row in prog_lists], info_d)
        finally:
            if gpu_srv_handle is not None:
                stop_gpu_servers(gpu_srv_handle)
            if os.name != "nt" and require_gpu:
                set_gpu_allow_cupy_init(True)
    else:
        _solve_start_holder[0] = time.monotonic()
        for puzzle in work_puzzles:
            pid, prog_lists, _, info_d = _worker((puzzle, sa_time, n_starts, ram_gb, verbose, archived.get(puzzle.id), sa_threads_w, require_gpu))
            _record_result(pid, [Instruction(*row) for row in prog_lists], info_d)

    # Write submission (and clean up partial checkpoint + update monotonic archive if enabled)
    write_submission(results, out_path)
    ckpt_p = f"{out_path}.ckpt.csv"
    if os.path.exists(ckpt_p):
        try:
            os.remove(ckpt_p)
        except OSError:
            pass
    if archive_path:
        merged = dict(archived)
        for pid, prog in results.items():
            if pid not in merged or len(prog) < len(merged[pid]):
                merged[pid] = prog
        os.makedirs(os.path.dirname(os.path.abspath(archive_path)), exist_ok=True)
        write_submission(merged, archive_path)

    total = sum(len(v) for v in results.values())
    elapsed = time.monotonic() - total_start

    if verbose:
        print(f"\nTotal instructions: {total:,}")
        print(f"Elapsed: {elapsed:.1f}s")
        print(f"Solver wins: {dict(win_counts)} | Warnings: {total_warns}")
        if arch_wins:
            print(f"Best-of archive preserved shorter valid programs for {arch_wins} puzzles.")
        ops_sum = max(1, attr_tot.get("ops", 0))
        tgts_sum = max(1, attr_tot.get("tgts", 0))
        print(
            "Attribution summary "
            f"({tgts_sum:,} targets, {ops_sum:,} ops, {ops_sum / tgts_sum:.2f} ops/tgt): "
            f"dict_anc={attr_tot['dict_anc']:,} ({attr_tot['dict_anc']/ops_sum*100:.1f}%), "
            f"shared_hub={attr_tot['shared_hub']:,} ({attr_tot['shared_hub']/ops_sum*100:.1f}%), "
            f"glue={attr_tot['glue']:,} ({attr_tot['glue']/ops_sum*100:.1f}%), "
            f"target_leaf={attr_tot['target_leaf']:,} ({attr_tot['target_leaf']/ops_sum*100:.1f}%), "
            f"make_one={attr_tot['make_one']:,} ({attr_tot['make_one']/ops_sum*100:.1f}%), "
            f"remat={attr_tot['remat']:,} ({attr_tot['remat']/ops_sum*100:.1f}%)"
        )
        try:
            from src.solvers.fast_engine import get_ram_telemetry
            tm_end = get_ram_telemetry()
            ram_end_s = (
                f"Host RAM Used {tm_end['used_gb']:.2f}/{tm_end['total_gb']:.2f} GB "
                f"(Avail {tm_end['avail_gb']:.2f} GB, RSS {tm_end['proc_rss_gb']:.2f} GB)"
            )
        except Exception:
            tm_end = {}
            ram_end_s = ""
        try:
            gpu_end_rep = get_gpu_telemetry()
            gpu_end_s = format_gpu_telemetry_line(gpu_end_rep)
        except Exception:
            gpu_end_rep = None
            gpu_end_s = ""
        if ram_end_s or gpu_end_s:
            print("Resource summary  : " + " | ".join(x for x in (ram_end_s, gpu_end_s) if x))
        try:
            util_rep = analyze_resource_utilization(
                done=len(results),
                total_puzzles=len(puzzles),
                elapsed_s=elapsed,
                ram_tm=tm_end,
                gpu_rep=gpu_end_rep,
                stage_times=get_diag_report().get("stage_times"),
                win_counts=dict(win_counts),
                saddle_stats=dict(saddle_tot),
                init_elapsed_s=max(0.0, _solve_start_holder[0] - total_start),
            )
            print("Utilization audit : " + format_resource_utilization_summary(util_rep))
        except Exception:
            pass
        print(f"Submission written to: {out_path}")

    release_persistent_gpu_lattice()
    return total


# ---------------------------------------------------------------------------
# CLI / Notebook entry point
# ---------------------------------------------------------------------------

def _cli():
    import sys
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    is_notebook = (
        "ipykernel" in sys.modules
        or any("ipykernel" in a or "jupyter" in a or a.endswith(".json") for a in sys.argv)
    )

    # Determine default worker count:
    # On Linux (Kaggle), fork allows multiprocessing using all available CPU cores.
    # On Windows, spawn requires a physical file so notebook cells default to 1 core.
    if is_notebook and os.name != "nt":
        default_cores = multiprocessing.cpu_count() or 4
    elif not is_notebook:
        default_cores = multiprocessing.cpu_count() or 4
    else:
        default_cores = 1

    parser = argparse.ArgumentParser(description="Santa 2026 Elf Calculator Solver")
    parser.add_argument("--puzzles",  default=None, help="Path to puzzles.csv (auto-detected if omitted)")
    parser.add_argument("--out",      default=None, help="Output CSV path (auto-detected if omitted)")
    parser.add_argument("--cores",    type=int, default=default_cores, help="Number of parallel workers")
    parser.add_argument("--sa-time",  type=float, default=0.4, help="C++17 Slack-SA + MITM-LNS budget per puzzle (s)")
    parser.add_argument("--n-starts", type=int, default=2, help="M-i-M random restarts per small puzzle")
    parser.add_argument("--ram-gb",   default="auto", help="RAM budget profile in GB ('auto' uses full Kaggle 20-24 GB)")
    parser.add_argument("--archive",  default=None, help="Optional monotonic best-of archive CSV path")
    parser.add_argument("--verify",   action="store_true", default=True, help="Run full re-verification after solving")
    parser.add_argument("--debug",    action="store_true", default=False, help="Enable live debug & exception tracebacks")
    parser.add_argument("--profile-stages", action="store_true", default=False, help="Print stage timing summary after solving")
    parser.add_argument("--strict-deps", action="store_true", default=False, help="Fail fast if required solvers/compilers are missing")
    parser.add_argument("--require-gpu", action="store_true", default=False, help="Require CuPy/NVRTC CUDA GPU and discard CPU-only solver paths")
    parser.add_argument("--check-env", action="store_true", default=False, help="Inspect compilers, modern solvers, and GPU NVRTC, then exit")

    if is_notebook:
        # In a Jupyter / Kaggle cell, sys.argv contains kernel flags like -f kernel.json
        args, _ = parser.parse_known_args()
    else:
        args = parser.parse_args()

    eff_cores = max(1, int(args.cores))
    if args.debug:
        set_debug_mode(True)
    if args.strict_deps or args.require_gpu:
        set_strict_deps(True)
    if args.check_env:
        env_rep = check_environment(strict=args.strict_deps or args.require_gpu, require_gpu=args.require_gpu)
        print(json.dumps(env_rep, indent=2))
        return
    if args.strict_deps or args.require_gpu:
        use_sub_env = bool(args.require_gpu and eff_cores > 1 and os.name != "nt")
        if use_sub_env:
            set_gpu_allow_cupy_init(False)
        env_rep = _check_environment_fork_safe(
            strict=True, require_gpu=args.require_gpu, use_subprocess=use_sub_env,
        )
        diag_info("env", json.dumps(env_rep))

    reset_diag()
    puzzles_path = find_puzzles_path(args.puzzles)
    out_path = find_out_path(args.out)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    print("=" * 60)
    print("Santa 2026: The Elf Calculator Solver")
    print(f"  Puzzles source : {puzzles_path}")
    print(f"  Submission out : {out_path}")
    if args.archive:
        print(f"  Archive CSV    : {args.archive}")
    mode_tag = (
        f" ({eff_cores}x CPU CoW + Dual-T4 GPU Server Pool)"
        if (args.require_gpu and eff_cores > 1 and os.name != "nt")
        else (" (Dual-T4 simultaneous)" if args.require_gpu else "")
    )
    print(f"  Workers        : {eff_cores}" + mode_tag)
    print(f"  RAM profile    : {args.ram_gb}")
    print(f"  SA time/puzzle : {args.sa_time}s")
    print(f"  Flags          : debug={args.debug}, strict_deps={args.strict_deps}, require_gpu={args.require_gpu}, profile={args.profile_stages}")
    print("=" * 60)

    total = run(
        puzzles_path, out_path,
        cores=eff_cores,
        sa_time=args.sa_time,
        n_starts=args.n_starts,
        ram_gb=args.ram_gb,
        archive_path=args.archive,
        verbose=True,
        require_gpu=args.require_gpu,
    )

    if args.profile_stages or args.debug:
        rep = get_diag_report()
        st = rep.get("stage_times", {})
        if st:
            print("\nStage timing summary (in-process accumulated):")
            for k, v in sorted(st.items(), key=lambda x: -x[1]):
                cnt = rep.get("stage_counts", {}).get(k, 0)
                print(f"  {k:20s}: {v:7.2f}s ({cnt} calls)")
        if rep.get("warnings"):
            print(f"\nDiagnostic warnings ({len(rep['warnings'])}):")
            for w in rep["warnings"][:25]:
                print(f"  - {w}")

    if args.verify:
        from src.verifier import replay_submission
        print("\nRunning full re-verification against competition rules...")
        verified = replay_submission(puzzles_path, out_path)
        assert verified == total, f"Mismatch: {verified} vs {total}"
        print(f"Verification PASSED with 0 errors!")
        print(f"Final Score: {verified:,} total instructions.")
        print(f"Ready for submission: {out_path}")


if __name__ == "__main__":
    _cli()
