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
import heapq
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
    rb_smitm_solve_puzzle,
    rb_smitm_rolling_absorb,
    gpu_cone_lns_polish,
    mid40b_peel_gpu,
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
_REM_TASKS_VAL = None
_TOTAL_POOL_CORES: int = 1
_TIME_BUDGET_MULT_VAL = None
_TOTAL_CPUS_CAP: int = 1


def _effective_worker_threads(base_threads: int) -> int:
    """Dynamically allocate idle host CPU threads to heavy workers/tail stragglers."""
    bt = max(1, int(base_threads))
    if _ACTIVE_WORKERS_VAL is not None and _TOTAL_CPUS_CAP > 1:
        try:
            cur_active = max(1, int(_ACTIVE_WORKERS_VAL.value))
            if _REM_TASKS_VAL is not None:
                rem_t = max(1, int(_REM_TASKS_VAL.value))
                cur_active = max(cur_active, min(max(1, int(_TOTAL_POOL_CORES)), rem_t))
            return max(bt, min(16, _TOTAL_CPUS_CAP // cur_active))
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
        return max(0.50, min(2.15, val)) if math.isfinite(val) else 1.0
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
    pass_stage: Optional[int] = None,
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

    from src.solvers.fast_engine import get_ram_profile, detect_host_ram_gb
    prof_w = get_ram_profile(ram_gb)
    mitm_nodes_w = int(prof_w.get("mitm2_max_nodes", 1_000_000 if prof_w["eff_gb"] >= 15.0 else 500_000))
    mitm_lns_w = int(prof_w.get("mitm2_lns_nodes", 700_000 if prof_w["eff_gb"] >= 15.0 else 400_000))
    if (isinstance(ram_gb, str) and ram_gb.strip().lower() == "auto") and prof_w.get("mode") == "kaggle_high_ram":
        if detect_host_ram_gb()[1] >= 12.0:
            mitm_nodes_w = max(mitm_nodes_w, 8_000_000)
            mitm_lns_w = max(mitm_lns_w, 4_500_000)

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
    s1b_diag: dict = {}
    s1b_defs: dict[int, tuple[str, int, int]] = {}
    hard_targets: list[int] = []
    compact_fixed: dict[int, tuple[str, int, int]] = {}
    forced_roots: list[int] = []
    spine_hubs: list[int] = list(audit.latent_hubs or ())
    eff_thr = max(1, _effective_worker_threads(sa_threads))
    is_tiny_done = bool(
        (puzzle.value_limit < (40 if require_gpu else 200) or label == PuzzleClass.TINY or not puzzle.targets)
        and candidates
    )

    if audit.latent_edges:
        gpu_seed_edges.extend(audit.latent_edges)

    # --- Stage 1A: `vl <= 32b` Fast CPU-Only Cascade (0.0s GPU unless escalated outlier) ---
    skip_gpu_for_1a = False
    if (not is_tiny_done) and puzzle.targets and puzzle.value_limit.bit_length() <= 32:
        t_st_1a = time.perf_counter()
        try:
            from src.solvers.algebraic_peel import build_seed_constant_bank, strip_seed_divisors_peel
            s0_set = {s for s in puzzle.seeds if 0 < s <= puzzle.value_limit}
            s0_tgts = sorted(set(puzzle.targets) - s0_set)
            if s0_set and s0_tgts:
                c0_cost, c0_defs, c0_edges = build_seed_constant_bank(s0_set, puzzle.value_limit)
                s0_edges: list[tuple[str, int, int, int]] = list(c0_edges)

                def _s0_add(op: str, a: int, b: int, rv: int, w: int = 1) -> None:
                    if rv not in s0_set and 0 < rv <= puzzle.value_limit and apply_op(op, a, b, puzzle.value_limit) == rv:
                        s0_edges.append((op, a, b, rv))

                strip_seed_divisors_peel(s0_tgts, s0_set, puzzle.value_limit, c0_cost, c0_defs, _s0_add)
                if s0_edges:
                    gpu_seed_edges = list(dict.fromkeys(list(gpu_seed_edges) + s0_edges))
        except Exception as e_s0:
            diag_warn("orch_stage1a_peel", f"{puzzle.id}", e_s0)

        if policy.use_value_beam and puzzle.value_limit >= 40 and max(puzzle.targets) <= (1 << 34):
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
            except Exception as e_vb:
                warnings.append(f"solve_value_beam failed on {puzzle.id}: {e_vb!r}")

        max_tgt_sm = max(puzzle.targets)
        if max_tgt_sm < 10**7 or (label == PuzzleClass.SMOOTH and max_tgt_sm <= (1 << 48)):
            try:
                use_fs = (label == PuzzleClass.SMOOTH) or (max_tgt_sm >= 10**7)
                s_name = "factor_smooth" if use_fs else ("delta_cluster" if label == PuzzleClass.CLUSTERED else "meet_in_middle")
                sm_prog = (
                    factor_smooth.solve(puzzle)
                    if use_fs
                    else (delta_cluster.solve(puzzle) if label == PuzzleClass.CLUSTERED else meet_in_middle.solve(puzzle))
                )
                if sm_prog is not None and verify_program(puzzle, sm_prog).valid:
                    if len(sm_prog) > 24:
                        cleaned_sm = postprocess(puzzle, sm_prog, run_annealing=False)
                        if verify_program(puzzle, cleaned_sm).valid and len(cleaned_sm) < len(sm_prog):
                            sm_prog = cleaned_sm
                    candidates.append((s_name, sm_prog))
            except Exception as e_sm:
                warnings.append(f"small-range solver failed on {puzzle.id}: {e_sm!r}")
                diag_warn("orch_small_solver", f"{puzzle.id}", e_sm)

        if (not require_gpu) and max_tgt_sm < 10**7 and label != PuzzleClass.TINY:
            for seed in range(n_starts):
                try:
                    mm_p = meet_in_middle.solve(puzzle, random_seed=seed)
                    if verify_program(puzzle, mm_p).valid:
                        candidates.append(("meet_in_middle", mm_p))
                except Exception as e_mim:
                    diag_warn("orch_mim", f"{puzzle.id} seed={seed}", e_mim)

        best_1a = min((len(p) for _, p in candidates), default=10**9)
        if policy.run_dag_synth and puzzle.value_limit >= 40 and ((not candidates) or best_1a > int(3.2 * len(puzzle.targets))):
            try:
                dag_1a = dag_synthesizer.solve(
                    puzzle,
                    ram_gb=ram_gb,
                    _diag_out=dag_diag,
                    gpu_pre_edges=(gpu_seed_edges or None),
                    sa_threads=eff_thr,
                    skip_internal_gpu=True,
                    max_time_s=min(2.2, max(1.2, policy.dag_time_budget_s * 0.50) * b_mult),
                )
                if verify_program(puzzle, dag_1a).valid:
                    candidates.append(("dag_synthesizer", dag_1a))
            except Exception as e_dg1a:
                warnings.append(f"dag_synthesizer Stage 1A failed on {puzzle.id}: {e_dg1a!r}")
                diag_warn("orch_dag_synth_1a", f"{puzzle.id}", e_dg1a)

        best_1a = min((len(p) for _, p in candidates), default=10**9)
        if mitm2_solve_puzzle is not None and puzzle.value_limit >= 40 and ((not candidates) or best_1a > int(4.5 * len(puzzle.targets))):
            try:
                m_prog = mitm2_solve_puzzle(
                    puzzle,
                    max_nodes=min(mitm_nodes_w, 3_000_000),
                    max_steps_per_target=8,
                    allow_anchor_fallback=(not candidates),
                )
                if m_prog is not None and verify_program(puzzle, m_prog).valid:
                    candidates.append(("mitm2", m_prog))
            except Exception as e_m2:
                diag_warn("orch_mitm2_1a", f"{puzzle.id}", e_m2)

        best_1a = min((len(p) for _, p in candidates), default=10**9)
        if candidates and best_1a <= int(4.5 * len(puzzle.targets)):
            skip_gpu_for_1a = True
        stage_times["stage1a_cpu"] = time.perf_counter() - t_st_1a

    # --- Stage 1B: Unconditional Single-Engine Compositional Cascade (`<= 3.8s` CPU) ---
    run_stage1b = (
        (not is_tiny_done)
        and bool(puzzle.targets)
        and puzzle.value_limit >= 40
        and ((puzzle.value_limit.bit_length() > 32) or (not skip_gpu_for_1a))
    )
    if run_stage1b:
        t_st_1b = time.perf_counter()
        try:
            from src.solvers.algebraic_peel import run_stage1b_peeling_cascade
            s1b_bud = (
                max(0.8, min(1.3, 1.15 * b_mult))
                if (
                    audit.family == "independent"
                    and puzzle.value_limit >= (1 << 46)
                    and not audit.cluster_pairs
                    and len(puzzle.targets) >= 12
                )
                else max(2.2, min(4.2, 3.8 * b_mult))
            )
            s1b_res = run_stage1b_peeling_cascade(
                puzzle,
                ram_gb=ram_gb,
                sa_threads=eff_thr,
                time_budget_s=s1b_bud,
                extra_recipes=(gpu_seed_edges or None),
                audit=audit,
                out_diag=s1b_diag,
            )
            p1b = s1b_res.get("best_prog")
            if p1b is not None and verify_program(puzzle, p1b).valid:
                candidates.append(("stage1b_peel", p1b))
            for vp in (s1b_res.get("var_progs") or ()):
                if vp is not p1b and verify_program(puzzle, vp).valid:
                    candidates.append(("stage1b_var", vp))
            if s1b_res.get("edges"):
                gpu_seed_edges = list(dict.fromkeys(list(gpu_seed_edges) + list(s1b_res["edges"])))
            if s1b_res.get("peeled_defs"):
                s1b_defs = dict(s1b_res["peeled_defs"])
            hard_targets = list(s1b_res.get("hard_targets") or ())
            compact_fixed = dict(s1b_res.get("fixed_defs") or {})
            forced_roots = list(s1b_res.get("forced_roots") or ())
            if s1b_res.get("spine_hubs"):
                spine_hubs = list(dict.fromkeys(list(s1b_res["spine_hubs"]) + spine_hubs))
        except Exception as e_1b:
            warnings.append(f"stage1b failed on {puzzle.id}: {e_1b!r}")
            diag_warn("orch_stage1b", f"{puzzle.id}", e_1b)
            hard_targets = sorted(set(puzzle.targets) - set(puzzle.seeds))
        stage_times["stage1b_peel"] = time.perf_counter() - t_st_1b

        # Bounded conditional DAG synthesizer ONLY when >50% remain hard and Stage 1B peeled <40% cleanly
        n_tgt_distinct = max(1, int(s1b_diag.get("stage1b_targets", len(set(puzzle.targets) - set(puzzle.seeds)))))
        n_peeled_cheap = int(s1b_diag.get("stage1b_peeled", 0))
        if (
            policy.run_dag_synth
            and ((not candidates) or (len(hard_targets) > (n_tgt_distinct // 2) and (n_peeled_cheap * 10 < n_tgt_distinct * 4)))
        ):
            t_st_dg = time.perf_counter()
            if puzzle.value_limit >= (1 << 46) and n_peeled_cheap == 0:
                dg_bud = min(13.5, max(7.5, policy.dag_time_budget_s * 0.72) * b_mult)
            elif puzzle.value_limit >= (1 << 46):
                dg_bud = min(8.5, max(5.0, policy.dag_time_budget_s * 0.50) * b_mult)
            else:
                dg_bud = min(3.8, max(2.2, policy.dag_time_budget_s * 0.45) * b_mult)
            try:
                dg_prog = dag_synthesizer.solve(
                    puzzle,
                    ram_gb=ram_gb,
                    _diag_out=dag_diag,
                    gpu_pre_edges=(gpu_seed_edges or None),
                    sa_threads=eff_thr,
                    skip_internal_gpu=True,
                    max_time_s=dg_bud,
                )
                if dg_prog is not None and verify_program(puzzle, dg_prog).valid:
                    candidates.append(("dag_synthesizer", dg_prog))
            except Exception as e_dg:
                warnings.append(f"dag_synthesizer failed on {puzzle.id}: {e_dg!r}")
                diag_warn("orch_dag_synth", f"{puzzle.id} dag_synthesizer failed", e_dg)
            stage_times["dag_synth"] = time.perf_counter() - t_st_dg

    if (not candidates) and puzzle.targets:
        try:
            bin_fb = binary_shared.solve(puzzle)
            if bin_fb is not None and verify_program(puzzle, bin_fb).valid:
                candidates.append(("binary_shared", bin_fb))
        except Exception as e_bs:
            warnings.append(f"binary_shared failed on {puzzle.id}: {e_bs!r}")

    # --- Stage 1C: Demand-Gated Dual-T4 GPU Strictly on Unpeeled `T_hard` ---
    gpu_edges_1c: list[tuple[str, int, int, int]] = []
    if use_gpu and (not is_tiny_done) and hard_targets and puzzle.value_limit >= 40:
        set_gpu_multi_active(_effective_gpu_multi())
        seed_1c = min((p for _, p in candidates), key=len) if candidates else None
        if max(hard_targets) <= (1 << 45):
            # Single-T4 `MID-40B-PEEL` (`<= 3.0 MB` read-hot L2-exact HT)
            t_st_m40 = time.perf_counter()
            try:
                m40_diag: dict = {}
                mid40b_peel_gpu(
                    puzzle,
                    target_subset=hard_targets,
                    seed_prog=seed_1c,
                    fixed_defs=(compact_fixed or None),
                    forced_roots=(forced_roots or None),
                    extra_basis=(spine_hubs or None),
                    extra_recipes=(gpu_seed_edges or None),
                    sa_threads=eff_thr,
                    time_budget_s=max(2.8, min(5.2, 4.5 * b_mult)),
                    skip_compile=True,
                    out_diag=m40_diag,
                )
                if m40_diag.get("pathway_edges"):
                    pe_m40 = list(m40_diag["pathway_edges"])
                    gpu_edges_1c.extend(pe_m40)
                    gn_diag.setdefault("pathway_edges", [])
                    gn_diag["pathway_edges"] = list(gn_diag["pathway_edges"]) + pe_m40
            except Exception as e_m40:
                warnings.append(f"mid40b_peel_gpu failed on {puzzle.id}: {e_m40!r}")
                diag_warn("orch_mid40b_peel", f"{puzzle.id}", e_m40)
            stage_times["mid40b_peel"] = time.perf_counter() - t_st_m40
        else:
            # Dual-T4 `GPU_RB_SMITM` strictly on >45b `T_hard` (`is_gpu_pair_idle()` dynamic split)
            t_st_rb = time.perf_counter()
            rb_diag: dict = {}
            try:
                pass1_rb_bud = min(15.0, max(9.5, (9.5 + 0.22 * len(hard_targets)) * max(0.75, min(1.25, b_mult))))
                rb_mw = 1 if len(hard_targets) <= 8 else 2
                rb_smitm_solve_puzzle(
                    puzzle,
                    seed_prog=seed_1c,
                    extra_basis=(spine_hubs or None),
                    extra_recipes=(gpu_seed_edges or None),
                    target_subset=hard_targets,
                    fixed_defs=(compact_fixed or None),
                    forced_roots=(forced_roots or None),
                    skip_compile=True,
                    max_waves=rb_mw,
                    max_basis_deps=40,
                    max_s2=262_144,
                    max_s3=44_000_000,
                    sa_threads=eff_thr,
                    time_budget_s=pass1_rb_bud,
                    multi_gpu=bool(_effective_gpu_multi()),
                    compile_trials=160,
                    out_diag=rb_diag,
                )
                if rb_diag.get("pathway_edges"):
                    pe_rb = list(rb_diag["pathway_edges"])
                    gpu_edges_1c.extend(pe_rb)
                    gn_diag.setdefault("pathway_edges", [])
                    gn_diag["pathway_edges"] = list(gn_diag["pathway_edges"]) + pe_rb
            except Exception as e_rb:
                warnings.append(f"rb_smitm failed on {puzzle.id}: {e_rb!r}")
                diag_warn("orch_rb_smitm", f"{puzzle.id}", e_rb)
            stage_times["gpu_rb_smitm"] = time.perf_counter() - t_st_rb

            # Unlock full `gpu_native` + Saddle-MST if RB-SMitM left >=50% hard targets (>=8) on >=46b; bounded fallback otherwise
            rb_costs = rb_diag.get("target_min_cost") or {}
            still_hard = [t for t in hard_targets if rb_costs.get(t, 10**9) > 7]
            if still_hard and use_gpu and policy.run_gpu_native and gpu_native_solve_puzzle is not None:
                t_st_gn = time.perf_counter()
                try:
                    set_gpu_multi_active(_effective_gpu_multi())
                    gn_edges_in = list(dict.fromkeys(list(gpu_seed_edges) + gpu_edges_1c))
                    gn_heavy = (puzzle.value_limit >= (1 << 46)) and (len(still_hard) >= max(8, len(hard_targets) // 2))
                    if gn_heavy:
                        gn_max_s2 = int(prof_w.get("gpu_mitm2_pool", policy.gpu_wave_max_cap))
                        gn_wave0 = int(policy.gpu_wave0_cap)
                        gn_wave_max = int(policy.gpu_wave_max_cap)
                        gn_no_imp = 2
                        gn_saddle = max(2, min(3, int(policy.max_saddle_cuts)))
                        gn_bud = min(22.0, max(10.0, policy.gpu_time_budget_s * 0.78) * b_mult)
                        gn_trials = min(256, max(128, int(prof_w.get("compiler_trials", 192))))
                    else:
                        gn_max_s2 = min(80_000_000, int(prof_w.get("gpu_mitm2_pool", 80_000_000)))
                        gn_wave0 = min(64_000_000, policy.gpu_wave0_cap)
                        gn_wave_max = min(80_000_000, policy.gpu_wave_max_cap)
                        gn_no_imp = 1
                        gn_saddle = 1
                        gn_bud = min(6.0, max(3.5, 5.5 * b_mult))
                        gn_trials = min(128, max(64, int(prof_w.get("compiler_trials", 128))))
                    gn_prog = gpu_native_solve_puzzle(
                        puzzle,
                        seed_prog=seed_1c,
                        max_s2=gn_max_s2,
                        compile_trials=gn_trials,
                        max_no_improve_waves=gn_no_imp,
                        extra_basis=(spine_hubs or None),
                        extra_recipes=(gn_edges_in or None),
                        wave0_cap=gn_wave0,
                        wave_max_cap=gn_wave_max,
                        time_budget_s=gn_bud,
                        max_saddle_cuts=gn_saddle,
                        cpsat_workers=eff_thr,
                        sa_time=max(0.25, min(1.0, sa_time)),
                        sa_threads=eff_thr,
                        multi_gpu=None,
                        require_nvrtc=require_gpu,
                        run_host_sync=False,
                        extra_seed_progs=sorted((p for _, p in candidates if len(p) >= 8), key=len)[:5] or None,
                        pre_probed_by_target=None,
                        out_diag=gn_diag,
                    )
                    r_gn = verify_program(puzzle, gn_prog)
                    if r_gn.valid:
                        gn_tag = "gpu_native+saddle" if gn_diag.get("saddle_commits", 0) > 0 else "gpu_native"
                        candidates.append((gn_tag, gn_prog))
                    elif require_gpu:
                        raise RuntimeError(f"gpu_native_solve_puzzle failed verification on {puzzle.id}: {r_gn.error}")
                except Exception as e_gn:
                    diag_warn("orch_gpu_native", f"{puzzle.id}", e_gn)
                    if require_gpu:
                        raise
                    warnings.append(f"gpu_native failed on {puzzle.id}: {e_gn!r}")
                stage_times["gpu_native"] = time.perf_counter() - t_st_gn

    # --- Stage 1D: Joint Pruned Top-24 / <=3,000-Edge Exact Recombination Tail (`<= 2.5s` in Pass 1) ---
    t_tail_start = time.perf_counter()
    pass1_fast = (sa_time <= 0.0) if pass_stage is None else (int(pass_stage) == 1)
    tail_dl = t_tail_start + (2.45 if pass1_fast else 9.0)
    alt_pool = list(dag_diag.get("alt_progs") or [])
    alt_defs_pool = [d for d in (dag_diag.get("alt_defs") or []) if d]
    if s1b_defs:
        alt_defs_pool.append(s1b_defs)
    if spine_hubs:
        gn_diag.setdefault("discovered_hubs", list(spine_hubs))
    gn_edges = list(gn_diag.get("pathway_edges") or ())
    combined_gpu_edges: list[tuple[str, int, int, int]] = list(dict.fromkeys(gpu_seed_edges))
    combined_post_edges: list[tuple[str, int, int, int]] = list(dict.fromkeys(combined_gpu_edges + gn_edges + gpu_edges_1c))
    post_var_progs = [p for _, p in candidates if len(p) >= 3] + [p for p in alt_pool if len(p) >= 3]
    if (not is_tiny_done) and len(puzzle.targets) >= 3 and (post_var_progs or alt_defs_pool or combined_post_edges):
        t_st_1d = time.perf_counter()
        try:
            from src.recombiner import recombine_variants
            if pass1_fast:
                has_uncompiled_gpu = bool(gpu_edges_1c and not any(tag.startswith("gpu") for tag, _ in candidates))
                if has_uncompiled_gpu:
                    rec_1d_b = min(2.20, 1.95 * max(0.85, min(1.18, b_mult)))
                else:
                    rec_1d_b = min(
                        1.45,
                        (1.35 if (len(puzzle.targets) >= 12 or len(alt_defs_pool) >= 3) else 0.90) * max(0.75, min(1.15, b_mult)),
                    )
                rec_ct = min(128, max(64, int(prof_w.get("compiler_trials", 128))))
            else:
                rec_1d_b = min(
                    3.4,
                    (2.6 if (len(puzzle.targets) >= 12 or gpu_edges_1c or len(alt_defs_pool) >= 3) else 1.7) * max(0.75, min(1.25, b_mult)),
                )
                rec_ct = min(192, max(96, int(prof_w.get("compiler_trials", 192))))
            rec_1d = recombine_variants(
                puzzle,
                post_var_progs,
                extra_defs=(alt_defs_pool or None),
                extra_recipes=(combined_post_edges or None),
                cpsat_workers=eff_thr,
                time_limit=rec_1d_b,
                compile_trials=rec_ct,
            )
            if rec_1d is not None and verify_program(puzzle, rec_1d).valid:
                has_gpu_contrib = bool(gpu_edges_1c or gn_edges or gn_diag.get("saddle_commits", 0) > 0)
                candidates.append(("recombiner+gpu" if has_gpu_contrib else "recombiner", rec_1d))
        except Exception as e_1d:
            warnings.append(f"recombiner_stage1d failed on {puzzle.id}: {e_1d!r}")
            diag_warn("orch_stage1d_recombine", f"{puzzle.id}", e_1d)
        stage_times["recombiner_1d"] = time.perf_counter() - t_st_1d

    if not candidates:
        raise RuntimeError(f"All solvers failed for puzzle {puzzle.id}")

    # Deduplicate distinct shortest verified topologies; refine tied alternates cleanly so
    # an equal-length spill/hub variant can still unlock SetWalk compression before finalizing.
    from src.sa_engine import extract_program_defs
    best_len_all = min(len(p) for _, p in candidates)
    tied = [(name, p) for name, p in candidates if len(p) == best_len_all]

    def _tied_sort_key(pair: tuple[str, list[Instruction]]) -> tuple[int, int]:
        nm_t, pr_t = pair
        gpu_pri = 0 if (require_gpu and ("gpu_native" in nm_t or "recombiner+gpu" in nm_t)) else 1
        try:
            dag_sz = len(extract_program_defs(puzzle, pr_t))
        except Exception:
            dag_sz = len(pr_t)
        return (gpu_pri, dag_sz)

    tied.sort(key=_tied_sort_key)
    winner, best = tied[0]

    uniq_tied: list[tuple[str, list[Instruction]]] = [(winner, best)]
    seen_tied_sigs = {tuple((ins.op, ins.src1, ins.src2, ins.dst) for ins in best)}
    for name_t, prog_t in tied:
        sig_t = tuple((ins.op, ins.src1, ins.src2, ins.dst) for ins in prog_t)
        if sig_t not in seen_tied_sigs:
            seen_tied_sigs.add(sig_t)
            uniq_tied.append((name_t, prog_t))
            if len(uniq_tied) >= 2:
                break

    # --- Full-DAG C++17 SetWalk / OpenMP Parallel TriWalk Compression (`<= 0.8s` in Pass 1) ---
    _c_trials_w = min(128 if pass1_fast else 192, max(64, int(prof_w.get("compiler_trials", 128))))
    sw_pool = uniq_tied[:1] if pass1_fast else uniq_tied
    sw_cands = [
        (nm_u, pr_u) for nm_u, pr_u in sw_pool
        if len(pr_u) >= 12 and puzzle.value_limit >= 40
    ]
    if sw_cands and ((not pass1_fast) or (tail_dl - time.perf_counter()) >= 0.30):
        t_st = time.perf_counter()
        try:
            from src.setwalk_engine import setwalk_optimize_program
            if pass1_fast:
                sw_budget_tot = min(0.80, max(0.20, (tail_dl - time.perf_counter()) - 0.18))
            else:
                sw_budget_tot = min(3.8, (1.2 + 0.85 * max(0.0, sa_time)) * b_mult)
            per_sw_b = sw_budget_tot / float(len(sw_cands))
            for nm_u, pr_u in sw_cands:
                sw_prog = setwalk_optimize_program(
                    puzzle,
                    pr_u,
                    time_budget=per_sw_b,
                    enable_pass3=(len(pr_u) <= (320 if pass1_fast else 520)),
                    compile_trials=_c_trials_w,
                    n_threads=_effective_worker_threads(sa_threads),
                )
                if verify_program(puzzle, sw_prog).valid and len(sw_prog) < len(best):
                    best = sw_prog
                    winner = f"{nm_u}+setwalk"
        except Exception as e:
            warnings.append(f"setwalk failed on {puzzle.id}: {e!r}")
            diag_warn("orch_setwalk", f"{puzzle.id}", e)
        stage_times["setwalk"] = time.perf_counter() - t_st

    # --- Deep Hub-Cluster MITM2 LNS (moved out of Pass 1; Pass 2 / deep mode only) ---
    if (not pass1_fast) and sa_time >= 0.35 and len(best) >= 48 and puzzle.value_limit >= 40:
        t_st = time.perf_counter()
        try:
            lns_hubs = 6 if require_gpu else 10
            lns_b = (
                min(2.4, max(0.40, sa_time * 0.90 * max(0.85, b_mult)))
                if require_gpu
                else min(2.4, max(0.50, sa_time * 1.10))
            )
            lns_prog = mitm2_lns_optimize(
                puzzle, best, max_nodes=mitm_lns_w, max_hubs=lns_hubs, time_budget=lns_b
            )
            if verify_program(puzzle, lns_prog).valid and len(lns_prog) < len(best):
                best = lns_prog
                winner = f"{winner}+mitm2lns"
        except Exception as e_mlns:
            warnings.append(f"mitm2_lns failed on {puzzle.id}: {e_mlns!r}")
            diag_warn("orch_mitm2_lns", f"{puzzle.id}", e_mlns)
        stage_times["mitm2_lns"] = time.perf_counter() - t_st

    # --- Post-processing (Pass 1: fast zero-SA DCE/peephole/knockout; Pass 2+: full Slack-SA) ---
    t_st = time.perf_counter()
    try:
        sa_thr_w = _effective_worker_threads(sa_threads)
        run_sa_main = bool((not pass1_fast) and sa_time > 0 and puzzle.value_limit >= 40 and len(best) > 10)
        improved = postprocess(puzzle, best, run_annealing=run_sa_main,
                               annealing_budget=(0.0 if pass1_fast else sa_time), sa_threads=sa_thr_w)
        ok, count, err = quick_verify(puzzle, improved)
        if ok and len(improved) < len(best):
            best = improved
            winner = f"{winner}+sa" if run_sa_main else f"{winner}+clean"
        if (not pass1_fast) and len(uniq_tied) >= 2:
            nm_alt, pr_alt = uniq_tied[1]
            b_alt = (
                min(0.45, max(0.0, sa_time * 0.35))
                if (sa_time > 0 and puzzle.value_limit >= 40 and len(pr_alt) > 10)
                else 0.0
            )
            imp_alt = postprocess(puzzle, pr_alt, run_annealing=(b_alt > 0.05),
                                  annealing_budget=b_alt, sa_threads=sa_thr_w)
            ok2, _, _ = quick_verify(puzzle, imp_alt)
            if ok2 and len(imp_alt) < len(best):
                best = imp_alt
                winner = f"{nm_alt}+sa"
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

    attr_dict_vals: set[int] = set(dag_diag.get("dict_vals") or ())
    if gn_diag.get("discovered_hubs"):
        attr_dict_vals.update(int(v) for v in gn_diag["discovered_hubs"])
    for _, _, _, rv_pe in combined_post_edges:
        attr_dict_vals.add(int(rv_pe))
    attr = _attribute_program(puzzle, best, attr_dict_vals)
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
    pass_stage: Optional[int] = None,
) -> list[Instruction]:
    """
    Run the full solver portfolio for one puzzle. Returns the best valid program.
    """
    best, _ = _solve_puzzle_with_telemetry(
        puzzle, sa_time=sa_time, n_starts=n_starts, ram_gb=ram_gb,
        verbose=verbose, require_gpu=require_gpu, pass_stage=pass_stage,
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
    gpu_free_mb=None,
    rem_tasks_val=None,
    pool_cores: int = 1,
) -> None:
    """Assign deterministic worker slot and attach Dual-T4 GPU RPC client cleanly after fork()."""
    global _ACTIVE_WORKERS_VAL, _REM_TASKS_VAL, _TOTAL_POOL_CORES, _TOTAL_CPUS_CAP, _TIME_BUDGET_MULT_VAL
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    _ACTIVE_WORKERS_VAL = active_counter
    _REM_TASKS_VAL = rem_tasks_val
    _TOTAL_POOL_CORES = max(1, int(pool_cores))
    _TIME_BUDGET_MULT_VAL = time_mult_val
    _TOTAL_CPUS_CAP = max(1, int(total_cpus))
    try:
        with slot_counter.get_lock():
            slot = int(slot_counter.value)
            slot_counter.value += 1
        if gpu_req_q is not None and gpu_reply_map is not None:
            set_gpu_rpc_client(slot, gpu_req_q, gpu_reply_map[slot], n_gpus, busy_arr=gpu_busy, free_mb_arr=gpu_free_mb)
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
    rem_tasks_val=None,
    pool_cores: int = 1,
) -> None:
    """Worker pool initializer on Windows spawn so child workers also have Universal `U`."""
    global _ACTIVE_WORKERS_VAL, _REM_TASKS_VAL, _TOTAL_POOL_CORES, _TOTAL_CPUS_CAP, _TIME_BUDGET_MULT_VAL
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    _ACTIVE_WORKERS_VAL = active_counter
    _REM_TASKS_VAL = rem_tasks_val
    _TOTAL_POOL_CORES = max(1, int(pool_cores))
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
    pass_stage = int(args[8]) if len(args) > 8 else 1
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
            pass_stage=pass_stage,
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


def _puzzle_headroom_score(
    pid: str,
    best_len: int,
    targets: list[int],
    fam: str,
    stall_count: int,
) -> float:
    """Compute Pass-2 priority score: estimated headroom above floor with anti-stall decay."""
    nt = len(targets)
    sum_bits = sum(int(t).bit_length() for t in targets)
    if fam in ("independent", "mixed"):
        floor_est = max(nt * 3.5, 0.105 * sum_bits)
    else:
        floor_est = max(nt * 2.8, 0.065 * sum_bits)
    raw_gap = max(0.0, float(best_len) - floor_est)
    return raw_gap * (0.40 ** stall_count)


def _atomic_write_submission(
    results: dict[str, list[Instruction]],
    out_path: str,
    *,
    dirty_puzzles: Optional[list[Puzzle]] = None,
    state_path: Optional[str] = None,
    state_records: Optional[list[dict]] = None,
) -> None:
    """Verify modified rows cleanly and atomically replace `out_path` (+ optional state JSONL)."""
    if dirty_puzzles:
        for pz in dirty_puzzles:
            pr = results.get(pz.id)
            if pr is None or not verify_program(pz, pr).valid:
                raise RuntimeError(f"Checkpoint verification failed on puzzle {pz.id}")
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{out_path}.tmp"
    write_submission(results, tmp_path)
    os.replace(tmp_path, out_path)
    if state_path and state_records is not None:
        st_tmp = f"{state_path}.tmp"
        with open(st_tmp, "w", encoding="utf-8") as sf:
            for rec in state_records:
                sf.write(json.dumps(rec) + "\n")
        os.replace(st_tmp, state_path)


def _pass2_worker(args: tuple) -> tuple[str, list[list], int, dict]:
    """
    Anytime Pass-2 Worker (`Pass 2A` RB-SMitM v2 + GPU-CONE-LNS; `Pass 2B` GPU-CONE-LNS + Closer 3).
    """
    puzzle, inc_lists, fam, extra_hubs, phase_mode, task_budget_s, ram_gb, sa_threads, require_gpu = args
    t0 = time.monotonic()
    dl = t0 + max(3.0, float(task_budget_s))
    eff_thr = max(1, _effective_worker_threads(int(sa_threads)))
    if _ACTIVE_WORKERS_VAL is not None:
        try:
            with _ACTIVE_WORKERS_VAL.get_lock():
                _ACTIVE_WORKERS_VAL.value += 1
        except Exception:
            pass
    try:
        from src.sa_engine import extract_program_defs
        from src.recombiner import joint_spine_compress
        from src.dag_compiler import register_aware_pebble_schedule
        from src.setwalk_engine import setwalk_optimize_program
        from src.postpass import postprocess, remove_dead_ops

        cur_best = [Instruction(*row) for row in inc_lists]
        start_len = len(cur_best)
        use_gpu = bool(has_gpu_mitm())
        winner_tag = "incumbent"
        cone_diag: dict = {}
        rb2_diag: dict = {}

        if phase_mode == "2A":
            if use_gpu and (dl - time.monotonic()) >= 8.0:
                rb2_bud = max(8.0, min(38.0, (dl - time.monotonic()) * 0.60))
                rb2_p = rb_smitm_rolling_absorb(
                    puzzle,
                    seed_prog=cur_best,
                    extra_basis=(extra_hubs or None),
                    n_trajectories=(3 if task_budget_s >= 26.0 else 2),
                    max_steps=12,
                    max_basis_deps=40,
                    max_s2=262_144,
                    max_s3=44_000_000,
                    sa_threads=eff_thr,
                    time_budget_s=rb2_bud,
                    multi_gpu=bool(_effective_gpu_multi()),
                    compile_trials=192,
                    out_diag=rb2_diag,
                )
                if rb2_p is not None and len(rb2_p) < len(cur_best) and verify_program(puzzle, rb2_p).valid:
                    cur_best = rb2_p
                    winner_tag = "rb_smitm_v2"
            if (
                use_gpu
                and winner_tag == "incumbent"
                and puzzle.value_limit >= (1 << 46)
                and gpu_native_solve_puzzle is not None
                and (dl - time.monotonic()) >= 10.0
            ):
                try:
                    from src.solvers.fast_engine import get_ram_profile
                    prof_w2 = get_ram_profile(ram_gb)
                    pol2 = audit_puzzle_latent_structure(puzzle).policy
                    set_gpu_multi_active(_effective_gpu_multi())
                    gn_bud2 = max(6.0, min(18.0, (dl - time.monotonic()) * 0.45))
                    gn2_p = gpu_native_solve_puzzle(
                        puzzle,
                        seed_prog=cur_best,
                        max_s2=int(prof_w2.get("gpu_mitm2_pool", pol2.gpu_wave_max_cap)),
                        compile_trials=192,
                        max_no_improve_waves=2,
                        extra_basis=(extra_hubs or None),
                        wave0_cap=int(pol2.gpu_wave0_cap),
                        wave_max_cap=int(pol2.gpu_wave_max_cap),
                        time_budget_s=gn_bud2,
                        max_saddle_cuts=max(2, min(3, int(pol2.max_saddle_cuts))),
                        cpsat_workers=eff_thr,
                        sa_time=0.6,
                        sa_threads=eff_thr,
                        multi_gpu=None,
                        require_nvrtc=bool(require_gpu),
                        run_host_sync=False,
                    )
                    if gn2_p is not None and len(gn2_p) < len(cur_best) and verify_program(puzzle, gn2_p).valid:
                        cur_best = gn2_p
                        winner_tag = "gpu_native_p2"
                except Exception:
                    pass
            if use_gpu and (dl - time.monotonic()) >= 3.5:
                c_bud = max(3.0, min(16.0, (dl - time.monotonic()) * 0.62))
                c_p = gpu_cone_lns_polish(
                    puzzle, cur_best, time_budget_s=c_bud, sa_threads=eff_thr, out_diag=cone_diag,
                )
                if len(c_p) < len(cur_best) and verify_program(puzzle, c_p).valid:
                    cur_best = c_p
                    winner_tag = f"{winner_tag}+cone" if winner_tag != "incumbent" else "gpu_cone_lns"
        else:
            if use_gpu and (dl - time.monotonic()) >= 3.5:
                c_bud = max(4.0, min(28.0, (dl - time.monotonic()) * 0.70))
                c_p = gpu_cone_lns_polish(
                    puzzle, cur_best, time_budget_s=c_bud, sa_threads=eff_thr, out_diag=cone_diag,
                )
                if len(c_p) < len(cur_best) and verify_program(puzzle, c_p).valid:
                    cur_best = c_p
                    winner_tag = "gpu_cone_lns"

        # Closer 3a: Joint small-spine compression (`<= 2^20`) + CPU deep tail polishing
        if (dl - time.monotonic()) >= 1.8 and len(cur_best) >= 12:
            sp_p = joint_spine_compress(
                puzzle, cur_best,
                time_budget_s=min(2.4, max(0.8, (dl - time.monotonic()) * 0.45)),
                cpsat_workers=eff_thr,
                compile_trials=128,
            )
            if len(sp_p) < len(cur_best) and verify_program(puzzle, sp_p).valid:
                cur_best = sp_p
                winner_tag = f"{winner_tag}+spine" if winner_tag != "incumbent" else "joint_spine"

        if (dl - time.monotonic()) >= 1.4 and len(cur_best) >= 12 and puzzle.value_limit >= 40:
            try:
                sw_p = setwalk_optimize_program(
                    puzzle, cur_best,
                    time_budget=min(1.8, max(0.4, (dl - time.monotonic()) * 0.40)),
                    enable_pass3=(len(cur_best) <= 520),
                    compile_trials=192,
                    n_threads=eff_thr,
                )
                if verify_program(puzzle, sw_p).valid and len(sw_p) < len(cur_best):
                    cur_best = sw_p
                    winner_tag = f"{winner_tag}+setwalk"
            except Exception:
                pass

        if (dl - time.monotonic()) >= 1.2 and len(cur_best) >= 48 and puzzle.value_limit >= 40:
            try:
                lns_p = mitm2_lns_optimize(
                    puzzle, cur_best, max_nodes=700_000, max_hubs=8,
                    time_budget=min(1.4, max(0.35, (dl - time.monotonic()) * 0.45)),
                )
                if verify_program(puzzle, lns_p).valid and len(lns_p) < len(cur_best):
                    cur_best = lns_p
                    winner_tag = f"{winner_tag}+mitm2lns"
            except Exception:
                pass

        if (dl - time.monotonic()) >= 0.9 and len(cur_best) > 10 and puzzle.value_limit >= 40:
            try:
                sa_p = postprocess(
                    puzzle, cur_best, run_annealing=True,
                    annealing_budget=min(1.1, max(0.25, (dl - time.monotonic()) * 0.55)),
                    sa_threads=eff_thr,
                )
                if verify_program(puzzle, sa_p).valid and len(sa_p) < len(cur_best):
                    cur_best = sa_p
                    winner_tag = f"{winner_tag}+sa"
            except Exception:
                pass

        # Closer 3b: Exact 48-Pebble scheduler strictly when spills > 0
        cur_defs = extract_program_defs(puzzle, cur_best) or {}
        if cur_defs and len(cur_best) > len(cur_defs) and (dl - time.monotonic()) >= 0.45:
            peb_p = register_aware_pebble_schedule(
                puzzle, cur_defs, best_prog=cur_best,
                time_budget_s=min(1.5, max(0.4, dl - time.monotonic())),
                n_threads=eff_thr,
            )
            if peb_p is not None and len(peb_p) < len(cur_best):
                peb_clean = remove_dead_ops(puzzle, peb_p)
                if verify_program(puzzle, peb_clean).valid and len(peb_clean) < len(cur_best):
                    cur_best = peb_clean
                    winner_tag = f"{winner_tag}+pebble"

        return (
            puzzle.id,
            [inst.to_list() for inst in cur_best],
            len(cur_best),
            {
                "phase": phase_mode,
                "winner": winner_tag,
                "start_len": start_len,
                "new_len": len(cur_best),
                "dt_s": time.monotonic() - t0,
                "cone_windows": int(cone_diag.get("windows_run", 0)),
                "cone_commits": int(cone_diag.get("commits", 0)),
                "rb2_waves": int(rb2_diag.get("waves_run", 0)),
                "gpu_stats": snapshot_gpu_peak_stats(),
            },
        )
    except Exception as exc_p2:
        diag_warn("orch_pass2_worker", f"Pass-2 crashed on {puzzle.id}", exc_p2)
        cur_fallback = [Instruction(*row) for row in inc_lists]
        return puzzle.id, inc_lists, len(cur_fallback), {"phase": phase_mode, "winner": "error", "dt_s": time.monotonic() - t0}
    finally:
        if _ACTIVE_WORKERS_VAL is not None:
            try:
                with _ACTIVE_WORKERS_VAL.get_lock():
                    _ACTIVE_WORKERS_VAL.value = max(0, int(_ACTIVE_WORKERS_VAL.value) - 1)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Main run function
# ---------------------------------------------------------------------------

def _check_environment_fork_safe(*, strict: bool, require_gpu: bool, use_subprocess: bool) -> dict:
    """Validate dependencies/CUDA cleanly in a child subprocess so parent stays fork-safe."""
    if not use_subprocess:
        return check_environment(strict=strict, require_gpu=require_gpu)
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0.endswith(".py") and os.path.exists(argv0) and "ipykernel" not in os.path.basename(argv0).lower():
        cmd = [sys.executable, argv0, "--check-env"] + (["--require-gpu"] if require_gpu else [])
    elif os.path.isdir("src"):
        cmd = [
            sys.executable, "-c",
            f"import json; from src.utils import check_environment; print(json.dumps(check_environment(strict={bool(strict)}, require_gpu={bool(require_gpu)})))",
        ]
    else:
        return check_environment(strict=strict, require_gpu=require_gpu)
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
    total_budget_min: float = 0.0,
    resume_from: Optional[str] = None,
    pass2a_frac: float = 0.53,
    ckpt_interval_s: float = 300.0,
    ckpt_op_step: int = 250,
) -> int:
    """
    Solve all puzzles (`Pass 1` unified cascade, optional `Pass 2A/2B` anytime closers)
    and atomically write verified submission CSV. Returns total instruction count.
    """
    cores = max(1, int(cores))
    multi_fork_gpu = bool(require_gpu and cores > 1 and os.name != "nt")
    if require_gpu:
        if multi_fork_gpu:
            set_gpu_allow_cupy_init(False)
            _check_environment_fork_safe(strict=True, require_gpu=True, use_subprocess=True)
        else:
            check_environment(strict=True, require_gpu=True)

    # Prevent SciPy / OpenBLAS / MKL from spawning oversubscribed threads per worker ONLY when cores > 1
    if cores > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
    puzzles = load_puzzles(puzzles_path)
    puzzle_map = {p.id: p for p in puzzles}
    archived = _load_verified_archive(archive_path, puzzle_map)
    resumed_map = _load_verified_archive(resume_from, puzzle_map) if resume_from else {}
    if resumed_map:
        for pid_r, pr_r in resumed_map.items():
            if pid_r not in archived or len(pr_r) < len(archived[pid_r]):
                archived[pid_r] = pr_r
    skip_pass1 = bool(resumed_map and len(resumed_map) == len(puzzles) and float(total_budget_min) > 0.0)
    total_start = time.monotonic()

    backend_name = "Dual-T4 Saddle-MST + Tree-GBM Hybrid [multi_gpu + DAG/CP-SAT/OpenMP]" if require_gpu else "Python fallback"
    host_total_gb = 0.0
    prof0: dict = {}
    try:
        t0_mem = get_ram_telemetry()
        host_total_gb = float(t0_mem.get("total_gb", 0.0))
        prof0 = get_ram_profile(ram_gb)
        if verbose:
            if require_gpu:
                gpu_line = ""
                try:
                    gpu_line = format_gpu_telemetry_line()
                except Exception:
                    pass
                print(
                    f"Host RAM pre-init: Used {t0_mem['used_gb']:.2f} / {t0_mem['total_gb']:.2f} GB "
                    f"(Avail {t0_mem['avail_gb']:.2f} GB, Proc RSS {t0_mem['proc_rss_gb']:.2f} GB"
                    + (f", PSS {t0_mem.get('proc_pss_gb', 0.0):.2f} GB" if t0_mem.get("proc_pss_gb", 0.0) > 0.0 else "")
                    + f") | Target profile={prof0['mode']} (U_cap={int(prof0['univ_cap']):,}, "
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
            prof_u_cap = int(prof0.get("univ_cap", 740_000_000)) if prof0 else 740_000_000
            avail_sh_gb = float(t0_mem.get("avail_gb", 0.0)) if "t0_mem" in locals() else 0.0
            if len(puzzles) < 40:
                if (isinstance(ram_gb, str) and ram_gb.strip().lower() == "auto") and host_total_gb >= 26.0 and avail_sh_gb >= 20.0:
                    sh_cap = prof_u_cap if host_total_gb >= 40.0 else min(prof_u_cap, 500_000_000)
                else:
                    sh_cap = min(prof_u_cap, 128_000_000 if host_total_gb >= 12.0 else 20_000_000)
            else:
                if (isinstance(ram_gb, str) and ram_gb.strip().lower() == "auto") and host_total_gb >= 26.0 and avail_sh_gb >= 20.0:
                    # Keep ~13 GB CoW U (ht_pow=30) on 31 GB hosts so 4x worker D_local + Dual-T4 pinned zero-copy (~5 GB) never OOM
                    sh_cap = max(prof_u_cap, 740_000_000) if host_total_gb >= 40.0 else min(prof_u_cap, 500_000_000)
                else:
                    sh_cap = (
                        prof_u_cap if host_total_gb >= 40.0
                        else min(
                            prof_u_cap,
                            500_000_000 if avail_sh_gb >= 20.0 else (240_000_000 if avail_sh_gb >= 12.0 else 120_000_000),
                        )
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

    # Pre-compile Dual-T4 NVRTC CUDA kernels serially ONLY in single-process mode
    # (Symmetric Dual-T4 VRAM: no persistent pinned GPU1 lattice in SANTA-100K mode.)
    if require_gpu and (not multi_fork_gpu) and warm_up_cuda_kernels is not None:
        t_wk = time.monotonic()
        n_warmed = warm_up_cuda_kernels()
        if verbose:
            print(f"Pre-compiled CUDA NVRTC kernels serially on {n_warmed} GPU(s) in {time.monotonic() - t_wk:.1f}s.", flush=True)
    try:
        from src.sa_engine import get_sa_clib
        get_sa_clib()
    except Exception as e_sa_init:
        diag_warn("orch_prebuild_sa", "Failed to prebuild C++17 sa_engine", e_sa_init, fatal_in_strict=True)
    # Pure C++17 CPU shared library (no CUDA init): safe to prebuild prior to fork()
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

    # Build arguments for workers (use all host CPUs when solo; avoid oversubscribing when cores > 1 and expand dynamically on tail!)
    host_cpus = multiprocessing.cpu_count() or cores
    sa_threads_w = (
        min(16, max(1, host_cpus)) if cores <= 1
        else min(16, max(1, host_cpus // max(1, min(cores, len(work_puzzles)))))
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
    _rem_tasks_holder: list[object] = [None]
    _solve_start_holder: list[float] = [total_start]

    def _record_result(pid: str, prog: list[Instruction], info_d: dict) -> None:
        nonlocal running_total, total_warns, arch_wins, _univ_bg_logged, _last_log_t, done_work_weight
        rt_v = _rem_tasks_holder[0]
        if rt_v is not None:
            try:
                with rt_v.get_lock():
                    rt_v.value = max(0, int(rt_v.value) - 1)
            except Exception:
                pass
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
                _init_el_log = max(0.0, _solve_start_holder[0] - total_start)
                _solve_el_log = max(0.5, el - _init_el_log)
                if done_work_weight > 0.0 and total_work_weight > done_work_weight:
                    eta_min = (_solve_el_log / done_work_weight) * (total_work_weight - done_work_weight) / 60.0
                else:
                    eta_min = (_solve_el_log / done) * (len(puzzles) - done) / 60.0
                eta_s = f" | ETA {eta_min:.0f}m"
            try:
                write_submission(results, f"{out_path}.ckpt.csv")
            except Exception:
                pass
            mem_s = ""
            tm_ckpt: dict = {}
            try:
                tm_ckpt = get_ram_telemetry()
                mem_s = (
                    f" | RAM Used {tm_ckpt['used_gb']:.2f}/{tm_ckpt['total_gb']:.2f} GB "
                    f"(Avail {tm_ckpt['avail_gb']:.2f} GB, RSS {tm_ckpt['proc_rss_gb']:.2f} GB"
                    + (f", PSS {tm_ckpt.get('proc_pss_gb', 0.0):.2f} GB" if tm_ckpt.get("proc_pss_gb", 0.0) > 0.0 else "")
                    + ")"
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
                        done_weight=done_work_weight,
                        total_weight=total_work_weight,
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
                rem_tasks_val = mp_ctx.Value("i", len(work_puzzles))
                time_mult_val = mp_ctx.Value("d", 1.0)
                _time_mult_holder[0] = time_mult_val
                _rem_tasks_holder[0] = rem_tasks_val
                if multi_fork_gpu:
                    n_cuda = max(1, detect_cuda_devices_safely())
                    gpu_srv_handle = start_gpu_servers(
                        mp_ctx, num_workers=cores, n_gpus=n_cuda, lat_max_nodes=0,
                    )
                    init_reps = gpu_srv_handle.get("init_reports", [])
                    if require_gpu and sum(int(r.get("warm", 0)) for r in init_reps) == 0:
                        stop_gpu_servers(gpu_srv_handle)
                        raise RuntimeError(f"Dual-T4 GPU RPC servers failed CUDA init: {init_reps}")
                    if verbose:
                        for rep_g in init_reps:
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
                        gpu_srv_handle.get("free_mb_arr") if gpu_srv_handle else None,
                        rem_tasks_val,
                        cores,
                    ),
                )
                if _defer_shared_u_build:
                    _u_threads_bg = min(16, max(2, host_cpus))
                    if verbose:
                        print(f"Populating MAP_SHARED Universal U ({_u_threads_bg} threads) on pinned CoW arena...", flush=True)
                    import threading as _sh_threading

                    def _bg_shared_u_populate() -> None:
                        try:
                            _t_ub = time.monotonic()
                            _info_u = populate_shared_univ_arena(n_threads=_u_threads_bg)
                            _univ_bg_res["done"] = (_info_u, time.monotonic() - _t_ub)
                        except Exception as _e_sh:
                            _univ_bg_res["error"] = repr(_e_sh)
                            if verbose:
                                print(f"Warning: MAP_SHARED Universal U populate failed ({_e_sh!r}); continuing.", flush=True)

                    _u_bg_thr = _sh_threading.Thread(target=_bg_shared_u_populate, name="map-shared-u-bg", daemon=True)
                    _u_bg_thr.start()
                    _u_bg_thr.join(timeout=420.0 if len(puzzles) >= 40 else 90.0)
                    if "done" in _univ_bg_res and not _univ_bg_logged:
                        _univ_bg_logged = True
                        if verbose:
                            try:
                                _u_inf, _u_dt = _univ_bg_res["done"]  # type: ignore[misc]
                                _tm_u = get_ram_telemetry()
                                print(
                                    f"MAP_SHARED Universal U ready in {_u_dt:.1f}s: {int(_u_inf.get('univ_size', 0)):,} nodes "
                                    f"({float(_u_inf.get('univ_gb', 0.0)):.2f} GB) | RAM Used {_tm_u['used_gb']:.2f}/{_tm_u['total_gb']:.2f} GB",
                                    flush=True,
                                )
                            except Exception:
                                pass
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
                rem_tasks_val = mp_ctx.Value("i", len(work_puzzles))
                time_mult_val = mp_ctx.Value("d", 1.0)
                _time_mult_holder[0] = time_mult_val
                _rem_tasks_holder[0] = rem_tasks_val
                if win_cap > 0:
                    pool_cm = mp_ctx.Pool(
                        processes=cores,
                        initializer=_init_univ_worker,
                        initargs=(ram_gb, win_cap, 1, active_w_counter, host_cpus, time_mult_val, rem_tasks_val, cores),
                    )
                else:
                    pool_cm = mp_ctx.Pool(processes=cores)
            _solve_start_holder[0] = time.monotonic()
            inc_state_path = f"{out_path}.incumbents.jsonl"
            max_tb_by_pid = {
                p.id: max((t.bit_length() for t in (set(p.targets) - set(p.seeds))), default=0)
                for p in puzzles
            }

            def _build_state_rows(stalls: dict[str, int]) -> list[dict]:
                return [
                    {
                        "id": p.id,
                        "len": len(results[p.id]),
                        "family": audits_by_id[p.id].family,
                        "stall": int(stalls.get(p.id, 0)),
                        "score": round(
                            _puzzle_headroom_score(
                                p.id, len(results[p.id]), p.targets, audits_by_id[p.id].family, stalls.get(p.id, 0),
                            ),
                            3,
                        ),
                    }
                    for p in puzzles if p.id in results
                ]

            def _run_pass2_anytime(pool_obj) -> None:
                tot_bud_s = float(total_budget_min) * 60.0
                if tot_bud_s <= 0.0 or not results:
                    return
                final_margin = min(1200.0 if tot_bud_s >= 7200.0 else 35.0, max(12.0, tot_bud_s * 0.045))
                hard_stop_t = total_start + max(0.0, tot_bud_s - final_margin)
                now_p2 = time.monotonic()
                if now_p2 >= hard_stop_t - 6.0:
                    return
                rem_p2 = hard_stop_t - now_p2
                pass2a_end_t = now_p2 + rem_p2 * max(0.0, min(1.0, float(pass2a_frac)))
                stall_counts: dict[str, int] = {p.id: 0 for p in puzzles}
                if os.path.exists(inc_state_path) and skip_pass1:
                    try:
                        with open(inc_state_path, encoding="utf-8") as sf:
                            for ln in sf:
                                if ln.strip():
                                    r_st = json.loads(ln)
                                    pid_s = str(r_st.get("id") or "")
                                    if pid_s in stall_counts:
                                        stall_counts[pid_s] = int(r_st.get("stall", 0))
                    except Exception:
                        pass

                dirty_pids: set[str] = set()
                ops_saved_ckpt = 0
                ops_saved_tot = 0
                last_ckpt_t = time.monotonic()

                def _maybe_ckpt(force: bool = False) -> None:
                    nonlocal ops_saved_ckpt, last_ckpt_t
                    now_c = time.monotonic()
                    if not dirty_pids and not force:
                        return
                    if force or (now_c - last_ckpt_t) >= float(ckpt_interval_s) or ops_saved_ckpt >= int(ckpt_op_step):
                        dirty_objs = [puzzle_map[pid] for pid in dirty_pids if pid in puzzle_map]
                        _atomic_write_submission(
                            results, out_path,
                            dirty_puzzles=dirty_objs,
                            state_path=inc_state_path,
                            state_records=_build_state_rows(stall_counts),
                        )
                        dirty_pids.clear()
                        ops_saved_ckpt = 0
                        last_ckpt_t = now_c

                if verbose:
                    cur_sum = sum(len(v) for v in results.values())
                    print(
                        f"\n[PASS 2 START] Incumbent={cur_sum:,} ops | Pass 2 budget={rem_p2 / 60.0:.1f}m "
                        f"(2A_split={pass2a_frac * 100:.0f}%, final_gate_margin={final_margin:.0f}s)...",
                        flush=True,
                    )

                def _select_next_task(active_set: set[str], now_t: float) -> Optional[tuple[Puzzle, str, float, float]]:
                    allow_2a = now_t < pass2a_end_t
                    best_2a: Optional[tuple[float, Puzzle]] = None
                    best_2b: Optional[tuple[float, Puzzle]] = None
                    for pz in puzzles:
                        if pz.id in active_set or pz.id not in results:
                            continue
                        cur_l = len(results[pz.id])
                        sc = _puzzle_headroom_score(
                            pz.id, cur_l, pz.targets, audits_by_id[pz.id].family, stall_counts.get(pz.id, 0),
                        )
                        if sc <= 0.25:
                            continue
                        if allow_2a and max_tb_by_pid.get(pz.id, 0) >= 46 and cur_l > int(6.5 * max(1, len(pz.targets))):
                            if best_2a is None or sc > best_2a[0]:
                                best_2a = (sc, pz)
                        if best_2b is None or sc > best_2b[0]:
                            best_2b = (sc, pz)
                    if best_2a is not None:
                        tb_s = min(38.0, max(12.0, hard_stop_t - now_t - 1.0))
                        return best_2a[1], "2A", best_2a[0], tb_s
                    if best_2b is not None:
                        tb_s = min(28.0, max(8.0, hard_stop_t - now_t - 1.0))
                        return best_2b[1], "2B", best_2b[0], tb_s
                    return None

                active_futs: dict[str, tuple[object, str, int]] = {}
                max_inflight = max(1, int(cores)) if pool_obj is not None else 1

                def _consume_done(pid_d: str, p_lists_d: list[list], info_p2: dict, old_l: int) -> None:
                    nonlocal ops_saved_ckpt, ops_saved_tot
                    if info_p2.get("gpu_stats"):
                        merge_gpu_peak_stats(info_p2["gpu_stats"])
                    new_prog = [Instruction(*row) for row in p_lists_d]
                    pz_d = puzzle_map[pid_d]
                    if len(new_prog) < old_l and verify_program(pz_d, new_prog).valid:
                        gain = old_l - len(new_prog)
                        results[pid_d] = new_prog
                        stall_counts[pid_d] = 0
                        dirty_pids.add(pid_d)
                        ops_saved_ckpt += gain
                        ops_saved_tot += gain
                        if verbose:
                            tot_now = sum(len(v) for v in results.values())
                            print(
                                f"  [P2-{info_p2.get('phase', '?')}] {pid_d}: {old_l} -> {len(new_prog)} (-{gain}) "
                                f"[{info_p2.get('winner', '?')}, {info_p2.get('dt_s', 0.0):.1f}s] | total={tot_now:,}",
                                flush=True,
                            )
                    else:
                        stall_counts[pid_d] = stall_counts.get(pid_d, 0) + 1

                if pool_obj is not None:
                    while time.monotonic() < hard_stop_t - 4.0 or active_futs:
                        while len(active_futs) < max_inflight and time.monotonic() < hard_stop_t - 5.0:
                            nxt = _select_next_task(set(active_futs.keys()), time.monotonic())
                            if nxt is None:
                                break
                            pz_n, ph_n, _, tb_n = nxt
                            inc_l_n = len(results[pz_n.id])
                            args_n = (
                                pz_n,
                                [ins.to_list() for ins in results[pz_n.id]],
                                audits_by_id[pz_n.id].family,
                                list(audits_by_id[pz_n.id].latent_hubs or ()),
                                ph_n,
                                tb_n,
                                ram_gb,
                                sa_threads_w,
                                require_gpu,
                            )
                            fut_n = pool_obj.apply_async(_pass2_worker, (args_n,))
                            active_futs[pz_n.id] = (fut_n, ph_n, inc_l_n)
                        if not active_futs:
                            break
                        progressed_any = False
                        for pid_k in list(active_futs.keys()):
                            fut_k, _, old_k = active_futs[pid_k]
                            if fut_k.ready():  # type: ignore[attr-defined]
                                del active_futs[pid_k]
                                pid_res, p_lists_res, _, info_res = fut_k.get(timeout=5.0)  # type: ignore[attr-defined]
                                _consume_done(pid_res, p_lists_res, info_res, old_k)
                                progressed_any = True
                        _maybe_ckpt(force=False)
                        if not progressed_any:
                            time.sleep(0.15)
                else:
                    while time.monotonic() < hard_stop_t - 4.0:
                        nxt = _select_next_task(set(), time.monotonic())
                        if nxt is None:
                            break
                        pz_n, ph_n, _, tb_n = nxt
                        inc_l_n = len(results[pz_n.id])
                        args_n = (
                            pz_n,
                            [ins.to_list() for ins in results[pz_n.id]],
                            audits_by_id[pz_n.id].family,
                            list(audits_by_id[pz_n.id].latent_hubs or ()),
                            ph_n,
                            tb_n,
                            ram_gb,
                            sa_threads_w,
                            require_gpu,
                        )
                        pid_res, p_lists_res, _, info_res = _pass2_worker(args_n)
                        _consume_done(pid_res, p_lists_res, info_res, inc_l_n)
                        _maybe_ckpt(force=False)

                _maybe_ckpt(force=True)
                if verbose:
                    print(
                        f"[PASS 2 END] Total ops saved in Pass 2: -{ops_saved_tot:,} | "
                        f"New total: {sum(len(v) for v in results.values()):,}",
                        flush=True,
                    )

            with pool_cm as pool:
                if skip_pass1:
                    results.update(resumed_map)
                    running_total = sum(len(v) for v in results.values())
                    if verbose:
                        print(
                            f"Resumed {len(results)}/{len(puzzles)} verified puzzles from {resume_from} "
                            f"(total={running_total:,}); jumping straight to Pass 2.",
                            flush=True,
                        )
                else:
                    for pid, prog_lists, _, info_d in pool.imap_unordered(_worker, worker_args, chunksize=1):
                        _record_result(pid, [Instruction(*row) for row in prog_lists], info_d)
                    _atomic_write_submission(
                        results, out_path,
                        state_path=inc_state_path,
                        state_records=_build_state_rows({p.id: 0 for p in puzzles}),
                    )
                if float(total_budget_min) > 0.0:
                    _run_pass2_anytime(pool)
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
        if skip_pass1:
            results.update(resumed_map)
            running_total = sum(len(v) for v in results.values())
        else:
            for puzzle in work_puzzles:
                pid, prog_lists, _, info_d = _worker((puzzle, sa_time, n_starts, ram_gb, verbose, archived.get(puzzle.id), sa_threads_w, require_gpu))
                _record_result(pid, [Instruction(*row) for row in prog_lists], info_d)
            _atomic_write_submission(results, out_path)
        if float(total_budget_min) > 0.0:
            tot_bud_s_1 = float(total_budget_min) * 60.0
            final_margin_1 = min(1200.0 if tot_bud_s_1 >= 7200.0 else 35.0, max(12.0, tot_bud_s_1 * 0.045))
            hard_stop_1 = total_start + max(0.0, tot_bud_s_1 - final_margin_1)
            pass2a_end_1 = time.monotonic() + max(0.0, hard_stop_1 - time.monotonic()) * max(0.0, min(1.0, float(pass2a_frac)))
            stalls_1: dict[str, int] = {p.id: 0 for p in puzzles}
            last_ck1 = time.monotonic()
            while time.monotonic() < hard_stop_1 - 4.0:
                now_1 = time.monotonic()
                max_tb_1 = {p.id: max((t.bit_length() for t in (set(p.targets) - set(p.seeds))), default=0) for p in puzzles}
                cands_1 = []
                for pz in puzzles:
                    sc1 = _puzzle_headroom_score(pz.id, len(results[pz.id]), pz.targets, audits_by_id[pz.id].family, stalls_1[pz.id])
                    if sc1 > 0.25:
                        cands_1.append((sc1, pz))
                if not cands_1:
                    break
                cands_2a_1 = [(sc, pz) for sc, pz in cands_1 if now_1 < pass2a_end_1 and max_tb_1.get(pz.id, 0) >= 46 and len(results[pz.id]) > int(6.5 * max(1, len(pz.targets)))]
                _, pz_pick = max(cands_2a_1 if cands_2a_1 else cands_1, key=lambda it: it[0])
                ph_pick = "2A" if cands_2a_1 else "2B"
                tb_pick = min(30.0 if ph_pick == "2A" else 24.0, max(8.0, hard_stop_1 - now_1 - 1.0))
                pid_r, pl_r, _, info_r = _pass2_worker((
                    pz_pick, [ins.to_list() for ins in results[pz_pick.id]],
                    audits_by_id[pz_pick.id].family, list(audits_by_id[pz_pick.id].latent_hubs or ()),
                    ph_pick, tb_pick, ram_gb, sa_threads_w, require_gpu,
                ))
                np_r = [Instruction(*row) for row in pl_r]
                if len(np_r) < len(results[pid_r]) and verify_program(pz_pick, np_r).valid:
                    results[pid_r] = np_r
                    stalls_1[pid_r] = 0
                else:
                    stalls_1[pid_r] += 1
                if (time.monotonic() - last_ck1) >= float(ckpt_interval_s):
                    _atomic_write_submission(results, out_path)
                    last_ck1 = time.monotonic()

    # Final atomic write + cleanup + independent replay verification gate
    _atomic_write_submission(results, out_path)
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
        _atomic_write_submission(merged, archive_path)

    total = sum(len(v) for v in results.values())
    if float(total_budget_min) > 0.0:
        from src.verifier import replay_submission
        rep_total = replay_submission(puzzles_path, out_path)
        assert rep_total == total, f"[FINAL GATE] replay_submission mismatch: {rep_total} vs {total}"
        if verbose:
            f_bytes = os.path.getsize(out_path)
            print(f"[FINAL GATE] Verified {len(results)}/{len(puzzles)} puzzles cleanly ({rep_total:,} ops, {f_bytes:,} bytes).", flush=True)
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
            tm_end = get_ram_telemetry()
            ram_end_s = (
                f"Host RAM Used {tm_end['used_gb']:.2f}/{tm_end['total_gb']:.2f} GB "
                f"(Avail {tm_end['avail_gb']:.2f} GB, RSS {tm_end['proc_rss_gb']:.2f} GB"
                + (f", PSS {tm_end.get('proc_pss_gb', 0.0):.2f} GB" if tm_end.get("proc_pss_gb", 0.0) > 0.0 else "")
                + ")"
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
                done_weight=done_work_weight,
                total_weight=total_work_weight,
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
    parser.add_argument("--resume-from", default=None, help="Optional verified submission CSV to resume straight into Pass 2")
    parser.add_argument("--total-budget-min", type=float, default=0.0, help="Total anytime session budget in minutes (e.g. 520 for Kaggle 9h Pass 1 + Pass 2)")
    parser.add_argument("--pass2a-frac", type=float, default=0.53, help="Fraction of Pass-2 budget allocated to RB-SMitM v2 (Pass 2A) vs GPU-CONE-LNS (Pass 2B)")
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
    if args.resume_from:
        print(f"  Resume CSV     : {args.resume_from}")
    if args.total_budget_min > 0:
        print(f"  Anytime budget : {args.total_budget_min:.1f} min (Pass 2A frac={args.pass2a_frac:.2f})")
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
        total_budget_min=args.total_budget_min,
        resume_from=args.resume_from,
        pass2a_frac=args.pass2a_frac,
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
