#!/usr/bin/env python3
"""
ablation_suite.py
Kaggle Dual-T4 GPU & High-RAM Comprehensive Algorithm Ablation, Subphase Profiler,
and Bottleneck Analyzer for Santa 2026 (The Elf Calculator).

Runs in cleanly isolated subprocess phases so Linux `fork()` CoW workers and
Dedicated Dual-T4 CUDA Server Processes never share a polluted CUDA context:
  - `--phase select`     : Audit all puzzles across all 5 families and build a
                           hard-stratified benchmark CSV (`bench_puzzles.csv`, >=10 puzzles).
  - `--phase algorithms` : Initialize full Host RAM Universal `U`, compile CUDA kernels,
                           pin Persistent GPU1 Lattice, benchmark all algorithm alternatives
                           with live subphase/VRAM/RAM/attribution logs.
  - `--phase pipeline`   : Run one named end-to-end 4x CoW + Dual-T4 GPU Server preset
                           (`P1_PROD_DEFAULT` .. `P4_MAX_HW_SADDLE`) in a fresh process.
  - `--phase analyze`    : Aggregate all CSV/JSONL traces into a comprehensive Gap,
                           Bottleneck, Marginal-Delta, Hardware, and 1000-puzzle ETA report.
"""
from __future__ import annotations

import argparse
import csv
try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]
import gc
import json
import math
import multiprocessing
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from typing import Any, Callable, Optional

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import submit  # noqa: E402


FAMILIES = ("independent", "mixed", "shared", "multiplicative", "tiny")

CANONICAL_HARD_IDS = (
    "scored_0183",
    "scored_0129",
    "scored_0269",
    "scored_0932",
    "scored_0453",
    "scored_0001",
    "scored_0003",
)

SUBPHASE_TARGETS = (
    "DictEngine.__init__",
    "DictEngine.discover_bidir_hubs",
    "DictEngine.discover_shared_muls",
    "DictEngine.discover_steiner_bridges",
    "_solve_u_mode",
    "_build_steiner_plan",
    "_build_gpu_seed_recipes",
    "_discover_latent_roots",
    "_mine_lll_target_relations",
    "_discover_joint_trunks_and_anchors",
    "_precompute_smooth_bpe",
    "_target_mst_order",
    "_synthesize_best_marginal",
    "_collect_target_pair_bridges",
    "_compress_private_glue_hubs",
    "_prune_dag_local",
    "_solve_hypergraph_milp",
    "_milp_polish",
    "find_gauss_bridge_recipes",
    "find_lattice_3target_recipes",
    "find_cluster_vtree_recipes",
    "_ml_multi_route_beam_search",
    "_ordering_beam_synthesis",
    "_joint_cluster_beam",
    "macro_range_decision_tree",
    "_egraph_rewrite_pass",
    "_window_hypergraph_lns",
    "setwalk_optimize_defs",
    "_hypergraph_colgen",
    "_generate_diverse_trace_portfolio",
    "_superopt_windows",
    "compile_dag",
    "sa_optimize_topo_schedule",
    "solve_value_beam",
    "solve_value_beam_defs",
    "exact_window_superopt_steps",
    "_solve_recombine_cpsat",
    "_solve_hypergraph_cover",
    "_windowed_cross_trace_milp",
    "recombine_variants",
    "_compile_fast_then_full",
    "postprocess",
    "knockout_program",
    "slack_anneal_program",
    "rb_smitm_solve_puzzle",
    "rb_smitm_rolling_absorb",
    "gpu_cone_lns_polish",
    "joint_spine_compress",
    "register_aware_pebble_schedule",
    "mid40b_peel_gpu",
    "strip_seed_divisors_peel",
    "peel_delta_poly_power",
    "run_stage1b_peeling_cascade",
    "solve_multiplicative_rational_trunks",
    "solve_shared_bilinear_trunks",
    "solve_mixed_peeling_hybrid",
)

ALGO_CSV_FIELDS = [
    "puzzle_id",
    "family",
    "cls_label",
    "n_targets",
    "vl_bits",
    "stage_group",
    "algo_name",
    "status",
    "valid",
    "len",
    "defs_len",
    "spills",
    "delta_bin",
    "pct_vs_bin",
    "delta_best",
    "dt_s",
    "shared_hub",
    "target_leaf",
    "dict_anc",
    "glue",
    "remat",
    "make_one",
    "ram_used_gb",
    "ram_avail_gb",
    "proc_rss_gb",
    "proc_pss_gb",
    "gpu0_used_mb",
    "gpu0_peak_mb",
    "gpu0_util_pct",
    "gpu1_used_mb",
    "gpu1_peak_mb",
    "gpu1_util_pct",
    "extra_json",
]

SUBPHASE_CSV_FIELDS = [
    "puzzle_id",
    "family",
    "algo_name",
    "subphase",
    "calls",
    "dt_inc_s",
    "dt_self_s",
    "pct_of_algo",
]

PIPELINE_CSV_FIELDS = [
    "preset",
    "n_puzzles",
    "valid_count",
    "total_ops",
    "total_vs_bin_pct",
    "est_1000p_ops",
    "wall_s",
    "init_s",
    "solve_s",
    "proj_weighted_min",
    "proj_linear_min",
    "kaggle_margin_weighted_min",
    "ram_used_gb",
    "ram_total_gb",
    "ram_rss_gb",
    "gpu0_peak_mb",
    "gpu1_peak_mb",
    "total_spills",
    "total_remat",
    "total_hub",
    "total_leaf",
    "saddle_waves",
    "saddle_commits",
    "wins_json",
    "stage_times_json",
]

GPU_AUDIT_CSV_FIELDS = [
    "puzzle_id",
    "algo_name",
    "kind",
    "dev_id",
    "ts",
    "fields_json",
]


# ---------------------------------------------------------------------------
# Telemetry, CSV & GPU Pool Helpers
# ---------------------------------------------------------------------------

_PA_LOG_LOCK: Any = None
_PA_WORKER_CTX: dict[str, Any] = {}


def _emit_log(msg: str) -> None:
    lk = _PA_LOG_LOCK
    if lk is not None:
        with lk:
            print(msg, flush=True)
    else:
        print(msg, flush=True)


def _load_cfg(workdir: str) -> dict[str, Any]:
    default_cfg: dict[str, Any] = {
        "mode": "fast_audit",
        "include_canonical": True,
        "presets": [
            "P5_SANTA100K_PASS1",
        ],
        "puzzles_path": None,
        "puzzles_filter": None,
        "resume_algorithms": False,
        "sa_threads": 0,
        "u_cap": None,
        "workers": 0,
    }
    for cfg_name in ("ablation_cfg.json", "ablation_config.json"):
        cfg_path = os.path.join(workdir, cfg_name)
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, encoding="utf-8") as f:
                    user_cfg = json.load(f)
                if isinstance(user_cfg, dict):
                    default_cfg.update(user_cfg)
            except Exception as exc:
                print(f"[warn] Could not read {cfg_path}: {exc!r}; using defaults.", flush=True)
    return default_cfg


def _flush_gpu_audit(audit_csv: str, puzzle_id: str, algo_name: str, *, print_summary: bool = True) -> list[dict[str, Any]]:
    """Drain internal GPU telemetry events, persist CSV rows, and print step-by-step GPU logs."""
    drain_fn = getattr(submit, "drain_gpu_audit", None)
    if not callable(drain_fn):
        return []
    events = drain_fn()
    if not events:
        return []
    for ev in events:
        fields = {k: v for k, v in ev.items() if k not in ("kind", "dev_id", "ts")}
        _append_csv_row(
            audit_csv,
            GPU_AUDIT_CSV_FIELDS,
            {
                "puzzle_id": puzzle_id,
                "algo_name": algo_name,
                "kind": ev.get("kind", ""),
                "dev_id": ev.get("dev_id", 0),
                "ts": ev.get("ts", 0.0),
                "fields_json": json.dumps(fields),
            },
        )
    if print_summary:
        # Summarize cleanly per probe cycle & wave under atomic log lock
        by_dev_buf: dict[int, dict[str, Any]] = {}
        out_lines: list[str] = []
        pfx = f"[{puzzle_id}] " if (_PA_LOG_LOCK is not None and puzzle_id != "__init__") else ""
        for ev in events:
            kd = ev.get("kind", "")
            dv = int(ev.get("dev_id", 0))
            if kd == "lat_build":
                out_lines.append(
                    f"{pfx}    [GPU_AUDIT lat_build dev={dv}] n_dict={ev.get('n_dict', 0):,} ht_pow={ev.get('ht_pow')} dt={ev.get('dt_s')}s"
                )
            elif kd == "lat_probe":
                out_lines.append(
                    f"{pfx}    [GPU_AUDIT lat_probe dev={dv}] tgts={ev.get('targets_n', 0)} hits={ev.get('hits', 0)} dt={ev.get('dt_s')}s"
                )
            elif kd in ("probe_init", "probe_bfs", "probe_sort_y"):
                rec = by_dev_buf.setdefault(dv, {})
                rec.update(ev)
            elif kd == "probe_kernels":
                rec = by_dev_buf.pop(dv, {})
                out_lines.append(
                    f"{pfx}    [GPU_AUDIT {algo_name} dev={dv}] "
                    f"ht={rec.get('ht_pow', '?')} cap={rec.get('max_n_native', 0):,} "
                    f"dict={rec.get('n_dict', 0):,} ({rec.get('load_pct', 0)}%) zc={rec.get('zero_copy')} | "
                    f"bfs={rec.get('dt_s', 0)}s sort={rec.get('dt_sort_s', 0)}s "
                    f"y({rec.get('n_y', 0):,})={rec.get('dt_y_s', 0)}s free={rec.get('free_mb', 0)}MB\n"
                    f"{pfx}      kernels(nq={ev.get('n_q', 0)} chunks={ev.get('q_chunks', 0)}): "
                    f"dense={ev.get('dt_dense_s', 0)}s(+{ev.get('hits_dense', 0)}h) "
                    f"s1={ev.get('dt_s1_s', 0)}s(+{ev.get('hits_s1', 0)}h) "
                    f"near={ev.get('dt_near_s', 0)}s qnear={ev.get('dt_qnear_s', 0)}s(+{ev.get('hits_qnear', 0)}h) "
                    f"tp={ev.get('dt_tp_s', 0)}s({ev.get('tp_edges', 0)}e/{ev.get('hubs', 0)}hb) "
                    f"hops={ev.get('dt_hops_s', 0)}s(+{ev.get('hits_hop', 0)}h) "
                    f"kbk={ev.get('dt_kback_s', 0)}s(+{ev.get('hits_kback', 0)}h) "
                    f"hbk={ev.get('dt_hback_s', 0)}s(nb={ev.get('hb_n_b', 0):,},+{ev.get('hits_hback', 0)}h) "
                    f"r2={ev.get('dt_r2_s', 0)}s -> tot={ev.get('total_hits', 0)}h"
                )
            elif kd == "suffix_cones":
                out_lines.append(
                    f"{pfx}    [GPU_AUDIT suffix_cones dev={dv}] tgts={ev.get('n_tgt', 0)} "
                    f"sf={ev.get('n_sf', 0):,} inv={ev.get('n_inv', 0):,} dt={ev.get('dt_s', 0)}s -> "
                    f"hits={ev.get('hits', 0)} edges={ev.get('edges', 0)}"
                )
            elif kd == "idle_vram_check":
                if (not ev.get("ok", True)) or ev.get("fn") in ("rb_smitm_wave", "gpu_cone_wave"):
                    out_lines.append(
                        f"{pfx}    [GPU_IDLE_VRAM dev={dv} fn={ev.get('fn')}] "
                        f"free={ev.get('free_gb')}GB used={ev.get('used_mb')}MB ok={ev.get('ok')}"
                    )
            elif kd == "idle_vram_warn":
                out_lines.append(
                    f"{pfx}    [GPU_IDLE_WARN dev={dv} fn={ev.get('fn')}] "
                    f"ctx_used={ev.get('ctx_used_mb')}MB pool_used={ev.get('pool_used_mb')}MB"
                )
            elif kd == "wave_summary":
                out_lines.append(
                    f"{pfx}    [GPU_WAVE {ev.get('puzzle_id')} w={ev.get('wave')}] "
                    f"s2={ev.get('eff_s2', 0)//1_000_000}M y={ev.get('eff_y', 0)//1024}k q={ev.get('n_queries', 0)} | "
                    f"gpu={ev.get('dt_gpu_s', 0)}s suf={ev.get('dt_suf_s', 0)}s({ev.get('suf_hits', 0)}h) "
                    f"cpu={ev.get('dt_cpu_s', 0)}s | edges={ev.get('edges_after', 0)} best={ev.get('best_len')} "
                    f"commit={ev.get('committed')} stop={ev.get('early_stop')}"
                )
        if out_lines:
            _emit_log("\n".join(out_lines))
    return events


def _write_csv_header_if_needed(path: str, fields: list[str]) -> None:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()


def _append_csv_row(path: str, fields: list[str], row: dict[str, Any]) -> None:
    clean_row = {k: row.get(k, "") for k in fields}
    with open(path, "a+", newline="", encoding="utf-8") as f:
        if fcntl is not None:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            except Exception:
                pass
        try:
            f.seek(0, os.SEEK_END)
            if f.tell() == 0:
                csv.DictWriter(f, fieldnames=fields).writeheader()
            csv.DictWriter(f, fieldnames=fields).writerow(clean_row)
            f.flush()
        finally:
            if fcntl is not None:
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass


def _read_csv_rows(path: str) -> list[dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _bit_tier(p: submit.Puzzle) -> str:
    """Classify a puzzle into comparable target bit-width strata for 1,000-puzzle projection."""
    if p.value_limit < 40:
        return "tiny"
    seeds_s = set(p.seeds)
    max_b = max((t.bit_length() for t in p.targets if t not in seeds_s), default=0)
    if max_b <= 34:
        return "<=34b"
    if max_b <= 46:
        return "35..46b"
    if max_b <= 53:
        return "47..53b"
    return "54..60b"


def _fine_bit_tier(p: submit.Puzzle) -> str:
    """Classify a puzzle by solver pipeline stage tier (`<=12b`, `13..32b`, `33..45b`, `46..53b`, `54..64b`)."""
    seeds_s = set(p.seeds)
    max_b = max((t.bit_length() for t in p.targets if t not in seeds_s), default=0)
    if p.value_limit < 40 or max_b <= 12:
        return "<=12b"
    if max_b <= 32:
        return "13..32b"
    if max_b <= 45:
        return "33..45b"
    if max_b <= 53:
        return "46..53b"
    return "54..64b"


def _seed_bucket(p: submit.Puzzle) -> str:
    n = len(p.seeds)
    if n <= 1:
        return "1_seed"
    if n == 2:
        return "2_seeds"
    return "3+_seeds"


def _verify_submission_detailed(
    puzzles_csv: str,
    sub_csv: str,
    meta: Optional[dict[str, Any]] = None,
    *,
    pipe_rows: Optional[list[dict[str, Any]]] = None,
    report_csv: Optional[str] = None,
    summary_json: Optional[str] = None,
    strict: bool = True,
    label: str = "SUBMISSION",
) -> dict[str, Any]:
    """Verify every submission row (`verify_program` + `replay_submission` + registers/ops/spills) across all families and types."""
    puzzles = submit.load_puzzles(puzzles_csv)
    by_id = {p.id: p for p in puzzles}
    if not os.path.exists(sub_csv):
        raise FileNotFoundError(f"Submission CSV not found: {sub_csv}")

    raw_rows: dict[str, str] = {}
    dup_ids: list[str] = []
    with open(sub_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "id" not in reader.fieldnames or "program" not in reader.fieldnames:
            raise ValueError(f"Submission CSV {sub_csv} missing required columns ['id', 'program']: {reader.fieldnames}")
        for row in reader:
            pid = str(row.get("id") or "")
            if pid in raw_rows:
                dup_ids.append(pid)
            raw_rows[pid] = str(row.get("program") or "")

    missing_ids = sorted(set(by_id.keys()) - set(raw_rows.keys()))
    extra_ids = sorted(set(raw_rows.keys()) - set(by_id.keys()))
    trace_by_pid = {str(r.get("puzzle_id") or ""): r for r in (pipe_rows or ()) if r.get("puzzle_id")}
    meta_puzzles = (meta or {}).get("puzzles") or (meta or {}).get("pipeline_puzzles") or {}

    allowed_ops = {"+", "-", "*", "/"}
    report_rows: list[dict[str, Any]] = []
    invalid_items: list[dict[str, str]] = []

    def _agg_bucket() -> dict[str, Any]:
        return {"n": 0, "valid": 0, "invalid": 0, "ops": 0, "bin_ops": 0, "spills": 0, "defs_ops": 0}

    by_family: dict[str, dict[str, Any]] = defaultdict(_agg_bucket)
    by_bit_tier: dict[str, dict[str, Any]] = defaultdict(_agg_bucket)
    by_fine_tier: dict[str, dict[str, Any]] = defaultdict(_agg_bucket)
    by_cls: dict[str, dict[str, Any]] = defaultdict(_agg_bucket)
    by_seed_bkt: dict[str, dict[str, Any]] = defaultdict(_agg_bucket)
    winners: Counter[str] = Counter()

    valid_ops_sum = 0
    total_spills = 0
    total_bin = 0

    for pz in puzzles:
        pm = meta_puzzles.get(pz.id) or {}
        tr_r = trace_by_pid.get(pz.id) or {}
        fam = str(tr_r.get("family") or pm.get("family") or submit.audit_puzzle_latent_structure(pz).family)
        cls_lbl = str(pm.get("cls_label") or submit.classify(pz).name)
        b_tier = str(pm.get("bit_tier") or _bit_tier(pz))
        f_tier = _fine_bit_tier(pz)
        s_bkt = _seed_bucket(pz)
        seeds_s = set(pz.seeds)
        max_tb = max((t.bit_length() for t in pz.targets if t not in seeds_s), default=0)
        vl_b = pz.value_limit.bit_length()
        max_tgt = max(pz.targets or [1])
        vl_ratio = round(float(pz.value_limit) / float(max(1, max_tgt)), 3)
        winner = str(tr_r.get("winner") or "")
        if winner:
            winners[winner] += 1

        bin_len = int(pm.get("bin_len") or -1)
        if bin_len <= 0:
            try:
                bp = submit.binary_shared_solve(pz)
                if submit.verify_program(pz, bp).valid:
                    bin_len = len(bp)
            except Exception:
                bin_len = -1

        raw_prog = raw_rows.get(pz.id, "")
        valid = False
        err_msg = ""
        plen = 0
        dlen = 0
        spills = 0
        max_reg_used = -1

        if pz.id not in raw_rows:
            err_msg = "missing_id"
        else:
            try:
                prog = submit.program_from_json(raw_prog)
                for ins in prog:
                    if ins.op not in allowed_ops:
                        raise ValueError(f"illegal_op:{ins.op}")
                    if not (0 <= ins.src1 < pz.registers and 0 <= ins.src2 < pz.registers and 0 <= ins.dst < pz.registers):
                        raise ValueError(f"reg_oob:{ins}")
                    max_reg_used = max(max_reg_used, ins.src1, ins.src2, ins.dst)
                vr = submit.verify_program(pz, prog)
                valid = bool(vr.valid)
                if valid:
                    plen = len(prog)
                    dlen, spills = _safe_defs_len(pz, prog)
                else:
                    err_msg = str(vr.error or "verify_failed")
            except Exception as exc:
                valid = False
                err_msg = f"{type(exc).__name__}: {exc}"

        if not valid:
            invalid_items.append({"id": pz.id, "family": fam, "fine_tier": f_tier, "error": err_msg})
        else:
            valid_ops_sum += plen
            total_spills += spills

        if bin_len > 0:
            total_bin += bin_len

        for grp_map, key in (
            (by_family, fam),
            (by_bit_tier, b_tier),
            (by_fine_tier, f_tier),
            (by_cls, cls_lbl),
            (by_seed_bkt, s_bkt),
        ):
            rec = grp_map[key]
            rec["n"] += 1
            if valid:
                rec["valid"] += 1
                rec["ops"] += plen
                rec["spills"] += spills
                rec["defs_ops"] += dlen
            else:
                rec["invalid"] += 1
            if bin_len > 0:
                rec["bin_ops"] += bin_len

        delta_bin = (plen - bin_len) if (valid and bin_len > 0) else ""
        pct_vs_bin = round(100.0 * (plen - bin_len) / float(bin_len), 2) if (valid and bin_len > 0) else ""
        report_rows.append({
            "id": pz.id,
            "family": fam,
            "cls_label": cls_lbl,
            "bit_tier": b_tier,
            "fine_tier": f_tier,
            "seed_bucket": s_bkt,
            "n_seeds": len(pz.seeds),
            "n_targets": len(set(pz.targets) - seeds_s),
            "max_bits": max_tb,
            "vl_bits": vl_b,
            "vl_ratio": vl_ratio,
            "valid": int(valid),
            "error": err_msg,
            "ops": plen if valid else "",
            "defs_len": dlen if valid else "",
            "spills": spills if valid else "",
            "bin_len": bin_len if bin_len > 0 else "",
            "delta_bin": delta_bin,
            "pct_vs_bin": pct_vs_bin,
            "max_reg_used": max_reg_used if valid else "",
            "winner": winner,
        })

    replay_ops = -1
    replay_err = ""
    if not invalid_items and not missing_ids and not extra_ids and not dup_ids:
        try:
            replay_ops = int(submit.replay_submission(puzzles_csv, sub_csv))
        except Exception as exc_r:
            replay_err = f"{type(exc_r).__name__}: {exc_r}"

    def _finalize_group(gmap: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for k, v in sorted(gmap.items()):
            pct = round(100.0 * (v["ops"] - v["bin_ops"]) / float(v["bin_ops"]), 2) if (v["bin_ops"] > 0 and v["valid"] == v["n"]) else None
            out[k] = {**v, "vs_bin_pct": pct, "pass": (v["valid"] == v["n"] and v["n"] > 0)}
        return out

    all_passed = (
        len(invalid_items) == 0
        and len(missing_ids) == 0
        and len(extra_ids) == 0
        and len(dup_ids) == 0
        and not replay_err
        and replay_ops == valid_ops_sum
    )
    coverage = {
        "families_tested": sorted(by_family.keys()),
        "families_expected": list(FAMILIES),
        "all_families_covered": set(FAMILIES).issubset(set(by_family.keys())),
        "cls_tested": sorted(by_cls.keys()),
        "all_cls_covered": {"TINY", "SMOOTH", "CLUSTERED", "GENERIC"}.issubset(set(by_cls.keys())),
        "fine_tiers_tested": sorted(by_fine_tier.keys()),
        "all_fine_tiers_covered": {"<=12b", "13..32b", "33..45b", "46..53b", "54..64b"}.issubset(set(by_fine_tier.keys())),
        "seed_buckets_tested": sorted(by_seed_bkt.keys()),
    }
    summary = {
        "label": label,
        "puzzles_csv": puzzles_csv,
        "sub_csv": sub_csv,
        "n_puzzles": len(puzzles),
        "valid_count": len(puzzles) - len(invalid_items),
        "invalid_count": len(invalid_items),
        "missing_ids": missing_ids,
        "extra_ids": extra_ids,
        "dup_ids": dup_ids,
        "total_ops": valid_ops_sum,
        "replay_ops": replay_ops,
        "replay_error": replay_err,
        "total_bin_ops": total_bin,
        "vs_bin_pct": round(100.0 * (valid_ops_sum - total_bin) / float(total_bin), 2) if total_bin > 0 else None,
        "total_spills": total_spills,
        "all_passed": all_passed,
        "invalid_items": invalid_items[:20],
        "coverage": coverage,
        "by_family": _finalize_group(by_family),
        "by_fine_tier": _finalize_group(by_fine_tier),
        "by_bit_tier": _finalize_group(by_bit_tier),
        "by_cls": _finalize_group(by_cls),
        "by_seed_bucket": _finalize_group(by_seed_bkt),
        "winners": dict(winners),
    }

    if report_csv and report_rows:
        os.makedirs(os.path.dirname(os.path.abspath(report_csv)), exist_ok=True)
        with open(report_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(report_rows[0].keys()))
            w.writeheader()
            w.writerows(report_rows)
    if summary_json:
        os.makedirs(os.path.dirname(os.path.abspath(summary_json)), exist_ok=True)
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print(
        f"\n[VERIFY {label}] valid={summary['valid_count']}/{summary['n_puzzles']} | "
        f"ops={valid_ops_sum:,} (replay={replay_ops:,}, vsBin={summary['vs_bin_pct']}%) | "
        f"spills={total_spills} | PASS={all_passed}",
        flush=True,
    )
    print(f"  Coverage: families={coverage['families_tested']} (all={coverage['all_families_covered']}) | "
          f"cls={coverage['cls_tested']} (all={coverage['all_cls_covered']}) | "
          f"tiers={coverage['fine_tiers_tested']} (all={coverage['all_fine_tiers_covered']})", flush=True)
    for sec_title, sec_dict in (
        ("By Family", summary["by_family"]),
        ("By Fine Bit-Tier", summary["by_fine_tier"]),
        ("By Classify Type", summary["by_cls"]),
    ):
        line_parts = []
        for k, s in sec_dict.items():
            pct_s = f"{s['vs_bin_pct']:+.1f}%" if s["vs_bin_pct"] is not None else "n/a"
            line_parts.append(f"{k}:{s['valid']}/{s['n']}({s['ops']}op,{pct_s},sp={s['spills']})")
        print(f"  {sec_title:<18}: " + " | ".join(line_parts), flush=True)

    if strict and not all_passed:
        raise AssertionError(
            f"Solution verification FAILED on {label}: invalid={invalid_items[:5]} "
            f"missing={missing_ids[:5]} extra={extra_ids[:5]} dup={dup_ids[:5]} "
            f"replay={replay_ops} vs ops={valid_ops_sum} err={replay_err}"
        )
    return summary


def _project_1000p_from_pairs(
    pid_to_len: dict[str, int],
    pid_to_fam: dict[str, str],
    pid_to_bin: dict[str, int],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Compute (family, bit-tier)-stratified 1,000-puzzle op projection vs 120k and 100k targets."""
    sample_pids = [pid for pid, bv in pid_to_bin.items() if bv and bv > 0]
    if not sample_pids:
        return {
            "cov_n": 0,
            "sample_n": 0,
            "est_1000p": 0,
            "vs_bin_pct": 0.0,
            "delta_120k": 0,
            "delta_100k": 0,
            "crosses_120k": False,
        }
    cov_n = sum(1 for pid in sample_pids if pid_to_len.get(pid, -1) > 0)
    eff_by_pid = {
        pid: (pid_to_len[pid] if pid_to_len.get(pid, -1) > 0 else pid_to_bin[pid])
        for pid in sample_pids
    }
    bin_sum_s = sum(pid_to_bin[pid] for pid in sample_pids)
    eff_sum_s = sum(eff_by_pid[pid] for pid in sample_pids)
    overall_ratio = eff_sum_s / float(max(1, bin_sum_s))

    p_meta_all = meta.get("puzzles") or {}
    p_pipe_all = meta.get("pipeline_puzzles") or {}
    pid_to_tier: dict[str, str] = {}
    for pid in sample_pids:
        inf = p_meta_all.get(pid) or p_pipe_all.get(pid) or {}
        if inf.get("bit_tier"):
            pid_to_tier[pid] = str(inf["bit_tier"])
        else:
            fam_p = pid_to_fam.get(pid, str(inf.get("family") or "?"))
            mb = int(inf.get("max_bits") or 0)
            vlb = int(inf.get("vl_bits") or 0)
            if fam_p == "tiny" or (0 < vlb < 6 and mb <= 5):
                pid_to_tier[pid] = "tiny"
            elif 0 < mb <= 34:
                pid_to_tier[pid] = "<=34b"
            elif 0 < mb <= 46:
                pid_to_tier[pid] = "35..46b"
            elif 0 < mb <= 53:
                pid_to_tier[pid] = "47..53b"
            elif mb > 53:
                pid_to_tier[pid] = "54..60b"
            else:
                pid_to_tier[pid] = "?"

    ft_bin_all = meta.get("family_tier_binary_sums") or {}
    fam_bin_all = meta.get("family_binary_sums") or {}
    ds_n = int(meta.get("dataset_n_puzzles") or 0) or sum((meta.get("family_counts_all") or {}).values()) or 1000
    scale_1000 = 1000.0 / float(max(1, ds_n))

    low_tiers = {"<=34b", "35..46b"}
    high_tiers = {"47..53b", "54..60b"}
    fam_bin_s: Counter[str] = Counter()
    fam_eff_s: Counter[str] = Counter()
    tier_bin_s: Counter[str] = Counter()
    tier_eff_s: Counter[str] = Counter()
    ft_bin_s: Counter[str] = Counter()
    ft_eff_s: Counter[str] = Counter()
    fam_grp_bin: Counter[str] = Counter()
    fam_grp_eff: Counter[str] = Counter()
    for pid in sample_pids:
        fam = pid_to_fam.get(pid, "?")
        tier = pid_to_tier.get(pid, "?")
        bv = pid_to_bin[pid]
        ev = eff_by_pid[pid]
        fam_bin_s[fam] += bv
        fam_eff_s[fam] += ev
        tier_bin_s[tier] += bv
        tier_eff_s[tier] += ev
        ft_bin_s[f"{fam}|{tier}"] += bv
        ft_eff_s[f"{fam}|{tier}"] += ev
        grp = "low" if tier in low_tiers else ("high" if tier in high_tiers else tier)
        fam_grp_bin[f"{fam}|{grp}"] += bv
        fam_grp_eff[f"{fam}|{grp}"] += ev

    if ft_bin_all and any(t != "?" for t in pid_to_tier.values()):
        proj_ds = 0.0
        for ft_key, ds_ftb in ft_bin_all.items():
            fam, _, tier = ft_key.partition("|")
            grp = "low" if tier in low_tiers else ("high" if tier in high_tiers else tier)
            if ft_bin_s[ft_key] > 0:
                r_k = ft_eff_s[ft_key] / float(ft_bin_s[ft_key])
            elif tier_bin_s[tier] > 0 and fam_grp_bin[f"{fam}|{grp}"] > 0:
                r_k = 0.5 * (tier_eff_s[tier] / float(tier_bin_s[tier])) + 0.5 * (fam_grp_eff[f"{fam}|{grp}"] / float(fam_grp_bin[f"{fam}|{grp}"]))
            elif tier_bin_s[tier] > 0:
                r_k = tier_eff_s[tier] / float(tier_bin_s[tier])
            elif fam_grp_bin[f"{fam}|{grp}"] > 0:
                r_k = fam_grp_eff[f"{fam}|{grp}"] / float(fam_grp_bin[f"{fam}|{grp}"])
            elif fam_bin_s[fam] > 0:
                r_k = fam_eff_s[fam] / float(fam_bin_s[fam])
            else:
                r_k = overall_ratio
            proj_ds += float(ds_ftb) * r_k
        est_1000p = int(round(proj_ds * scale_1000))
    elif fam_bin_all:
        proj_ds = 0.0
        for fam, ds_fb in fam_bin_all.items():
            r_fam = (fam_eff_s[fam] / float(fam_bin_s[fam])) if fam_bin_s[fam] > 0 else overall_ratio
            proj_ds += float(ds_fb) * r_fam
        est_1000p = int(round(proj_ds * scale_1000))
    else:
        ds_bin = int(meta.get("dataset_binary_sum") or 0) or int(round(bin_sum_s * (1000.0 / float(len(sample_pids)))))
        est_1000p = int(round(overall_ratio * float(ds_bin) * scale_1000))

    return {
        "cov_n": cov_n,
        "sample_n": len(sample_pids),
        "est_1000p": est_1000p,
        "vs_bin_pct": round(100.0 * (overall_ratio - 1.0), 2),
        "delta_120k": est_1000p - 120_000,
        "delta_100k": est_1000p - 100_000,
        "crosses_120k": (cov_n > 0 and est_1000p <= 120_000),
    }


def _snapshot_hw() -> dict[str, Any]:
    ram = {}
    gpu = {}
    try:
        ram = submit.get_ram_telemetry()
    except Exception:
        ram = {"total_gb": 0.0, "used_gb": 0.0, "avail_gb": 0.0, "proc_rss_gb": 0.0, "proc_pss_gb": 0.0}
    try:
        gpu = submit.get_gpu_telemetry()
    except Exception:
        gpu = {"gpus": []}

    g_list = gpu.get("gpus") or []
    g0 = next((g for g in g_list if int(g.get("id", -1)) == 0), g_list[0] if len(g_list) >= 1 else {})
    g1 = next((g for g in g_list if int(g.get("id", -1)) == 1), g_list[1] if len(g_list) >= 2 else {})
    return {
        "ram": ram,
        "gpu_rep": gpu,
        "gpu_line": submit.format_gpu_telemetry_line(gpu) if g_list else "no-gpu",
        "ram_used_gb": round(float(ram.get("used_gb", 0.0) or 0.0), 3),
        "ram_avail_gb": round(float(ram.get("avail_gb", 0.0) or 0.0), 3),
        "ram_total_gb": round(float(ram.get("total_gb", 0.0) or 0.0), 3),
        "proc_rss_gb": round(float(ram.get("proc_rss_gb", 0.0) or 0.0), 3),
        "proc_pss_gb": round(float(ram.get("proc_pss_gb", 0.0) or 0.0), 3),
        "gpu0_used_mb": round(float(g0.get("used_mb", 0.0) or 0.0), 1),
        "gpu0_peak_mb": round(float(g0.get("peak_mb", 0.0) or 0.0), 1),
        "gpu0_util_pct": g0.get("util_gpu_pct") if g0.get("util_gpu_pct") is not None else "",
        "gpu1_used_mb": round(float(g1.get("used_mb", 0.0) or 0.0), 1),
        "gpu1_peak_mb": round(float(g1.get("peak_mb", 0.0) or 0.0), 1),
        "gpu1_util_pct": g1.get("util_gpu_pct") if g1.get("util_gpu_pct") is not None else "",
    }


def _cleanup_gpu_pools(n_gpus: int = 2) -> None:
    gc.collect()
    if getattr(submit, "_GPU_RPC_CLIENT", None) is not None or not bool(getattr(submit, "_GPU_ALLOW_CUPY_INIT", True)):
        return
    try:
        from src import mitm2_engine as _m2
        if getattr(_m2, "_GPU_RPC_CLIENT", None) is not None or not bool(getattr(_m2, "_GPU_ALLOW_CUPY_INIT", True)):
            return
    except Exception:
        pass
    if not submit.has_gpu_mitm():
        return
    try:
        import cupy as cp  # type: ignore
        nd = max(1, min(n_gpus, int(cp.cuda.runtime.getDeviceCount())))
        rel_fn = getattr(submit, "_release_cupy_dev_memory", None)
        for d in range(nd):
            if callable(rel_fn):
                rel_fn(cp, d, do_gc=False, free_all_pinned=True)
            else:
                with cp.cuda.Device(d):
                    cp.cuda.Stream.null.synchronize()
                    cp.get_default_memory_pool().free_all_blocks()
                    cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def _safe_defs_len(puzzle: submit.Puzzle, prog: Optional[list[submit.Instruction]]) -> tuple[int, int]:
    """Return `(defs_len, spills)` for a valid program."""
    if not prog:
        return 0, 0
    try:
        defs = submit.extract_program_defs(puzzle, prog)
        if defs:
            return len(defs), max(0, len(prog) - len(defs))
    except Exception:
        pass
    return len(prog), 0


# ---------------------------------------------------------------------------
# Subphase Instrumentation Context (Inclusive + Exclusive Self Time)
# ---------------------------------------------------------------------------

class _SubphaseProfiler:
    """Wrap `submit` internal solver phases cleanly with inclusive & self timers."""

    def __init__(self) -> None:
        self._orig: dict[str, Callable] = {}
        self._stack: list[list[Any]] = []
        self._active_rec: Optional[dict[str, list[float]]] = None

    def install(self) -> list[str]:
        installed: list[str] = []
        for name in SUBPHASE_TARGETS:
            if "." in name:
                cls_name, meth_name = name.split(".", 1)
                owner = getattr(submit, cls_name, None)
                if owner is None:
                    continue
                fn = getattr(owner, meth_name, None)
            else:
                owner = submit
                meth_name = name
                fn = getattr(submit, name, None)
            if not callable(fn):
                continue
            self._orig[name] = (owner, meth_name, fn)

            def _make_wrapper(sp_name: str, orig_fn: Callable) -> Callable:
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    if self._active_rec is None:
                        return orig_fn(*args, **kwargs)
                    frame = [sp_name, time.perf_counter(), 0.0]  # [name, t0, child_dt]
                    self._stack.append(frame)
                    try:
                        return orig_fn(*args, **kwargs)
                    finally:
                        dt_inc = max(0.0, time.perf_counter() - frame[1])
                        self._stack.pop()
                        dt_self = max(0.0, dt_inc - frame[2])
                        if self._stack:
                            self._stack[-1][2] += dt_inc
                        rec = self._active_rec.get(sp_name)
                        if rec is None:
                            self._active_rec[sp_name] = [1.0, dt_inc, dt_self]
                        else:
                            rec[0] += 1.0
                            rec[1] += dt_inc
                            rec[2] += dt_self
                return _wrapped

            setattr(owner, meth_name, _make_wrapper(name, fn))
            installed.append(name)
        return installed

    def uninstall(self) -> None:
        for _, (owner, meth_name, fn) in self._orig.items():
            setattr(owner, meth_name, fn)
        self._orig.clear()

    def begin(self) -> None:
        self._stack.clear()
        self._active_rec = {}

    def end(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        if self._active_rec:
            for k, (cnt, inc_s, self_s) in self._active_rec.items():
                out[k] = {
                    "calls": int(cnt),
                    "dt_inc_s": round(inc_s, 4),
                    "dt_self_s": round(self_s, 4),
                }
        self._active_rec = None
        self._stack.clear()
        return out


# ---------------------------------------------------------------------------
# Phase 0: Dataset Scan & Stratified High-Difficulty Suite Selection
# ---------------------------------------------------------------------------

def _puzzle_difficulty_score(puzzle: submit.Puzzle, audit: submit.LatentAuditReport) -> tuple[float, int, int, int, float]:
    seeds_set = set(puzzle.seeds)
    non_s = [t for t in puzzle.targets if t not in seeds_set]
    n_t = len(non_s)
    max_tb = max((t.bit_length() for t in non_s), default=0)
    sum_tb = sum(t.bit_length() for t in non_s)
    vl_b = puzzle.value_limit.bit_length()
    est_w = float(submit.estimate_puzzle_work_weight(audit.policy))
    n_hubs = len(audit.latent_hubs)
    score = float(sum_tb) + 0.25 * float(n_t * max_tb) + 0.5 * float(vl_b) + 3.0 * est_w - 0.8 * float(min(n_hubs, 40))
    return score, n_t, max_tb, vl_b, est_w


def _fast_binary_shared_est(puzzle: submit.Puzzle) -> int:
    """Sub-millisecond analytic wNAF baseline length for 1,000-puzzle dataset scaling."""
    seeds = set(puzzle.seeds)
    rem = sorted({t for t in puzzle.targets if t not in seeds})
    if not rem:
        return 0
    if puzzle.value_limit < 15:
        return sum(max(1, t.bit_length() + t.bit_count() - 2) for t in rem)
    avail = seeds | {1}
    best = 10**9
    for w in (6, 5, 4):
        basis_cnt = (1 << (w - 2)) + 1
        max_b = (1 << (w - 1)) - 1
        if w > 4 and (puzzle.value_limit < max_b or (len(seeds) + basis_cnt + 8 > puzzle.registers)):
            continue
        ops = (0 if 1 in seeds else 1) + (basis_cnt if puzzle.value_limit >= max_b else 0)
        mod, half = 1 << w, 1 << (w - 1)
        mask = mod - 1
        known = set(avail)
        if puzzle.value_limit >= max_b:
            known.update(range(1, min(max_b, puzzle.value_limit) + 1, 2))
        if 2 <= puzzle.value_limit:
            known.add(2)
        for t in rem:
            if t in known:
                continue
            hit1 = False
            for v in known:
                if (
                    (t - v) in known
                    or (v > t and (v - t) in known)
                    or (v > 0 and t % v == 0 and (t // v) in known)
                    or (t > 0 and v > t and v % t == 0 and (v // t) in known)
                ):
                    hit1 = True
                    break
            if hit1:
                ops += 1
            else:
                n, nz, steps = t, 0, 0
                while n > 0:
                    if n & 1:
                        v = n & mask
                        if v >= half:
                            v -= mod
                        n -= v
                        nz += 1
                    n >>= 1
                    steps += 1
                ops += max(1, (steps - 1) + max(0, nz - 1))
            known.add(t)
        if ops < best:
            best = ops
    return best


def phase_select(
    workdir: str,
    mode_override: Optional[str] = None,
    puzzles_override: Optional[str] = None,
    puzzles_filter: Optional[str] = None,
) -> None:
    """Audit all dataset puzzles and select stratified benchmark puzzles across all families and types."""
    cfg = _load_cfg(workdir)
    mode = str(mode_override or cfg.get("mode", "fast_audit")).lower()
    if mode == "fast_audit":
        per_fam_default, tiny_default, min_tot, max_tot, enforce_10 = 1, 1, 9, 10, False
    elif mode == "final_test":
        per_fam_default, tiny_default, min_tot, max_tot, enforce_10 = 2, 2, 16, 18, True
    elif mode == "quick":
        per_fam_default, tiny_default, min_tot, max_tot, enforce_10 = 2, 2, 10, 12, True
    elif mode == "deep":
        per_fam_default, tiny_default, min_tot, max_tot, enforce_10 = 5, 2, 22, 26, True
    else:
        per_fam_default, tiny_default, min_tot, max_tot, enforce_10 = 3, 2, 14, 18, True

    per_fam_n = int(cfg.get("per_family_n", per_fam_default))
    tiny_n = int(cfg.get("tiny_n", tiny_default))
    req_min = max(1, int(cfg.get("min_total", min_tot)))

    puzzles_path = submit.find_puzzles_path(puzzles_override or cfg.get("puzzles_path"))
    puzzles = submit.load_puzzles(puzzles_path)
    min_total = min(len(puzzles), max((10 if (enforce_10 and len(puzzles) >= 10) else req_min), req_min))
    max_total = min(len(puzzles), max(min_total, int(cfg.get("max_total", max_tot))))

    print("=" * 88, flush=True)
    print(f"PHASE 0: DATASET SCAN & HARD-STRATIFIED SUITE SELECTION ({mode.upper()})", flush=True)
    print(f"  Source CSV : {puzzles_path} ({len(puzzles)} puzzles)", flush=True)
    print("=" * 88, flush=True)

    t0 = time.perf_counter()
    by_id: dict[str, submit.Puzzle] = {p.id: p for p in puzzles}
    audits: dict[str, submit.LatentAuditReport] = {}
    scores: dict[str, tuple[float, int, int, int, float]] = {}
    by_family: dict[str, list[submit.Puzzle]] = defaultdict(list)
    cls_labels: dict[str, str] = {}
    fine_tiers: dict[str, str] = {}

    all_bin_len: dict[str, int] = {}
    ds_fam_counts: Counter[str] = Counter()
    ds_fam_bin_sums: Counter[str] = Counter()
    ds_tier_bin_sums: Counter[str] = Counter()
    ds_ft_bin_sums: Counter[str] = Counter()
    tiers: dict[str, str] = {}
    ds_bin_total = 0

    for p in puzzles:
        aud = submit.audit_puzzle_latent_structure(p)
        audits[p.id] = aud
        scores[p.id] = _puzzle_difficulty_score(p, aud)
        by_family[aud.family].append(p)
        tr = _bit_tier(p)
        tiers[p.id] = tr
        fine_tiers[p.id] = _fine_bit_tier(p)
        cls_labels[p.id] = submit.classify(p).name
        est_bl = _fast_binary_shared_est(p)
        ds_fam_counts[aud.family] += 1
        ds_fam_bin_sums[aud.family] += est_bl
        ds_tier_bin_sums[tr] += est_bl
        ds_ft_bin_sums[f"{aud.family}|{tr}"] += est_bl
        ds_bin_total += est_bl

    ds_sum = submit.summarize_dataset_audit(list(audits.values()))
    print(
        f"Audited {len(puzzles)} puzzles in {time.perf_counter() - t0:.2f}s | "
        f"families={ds_sum['families']} | mean_hubs={ds_sum['mean_latent_hubs']} | "
        f"clustered={ds_sum['puzzles_with_clusters']}\n"
        f"Dataset baseline ({len(puzzles)} puzzles): binary_shared_sum={ds_bin_total:,} | "
        f"by_family={dict(ds_fam_bin_sums)} | by_tier={dict(ds_tier_bin_sums)}",
        flush=True,
    )

    selected: list[submit.Puzzle] = []
    sel_ids: set[str] = set()
    sel_reason: dict[str, str] = {}

    def _add_sel(pz: submit.Puzzle, reason: str) -> bool:
        if pz.id in sel_ids or len(selected) >= max_total:
            return False
        selected.append(pz)
        sel_ids.add(pz.id)
        sel_reason[pz.id] = reason
        return True

    raw_filter = puzzles_filter if puzzles_filter is not None else cfg.get("puzzles_filter")
    wanted_ids = [s.strip() for s in str(raw_filter).split(",") if s.strip()] if raw_filter else []
    if wanted_ids:
        for wid in wanted_ids:
            pz_w = by_id.get(wid)
            if pz_w is not None and wid not in sel_ids:
                selected.append(pz_w)
                sel_ids.add(wid)
                sel_reason[wid] = "cli_filter"
        if not selected:
            raise ValueError(f"--puzzles-filter matched no puzzles in {puzzles_path}: {wanted_ids}")
    elif mode == "final_test":
        # Anchor key canonical archetypes across all 5 families, 4 classes, and 5 bit-width solver tiers
        final_anchors = (
            ("scored_0883", "anchor_tiny_1s"),
            ("scored_0134", "anchor_20b_smooth"),
            ("scored_0934", "anchor_40b_midpeel"),
            ("scored_0182", "anchor_53b_mul2s"),
            ("scored_0183", "anchor_60b_ind1s"),
            ("scored_0599", "anchor_60b_shd2s"),
            ("scored_0217", "anchor_60b_mix4s"),
            ("scored_0433", "anchor_54b_mul4s"),
            ("scored_0162", "anchor_59b_shd5s"),
        )
        for cid, rsn in final_anchors:
            if cid in by_id:
                _add_sel(by_id[cid], rsn)

        # Dynamically cover every missing (family >= 2), classify type, fine bit-tier, seed bucket & VL headroom
        strata_reqs = [
            ("tiny_multi", lambda pz: audits[pz.id].family == "tiny" and len(pz.seeds) >= 2),
            ("cpu_13_32b_ind_mix", lambda pz: fine_tiers[pz.id] == "13..32b" and audits[pz.id].family in ("independent", "mixed", "multiplicative")),
            ("mid_33_45b_shd_mul", lambda pz: fine_tiers[pz.id] == "33..45b" and audits[pz.id].family in ("shared", "multiplicative")),
            ("mid_33_45b_ind", lambda pz: fine_tiers[pz.id] == "33..45b" and audits[pz.id].family == "independent"),
            ("high_46_53b_ind_shd", lambda pz: fine_tiers[pz.id] == "46..53b" and audits[pz.id].family in ("independent", "shared")),
            ("cls_smooth_mul", lambda pz: cls_labels[pz.id] == "SMOOTH" and audits[pz.id].family == "multiplicative"),
            ("cls_generic_ind", lambda pz: cls_labels[pz.id] == "GENERIC" and audits[pz.id].family == "independent"),
            ("mid_lt1e7", lambda pz: pz.value_limit >= 40 and pz.targets and max(pz.targets) < 10**7),
            ("vl_open_2x", lambda pz: pz.targets and pz.value_limit >= 2 * max(pz.targets) and audits[pz.id].family != "tiny"),
            ("vl_tight_1_05x", lambda pz: pz.targets and pz.value_limit <= int(1.08 * max(pz.targets)) and pz.value_limit >= 40),
        ]
        for s_tag, pred_fn in strata_reqs:
            if len(selected) >= max_total:
                break
            already = any(pred_fn(pz) for pz in selected)
            if already:
                continue
            cands_s = sorted(
                [pz for pz in puzzles if pz.id not in sel_ids and pred_fn(pz)],
                key=lambda pz: (-scores[pz.id][0], pz.id),
            )
            if cands_s:
                pick_idx = min(len(cands_s) - 1, len(cands_s) // 3)
                _add_sel(cands_s[pick_idx], s_tag)

        # Ensure minimum counts per family, classify type, fine bit-tier & seed bucket
        for fam in FAMILIES:
            need_f = max(1 if fam == "tiny" else per_fam_n, tiny_n if fam == "tiny" else per_fam_n)
            have_f = sum(1 for pz in selected if audits[pz.id].family == fam)
            if have_f < need_f:
                pool = sorted(
                    [pz for pz in by_family.get(fam, []) if pz.id not in sel_ids],
                    key=lambda pz: (-scores[pz.id][0], pz.id),
                )
                for pz in pool[: max(0, need_f - have_f)]:
                    _add_sel(pz, f"fill_{fam}")

        for req_ft in ("<=12b", "13..32b", "33..45b", "46..53b", "54..64b"):
            if not any(fine_tiers[pz.id] == req_ft for pz in selected):
                pool = sorted([pz for pz in puzzles if pz.id not in sel_ids and fine_tiers[pz.id] == req_ft], key=lambda pz: (-scores[pz.id][0], pz.id))
                if pool:
                    _add_sel(pool[0], f"tier_{req_ft}")

        for req_cl in ("TINY", "SMOOTH", "CLUSTERED", "GENERIC"):
            if not any(cls_labels[pz.id] == req_cl for pz in selected):
                pool = sorted([pz for pz in puzzles if pz.id not in sel_ids and cls_labels[pz.id] == req_cl], key=lambda pz: (-scores[pz.id][0], pz.id))
                if pool:
                    _add_sel(pool[0], f"cls_{req_cl.lower()}")
    else:
        # 1. Pick hardest top-K from every family
        for fam in FAMILIES:
            pool = sorted(by_family.get(fam, []), key=lambda p: (-scores[p.id][0], p.id))
            take_n = tiny_n if fam == "tiny" else per_fam_n
            for rank_i, p in enumerate(pool[:take_n]):
                _add_sel(p, f"top{rank_i + 1}_{fam}")

        # 2. Ensure canonical stress benchmarks are present (respecting max_total)
        canon_ids = ("scored_0183",) if mode == "fast_audit" else CANONICAL_HARD_IDS
        if cfg.get("include_canonical", True):
            for cid in canon_ids:
                if cid in by_id:
                    _add_sel(by_id[cid], "canonical_hard")

        # 2b. Ensure representative <=46b mid-tier strata are covered so value_beam/domain_spec/cpu_mitm2 & tier ratios run cleanly
        mid_strata = [
            ("mid_lt1e7", lambda pz: pz.value_limit >= 40 and pz.targets and max(pz.targets) < 10**7),
            ("mid_le34b", lambda pz: tiers.get(pz.id) == "<=34b" and max(pz.targets or [0]) >= 10**7 and len(pz.targets) <= 32),
            ("mid_35_44b", lambda pz: pz.value_limit >= 40 and 35 <= max((t.bit_length() for t in pz.targets), default=0) <= 44 and len(pz.targets) <= 32),
        ]
        for s_tag, pred_fn in mid_strata:
            if len(selected) >= max_total:
                break
            cands_m = sorted([pz for pz in puzzles if pz.id not in sel_ids and pred_fn(pz)], key=lambda pz: (scores[pz.id][0], pz.id))
            if cands_m:
                _add_sel(cands_m[len(cands_m) // 2], s_tag)

    # 3. Ensure at least `min_total` (so >= 10 triggers MAP_SHARED U cleanly on Kaggle) unless --puzzles-filter set
    if not wanted_ids:
        all_ranked = sorted(puzzles, key=lambda p: (-scores[p.id][0], p.id))
        for p in all_ranked:
            if len(selected) >= min_total:
                break
            _add_sel(p, "fill_hard")

    # Order hardest-first by work_weight just like orchestrator queue
    selected.sort(key=lambda p: (
        audits[p.id].policy.queue_priority if audits[p.id].policy else 2,
        -scores[p.id][0],
        p.id,
    ))

    # Measure ultra-fast binary_shared reference anchor (<1ms/puzzle) + write CSV
    bench_csv = os.path.join(workdir, "bench_puzzles.csv")
    bench_meta_path = os.path.join(workdir, "bench_meta.json")
    puzzle_meta: dict[str, dict[str, Any]] = {}

    with open(bench_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
        for p in selected:
            w.writerow([p.id, json.dumps(p.seeds), json.dumps(p.targets), str(p.value_limit), str(p.registers)])

    print("\nSelected Hard Stratified Benchmark Suite:", flush=True)
    print(
        f"{'#':>2} {'ID':<13} {'Family':<14} {'Class':<9} {'Tgts':>4} {'MaxB':>4} "
        f"{'VLB':>3} {'Hubs':>4} {'Clus':>4} {'DiffScore':>9} {'BinLen':>6} {'Tag':<14}",
        flush=True,
    )
    print("-" * 102, flush=True)
    bin_sum = 0
    fam_sel_counts: Counter[str] = Counter()
    for idx, p in enumerate(selected, 1):
        aud = audits[p.id]
        cls_lbl = submit.classify(p).name
        sc, n_t, max_tb, vl_b, est_w = scores[p.id]
        bin_len = all_bin_len.get(p.id, -1)
        if bin_len < 0:
            bin_p = submit.binary_shared_solve(p)
            bin_len = len(bin_p) if submit.verify_program(p, bin_p).valid else -1
            if bin_len >= 0:
                all_bin_len[p.id] = bin_len
        if bin_len >= 0:
            bin_sum += bin_len
        fam_sel_counts[aud.family] += 1
        puzzle_meta[p.id] = {
            "family": aud.family,
            "bit_tier": tiers.get(p.id, _bit_tier(p)),
            "cls_label": cls_lbl,
            "n_targets": n_t,
            "max_bits": max_tb,
            "vl_bits": vl_b,
            "n_hubs": len(aud.latent_hubs),
            "n_clusters": len(aud.cluster_pairs),
            "diff_score": round(sc, 2),
            "work_weight": round(est_w, 2),
            "bin_len": bin_len,
            "tag": sel_reason.get(p.id, "selected"),
            "policy_dag_s": round(float(aud.policy.dag_time_budget_s), 2) if aud.policy else 0.0,
            "policy_gpu_s": round(float(aud.policy.gpu_time_budget_s), 2) if aud.policy else 0.0,
        }
        print(
            f"{idx:>2} {p.id:<13} {aud.family:<14} {cls_lbl:<9} {n_t:>4} {max_tb:>4} "
            f"{vl_b:>3} {len(aud.latent_hubs):>4} {len(aud.cluster_pairs):>4} {sc:>9.1f} "
            f"{bin_len:>6} {sel_reason.get(p.id, ''):<14}",
            flush=True,
        )

    coverage_check = {
        "families": dict(Counter(audits[p.id].family for p in selected)),
        "cls_labels": dict(Counter(cls_labels[p.id] for p in selected)),
        "fine_tiers": dict(Counter(fine_tiers[p.id] for p in selected)),
        "bit_tiers": dict(Counter(tiers[p.id] for p in selected)),
        "seed_buckets": dict(Counter(_seed_bucket(p) for p in selected)),
        "all_families_covered": set(FAMILIES).issubset({audits[p.id].family for p in selected}),
        "all_cls_covered": {"TINY", "SMOOTH", "CLUSTERED", "GENERIC"}.issubset({cls_labels[p.id] for p in selected}),
        "all_fine_tiers_covered": {"<=12b", "13..32b", "33..45b", "46..53b", "54..64b"}.issubset({fine_tiers[p.id] for p in selected}),
    }
    print("-" * 102, flush=True)
    print(
        f"Total selected: {len(selected)} puzzles | families={dict(fam_sel_counts)} | "
        f"classes={coverage_check['cls_labels']} | tiers={coverage_check['fine_tiers']} | "
        f"seeds={coverage_check['seed_buckets']} | "
        f"binary_shared baseline sum={bin_sum:,} | written={bench_csv}",
        flush=True,
    )

    # Also build >=10-puzzle pipeline CSV so fast_audit STILL tests real MAP_SHARED Universal U + Dual-T4 RPC!
    pipe_selected = list(selected)
    pipe_ids = set(sel_ids)
    if not wanted_ids:
        pipe_target_n = min(len(puzzles), max(10 if len(puzzles) >= 10 else len(puzzles), len(pipe_selected)))
        for fam in ("shared", "mixed", "multiplicative", "independent", "tiny"):
            for p in sorted(by_family.get(fam, []), key=lambda x: (-scores[x.id][0], x.id)):
                if len(pipe_selected) >= pipe_target_n:
                    break
                if p.id not in pipe_ids:
                    pipe_selected.append(p)
                    pipe_ids.add(p.id)
            if len(pipe_selected) >= pipe_target_n:
                break
    pipe_csv_path = os.path.join(workdir, "bench_pipeline_puzzles.csv")
    pipe_bin_sum = 0
    pipe_meta_puzzles: dict[str, dict[str, Any]] = {}
    with open(pipe_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
        for p in pipe_selected:
            w.writerow([p.id, json.dumps(p.seeds), json.dumps(p.targets), str(p.value_limit), str(p.registers)])
            bl = all_bin_len.get(p.id, -1)
            if bl < 0:
                bp = submit.binary_shared_solve(p)
                bl = len(bp) if submit.verify_program(p, bp).valid else -1
            if bl >= 0:
                pipe_bin_sum += bl
            pipe_meta_puzzles[p.id] = {
                "family": audits[p.id].family,
                "bit_tier": tiers.get(p.id, _bit_tier(p)),
                "fine_tier": fine_tiers.get(p.id, _fine_bit_tier(p)),
                "cls_label": cls_labels.get(p.id, submit.classify(p).name),
                "max_bits": scores[p.id][2],
                "vl_bits": scores[p.id][3],
                "bin_len": bl,
                "work_weight": round(float(scores[p.id][4]), 2),
            }
    pipe_weight_sum = round(sum(float(scores[p.id][4]) for p in pipe_selected), 2)

    dataset_total_weight = round(sum(float(scores[p.id][4]) for p in puzzles), 2)
    with open(bench_meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": mode,
                "puzzles_filter": wanted_ids,
                "source_csv": puzzles_path,
                "dataset_summary": ds_sum,
                "dataset_n_puzzles": len(puzzles),
                "dataset_binary_sum": ds_bin_total,
                "family_counts_all": dict(ds_fam_counts),
                "family_binary_sums": dict(ds_fam_bin_sums),
                "tier_binary_sums": dict(ds_tier_bin_sums),
                "family_tier_binary_sums": dict(ds_ft_bin_sums),
                "dataset_total_weight": dataset_total_weight,
                "coverage_check": coverage_check,
                "selected_ids": [p.id for p in selected],
                "family_counts": dict(fam_sel_counts),
                "binary_shared_sum": bin_sum,
                "pipeline_csv": pipe_csv_path,
                "pipeline_ids": [p.id for p in pipe_selected],
                "pipeline_binary_sum": pipe_bin_sum,
                "pipeline_weight_sum": pipe_weight_sum,
                "pipeline_puzzles": pipe_meta_puzzles,
                "puzzles": puzzle_meta,
            },
            f,
            indent=2,
        )


# ---------------------------------------------------------------------------
# Phase A: Per-Algorithm & Tuned Alternatives + Subphase Profiler
# ---------------------------------------------------------------------------

def _load_bench_suite(workdir: str) -> tuple[list[submit.Puzzle], dict[str, Any]]:
    bench_csv = os.path.join(workdir, "bench_puzzles.csv")
    meta_path = os.path.join(workdir, "bench_meta.json")
    if not os.path.exists(bench_csv):
        phase_select(workdir)
    puzzles = submit.load_puzzles(bench_csv)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return puzzles, meta


class _ShieldUniversalDict:
    """Temporarily hide `get_live_univ_ctx` without freeing parent Host RAM Universal `U`."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self._orig: Optional[Callable] = None

    def __enter__(self) -> None:
        if self.enabled:
            self._orig = getattr(submit, "get_live_univ_ctx", None)
            if self._orig is not None:
                submit.get_live_univ_ctx = lambda: None  # type: ignore[assignment]

    def __exit__(self, *args: Any) -> None:
        if self.enabled and self._orig is not None:
            submit.get_live_univ_ctx = self._orig


def _run_and_record_algo(
    *,
    profiler: _SubphaseProfiler,
    algo_csv: str,
    subphase_csv: str,
    puzzle: submit.Puzzle,
    family: str,
    cls_label: str,
    n_targets: int,
    vl_bits: int,
    bin_len: int,
    best_ref: list[int],
    algo_name: str,
    stage_group: str,
    fn: Callable[[], Optional[list[submit.Instruction]]],
    extra_fn: Optional[Callable[[Optional[list[submit.Instruction]]], dict[str, Any]]] = None,
    dict_vals_fn: Optional[Callable[[Optional[list[submit.Instruction]]], Optional[set[int]]]] = None,
    log_subphases: bool = False,
    log_prefix: str = "",
) -> tuple[Optional[list[submit.Instruction]], bool]:
    profiler.begin()
    t0 = time.perf_counter()
    prog: Optional[list[submit.Instruction]] = None
    err_str = ""
    status = "OK"
    try:
        prog = fn()
    except Exception as exc:
        status = f"ERR:{type(exc).__name__}"
        err_str = repr(exc)[:180]
    dt = max(1e-5, time.perf_counter() - t0)
    sp_data = profiler.end()

    valid = False
    plen = -1
    dlen = -1
    spills = 0
    prev_best = best_ref[0]
    best_imp = 0
    attr = {"shared_hub": 0, "target_leaf": 0, "dict_anc": 0, "glue": 0, "remat": 0, "make_one": 0}
    if prog is not None:
        try:
            vr = submit.verify_program(puzzle, prog)
            valid = bool(vr.valid)
            if valid:
                plen = len(prog)
                dlen, spills = _safe_defs_len(puzzle, prog)
                dv_attr = dict_vals_fn(prog) if dict_vals_fn is not None else None
                attr = submit._attribute_program(puzzle, prog, dict_vals=dv_attr)
                if plen < best_ref[0]:
                    if prev_best < 10**9:
                        best_imp = plen - prev_best
                    best_ref[0] = plen
            else:
                status = f"INVALID:{(vr.error or 'unknown')[:40]}"
        except Exception as exc_v:
            status = f"VERR:{type(exc_v).__name__}"
            err_str = repr(exc_v)[:180]
    elif status == "OK":
        status = "NONE"

    hw = _snapshot_hw()
    extra_d: dict[str, Any] = extra_fn(prog) if callable(extra_fn) else {}
    if err_str:
        extra_d["error"] = err_str

    delta_bin = (plen - bin_len) if (valid and bin_len > 0) else ""
    pct_bin = round(100.0 * (plen - bin_len) / float(bin_len), 2) if (valid and bin_len > 0) else ""
    delta_best = (plen - best_ref[0]) if (valid and best_ref[0] < 10**9) else ""

    _append_csv_row(
        algo_csv,
        ALGO_CSV_FIELDS,
        {
            "puzzle_id": puzzle.id,
            "family": family,
            "cls_label": cls_label,
            "n_targets": n_targets,
            "vl_bits": vl_bits,
            "stage_group": stage_group,
            "algo_name": algo_name,
            "status": status,
            "valid": int(valid),
            "len": plen if valid else "",
            "defs_len": dlen if valid else "",
            "spills": spills if valid else "",
            "delta_bin": delta_bin,
            "pct_vs_bin": pct_bin,
            "delta_best": delta_best,
            "dt_s": round(dt, 4),
            "shared_hub": attr.get("shared_hub", 0),
            "target_leaf": attr.get("target_leaf", 0),
            "dict_anc": attr.get("dict_anc", 0),
            "glue": attr.get("glue", 0),
            "remat": attr.get("remat", 0),
            "make_one": attr.get("make_one", 0),
            "ram_used_gb": hw["ram_used_gb"],
            "ram_avail_gb": hw["ram_avail_gb"],
            "proc_rss_gb": hw["proc_rss_gb"],
            "proc_pss_gb": hw.get("proc_pss_gb", 0.0),
            "gpu0_used_mb": hw["gpu0_used_mb"],
            "gpu0_peak_mb": hw["gpu0_peak_mb"],
            "gpu0_util_pct": hw["gpu0_util_pct"],
            "gpu1_used_mb": hw["gpu1_used_mb"],
            "gpu1_peak_mb": hw["gpu1_peak_mb"],
            "gpu1_util_pct": hw["gpu1_util_pct"],
            "extra_json": json.dumps(extra_d) if extra_d else "",
        },
    )

    for sp_name, sp_rec in sp_data.items():
        _append_csv_row(
            subphase_csv,
            SUBPHASE_CSV_FIELDS,
            {
                "puzzle_id": puzzle.id,
                "family": family,
                "algo_name": algo_name,
                "subphase": sp_name,
                "calls": sp_rec["calls"],
                "dt_inc_s": sp_rec["dt_inc_s"],
                "dt_self_s": sp_rec["dt_self_s"],
                "pct_of_algo": round(100.0 * sp_rec["dt_self_s"] / dt, 2),
            },
        )

    lines_out: list[str] = []
    if valid:
        extra_tag = ""
        if extra_d:
            kv = [f"{k}={v}" for k, v in extra_d.items() if k != "error"]
            if kv:
                extra_tag = " | " + " ".join(kv)
        db_tag = f"NEW {best_imp:+d}" if best_imp < 0 else (f"Δbest={delta_best:+}" if delta_best != "" else "")
        bin_tag = f"{delta_bin:+}" if delta_bin != "" else "n/a"
        lines_out.append(
            f"{log_prefix}  [{algo_name:<22}] len={plen:>4} ({bin_tag} vs bin, {db_tag}) "
            f"defs={dlen:>4} spills={spills:>2} dt={dt:>6.2f}s | "
            f"hub={attr.get('shared_hub', 0):>3} leaf={attr.get('target_leaf', 0):>3} "
            f"anc={attr.get('dict_anc', 0):>3} glue={attr.get('glue', 0):>3} remat={attr.get('remat', 0):>2} | "
            f"RSS={hw['proc_rss_gb']:.2f}G"
            + (f" PSS={hw.get('proc_pss_gb', 0.0):.2f}G" if hw.get("proc_pss_gb", 0.0) > 0.0 else "")
            + f" {hw['gpu_line']}{extra_tag}"
        )
    else:
        lines_out.append(
            f"{log_prefix}  [{algo_name:<22}] {status:<20} dt={dt:>6.2f}s | RSS={hw['proc_rss_gb']:.2f}G {err_str}"
        )

    if log_subphases and sp_data:
        top_sp = sorted(sp_data.items(), key=lambda it: -it[1]["dt_self_s"])[:7]
        sp_str = " | ".join(
            f"{k}:{v['dt_self_s']:.2f}s(self,{v['calls']}x)" for k, v in top_sp if v["dt_self_s"] >= 0.02
        )
        if sp_str:
            lines_out.append(f"{log_prefix}      subphases: {sp_str}")
    _emit_log("\n".join(lines_out))

    return prog if valid else None, valid


def _record_skip(algo_csv: str, puzzle: submit.Puzzle, family: str, cls_label: str, n_targets: int, vl_bits: int, algo_name: str, stage_group: str, reason: str, *, log_prefix: str = "") -> None:
    _append_csv_row(
        algo_csv,
        ALGO_CSV_FIELDS,
        {
            "puzzle_id": puzzle.id,
            "family": family,
            "cls_label": cls_label,
            "n_targets": n_targets,
            "vl_bits": vl_bits,
            "stage_group": stage_group,
            "algo_name": algo_name,
            "status": f"SKIP:{reason}",
            "valid": 0,
            "dt_s": 0.0,
        },
    )
    _emit_log(f"{log_prefix}  [{algo_name:<22}] SKIP ({reason})")


def _eval_phase_algo_puzzle(
    p_idx: int,
    total_puzzles: int,
    pz: submit.Puzzle,
    ctx: dict[str, Any],
) -> tuple[str, int]:
    """Track active workers dynamically and run ablation variants for one puzzle."""
    act_val = ctx.get("active_val")
    if act_val is not None:
        with act_val.get_lock():
            act_val.value += 1
    try:
        return _eval_phase_algo_puzzle_impl(p_idx, total_puzzles, pz, ctx)
    finally:
        if act_val is not None:
            with act_val.get_lock():
                act_val.value = max(0, int(act_val.value) - 1)


def _eval_phase_algo_puzzle_impl(
    p_idx: int,
    total_puzzles: int,
    pz: submit.Puzzle,
    ctx: dict[str, Any],
) -> tuple[str, int]:
    """Run all ablation algorithm variants for one puzzle (safe both solo and inside CoW fork workers)."""
    profiler: _SubphaseProfiler = ctx["profiler"]
    algo_csv: str = ctx["algo_csv"]
    subphase_csv: str = ctx["subphase_csv"]
    gpu_audit_csv: str = ctx["gpu_audit_csv"]
    meta: dict[str, Any] = ctx["meta"]
    prof: dict[str, Any] = ctx["prof"]
    u_info: dict[str, Any] = ctx["u_info"]
    u_cap_target: int = int(ctx["u_cap_target"])
    is_fast: bool = bool(ctx["is_fast"])
    mode_s: str = str(ctx.get("mode", "fast_audit")).lower()
    is_compact: bool = bool(is_fast or mode_s == "final_test")
    n_cpu: int = int(ctx["n_cpu"])
    n_workers: int = int(ctx.get("n_workers", 1))
    rem_val = ctx.get("rem_val")
    act_val = ctx.get("active_val")
    done_val = ctx.get("done_val")
    base_sa_thr: int = int(ctx["sa_thr"])
    t_phase0: float = float(ctx["t_phase0"])
    pfx = f"[{pz.id}] " if n_workers > 1 else ""

    def _cur_sa_thr() -> int:
        if n_workers <= 1:
            return base_sa_thr
        act_now = max(1, int(act_val.value)) if act_val is not None else n_workers
        if rem_val is not None:
            rem_now = max(1, int(rem_val.value))
            conc = min(act_now, rem_now, n_workers)
            try:
                submit.set_gpu_multi_active(rem_now <= 2 or act_now <= 2)
            except Exception:
                pass
        else:
            conc = min(act_now, n_workers)
        return max(1, min(base_sa_thr, n_cpu // max(1, conc)))

    sa_thr = _cur_sa_thr()

    aud = submit.audit_puzzle_latent_structure(pz)
    pol = aud.policy
    cls_lbl = submit.classify(pz).name
    non_s = set(pz.targets) - set(pz.seeds)
    n_t = len(non_s)
    vl_b = pz.value_limit.bit_length()
    max_tb = max((t.bit_length() for t in non_s), default=0)
    p_meta = (meta.get("puzzles") or {}).get(pz.id, {})
    _emit_log(
        f"\n=== [{p_idx}/{total_puzzles}] {pz.id} | fam={aud.family} ({cls_lbl}) | "
        f"tgts={n_t} (max {max_tb}b) | vl={vl_b}b | hubs={len(aud.latent_hubs)} | "
        f"sa_thr={sa_thr} | diff={p_meta.get('diff_score', '?')} ==="
    )

    best_ref = [10**9]
    bin_len = int(p_meta.get("bin_len", -1) or -1)
    all_progs: list[list[submit.Instruction]] = []
    all_defs: list[dict[int, tuple[str, int, int]]] = []

    def _collect(pr: Optional[list[submit.Instruction]]) -> None:
        if pr and submit.verify_program(pz, pr).valid:
            all_progs.append(pr)

    # ---- Tier 1: Classics & CPU Baselines ----
    p_bin, ok_b = _run_and_record_algo(
        profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
        puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
        bin_len=bin_len, best_ref=best_ref, algo_name="CLS_binary_shared", stage_group="classic",
        fn=lambda: submit.binary_shared_solve(pz), log_prefix=pfx,
    )
    if ok_b and p_bin is not None:
        bin_len = len(p_bin)
        _collect(p_bin)

    max_t_cls = max(pz.targets) if pz.targets else 0
    if pz.value_limit < 200 or cls_lbl == "TINY":
        p_dom, ok_d = _run_and_record_algo(
            profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
            puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
            bin_len=bin_len, best_ref=best_ref, algo_name="CLS_tiny_bfs", stage_group="classic",
            fn=lambda: submit.tiny_bfs_solve(pz), log_prefix=pfx,
        )
        if ok_d:
            _collect(p_dom)
    elif pz.targets and (max_t_cls < 10**7 or (cls_lbl == "SMOOTH" and max_t_cls <= (1 << 48))):
        use_fs_cls = (cls_lbl == "SMOOTH") or (max_t_cls >= 10**7)
        dom_name = (
            "CLS_factor_smooth" if use_fs_cls
            else ("CLS_delta_cluster" if cls_lbl == "CLUSTERED" else "CLS_meet_in_middle")
        )
        dom_fn = (
            (lambda: submit.factor_smooth_solve(pz)) if use_fs_cls
            else ((lambda: submit.delta_cluster_solve(pz)) if cls_lbl == "CLUSTERED" else (lambda: submit.meet_in_middle_solve(pz)))
        )
        p_dom, ok_d = _run_and_record_algo(
            profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
            puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
            bin_len=bin_len, best_ref=best_ref, algo_name=dom_name, stage_group="classic",
            fn=dom_fn, log_prefix=pfx,
        )
        if ok_d:
            _collect(p_dom)
    else:
        _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, "CLS_domain_spec", "classic", "max_t>=1e7", log_prefix=pfx)

    if 40 <= pz.value_limit and pz.targets and max(pz.targets) <= (1 << 34) and len(pz.targets) <= 32:
        vb_lim = min(pz.value_limit, max(25_000_000, max(pz.targets) * 4))
        vb_pz = pz if vb_lim == pz.value_limit else submit.Puzzle(pz.id, pz.seeds, pz.targets, vb_lim, registers=pz.registers)
        p_vb, ok_vb = _run_and_record_algo(
            profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
            puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
            bin_len=bin_len, best_ref=best_ref, algo_name="CLS_value_beam_u", stage_group="classic",
            fn=lambda: submit.solve_value_beam(vb_pz, beam_w=384, max_steps=84, use_univ=True), log_prefix=pfx,
        )
        if ok_vb:
            _collect(p_vb)
    else:
        _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, "CLS_value_beam_u", "classic", "range_or_nt", log_prefix=pfx)

    if pz.value_limit >= 40 and pz.targets and len(pz.targets) <= 44 and max(pz.targets) <= (1 << 46):
        m2_cap = int(prof.get("mitm2_max_nodes", 8_000_000))
        p_m2, ok_m2 = _run_and_record_algo(
            profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
            puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
            bin_len=bin_len, best_ref=best_ref, algo_name="CLS_cpu_mitm2", stage_group="classic",
            fn=lambda: submit.mitm2_solve_puzzle(pz, max_nodes=m2_cap, max_steps_per_target=10, allow_anchor_fallback=True),
            log_prefix=pfx,
        )
        if ok_m2:
            _collect(p_m2)
    else:
        _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, "CLS_cpu_mitm2", "classic", "range_or_nt", log_prefix=pfx)

    # ---- Tier 2: DAG Synthesizer Variants (Isolating U, GPU Pre-Edges, & Time) ----
    sa_thr = _cur_sa_thr()
    dag_base_bud = max(
        2.5,
        float(pol.dag_time_budget_s)
        * (1.45 if pol.family in ("shared", "multiplicative", "mixed") else (1.35 if n_t >= 16 else 1.25)),
    )
    lat_edges_s1: set[tuple[str, int, int, int]] = set()
    lat_bt_s1: dict[int, list] = {}
    comb_gpu_edges: list[tuple[str, int, int, int]] = list(aud.latent_edges or ())

    if pz.value_limit >= 40 and n_t >= 1:
        # 2a. Pure Local Dict (Universal U shielded; seed alt_progs & alt_defs into downstream pool!)
        d_loc_diag: dict[str, Any] = {}
        with _ShieldUniversalDict(True):
            p_d_loc, ok_dl = _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="DAG_LOCAL_NO_U", stage_group="dag",
                fn=lambda: submit.dag_synthesizer_solve(
                    pz, ram_gb="auto", _diag_out=d_loc_diag, sa_threads=sa_thr, skip_internal_gpu=True, max_time_s=dag_base_bud,
                ),
                dict_vals_fn=lambda _: d_loc_diag.get("dict_vals"),
                log_subphases=True, log_prefix=pfx,
            )
            if ok_dl:
                _collect(p_d_loc)
        all_progs.extend(d_loc_diag.get("alt_progs") or [])
        all_defs.extend(d_loc_diag.get("alt_defs") or [])
        all_dict_vals: set[int] = set(aud.latent_hubs or ())
        if d_loc_diag.get("dict_vals"):
            all_dict_vals.update(d_loc_diag["dict_vals"])

        # 2b. With Full High-RAM Universal U (no GPU pre-edges)
        d_u_diag: dict[str, Any] = {}
        p_d_u, ok_du = _run_and_record_algo(
            profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
            puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
            bin_len=bin_len, best_ref=best_ref, algo_name="DAG_PLUS_U_420M", stage_group="dag",
            fn=lambda: submit.dag_synthesizer_solve(
                pz, ram_gb="auto", _diag_out=d_u_diag, sa_threads=sa_thr,
                skip_internal_gpu=True, max_time_s=dag_base_bud,
            ),
            extra_fn=lambda _: {
                "best_univ": int(bool(d_u_diag.get("best_univ"))),
                "u_cap": int(u_info.get("univ_cap", u_cap_target)),
                "alt_p": len(d_u_diag.get("alt_progs") or []),
                "alt_d": len(d_u_diag.get("alt_defs") or []),
            },
            dict_vals_fn=lambda _: d_u_diag.get("dict_vals"),
            log_subphases=True, log_prefix=pfx,
        )
        if ok_du:
            _collect(p_d_u)
        if d_u_diag.get("dict_vals"):
            all_dict_vals.update(d_u_diag["dict_vals"])
        all_progs.extend(d_u_diag.get("alt_progs") or [])
        all_defs.extend(d_u_diag.get("alt_defs") or [])

        # 2c. GPU Pre-Discovery -> DAG Synthesizer (Full VRAM S2 pool)
        if pz.value_limit >= (1 << 16) and len(pz.targets) >= 2:
            t_gp0 = time.perf_counter()
            n_lat_hits = submit.probe_persistent_gpu1_lattice(
                pz.targets, pz.seeds, pz.value_limit,
                out_edges=lat_edges_s1, out_by_target=lat_bt_s1,
            )
            up_edges = submit.gpu_discover_puzzle_edges(
                pz, [], max_s2=int(prof.get("gpu_mitm2_pool", 266_000_000)),
                extra_basis=aud.latent_hubs or None,
            )
            _cleanup_gpu_pools()
            dt_gp = time.perf_counter() - t_gp0
            comb_gpu_edges = list(dict.fromkeys(list(aud.latent_edges or ()) + sorted(lat_edges_s1) + list(up_edges or ())))
            _emit_log(
                f"{pfx}  [GPU_PRE_DISCOVER      ] dt={dt_gp:>5.2f}s | lat_hits={n_lat_hits} "
                f"lat_edges={len(lat_edges_s1)} up_edges={len(up_edges)} total_unique={len(comb_gpu_edges)}"
            )
            _flush_gpu_audit(gpu_audit_csv, pz.id, "GPU_PRE_DISCOVER", print_summary=True)

            d_gp_diag: dict[str, Any] = {}
            p_d_gp, ok_dgp = _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="DAG_U_GPUPRE_EXT", stage_group="dag",
                fn=lambda: submit.dag_synthesizer_solve(
                    pz, ram_gb="auto", _diag_out=d_gp_diag, gpu_pre_edges=comb_gpu_edges or None,
                    sa_threads=sa_thr, skip_internal_gpu=True, max_time_s=dag_base_bud,
                ),
                extra_fn=lambda _: {
                    "gpu_edges_in": len(comb_gpu_edges),
                    "gpupre_s": round(dt_gp, 2),
                },
                dict_vals_fn=lambda _: d_gp_diag.get("dict_vals"),
                log_subphases=True, log_prefix=pfx,
            )
            if ok_dgp:
                _collect(p_d_gp)
            all_progs.extend(d_gp_diag.get("alt_progs") or [])
            all_defs.extend(d_gp_diag.get("alt_defs") or [])
            if d_gp_diag.get("dict_vals"):
                all_dict_vals.update(d_gp_diag["dict_vals"])

        # 2d. DAG Deep Time Budget (2.0x + deeper superopt; skipped in fast_audit/final_test for speed)
        if not is_compact:
            d_deep_diag: dict[str, Any] = {}
            p_d_deep, ok_dd = _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="DAG_U_DEEP_2X", stage_group="dag",
                fn=lambda: submit.dag_synthesizer_solve(
                    pz, ram_gb="auto", _diag_out=d_deep_diag, _superopt_s=3.5,
                    gpu_pre_edges=comb_gpu_edges or None, sa_threads=sa_thr,
                    skip_internal_gpu=False, max_time_s=dag_base_bud * 2.0,
                ),
                dict_vals_fn=lambda _: d_deep_diag.get("dict_vals"),
                log_subphases=True, log_prefix=pfx,
            )
            if ok_dd:
                _collect(p_d_deep)
            all_progs.extend(d_deep_diag.get("alt_progs") or [])
            all_defs.extend(d_deep_diag.get("alt_defs") or [])
            if d_deep_diag.get("dict_vals"):
                all_dict_vals.update(d_deep_diag["dict_vals"])
            _flush_gpu_audit(gpu_audit_csv, pz.id, "DAG_U_DEEP_2X", print_summary=True)

        # 2e. Rational-Trunk, Pre-Mult & Depth-4 Cone Specialist (`SPEC_MUL_RT`)
        if hasattr(submit, "solve_multiplicative_rational_trunks") and pz.value_limit >= (1 << 18) and n_t >= 4:
            rt_diag: dict[str, Any] = {}
            rt_bud = 5.0 if aud.family == "multiplicative" else 3.5
            p_rt, ok_rt = _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="SPEC_MUL_RT", stage_group="dag",
                fn=lambda: submit.solve_multiplicative_rational_trunks(
                    pz, ram_gb="auto", sa_threads=sa_thr, time_budget_s=rt_bud,
                    audit=aud, extra_recipes=comb_gpu_edges or None, out_diag=rt_diag,
                ),
                extra_fn=lambda _: {
                    "roots": rt_diag.get("latent_roots", 0),
                    "hubs": rt_diag.get("joint_hubs", 0),
                    "edges": rt_diag.get("edges_pooled", 0),
                },
                log_subphases=True, log_prefix=pfx,
            )
            if ok_rt:
                _collect(p_rt)
            if rt_diag.get("pathway_edges"):
                comb_gpu_edges = list(dict.fromkeys(list(comb_gpu_edges) + list(rt_diag["pathway_edges"])))
        else:
            _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, "SPEC_MUL_RT", "dag", "vl_or_nt", log_prefix=pfx)

        # 2f. Bilinear-Trunk & Nested-Horner Specialist (`SPEC_SHD_BT`)
        if hasattr(submit, "solve_shared_bilinear_trunks") and pz.value_limit >= (1 << 20) and n_t >= 5:
            sb_diag: dict[str, Any] = {}
            sb_bud = 5.5 if aud.family == "shared" else 3.5
            p_sb, ok_sb = _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="SPEC_SHD_BT", stage_group="dag",
                fn=lambda: submit.solve_shared_bilinear_trunks(
                    pz, ram_gb="auto", sa_threads=sa_thr, time_budget_s=sb_bud,
                    audit=aud, extra_recipes=comb_gpu_edges or None, out_diag=sb_diag,
                ),
                extra_fn=lambda _: {
                    "trunks_k": sb_diag.get("trunks_k", 0),
                    "cov": sb_diag.get("cov", 0),
                    "edges": sb_diag.get("edges_pooled", 0),
                },
                log_subphases=True, log_prefix=pfx,
            )
            if ok_sb:
                _collect(p_sb)
            if sb_diag.get("pathway_edges"):
                comb_gpu_edges = list(dict.fromkeys(list(comb_gpu_edges) + list(sb_diag["pathway_edges"])))
        else:
            _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, "SPEC_SHD_BT", "dag", "vl_or_nt", log_prefix=pfx)
    else:
        all_dict_vals = set(aud.latent_hubs or ())
        for sk_n in ("DAG_LOCAL_NO_U", "DAG_PLUS_U_420M", "DAG_U_GPUPRE_EXT", "DAG_U_DEEP_2X", "SPEC_MUL_RT", "SPEC_SHD_BT"):
            _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, sk_n, "dag", "vl<40", log_prefix=pfx)

    # ---- Tier 3: Dual-T4 GPU-Native Solver (Cold vs Seeded vs Max-VRAM + Saddle Cuts) ----
    sa_thr = _cur_sa_thr()
    all_gn_edges: list[tuple[str, int, int, int]] = list(comb_gpu_edges)
    if pz.value_limit >= 40 and n_t >= 1:
        best_dag_seed = min(all_progs, key=len) if all_progs else None

        # 3a. Cold Start GPU-Native (proves Dual-T4 end-to-end strength without DAG seed)
        gn_cold_diag: dict[str, Any] = {}
        p_gnc, ok_gnc = _run_and_record_algo(
            profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
            puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
            bin_len=bin_len, best_ref=best_ref, algo_name="GPU_NATIVE_COLD", stage_group="gpu_native",
            fn=lambda: submit.gpu_native_solve_puzzle(
                pz, seed_prog=None, max_s2=160_000_000, wave0_cap=64_000_000,
                compile_trials=128, max_no_improve_waves=3, extra_basis=aud.latent_hubs or None,
                extra_recipes=comb_gpu_edges or None, time_budget_s=max(6.0, float(pol.gpu_time_budget_s)),
                max_saddle_cuts=2, cpsat_workers=sa_thr, sa_time=0.8, sa_threads=sa_thr,
                multi_gpu=True, require_nvrtc=True, run_host_sync=True,
                pre_probed_by_target=lat_bt_s1 or None, out_diag=gn_cold_diag,
            ),
            extra_fn=lambda _: {
                "waves": gn_cold_diag.get("waves_run", 0),
                "waves_gt0": gn_cold_diag.get("waves_gt0", 0),
                "commits": gn_cold_diag.get("saddle_commits", 0),
                "edges": len(gn_cold_diag.get("pathway_edges") or ()),
            },
            dict_vals_fn=lambda _: all_dict_vals | set(gn_cold_diag.get("discovered_hubs") or ()),
            log_prefix=pfx,
        )
        if ok_gnc:
            _collect(p_gnc)
        if gn_cold_diag.get("discovered_hubs"):
            all_dict_vals.update(gn_cold_diag["discovered_hubs"])
        all_gn_edges = list(dict.fromkeys(all_gn_edges + list(gn_cold_diag.get("pathway_edges") or ())))
        _flush_gpu_audit(gpu_audit_csv, pz.id, "GPU_NATIVE_COLD", print_summary=True)
        _cleanup_gpu_pools()

        # 3b. Production-Matched Seeded Dual-T4
        gn_std_diag: dict[str, Any] = {}
        p_gns, ok_gns = _run_and_record_algo(
            profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
            puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
            bin_len=bin_len, best_ref=best_ref, algo_name="GPU_NATIVE_SEED_STD", stage_group="gpu_native",
            fn=lambda: submit.gpu_native_solve_puzzle(
                pz, seed_prog=best_dag_seed,
                max_s2=max(pol.gpu_wave_max_cap, int(prof.get("gpu_mitm2_pool", 266_000_000))),
                wave0_cap=pol.gpu_wave0_cap,
                wave_max_cap=max(pol.gpu_wave_max_cap, int(prof.get("gpu_mitm2_pool", 266_000_000))),
                compile_trials=min(192, max(96, int(prof.get("compiler_trials", 192)))),
                max_no_improve_waves=2, extra_basis=aud.latent_hubs or None,
                extra_recipes=comb_gpu_edges or None,
                time_budget_s=max(4.0, float(pol.gpu_time_budget_s) * 0.85),
                max_saddle_cuts=pol.max_saddle_cuts, cpsat_workers=sa_thr,
                sa_time=1.0, sa_threads=sa_thr, multi_gpu=True, require_nvrtc=True,
                run_host_sync=(best_dag_seed is None),
                extra_seed_progs=sorted(all_progs, key=len)[:5] or None,
                pre_probed_by_target=lat_bt_s1 or None, out_diag=gn_std_diag,
            ),
            extra_fn=lambda _: {
                "waves": gn_std_diag.get("waves_run", 0),
                "waves_gt0": gn_std_diag.get("waves_gt0", 0),
                "commits": gn_std_diag.get("saddle_commits", 0),
                "edges": len(gn_std_diag.get("pathway_edges") or ()),
            },
            dict_vals_fn=lambda _: all_dict_vals | set(gn_std_diag.get("discovered_hubs") or ()),
            log_prefix=pfx,
        )
        if ok_gns:
            _collect(p_gns)
        if gn_std_diag.get("discovered_hubs"):
            all_dict_vals.update(gn_std_diag["discovered_hubs"])
        all_gn_edges = list(dict.fromkeys(all_gn_edges + list(gn_std_diag.get("pathway_edges") or ())))
        _flush_gpu_audit(gpu_audit_csv, pz.id, "GPU_NATIVE_SEED_STD", print_summary=True)
        _cleanup_gpu_pools()

        # 3c. Max-VRAM + 4 Saddle Cuts + Deep Wave Sweeps (Starts from current best & skips small Wave 0)
        gn_max_diag: dict[str, Any] = {}
        best_so_far_gn = min(all_progs, key=len) if all_progs else best_dag_seed
        w0_max_cap = max(pol.gpu_wave_max_cap, min(int(prof.get("gpu_mitm2_pool", 266_000_000)), 240_000_000))
        gn_max_recipes = (
            list(dict.fromkeys(list(comb_gpu_edges) + all_gn_edges))[:24_000]
            if (comb_gpu_edges or all_gn_edges) else None
        )
        p_gnm, ok_gnm = _run_and_record_algo(
            profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
            puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
            bin_len=bin_len, best_ref=best_ref, algo_name="GPU_NATIVE_MAX_VRAM", stage_group="gpu_native",
            fn=lambda: submit.gpu_native_solve_puzzle(
                pz, seed_prog=best_so_far_gn,
                max_s2=266_000_000, wave0_cap=w0_max_cap, wave_max_cap=266_000_000,
                compile_trials=224, max_no_improve_waves=4,
                extra_basis=aud.latent_hubs or None, extra_recipes=gn_max_recipes,
                time_budget_s=max(10.0, float(pol.gpu_time_budget_s) * 1.45),
                max_saddle_cuts=max(4, pol.max_saddle_cuts + 1),
                cpsat_workers=sa_thr, sa_time=1.4, sa_threads=sa_thr,
                multi_gpu=True, require_nvrtc=True, run_host_sync=False,
                extra_seed_progs=sorted(all_progs, key=len)[:6] or None,
                pre_probed_by_target=lat_bt_s1 or None, out_diag=gn_max_diag,
            ),
            extra_fn=lambda _: {
                "waves": gn_max_diag.get("waves_run", 0),
                "waves_gt0": gn_max_diag.get("waves_gt0", 0),
                "commits": gn_max_diag.get("saddle_commits", 0),
                "edges": len(gn_max_diag.get("pathway_edges") or ()),
            },
            dict_vals_fn=lambda _: all_dict_vals | set(gn_max_diag.get("discovered_hubs") or ()),
            log_prefix=pfx,
        )
        if ok_gnm:
            _collect(p_gnm)
        if gn_max_diag.get("discovered_hubs"):
            all_dict_vals.update(gn_max_diag["discovered_hubs"])
        all_gn_edges = list(dict.fromkeys(all_gn_edges + list(gn_max_diag.get("pathway_edges") or ())))
        _flush_gpu_audit(gpu_audit_csv, pz.id, "GPU_NATIVE_MAX_VRAM", print_summary=True)
        _cleanup_gpu_pools()

        # 3c2. Milestone 1 MID-40B-PEEL Single-T4 L2-HT Exact Solver (33..45b tier)
        if hasattr(submit, "mid40b_peel_gpu") and pz.value_limit >= (1 << 20) and 28 <= max_tb <= 46:
            m40_diag: dict[str, Any] = {}
            p_m40, ok_m40 = _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="SPEC_MID40B_PEEL", stage_group="gpu_native",
                fn=lambda: submit.mid40b_peel_gpu(
                    pz, seed_prog=None, extra_basis=aud.latent_hubs or None,
                    extra_recipes=comb_gpu_edges or None, sa_threads=sa_thr,
                    time_budget_s=6.0, skip_compile=False, out_diag=m40_diag,
                ),
                extra_fn=lambda _: {
                    "hits": m40_diag.get("targets_hit_total", 0),
                    "edges": m40_diag.get("edges_collected", 0),
                },
                log_prefix=pfx,
            )
            if ok_m40:
                _collect(p_m40)
            _flush_gpu_audit(gpu_audit_csv, pz.id, "SPEC_MID40B_PEEL", print_summary=True)
            _cleanup_gpu_pools()
        else:
            _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, "SPEC_MID40B_PEEL", "gpu_native", "bit_range", log_prefix=pfx)

        # 3d. Step 1 Dual-T4 Resident-Basis Streaming MitM (|deps(B)| <= 40, DivMod + Blocked-Bloom64)
        if hasattr(submit, "rb_smitm_solve_puzzle") and pz.value_limit >= (1 << 12):
            rb_diag: dict[str, Any] = {}
            rb_bud = 38.0 if pz.value_limit >= (1 << 47) else (18.0 if pz.value_limit >= (1 << 30) else 8.0)
            p_rb, ok_rb = _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="GPU_RB_SMITM", stage_group="gpu_native",
                fn=lambda: submit.rb_smitm_solve_puzzle(
                    pz, seed_prog=None, extra_basis=aud.latent_hubs or None,
                    max_basis_deps=40, max_s2=262_144, max_s3=44_000_000,
                    sa_threads=sa_thr, time_budget_s=rb_bud, multi_gpu=True,
                    compile_trials=160, out_diag=rb_diag,
                ),
                extra_fn=lambda _: {
                    "basis_len": rb_diag.get("basis_len", 0),
                    "w0_hits": rb_diag.get("targets_hit_w0", 0),
                    "tot_hits": rb_diag.get("targets_hit_total", 0),
                    "edges": rb_diag.get("edges_collected", 0),
                },
                log_prefix=pfx,
            )
            if ok_rb:
                _collect(p_rb)
            _flush_gpu_audit(gpu_audit_csv, pz.id, "GPU_RB_SMITM", print_summary=True)
            _cleanup_gpu_pools()
        else:
            _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, "GPU_RB_SMITM", "gpu_native", "vl<4096", log_prefix=pfx)

        # 3d2. RB-SMitM v2 Rolling Register Absorption (SPEC_RB_SMITM_V2)
        if hasattr(submit, "rb_smitm_rolling_absorb") and pz.value_limit >= (1 << 45) and n_t >= 6:
            rb2_diag: dict[str, Any] = {}
            rb2_seed = min(all_progs, key=len) if all_progs else None
            rb2_bud = 14.0 if is_fast else (16.0 if mode_s == "final_test" else 28.0)
            p_rb2, ok_rb2 = _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="SPEC_RB_SMITM_V2", stage_group="gpu_native",
                fn=lambda: submit.rb_smitm_rolling_absorb(
                    pz, seed_prog=rb2_seed, extra_basis=aud.latent_hubs or None,
                    n_trajectories=2, max_steps=10, max_basis_deps=40, max_s2=262_144, max_s3=44_000_000,
                    sa_threads=sa_thr, time_budget_s=rb2_bud, multi_gpu=True, compile_trials=160, out_diag=rb2_diag,
                ),
                extra_fn=lambda _: {
                    "waves": rb2_diag.get("waves_run", 0),
                    "commits": rb2_diag.get("commits", 0),
                    "edges": rb2_diag.get("edges_collected", 0),
                },
                log_prefix=pfx,
            )
            if ok_rb2:
                _collect(p_rb2)
            _flush_gpu_audit(gpu_audit_csv, pz.id, "SPEC_RB_SMITM_V2", print_summary=True)
            _cleanup_gpu_pools()
        else:
            _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, "SPEC_RB_SMITM_V2", "gpu_native", "vl<45b_or_small", log_prefix=pfx)

        # 3e. 3-Phase Peeling Hybrid Specialist (SPEC_MIX_HYB: Peel -> GPU RB-SMitM on T_hard -> Global Consolidation)
        if hasattr(submit, "solve_mixed_peeling_hybrid") and pz.value_limit >= (1 << 20) and n_t >= 5:
            mh_diag: dict[str, Any] = {}
            mh_bud = 38.0 if pz.value_limit >= (1 << 47) else (20.0 if pz.value_limit >= (1 << 30) else 10.0)
            p_mh, ok_mh = _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="SPEC_MIX_HYB", stage_group="gpu_native",
                fn=lambda: submit.solve_mixed_peeling_hybrid(
                    pz, ram_gb="auto", sa_threads=sa_thr, time_budget_s=mh_bud,
                    audit=aud, seed_prog=None, use_gpu=True, out_diag=mh_diag,
                ),
                extra_fn=lambda _: {
                    "bilinear_n": mh_diag.get("bilinear_n", 0),
                    "smooth_peel": mh_diag.get("smooth_peeled_n", 0),
                    "peeled": mh_diag.get("peeled_certain_n", 0),
                    "hard": mh_diag.get("hard_n", 0),
                    "gpu_hits": mh_diag.get("gpu_hits_hard", 0),
                },
                log_prefix=pfx,
            )
            if ok_mh:
                _collect(p_mh)
            _flush_gpu_audit(gpu_audit_csv, pz.id, "SPEC_MIX_HYB", print_summary=True)
            _cleanup_gpu_pools()
        else:
            _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, "SPEC_MIX_HYB", "gpu_native", "vl_or_nt", log_prefix=pfx)
    else:
        for sk_n in ("GPU_NATIVE_COLD", "GPU_NATIVE_SEED_STD", "GPU_NATIVE_MAX_VRAM", "SPEC_MID40B_PEEL", "GPU_RB_SMITM", "SPEC_RB_SMITM_V2", "SPEC_MIX_HYB"):
            _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, sk_n, "gpu_native", "vl<40", log_prefix=pfx)

    # ---- Tier 4: Controlled Post-Optimization & Recombination Alternatives ----
    sa_thr = _cur_sa_thr()
    if all_progs:
        base_best = min(all_progs, key=len)
        uniq_pool: list[list[submit.Instruction]] = []
        seen_sigs: set[tuple[tuple[str, int, int, int], ...]] = set()
        for pr_c in sorted(all_progs, key=len):
            if len(pr_c) < 3:
                continue
            sig_c = tuple((i.op, i.src1, i.src2, i.dst) for i in pr_c)
            if sig_c not in seen_sigs:
                seen_sigs.add(sig_c)
                uniq_pool.append(pr_c)
                if len(uniq_pool) >= 24:
                    break
        uniq_defs: list[dict[int, tuple[str, int, int]]] = []
        for dc in sorted(all_defs, key=len):
            if dc and not any(dc == ex for ex in uniq_defs):
                uniq_defs.append(dc)
                if len(uniq_defs) >= 64:
                    break

        _emit_log(f"{pfx}  [POST_COMMON_BASE      ] len={len(base_best)} | pool={len(uniq_pool)} progs, {len(uniq_defs)} defs, {len(all_gn_edges)} edges")

        if n_t >= 3 and uniq_pool:
            _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="POST_RECOMBINE_STD", stage_group="post",
                fn=lambda: submit.recombine_variants(
                    pz, uniq_pool, extra_defs=uniq_defs or None, extra_recipes=all_gn_edges or None,
                    cpsat_workers=sa_thr, time_limit=2.8, compile_trials=160,
                ),
                dict_vals_fn=lambda _: all_dict_vals,
                log_prefix=pfx,
            )
            p_rec_d, _ = _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="POST_RECOMBINE_DEEP", stage_group="post",
                fn=lambda: submit.recombine_variants(
                    pz, uniq_pool, extra_defs=uniq_defs or None, extra_recipes=all_gn_edges or None,
                    cpsat_workers=sa_thr, time_limit=6.5, compile_trials=224,
                ),
                dict_vals_fn=lambda _: all_dict_vals,
                log_subphases=True, log_prefix=pfx,
            )
        else:
            p_rec_d = None
            for sk_n in ("POST_RECOMBINE_STD", "POST_RECOMBINE_DEEP"):
                _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, sk_n, "post", "n_t<3", log_prefix=pfx)

        if len(base_best) >= 10 and pz.value_limit >= 40:
            if not is_compact:
                _run_and_record_algo(
                    profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                    puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                    bin_len=bin_len, best_ref=best_ref, algo_name="POST_SETWALK_STD", stage_group="post",
                    fn=lambda: submit.setwalk_optimize_program(
                        pz, base_best, time_budget=1.5, enable_pass3=True, compile_trials=128, n_threads=sa_thr,
                    ),
                    dict_vals_fn=lambda _: all_dict_vals,
                    log_prefix=pfx,
                )
            _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="POST_SETWALK_DEEP", stage_group="post",
                fn=lambda: submit.setwalk_optimize_program(
                    pz, base_best, time_budget=3.8, enable_pass3=True, compile_trials=224, n_threads=sa_thr,
                ),
                dict_vals_fn=lambda _: all_dict_vals,
                log_prefix=pfx,
            )
        else:
            for sk_n in ("POST_SETWALK_STD", "POST_SETWALK_DEEP"):
                _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, sk_n, "post", "len<10_or_tiny", log_prefix=pfx)

        lns_nodes = int(prof.get("mitm2_lns_nodes", 4_500_000))
        if len(base_best) >= 50 and pz.value_limit >= 40:
            _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="POST_MITM2_LNS", stage_group="post",
                fn=lambda: submit.mitm2_lns_optimize(
                    pz, base_best, max_nodes=lns_nodes, max_hubs=12, time_budget=3.0,
                ),
                dict_vals_fn=lambda _: all_dict_vals,
                log_prefix=pfx,
            )
            _flush_gpu_audit(gpu_audit_csv, pz.id, "POST_MITM2_LNS", print_summary=True)
        else:
            _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, "POST_MITM2_LNS", "post", "len<50", log_prefix=pfx)

        # 4d. Closer 2: GPU-CONE-LNS single-T4 Depth-5/6 macro-window rebuilder (`SPEC_GPU_CONE_LNS`)
        if hasattr(submit, "gpu_cone_lns_polish") and len(base_best) >= 12 and pz.value_limit >= 40:
            cone_diag_ab: dict[str, Any] = {}
            p_cone, ok_cone = _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="SPEC_GPU_CONE_LNS", stage_group="post",
                fn=lambda: submit.gpu_cone_lns_polish(
                    pz, base_best, time_budget_s=(10.0 if is_fast else 18.0), sa_threads=sa_thr, out_diag=cone_diag_ab,
                ),
                dict_vals_fn=lambda _: all_dict_vals,
                extra_fn=lambda _: {
                    "windows": cone_diag_ab.get("windows_run", 0),
                    "commits": cone_diag_ab.get("commits", 0),
                },
                log_prefix=pfx,
            )
            if ok_cone and len(p_cone) < len(base_best):
                _collect(p_cone)
            _flush_gpu_audit(gpu_audit_csv, pz.id, "SPEC_GPU_CONE_LNS", print_summary=True)
        else:
            _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, "SPEC_GPU_CONE_LNS", "post", "len<12", log_prefix=pfx)

        # 4e. Closer 3: Joint Small-Constant Spine Compression + Register-Aware Pebble Schedule (`POST_CONSOLIDATE_C3`)
        p_c3 = None
        if hasattr(submit, "joint_spine_compress") and len(base_best) >= 8 and pz.value_limit >= 40:
            def _run_c3() -> list[submit.Instruction]:
                cur_c3 = submit.joint_spine_compress(
                    pz, base_best, time_budget_s=2.0, cpsat_workers=sa_thr, compile_trials=128,
                )
                if not cur_c3 or not submit.verify_program(pz, cur_c3).valid:
                    cur_c3 = list(base_best)
                _, sp_c3 = _safe_defs_len(pz, cur_c3)
                if sp_c3 > 0 and hasattr(submit, "extract_program_defs") and hasattr(submit, "register_aware_pebble_schedule"):
                    defs_c3 = submit.extract_program_defs(pz, cur_c3) or {}
                    if defs_c3:
                        peb_c3 = submit.register_aware_pebble_schedule(
                            pz, defs_c3, cur_c3, time_budget_s=1.5, n_threads=sa_thr,
                        )
                        if peb_c3 and submit.verify_program(pz, peb_c3).valid and len(peb_c3) < len(cur_c3):
                            cur_c3 = peb_c3
                return cur_c3

            p_c3, ok_c3 = _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="POST_CONSOLIDATE_C3", stage_group="post",
                fn=_run_c3,
                dict_vals_fn=lambda _: all_dict_vals,
                log_prefix=pfx,
            )
            if ok_c3 and p_c3 is not None and len(p_c3) < len(base_best):
                _collect(p_c3)
        else:
            _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, "POST_CONSOLIDATE_C3", "post", "len<8_or_tiny", log_prefix=pfx)

        run_sa_tiny_ok = bool(pz.value_limit >= 40 and len(base_best) > 12)
        if run_sa_tiny_ok:
            if not is_compact:
                _run_and_record_algo(
                    profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                    puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                    bin_len=bin_len, best_ref=best_ref, algo_name="POST_SA_1S", stage_group="post",
                    fn=lambda: submit.postprocess(pz, base_best, run_annealing=True, annealing_budget=1.0, sa_threads=sa_thr),
                    dict_vals_fn=lambda _: all_dict_vals,
                    log_prefix=pfx,
                )
            _run_and_record_algo(
                profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
                puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
                bin_len=bin_len, best_ref=best_ref, algo_name="POST_SA_3S", stage_group="post",
                fn=lambda: submit.postprocess(pz, base_best, run_annealing=True, annealing_budget=3.0, sa_threads=sa_thr),
                dict_vals_fn=lambda _: all_dict_vals,
                log_prefix=pfx,
            )
        else:
            for sk_sa in ((("POST_SA_1S",) if not is_compact else ()) + ("POST_SA_3S",)):
                _record_skip(algo_csv, pz, aud.family, cls_lbl, n_t, vl_b, sk_sa, "post", "tiny_opt", log_prefix=pfx)

        def _full_chain() -> list[submit.Instruction]:
            cands_fc = [base_best]
            for cp in (p_rec_d, p_c3):
                if cp is not None and submit.verify_program(pz, cp).valid:
                    cands_fc.append(cp)
            cur = min(cands_fc, key=len)
            if pz.value_limit >= 40 and len(cur) > 12:
                _, sp_cur = _safe_defs_len(pz, cur)
                if sp_cur >= 3:
                    sa_pre = submit.postprocess(
                        pz, cur, run_annealing=True, annealing_budget=0.6, sa_threads=sa_thr,
                    )
                    if submit.verify_program(pz, sa_pre).valid and len(sa_pre) < len(cur):
                        cur = sa_pre
            if len(cur) >= 10 and pz.value_limit >= 40:
                sw_p = submit.setwalk_optimize_program(
                    pz, cur, time_budget=3.8, enable_pass3=True, compile_trials=224, n_threads=sa_thr,
                )
                if submit.verify_program(pz, sw_p).valid and len(sw_p) < len(cur):
                    cur = sw_p
            if len(cur) >= 50 and pz.value_limit >= 40:
                lns_p = submit.mitm2_lns_optimize(pz, cur, max_nodes=lns_nodes, max_hubs=12, time_budget=3.0)
                if submit.verify_program(pz, lns_p).valid and len(lns_p) < len(cur):
                    cur = lns_p
            if len(cur) >= 12 and pz.value_limit >= 40 and hasattr(submit, "joint_spine_compress"):
                sp_fc = submit.joint_spine_compress(
                    pz, cur, time_budget_s=1.8, cpsat_workers=sa_thr, compile_trials=128,
                )
                if sp_fc and submit.verify_program(pz, sp_fc).valid and len(sp_fc) < len(cur):
                    cur = sp_fc
            sa_p = submit.postprocess(
                pz, cur, run_annealing=bool(pz.value_limit >= 40 and len(cur) > 12),
                annealing_budget=2.5, sa_threads=sa_thr,
            )
            if submit.verify_program(pz, sa_p).valid and len(sa_p) < len(cur):
                cur = sa_p
            return cur

        _run_and_record_algo(
            profiler=profiler, algo_csv=algo_csv, subphase_csv=subphase_csv,
            puzzle=pz, family=aud.family, cls_label=cls_lbl, n_targets=n_t, vl_bits=vl_b,
            bin_len=bin_len, best_ref=best_ref, algo_name="POST_FULL_CHAIN", stage_group="post",
            fn=_full_chain,
            dict_vals_fn=lambda _: all_dict_vals,
            log_prefix=pfx,
        )
        _flush_gpu_audit(gpu_audit_csv, pz.id, "POST_FULL_CHAIN", print_summary=True)

    if rem_val is not None:
        with rem_val.get_lock():
            rem_val.value = max(0, int(rem_val.value) - 1)
    done_n = p_idx
    if done_val is not None:
        with done_val.get_lock():
            done_val.value += 1
            done_n = int(done_val.value)
    el_tot = time.monotonic() - t_phase0
    eta_m = (el_tot / float(max(1, done_n))) * float(max(0, total_puzzles - done_n)) / 60.0
    _emit_log(f"{pfx}  >> Puzzle {pz.id} best={best_ref[0]} [{done_n}/{total_puzzles}] | Phase A elapsed={el_tot/60.0:.1f}m | ETA={eta_m:.1f}m")
    return pz.id, best_ref[0]


def _phase_algo_worker_init(
    slot_counter,
    log_lock,
    req_qs,
    reply_map,
    n_gpus: int,
    busy_arr,
    free_mb_arr,
    ctx_dict: dict[str, Any],
) -> None:
    global _PA_LOG_LOCK, _PA_WORKER_CTX
    _PA_LOG_LOCK = log_lock
    _PA_WORKER_CTX = ctx_dict
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    with slot_counter.get_lock():
        slot = int(slot_counter.value)
        slot_counter.value += 1
    if req_qs is not None and reply_map is not None:
        submit.set_gpu_rpc_client(slot, req_qs, reply_map[slot], n_gpus, busy_arr=busy_arr, free_mb_arr=free_mb_arr)


def _phase_algo_worker_run(task: tuple[int, int, submit.Puzzle]) -> tuple[str, int]:
    p_idx, total_puzzles, pz = task
    return _eval_phase_algo_puzzle(p_idx, total_puzzles, pz, _PA_WORKER_CTX)


def phase_algorithms(workdir: str) -> None:
    """Run controlled per-algorithm & tuned-alternative ablation matrix on Dual-T4 + full Host RAM U (~90% RAM, 400% CPU)."""
    global _PA_LOG_LOCK
    cfg = _load_cfg(workdir)
    mode_s = str(cfg.get("mode", "fast_audit")).lower()
    is_fast = mode_s == "fast_audit"
    puzzles, meta = _load_bench_suite(workdir)
    algo_csv = os.path.join(workdir, "ablation_algorithms.csv")
    subphase_csv = os.path.join(workdir, "ablation_subphases.csv")
    gpu_audit_csv = os.path.join(workdir, "gpu_audit_events.csv")

    done_ids: set[str] = set()
    if cfg.get("resume_algorithms") and os.path.exists(algo_csv):
        by_p = defaultdict(set)
        for row in _read_csv_rows(algo_csv):
            by_p[row["puzzle_id"]].add(row["algo_name"])
        done_ids = {
            pid for pid, algos in by_p.items()
            if ("POST_FULL_CHAIN" in algos) or ("CLS_binary_shared" in algos and len(algos) >= 12)
        }

    rem_puzzles = [(i, pz) for i, pz in enumerate(puzzles, 1) if pz.id not in done_ids]
    n_cpu = os.cpu_count() or 4
    raw_w = cfg.get("workers")
    want_w = min(len(rem_puzzles), max(1, int(raw_w) if (raw_w is not None and int(raw_w) > 0) else n_cpu)) if rem_puzzles else 1
    use_fork_rpc = bool(want_w > 1 and os.name != "nt")
    n_workers = want_w if use_fork_rpc else 1

    print("=" * 92, flush=True)
    print(f"PHASE A: ALGORITHMS & PROFILER ({n_workers}x CoW Workers + Dual-T4 + Full Host RAM U)", flush=True)
    print(f"  Benchmark Suite : {len(puzzles)} puzzles | Resume Done: {len(done_ids)} | Workers: {n_workers}/{n_cpu}", flush=True)
    print("=" * 92, flush=True)

    # IMPORTANT: Disable parent-process CuPy init BEFORE any _snapshot_hw() telemetry call when using fork()!
    submit.set_debug_mode(False)
    submit.set_strict_deps(True)
    submit.set_gpu_multi_active(True)
    if use_fork_rpc:
        submit.set_gpu_allow_cupy_init(False)

    hw0 = _snapshot_hw()
    print(
        f"Pre-Init Hardware: RAM Used {hw0['ram_used_gb']:.2f}/{hw0['ram_total_gb']:.2f} GB "
        f"(Avail {hw0['ram_avail_gb']:.2f} GB, RSS {hw0['proc_rss_gb']:.2f} GB) | {hw0['gpu_line']}",
        flush=True,
    )

    if use_fork_rpc:
        env_rep = submit._check_environment_fork_safe(strict=True, require_gpu=True, use_subprocess=True)
    else:
        submit.set_gpu_allow_cupy_init(True)
        env_rep = submit.check_environment(strict=True, require_gpu=True)
    print(
        f"Env Verified: compilers={env_rep.get('compilers')} | "
        f"CUDA devices={len((env_rep.get('cuda') or {}).get('devices', []))}",
        flush=True,
    )

    # 1. Dual-T4 GPU Server / Kernel Warmup & Persistent GPU1 Lattice BEFORE fork()
    if callable(getattr(submit, "enable_gpu_audit", None)):
        submit.enable_gpu_audit(True)
    gpu_srv_handle = None
    mp_ctx = multiprocessing.get_context("fork") if use_fork_rpc else None
    t_g0 = time.monotonic()
    if use_fork_rpc and mp_ctx is not None:
        print(f"[Init 1/3] Launching Dedicated Dual-T4 GPU RPC Servers (workers={n_workers}, lat_max_nodes=0)...", flush=True)
        n_cuda = max(1, submit.detect_cuda_devices_safely())
        gpu_srv_handle = submit.start_gpu_servers(
            mp_ctx, num_workers=n_workers, n_gpus=n_cuda, lat_max_nodes=0, enable_audit=True,
        )
        init_reps = gpu_srv_handle.get("init_reports", [])
        n_warm = sum(int(r.get("warm", 0)) for r in init_reps)
        lat_rep = next((r.get("lat") for r in init_reps if (r.get("lat") or {}).get("ready")), {"ready": False, "max_nodes": 0})
        for rep_g in init_reps:
            for aud_ev in rep_g.get("audit") or ():
                if callable(getattr(submit, "enable_gpu_audit", None)) and getattr(submit, "_GPU_AUDIT_HOOK", None) is not None:
                    submit._GPU_AUDIT_HOOK.append(aud_ev)
        if n_cuda > 0 and n_warm == 0:
            submit.stop_gpu_servers(gpu_srv_handle)
            raise RuntimeError(f"Dual-T4 GPU RPC Servers failed to initialize CUDA cleanly: {init_reps}")
    else:
        print("[Init 1/3] Compiling Dual-T4 NVRTC CUDA kernels (lat_max_nodes=0 for full GPU1 headroom)...", flush=True)
        n_warm = submit.warm_up_cuda_kernels()
        lat_rep = {"ready": False, "max_nodes": 0}
    hw_g = _snapshot_hw()
    print(
        f"  Dual-T4 Ready ({time.monotonic() - t_g0:.1f}s): warmed={n_warm} GPU(s) | "
        f"Persistent Lattice={lat_rep} | {hw_g['gpu_line']}",
        flush=True,
    )
    _flush_gpu_audit(gpu_audit_csv, "__init__", "INIT_LATTICE", print_summary=True)

    # 2. Pre-build C++17 native libs + OR-Tools / egglog (pure CPU, fork-safe!)
    print("[Init 2/3] Compiling C++17 native libs + warming OR-Tools & Egglog...", flush=True)
    t_c0 = time.monotonic()
    submit.get_clib()
    submit.get_sa_clib()
    submit.get_mitm2_clib()
    submit.get_setwalk_clib()
    try:
        from ortools.sat.python import cp_model as _cp_warm  # noqa: F401
        submit._get_egglog_arith()
    except Exception:
        pass
    print(f"  C++17 Engines + OR-Tools + Egglog ready in {time.monotonic() - t_c0:.2f}s", flush=True)

    # 3. Build balanced Host RAM Universal U (leaving ~17 GB headroom for 4x D_local + Dual-T4 zero-copy pinned buffers)
    prof = submit.get_ram_profile("auto")
    prof_u_cap = int(prof.get("univ_cap", 500_000_000))
    if use_fork_rpc and hw0.get("ram_total_gb", 0.0) < 40.0:
        max_auto_u = min(prof_u_cap, 500_000_000)
    elif hw0.get("ram_total_gb", 0.0) >= 26.0 and hw0.get("ram_avail_gb", 0.0) >= 20.0:
        max_auto_u = max(prof_u_cap, 500_000_000)
    else:
        max_auto_u = prof_u_cap
    cfg_u_cap = cfg.get("u_cap")
    if cfg_u_cap is None or int(cfg_u_cap) <= 0:
        u_cap_target = max_auto_u
    else:
        u_cap_target = min(800_000_000, max(2_000_000, int(cfg_u_cap)))
    u_threads = min(16, max(1, n_cpu))
    print(
        f"[Init 3/3] Building Host RAM Universal U (target_cap={u_cap_target:,}, threads={u_threads}, mode={'fast_audit' if is_fast else cfg.get('mode')})...",
        flush=True,
    )
    t_u0 = time.monotonic()
    u_info = submit.init_universal_dict(ram_gb="auto", n_threads=u_threads, max_cap=u_cap_target)
    hw_u = _snapshot_hw()
    print(
        f"  Universal U ready ({time.monotonic() - t_u0:.1f}s): mode={u_info.get('mode')} | "
        f"{int(u_info.get('univ_size', 0)):,} nodes ({float(u_info.get('univ_gb', 0.0)):.2f} GB CoW shared) | "
        f"RAM Used {hw_u['ram_used_gb']:.2f}/{hw_u['ram_total_gb']:.2f} GB (RSS {hw_u['proc_rss_gb']:.2f} GB)",
        flush=True,
    )

    profiler = _SubphaseProfiler()
    wrapped = profiler.install()
    print(f"Installed Subphase Profiler on {len(wrapped)} solver phases.", flush=True)

    raw_sa = cfg.get("sa_threads")
    sa_thr = min(16, max(1, int(raw_sa) if (raw_sa is not None and int(raw_sa) > 0) else n_cpu))
    print(f"Configured solver concurrency: workers={n_workers}/{n_cpu} | sa_threads_cap={sa_thr} | GPU_pool={int(prof.get('gpu_mitm2_pool', 266_000_000)):,}", flush=True)
    t_phase0 = time.monotonic()
    pool_cm = None
    try:
        if rem_puzzles:
            log_lock = mp_ctx.Lock() if (use_fork_rpc and mp_ctx is not None) else None
            _PA_LOG_LOCK = log_lock
            rem_val = mp_ctx.Value("i", len(rem_puzzles)) if (use_fork_rpc and mp_ctx is not None) else None
            act_val = mp_ctx.Value("i", 0) if (use_fork_rpc and mp_ctx is not None) else None
            done_val = mp_ctx.Value("i", len(done_ids)) if (use_fork_rpc and mp_ctx is not None) else None
            ctx_dict: dict[str, Any] = {
                "profiler": profiler,
                "algo_csv": algo_csv,
                "subphase_csv": subphase_csv,
                "gpu_audit_csv": gpu_audit_csv,
                "meta": meta,
                "prof": prof,
                "u_info": u_info,
                "u_cap_target": u_cap_target,
                "is_fast": is_fast,
                "mode": mode_s,
                "n_cpu": n_cpu,
                "n_workers": n_workers,
                "rem_val": rem_val,
                "active_val": act_val,
                "done_val": done_val,
                "sa_thr": sa_thr,
                "t_phase0": t_phase0,
            }
            if use_fork_rpc and mp_ctx is not None and gpu_srv_handle is not None:
                os.environ.setdefault("OMP_NUM_THREADS", "1")
                os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
                os.environ.setdefault("MKL_NUM_THREADS", "1")
                slot_counter = mp_ctx.Value("i", 0)
                pool_cm = mp_ctx.Pool(
                    processes=n_workers,
                    initializer=_phase_algo_worker_init,
                    initargs=(
                        slot_counter,
                        log_lock,
                        gpu_srv_handle["req_qs"],
                        gpu_srv_handle["reply_map"],
                        gpu_srv_handle["n_gpus"],
                        gpu_srv_handle["busy_arr"],
                        gpu_srv_handle.get("free_mb_arr"),
                        ctx_dict,
                    ),
                )
                tasks = [(i, len(puzzles), pz) for i, pz in rem_puzzles]
                for _ in pool_cm.imap_unordered(_phase_algo_worker_run, tasks):
                    pass
                pool_cm.close()
                pool_cm.join()
                pool_cm = None
            else:
                for p_idx, pz in rem_puzzles:
                    _eval_phase_algo_puzzle(p_idx, len(puzzles), pz, ctx_dict)
    finally:
        if pool_cm is not None:
            try:
                pool_cm.terminate()
                pool_cm.join()
            except Exception:
                pass
        _PA_LOG_LOCK = None
        profiler.uninstall()
        if callable(getattr(submit, "enable_gpu_audit", None)):
            submit.enable_gpu_audit(False)
        if gpu_srv_handle is not None:
            try:
                submit.stop_gpu_servers(gpu_srv_handle)
            except Exception:
                pass
            submit.clear_gpu_rpc_client()
            submit.set_gpu_allow_cupy_init(True)
        else:
            submit.release_persistent_gpu_lattice()
            _cleanup_gpu_pools()
        submit.release_universal_dict()


# ---------------------------------------------------------------------------
# Phase B: End-to-End 4x CoW + Dual-T4 GPU Server Pipeline Presets
# ---------------------------------------------------------------------------

def _append_jsonl_locked(path: str, rec: dict[str, Any]) -> None:
    line = json.dumps(rec) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        if fcntl is not None:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            except Exception:
                pass
        f.write(line)
        f.flush()
        if fcntl is not None:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass


def phase_pipeline(workdir: str, preset: str, pass2_min_override: Optional[float] = None) -> None:
    """Run one full 4x-CoW + Dual-T4 GPU Server pipeline configuration on the pipeline CSV (>=10 puzzles)."""
    cfg = _load_cfg(workdir)
    mode_s = str(cfg.get("mode", "fast_audit")).lower()
    _, meta = _load_bench_suite(workdir)
    pipe_csv_cand = os.path.join(workdir, "bench_pipeline_puzzles.csv")
    bench_csv = pipe_csv_cand if os.path.exists(pipe_csv_cand) else os.path.join(workdir, "bench_puzzles.csv")
    puzzles = submit.load_puzzles(bench_csv)
    out_csv = os.path.join(workdir, f"pipe_{preset}_sub.csv")
    trace_jsonl = os.path.join(workdir, f"pipe_{preset}_trace.jsonl")
    pipe_csv = os.path.join(workdir, "ablation_pipelines.csv")
    if os.path.exists(trace_jsonl):
        os.remove(trace_jsonl)

    print("=" * 92, flush=True)
    print(f"PHASE B PIPELINE PRESET: {preset} ({len(puzzles)} puzzles, 4x CoW + Dual-T4 GPU Server)", flush=True)
    print("=" * 92, flush=True)

    # IMPORTANT: Apply preset patches cleanly BEFORE submit.run() calls fork() (NO CUDA init here!)
    orig_ram_prof = submit.get_ram_profile
    orig_audit = submit.audit_puzzle_latent_structure
    orig_solve = submit._solve_puzzle_with_telemetry
    orig_bmult = submit._effective_budget_mult
    sa_time = 1.0

    if preset == "P1_PROD_DEFAULT":
        sa_time = 1.4
    elif preset == "P2_FAST_PACED_065":
        sa_time = 0.6
        submit._effective_budget_mult = lambda: 0.65  # type: ignore[assignment]

        def _audit_fast(pz: submit.Puzzle) -> submit.LatentAuditReport:
            aud = orig_audit(pz)
            if aud.policy is not None:
                aud.policy = replace(
                    aud.policy,
                    max_saddle_cuts=min(2, int(aud.policy.max_saddle_cuts)),
                    dag_time_budget_s=max(2.0, float(aud.policy.dag_time_budget_s) * 0.70),
                    gpu_time_budget_s=max(2.5, float(aud.policy.gpu_time_budget_s) * 0.70),
                )
            return aud

        submit.audit_puzzle_latent_structure = _audit_fast  # type: ignore[assignment]
    elif preset == "P3_HIGH_BUDGET_175":
        sa_time = 1.8
        submit._effective_budget_mult = lambda: 1.75  # type: ignore[assignment]

        def _audit_deep(pz: submit.Puzzle) -> submit.LatentAuditReport:
            aud = orig_audit(pz)
            if aud.policy is not None:
                aud.policy = replace(
                    aud.policy,
                    dag_time_budget_s=float(aud.policy.dag_time_budget_s) * 1.40,
                    gpu_time_budget_s=float(aud.policy.gpu_time_budget_s) * 1.40,
                )
            return aud

        submit.audit_puzzle_latent_structure = _audit_deep  # type: ignore[assignment]
    elif preset == "P4_MAX_HW_SADDLE":
        sa_time = 1.5
        submit._effective_budget_mult = lambda: 1.35  # type: ignore[assignment]

        def _prof_max(ram_gb: str | float = "auto") -> dict[str, int | float | str]:
            p_d = dict(orig_ram_prof(ram_gb))
            tot_host_gb = 0.0
            try:
                tot_host_gb = float(submit.get_ram_telemetry().get("total_gb", 0.0) or 0.0)
            except Exception:
                tot_host_gb = 0.0
            if float(p_d.get("eff_gb", 0.0)) >= 20.0:
                u_max_p4 = 740_000_000 if tot_host_gb >= 40.0 else 500_000_000
                p_d.update({
                    "univ_cap": u_max_p4,
                    "univ_ht_pow": 31 if u_max_p4 >= 600_000_000 else 30,
                    "local_cap": 16_000_000,
                    "local_ht_pow": 25,
                    "local_scan": 4_000_000,
                    "per_bucket": 160_000,
                    "p2_cap": 8_000_000,
                    "milp_max_edges": 12_000,
                    "milp_time": 5.5,
                    "compiler_trials": 256,
                    "superopt_time": 4.5,
                    "mitm2_max_nodes": 8_000_000,
                    "mitm2_lns_nodes": 4_500_000,
                    "setwalk_time": 4.2,
                    "gpu_mitm2_pool": 266_000_000,
                })
            return p_d

        def _audit_max(pz: submit.Puzzle) -> submit.LatentAuditReport:
            aud = orig_audit(pz)
            if aud.policy is not None:
                aud.policy = replace(
                    aud.policy,
                    gpu_wave0_cap=max(int(aud.policy.gpu_wave0_cap), 200_000_000),
                    gpu_wave_max_cap=max(int(aud.policy.gpu_wave_max_cap), 266_000_000),
                    max_saddle_cuts=max(5, int(aud.policy.max_saddle_cuts) + 1),
                    dag_time_budget_s=float(aud.policy.dag_time_budget_s) * 1.30,
                    gpu_time_budget_s=float(aud.policy.gpu_time_budget_s) * 1.35,
                )
            return aud

        submit.get_ram_profile = _prof_max  # type: ignore[assignment]
        submit.audit_puzzle_latent_structure = _audit_max  # type: ignore[assignment]
    elif preset == "P5_SANTA100K_PASS1":
        sa_time = 0.4
        submit._effective_budget_mult = lambda: 1.0  # type: ignore[assignment]
        submit.audit_puzzle_latent_structure = orig_audit  # type: ignore[assignment]
    elif preset == "P6_SANTA100K_PASS2_10M":
        sa_time = 0.8
        submit._effective_budget_mult = lambda: 1.0  # type: ignore[assignment]
    else:
        raise ValueError(f"Unknown pipeline preset: {preset!r}")

    def _traced_solve(
        puzzle: submit.Puzzle,
        *,
        sa_time: float = 0.0,
        n_starts: int = 2,
        ram_gb: str | float = "auto",
        archived_prog: Optional[list[submit.Instruction]] = None,
        verbose: bool = False,
        sa_threads: int = 1,
        require_gpu: bool = False,
        pass_stage: int = 1,
        **extra_kw: Any,
    ) -> tuple[list[submit.Instruction], dict]:
        ts0 = time.perf_counter()
        prog, info = orig_solve(
            puzzle, sa_time=sa_time, n_starts=n_starts, ram_gb=ram_gb,
            archived_prog=archived_prog, verbose=verbose, sa_threads=sa_threads,
            require_gpu=require_gpu, pass_stage=pass_stage, **extra_kw,
        )
        dt_w = time.perf_counter() - ts0
        dlen, spills = _safe_defs_len(puzzle, prog)
        rss_gb = 0.0
        pss_gb = 0.0
        try:
            _tm_b = submit.get_ram_telemetry()
            rss_gb = float(_tm_b.get("proc_rss_gb", 0.0))
            pss_gb = float(_tm_b.get("proc_pss_gb", 0.0))
        except Exception:
            pass
        rec = {
            "puzzle_id": puzzle.id,
            "family": info.get("family") or (meta.get("puzzles", {}).get(puzzle.id, {}).get("family", "?")),
            "winner": info.get("winner", "?"),
            "len": len(prog),
            "defs_len": dlen,
            "spills": spills,
            "dt_s": round(dt_w, 3),
            "attr": info.get("attr") or {},
            "stage_times": {k: round(float(v), 3) for k, v in (info.get("stage_times") or {}).items()},
            "saddle_stats": info.get("saddle_stats") or {},
            "gpu_stats": info.get("gpu_stats") or {},
            "rss_gb": round(rss_gb, 3),
            "pss_gb": round(pss_gb, 3),
            "warnings": info.get("warnings") or [],
        }
        _append_jsonl_locked(trace_jsonl, rec)
        return prog, info

    submit._solve_puzzle_with_telemetry = _traced_solve  # type: ignore[assignment]

    cores = max(1, os.cpu_count() or 4)
    if preset == "P6_SANTA100K_PASS2_10M":
        if pass2_min_override is not None:
            p2_bud_m = float(pass2_min_override)
        elif cfg.get("pass2_budget_min") is not None:
            p2_bud_m = float(cfg["pass2_budget_min"])
        else:
            p2_bud_m = 5.0 if mode_s in ("fast_audit", "final_test") else 10.0
    else:
        p2_bud_m = 0.0
    t0 = time.monotonic()
    try:
        total_ops = submit.run(
            bench_csv,
            out_csv,
            cores=cores,
            sa_time=sa_time,
            ram_gb="auto",
            verbose=True,
            require_gpu=True,
            total_budget_min=p2_bud_m,
        )
    finally:
        submit.get_ram_profile = orig_ram_prof  # type: ignore[assignment]
        submit.audit_puzzle_latent_structure = orig_audit  # type: ignore[assignment]
        submit._solve_puzzle_with_telemetry = orig_solve  # type: ignore[assignment]
        submit._effective_budget_mult = orig_bmult  # type: ignore[assignment]
    wall_s = time.monotonic() - t0
    verified_ops = submit.replay_submission(bench_csv, out_csv)
    assert verified_ops == total_ops, f"Verification mismatch on {preset}: {verified_ops} vs {total_ops}"

    # Aggregate trace JSONL
    rows = []
    if os.path.exists(trace_jsonl):
        with open(trace_jsonl, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))

    verify_csv_path = os.path.join(workdir, f"verify_{preset}_report.csv")
    verify_json_path = os.path.join(workdir, f"verify_{preset}_summary.json")
    ver_summary = _verify_submission_detailed(
        bench_csv,
        out_csv,
        meta,
        pipe_rows=rows,
        report_csv=verify_csv_path,
        summary_json=verify_json_path,
        strict=True,
        label=preset,
    )

    stage_tot: Counter[str] = Counter()
    win_cnt: Counter[str] = Counter()
    tot_spills = 0
    tot_remat = 0
    tot_hub = 0
    tot_leaf = 0
    s_waves = 0
    s_commits = 0
    pk_g0 = 0.0
    pk_g1 = 0.0
    for r in rows:
        win_cnt[str(r.get("winner", "?"))] += 1
        tot_spills += int(r.get("spills", 0))
        at = r.get("attr") or {}
        tot_remat += int(at.get("remat", 0))
        tot_hub += int(at.get("shared_hub", 0))
        tot_leaf += int(at.get("target_leaf", 0))
        ss = r.get("saddle_stats") or {}
        s_waves += int(ss.get("waves_gt0", 0))
        s_commits += int(ss.get("saddle_commits", 0))
        for sk, sv in (r.get("stage_times") or {}).items():
            stage_tot[sk] += float(sv)
        gs = r.get("gpu_stats") or {}
        pk_g0 = max(pk_g0, float((gs.get("0") or gs.get(0) or {}).get("peak_vram_used_mb", 0.0)))
        pk_g1 = max(pk_g1, float((gs.get("1") or gs.get(1) or {}).get("peak_vram_used_mb", 0.0)))

    tot_spills = int(ver_summary.get("total_spills", tot_spills))
    hw_end = _snapshot_hw()
    pk_g0 = max(pk_g0, float(hw_end["gpu0_peak_mb"] or 0.0))
    pk_g1 = max(pk_g1, float(hw_end["gpu1_peak_mb"] or 0.0))
    bin_sum = int(meta.get("pipeline_binary_sum") or meta.get("binary_shared_sum") or 0)
    pct_vs_bin = round(100.0 * (total_ops - bin_sum) / float(bin_sum), 2) if bin_sum > 0 else 0.0

    pipe_meta_map = meta.get("pipeline_puzzles") or meta.get("puzzles") or {}
    pipe_pid_len: dict[str, int] = {}
    pipe_pid_fam: dict[str, str] = {}
    pipe_pid_bin: dict[str, int] = {}
    for r in rows:
        pid = str(r.get("puzzle_id") or "")
        if not pid:
            continue
        pipe_pid_len[pid] = int(r.get("len") or 0)
        pm = pipe_meta_map.get(pid) or (meta.get("puzzles") or {}).get(pid) or {}
        pipe_pid_fam[pid] = str(pm.get("family") or r.get("family") or "?")
        if int(pm.get("bin_len") or -1) > 0:
            pipe_pid_bin[pid] = int(pm["bin_len"])
    if os.path.exists(out_csv):
        with open(out_csv, newline="", encoding="utf-8") as f_sub_len:
            for row_s in csv.DictReader(f_sub_len):
                pid_s = str(row_s.get("id") or "")
                raw_s = str(row_s.get("program") or "")
                if pid_s and raw_s:
                    pipe_pid_len[pid_s] = len(submit.program_from_json(raw_s))
    for p in puzzles:
        if p.id not in pipe_pid_bin or pipe_pid_bin[p.id] <= 0:
            bp = submit.binary_shared_solve(p)
            if submit.verify_program(p, bp).valid:
                pipe_pid_bin[p.id] = len(bp)
        pipe_pid_fam.setdefault(p.id, str((pipe_meta_map.get(p.id) or {}).get("family") or submit.audit_puzzle_latent_structure(p).family))
    proj_1000 = _project_1000p_from_pairs(pipe_pid_len, pipe_pid_fam, pipe_pid_bin, meta)

    # Workload-weighted 1,000-puzzle projection (bench_puzzles are hardest tail, so compute both)
    sum_bench_w = float(meta.get("pipeline_weight_sum") or 0.0) or sum(
        float((meta.get("puzzles") or {}).get(p.id, {}).get("work_weight", 10.0)) for p in puzzles
    )
    ds_total_w = float(meta.get("dataset_total_weight") or 0.0)
    solve_s = sum(float(r.get("dt_s", 0.0)) for r in rows) / float(max(1, cores))
    init_s = max(0.0, wall_s - solve_s)
    solve_wall_s = max(0.0, wall_s - init_s)
    proj_linear_min = (init_s + solve_wall_s * (1000.0 / float(max(1, len(puzzles))))) / 60.0
    if ds_total_w > 0.0 and sum_bench_w > 0.0:
        proj_weighted_min = (init_s + solve_wall_s * (ds_total_w / sum_bench_w)) / 60.0
    else:
        proj_weighted_min = proj_linear_min

    _append_csv_row(
        pipe_csv,
        PIPELINE_CSV_FIELDS,
        {
            "preset": preset,
            "n_puzzles": len(puzzles),
            "valid_count": len(puzzles),
            "total_ops": total_ops,
            "total_vs_bin_pct": pct_vs_bin,
            "est_1000p_ops": proj_1000["est_1000p"],
            "wall_s": round(wall_s, 2),
            "init_s": round(init_s, 2),
            "solve_s": round(solve_s, 2),
            "proj_weighted_min": round(proj_weighted_min, 1),
            "proj_linear_min": round(proj_linear_min, 1),
            "kaggle_margin_weighted_min": round(540.0 - proj_weighted_min, 1),
            "ram_used_gb": hw_end["ram_used_gb"],
            "ram_total_gb": hw_end["ram_total_gb"],
            "ram_rss_gb": hw_end["proc_rss_gb"],
            "gpu0_peak_mb": round(pk_g0, 1),
            "gpu1_peak_mb": round(pk_g1, 1),
            "total_spills": tot_spills,
            "total_remat": tot_remat,
            "total_hub": tot_hub,
            "total_leaf": tot_leaf,
            "saddle_waves": s_waves,
            "saddle_commits": s_commits,
            "wins_json": json.dumps(dict(win_cnt)),
            "stage_times_json": json.dumps({k: round(v, 2) for k, v in stage_tot.most_common()}),
        },
    )
    print(
        f"\n[PRESET SUMMARY {preset}] valid={len(puzzles)}/{len(puzzles)} | ops={total_ops:,} "
        f"({pct_vs_bin:+.2f}% vs binary_shared) | Est1000p={proj_1000['est_1000p']:,} "
        f"(vs120k={proj_1000['delta_120k']:+,} {'<120k' if proj_1000['crosses_120k'] else '>=120k'} | "
        f"to100k={proj_1000['delta_100k']:+,}) | wall={wall_s:.1f}s "
        f"(weighted 1000p ETA={proj_weighted_min:.0f}m | linear={proj_linear_min:.0f}m) | "
        f"spills={tot_spills} remat={tot_remat} saddle_commits={s_commits}/{s_waves} | "
        f"GPU_peak=({pk_g0:.0f}MB, {pk_g1:.0f}MB)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Phase C: Automated Bottleneck, Gap, Marginal-Delta & Hardware Analysis
# ---------------------------------------------------------------------------

def _generate_visualizations(
    workdir: str,
    meta: dict[str, Any],
    algo_rows: list[dict[str, str]],
    sub_rows: list[dict[str, str]],
    pipe_rows: list[dict[str, str]],
    gpu_rows: list[dict[str, str]],
    summary_out: dict[str, Any],
) -> list[str]:
    """Render 4 high-signal diagnostic charts into `<workdir>/plots/` for inline notebook inspection."""
    try:
        import matplotlib  # type: ignore
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
        import numpy as np  # type: ignore
    except Exception as exc_plt:
        print(f"[warn] matplotlib unavailable ({exc_plt!r}); skipping PNG visualization generation.", flush=True)
        return []

    plots_dir = os.path.join(workdir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.grid": True, "grid.alpha": 0.25})
    saved_paths: list[str] = []

    # ---- Chart 1: GPU Workflow Audit (Phase Breakdown, Kernel Yield vs Time, Dual-T4 VRAM/Balance) ----
    if gpu_rows:
        try:
            # Pair probe_init/bfs/sort_y/kernels cleanly in chronological order per (puzzle, algo, dev)
            cycles: list[dict[str, Any]] = []
            cur_by_pad: dict[tuple[str, str, int], dict[str, Any]] = {}
            suf_rows_ev: list[dict[str, Any]] = []
            for r in gpu_rows:
                kd = r.get("kind", "")
                dv = int(float(r.get("dev_id") or 0))
                fj = json.loads(r.get("fields_json") or "{}")
                pid, an = r.get("puzzle_id", ""), r.get("algo_name", "")
                if kd in ("probe_init", "probe_bfs", "probe_sort_y"):
                    cur_by_pad.setdefault((pid, an, dv), {}).update(fj)
                elif kd == "probe_kernels":
                    rec = cur_by_pad.pop((pid, an, dv), {})
                    rec.update(fj)
                    rec["puzzle_id"] = pid
                    rec["algo_name"] = an
                    rec["dev_id"] = dv
                    cycles.append(rec)
                elif kd == "suffix_cones":
                    fj["puzzle_id"] = pid
                    fj["algo_name"] = an
                    fj["dev_id"] = dv
                    suf_rows_ev.append(fj)

            if cycles:
                fig, axes = plt.subplots(1, 3, figsize=(19, 6))
                # Panel A: Top slowest GPU kernel cycles
                scored_c = []
                for c in cycles:
                    tot_c = (
                        float(c.get("dt_s", 0.0)) + float(c.get("dt_sort_s", 0.0)) + float(c.get("dt_y_s", 0.0))
                        + float(c.get("dt_dense_s", 0.0)) + float(c.get("dt_s1_s", 0.0))
                        + float(c.get("dt_near_s", 0.0)) + float(c.get("dt_qnear_s", 0.0))
                        + float(c.get("dt_tp_s", 0.0)) + float(c.get("dt_hops_s", 0.0))
                        + float(c.get("dt_kback_s", 0.0)) + float(c.get("dt_hback_s", 0.0))
                        + float(c.get("dt_r2_s", 0.0))
                    )
                    scored_c.append((tot_c, c))
                top_c = [it[1] for it in sorted(scored_c, key=lambda x: -x[0])[:12]][::-1]
                labels_a = [
                    f"{c['puzzle_id'][-7:]} {c['algo_name'].replace('GPU_NATIVE_', 'GN_')[:11]} D{c['dev_id']}"
                    for c in top_c
                ]
                segs = [
                    ("BFS", [float(c.get("dt_s", 0.0)) for c in top_c], "#1f77b4"),
                    ("Sort+Y", [float(c.get("dt_sort_s", 0.0)) + float(c.get("dt_y_s", 0.0)) for c in top_c], "#ff7f0e"),
                    ("Dense+S1", [float(c.get("dt_dense_s", 0.0)) + float(c.get("dt_s1_s", 0.0)) for c in top_c], "#2ca02c"),
                    ("Near/QN/TP", [float(c.get("dt_near_s", 0.0)) + float(c.get("dt_qnear_s", 0.0)) + float(c.get("dt_tp_s", 0.0)) for c in top_c], "#9467bd"),
                    ("Hops", [float(c.get("dt_hops_s", 0.0)) for c in top_c], "#8c564b"),
                    ("kBack", [float(c.get("dt_kback_s", 0.0)) for c in top_c], "#e377c2"),
                    ("HBack", [float(c.get("dt_hback_s", 0.0)) for c in top_c], "#d62728"),
                    ("ResR2", [float(c.get("dt_r2_s", 0.0)) for c in top_c], "#17becf"),
                ]
                y_pos = np.arange(len(top_c))
                left_acc = np.zeros(len(top_c))
                for s_name, s_vals, s_col in segs:
                    arr_v = np.array(s_vals)
                    axes[0].barh(y_pos, arr_v, left=left_acc, label=s_name, color=s_col, alpha=0.9)
                    left_acc += arr_v
                for i_c, c in enumerate(top_c):
                    zc_s = "ZC" if c.get("zero_copy") else "PCIe"
                    axes[0].text(left_acc[i_c] + 0.1, i_c, f"{int(c.get('n_dict', 0))//1_000_000}M {zc_s}", va="center", fontsize=7.5)
                axes[0].set_yticks(y_pos)
                axes[0].set_yticklabels(labels_a, fontsize=8)
                axes[0].set_xlabel("GPU Time (s)")
                axes[0].set_title("GPU Kernel Cycle Breakdown (Top 12 Slowest)")
                axes[0].legend(loc="lower right", fontsize=7, ncol=2)

                # Panel B: Kernel Yield vs Time
                k_specs = [
                    ("dense_yj", "dt_dense_s", "hits_dense"),
                    ("s1_probe", "dt_s1_s", "hits_s1"),
                    ("qnear", "dt_qnear_s", "hits_qnear"),
                    ("tpair+res", "dt_tp_s", "tp_edges"),
                    ("hops", "dt_hops_s", "hits_hop"),
                    ("k_back", "dt_kback_s", "hits_kback"),
                    ("h_back", "dt_hback_s", "hits_hback"),
                ]
                for k_lbl, dt_k, hit_k in k_specs:
                    sx = sum(float(c.get(dt_k, 0.0)) for c in cycles)
                    sy = sum(int(c.get(hit_k, 0)) for c in cycles)
                    axes[1].scatter([sx], [sy], s=95, alpha=0.88)
                    axes[1].annotate(f"{k_lbl} ({sx:.1f}s, {sy})", (sx, sy), textcoords="offset points", xytext=(5, 4), fontsize=8)
                if suf_rows_ev:
                    sx_sf = sum(float(s.get("dt_s", 0.0)) for s in suf_rows_ev)
                    sy_sf = sum(int(s.get("hits", 0)) for s in suf_rows_ev)
                    axes[1].scatter([sx_sf], [sy_sf], s=110, marker="D", color="#d62728")
                    axes[1].annotate(f"suffix_cones ({sx_sf:.1f}s, {sy_sf})", (sx_sf, sy_sf), textcoords="offset points", xytext=(5, 4), fontsize=8, color="#d62728")
                axes[1].set_xlabel("Total Time Across Benchmark (s)")
                axes[1].set_ylabel("Total Hits / Edges Produced")
                axes[1].set_title("GPU Kernel Yield vs Time (Spot Zero-Yield Bottlenecks)")

                # Panel C: Dual-T4 GPU0 vs GPU1 Work & Zero-Copy Split
                d_times = {0: 0.0, 1: 0.0}
                d_zc = {0: [0, 0], 1: [0, 0]}  # [zc_count, pcie_count]
                for c in cycles:
                    dv = 0 if int(c.get("dev_id", 0)) == 0 else 1
                    d_times[dv] += (
                        float(c.get("dt_s", 0.0)) + float(c.get("dt_sort_s", 0.0)) + float(c.get("dt_y_s", 0.0))
                        + float(c.get("dt_dense_s", 0.0)) + float(c.get("dt_s1_s", 0.0))
                        + float(c.get("dt_near_s", 0.0)) + float(c.get("dt_qnear_s", 0.0))
                        + float(c.get("dt_tp_s", 0.0)) + float(c.get("dt_hops_s", 0.0))
                        + float(c.get("dt_kback_s", 0.0)) + float(c.get("dt_hback_s", 0.0))
                        + float(c.get("dt_r2_s", 0.0))
                    )
                    if c.get("zero_copy"):
                        d_zc[dv][0] += 1
                    else:
                        d_zc[dv][1] += 1
                g0_pk = max([float(r.get("gpu0_peak_mb") or 0.0) for r in algo_rows] or [0.0])
                g1_pk = max([float(r.get("gpu1_peak_mb") or 0.0) for r in algo_rows] or [0.0])
                x_g = np.array([0, 1])
                b_t = axes[2].bar(x_g - 0.18, [d_times[0], d_times[1]], width=0.35, color="#1f77b4", label="Compute Time (s)")
                ax2_r = axes[2].twinx()
                b_v = ax2_r.bar(x_g + 0.18, [g0_pk, g1_pk], width=0.35, color="#ff7f0e", alpha=0.85, label="Peak VRAM (MB)")
                ax2_r.axhline(15360.0, color="red", linestyle="--", linewidth=1.0, label="T4 15.36GB")
                axes[2].set_xticks(x_g)
                axes[2].set_xticklabels([
                    f"GPU0\nZC={d_zc[0][0]} PCIe={d_zc[0][1]}",
                    f"GPU1\nZC={d_zc[1][0]} PCIe={d_zc[1][1]}",
                ])
                axes[2].set_ylabel("Total Kernel Time (s)", color="#1f77b4")
                ax2_r.set_ylabel("Peak VRAM (MB)", color="#ff7f0e")
                axes[2].set_title("Dual-T4 Load Balance, VRAM & Zero-Copy Split")
                fig.tight_layout()
                p1 = os.path.join(plots_dir, "01_gpu_workflow_audit.png")
                fig.savefig(p1, dpi=140)
                plt.close(fig)
                saved_paths.append(p1)
        except Exception as exc_c1:
            print(f"[warn] Chart 1 failed: {exc_c1!r}", flush=True)

    # ---- Chart 2: Family x Algorithm Heatmap & Causal Ablation Waterfall ----
    if algo_rows:
        try:
            valid_by_pa: dict[tuple[str, str], dict[str, Any]] = {}
            best_by_p: dict[str, int] = defaultdict(lambda: 10**9)
            algos_seen = []
            for r in algo_rows:
                a = r["algo_name"]
                if a not in algos_seen:
                    algos_seen.append(a)
                if r.get("valid") == "1" and r.get("len"):
                    lv = int(r["len"])
                    valid_by_pa[(r["puzzle_id"], a)] = {"len": lv, "family": r["family"], "dt_s": float(r.get("dt_s") or 0.0)}
                    if lv < best_by_p[r["puzzle_id"]]:
                        best_by_p[r["puzzle_id"]] = lv

            key_algos = [a for a in (
                "CLS_cpu_mitm2", "DAG_LOCAL_NO_U", "DAG_PLUS_U_420M", "DAG_U_GPUPRE_EXT", "SPEC_MUL_RT", "SPEC_SHD_BT",
                "GPU_NATIVE_COLD", "GPU_NATIVE_SEED_STD", "GPU_NATIVE_MAX_VRAM", "GPU_RB_SMITM", "SPEC_MIX_HYB",
                "POST_RECOMBINE_DEEP", "POST_SETWALK_DEEP", "POST_FULL_CHAIN",
            ) if a in algos_seen]
            fams_present = [f for f in FAMILIES if any(r.get("family") == f for r in algo_rows)]
            if key_algos and fams_present:
                fig, axes = plt.subplots(1, 2, figsize=(18, 5.8))
                mat = np.full((len(fams_present), len(key_algos)), np.nan)
                for fi, fam in enumerate(fams_present):
                    f_pids = [pid for pid in best_by_p if any(valid_by_pa.get((pid, k), {}).get("family") == fam for k in algos_seen)]
                    for ai, a in enumerate(key_algos):
                        gaps = [
                            100.0 * (valid_by_pa[(pid, a)]["len"] - best_by_p[pid]) / float(max(1, best_by_p[pid]))
                            for pid in f_pids if (pid, a) in valid_by_pa
                        ]
                        if gaps:
                            mat[fi, ai] = statistics.mean(gaps)
                vmax_hm = max(5.0, float(np.nanpercentile(mat, 90)) if not np.all(np.isnan(mat)) else 15.0)
                im = axes[0].imshow(np.nan_to_num(mat, nan=vmax_hm), cmap="RdYlGn_r", aspect="auto", vmin=0.0, vmax=vmax_hm)
                axes[0].set_xticks(np.arange(len(key_algos)))
                axes[0].set_xticklabels([a.replace("GPU_NATIVE_", "GN_").replace("POST_", "P_") for a in key_algos], rotation=35, ha="right", fontsize=8)
                axes[0].set_yticks(np.arange(len(fams_present)))
                axes[0].set_yticklabels(fams_present)
                for fi in range(len(fams_present)):
                    for ai in range(len(key_algos)):
                        txt = f"{mat[fi, ai]:.1f}%" if not np.isnan(mat[fi, ai]) else "skip"
                        axes[0].text(ai, fi, txt, ha="center", va="center", fontsize=7.5, color="black")
                axes[0].set_title("Family x Algorithm Mean Gap % Above Puzzle Best (0% = Best)")
                fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

                # Panel B: Causal Deltas
                deltas = summary_out.get("deltas") or {}
                if deltas:
                    d_keys = list(deltas.keys())[::-1]
                    d_ops = [deltas[k]["sum_delta_ops"] for k in d_keys]
                    d_dt = [deltas[k]["mean_extra_dt_s"] for k in d_keys]
                    cols = ["#2ca02c" if v < 0 else ("#7f7f7f" if v == 0 else "#d62728") for v in d_ops]
                    y_d = np.arange(len(d_keys))
                    axes[1].barh(y_d, d_ops, color=cols, alpha=0.9)
                    axes[1].axvline(0.0, color="black", linewidth=0.9)
                    for i_d, (vo, vt) in enumerate(zip(d_ops, d_dt)):
                        off_x = -0.3 if vo < 0 else 0.3
                        ha_d = "right" if vo < 0 else "left"
                        axes[1].text(vo + off_x, i_d, f"{vo:+d} ops ({vt:+.1f}s/p)", va="center", ha=ha_d, fontsize=8)
                    axes[1].set_yticks(y_d)
                    axes[1].set_yticklabels(d_keys, fontsize=8.5)
                    axes[1].set_xlabel("Sum Delta Instructions vs Baseline (<0 Saves Instructions)")
                    axes[1].set_title("Marginal Contribution of Each Algorithmic Component")
                fig.tight_layout()
                p2 = os.path.join(plots_dir, "02_algo_family_gaps.png")
                fig.savefig(p2, dpi=140)
                plt.close(fig)
                saved_paths.append(p2)
        except Exception as exc_c2:
            print(f"[warn] Chart 2 failed: {exc_c2!r}", flush=True)

    # ---- Chart 3: Root-Cause Attribution to 100k & Internal CPU Subphases ----
    if algo_rows:
        try:
            best_by_p: dict[str, dict[str, Any]] = {}
            for r in algo_rows:
                if r.get("valid") == "1" and r.get("len"):
                    lv = int(r["len"])
                    pid = r["puzzle_id"]
                    if pid not in best_by_p or lv < best_by_p[pid]["len"]:
                        best_by_p[pid] = {
                            "len": lv,
                            "family": r["family"],
                            "hub": int(r.get("shared_hub") or 0),
                            "anc": int(r.get("dict_anc") or 0),
                            "leaf": int(r.get("target_leaf") or 0),
                            "glue": int(r.get("glue") or 0),
                            "remat": int(r.get("remat") or 0),
                            "spills": int(r.get("spills") or 0),
                        }
            if best_by_p:
                fig, axes = plt.subplots(1, 2, figsize=(18, 5.8))
                top_p = sorted(best_by_p.items(), key=lambda it: -it[1]["len"])[:12][::-1]
                y_p = np.arange(len(top_p))
                p_lbls = [f"{pid} ({d['family'][:5]})" for pid, d in top_p]
                attr_segs = [
                    ("shared_hub", "hub", "#2ca02c"),
                    ("dict_anc", "anc", "#1f77b4"),
                    ("target_leaf", "leaf", "#ff7f0e"),
                    ("glue", "glue", "#9467bd"),
                    ("spills", "spills", "#d62728"),
                ]
                left_p = np.zeros(len(top_p))
                for lb, ky, cl in attr_segs:
                    vals = np.array([d[ky] for _, d in top_p])
                    axes[0].barh(y_p, vals, left=left_p, label=lb, color=cl, alpha=0.9)
                    left_p += vals
                for i_p, (_, d) in enumerate(top_p):
                    axes[0].text(left_p[i_p] + 1.5, i_p, f"tot={d['len']} remat={d['remat']}", va="center", fontsize=8)
                axes[0].set_yticks(y_p)
                axes[0].set_yticklabels(p_lbls, fontsize=8.5)
                axes[0].set_xlabel("Instruction Count Breakdown")
                axes[0].set_title("100k Gap Attribution: Hubs vs Private Leaves, Glue & Spills")
                axes[0].legend(loc="lower right", fontsize=8)

                b_dict = summary_out.get("bottlenecks") or {}
                if b_dict:
                    top_b = list(b_dict.items())[:12][::-1]
                    b_names = [k for k, _ in top_b]
                    b_vals = [v["sum_self_s"] for _, v in top_b]
                    b_pcts = [v["share_pct"] for _, v in top_b]
                    y_b = np.arange(len(top_b))
                    axes[1].barh(y_b, b_vals, color="#17becf", alpha=0.9)
                    for i_b, (bv, bp) in enumerate(zip(b_vals, b_pcts)):
                        axes[1].text(bv + 0.1, i_b, f"{bv:.1f}s ({bp:.1f}%)", va="center", fontsize=8)
                    axes[1].set_yticks(y_b)
                    axes[1].set_yticklabels(b_names, fontsize=8.5)
                    axes[1].set_xlabel("Exclusive Self Time (s)")
                    axes[1].set_title("Top Internal CPU / CP-SAT / Compiler Subphase Bottlenecks")
                fig.tight_layout()
                p3 = os.path.join(plots_dir, "03_100k_gap_bottlenecks.png")
                fig.savefig(p3, dpi=140)
                plt.close(fig)
                saved_paths.append(p3)
        except Exception as exc_c3:
            print(f"[warn] Chart 3 failed: {exc_c3!r}", flush=True)

    # ---- Chart 4: End-to-End 4x CoW + Dual-T4 Pipeline Presets & Stage Time ----
    if pipe_rows:
        try:
            fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
            p_names = [r["preset"] for r in pipe_rows]
            p_ops = [int(r["total_ops"]) for r in pipe_rows]
            p_eta = [float(r["proj_weighted_min"]) for r in pipe_rows]
            x_pr = np.arange(len(p_names))
            axes[0].bar(x_pr - 0.18, p_ops, width=0.35, color="#2ca02c", label="Total Instructions")
            ax_e = axes[0].twinx()
            ax_e.bar(x_pr + 0.18, p_eta, width=0.35, color="#1f77b4", alpha=0.85, label="Weighted 1000p ETA (m)")
            ax_e.axhline(540.0, color="red", linestyle="--", linewidth=1.1, label="Kaggle 9h (540m)")
            axes[0].set_xticks(x_pr)
            axes[0].set_xticklabels(p_names, rotation=20, ha="right", fontsize=8.5)
            axes[0].set_ylabel("Benchmark Total Instructions", color="#2ca02c")
            ax_e.set_ylabel("Projected 1000-Puzzle Minutes", color="#1f77b4")
            axes[0].set_title("End-to-End 4x CoW + Dual-T4 Pipeline Tradeoff")

            all_st_keys = sorted({sk for r in pipe_rows for sk in json.loads(r.get("stage_times_json") or "{}").keys()})
            top_st_keys = sorted(
                all_st_keys,
                key=lambda k: -sum(float(json.loads(r.get("stage_times_json") or "{}").get(k, 0.0)) for r in pipe_rows),
            )[:8]
            bot_acc = np.zeros(len(p_names))
            for sk in top_st_keys:
                vals_sk = np.array([float(json.loads(r.get("stage_times_json") or "{}").get(sk, 0.0)) for r in pipe_rows])
                axes[1].bar(x_pr, vals_sk, bottom=bot_acc, label=sk)
                bot_acc += vals_sk
            axes[1].set_xticks(x_pr)
            axes[1].set_xticklabels(p_names, rotation=20, ha="right", fontsize=8.5)
            axes[1].set_ylabel("Cumulative Worker Stage Time (s)")
            axes[1].set_title("Pipeline Stage Time Attribution Across Presets")
            if top_st_keys:
                axes[1].legend(loc="upper left", fontsize=7.5, ncol=2)
            fig.tight_layout()
            p4 = os.path.join(plots_dir, "04_pipeline_scaling_100k.png")
            fig.savefig(p4, dpi=140)
            plt.close(fig)
            saved_paths.append(p4)
        except Exception as exc_c4:
            print(f"[warn] Chart 4 failed: {exc_c4!r}", flush=True)

    return saved_paths


def phase_analyze(workdir: str) -> None:
    """Generate automated bottleneck, gap, GPU workflow audit, and visualization reports."""
    meta_path = os.path.join(workdir, "bench_meta.json")
    algo_csv = os.path.join(workdir, "ablation_algorithms.csv")
    sub_csv = os.path.join(workdir, "ablation_subphases.csv")
    pipe_csv = os.path.join(workdir, "ablation_pipelines.csv")
    gpu_csv = os.path.join(workdir, "gpu_audit_events.csv")
    summary_json = os.path.join(workdir, "ablation_summary.json")

    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    algo_rows = _read_csv_rows(algo_csv)
    sub_rows = _read_csv_rows(sub_csv)
    pipe_rows = _read_csv_rows(pipe_csv)
    gpu_rows = _read_csv_rows(gpu_csv)

    print("=" * 98, flush=True)
    print("PHASE C: COMPREHENSIVE ABLATION, GPU WORKFLOW AUDIT & 100k GAP REPORT", flush=True)
    print("=" * 98, flush=True)

    summary_out: dict[str, Any] = {
        "suite": meta.get("family_counts", {}),
        "dataset_binary_sum": int(meta.get("dataset_binary_sum") or 0),
        "family_binary_sums": meta.get("family_binary_sums") or {},
        "algorithms": {},
        "stage_progression": [],
        "deltas": {},
        "gpu_audit": {},
        "bottlenecks": {},
        "pipelines": [],
        "plots": [],
    }

    # 1. Algorithm Leaderboard Across All Families
    if algo_rows:
        valid_by_pa: dict[tuple[str, str], dict[str, Any]] = {}
        best_by_p: dict[str, int] = defaultdict(lambda: 10**9)
        sample_fam: dict[str, str] = {}
        sample_bin: dict[str, int] = {}
        p_meta = meta.get("puzzles") or {}
        for pid, pinfo in p_meta.items():
            sample_fam[pid] = str(pinfo.get("family") or "?")
            if int(pinfo.get("bin_len") or -1) > 0:
                sample_bin[pid] = int(pinfo["bin_len"])
        algos_seen: list[str] = []
        for r in algo_rows:
            a = r["algo_name"]
            if a not in algos_seen:
                algos_seen.append(a)
            pid = r["puzzle_id"]
            if pid not in sample_fam and r.get("family"):
                sample_fam[pid] = r["family"]
            if r.get("valid") == "1" and r.get("len"):
                lv = int(r["len"])
                valid_by_pa[(pid, a)] = {
                    "len": lv,
                    "spills": int(r.get("spills") or 0),
                    "dt_s": float(r.get("dt_s") or 0.0),
                    "pct_bin": float(r["pct_vs_bin"]) if r.get("pct_vs_bin") not in ("", None) else None,
                    "family": r["family"],
                    "hub": int(r.get("shared_hub") or 0),
                    "leaf": int(r.get("target_leaf") or 0),
                    "anc": int(r.get("dict_anc") or 0),
                    "glue": int(r.get("glue") or 0),
                    "remat": int(r.get("remat") or 0),
                }
                if lv < best_by_p[pid]:
                    best_by_p[pid] = lv

        print("\n[1] ALGORITHM LEADERBOARD (OVERALL BENCHMARK SUITE + 1,000-PUZZLE PROJECTION)", flush=True)
        print(
            f"{'Algorithm':<23} {'Valid':>5} {'MeanLen':>8} {'MeanGap%':>9} {'Mean%vsBin':>11} "
            f"{'Wins':>5} {'Est1000p':>9} {'<120k?':>8} {'MeanSpill':>9} {'MeanDt(s)':>9}",
            flush=True,
        )
        print("-" * 111, flush=True)
        pids_all = sorted(best_by_p.keys())
        for pid in pids_all:
            if pid not in sample_bin and (pid, "CLS_binary_shared") in valid_by_pa:
                sample_bin[pid] = valid_by_pa[(pid, "CLS_binary_shared")]["len"]
        for a in algos_seen:
            recs = [valid_by_pa[(pid, a)] for pid in pids_all if (pid, a) in valid_by_pa]
            if not recs:
                continue
            gaps = [100.0 * (rc["len"] - best_by_p[pid]) / float(max(1, best_by_p[pid])) for pid in pids_all if (pid, a) in valid_by_pa for rc in [valid_by_pa[(pid, a)]]]
            pcts = [rc["pct_bin"] for rc in recs if rc["pct_bin"] is not None]
            wins = sum(1 for pid in pids_all if (pid, a) in valid_by_pa and valid_by_pa[(pid, a)]["len"] == best_by_p[pid])
            m_len = statistics.mean(rc["len"] for rc in recs)
            m_gap = statistics.mean(gaps)
            m_pct = statistics.mean(pcts) if pcts else 0.0
            m_spl = statistics.mean(rc["spills"] for rc in recs)
            m_dt = statistics.mean(rc["dt_s"] for rc in recs)
            algo_pid_len = {pid: valid_by_pa[(pid, a)]["len"] for pid in pids_all if (pid, a) in valid_by_pa}
            proj_a = _project_1000p_from_pairs(algo_pid_len, sample_fam, sample_bin, meta)
            pass_120k = "PASS" if proj_a["crosses_120k"] else f"+{proj_a['delta_120k'] // 1000}k"
            summary_out["algorithms"][a] = {
                "valid_n": len(recs),
                "mean_len": round(m_len, 2),
                "mean_gap_to_best_pct": round(m_gap, 2),
                "mean_pct_vs_bin": round(m_pct, 2),
                "wins": wins,
                "est_1000p": proj_a["est_1000p"],
                "delta_120k": proj_a["delta_120k"],
                "delta_100k": proj_a["delta_100k"],
                "crosses_120k": proj_a["crosses_120k"],
                "mean_spills": round(m_spl, 2),
                "mean_dt_s": round(m_dt, 2),
            }
            print(
                f"{a:<23} {len(recs):>5} {m_len:>8.1f} {m_gap:>+8.2f}% {m_pct:>+10.2f}% "
                f"{wins:>5} {proj_a['est_1000p']:>9,} {pass_120k:>8} {m_spl:>9.2f} {m_dt:>9.2f}",
                flush=True,
            )

        # 1b. Cumulative Stage Frontier Toward 120k -> 100k
        print("\n[1b] CUMULATIVE SOLVER STAGE PROGRESSION (Min Valid per Puzzle Across Tiers -> 120k / 100k)", flush=True)
        stage_groups = [
            ("S1_CLS_Only", ("CLS_binary_shared", "CLS_domain_spec", "CLS_value_beam_u", "CLS_cpu_mitm2")),
            ("S2_+DAG_Local_NoU", ("DAG_LOCAL_NO_U",)),
            ("S3_+DAG_U_420M", ("DAG_PLUS_U_420M",)),
            ("S4_+DAG_GPUPre_Deep", ("DAG_U_GPUPRE_EXT", "DAG_U_DEEP_2X")),
            ("S4b_+SPEC_MUL_RT", ("SPEC_MUL_RT",)),
            ("S4c_+SPEC_SHD_BT", ("SPEC_SHD_BT",)),
            ("S5_+GPU_Native", ("GPU_NATIVE_COLD", "GPU_NATIVE_SEED_STD", "GPU_NATIVE_MAX_VRAM")),
            ("S5a_+SPEC_MID40B_PEEL", ("SPEC_MID40B_PEEL",)),
            ("S5b_+GPU_RB_SMITM", ("GPU_RB_SMITM",)),
            ("S5b2_+SPEC_RB_SMITM_V2", ("SPEC_RB_SMITM_V2",)),
            ("S5c_+SPEC_MIX_HYB", ("SPEC_MIX_HYB",)),
            ("S6_+Post_Optimizers", ("POST_RECOMBINE_STD", "POST_RECOMBINE_DEEP", "POST_SETWALK_STD", "POST_SETWALK_DEEP", "POST_MITM2_LNS", "SPEC_GPU_CONE_LNS", "POST_CONSOLIDATE_C3", "POST_SA_1S", "POST_SA_3S", "POST_FULL_CHAIN")),
        ]
        print(
            f"{'CumulativeStage':<23} {'Cov':>5} {'SampleOps':>10} {'StageDrop':>10} {'vsBin%':>8} "
            f"{'Est1000p':>9} {'vs120k':>9} {'to100k':>9}",
            flush=True,
        )
        print("-" * 92, flush=True)
        cum_best: dict[str, int] = {}
        prev_sample_sum: Optional[int] = None
        for st_name, st_algos in stage_groups:
            if not any(a in algos_seen for a in st_algos):
                continue
            for pid in pids_all:
                cands = [valid_by_pa[(pid, a)]["len"] for a in st_algos if (pid, a) in valid_by_pa]
                if pid in cum_best:
                    cands.append(cum_best[pid])
                if cands:
                    cum_best[pid] = min(cands)
            sample_sum_st = sum(cum_best.get(pid, sample_bin.get(pid, 0)) for pid in sample_bin)
            drop_st = 0 if prev_sample_sum is None else (sample_sum_st - prev_sample_sum)
            prev_sample_sum = sample_sum_st
            proj_st = _project_1000p_from_pairs(cum_best, sample_fam, sample_bin, meta)
            st_rec = {
                "stage": st_name,
                "cov_n": proj_st["cov_n"],
                "sample_n": proj_st["sample_n"],
                "sample_ops": sample_sum_st,
                "stage_drop": drop_st,
                **proj_st,
            }
            summary_out["stage_progression"].append(st_rec)
            print(
                f"{st_name:<23} {proj_st['cov_n']:>2}/{proj_st['sample_n']:<2} {sample_sum_st:>10,} "
                f"{drop_st:>+10,} {proj_st['vs_bin_pct']:>+7.2f}% {proj_st['est_1000p']:>9,} "
                f"{proj_st['delta_120k']:>+9,} {proj_st['delta_100k']:>+9,}",
                flush=True,
            )

        # 2. Family Breakdown (Mean Gap % to Best Found)
        print("\n[2] FAMILY x ALGORITHM MATRIX (Mean Gap % above Puzzle Best; 0.0% = Best)", flush=True)
        key_algos = [a for a in (
            "CLS_cpu_mitm2", "DAG_LOCAL_NO_U", "DAG_PLUS_U_420M", "DAG_U_GPUPRE_EXT",
            "DAG_U_DEEP_2X", "SPEC_MUL_RT", "SPEC_SHD_BT", "SPEC_MID40B_PEEL",
            "GPU_NATIVE_COLD", "GPU_NATIVE_SEED_STD", "GPU_NATIVE_MAX_VRAM", "GPU_RB_SMITM",
            "SPEC_RB_SMITM_V2", "SPEC_MIX_HYB", "SPEC_GPU_CONE_LNS", "POST_CONSOLIDATE_C3", "POST_FULL_CHAIN",
        ) if a in algos_seen]
        hdr = f"{'Family':<15} " + " ".join(f"{a[:13]:>13}" for a in key_algos)
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for fam in FAMILIES:
            fam_pids = [pid for pid in pids_all if any(valid_by_pa.get((pid, k), {}).get("family") == fam for k in algos_seen)]
            if not fam_pids:
                continue
            cells = []
            for a in key_algos:
                vals = [
                    100.0 * (valid_by_pa[(pid, a)]["len"] - best_by_p[pid]) / float(max(1, best_by_p[pid]))
                    for pid in fam_pids if (pid, a) in valid_by_pa
                ]
                cells.append(f"{statistics.mean(vals):>+12.2f}%" if vals else f"{'N/A':>13}")
            print(f"{fam:<15} " + " ".join(cells), flush=True)

        # 3. Controlled Causal Ablation Deltas
        print("\n[3] CAUSAL ABLATION DELTAS (Paired Same-Puzzle Comparisons; negative = ops saved!)", flush=True)
        pairs = [
            ("Universal U Effect", "DAG_LOCAL_NO_U", "DAG_PLUS_U_420M"),
            ("GPU Pre-Discovery -> DAG", "DAG_PLUS_U_420M", "DAG_U_GPUPRE_EXT"),
            ("MUL-RT Specialist vs DAG+U", "DAG_PLUS_U_420M", "SPEC_MUL_RT"),
            ("SHD-BT Bilinear vs DAG+U", "DAG_PLUS_U_420M", "SPEC_SHD_BT"),
            ("DAG 2x Time + Deep Superopt", "DAG_U_GPUPRE_EXT", "DAG_U_DEEP_2X"),
            ("Seeded GPU-Native vs DAG+GPUPre", "DAG_U_GPUPRE_EXT", "GPU_NATIVE_SEED_STD"),
            ("Seeded vs Cold GPU-Native", "GPU_NATIVE_COLD", "GPU_NATIVE_SEED_STD"),
            ("Max VRAM + 4 Saddle vs Std GPU", "GPU_NATIVE_SEED_STD", "GPU_NATIVE_MAX_VRAM"),
            ("RB-SMitM vs Max-VRAM GPU-Native", "GPU_NATIVE_MAX_VRAM", "GPU_RB_SMITM"),
            ("RB-SMitM v2 vs RB-SMitM", "GPU_RB_SMITM", "SPEC_RB_SMITM_V2"),
            ("MIX-HYB vs RB-SMitM", "GPU_RB_SMITM", "SPEC_MIX_HYB"),
            ("MIX-HYB vs Max-VRAM GPU-Native", "GPU_NATIVE_MAX_VRAM", "SPEC_MIX_HYB"),
            ("GPU-CONE-LNS vs Base Best", "POST_RECOMBINE_STD", "SPEC_GPU_CONE_LNS"),
            ("Consolidate C3 vs Base Best", "POST_RECOMBINE_STD", "POST_CONSOLIDATE_C3"),
            ("Recombiner Deep vs Std", "POST_RECOMBINE_STD", "POST_RECOMBINE_DEEP"),
            ("SetWalk Deep vs Std", "POST_SETWALK_STD", "POST_SETWALK_DEEP"),
            ("Slack-SA 3s vs 1s", "POST_SA_1S", "POST_SA_3S"),
        ]
        print(f"{'Ablation Pair':<35} {'N':>3} {'SumDelta':>9} {'MeanDelta':>10} {'Improved':>9} {'ExtraTime(s)':>12}", flush=True)
        print("-" * 86, flush=True)
        for label, a0, a1 in pairs:
            common = [pid for pid in pids_all if (pid, a0) in valid_by_pa and (pid, a1) in valid_by_pa]
            if not common:
                continue
            ds = [valid_by_pa[(pid, a1)]["len"] - valid_by_pa[(pid, a0)]["len"] for pid in common]
            dts = [valid_by_pa[(pid, a1)]["dt_s"] - valid_by_pa[(pid, a0)]["dt_s"] for pid in common]
            imp_n = sum(1 for d in ds if d < 0)
            summary_out["deltas"][label] = {
                "n": len(common),
                "sum_delta_ops": sum(ds),
                "mean_delta_ops": round(statistics.mean(ds), 2),
                "improved_puzzles": imp_n,
                "mean_extra_dt_s": round(statistics.mean(dts), 2),
            }
            print(
                f"{label:<35} {len(common):>3} {sum(ds):>+9} {statistics.mean(ds):>+10.2f} "
                f"{imp_n:>4}/{len(common):<4} {statistics.mean(dts):>+11.2f}",
                flush=True,
            )

        # 4. Instruction Waste & Structural Gap Diagnosis (Hardest Puzzles)
        print("\n[4] STRUCTURAL INSTRUCTION ATTRIBUTION & REGISTER SPILL BOTTLENECKS (on Best Program)", flush=True)
        print(f"{'Puzzle':<13} {'Family':<14} {'Tgts':>4} {'Best':>5} {'Hub':>5} {'Leaf':>5} {'Anc':>5} {'Glue':>5} {'Spill':>5} {'Remat':>5}", flush=True)
        print("-" * 80, flush=True)
        worst_puzzles = []
        for pid in pids_all:
            b_len = best_by_p[pid]
            best_recs = [valid_by_pa[(pid, a)] for a in algos_seen if (pid, a) in valid_by_pa and valid_by_pa[(pid, a)]["len"] == b_len]
            if best_recs:
                rc = best_recs[0]
                nt_p = int((meta.get("puzzles") or {}).get(pid, {}).get("n_targets", 0) or 0)
                worst_puzzles.append((rc["spills"] + rc["remat"] + rc["glue"], pid, rc, nt_p))
        worst_puzzles.sort(key=lambda x: (-x[0], -x[2]["len"]))
        for _, pid, rc, nt_p in worst_puzzles[:12]:
            print(
                f"{pid:<13} {rc['family']:<14} {nt_p:>4} {rc['len']:>5} {rc['hub']:>5} "
                f"{rc['leaf']:>5} {rc['anc']:>5} {rc['glue']:>5} {rc['spills']:>5} {rc['remat']:>5}",
                flush=True,
            )

    # 4b. GPU Workflow Kernel & Zero-Copy Audit
    if gpu_rows:
        print("\n[4b] GPU WORKFLOW KERNEL, ZERO-COPY & SUFFIX-CONE AUDIT", flush=True)
        k_totals: dict[str, list[float]] = defaultdict(list)
        k_hits_tot: Counter[str] = Counter()
        zc_cnt = [0, 0]
        dev_dt: dict[int, float] = defaultdict(float)
        suf_stats = [0, 0, 0, 0.0]  # calls, hits, edges, dt
        wave_stats = [0, 0, 0, 0.0, 0.0]  # waves, commits, early_stops, gpu_dt, cpu_dt
        for r in gpu_rows:
            kd = r.get("kind", "")
            dv = int(float(r.get("dev_id") or 0))
            fj = json.loads(r.get("fields_json") or "{}")
            if kd == "probe_bfs":
                dev_dt[dv] += float(fj.get("dt_s", 0.0))
            elif kd == "probe_sort_y":
                if fj.get("zero_copy"):
                    zc_cnt[0] += 1
                else:
                    zc_cnt[1] += 1
                dev_dt[dv] += float(fj.get("dt_sort_s", 0.0)) + float(fj.get("dt_y_s", 0.0))
            elif kd == "probe_kernels":
                for klbl, dt_f, h_f in (
                    ("dense_yj", "dt_dense_s", "hits_dense"),
                    ("s1_probe", "dt_s1_s", "hits_s1"),
                    ("k_near", "dt_near_s", None),
                    ("k_qnear", "dt_qnear_s", "hits_qnear"),
                    ("tpair+res", "dt_tp_s", "tp_edges"),
                    ("stage2_hops", "dt_hops_s", "hits_hop"),
                    ("k_back", "dt_kback_s", "hits_kback"),
                    ("h_back", "dt_hback_s", "hits_hback"),
                    ("resident_r2", "dt_r2_s", None),
                ):
                    dv_t = float(fj.get(dt_f, 0.0))
                    k_totals[klbl].append(dv_t)
                    dev_dt[dv] += dv_t
                    if h_f:
                        k_hits_tot[klbl] += int(fj.get(h_f, 0))
            elif kd == "suffix_cones":
                suf_stats[0] += 1
                suf_stats[1] += int(fj.get("hits", 0))
                suf_stats[2] += int(fj.get("edges", 0))
                suf_stats[3] += float(fj.get("dt_s", 0.0))
            elif kd == "idle_vram_check":
                if (not ev.get("ok", True)) or ev.get("fn") in ("rb_smitm_wave", "gpu_cone_wave"):
                    out_lines.append(
                        f"{pfx}    [GPU_IDLE_VRAM dev={dv} fn={ev.get('fn')}] "
                        f"free={ev.get('free_gb')}GB used={ev.get('used_mb')}MB ok={ev.get('ok')}"
                    )
            elif kd == "idle_vram_warn":
                out_lines.append(
                    f"{pfx}    [GPU_IDLE_WARN dev={dv} fn={ev.get('fn')}] "
                    f"ctx_used={ev.get('ctx_used_mb')}MB pool_used={ev.get('pool_used_mb')}MB"
                )
            elif kd == "wave_summary":
                wave_stats[0] += 1
                if fj.get("committed"):
                    wave_stats[1] += 1
                if fj.get("early_stop"):
                    wave_stats[2] += 1
                wave_stats[3] += float(fj.get("dt_gpu_s", 0.0))
                wave_stats[4] += float(fj.get("dt_cpu_s", 0.0))
        print(f"  Zero-Copy Sort: zc_True={zc_cnt[0]}, PCIe_fallback={zc_cnt[1]} | GPU0={dev_dt.get(0, 0.0):.2f}s vs GPU1={dev_dt.get(1, 0.0):.2f}s", flush=True)
        print(f"  Suffix Cones: calls={suf_stats[0]} hits={suf_stats[1]} edges={suf_stats[2]} dt={suf_stats[3]:.2f}s | Waves: total={wave_stats[0]} commits={wave_stats[1]} early_stop={wave_stats[2]}", flush=True)
        print(f"  {'GPU Kernel':<16} {'Calls':>6} {'SumDt(s)':>10} {'MeanDt(s)':>10} {'Hits/Edges':>12}", flush=True)
        print("  " + "-" * 58, flush=True)
        for klbl, vals in sorted(k_totals.items(), key=lambda it: -sum(it[1])):
            st = sum(vals)
            print(f"  {klbl:<16} {len(vals):>6} {st:>10.2f} {statistics.mean(vals):>10.3f} {k_hits_tot.get(klbl, 0):>12}", flush=True)
        summary_out["gpu_audit"] = {
            "zc_true": zc_cnt[0],
            "zc_pcie": zc_cnt[1],
            "gpu0_s": round(dev_dt.get(0, 0.0), 2),
            "gpu1_s": round(dev_dt.get(1, 0.0), 2),
            "suffix_calls": suf_stats[0],
            "suffix_hits": suf_stats[1],
            "suffix_edges": suf_stats[2],
            "waves_total": wave_stats[0],
            "waves_committed": wave_stats[1],
            "kernels": {k: {"sum_s": round(sum(v), 2), "hits": k_hits_tot.get(k, 0)} for k, v in k_totals.items()},
        }

    # 5. Subphase Self-Time Bottleneck Ranking
    if sub_rows:
        sp_self: dict[str, list[float]] = defaultdict(list)
        sp_inc: dict[str, list[float]] = defaultdict(list)
        sp_calls: Counter[str] = Counter()
        for r in sub_rows:
            sp_name = r["subphase"]
            sp_self[sp_name].append(float(r["dt_self_s"]))
            sp_inc[sp_name].append(float(r["dt_inc_s"]))
            sp_calls[sp_name] += int(float(r["calls"]))
        tot_self_all = sum(sum(v) for v in sp_self.values()) or 1.0
        print("\n[5] INTERNAL SUBPHASE TIME BOTTLENECKS (Aggregated Across Instrumented Runs)", flush=True)
        print(f"{'Subphase':<36} {'Calls':>6} {'SumSelf(s)':>11} {'Share%':>8} {'SumInc(s)':>10} {'MeanSelf(s)':>11}", flush=True)
        print("-" * 88, flush=True)
        for sp_name, vals in sorted(sp_self.items(), key=lambda kv: -sum(kv[1])):
            s_self = sum(vals)
            s_inc = sum(sp_inc[sp_name])
            pct = 100.0 * s_self / tot_self_all
            summary_out["bottlenecks"][sp_name] = {
                "calls": int(sp_calls[sp_name]),
                "sum_self_s": round(s_self, 2),
                "share_pct": round(pct, 2),
                "sum_inc_s": round(s_inc, 2),
            }
            print(
                f"{sp_name:<36} {sp_calls[sp_name]:>6} {s_self:>11.2f} {pct:>7.2f}% "
                f"{s_inc:>10.2f} {statistics.mean(vals):>11.3f}",
                flush=True,
            )

    # 6. End-to-End 4x CoW + Dual-T4 Pipeline Comparison
    if pipe_rows:
        print("\n[6] END-TO-END 4x CoW + DUAL-T4 GPU SERVER PIPELINE PRESETS", flush=True)
        print(
            f"{'Preset':<21} {'Ops':>7} {'vsBin%':>8} {'Est1000p':>9} {'<120k?':>8} {'Wall(s)':>8} {'Wt1000p':>8} "
            f"{'Spill':>6} {'Remat':>6} {'Saddle(C/W)':>12} {'GPU_Peak(MB)':>14}",
            flush=True,
        )
        print("-" * 124, flush=True)
        for r in pipe_rows:
            est_1000 = int(r.get("est_1000p_ops") or 0)
            if est_1000 <= 0:
                ds_bin_m = int(meta.get("dataset_binary_sum") or 0)
                ds_n_m = int(meta.get("dataset_n_puzzles") or 1000)
                if ds_bin_m > 0:
                    ratio_m = 1.0 + float(r["total_vs_bin_pct"]) / 100.0
                    est_1000 = int(round(ds_bin_m * ratio_m * (1000.0 / float(max(1, ds_n_m)))))
            d120 = est_1000 - 120_000 if est_1000 > 0 else 0
            p120_lbl = ("PASS" if est_1000 <= 120_000 else f"+{d120 // 1000}k") if est_1000 > 0 else "N/A"
            pr = {
                "preset": r["preset"],
                "total_ops": int(r["total_ops"]),
                "vs_bin_pct": float(r["total_vs_bin_pct"]),
                "est_1000p_ops": est_1000,
                "delta_120k": d120,
                "delta_100k": est_1000 - 100_000 if est_1000 > 0 else 0,
                "crosses_120k": (est_1000 > 0 and est_1000 <= 120_000),
                "wall_s": float(r["wall_s"]),
                "proj_weighted_min": float(r["proj_weighted_min"]),
                "proj_linear_min": float(r["proj_linear_min"]),
                "spills": int(r["total_spills"]),
                "remat": int(r["total_remat"]),
                "gpu0_peak_mb": float(r["gpu0_peak_mb"]),
                "gpu1_peak_mb": float(r["gpu1_peak_mb"]),
                "wins": json.loads(r["wins_json"]) if r.get("wins_json") else {},
                "stage_times": json.loads(r["stage_times_json"]) if r.get("stage_times_json") else {},
            }
            summary_out["pipelines"].append(pr)
            print(
                f"{r['preset']:<21} {pr['total_ops']:>7,} {pr['vs_bin_pct']:>+7.2f}% {est_1000:>9,} {p120_lbl:>8} "
                f"{pr['wall_s']:>8.1f} {pr['proj_weighted_min']:>7.0f}m {pr['spills']:>6} {pr['remat']:>6} "
                f"{r['saddle_commits']:>4}/{r['saddle_waves']:<7} {pr['gpu0_peak_mb']:.0f} / {pr['gpu1_peak_mb']:.0f}",
                flush=True,
            )
            print(f"   wins={pr['wins']} | stage_times={pr['stage_times']}", flush=True)

    # 7. Automated Bottleneck & Tuning Verdict
    print("\n[7] AUTOMATED DIAGNOSIS, BOTTLENECK SUMMARY & 120k / 100k TARGET VERDICT", flush=True)
    if summary_out["deltas"]:
        for k_d, v_d in summary_out["deltas"].items():
            verdict = "HELPS" if v_d["sum_delta_ops"] < 0 else ("NEUTRAL" if v_d["sum_delta_ops"] == 0 else "NO_NET_GAIN")
            print(
                f"  - {k_d:<35}: {verdict:<11} (sum={v_d['sum_delta_ops']:+d} ops across {v_d['n']}p, "
                f"extra_dt={v_d['mean_extra_dt_s']:+.2f}s/p)",
                flush=True,
            )
    if summary_out["stage_progression"]:
        last_st = summary_out["stage_progression"][-1]
        print(
            f"  Phase-A Cumulative Frontier ({last_st['stage']}): Est1000p={last_st['est_1000p']:,} | "
            f"<120k={'YES' if last_st['crosses_120k'] else 'NO'} (vs120k={last_st['delta_120k']:+,} | "
            f"to100k={last_st['delta_100k']:+,})",
            flush=True,
        )
    if summary_out["bottlenecks"]:
        top3 = list(summary_out["bottlenecks"].items())[:5]
        print("  Top Time-Consuming Subphases: " + ", ".join(f"{k} ({v['share_pct']}%)" for k, v in top3), flush=True)
    if summary_out["pipelines"]:
        feasible = [p for p in summary_out["pipelines"] if p["proj_weighted_min"] <= 510.0]
        best_p = min(feasible or summary_out["pipelines"], key=lambda p: (p["total_ops"], p["proj_weighted_min"]))
        est_bp = int(best_p.get("est_1000p_ops") or 0)
        v120_str = (
            f" | Est1000p={est_bp:,} (<120k={'YES' if best_p.get('crosses_120k') else 'NO'}, "
            f"vs120k={best_p.get('delta_120k', 0):+,}, to100k={best_p.get('delta_100k', 0):+,})"
            if est_bp > 0 else ""
        )
        print(
            f"  Best End-to-End Pipeline Preset: {best_p['preset']} "
            f"(ops={best_p['total_ops']:,}, weighted_1000p={best_p['proj_weighted_min']:.0f}m vs 540m Kaggle limit{v120_str})",
            flush=True,
        )

    plots = _generate_visualizations(workdir, meta, algo_rows, sub_rows, pipe_rows, gpu_rows, summary_out)
    summary_out["plots"] = plots
    if plots:
        print("\nGenerated Diagnostic Plots:", flush=True)
        for pp in plots:
            print(f"  - {pp}", flush=True)

    # 8. All-Families & All-Types Solution Verification Gate
    import glob as _glob
    verify_reports: dict[str, Any] = {}
    for vf in sorted(_glob.glob(os.path.join(workdir, "verify_*_summary.json"))):
        try:
            with open(vf, encoding="utf-8") as f_v:
                vd = json.load(f_v)
            lbl_v = str(vd.get("label") or os.path.basename(vf))
            verify_reports[lbl_v] = vd
        except Exception:
            pass
    summary_out["coverage_check"] = meta.get("coverage_check") or {}
    summary_out["verification"] = verify_reports

    print("\n[8] SOLUTION VERIFICATION GATE ACROSS ALL FAMILIES & PUZZLE TYPES", flush=True)
    cov_m = meta.get("coverage_check") or {}
    if cov_m:
        print(
            f"  Suite Coverage: families={cov_m.get('families')} (all={cov_m.get('all_families_covered')}) | "
            f"classes={cov_m.get('cls_labels')} (all={cov_m.get('all_cls_covered')}) | "
            f"fine_tiers={cov_m.get('fine_tiers')} (all={cov_m.get('all_fine_tiers_covered')}) | "
            f"seeds={cov_m.get('seed_buckets')}",
            flush=True,
        )
    for lbl_v, vd in verify_reports.items():
        print(
            f"  Verify [{lbl_v:<22}]: valid={vd.get('valid_count')}/{vd.get('n_puzzles')} "
            f"ops={vd.get('total_ops', 0):,} replay={vd.get('replay_ops', -1):,} "
            f"vsBin={vd.get('vs_bin_pct')}% spills={vd.get('total_spills', 0)} "
            f"PASS={vd.get('all_passed')}",
            flush=True,
        )

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)
    print(f"\nSaved complete JSON report to {summary_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Santa 2026 Kaggle GPU/RAM Ablation & Verification Suite")
    parser.add_argument("--phase", choices=["select", "algorithms", "pipeline", "analyze", "verify"], default=None)
    parser.add_argument("--preset", default="P5_SANTA100K_PASS1")
    parser.add_argument("--mode", default=None, help="Override config mode: fast_audit | final_test | quick | standard | deep")
    parser.add_argument("--puzzles", default=None, help="Override path to puzzles.csv")
    parser.add_argument("--puzzles-filter", default=None, help="Comma-separated puzzle IDs for targeted smoke runs")
    parser.add_argument("--sub-csv", default=None, help="Submission CSV path for --phase verify")
    parser.add_argument("--pass2-min", type=float, default=None, help="Override Pass-2 duration in minutes for P6 preset")
    parser.add_argument("--workdir", default=os.getcwd())
    parser.add_argument("--check-env", action="store_true", default=False)
    parser.add_argument("--require-gpu", action="store_true", default=False)
    args = parser.parse_args()

    if args.check_env:
        env_rep = submit.check_environment(strict=args.require_gpu, require_gpu=args.require_gpu)
        print(json.dumps(env_rep, indent=2))
        return
    if not args.phase:
        parser.error("--phase is required unless --check-env is passed")

    workdir = os.path.abspath(args.workdir)
    os.makedirs(workdir, exist_ok=True)
    if args.phase == "select":
        phase_select(workdir, mode_override=args.mode, puzzles_override=args.puzzles, puzzles_filter=args.puzzles_filter)
    elif args.phase == "algorithms":
        phase_algorithms(workdir)
    elif args.phase == "pipeline":
        phase_pipeline(workdir, args.preset, pass2_min_override=args.pass2_min)
    elif args.phase == "analyze":
        phase_analyze(workdir)
    elif args.phase == "verify":
        puz_p = submit.find_puzzles_path(args.puzzles)
        sub_p = args.sub_csv or os.path.join(workdir, "submission.csv")
        meta_p = os.path.join(workdir, "bench_meta.json")
        meta_d = json.load(open(meta_p, encoding="utf-8")) if os.path.exists(meta_p) else None
        _verify_submission_detailed(
            puz_p,
            sub_p,
            meta_d,
            report_csv=os.path.join(workdir, "verify_custom_report.csv"),
            summary_json=os.path.join(workdir, "verify_custom_summary.json"),
            strict=True,
            label=os.path.basename(sub_p),
        )


if __name__ == "__main__":
    main()
