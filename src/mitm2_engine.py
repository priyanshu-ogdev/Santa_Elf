"""
src/mitm2_engine.py
Multi-Step Exact Meet-in-the-Middle Engine (`C++17` CPU Packed Table +
Optional `CuPy` CUDA GPU Acceleration) + Rolling Multi-Target Solver +
Hub/Cone LNS Rebuilder.

Combines:
  1. Compact live-basis `S0 -> S1 -> D2 -> bounded S2 (S1*S1)` table builder
     with exact DAG recipe extraction and O(1) minimum-cost hash index.
  2. Six complementary exact probes per target:
     - Direct `D2/S2` membership (cost <= 3)
     - Sorted two-pointer `A +- B` (cost <= 5)
     - Multiplier-gap `T = X*y +- Z` (`y in S0 U S1`, `X, Z in D2/S2`) + depth-1 rem
     - Rational division `(X*y +- Z) / b` (`b in S0 U S1[:64]`)
     - 60-bit Anchor-Product Shrink (`T = X*Y +- rem` keeping top-K smallest residuals
       solved recursively by Probes 1..3, eliminating 12-27 op outliers)
     - Continued-Fraction Affine & Rational Target Bridges `T = (b*T_prev +- rem)/a`
  3. Optional CuPy CUDA GPU 2-step `S2` acceleration when a CUDA GPU + CuPy are present.
"""
from __future__ import annotations

import bisect
import ctypes
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from collections import Counter, defaultdict
from typing import Optional

from src.utils import Instruction, Puzzle, apply_op, diag_info, diag_warn, ensure_cuda_path, record_stage_time
from src.verifier import verify_program, quick_verify
from src.dag_compiler import compile_dag
from src.postpass import remove_dead_ops

import contextlib
import gc
import threading

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

# Detect optional CuPy CUDA GPU support gracefully (never required on CPU systems)
_HAS_CUPY_GPU: Optional[bool] = None
_GPU_WORKER_SLOT: Optional[int] = None
_GPU_MULTI_ACTIVE: bool = False
_GPU_SERVER_LOCAL: bool = False
_GPU_ALLOW_CUPY_INIT: bool = True
_GPU_RPC_CLIENT: Optional[tuple] = None  # (slot_id, req_qs_list, reply_qs, n_gpus, busy_arr)
_GPU_FREE_MB_ARR = None  # Optional shared mp.Array('i') tracking live per-GPU free MiB
_CUDA_COMPILE_LOCK = threading.Lock()
_CUDA_KERNELS_CACHE: dict[int, tuple] = {}
_GPU_AUDIT_HOOK: Optional[list[dict]] = None
_GPU_AUDIT_LOCK = threading.Lock()


def enable_gpu_audit(enabled: bool = True) -> list[dict]:
    """Enable/disable lightweight zero-overhead internal GPU telemetry event capture."""
    global _GPU_AUDIT_HOOK
    with _GPU_AUDIT_LOCK:
        if enabled:
            _GPU_AUDIT_HOOK = []
            return _GPU_AUDIT_HOOK
        prev = _GPU_AUDIT_HOOK or []
        _GPU_AUDIT_HOOK = None
        return prev


def drain_gpu_audit() -> list[dict]:
    """Return and clear accumulated GPU telemetry events (if audit is enabled)."""
    with _GPU_AUDIT_LOCK:
        if _GPU_AUDIT_HOOK is None:
            return []
        out = list(_GPU_AUDIT_HOOK)
        _GPU_AUDIT_HOOK.clear()
        return out


def _emit_gpu_event(kind: str, dev_id: int, **fields) -> None:
    if _GPU_AUDIT_HOOK is None:
        return
    rec = {"kind": kind, "dev_id": int(dev_id), "ts": round(time.perf_counter(), 6)}
    rec.update(fields)
    with _GPU_AUDIT_LOCK:
        if _GPU_AUDIT_HOOK is not None:
            _GPU_AUDIT_HOOK.append(rec)


def set_gpu_worker_slot(slot: int) -> None:
    """Pin current worker process to a deterministic GPU index `slot % n_devs`."""
    global _GPU_WORKER_SLOT
    _GPU_WORKER_SLOT = int(slot)


def set_gpu_multi_active(enabled: bool) -> None:
    """Enable/disable cooperative Dual-T4 execution for solo or batch-tail workers."""
    global _GPU_MULTI_ACTIVE
    _GPU_MULTI_ACTIVE = bool(enabled)


def set_gpu_allow_cupy_init(enabled: bool) -> None:
    """Prevent Parent process from touching CUDA runtime prior to `fork()`."""
    global _GPU_ALLOW_CUPY_INIT
    _GPU_ALLOW_CUPY_INIT = bool(enabled)


def set_gpu_rpc_client(slot: int, req_q, reply_qs: list, n_gpus: int = 2, busy_arr=None, free_mb_arr=None) -> None:
    """Route worker GPU probes to dedicated persistent Dual-T4 GPU Server processes."""
    global _GPU_RPC_CLIENT, _GPU_FREE_MB_ARR, _GPU_RPC_RR_TICK
    req_qs = list(req_q) if isinstance(req_q, (list, tuple)) else [req_q]
    _GPU_RPC_CLIENT = (int(slot), req_qs, list(reply_qs), max(1, int(n_gpus)), busy_arr)
    _GPU_FREE_MB_ARR = free_mb_arr
    _GPU_RPC_RR_TICK = 0


def clear_gpu_rpc_client() -> None:
    """Detach worker GPU RPC client cleanly."""
    global _GPU_RPC_CLIENT, _GPU_FREE_MB_ARR
    _GPU_RPC_CLIENT = None
    _GPU_FREE_MB_ARR = None


def _clear_exc_chain(exc: Optional[BaseException]) -> None:
    """Recursively detach tracebacks, __cause__, and __context__ so GPU buffers never stay pinned."""
    seen: set[int] = set()
    cur = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        nxt_c = getattr(cur, "__cause__", None)
        nxt_x = getattr(cur, "__context__", None)
        try:
            cur.__traceback__ = None
        except Exception:
            pass
        try:
            cur.__cause__ = None
        except Exception:
            pass
        try:
            cur.__context__ = None
        except Exception:
            pass
        cur = nxt_c if nxt_c is not None else nxt_x


def _release_cupy_dev_memory(
    cp_mod,
    dev_id: Optional[int],
    *,
    do_gc: bool = False,
    free_all_pinned: bool = True,
) -> None:
    """Synchronize CUDA stream/device before releasing default & pinned CuPy pools on `dev_id`."""
    if do_gc:
        gc.collect()
    if cp_mod is None or dev_id is None:
        return
    with cp_mod.cuda.Device(int(dev_id)):
        try:
            cp_mod.cuda.Stream.null.synchronize()
        except Exception:
            pass
        try:
            dev_sync = getattr(getattr(cp_mod.cuda, "runtime", None), "deviceSynchronize", None)
            if callable(dev_sync):
                dev_sync()
        except Exception:
            pass
        pool_def = None
        try:
            pool_def = cp_mod.get_default_memory_pool()
            if do_gc:
                gc.collect()
            pool_def.free_all_blocks()
        except Exception:
            pass
        if free_all_pinned:
            try:
                cp_mod.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass
        if do_gc and pool_def is not None:
            try:
                used_fn = getattr(pool_def, "used_bytes", None)
                if callable(used_fn) and int(used_fn()) > 0:
                    gc.collect()
                    pool_def.free_all_blocks()
                    if free_all_pinned:
                        cp_mod.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass


def is_gpu_pair_idle() -> bool:
    """
    Return True when dual GPUs are available and currently idle (`busy_arr` == [0, 0])
    without initializing CUDA in the caller process (fork-safe).
    """
    if _GPU_RPC_CLIENT is not None and not _GPU_SERVER_LOCAL:
        _, _, reply_qs, n_gpus, busy_arr = _GPU_RPC_CLIENT
        if n_gpus < 2 or len(reply_qs) < 2:
            return False
        if busy_arr is None:
            return True
        try:
            with busy_arr.get_lock():
                return int(busy_arr[0]) == 0 and int(busy_arr[1]) == 0
        except Exception:
            return False
    return bool(_GPU_MULTI_ACTIVE)


def has_gpu_rpc_overlap() -> bool:
    """Return True when dedicated external GPU RPC server processes handle GPU requests."""
    return _GPU_RPC_CLIENT is not None and not _GPU_SERVER_LOCAL


def _select_gpu_device(n_devs: int) -> int:
    nd = max(1, int(n_devs))
    if _GPU_WORKER_SLOT is not None:
        return int(_GPU_WORKER_SLOT) % nd
    return os.getpid() % nd


@contextlib.contextmanager
def _gpu_device_lock(dev_id: int, *, n_devs: int = 1, allow_steal: bool = False):
    """
    Acquire per-GPU exclusive lock; when `allow_steal=True` across multiple GPUs,
    non-blockingly try `dev_id`, then alternate GPUs (`0 <-> 1`), before blocking.
    Yields the locked GPU device index.
    """
    lock_f = None
    chosen = int(dev_id)
    try:
        import fcntl  # POSIX only (Kaggle Linux)
        nd = max(1, int(n_devs))
        cands = [chosen % nd] + ([(chosen + k) % nd for k in range(1, nd)] if allow_steal and nd >= 2 else [])
        if len(cands) >= 2:
            for d_cand in cands:
                lp = os.path.join(tempfile.gettempdir(), f"santa2026_cuda_gpu_{int(d_cand)}.lock")
                f_try = open(lp, "w+")
                try:
                    fcntl.flock(f_try.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    lock_f = f_try
                    chosen = d_cand
                    break
                except OSError:
                    try:
                        f_try.close()
                    except Exception:
                        pass
        if lock_f is None:
            chosen = int(dev_id)
            lock_path = os.path.join(tempfile.gettempdir(), f"santa2026_cuda_gpu_{chosen}.lock")
            lock_f = open(lock_path, "w+")
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
    except Exception:
        pass
    try:
        yield chosen
    finally:
        if lock_f is not None:
            try:
                import fcntl
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                lock_f.close()
            except Exception:
                pass


_CUDA_LAST_ERROR: Optional[str] = None
_GPU_PEAK_LOCK = threading.Lock()
_GPU_PEAK_STATS: dict[int, dict[str, float]] = {}


def _record_gpu_peak_stats(dev_id: int, n_dict: int, n_y: int, cp_mod=None) -> None:
    """Thread-safely record peak VRAM & resident table sizes observed on `dev_id`."""
    used_mb = 0.0
    tot_mb = 0.0
    if cp_mod is not None:
        try:
            mem_fn = getattr(getattr(cp_mod.cuda, "runtime", None), "memGetInfo", None)
            if callable(mem_fn):
                free_b, total_b = mem_fn()
                tot_mb = float(total_b) / (1024.0 * 1024.0)
                used_mb = max(0.0, float(total_b - free_b) / (1024.0 * 1024.0))
        except Exception:
            pass
    with _GPU_PEAK_LOCK:
        cur = _GPU_PEAK_STATS.get(int(dev_id), {})
        _GPU_PEAK_STATS[int(dev_id)] = {
            "peak_vram_used_mb": max(float(cur.get("peak_vram_used_mb", 0.0)), used_mb),
            "total_vram_mb": max(float(cur.get("total_vram_mb", 0.0)), tot_mb),
            "last_vram_used_mb": used_mb,
            "max_n_dict": float(max(int(cur.get("max_n_dict", 0)), int(n_dict))),
            "max_n_y": float(max(int(cur.get("max_n_y", 0)), int(n_y))),
            "probes": float(int(cur.get("probes", 0)) + 1),
        }


def merge_gpu_peak_stats(stats_map: dict[int, dict[str, float]]) -> None:
    """Merge remote GPU Server telemetry (`peak_vram_used_mb`, `max_n_dict`, ...) into local cache."""
    if not stats_map:
        return
    with _GPU_PEAK_LOCK:
        for d_k, st in stats_map.items():
            did = int(d_k)
            if did < 0:
                aud_list = st.get("events") if isinstance(st, dict) else None
                if aud_list and _GPU_AUDIT_HOOK is not None:
                    with _GPU_AUDIT_LOCK:
                        if _GPU_AUDIT_HOOK is not None:
                            _GPU_AUDIT_HOOK.extend(aud_list)
                continue
            cur = _GPU_PEAK_STATS.get(did, {})
            _GPU_PEAK_STATS[did] = {
                "peak_vram_used_mb": max(float(cur.get("peak_vram_used_mb", 0.0)), float(st.get("peak_vram_used_mb", 0.0))),
                "total_vram_mb": max(float(cur.get("total_vram_mb", 0.0)), float(st.get("total_vram_mb", 0.0))),
                "last_vram_used_mb": float(st.get("last_vram_used_mb", cur.get("last_vram_used_mb", 0.0))),
                "max_n_dict": float(max(int(cur.get("max_n_dict", 0)), int(st.get("max_n_dict", 0)))),
                "max_n_y": float(max(int(cur.get("max_n_y", 0)), int(st.get("max_n_y", 0)))),
                "probes": float(int(cur.get("probes", 0)) + int(st.get("probes", 0))),
            }


def snapshot_gpu_peak_stats() -> dict[int, dict[str, float]]:
    """Return a copy of recorded GPU peak statistics for RPC responses."""
    with _GPU_PEAK_LOCK:
        return {int(k): dict(v) for k, v in _GPU_PEAK_STATS.items()}


def get_gpu_telemetry() -> dict:
    """
    Collect live & peak Dual-GPU VRAM, node capacity, and optional `nvidia-smi`
    compute/memory utilization across visible CUDA devices.
    """
    gpus: list[dict] = []
    smi_by_idx: dict[int, dict] = {}
    smi_exe = shutil.which("nvidia-smi")
    if smi_exe:
        try:
            out = subprocess.check_output(
                [
                    smi_exe,
                    "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
            )
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 6:
                    idx = int(parts[0])
                    smi_by_idx[idx] = {
                        "name": parts[1],
                        "util_gpu_pct": float(parts[2]),
                        "util_mem_pct": float(parts[3]),
                        "used_mb": float(parts[4]),
                        "total_mb": float(parts[5]),
                    }
        except Exception:
            pass

    cupy_devs: dict[int, tuple[float, float]] = {}
    # Never import/touch CuPy in parent telemetry when nvidia-smi already answered (keeps fork() 100% CUDA-clean)
    if (not smi_by_idx) and _GPU_ALLOW_CUPY_INIT and _GPU_RPC_CLIENT is None:
        try:
            import cupy as cp  # type: ignore
            nd = int(cp.cuda.runtime.getDeviceCount())
            for d in range(nd):
                try:
                    with cp.cuda.Device(d):
                        free_b, total_b = cp.cuda.runtime.memGetInfo()
                        cupy_devs[d] = (
                            max(0.0, float(total_b - free_b) / (1024.0 * 1024.0)),
                            float(total_b) / (1024.0 * 1024.0),
                        )
                except Exception:
                    pass
        except Exception:
            pass

    with _GPU_PEAK_LOCK:
        all_ids = sorted(set(smi_by_idx.keys()) | set(cupy_devs.keys()) | set(_GPU_PEAK_STATS.keys()))
        peaks_copy = {k: dict(v) for k, v in _GPU_PEAK_STATS.items()}

    for d in all_ids:
        smi = smi_by_idx.get(d, {})
        cu_used, cu_tot = cupy_devs.get(d, (0.0, 0.0))
        pk = peaks_copy.get(d, {})
        tot_mb = smi.get("total_mb", 0.0) or cu_tot or float(pk.get("total_vram_mb", 0.0))
        live_mb = smi.get("used_mb", 0.0) or cu_used
        peak_mb = max(live_mb, float(pk.get("peak_vram_used_mb", 0.0)))
        gpus.append({
            "id": d,
            "name": smi.get("name", f"GPU{d}"),
            "used_mb": round(live_mb, 1),
            "peak_mb": round(peak_mb, 1),
            "total_mb": round(tot_mb, 1),
            "util_gpu_pct": smi.get("util_gpu_pct"),
            "util_mem_pct": smi.get("util_mem_pct"),
            "max_n_dict": int(pk.get("max_n_dict", 0)),
            "max_n_y": int(pk.get("max_n_y", 0)),
            "probes": int(pk.get("probes", 0)),
        })
    return {"gpus": gpus}


def format_gpu_telemetry_line(rep: Optional[dict] = None) -> str:
    """Return a concise single-line summary of GPU VRAM / utilization for logs."""
    if rep is None:
        rep = get_gpu_telemetry()
    parts: list[str] = []
    for g in rep.get("gpus", []):
        u_str = f", util {g['util_gpu_pct']:.0f}%" if g.get("util_gpu_pct") is not None else ""
        n_d = g.get("max_n_dict", 0)
        d_str = f", dict {n_d / 1e6:.1f}M" if n_d >= 100_000 else (f", dict {n_d:,}" if n_d > 0 else "")
        parts.append(
            f"GPU{g['id']} {g['used_mb']:.0f}/{g['total_mb']:.0f}MB (peak {g['peak_mb']:.0f}MB{u_str}{d_str})"
        )
    return " | ".join(parts)


def get_cuda_last_error() -> Optional[str]:
    """Return the most recent CUDA / NVRTC error message recorded on this worker."""
    return _CUDA_LAST_ERROR


def has_gpu_mitm() -> bool:
    """Return True iff CuPy and at least one CUDA device are usable."""
    global _HAS_CUPY_GPU, _CUDA_LAST_ERROR
    if _GPU_RPC_CLIENT is not None and not _GPU_SERVER_LOCAL:
        return True
    if _HAS_CUPY_GPU is not None:
        return _HAS_CUPY_GPU
    try:
        ensure_cuda_path()
        import cupy as cp  # type: ignore
        ensure_cuda_path(cp)
        n = cp.cuda.runtime.getDeviceCount()
        _HAS_CUPY_GPU = bool(n > 0)
    except Exception as exc:
        _CUDA_LAST_ERROR = f"{exc!r}"
        diag_warn("cuda_probe", "CuPy/CUDA unavailable in has_gpu_mitm()", exc)
        _HAS_CUPY_GPU = False
    return _HAS_CUPY_GPU


def warm_up_cuda_kernels() -> int:
    """
    Resolve `CUDA_PATH` and serially compile all 10 NVRTC kernels on GPU 0..N-1
    BEFORE launching concurrent Dual-T4 worker threads.
    """
    if not has_gpu_mitm():
        return 0
    try:
        import cupy as cp  # type: ignore
        ensure_cuda_path(cp)
        nd = max(1, int(cp.cuda.runtime.getDeviceCount()))
        warmed = 0
        for d_i in range(min(2, nd)):
            if _get_cuda_mitm_kernels(cp, d_i) is not None:
                warmed += 1
            _get_rb_smitm_kernels(cp, d_i)
            _get_cone_kernels(cp, d_i)
        return warmed
    except Exception:
        return 0


_CUDA_MITM_SRC = r"""
__device__ __forceinline__ unsigned long long m_hash64(unsigned long long x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__device__ __forceinline__ int ht_find_cost(
    const unsigned long long* __restrict__ ht,
    unsigned long long mask,
    unsigned int shift,
    unsigned long long v
) {
    if (v == 0ULL) return -1;
    unsigned long long tag_mask = (1ULL << shift) - 1ULL;
    unsigned long long idx = m_hash64(v) & mask;
    for (unsigned int probe = 0; probe < 192U; ++probe) {
        unsigned long long cur = ht[idx];
        if (cur == 0ULL) return -1;
        if ((cur >> shift) == v) return (int)(cur & tag_mask) - 1;
        idx = (idx + 1ULL) & mask;
    }
    return -1;
}

__device__ __forceinline__ unsigned long long pack_hit(
    unsigned int cost, unsigned int q_idx, unsigned int y_idx, int off, unsigned int qop
) {
    unsigned long long c_u = (unsigned long long)(cost & 0xFFU);
    unsigned long long q_u = (unsigned long long)(q_idx & 0xFFFFU);
    unsigned long long y_u = (unsigned long long)(y_idx & 0xFFFFFFFU);
    unsigned long long o_u = (unsigned long long)((off + 16) & 0xFF);
    unsigned long long m_u = (unsigned long long)(qop & 0xFU);
    return (c_u << 56) | (q_u << 40) | (y_u << 12) | (o_u << 4) | m_u;
}

extern "C" __global__
void k_ht_insert(
    const unsigned long long* __restrict__ vals,
    const unsigned char* __restrict__ costs,
    unsigned int n,
    unsigned long long* __restrict__ ht,
    unsigned long long mask,
    unsigned int shift
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long v = vals[i];
    if (v == 0ULL) return;
    unsigned long long c_tag = (unsigned long long)(costs[i] + 1U);
    unsigned long long tag_mask = (1ULL << shift) - 1ULL;
    if (c_tag > tag_mask) c_tag = tag_mask;
    unsigned long long key = (v << shift) | c_tag;
    unsigned long long idx = m_hash64(v) & mask;
    for (unsigned int probe = 0; probe < 192U; ++probe) {
        unsigned long long old = atomicCAS(&ht[idx], 0ULL, key);
        if (old == 0ULL) return;
        if ((old >> shift) == v) {
            while ((old & tag_mask) > c_tag) {
                unsigned long long prev = atomicCAS(&ht[idx], old, (v << shift) | c_tag);
                if (prev == old) break;
                old = prev;
                if ((old >> shift) != v) break;
            }
            return;
        }
        idx = (idx + 1ULL) & mask;
    }
}

extern "C" __global__
void k_mitm_direct(
    const unsigned long long* __restrict__ q_vals,
    const unsigned int* __restrict__ q_tidx,
    const unsigned char* __restrict__ q_basec,
    unsigned int n_q,
    const unsigned long long* __restrict__ ht,
    unsigned long long ht_mask,
    unsigned int shift,
    unsigned long long* __restrict__ best_packed
) {
    unsigned int qi = blockIdx.x * blockDim.x + threadIdx.x;
    if (qi >= n_q) return;
    unsigned long long qv = q_vals[qi];
    unsigned int ti = q_tidx[qi];
    unsigned int bc = (unsigned int)q_basec[qi];
    int cx = ht_find_cost(ht, ht_mask, shift, qv);
    if (cx >= 0) {
        unsigned int tc = bc + (unsigned int)cx;
        atomicMin(&best_packed[ti], pack_hit(tc, qi, 0U, 0, 0U));
    }
}

extern "C" __global__
void k_mitm_l1_join(
    const unsigned long long* __restrict__ q_vals,
    const unsigned int* __restrict__ q_tidx,
    const unsigned char* __restrict__ q_basec,
    unsigned int n_q,
    const unsigned long long* __restrict__ l1_vals,
    unsigned int n_l1,
    unsigned long long vl,
    const unsigned long long* __restrict__ ht,
    unsigned long long ht_mask,
    unsigned int shift,
    unsigned long long* __restrict__ best_packed
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long tot = (unsigned long long)n_q * (unsigned long long)n_l1;
    if (tid >= tot) return;
    unsigned int qi = (unsigned int)(tid / n_l1);
    unsigned int yi = (unsigned int)(tid - (unsigned long long)qi * n_l1);
    unsigned long long qv = q_vals[qi];
    unsigned int ti = q_tidx[qi];
    unsigned int bc = (unsigned int)q_basec[qi];
    if (bc + 2U >= (unsigned int)(best_packed[ti] >> 56)) return;
    unsigned long long y = l1_vals[yi];

    if (qv > y) {
        int cx = ht_find_cost(ht, ht_mask, shift, qv - y);
        if (cx >= 0) atomicMin(&best_packed[ti], pack_hit(bc + (unsigned int)cx + 2U, qi, yi, 100, 4U));
    }
    if (y <= vl - qv) {
        int cx = ht_find_cost(ht, ht_mask, shift, qv + y);
        if (cx >= 0) atomicMin(&best_packed[ti], pack_hit(bc + (unsigned int)cx + 2U, qi, yi, 100, 5U));
    }
    if (y > qv) {
        int cx = ht_find_cost(ht, ht_mask, shift, y - qv);
        if (cx >= 0) atomicMin(&best_packed[ti], pack_hit(bc + (unsigned int)cx + 2U, qi, yi, 100, 6U));
    }
    if (y > 1ULL && (qv % y) == 0ULL) {
        int cx = ht_find_cost(ht, ht_mask, shift, qv / y);
        if (cx >= 0) atomicMin(&best_packed[ti], pack_hit(bc + (unsigned int)cx + 2U, qi, yi, 100, 1U));
    }
    if (y > 1ULL && qv <= vl / y) {
        int cx = ht_find_cost(ht, ht_mask, shift, qv * y);
        if (cx >= 0) atomicMin(&best_packed[ti], pack_hit(bc + (unsigned int)cx + 2U, qi, yi, 100, 7U));
    }
}

extern "C" __global__
void k_mitm_xy_probe(
    const unsigned long long* __restrict__ q_vals,
    const unsigned int* __restrict__ q_tidx,
    const unsigned char* __restrict__ q_basec,
    unsigned int q_offset,
    unsigned int n_q_chunk,
    const unsigned long long* __restrict__ pool_vals,
    const unsigned char* __restrict__ pool_costs,
    unsigned int n_pool,
    const unsigned long long* __restrict__ pivots,
    unsigned int n_piv,
    unsigned int piv_step,
    const unsigned long long* __restrict__ y_vals,
    const unsigned char* __restrict__ y_costs,
    unsigned int n_y,
    unsigned long long vl,
    int off_rad,
    const unsigned long long* __restrict__ ht,
    unsigned long long ht_mask,
    unsigned int shift,
    unsigned long long* __restrict__ best_packed
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long tot = (unsigned long long)n_q_chunk * (unsigned long long)n_y;
    if (tid >= tot) return;
    unsigned int local_qi = (unsigned int)(tid / n_y);
    unsigned int yi = (unsigned int)(tid - (unsigned long long)local_qi * n_y);
    unsigned int qi = q_offset + local_qi;
    unsigned long long y = y_vals[yi];
    if (y <= 1ULL) return;
    unsigned int ti = q_tidx[qi];
    unsigned int bc = (unsigned int)q_basec[qi];
    unsigned int cy = (unsigned int)y_costs[yi];
    unsigned int cur_best = (unsigned int)(best_packed[ti] >> 56);
    if (bc + cy + 2U >= cur_best) return;

    unsigned long long qv = q_vals[qi];
    unsigned long long q = qv / y;
    unsigned long long x_lim = vl / y;

    // L2-cached pivot upper_bound -> narrow range in pool_vals
    unsigned int plo = 0U, phi = n_piv;
    while (plo < phi) {
        unsigned int mid = plo + ((phi - plo) >> 1);
        if (pivots[mid] <= q) plo = mid + 1U;
        else phi = mid;
    }
    unsigned int s_lo = (plo > 0U) ? ((plo - 1U) * piv_step) : 0U;
    unsigned int s_hi = (plo < n_piv) ? (plo * piv_step) : n_pool;
    if (s_hi > n_pool) s_hi = n_pool;
    while (s_lo < s_hi) {
        unsigned int mid = s_lo + ((s_hi - s_lo) >> 1);
        if (pool_vals[mid] < q) s_lo = mid + 1U;
        else s_hi = mid;
    }

    int bi = (int)s_lo;
    for (int off = -off_rad; off <= off_rad; ++off) {
        int idx = bi + off;
        if (idx < 0 || idx >= (int)n_pool) continue;
        unsigned long long x = pool_vals[idx];
        if (x <= 1ULL || x > x_lim) continue;
        unsigned int cx = (unsigned int)pool_costs[idx];
        cur_best = (unsigned int)(best_packed[ti] >> 56);
        if (bc + cx + cy + 1U >= cur_best) continue;
        unsigned long long prod = x * y;
        if (prod == qv) {
            atomicMin(&best_packed[ti], pack_hit(bc + cx + cy + 1U, qi, yi, off, 1U));
        } else if (bc + cx + cy + 2U < cur_best) {
            unsigned long long rem = (qv > prod) ? (qv - prod) : (prod - qv);
            int cr = ht_find_cost(ht, ht_mask, shift, rem);
            if (cr >= 0) {
                unsigned int tc = bc + cx + cy + (unsigned int)cr + 2U;
                if (tc < cur_best) {
                    unsigned int qop = (qv > prod) ? 2U : 3U;
                    atomicMin(&best_packed[ti], pack_hit(tc, qi, yi, off, qop));
                }
            }
        }
    }
}

extern "C" __global__
void k_mitm_sq_probe(
    const unsigned long long* __restrict__ q_vals,
    const unsigned int* __restrict__ q_tidx,
    const unsigned char* __restrict__ q_basec,
    unsigned int q_offset,
    unsigned int n_q_chunk,
    const unsigned long long* __restrict__ y_vals,
    const unsigned char* __restrict__ y_costs,
    unsigned int n_y,
    unsigned long long vl,
    const unsigned long long* __restrict__ ht,
    unsigned long long ht_mask,
    unsigned int shift,
    unsigned long long* __restrict__ best_packed
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long tot = (unsigned long long)n_q_chunk * (unsigned long long)n_y;
    if (tid >= tot) return;
    unsigned int local_qi = (unsigned int)(tid / n_y);
    unsigned int yi = (unsigned int)(tid - (unsigned long long)local_qi * n_y);
    unsigned int qi = q_offset + local_qi;
    unsigned long long s = y_vals[yi];
    if (s <= 1ULL || s > (vl / s)) return;
    unsigned int ti = q_tidx[qi];
    unsigned int bc = (unsigned int)q_basec[qi];
    unsigned int cy = (unsigned int)y_costs[yi];
    unsigned int cur_best = (unsigned int)(best_packed[ti] >> 56);
    if (bc + cy + 1U >= cur_best) return;

    unsigned long long qv = q_vals[qi];
    unsigned long long sq = s * s;
    if (sq == qv) {
        atomicMin(&best_packed[ti], pack_hit(bc + cy + 1U, qi, yi, 101, 8U));
        return;
    }
    if (bc + cy + 2U >= cur_best) return;
    unsigned long long rem = (qv > sq) ? (qv - sq) : (sq - qv);
    int cr = ht_find_cost(ht, ht_mask, shift, rem);
    if (cr >= 0) {
        unsigned int tc = bc + cy + (unsigned int)cr + 2U;
        if (tc < cur_best) {
            unsigned int qop = (qv > sq) ? 9U : 10U;
            atomicMin(&best_packed[ti], pack_hit(tc, qi, yi, 101, qop));
        }
    }
}

extern "C" __global__
void k_mitm_y_join(
    const unsigned long long* __restrict__ q_vals,
    const unsigned int* __restrict__ q_tidx,
    const unsigned char* __restrict__ q_basec,
    unsigned int q_offset,
    unsigned int n_q_chunk,
    const unsigned long long* __restrict__ y_vals,
    const unsigned char* __restrict__ y_costs,
    unsigned int n_y,
    unsigned long long vl,
    const unsigned long long* __restrict__ ht,
    unsigned long long ht_mask,
    unsigned int shift,
    unsigned long long* __restrict__ best_packed
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long tot = (unsigned long long)n_q_chunk * (unsigned long long)n_y;
    if (tid >= tot) return;
    unsigned int local_qi = (unsigned int)(tid / n_y);
    unsigned int yi = (unsigned int)(tid - (unsigned long long)local_qi * n_y);
    unsigned int qi = q_offset + local_qi;
    unsigned long long y = y_vals[yi];
    if (y <= 1ULL) return;
    unsigned int ti = q_tidx[qi];
    unsigned int bc = (unsigned int)q_basec[qi];
    unsigned int cy = (unsigned int)y_costs[yi];
    unsigned int cur_best = (unsigned int)(best_packed[ti] >> 56);
    if (bc + cy + 1U >= cur_best) return;

    unsigned long long qv = q_vals[qi];
    if (qv > y) {
        int cx = ht_find_cost(ht, ht_mask, shift, qv - y);
        if (cx >= 0) atomicMin(&best_packed[ti], pack_hit(bc + (unsigned int)cx + cy + 1U, qi, yi, 102, 11U));
    }
    if (y <= vl - qv) {
        int cx = ht_find_cost(ht, ht_mask, shift, qv + y);
        if (cx >= 0) atomicMin(&best_packed[ti], pack_hit(bc + (unsigned int)cx + cy + 1U, qi, yi, 102, 12U));
    }
    if (y > qv) {
        int cx = ht_find_cost(ht, ht_mask, shift, y - qv);
        if (cx >= 0) atomicMin(&best_packed[ti], pack_hit(bc + (unsigned int)cx + cy + 1U, qi, yi, 102, 13U));
    }
    if (qv <= vl / y) {
        int cx = ht_find_cost(ht, ht_mask, shift, qv * y);
        if (cx >= 0) atomicMin(&best_packed[ti], pack_hit(bc + (unsigned int)cx + cy + 1U, qi, yi, 102, 14U));
    }
    if ((qv % y) == 0ULL && qv > y) {
        int cx = ht_find_cost(ht, ht_mask, shift, qv / y);
        if (cx >= 0) atomicMin(&best_packed[ti], pack_hit(bc + (unsigned int)cx + cy + 1U, qi, yi, 102, 15U));
    }
}
__device__ __forceinline__ unsigned int u64_bitlen(unsigned long long x) {
    unsigned int b = 0U;
    if (x >= (1ULL << 32)) { x >>= 32; b += 32U; }
    if (x >= (1ULL << 16)) { x >>= 16; b += 16U; }
    if (x >= (1ULL << 8))  { x >>= 8;  b += 8U;  }
    if (x >= (1ULL << 4))  { x >>= 4;  b += 4U;  }
    if (x >= (1ULL << 2))  { x >>= 2;  b += 2U;  }
    if (x >= 2ULL)         { b += 1U; }
    return b + (x ? 1U : 0U);
}

__device__ __forceinline__ unsigned long long pack_meta_gpu(
    unsigned int pa, unsigned int pb, unsigned int op, unsigned int cost
) {
    return (((unsigned long long)(pa & 0xFFFFFFFU)) << 36)
         | (((unsigned long long)(pb & 0xFFFFFFFU)) << 8)
         | (((unsigned long long)(op & 3U)) << 6)
         | ((unsigned long long)(cost & 0x3FU));
}

__device__ __forceinline__ unsigned long long pack_rem_cand(
    unsigned long long rem,
    unsigned int b_cost,
    unsigned int qi,
    unsigned int yi,
    int off,
    unsigned int sign_bit
) {
    unsigned int bl = u64_bitlen(rem);
    unsigned int bl_c = (bl > 63U) ? 63U : bl;
    unsigned int bc_c = (b_cost > 31U) ? 31U : b_cost;
    unsigned int est_tot = bc_c + ((bl_c + 2U) >> 2);
    if (est_tot > 63U) est_tot = 63U;
    unsigned int bc_tie = (bc_c > 7U) ? 7U : bc_c;
    return (((unsigned long long)(est_tot & 0x3FU)) << 58)
         | (((unsigned long long)(bl_c & 0x3FU)) << 52)
         | (((unsigned long long)(bc_tie & 7U)) << 49)
         | (((unsigned long long)(qi & 0xFFFFU)) << 33)
         | (((unsigned long long)(yi & 0x1FFFFFFU)) << 8)
         | (((unsigned long long)((off + 64) & 0x7F)) << 1)
         | (unsigned long long)(sign_bit & 1U);
}

__device__ __forceinline__ void bfs_try_emit(
    unsigned long long rv,
    unsigned int pa,
    unsigned int pb,
    unsigned int op,
    unsigned int cost_tag,
    unsigned int* __restrict__ d_count,
    unsigned int soft_stop,
    unsigned int hard_cap,
    unsigned long long* __restrict__ dict_vals,
    unsigned long long* __restrict__ dict_meta,
    unsigned long long* __restrict__ ht,
    unsigned long long ht_mask,
    unsigned int shift,
    unsigned long long vl
) {
    if (rv == 0ULL || rv > vl) return;
    if (*((const volatile unsigned int*)d_count) >= soft_stop) return;
    unsigned long long tag_mask = (1ULL << shift) - 1ULL;
    unsigned long long c_tag = (unsigned long long)(cost_tag + 1U);
    if (c_tag > tag_mask) c_tag = tag_mask;
    unsigned long long key = (rv << shift) | c_tag;
    unsigned long long idx = m_hash64(rv) & ht_mask;
    for (unsigned int probe = 0U; probe < 192U; ++probe) {
        unsigned long long old = atomicCAS(&ht[idx], 0ULL, key);
        if (old == 0ULL) {
            unsigned int slot = atomicAdd(d_count, 1U);
            if (slot < hard_cap) {
                dict_vals[slot] = rv;
                dict_meta[slot] = pack_meta_gpu(pa, pb, op, cost_tag);
            }
            return;
        }
        if ((old >> shift) == rv) {
            unsigned long long c_mask = (1ULL << shift) - 1ULL;
            if (c_tag < (old & c_mask)) atomicMin(&ht[idx], key);
            return;
        }
        idx = (idx + 1ULL) & ht_mask;
    }
}

extern "C" __global__
void k_bfs_expand(
    unsigned long long* __restrict__ dict_vals,
    unsigned long long* __restrict__ dict_meta,
    unsigned int* __restrict__ d_count,
    unsigned int soft_stop,
    unsigned int hard_cap,
    unsigned int a_start,
    unsigned int n_a,
    unsigned int a_step,
    unsigned int a_off,
    unsigned int b_start,
    unsigned int n_b,
    unsigned int same_set,
    unsigned int max_cost,
    unsigned int enable_mul_div,
    unsigned long long vl,
    unsigned long long* __restrict__ ht,
    unsigned long long ht_mask,
    unsigned int shift
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long tot = (unsigned long long)n_a * (unsigned long long)n_b;
    if (tid >= tot) return;
    if (*d_count >= soft_stop) return;
    unsigned int idx_a = (unsigned int)(tid / n_b);
    unsigned int idx_b = (unsigned int)(tid - (unsigned long long)idx_a * n_b);
    unsigned int ia = a_start + idx_a * a_step + a_off;
    unsigned int ib = b_start + idx_b;
    if (same_set && ib < ia) return;
    unsigned long long va = dict_vals[ia];
    unsigned long long vb = dict_vals[ib];
    if (va == 0ULL || vb == 0ULL) return;
    unsigned int ca = (unsigned int)(dict_meta[ia] & 0x3FULL);
    unsigned int cb = (unsigned int)(dict_meta[ib] & 0x3FULL);
    unsigned int nc = ca + cb + 1U;
    if (max_cost > 0U && nc > max_cost) return;
    unsigned int store_c = (nc > 63U) ? 63U : nc;

    if (va <= vl - vb) {
        bfs_try_emit(va + vb, ia, ib, 0U, store_c, d_count, soft_stop, hard_cap, dict_vals, dict_meta, ht, ht_mask, shift, vl);
    }
    if (va > vb) {
        bfs_try_emit(va - vb, ia, ib, 1U, store_c, d_count, soft_stop, hard_cap, dict_vals, dict_meta, ht, ht_mask, shift, vl);
    } else if (vb > va) {
        bfs_try_emit(vb - va, ib, ia, 1U, store_c, d_count, soft_stop, hard_cap, dict_vals, dict_meta, ht, ht_mask, shift, vl);
    }
    if (enable_mul_div) {
        if (va > 1ULL && vb > 1ULL && va <= vl / vb) {
            bfs_try_emit(va * vb, ia, ib, 2U, store_c, d_count, soft_stop, hard_cap, dict_vals, dict_meta, ht, ht_mask, shift, vl);
        }
        if (vb > 1ULL && va > vb && (va % vb) == 0ULL) {
            bfs_try_emit(va / vb, ia, ib, 3U, store_c, d_count, soft_stop, hard_cap, dict_vals, dict_meta, ht, ht_mask, shift, vl);
        } else if (va > 1ULL && vb > va && (vb % va) == 0ULL) {
            bfs_try_emit(vb / va, ib, ia, 3U, store_c, d_count, soft_stop, hard_cap, dict_vals, dict_meta, ht, ht_mask, shift, vl);
        }
    }
}

extern "C" __global__
void k_mitm_xy_topk_rem(
    const unsigned long long* __restrict__ q_vals,
    const unsigned int* __restrict__ q_tidx,
    const unsigned char* __restrict__ q_basec,
    unsigned int q_offset,
    unsigned int n_q_chunk,
    const unsigned long long* __restrict__ pool_vals,
    const unsigned char* __restrict__ pool_costs,
    unsigned int n_pool,
    const unsigned long long* __restrict__ pivots,
    unsigned int n_piv,
    unsigned int piv_step,
    const unsigned long long* __restrict__ y_vals,
    const unsigned char* __restrict__ y_costs,
    unsigned int n_y,
    unsigned long long vl,
    int off_rad,
    unsigned int max_rem_bits,
    unsigned int collect_rem,
    const unsigned long long* __restrict__ ht,
    unsigned long long ht_mask,
    unsigned int shift,
    unsigned long long* __restrict__ best_packed,
    unsigned long long* __restrict__ topk_packed,
    unsigned long long* __restrict__ rem_slots
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long tot = (unsigned long long)n_q_chunk * (unsigned long long)n_y;
    if (tid >= tot) return;
    unsigned int local_qi = (unsigned int)(tid / n_y);
    unsigned int yi = (unsigned int)(tid - (unsigned long long)local_qi * n_y);
    unsigned int qi = q_offset + local_qi;
    unsigned long long y = y_vals[yi];
    if (y <= 1ULL) return;
    unsigned int ti = q_tidx[qi];
    unsigned int bc = (unsigned int)q_basec[qi];
    unsigned int cy = (unsigned int)y_costs[yi];
    unsigned int cur_best = (unsigned int)(best_packed[ti] >> 56);
    unsigned int top_gate0 = (topk_packed != 0) ? (cur_best + 6U) : cur_best;
    if (top_gate0 > 98U) top_gate0 = 98U;
    if (collect_rem == 0U && bc + cy + 1U >= top_gate0) return;

    unsigned long long qv = q_vals[qi];
    unsigned long long q = qv / y;
    unsigned long long x_lim = vl / y;

    unsigned int plo = 0U, phi = n_piv;
    while (plo < phi) {
        unsigned int mid = plo + ((phi - plo) >> 1);
        if (pivots[mid] <= q) plo = mid + 1U;
        else phi = mid;
    }
    unsigned int s_lo = (plo > 0U) ? ((plo - 1U) * piv_step) : 0U;
    unsigned int s_hi = (plo < n_piv) ? (plo * piv_step) : n_pool;
    if (s_hi > n_pool) s_hi = n_pool;
    while (s_lo < s_hi) {
        unsigned int mid = s_lo + ((s_hi - s_lo) >> 1);
        if (pool_vals[mid] < q) s_lo = mid + 1U;
        else s_hi = mid;
    }

    int bi = (int)s_lo;
    for (int off = -off_rad; off <= off_rad; ++off) {
        int idx = bi + off;
        if (idx < 0 || idx >= (int)n_pool) continue;
        unsigned long long x = pool_vals[idx];
        if (x <= 1ULL || x > x_lim) continue;
        unsigned int cx = (unsigned int)pool_costs[idx];
        cur_best = (unsigned int)(best_packed[ti] >> 56);
        unsigned int top_gate = (topk_packed != 0) ? (cur_best + 6U) : cur_best;
        if (top_gate > 98U) top_gate = 98U;
        unsigned long long prod = x * y;
        if (prod == qv) {
            unsigned int tc = bc + cx + cy + 1U;
            if (tc < top_gate) {
                unsigned long long pk = pack_hit(tc, qi, yi, off, 1U);
                if (tc < cur_best) atomicMin(&best_packed[ti], pk);
                if (topk_packed != 0) {
                    unsigned int ks = (ti << 5) | ((yi * 2654435761U + (unsigned int)(off + 64) * 131U + 31U) & 31U);
                    atomicMin(&topk_packed[ks], pk);
                }
            }
            continue;
        }
        unsigned long long rem = (qv > prod) ? (qv - prod) : (prod - qv);
        if (bc + cx + cy + 2U >= top_gate) continue;
        int cr = ht_find_cost(ht, ht_mask, shift, rem);
        if (cr >= 0) {
            unsigned int tc = bc + cx + cy + (unsigned int)cr + 2U;
            if (tc < top_gate) {
                unsigned int qop = (qv > prod) ? 2U : 3U;
                unsigned long long pk = pack_hit(tc, qi, yi, off, qop);
                if (tc < cur_best) atomicMin(&best_packed[ti], pk);
                if (topk_packed != 0) {
                    unsigned int ks = (ti << 5) | ((yi * 2654435761U + (unsigned int)(off + 64) * 131U + qop * 31U) & 31U);
                    atomicMin(&topk_packed[ks], pk);
                }
            }
        } else if (collect_rem != 0U && rem > 0ULL && rem < qv && (bc + cx + cy + 3U) < top_gate) {
            if (off >= -63 && off <= 63 && yi < (1U << 25) && u64_bitlen(rem) <= max_rem_bits) {
                unsigned int rs = (ti << 6) | ((qi * 131U + yi * 2654435761U + (unsigned int)(off + 64)) & 63U);
                unsigned long long rpk = pack_rem_cand(rem, bc + cx + cy + 2U, qi, yi, off, (qv > prod) ? 0U : 1U);
                atomicMin(&rem_slots[rs], rpk);
            }
        }
    }
}

extern "C" __global__
void k_mitm_tpair_probe(
    const unsigned long long* __restrict__ tgt_vals,
    unsigned int n_tgt,
    const unsigned long long* __restrict__ mult_vals,
    const unsigned char* __restrict__ mult_costs,
    unsigned int n_mult,
    unsigned long long vl,
    unsigned int max_rem_bits,
    const unsigned long long* __restrict__ ht,
    unsigned long long ht_mask,
    unsigned int shift,
    unsigned long long* __restrict__ tp_best,
    unsigned long long* __restrict__ tp_rem
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long pairs = (unsigned long long)n_tgt * (unsigned long long)n_tgt;
    unsigned long long tot = pairs * (unsigned long long)n_mult;
    if (tid >= tot) return;
    unsigned int mi = (unsigned int)(tid / pairs);
    unsigned long long rem_tid = tid - (unsigned long long)mi * pairs;
    unsigned int j = (unsigned int)(rem_tid / n_tgt);
    unsigned int i = (unsigned int)(rem_tid - (unsigned long long)j * n_tgt);
    if (i == j) return;
    unsigned long long T_j = tgt_vals[j];
    unsigned long long T_i = tgt_vals[i];
    unsigned long long m = mult_vals[mi];
    if (m == 0ULL || T_i == 0ULL || T_i > vl / m) return;
    unsigned int mc = (unsigned int)mult_costs[mi];
    unsigned int m_ops = (m == 1ULL) ? 0U : (mc + 1U);
    unsigned long long prod = m * T_i;
    unsigned long long diff = (T_j >= prod) ? (T_j - prod) : (prod - T_j);
    if (diff == 0ULL) {
        if (m > 1ULL) {
            unsigned long long pk = (((unsigned long long)(m_ops & 0xFFU)) << 56)
                                  | (((unsigned long long)(i & 0xFFFFU)) << 40)
                                  | (((unsigned long long)(mi & 0xFFFFU)) << 24);
            atomicMin(&tp_best[j], pk);
        }
        return;
    }
    int cd = ht_find_cost(ht, ht_mask, shift, diff);
    if (cd >= 0) {
        unsigned int tc = m_ops + (unsigned int)cd + 1U;
        unsigned int op_mode = (T_j > prod) ? 1U : 2U;
        unsigned long long pk = (((unsigned long long)(tc & 0xFFU)) << 56)
                              | (((unsigned long long)(i & 0xFFFFU)) << 40)
                              | (((unsigned long long)(mi & 0xFFFFU)) << 24)
                              | (((unsigned long long)(op_mode & 0xFU)) << 20);
        atomicMin(&tp_best[j], pk);
    } else if (tp_rem != 0 && diff > 0ULL && diff < (T_j >> 1) && j < 256U && i < 65535U && mi < 256U) {
        unsigned int bl = u64_bitlen(diff);
        if (bl <= max_rem_bits) {
            unsigned int top4 = (bl <= 5U) ? (unsigned int)(diff & 0xFU)
                                           : (unsigned int)((diff >> (bl - 5U)) & 0xFU);
            unsigned int sgn = (T_j > prod) ? 1U : 2U;
            unsigned long long rpk = (((unsigned long long)(bl & 0x3FU)) << 58)
                                   | (((unsigned long long)(top4 & 0xFU)) << 54)
                                   | (((unsigned long long)((m_ops + 2U) & 0x3FU)) << 48)
                                   | (((unsigned long long)(j & 0xFFFFU)) << 32)
                                   | (((unsigned long long)(i & 0xFFFFU)) << 16)
                                   | (((unsigned long long)(mi & 0xFFU)) << 8)
                                   | ((unsigned long long)(sgn & 0xFFU));
            unsigned int rs = (j << 5) | ((i * 31U + mi * 7U) & 31U);
            atomicMin(&tp_rem[rs], rpk);
        }
    }
}

extern "C" __global__
void k_gpu_hub_resonance(
    const unsigned long long* __restrict__ tgt_vals,
    unsigned int n_tgt,
    const unsigned long long* __restrict__ y_vals,
    const unsigned char* __restrict__ y_costs,
    unsigned int n_y,
    const unsigned long long* __restrict__ ht,
    unsigned long long ht_mask,
    unsigned int shift,
    unsigned long long* __restrict__ top_hubs
) {
    unsigned int yi = blockIdx.x * blockDim.x + threadIdx.x;
    if (yi >= n_y) return;
    unsigned long long y = y_vals[yi];
    if (y <= 15ULL) return;
    unsigned int cy = (unsigned int)y_costs[yi];
    unsigned int score = 0U;
    unsigned int match_cnt = 0U;
    for (unsigned int ti = 0U; ti < n_tgt; ++ti) {
        unsigned long long T = tgt_vals[ti];
        if (T <= y) continue;
        unsigned long long rem = T % y;
        unsigned long long sym_r = rem;
        unsigned long long q = T / y;
        if (y - rem < rem) {
            sym_r = y - rem;
            q += 1ULL;
        }
        unsigned int pts = 0U;
        if (sym_r == 0ULL) {
            int cq = ht_find_cost(ht, ht_mask, shift, q);
            pts = (cq >= 0) ? 28U : 16U;
        } else {
            int cr = ht_find_cost(ht, ht_mask, shift, sym_r);
            int cq = ht_find_cost(ht, ht_mask, shift, q);
            if (cr >= 0 && cq >= 0) {
                pts = 24U;
            } else if (cr >= 0 || cq >= 0) {
                pts = 10U;
            } else if (u64_bitlen(sym_r) + 12U < u64_bitlen(T)) {
                pts = 4U;
            }
        }
        if (pts > 0U) {
            score += pts;
            ++match_cnt;
        }
    }
    if (match_cnt >= 2U && score >= 12U) {
        unsigned int inv_sc = (score >= 65534U) ? 0U : (65534U - score);
        unsigned int adj_cy = (cy > 15U) ? 15U : cy;
        unsigned long long pk = (((unsigned long long)(inv_sc & 0xFFFFU)) << 48)
                              | (((unsigned long long)(adj_cy & 0xFU)) << 44)
                              | ((unsigned long long)yi & 0xFFFFFFFFFFFULL);
        unsigned int bucket = (yi * 2654435761U) & 255U;
        atomicMin(&top_hubs[bucket], pk);
    }
}

extern "C" __global__
void k_backward_cone_probe(
    const unsigned long long* __restrict__ tgt_vals,
    unsigned int n_tgt,
    const unsigned long long* __restrict__ m_vals,
    const unsigned char* __restrict__ m_costs,
    unsigned int n_m,
    unsigned long long vl,
    const unsigned long long* __restrict__ ht,
    unsigned long long ht_mask,
    unsigned int shift,
    unsigned long long* __restrict__ back_best
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long m2_tot = (unsigned long long)n_m * (unsigned long long)n_m;
    unsigned long long tot = (unsigned long long)n_tgt * m2_tot;
    if (tid >= tot) return;
    unsigned int ti = (unsigned int)(tid / m2_tot);
    unsigned long long rem_t = tid - (unsigned long long)ti * m2_tot;
    unsigned int mi = (unsigned int)(rem_t / n_m);
    unsigned int mj = (unsigned int)(rem_t - (unsigned long long)mi * n_m);
    if (ti >= 255U || mi >= 511U || mj >= 511U) return;

    unsigned long long T = tgt_vals[ti];
    unsigned long long m1 = m_vals[mi];
    unsigned long long m2 = m_vals[mj];
    if (T == 0ULL || m1 <= 1ULL || m2 <= 1ULL) return;
    unsigned int c12 = (unsigned int)m_costs[mi] + (unsigned int)m_costs[mj];

    #define EMIT_BACK(MODE_ID, Q_VAL) do { \
        unsigned long long _qv = (Q_VAL); \
        int _cq = ht_find_cost(ht, ht_mask, shift, _qv); \
        if (_cq >= 0) { \
            unsigned int _tc = c12 + (unsigned int)_cq + 2U; \
            if (_tc < 60U) { \
                unsigned long long _pk = (((unsigned long long)(_tc & 0x3FU)) << 58) \
                                       | (((unsigned long long)((MODE_ID) & 0xFU)) << 54) \
                                       | (((unsigned long long)(mi & 0x1FFU)) << 45) \
                                       | (((unsigned long long)(mj & 0x1FFU)) << 36) \
                                       | (((unsigned long long)(ti & 0xFFU)) << 28); \
                unsigned int _sl = (ti << 4) | (((unsigned int)(MODE_ID) * 5U + mi * 3U + mj) & 15U); \
                atomicMin(&back_best[_sl], _pk); \
            } \
        } \
    } while (0)

    // Modes 0..1: u1 = T + m1 -> u1 / m2 = q  (prod = q*m2, T = prod - m1) or u1 = q * m2 (no overflow)
    if (m1 <= vl - T) {
        unsigned long long u1 = T + m1;
        if ((u1 % m2) == 0ULL) { EMIT_BACK(0U, u1 / m2); }
        if (u1 <= vl / m2)    { EMIT_BACK(1U, u1 * m2); }
    }
    // Modes 2..3: u1 = T - m1 -> u1 / m2 = q  (prod = q*m2, T = prod + m1) or u1 * m2 = q (T = q/m2 + m1)
    if (T > m1) {
        unsigned long long u1 = T - m1;
        if ((u1 % m2) == 0ULL) { EMIT_BACK(2U, u1 / m2); }
        if (u1 <= vl / m2)    { EMIT_BACK(3U, u1 * m2); }
    }
    // Modes 4..6: u1 = T * m1 -> q = u1 - m2 / u1 + m2 / u1 / m2
    if (T <= vl / m1) {
        unsigned long long u1 = T * m1;
        if (u1 > m2)          { EMIT_BACK(4U, u1 - m2); }
        if (m2 <= vl - u1)    { EMIT_BACK(5U, u1 + m2); }
        if ((u1 % m2) == 0ULL){ EMIT_BACK(6U, u1 / m2); }
    }
    // Modes 7..9: u1 = T / m1 -> q = u1 + m2 / u1 - m2 / m2 - u1
    if ((T % m1) == 0ULL) {
        unsigned long long u1 = T / m1;
        if (m2 <= vl - u1)    { EMIT_BACK(7U, u1 + m2); }
        if (u1 > m2)          { EMIT_BACK(8U, u1 - m2); }
        if (m2 > u1)          { EMIT_BACK(9U, m2 - u1); }
    }
    #undef EMIT_BACK
}

__device__ __forceinline__ unsigned long long pack_back_meta(
    unsigned int b_cost,
    unsigned int ti,
    unsigned int hop,
    unsigned int mode,
    unsigned int mi,
    unsigned int parent_slot
) {
    return (((unsigned long long)(b_cost & 0x3FU)) << 58)
         | (((unsigned long long)(ti & 0xFFU)) << 50)
         | (((unsigned long long)(hop & 3U)) << 48)
         | (((unsigned long long)(mode & 0xFU)) << 44)
         | (((unsigned long long)(mi & 0xFFFU)) << 32)
         | (((unsigned long long)(parent_slot & 0xFFFFFFU)) << 8);
}

__device__ __forceinline__ void hback_try_insert(
    unsigned long long u,
    unsigned int b_cost,
    unsigned int ti,
    unsigned int hop,
    unsigned int mode,
    unsigned int mi,
    unsigned int parent_slot,
    unsigned long long vl,
    unsigned long long* __restrict__ ht_b_key,
    unsigned int* __restrict__ ht_b_slot,
    unsigned long long b_mask,
    unsigned long long* __restrict__ b_vals,
    unsigned long long* __restrict__ b_meta,
    unsigned int* __restrict__ b_count,
    unsigned int max_b
) {
    if (u == 0ULL || u > vl) return;
    if (*((const volatile unsigned int*)b_count) >= max_b) return;
    unsigned long long key = u;
    if (vl < (1ULL << 60)) {
        key = u | (((unsigned long long)(ti & 7U)) << 61)
                | (((unsigned long long)((ti >> 3) & 1U)) << 60);
    } else if (vl < (1ULL << 61)) {
        key = u | (((unsigned long long)(ti & 7U)) << 61);
    }
    unsigned long long idx = m_hash64(key) & b_mask;
    for (unsigned int probe = 0U; probe < 96U; ++probe) {
        unsigned long long old = atomicCAS(&ht_b_key[idx], 0ULL, key);
        if (old == 0ULL) {
            unsigned int sl = atomicAdd(b_count, 1U);
            if (sl < max_b) {
                b_vals[sl] = u;
                b_meta[sl] = pack_back_meta(b_cost, ti, hop, mode, mi, parent_slot);
                ht_b_slot[idx] = sl + 1U;
            }
            return;
        }
        if (old == key) {
            unsigned int sl1 = *((const volatile unsigned int*)&ht_b_slot[idx]);
            if (sl1 != 0U) {
                unsigned int esl = sl1 - 1U;
                if (esl < max_b) {
                    unsigned long long om = *((const volatile unsigned long long*)&b_meta[esl]);
                    if (om != 0ULL && b_cost < (unsigned int)((om >> 58) & 0x3FU)) {
                        atomicMin(&b_meta[esl], pack_back_meta(b_cost, ti, hop, mode, mi, parent_slot));
                    }
                }
            }
            return;
        }
        idx = (idx + 1ULL) & b_mask;
    }
}

extern "C" __global__
void k_back_expand_d1(
    const unsigned long long* __restrict__ tgt_vals,
    unsigned int n_tgt,
    const unsigned long long* __restrict__ m_vals,
    const unsigned char* __restrict__ m_costs,
    unsigned int n_m,
    unsigned long long vl,
    unsigned long long* __restrict__ ht_b_key,
    unsigned int* __restrict__ ht_b_slot,
    unsigned long long b_mask,
    unsigned long long* __restrict__ b_vals,
    unsigned long long* __restrict__ b_meta,
    unsigned int* __restrict__ b_count,
    unsigned int max_b
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long tot = (unsigned long long)n_tgt * (unsigned long long)n_m;
    if (tid >= tot) return;
    unsigned int mi = (unsigned int)(tid / n_tgt);
    unsigned int ti = (unsigned int)(tid - (unsigned long long)mi * n_tgt);
    if (ti >= 255U || mi >= 4095U) return;
    unsigned long long T = tgt_vals[ti];
    unsigned long long m = m_vals[mi];
    if (T == 0ULL || m <= 1ULL) return;
    unsigned int bc = (unsigned int)m_costs[mi] + 1U;

    if (m <= vl - T) {
        hback_try_insert(T + m, bc, ti, 1U, 0U, mi, 0U, vl, ht_b_key, ht_b_slot, b_mask, b_vals, b_meta, b_count, max_b);
    }
    if (T > m) {
        hback_try_insert(T - m, bc, ti, 1U, 1U, mi, 0U, vl, ht_b_key, ht_b_slot, b_mask, b_vals, b_meta, b_count, max_b);
    } else if (m > T) {
        hback_try_insert(m - T, bc, ti, 1U, 2U, mi, 0U, vl, ht_b_key, ht_b_slot, b_mask, b_vals, b_meta, b_count, max_b);
    }
    if ((T % m) == 0ULL && T > m) {
        hback_try_insert(T / m, bc, ti, 1U, 3U, mi, 0U, vl, ht_b_key, ht_b_slot, b_mask, b_vals, b_meta, b_count, max_b);
    }
    if (T <= vl / m) {
        hback_try_insert(T * m, bc, ti, 1U, 4U, mi, 0U, vl, ht_b_key, ht_b_slot, b_mask, b_vals, b_meta, b_count, max_b);
    }
}

extern "C" __global__
void k_back_expand_d2(
    unsigned int d1_start,
    unsigned int n_d1,
    const unsigned long long* __restrict__ m_vals,
    const unsigned char* __restrict__ m_costs,
    unsigned int n_m,
    unsigned long long vl,
    unsigned long long* __restrict__ ht_b_key,
    unsigned int* __restrict__ ht_b_slot,
    unsigned long long b_mask,
    unsigned long long* __restrict__ b_vals,
    unsigned long long* __restrict__ b_meta,
    unsigned int* __restrict__ b_count,
    unsigned int max_b
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long tot = (unsigned long long)n_d1 * (unsigned long long)n_m;
    if (tid >= tot) return;
    if (*((const volatile unsigned int*)b_count) >= max_b) return;
    unsigned int si = d1_start + (unsigned int)(tid / n_m);
    unsigned int mi = (unsigned int)(tid - (unsigned long long)(si - d1_start) * n_m);
    if (mi >= 4095U || si >= 0xFFFFFFU) return;
    unsigned long long u1 = b_vals[si];
    unsigned long long m = m_vals[mi];
    if (u1 == 0ULL || m <= 1ULL) return;
    unsigned long long pm = b_meta[si];
    unsigned int pc = (unsigned int)((pm >> 58) & 0x3FU);
    unsigned int ti = (unsigned int)((pm >> 50) & 0xFFU);
    unsigned int bc = pc + (unsigned int)m_costs[mi] + 1U;
    if (bc > 48U) return;

    if (m <= vl - u1) {
        hback_try_insert(u1 + m, bc, ti, 2U, 0U, mi, si, vl, ht_b_key, ht_b_slot, b_mask, b_vals, b_meta, b_count, max_b);
    }
    if (u1 > m) {
        hback_try_insert(u1 - m, bc, ti, 2U, 1U, mi, si, vl, ht_b_key, ht_b_slot, b_mask, b_vals, b_meta, b_count, max_b);
    } else if (m > u1) {
        hback_try_insert(m - u1, bc, ti, 2U, 2U, mi, si, vl, ht_b_key, ht_b_slot, b_mask, b_vals, b_meta, b_count, max_b);
    }
    if ((u1 % m) == 0ULL && u1 > m) {
        hback_try_insert(u1 / m, bc, ti, 2U, 3U, mi, si, vl, ht_b_key, ht_b_slot, b_mask, b_vals, b_meta, b_count, max_b);
    }
    if (u1 <= vl / m) {
        hback_try_insert(u1 * m, bc, ti, 2U, 4U, mi, si, vl, ht_b_key, ht_b_slot, b_mask, b_vals, b_meta, b_count, max_b);
    }
}

extern "C" __global__
void k_fwd_meet_back(
    const unsigned long long* __restrict__ pool_vals,
    const unsigned char* __restrict__ pool_costs,
    unsigned int n_pool,
    const unsigned long long* __restrict__ ht_b_key,
    const unsigned int* __restrict__ ht_b_slot,
    unsigned long long b_mask,
    const unsigned long long* __restrict__ b_meta,
    unsigned int n_b,
    unsigned int n_lanes,
    unsigned long long* __restrict__ meet_best
) {
    unsigned int pi = blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= n_pool || pi >= (1U << 28)) return;
    unsigned long long v = pool_vals[pi];
    if (v == 0ULL) return;
    unsigned int nl = (n_lanes < 1U) ? 1U : (n_lanes > 16U ? 16U : n_lanes);
    for (unsigned int lane = 0U; lane < nl; ++lane) {
        unsigned long long key = (nl > 1U)
            ? (v | (((unsigned long long)(lane & 7U)) << 61)
                 | (((unsigned long long)((lane >> 3) & 1U)) << 60))
            : v;
        unsigned long long idx = m_hash64(key) & b_mask;
        for (unsigned int probe = 0U; probe < 96U; ++probe) {
            unsigned long long k = ht_b_key[idx];
            if (k == 0ULL) break;
            if (k == key) {
                unsigned int sl1 = ht_b_slot[idx];
                if (sl1 != 0U) {
                    unsigned int sl = sl1 - 1U;
                    if (sl < n_b && sl < (1U << 24)) {
                        unsigned long long bm = b_meta[sl];
                        unsigned int bc = (unsigned int)((bm >> 58) & 0x3FU);
                        unsigned int ti = (unsigned int)((bm >> 50) & 0xFFU);
                        unsigned int tc = (unsigned int)pool_costs[pi] + bc;
                        if (tc < 62U && ti < 255U) {
                            unsigned long long pk = (((unsigned long long)(tc & 0x3FU)) << 52)
                                                  | (((unsigned long long)(pi & 0xFFFFFFFU)) << 24)
                                                  | ((unsigned long long)(sl & 0xFFFFFFU));
                            unsigned int out_sl = (ti << 4) | ((pi * 2654435761U + sl * 131U) & 15U);
                            atomicMin(&meet_best[out_sl], pk);
                        }
                    }
                }
                break;
            }
            idx = (idx + 1ULL) & b_mask;
        }
    }
}

extern "C" __global__
void k_back_probe_fwd(
    const unsigned long long* __restrict__ b_vals,
    const unsigned long long* __restrict__ b_meta,
    unsigned int n_b,
    const unsigned long long* __restrict__ ht,
    unsigned long long ht_mask,
    unsigned int shift,
    unsigned long long* __restrict__ meet_best
) {
    unsigned int sl = blockIdx.x * blockDim.x + threadIdx.x;
    if (sl >= n_b || sl >= (1U << 24)) return;
    unsigned long long u = b_vals[sl];
    if (u == 0ULL) return;
    int cf = ht_find_cost(ht, ht_mask, shift, u);
    if (cf >= 0) {
        unsigned long long bm = b_meta[sl];
        unsigned int bc = (unsigned int)((bm >> 58) & 0x3FU);
        unsigned int ti = (unsigned int)((bm >> 50) & 0xFFU);
        unsigned int tc = (unsigned int)cf + bc;
        if (tc < 62U && ti < 255U) {
            unsigned long long pk = (1ULL << 62)
                                  | (((unsigned long long)(tc & 0x3FU)) << 52)
                                  | ((unsigned long long)(sl & 0xFFFFFFU));
            unsigned int out_sl = (ti << 4) | ((sl * 2654435761U) & 15U);
            atomicMin(&meet_best[out_sl], pk);
        }
    }
}

extern "C" __global__
void k_mitm_near_sum(
    const unsigned long long* __restrict__ q_vals,
    const unsigned int* __restrict__ q_tidx,
    const unsigned char* __restrict__ q_basec,
    unsigned int q_offset,
    unsigned int n_q_chunk,
    const unsigned long long* __restrict__ pool_vals,
    const unsigned char* __restrict__ pool_costs,
    unsigned int n_pool,
    const unsigned long long* __restrict__ pivots,
    unsigned int n_piv,
    unsigned int piv_step,
    unsigned int half_rad,
    unsigned int max_rem_bits,
    const unsigned long long* __restrict__ ht,
    unsigned long long ht_mask,
    unsigned int shift,
    unsigned long long* __restrict__ near_best,
    unsigned long long* __restrict__ near_rem
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int local_qi = (unsigned int)(tid >> 5);
    if (local_qi >= n_q_chunk) return;
    unsigned int lane = (unsigned int)(tid & 31ULL);
    unsigned int qi = q_offset + local_qi;
    unsigned long long qv = q_vals[qi];
    if (qv <= 1ULL || n_pool == 0U) return;

    unsigned int plo = 0U, phi = n_piv;
    while (plo < phi) {
        unsigned int mid = plo + ((phi - plo) >> 1);
        if (pivots[mid] <= qv) plo = mid + 1U;
        else phi = mid;
    }
    unsigned int s_lo = (plo > 0U) ? ((plo - 1U) * piv_step) : 0U;
    unsigned int s_hi = (plo < n_piv) ? (plo * piv_step) : n_pool;
    if (s_hi > n_pool) s_hi = n_pool;
    while (s_lo < s_hi) {
        unsigned int mid = s_lo + ((s_hi - s_lo) >> 1);
        if (pool_vals[mid] < qv) s_lo = mid + 1U;
        else s_hi = mid;
    }

    int bi = (int)s_lo;
    int hr = (int)half_rad;
    if (hr > 512) hr = 512;
    unsigned int ti = q_tidx[qi];
    unsigned int bc = (unsigned int)q_basec[qi];
    unsigned int q_bl = u64_bitlen(qv);

    for (int off = -hr + (int)lane; off <= hr; off += 32) {
        int idx = bi + off;
        if (idx < 0 || idx >= (int)n_pool) continue;
        unsigned long long x = pool_vals[idx];
        if (x <= 1ULL || x == qv) continue;
        unsigned int cx = (unsigned int)pool_costs[idx];
        if (bc + cx + 2U >= 64U) continue;
        unsigned long long rem = (qv > x) ? (qv - x) : (x - qv);
        int cr = ht_find_cost(ht, ht_mask, shift, rem);
        if (cr >= 0 && (unsigned int)idx < (1U << 28) && qi < 65535U && ti < 255U) {
            unsigned int tc = bc + cx + (unsigned int)cr + 1U;
            if (tc < 64U) {
                unsigned int sgn = (qv > x) ? 0U : 1U;
                unsigned long long pk = (((unsigned long long)(tc & 0x3FU)) << 58)
                                      | (((unsigned long long)(qi & 0xFFFFU)) << 42)
                                      | (((unsigned long long)((unsigned int)idx & 0xFFFFFFFU)) << 14)
                                      | ((unsigned long long)(sgn & 1U));
                unsigned int nslot = (ti << 3) | (((unsigned int)(qi * 131U + (unsigned int)idx * 2654435761U)) & 7U);
                atomicMin(&near_best[nslot], pk);
            }
        } else if (near_rem != 0 && rem > 1ULL && rem < qv && (unsigned int)idx < (1U << 28) && qi < 65535U && ti < 255U) {
            unsigned int bl = u64_bitlen(rem);
            if (bl <= max_rem_bits && bl + 8U <= q_bl && (bc + cx + 3U) < 40U) {
                unsigned int sgn = (qv > x) ? 0U : 1U;
                unsigned int sc = bc + cx + 1U;
                unsigned int rank_n = sc + ((bl + 2U) >> 2);
                if (rank_n > 63U) rank_n = 63U;
                unsigned long long rpk = (((unsigned long long)(rank_n & 0x3FU)) << 58)
                                       | (((unsigned long long)(qi & 0xFFFFU)) << 42)
                                       | (((unsigned long long)((unsigned int)idx & 0xFFFFFFFU)) << 14)
                                       | (((unsigned long long)(sc & 0x3FU)) << 8)
                                       | ((unsigned long long)(sgn & 1U));
                unsigned int rslot = (ti << 4) | (((unsigned int)(qi * 131U + (unsigned int)idx * 2654435761U)) & 15U);
                atomicMin(&near_rem[rslot], rpk);
            }
        }
    }
}

__device__ __forceinline__ unsigned long long pack_sf_meta(
    unsigned int sc,
    unsigned int hop,
    unsigned int op,
    unsigned int ord,
    unsigned int par_slot,
    unsigned int arg_idx
) {
    return (((unsigned long long)(sc & 0x3FU)) << 58)
         | (((unsigned long long)(hop & 3U)) << 56)
         | (((unsigned long long)(op & 3U)) << 54)
         | (((unsigned long long)(ord & 1U)) << 53)
         | (((unsigned long long)(par_slot & 0xFFFFFFU)) << 28)
         | (((unsigned long long)(arg_idx & 0xFFFFU)) << 12);
}

__device__ __forceinline__ int sf_ht_lookup(
    const unsigned long long* __restrict__ ht_sf_key,
    const unsigned int* __restrict__ ht_sf_info,
    unsigned long long sf_mask,
    unsigned long long val,
    unsigned int* out_sc,
    unsigned int* out_slot
) {
    if (val == 0ULL) return 0;
    unsigned long long idx = m_hash64(val) & sf_mask;
    for (unsigned int probe = 0U; probe < 96U; ++probe) {
        unsigned long long k = ht_sf_key[idx];
        if (k == 0ULL) return 0;
        if (k == val) {
            unsigned int info = *((const volatile unsigned int*)&ht_sf_info[idx]);
            if (info == 0U) return 0;
            *out_slot = (info & 0x1FFFFFFU) - 1U;
            *out_sc = (info >> 25) & 0x3FU;
            return 1;
        }
        idx = (idx + 1ULL) & sf_mask;
    }
    return 0;
}

__device__ __forceinline__ void sf_try_insert(
    unsigned long long val,
    unsigned int sc,
    unsigned int hop,
    unsigned int op,
    unsigned int ord,
    unsigned int par_slot,
    unsigned int arg_idx,
    unsigned long long vl,
    unsigned long long* __restrict__ ht_sf_key,
    unsigned int* __restrict__ ht_sf_info,
    unsigned long long sf_mask,
    unsigned long long* __restrict__ sf_vals,
    unsigned long long* __restrict__ sf_meta,
    unsigned int* __restrict__ sf_count,
    unsigned int max_sf
) {
    if (val == 0ULL || val > vl || sc >= 63U) return;
    if (*((const volatile unsigned int*)sf_count) >= max_sf) return;
    unsigned long long idx = m_hash64(val) & sf_mask;
    for (unsigned int probe = 0U; probe < 96U; ++probe) {
        unsigned long long old = atomicCAS(&ht_sf_key[idx], 0ULL, val);
        if (old == 0ULL) {
            unsigned int sl = atomicAdd(sf_count, 1U);
            if (sl < max_sf) {
                sf_vals[sl] = val;
                sf_meta[sl] = pack_sf_meta(sc, hop, op, ord, par_slot, arg_idx);
                ht_sf_info[idx] = ((sc & 0x3FU) << 25) | ((sl + 1U) & 0x1FFFFFFU);
            }
            return;
        }
        if (old == val) return;
        idx = (idx + 1ULL) & sf_mask;
    }
}

extern "C" __global__
void k_live_fwd_expand(
    const unsigned long long* __restrict__ sf_src,
    const unsigned char* __restrict__ sf_sc,
    unsigned int n_live,
    unsigned int n_src,
    unsigned int n_p1_base,
    unsigned int n_p1_args,
    unsigned long long vl,
    unsigned int phase,
    unsigned long long* __restrict__ ht_sf_key,
    unsigned int* __restrict__ ht_sf_info,
    unsigned long long sf_mask,
    unsigned long long* __restrict__ sf_vals,
    unsigned long long* __restrict__ sf_meta,
    unsigned int* __restrict__ sf_count,
    unsigned int max_sf
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (phase == 0U) {
        unsigned long long tot = (unsigned long long)n_live * (unsigned long long)n_src;
        if (tid >= tot) return;
        unsigned int ia = (unsigned int)(tid / n_src);
        unsigned int ib = (unsigned int)(tid - (unsigned long long)ia * n_src);
        if (ia >= 65535U || ib >= 65535U) return;
        unsigned long long a = sf_src[ia];
        unsigned long long b = sf_src[ib];
        if (a == 0ULL || b == 0ULL) return;
        unsigned int sc = 1U + (unsigned int)sf_sc[ia] + (unsigned int)sf_sc[ib];
        if (a <= vl - b) {
            sf_try_insert(a + b, sc, 1U, 0U, 0U, ia, ib, vl, ht_sf_key, ht_sf_info, sf_mask, sf_vals, sf_meta, sf_count, max_sf);
        }
        if (a > b) {
            sf_try_insert(a - b, sc, 1U, 1U, 0U, ia, ib, vl, ht_sf_key, ht_sf_info, sf_mask, sf_vals, sf_meta, sf_count, max_sf);
        } else if (b > a) {
            sf_try_insert(b - a, sc, 1U, 1U, 1U, ia, ib, vl, ht_sf_key, ht_sf_info, sf_mask, sf_vals, sf_meta, sf_count, max_sf);
        }
        if (a > 1ULL && b > 1ULL && a <= vl / b) {
            sf_try_insert(a * b, sc, 1U, 2U, 0U, ia, ib, vl, ht_sf_key, ht_sf_info, sf_mask, sf_vals, sf_meta, sf_count, max_sf);
        }
        if (b >= 2ULL && (a % b) == 0ULL) {
            sf_try_insert(a / b, sc, 1U, 3U, 0U, ia, ib, vl, ht_sf_key, ht_sf_info, sf_mask, sf_vals, sf_meta, sf_count, max_sf);
        } else if (a >= 2ULL && (b % a) == 0ULL) {
            sf_try_insert(b / a, sc, 1U, 3U, 1U, ia, ib, vl, ht_sf_key, ht_sf_info, sf_mask, sf_vals, sf_meta, sf_count, max_sf);
        }
    } else {
        unsigned long long tot = (unsigned long long)n_p1_base * (unsigned long long)n_p1_args;
        if (tid >= tot) return;
        unsigned int h_i = (unsigned int)(tid / n_p1_args);
        unsigned int ic = (unsigned int)(tid - (unsigned long long)h_i * n_p1_args);
        if (h_i >= 0xFFFFFFU || ic >= 65535U) return;
        unsigned long long va = sf_vals[h_i];
        unsigned long long vb = sf_src[ic];
        if (va == 0ULL || vb == 0ULL) return;
        unsigned int ca = (unsigned int)((sf_meta[h_i] >> 58) & 0x3FU);
        unsigned int sc = ca + 1U + (unsigned int)sf_sc[ic];
        if (sc >= 63U) return;
        if (va <= vl - vb) {
            sf_try_insert(va + vb, sc, 2U, 0U, 0U, h_i, ic, vl, ht_sf_key, ht_sf_info, sf_mask, sf_vals, sf_meta, sf_count, max_sf);
        }
        if (va > vb) {
            sf_try_insert(va - vb, sc, 2U, 1U, 0U, h_i, ic, vl, ht_sf_key, ht_sf_info, sf_mask, sf_vals, sf_meta, sf_count, max_sf);
        } else if (vb > va) {
            sf_try_insert(vb - va, sc, 2U, 1U, 1U, h_i, ic, vl, ht_sf_key, ht_sf_info, sf_mask, sf_vals, sf_meta, sf_count, max_sf);
        }
        if (va > 1ULL && vb > 1ULL && va <= vl / vb) {
            sf_try_insert(va * vb, sc, 2U, 2U, 0U, h_i, ic, vl, ht_sf_key, ht_sf_info, sf_mask, sf_vals, sf_meta, sf_count, max_sf);
        }
        if (vb >= 2ULL && (va % vb) == 0ULL) {
            sf_try_insert(va / vb, sc, 2U, 3U, 0U, h_i, ic, vl, ht_sf_key, ht_sf_info, sf_mask, sf_vals, sf_meta, sf_count, max_sf);
        } else if (va >= 2ULL && (vb % va) == 0ULL) {
            sf_try_insert(vb / va, sc, 2U, 3U, 1U, h_i, ic, vl, ht_sf_key, ht_sf_info, sf_mask, sf_vals, sf_meta, sf_count, max_sf);
        }
    }
}

__device__ __forceinline__ void suf_record_hit(
    unsigned int ti,
    unsigned int tot_c,
    unsigned int n_inv_hops,
    unsigned int fwd_op2,
    unsigned int ord2,
    unsigned int m2_idx,
    unsigned int inv_idx,
    unsigned int sf_idx,
    unsigned long long* __restrict__ suf_best
) {
    if (ti >= 255U || tot_c >= 63U || sf_idx >= (1U << 22)) return;
    unsigned long long pk = (((unsigned long long)(tot_c & 0x3FU)) << 58)
                          | (((unsigned long long)(n_inv_hops & 3U)) << 55)
                          | (((unsigned long long)(fwd_op2 & 3U)) << 53)
                          | (((unsigned long long)(ord2 & 1U)) << 52)
                          | (((unsigned long long)(m2_idx & 0xFFFU)) << 40)
                          | (((unsigned long long)(inv_idx & 0x3FFFFU)) << 22)
                          | ((unsigned long long)(sf_idx & 0x3FFFFFU));
    unsigned int rslot = (ti << 2) | ((sf_idx ^ inv_idx ^ m2_idx) & 3U);
    atomicMin(&suf_best[rslot], pk);
}

extern "C" __global__
void k_suffix_inv_expand(
    const unsigned long long* __restrict__ tgt_vals,
    unsigned int n_tgt,
    const unsigned long long* __restrict__ m_vals,
    const unsigned char* __restrict__ m_costs,
    unsigned int n_m,
    unsigned long long vl,
    unsigned int phase,
    unsigned int n_inv_d1,
    const unsigned long long* __restrict__ ht_sf_key,
    const unsigned int* __restrict__ ht_sf_info,
    unsigned long long sf_mask,
    unsigned long long* __restrict__ inv_vals,
    unsigned long long* __restrict__ inv_meta,
    unsigned int* __restrict__ inv_count,
    unsigned int max_inv,
    unsigned long long* __restrict__ suf_best
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (phase == 0U) {
        unsigned long long tot = (unsigned long long)n_tgt * (unsigned long long)n_m;
        if (tid >= tot) return;
        unsigned int mi = (unsigned int)(tid / n_tgt);
        unsigned int ti = (unsigned int)(tid - (unsigned long long)mi * n_tgt);
        if (ti >= 255U || mi >= 4095U) return;
        unsigned long long T = tgt_vals[ti];
        if (T == 0ULL) return;
        if (mi == 0U) {
            unsigned int sc0 = 0U, sl0 = 0U;
            if (sf_ht_lookup(ht_sf_key, ht_sf_info, sf_mask, T, &sc0, &sl0)) {
                suf_record_hit(ti, sc0, 0U, 0U, 0U, 0U, 0U, sl0, suf_best);
            }
        }
        unsigned long long m = m_vals[mi];
        if (m == 0ULL) return;
        unsigned int bc = 1U + (unsigned int)m_costs[mi];

        unsigned long long u_cands[5];
        unsigned int op_cands[5];
        unsigned int ord_cands[5];
        int nc = 0;
        if (m <= vl - T) {
            u_cands[nc] = T + m; op_cands[nc] = 1U; ord_cands[nc] = 0U; ++nc;
        }
        if (T > m) {
            u_cands[nc] = T - m; op_cands[nc] = 0U; ord_cands[nc] = 0U; ++nc;
        } else if (m > T) {
            u_cands[nc] = m - T; op_cands[nc] = 1U; ord_cands[nc] = 1U; ++nc;
        }
        if (m >= 2ULL && (T % m) == 0ULL) {
            u_cands[nc] = T / m; op_cands[nc] = 2U; ord_cands[nc] = 0U; ++nc;
        }
        if (m >= 2ULL && T <= vl / m) {
            u_cands[nc] = T * m; op_cands[nc] = 3U; ord_cands[nc] = 0U; ++nc;
        }
        for (int ci = 0; ci < nc; ++ci) {
            unsigned long long u = u_cands[ci];
            if (u == 0ULL || u > vl) continue;
            unsigned int sc_sf = 0U, sl_sf = 0U;
            if (sf_ht_lookup(ht_sf_key, ht_sf_info, sf_mask, u, &sc_sf, &sl_sf)) {
                suf_record_hit(ti, sc_sf + bc, 1U, op_cands[ci], ord_cands[ci], mi, 0U, sl_sf, suf_best);
            }
            if (*((const volatile unsigned int*)inv_count) < max_inv) {
                unsigned int isl = atomicAdd(inv_count, 1U);
                if (isl < max_inv) {
                    inv_vals[isl] = u;
                    inv_meta[isl] = (((unsigned long long)(ti & 0xFFU)) << 56)
                                  | (((unsigned long long)(bc & 0x3FU)) << 50)
                                  | (((unsigned long long)(op_cands[ci] & 3U)) << 48)
                                  | (((unsigned long long)(ord_cands[ci] & 1U)) << 47)
                                  | ((unsigned long long)(mi & 0xFFFU));
                }
            }
        }
    } else {
        unsigned long long tot = (unsigned long long)n_inv_d1 * (unsigned long long)n_m;
        if (tid >= tot) return;
        unsigned int mi = (unsigned int)(tid / n_inv_d1);
        unsigned int inv_i = (unsigned int)(tid - (unsigned long long)mi * n_inv_d1);
        if (mi >= 4095U || inv_i >= (1U << 18)) return;
        unsigned long long X = inv_vals[inv_i];
        unsigned long long m = m_vals[mi];
        if (X == 0ULL || m == 0ULL) return;
        unsigned long long im = inv_meta[inv_i];
        unsigned int ti = (unsigned int)((im >> 56) & 0xFFU);
        unsigned int bc1 = (unsigned int)((im >> 50) & 0x3FU);
        unsigned int bc = bc1 + 1U + (unsigned int)m_costs[mi];
        if (bc >= 58U) return;

        unsigned long long y_cands[5];
        unsigned int op_cands[5];
        unsigned int ord_cands[5];
        int nc = 0;
        if (m <= vl - X) {
            y_cands[nc] = X + m; op_cands[nc] = 1U; ord_cands[nc] = 0U; ++nc;
        }
        if (X > m) {
            y_cands[nc] = X - m; op_cands[nc] = 0U; ord_cands[nc] = 0U; ++nc;
        } else if (m > X) {
            y_cands[nc] = m - X; op_cands[nc] = 1U; ord_cands[nc] = 1U; ++nc;
        }
        if (m >= 2ULL && (X % m) == 0ULL) {
            y_cands[nc] = X / m; op_cands[nc] = 2U; ord_cands[nc] = 0U; ++nc;
        }
        if (m >= 2ULL && X <= vl / m) {
            y_cands[nc] = X * m; op_cands[nc] = 3U; ord_cands[nc] = 0U; ++nc;
        }
        for (int ci = 0; ci < nc; ++ci) {
            unsigned long long y = y_cands[ci];
            if (y == 0ULL || y > vl) continue;
            unsigned int sc_sf = 0U, sl_sf = 0U;
            if (sf_ht_lookup(ht_sf_key, ht_sf_info, sf_mask, y, &sc_sf, &sl_sf)) {
                suf_record_hit(ti, sc_sf + bc, 2U, op_cands[ci], ord_cands[ci], mi, inv_i, sl_sf, suf_best);
            }
        }
    }
}

extern "C" __global__
void k_mitm_quot_near(
    const unsigned long long* __restrict__ q_vals,
    const unsigned int* __restrict__ q_tidx,
    const unsigned char* __restrict__ q_basec,
    unsigned int n_q,
    const unsigned long long* __restrict__ div_vals,
    const unsigned char* __restrict__ div_costs,
    unsigned int n_div,
    const unsigned long long* __restrict__ pool_vals,
    const unsigned char* __restrict__ pool_costs,
    unsigned int n_pool,
    const unsigned long long* __restrict__ pivots,
    unsigned int n_piv,
    unsigned int piv_step,
    unsigned int half_rad,
    unsigned int max_rem_bits,
    unsigned long long vl,
    const unsigned long long* __restrict__ ht,
    unsigned long long ht_mask,
    unsigned int shift,
    unsigned long long* __restrict__ qnear_best,
    unsigned long long* __restrict__ qnear_rem
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long tot = (unsigned long long)n_q * (unsigned long long)n_div;
    if (tid >= tot || n_pool == 0U || n_div == 0U) return;
    unsigned int qi = (unsigned int)(tid / (unsigned long long)n_div);
    unsigned int di = (unsigned int)(tid - (unsigned long long)qi * (unsigned long long)n_div);
    if (qi >= 256U || di >= 2048U) return;
    unsigned long long qv = q_vals[qi];
    unsigned long long d = div_vals[di];
    if (qv <= 1ULL || d <= 1ULL || d > qv) return;

    unsigned long long q0 = qv / d;
    if (q0 < 2ULL) q0 = 2ULL;

    unsigned int plo = 0U, phi = n_piv;
    while (plo < phi) {
        unsigned int mid = plo + ((phi - plo) >> 1);
        if (pivots[mid] <= q0) plo = mid + 1U;
        else phi = mid;
    }
    unsigned int s_lo = (plo > 0U) ? ((plo - 1U) * piv_step) : 0U;
    unsigned int s_hi = (plo < n_piv) ? (plo * piv_step) : n_pool;
    if (s_hi > n_pool) s_hi = n_pool;
    while (s_lo < s_hi) {
        unsigned int mid = s_lo + ((s_hi - s_lo) >> 1);
        if (pool_vals[mid] < q0) s_lo = mid + 1U;
        else s_hi = mid;
    }

    int bi = (int)s_lo;
    int hr = (int)half_rad;
    if (hr > 32) hr = 32;
    unsigned int ti = q_tidx[qi];
    unsigned int bc = (unsigned int)q_basec[qi];
    unsigned int cd = (unsigned int)div_costs[di];
    unsigned int q_bl = u64_bitlen(qv);
    if (ti >= 255U || (bc + cd + 2U) >= 62U) return;

    for (int off = -hr; off <= hr; ++off) {
        int idx = bi + off;
        if (idx < 0 || idx >= (int)n_pool) continue;
        unsigned long long x = pool_vals[idx];
        if (x <= 1ULL || x > vl / d) continue;
        unsigned long long prod = x * d;
        unsigned int cx = (unsigned int)pool_costs[idx];
        if ((bc + cx + cd + 2U) >= 62U || (unsigned int)idx >= (1U << 28)) continue;
        unsigned long long rem = (qv >= prod) ? (qv - prod) : (prod - qv);
        if (rem == 0ULL) {
            unsigned int tc = bc + cx + cd + 1U;
            if (tc < 63U) {
                unsigned long long pk = (((unsigned long long)(tc & 0x3FU)) << 58)
                                      | (((unsigned long long)(qi & 0xFFU)) << 50)
                                      | (((unsigned long long)(di & 0x7FFU)) << 39)
                                      | (((unsigned long long)((unsigned int)idx & 0xFFFFFFFU)) << 11)
                                      | 2ULL;
                unsigned int nslot = (ti << 3) | (((unsigned int)(qi * 131U + di * 257U + (unsigned int)idx * 2654435761U)) & 7U);
                atomicMin(&qnear_best[nslot], pk);
            }
            continue;
        }
        int cr = ht_find_cost(ht, ht_mask, shift, rem);
        if (cr >= 0) {
            unsigned int tc = bc + cx + cd + (unsigned int)cr + 2U;
            if (tc < 63U) {
                unsigned int sgn = (qv > prod) ? 0U : 1U;
                unsigned long long pk = (((unsigned long long)(tc & 0x3FU)) << 58)
                                      | (((unsigned long long)(qi & 0xFFU)) << 50)
                                      | (((unsigned long long)(di & 0x7FFU)) << 39)
                                      | (((unsigned long long)((unsigned int)idx & 0xFFFFFFFU)) << 11)
                                      | ((unsigned long long)(sgn & 3U));
                unsigned int nslot = (ti << 3) | (((unsigned int)(qi * 131U + di * 257U + (unsigned int)idx * 2654435761U)) & 7U);
                atomicMin(&qnear_best[nslot], pk);
            }
        } else if (qnear_rem != 0 && rem > 1ULL && rem < qv) {
            unsigned int bl = u64_bitlen(rem);
            if (bl <= max_rem_bits && bl + 12U <= q_bl && (bc + cx + cd + 4U) < 42U) {
                unsigned int sgn = (qv > prod) ? 0U : 1U;
                unsigned int sc = bc + cx + cd + 2U;
                unsigned int rank_n = sc + ((bl + 2U) >> 2);
                if (rank_n > 63U) rank_n = 63U;
                unsigned long long rpk = (((unsigned long long)(rank_n & 0x3FU)) << 58)
                                       | (((unsigned long long)(qi & 0xFFU)) << 50)
                                       | (((unsigned long long)(di & 0x7FFU)) << 39)
                                       | (((unsigned long long)((unsigned int)idx & 0xFFFFFFFU)) << 11)
                                       | (((unsigned long long)(sc & 0x3FU)) << 2)
                                       | ((unsigned long long)(sgn & 3U));
                unsigned int rslot = (ti << 4) | (((unsigned int)(qi * 131U + di * 257U + (unsigned int)idx * 2654435761U)) & 15U);
                atomicMin(&qnear_rem[rslot], rpk);
            }
        }
    }
}

#if !defined(__CUDA_ARCH__) && !defined(__CUDACC__) && !defined(__CUDACC_RTC__)
#ifndef __shared__
#define __shared__
#endif
inline void __syncthreads() {}
#endif

extern "C" __global__
void k_bucket_blk_hist(
    const unsigned long long* __restrict__ vals,
    unsigned int n_vals,
    const unsigned long long* __restrict__ splits,
    unsigned int n_splits,
    unsigned int grid_blocks,
    unsigned int* __restrict__ blk_hist
) {
    __shared__ unsigned int sh_h[64];
    unsigned int tid = threadIdx.x;
    unsigned int nb = n_splits + 1U;
    if (tid < 64U) sh_h[tid] = 0U;
    __syncthreads();
    unsigned long long step = (unsigned long long)grid_blocks * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)tid;
         idx < (unsigned long long)n_vals;
         idx += step) {
        unsigned long long v = vals[idx];
        unsigned int lo = 0U, hi = n_splits;
        while (lo < hi) {
            unsigned int mid = (lo + hi) >> 1;
            if (v < splits[mid]) hi = mid;
            else lo = mid + 1U;
        }
        atomicAdd(&sh_h[lo], 1U);
    }
    __syncthreads();
    if (tid < nb) {
        blk_hist[(unsigned long long)tid * (unsigned long long)grid_blocks + (unsigned long long)blockIdx.x] = sh_h[tid];
    }
}

extern "C" __global__
void k_bucket_blk_scatter(
    const unsigned long long* __restrict__ vals,
    unsigned int n_vals,
    const unsigned long long* __restrict__ splits,
    unsigned int n_splits,
    unsigned int grid_blocks,
    const unsigned int* __restrict__ blk_excl,
    unsigned long long* __restrict__ out_vals,
    unsigned int* __restrict__ out_idx
) {
    __shared__ unsigned int sh_off[64];
    unsigned int tid = threadIdx.x;
    unsigned int nb = n_splits + 1U;
    if (tid < nb) {
        sh_off[tid] = blk_excl[(unsigned long long)tid * (unsigned long long)grid_blocks + (unsigned long long)blockIdx.x];
    }
    __syncthreads();
    unsigned long long step = (unsigned long long)grid_blocks * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)tid;
         idx < (unsigned long long)n_vals;
         idx += step) {
        unsigned long long v = vals[idx];
        unsigned int lo = 0U, hi = n_splits;
        while (lo < hi) {
            unsigned int mid = (lo + hi) >> 1;
            if (v < splits[mid]) hi = mid;
            else lo = mid + 1U;
        }
        unsigned int pos = atomicAdd(&sh_off[lo], 1U);
        out_vals[pos] = v;
        out_idx[pos] = (unsigned int)idx;
    }
}
"""


_RB_CUDA_KERNELS_CACHE: dict[int, dict] = {}
_CONE_CUDA_KERNELS_CACHE: dict[int, dict] = {}

_GPU_CONE_CUDA_SRC = r"""
__device__ __forceinline__ unsigned long long cone_hash64(unsigned long long x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__device__ __forceinline__ void cone_bht_insert(
    unsigned long long* __restrict__ b_ht_keys,
    unsigned int* __restrict__ b_ht_bcost,
    unsigned long long* __restrict__ b_ht_back,
    unsigned long long b_ht_mask,
    unsigned long long v,
    unsigned int bc,
    unsigned long long back_pk
) {
    if (v == 0ULL) return;
    unsigned long long slot = cone_hash64(v) & b_ht_mask;
    for (unsigned int p = 0U; p < 128U; ++p) {
        unsigned long long prev = atomicCAS((unsigned long long*)&b_ht_keys[slot], 0ULL, v);
        if (prev == 0ULL) {
            b_ht_bcost[slot] = bc;
            b_ht_back[slot] = back_pk;
            return;
        }
        if (prev == v) return;
        slot = (slot + 1ULL) & b_ht_mask;
    }
}

__device__ __forceinline__ void cone_probe_record(
    unsigned long long v,
    unsigned int fwd_cost,
    unsigned int fwd_kind,
    unsigned int op_top,
    unsigned int idx_a,
    unsigned int idx_b,
    unsigned int max_tot_cost,
    const unsigned long long* __restrict__ b_ht_keys,
    const unsigned int* __restrict__ b_ht_bcost,
    unsigned long long b_ht_mask,
    unsigned long long* __restrict__ ht_best_hit
) {
    unsigned long long slot = cone_hash64(v) & b_ht_mask;
    for (unsigned int p = 0U; p < 128U; ++p) {
        unsigned long long k = b_ht_keys[slot];
        if (k == 0ULL) return;
        if (k == v) {
            unsigned int bc = b_ht_bcost[slot];
            if (fwd_cost + bc <= max_tot_cost) {
                unsigned long long pk = ((unsigned long long)(fwd_cost & 7U) << 61)
                                      | ((unsigned long long)(fwd_kind & 3U) << 59)
                                      | ((unsigned long long)(op_top & 7U) << 56)
                                      | ((unsigned long long)(idx_a & 0x0FFFFFFFU) << 28)
                                      | (unsigned long long)(idx_b & 0x0FFFFFFFU);
                atomicMin((unsigned long long*)&ht_best_hit[slot], pk);
            }
            return;
        }
        slot = (slot + 1ULL) & b_ht_mask;
    }
}

extern "C" __global__
void k_cone_bcone_d0(
    const unsigned long long* __restrict__ o_vals,
    unsigned int n_o,
    unsigned long long* __restrict__ b_ht_keys,
    unsigned int* __restrict__ b_ht_bcost,
    unsigned long long* __restrict__ b_ht_back,
    unsigned long long b_ht_mask
) {
    unsigned int oi = blockIdx.x * blockDim.x + threadIdx.x;
    if (oi >= n_o) return;
    unsigned long long pk = ((unsigned long long)oi << 58);
    cone_bht_insert(b_ht_keys, b_ht_bcost, b_ht_back, b_ht_mask, o_vals[oi], 0U, pk);
}

extern "C" __global__
void k_cone_bcone_d1(
    const unsigned long long* __restrict__ o_vals,
    unsigned int n_o,
    const unsigned long long* __restrict__ b_vals,
    unsigned int n_b,
    unsigned long long vl,
    unsigned long long* __restrict__ b_ht_keys,
    unsigned int* __restrict__ b_ht_bcost,
    unsigned long long* __restrict__ b_ht_back,
    unsigned long long b_ht_mask,
    unsigned long long* __restrict__ d1_vals,
    unsigned int* __restrict__ d1_meta,
    unsigned int* __restrict__ d1_cnt,
    unsigned int max_d1
) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_o * n_b) return;
    unsigned int oi = tid / n_b;
    unsigned int bi = tid % n_b;
    unsigned long long o = o_vals[oi];
    unsigned long long b = b_vals[bi];
    if (o == 0ULL || b == 0ULL) return;

    unsigned long long qv[6] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    if (o > b) qv[0] = o - b;
    if (o + b > o && o + b <= vl) qv[1] = o + b;
    if (b > o) qv[2] = b - o;
    if (b > 1ULL && (o % b) == 0ULL) qv[3] = o / b;
    if (b > 1ULL && __umul64hi(o, b) == 0ULL && o * b <= vl) qv[4] = o * b;
    if (o >= 1ULL && b > o && (b % o) == 0ULL) qv[5] = b / o;

    for (unsigned int m = 0U; m < 6U; ++m) {
        unsigned long long q = qv[m];
        if (q == 0ULL || q > vl) continue;
        unsigned long long pk = (1ULL << 62) | (1ULL << 60) | ((unsigned long long)oi << 58)
                              | ((unsigned long long)m << 16) | (unsigned long long)bi;
        cone_bht_insert(b_ht_keys, b_ht_bcost, b_ht_back, b_ht_mask, q, 1U, pk);
        unsigned int di = atomicAdd(d1_cnt, 1U);
        if (di < max_d1) {
            d1_vals[di] = q;
            d1_meta[di] = (oi << 16) | (m << 8) | (bi & 0xFFU);
        }
    }
}

extern "C" __global__
void k_cone_bcone_d2_s1(
    const unsigned long long* __restrict__ o_vals,
    unsigned int n_o,
    const unsigned long long* __restrict__ s1_vals,
    unsigned int n_s1,
    unsigned long long vl,
    unsigned long long* __restrict__ b_ht_keys,
    unsigned int* __restrict__ b_ht_bcost,
    unsigned long long* __restrict__ b_ht_back,
    unsigned long long b_ht_mask
) {
    unsigned long long tot = (unsigned long long)n_o * (unsigned long long)n_s1;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < tot;
         idx += step) {
        unsigned int oi = (unsigned int)(idx / (unsigned long long)n_s1);
        unsigned int si = (unsigned int)(idx - (unsigned long long)oi * (unsigned long long)n_s1);
        unsigned long long o = o_vals[oi];
        unsigned long long s = s1_vals[si];
        if (o == 0ULL || s == 0ULL) continue;
        unsigned long long qv[6] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        if (o > s) qv[0] = o - s;
        if (o + s > o && o + s <= vl) qv[1] = o + s;
        if (s > o) qv[2] = s - o;
        if (s > 1ULL && (o % s) == 0ULL) qv[3] = o / s;
        if (s > 1ULL && __umul64hi(o, s) == 0ULL && o * s <= vl) qv[4] = o * s;
        if (o >= 1ULL && s > o && (s % o) == 0ULL) qv[5] = s / o;

        for (unsigned int m = 0U; m < 6U; ++m) {
            unsigned long long q = qv[m];
            if (q == 0ULL || q > vl) continue;
            unsigned long long pk = (2ULL << 62) | (2ULL << 60) | ((unsigned long long)oi << 58)
                                  | ((unsigned long long)m << 16) | (unsigned long long)si;
            cone_bht_insert(b_ht_keys, b_ht_bcost, b_ht_back, b_ht_mask, q, 2U, pk);
        }
    }
}

extern "C" __global__
void k_cone_bcone_d2_d1(
    const unsigned long long* __restrict__ d1_vals,
    const unsigned int* __restrict__ d1_meta,
    unsigned int n_d1,
    const unsigned long long* __restrict__ b_vals,
    unsigned int n_b,
    unsigned long long vl,
    unsigned long long* __restrict__ b_ht_keys,
    unsigned int* __restrict__ b_ht_bcost,
    unsigned long long* __restrict__ b_ht_back,
    unsigned long long b_ht_mask
) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_d1 * n_b) return;
    unsigned int di = tid / n_b;
    unsigned int b2i = tid % n_b;
    unsigned long long d1 = d1_vals[di];
    unsigned long long b2 = b_vals[b2i];
    if (d1 == 0ULL || b2 == 0ULL) return;
    unsigned int dm = d1_meta[di];
    unsigned int oi = (dm >> 16) & 0x3U;
    unsigned int m1 = (dm >> 8) & 0x7U;
    unsigned int b1i = dm & 0xFFU;

    unsigned long long qv[6] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    if (d1 > b2) qv[0] = d1 - b2;
    if (d1 + b2 > d1 && d1 + b2 <= vl) qv[1] = d1 + b2;
    if (b2 > d1) qv[2] = b2 - d1;
    if (b2 > 1ULL && (d1 % b2) == 0ULL) qv[3] = d1 / b2;
    if (b2 > 1ULL && __umul64hi(d1, b2) == 0ULL && d1 * b2 <= vl) qv[4] = d1 * b2;
    if (d1 >= 1ULL && b2 > d1 && (b2 % d1) == 0ULL) qv[5] = b2 / d1;
    for (unsigned int m2 = 0U; m2 < 6U; ++m2) {
        unsigned long long q = qv[m2];
        if (q == 0ULL || q > vl) continue;
        unsigned long long pk = (3ULL << 62) | (2ULL << 60) | ((unsigned long long)oi << 58)
                              | ((unsigned long long)m1 << 24) | ((unsigned long long)b1i << 16)
                              | ((unsigned long long)m2 << 8) | (unsigned long long)b2i;
        cone_bht_insert(b_ht_keys, b_ht_bcost, b_ht_back, b_ht_mask, q, 2U, pk);
    }
}

extern "C" __global__
void k_cone_probe_s3(
    const unsigned long long* __restrict__ vals,
    unsigned int n_vals,
    unsigned int fwd_cost,
    unsigned int max_tot_cost,
    const unsigned long long* __restrict__ b_ht_keys,
    const unsigned int* __restrict__ b_ht_bcost,
    unsigned long long b_ht_mask,
    unsigned long long* __restrict__ ht_best_hit
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < (unsigned long long)n_vals;
         idx += step) {
        unsigned long long v = vals[idx];
        if (v == 0ULL) continue;
        cone_probe_record(
            v, fwd_cost, 0U, 0U, (unsigned int)idx, 0U, max_tot_cost,
            b_ht_keys, b_ht_bcost, b_ht_mask, ht_best_hit
        );
    }
}

extern "C" __global__
void k_cone_stream_s4(
    const unsigned long long* __restrict__ a_vals,
    unsigned int n_a,
    const unsigned long long* __restrict__ b_vals,
    unsigned int n_b,
    unsigned int fwd_kind, // 1: S3 o B, 2: S2 o S1
    unsigned int max_tot_cost,
    unsigned long long vl,
    const unsigned long long* __restrict__ b_ht_keys,
    const unsigned int* __restrict__ b_ht_bcost,
    unsigned long long b_ht_mask,
    unsigned long long* __restrict__ ht_best_hit
) {
    unsigned long long tot = (unsigned long long)n_a * (unsigned long long)n_b;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < tot;
         idx += step) {
        unsigned int ia = (unsigned int)(idx / (unsigned long long)n_b);
        unsigned int ib = (unsigned int)(idx - (unsigned long long)ia * (unsigned long long)n_b);
        unsigned long long a = a_vals[ia];
        unsigned long long b = b_vals[ib];
        unsigned long long s = a + b;
        if (s > a && s <= vl) {
            cone_probe_record(s, 4U, fwd_kind, 0U, ia, ib, max_tot_cost, b_ht_keys, b_ht_bcost, b_ht_mask, ht_best_hit);
        }
        if (a > b) {
            cone_probe_record(a - b, 4U, fwd_kind, 1U, ia, ib, max_tot_cost, b_ht_keys, b_ht_bcost, b_ht_mask, ht_best_hit);
        } else if (b > a) {
            cone_probe_record(b - a, 4U, fwd_kind, 2U, ia, ib, max_tot_cost, b_ht_keys, b_ht_bcost, b_ht_mask, ht_best_hit);
        }
        if (a > 1ULL && b > 1ULL && __umul64hi(a, b) == 0ULL && a * b <= vl) {
            cone_probe_record(a * b, 4U, fwd_kind, 3U, ia, ib, max_tot_cost, b_ht_keys, b_ht_bcost, b_ht_mask, ht_best_hit);
        }
        if (b > 1ULL && a >= b && (a % b) == 0ULL) {
            cone_probe_record(a / b, 4U, fwd_kind, 4U, ia, ib, max_tot_cost, b_ht_keys, b_ht_bcost, b_ht_mask, ht_best_hit);
        } else if (a > 1ULL && b > a && (b % a) == 0ULL) {
            cone_probe_record(b / a, 4U, fwd_kind, 5U, ia, ib, max_tot_cost, b_ht_keys, b_ht_bcost, b_ht_mask, ht_best_hit);
        }
    }
}

extern "C" __global__
void k_cone_collect_hits(
    const unsigned long long* __restrict__ b_ht_keys,
    const unsigned long long* __restrict__ b_ht_back,
    const unsigned long long* __restrict__ ht_best_hit,
    unsigned long long b_ht_cap,
    const unsigned long long* __restrict__ b_vals,
    const unsigned long long* __restrict__ s1_vals,
    const unsigned long long* __restrict__ s2_vals,
    const unsigned long long* __restrict__ s3_vals,
    const unsigned int* __restrict__ s3_meta,
    unsigned int* __restrict__ out_cnt,
    unsigned int max_hits,
    unsigned long long* __restrict__ out_q,
    unsigned long long* __restrict__ out_meta,
    unsigned long long* __restrict__ out_back,
    unsigned long long* __restrict__ out_a1,
    unsigned long long* __restrict__ out_b1,
    unsigned long long* __restrict__ out_a0,
    unsigned char* __restrict__ out_op0,
    unsigned long long* __restrict__ out_b0
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long slot = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         slot < b_ht_cap;
         slot += step) {
        unsigned long long pk = ht_best_hit[slot];
        if (pk == 0xFFFFFFFFFFFFFFFFULL) continue;
        unsigned int oi = atomicAdd(out_cnt, 1U);
        if (oi >= max_hits) return;

        unsigned int fwd_cost = (unsigned int)((pk >> 61) & 7U);
        unsigned int fwd_kind = (unsigned int)((pk >> 59) & 3U);
        unsigned int idx_a = (unsigned int)((pk >> 28) & 0x0FFFFFFFU);
        unsigned int idx_b = (unsigned int)(pk & 0x0FFFFFFFU);

        out_q[oi] = b_ht_keys[slot];
        out_meta[oi] = pk;
        out_back[oi] = b_ht_back[slot];

        unsigned long long a1 = 0ULL, b1 = 0ULL, a0 = 0ULL, b0 = 0ULL;
        unsigned char op0 = 255;
        if (fwd_kind == 1U) {
            a1 = s3_vals[idx_a];
            b1 = b_vals[idx_b];
            unsigned int m = s3_meta[idx_a];
            if ((m >> 31) != 0U) {
                op0 = (unsigned char)((m >> 26) & 7U);
                a0 = s1_vals[(m >> 13) & 0x1FFFU];
                b0 = s1_vals[m & 0x1FFFU];
            } else {
                op0 = (unsigned char)(m & 7U);
                b0 = b_vals[(m >> 3) & 0x3FU];
                a0 = s2_vals[(m >> 9)];
            }
        } else if (fwd_kind == 2U) {
            a1 = s2_vals[idx_a];
            b1 = s1_vals[idx_b];
        } else {
            if (fwd_cost == 3U) {
                a1 = s3_vals[idx_a];
                unsigned int m = s3_meta[idx_a];
                if ((m >> 31) != 0U) {
                    op0 = (unsigned char)((m >> 26) & 7U);
                    a0 = s1_vals[(m >> 13) & 0x1FFFU];
                    b0 = s1_vals[m & 0x1FFFU];
                } else {
                    op0 = (unsigned char)(m & 7U);
                    b0 = b_vals[(m >> 3) & 0x3FU];
                    a0 = s2_vals[(m >> 9)];
                }
            } else if (fwd_cost == 2U) {
                a1 = s2_vals[idx_a];
            } else if (fwd_cost == 1U) {
                a1 = s1_vals[idx_a];
            } else {
                a1 = b_vals[idx_a];
            }
        }
        out_a1[oi] = a1;
        out_b1[oi] = b1;
        out_a0[oi] = a0;
        out_op0[oi] = op0;
        out_b0[oi] = b0;
    }
}
"""


def _get_cone_kernels(cp, dev_id: int) -> Optional[dict]:
    """Compile and cache GPU-CONE-LNS NVRTC CUDA kernels per device under compile lock."""
    if dev_id in _CONE_CUDA_KERNELS_CACHE:
        return _CONE_CUDA_KERNELS_CACHE[dev_id]
    with _CUDA_COMPILE_LOCK:
        if dev_id in _CONE_CUDA_KERNELS_CACHE:
            return _CONE_CUDA_KERNELS_CACHE[dev_id]
        try:
            ensure_cuda_path(cp)
            raw_fn = getattr(cp, "RawKernel", None)
            if raw_fn is None:
                return None
            knames = (
                "k_cone_bcone_d0",
                "k_cone_bcone_d1",
                "k_cone_bcone_d2_s1",
                "k_cone_bcone_d2_d1",
                "k_cone_probe_s3",
                "k_cone_stream_s4",
                "k_cone_collect_hits",
            )
            with cp.cuda.Device(dev_id):
                kmap = {}
                for kn in knames:
                    kobj = raw_fn(_GPU_CONE_CUDA_SRC, kn)
                    if getattr(type(kobj), "__module__", "").startswith("cupy"):
                        _ = kobj.kernel
                    kmap[kn] = kobj
                _CONE_CUDA_KERNELS_CACHE[dev_id] = kmap
            diag_info("cuda_nvrtc_cone", f"Compiled {len(kmap)} GPU-CONE-LNS NVRTC kernels cleanly on GPU {dev_id}")
            return kmap
        except Exception as exc:
            diag_warn("cuda_nvrtc_cone", f"GPU-CONE-LNS NVRTC compile failed on GPU {dev_id}: {exc!r}", exc)
            return None

_RB_SMITM_CUDA_SRC = r"""
__device__ __forceinline__ unsigned long long rb_hash64(unsigned long long x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__device__ __forceinline__ unsigned long long rb_bloom_mask(unsigned long long x) {
    unsigned long long h2 = rb_hash64(x ^ 0x9e3779b97f4a7c15ULL);
    unsigned long long m = 0ULL;
    m |= 1ULL << ((unsigned int)(h2) & 63U);
    m |= 1ULL << ((unsigned int)(h2 >> 6) & 63U);
    m |= 1ULL << ((unsigned int)(h2 >> 12) & 63U);
    m |= 1ULL << ((unsigned int)(h2 >> 18) & 63U);
    m |= 1ULL << ((unsigned int)(h2 >> 24) & 63U);
    m |= 1ULL << ((unsigned int)(h2 >> 30) & 63U);
    m |= 1ULL << ((unsigned int)(h2 >> 36) & 63U);
    m |= 1ULL << ((unsigned int)(h2 >> 42) & 63U);
    return m;
}

__device__ __forceinline__ int rb_low_find_cost(
    const unsigned long long* __restrict__ keys,
    const unsigned int* __restrict__ meta,
    unsigned long long mask,
    unsigned long long x
) {
    if (x == 0ULL) return -1;
    unsigned long long slot = rb_hash64(x) & mask;
    for (unsigned int p = 0U; p < 64U; ++p) {
        unsigned long long k = keys[slot];
        if (k == 0ULL) return -1;
        if (k == x) return (int)(meta[slot] >> 28);
        slot = (slot + 1ULL) & mask;
    }
    return -1;
}

__device__ __forceinline__ unsigned int rb_s3_find_idx(
    const unsigned long long* __restrict__ keys,
    const unsigned int* __restrict__ idx_arr,
    unsigned long long mask,
    unsigned long long x
) {
    if (x == 0ULL) return 0xFFFFFFFFU;
    unsigned long long slot = rb_hash64(x) & mask;
    for (unsigned int p = 0U; p < 96U; ++p) {
        unsigned long long k = keys[slot];
        if (k == 0ULL) return 0xFFFFFFFFU;
        if (k == x) return idx_arr[slot];
        slot = (slot + 1ULL) & mask;
    }
    return 0xFFFFFFFFU;
}

__device__ __forceinline__ void rb_resolve_s3(
    unsigned int s3_idx,
    const unsigned int* __restrict__ s3_meta,
    const unsigned long long* __restrict__ b_vals,
    const unsigned long long* __restrict__ s1_vals,
    const unsigned long long* __restrict__ s2_vals,
    unsigned long long* out_a,
    unsigned char* out_op,
    unsigned long long* out_b
) {
    unsigned int m = s3_meta[s3_idx];
    if ((m >> 31) != 0U) {
        *out_op = (unsigned char)((m >> 26) & 7U);
        *out_a = s1_vals[(m >> 13) & 0x1FFFU];
        *out_b = s1_vals[m & 0x1FFFU];
    } else if ((m >> 30) != 0U) {
        *out_op = (unsigned char)((m >> 27) & 7U);
        *out_a = s2_vals[(m >> 11) & 0xFFFFU];
        *out_b = s1_vals[m & 0x7FFU];
    } else {
        *out_op = (unsigned char)(m & 7U);
        *out_b = b_vals[(m >> 3) & 0x3FU];
        *out_a = s2_vals[(m >> 9)];
    }
}

__device__ __forceinline__ unsigned long long rb_pack_hit(
    unsigned int fwd_cost, unsigned int fwd_kind, unsigned int op_top,
    unsigned int idx_a, unsigned int idx_b
) {
    return ((unsigned long long)(fwd_cost & 7U) << 61)
         | ((unsigned long long)(fwd_kind & 3U) << 59)
         | ((unsigned long long)(op_top & 7U) << 56)
         | ((unsigned long long)(idx_a & 0x0FFFFFFFU) << 28)
         | (unsigned long long)(idx_b & 0x0FFFFFFFU);
}

__device__ __forceinline__ void rb_probe_and_record(
    unsigned long long v,
    unsigned int fwd_cost,
    unsigned int fwd_kind,
    unsigned int op_top,
    unsigned int idx_a,
    unsigned int idx_b,
    unsigned int max_tot_cost,
    const unsigned long long* __restrict__ bloom64,
    unsigned long long bloom_mask,
    const unsigned long long* __restrict__ b_ht_keys,
    const unsigned int* __restrict__ b_ht_bcost,
    unsigned long long b_ht_mask,
    unsigned long long* __restrict__ ht_best_hit
) {
    unsigned long long h1 = rb_hash64(v);
    if (bloom_mask != 0ULL) {
        unsigned long long w_idx = h1 & bloom_mask;
        unsigned long long w_m = rb_bloom_mask(v);
        if ((bloom64[w_idx] & w_m) != w_m) return;
    }

    unsigned long long slot = h1 & b_ht_mask;
    for (unsigned int p = 0U; p < 128U; ++p) {
        unsigned long long k = b_ht_keys[slot];
        if (k == 0ULL) return;
        if (k == v) {
            unsigned int bc = b_ht_bcost[slot];
            if (fwd_cost + bc <= max_tot_cost) {
                unsigned long long pk = rb_pack_hit(fwd_cost, fwd_kind, op_top, idx_a, idx_b);
                atomicMin((unsigned long long*)&ht_best_hit[slot], pk);
            }
            return;
        }
        slot = (slot + 1ULL) & b_ht_mask;
    }
}

__device__ __forceinline__ void rb_emit_dm(
    unsigned int ti,
    unsigned int sign,
    unsigned int tot_c,
    unsigned long long d,
    unsigned long long qv,
    unsigned long long rv,
    int cq,
    unsigned int sq_idx,
    int cr,
    unsigned int sr_idx,
    const unsigned int* __restrict__ s3_meta,
    const unsigned long long* __restrict__ b_vals,
    const unsigned long long* __restrict__ s1_vals,
    const unsigned long long* __restrict__ s2_vals,
    unsigned int* __restrict__ out_cnt,
    unsigned int max_out,
    unsigned long long* __restrict__ dm_meta,
    unsigned long long* __restrict__ dm_d,
    unsigned long long* __restrict__ dm_q,
    unsigned long long* __restrict__ dm_r,
    unsigned long long* __restrict__ dm_qa,
    unsigned long long* __restrict__ dm_qb,
    unsigned long long* __restrict__ dm_ra,
    unsigned long long* __restrict__ dm_rb
) {
    unsigned int oi = atomicAdd(out_cnt, 1U);
    if (oi >= max_out) return;
    unsigned long long q_pa = 0ULL, q_pb = 0ULL, r_pa = 0ULL, r_pb = 0ULL;
    unsigned char q_pop = 255, r_pop = 255;
    if (cq >= 3 && sq_idx != 0xFFFFFFFFU) {
        rb_resolve_s3(sq_idx, s3_meta, b_vals, s1_vals, s2_vals, &q_pa, &q_pop, &q_pb);
    }
    if (cr >= 3 && sr_idx != 0xFFFFFFFFU) {
        rb_resolve_s3(sr_idx, s3_meta, b_vals, s1_vals, s2_vals, &r_pa, &r_pop, &r_pb);
    }
    dm_meta[oi] = ((unsigned long long)(tot_c & 0xFU) << 60)
                | ((unsigned long long)(sign & 3U) << 58)
                | ((unsigned long long)(cq & 7U) << 55)
                | ((unsigned long long)(cr & 7U) << 52)
                | ((unsigned long long)(ti & 0xFFU) << 44)
                | ((unsigned long long)(q_pop) << 8)
                | (unsigned long long)(r_pop);
    dm_d[oi] = d; dm_q[oi] = qv; dm_r[oi] = rv;
    dm_qa[oi] = q_pa; dm_qb[oi] = q_pb;
    dm_ra[oi] = r_pa; dm_rb[oi] = r_pb;
}

extern "C" __global__
void k_rb_low_insert(
    const unsigned long long* __restrict__ vals,
    unsigned int n_vals,
    unsigned int cost_u8,
    unsigned long long* __restrict__ ht_keys,
    unsigned int* __restrict__ ht_meta,
    unsigned long long mask
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vals) return;
    unsigned long long v = vals[idx];
    if (v == 0ULL) return;
    unsigned long long slot = rb_hash64(v) & mask;
    for (unsigned int p = 0U; p < 128U; ++p) {
        unsigned long long prev = atomicCAS((unsigned long long*)&ht_keys[slot], 0ULL, v);
        if (prev == v) return;
        if (prev == 0ULL) {
            ht_meta[slot] = ((cost_u8 & 3U) << 28) | (idx & 0x0FFFFFFFU);
            return;
        }
        slot = (slot + 1ULL) & mask;
    }
}

extern "C" __global__
void k_rb_s3_insert(
    unsigned int mode, // 0: S1 o S1 (ia<=ib), 1: S2 o B, 2: S2[:65536] o S1[:2048] focused band
    const unsigned long long* __restrict__ a_vals,
    unsigned int n_a,
    const unsigned long long* __restrict__ b_vals,
    unsigned int n_b,
    unsigned long long vl,
    const unsigned long long* __restrict__ low_keys,
    unsigned long long low_mask,
    unsigned long long* __restrict__ s3_ht_keys,
    unsigned long long s3_mask,
    unsigned long long* __restrict__ s3_vals,
    unsigned int* __restrict__ s3_meta,
    unsigned int* __restrict__ s3_count,
    unsigned int max_s3,
    unsigned int* __restrict__ band_cnt,
    unsigned int band_cap,
    unsigned long long sqrt_hi,
    unsigned int hi_cap
) {
    unsigned long long tot = (unsigned long long)n_a * (unsigned long long)n_b;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < tot;
         idx += step) {
        if (*((const volatile unsigned int*)s3_count) >= max_s3) return;
        unsigned int ia = (unsigned int)(idx / (unsigned long long)n_b);
        unsigned int ib = (unsigned int)(idx - (unsigned long long)ia * (unsigned long long)n_b);
        if (mode == 0U && ib < ia) continue;

        unsigned long long a = a_vals[ia];
        unsigned long long b = b_vals[ib];
        unsigned long long cands[6] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        unsigned long long s = a + b;
        if (s > a && s <= vl) cands[0] = s;
        if (a > b) {
            unsigned long long d = a - b;
            if (d <= vl) cands[1] = d;
        } else if (b > a) {
            unsigned long long d = b - a;
            if (d <= vl) cands[2] = d;
        }
        if (a > 1ULL && b > 1ULL && __umul64hi(a, b) == 0ULL) {
            unsigned long long pr = a * b;
            if (pr <= vl) cands[3] = pr;
        }
        if (b > 1ULL && a >= b && (a % b) == 0ULL) {
            unsigned long long q = a / b;
            if (q <= vl) cands[4] = q;
        } else if (a > 1ULL && b > a && (b % a) == 0ULL) {
            unsigned long long q = b / a;
            if (q <= vl) cands[5] = q;
        }

        for (unsigned int op = 0U; op < 6U; ++op) {
            unsigned long long rv = cands[op];
            if (rv == 0ULL || rv > vl) continue;
            if (mode == 2U) {
                unsigned long long lo_m2 = (sqrt_hi < vl) ? (sqrt_hi >> 4) : 1ULL;
                if (rv < lo_m2 || rv > sqrt_hi) continue;
            }
            if (*((const volatile unsigned int*)s3_count) >= max_s3) return;
            unsigned int bl = 64U - (unsigned int)__clzll(rv);
            unsigned int b_idx = (bl < 64U) ? bl : 63U;
            bool is_hi = (sqrt_hi < vl && rv > sqrt_hi);
            if (is_hi) {
                if (*((const volatile unsigned int*)&band_cnt[64]) >= hi_cap) continue;
                if (bl >= 16U && band_cnt[b_idx] >= band_cap) continue;
            } else {
                unsigned int lo_cap = (max_s3 / 6U > band_cap) ? (max_s3 / 6U) : band_cap;
                if (bl >= 16U && band_cnt[b_idx] >= lo_cap) continue;
            }

            unsigned long long ls = rb_hash64(rv) & low_mask;
            bool in_low = false;
            for (unsigned int p = 0U; p < 64U; ++p) {
                unsigned long long lk = low_keys[ls];
                if (lk == 0ULL) break;
                if (lk == rv) { in_low = true; break; }
                ls = (ls + 1ULL) & low_mask;
            }
            if (in_low) continue;

            unsigned long long slot = rb_hash64(rv) & s3_mask;
            for (unsigned int p = 0U; p < 96U; ++p) {
                unsigned long long prev = atomicCAS((unsigned long long*)&s3_ht_keys[slot], 0ULL, rv);
                if (prev == rv) break;
                if (prev == 0ULL) {
                    unsigned int oi = atomicAdd(s3_count, 1U);
                    if (oi < max_s3) {
                        s3_vals[oi] = rv;
                        if (mode == 0U) {
                            s3_meta[oi] = (1U << 31) | (op << 26) | ((ia & 0x1FFFU) << 13) | (ib & 0x1FFFU);
                        } else if (mode == 2U) {
                            s3_meta[oi] = (1U << 30) | (op << 27) | ((ia & 0xFFFFU) << 11) | (ib & 0x7FFU);
                        } else {
                            s3_meta[oi] = (ia << 9) | ((ib & 0x3FU) << 3) | op;
                        }
                        atomicAdd(&band_cnt[b_idx], 1U);
                        if (is_hi) atomicAdd(&band_cnt[64], 1U);
                    }
                    break;
                }
                slot = (slot + 1ULL) & s3_mask;
            }
        }
    }
}

extern "C" __global__
void k_rb_s3_index_ht(
    const unsigned long long* __restrict__ s3_vals,
    unsigned int n_s3,
    const unsigned long long* __restrict__ s3_ht_keys,
    unsigned int* __restrict__ s3_ht_idx,
    unsigned long long s3_mask
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < (unsigned long long)n_s3;
         idx += step) {
        unsigned long long v = s3_vals[idx];
        unsigned long long slot = rb_hash64(v) & s3_mask;
        for (unsigned int p = 0U; p < 96U; ++p) {
            unsigned long long k = s3_ht_keys[slot];
            if (k == 0ULL) break;
            if (k == v) {
                s3_ht_idx[slot] = (unsigned int)idx;
                break;
            }
            slot = (slot + 1ULL) & s3_mask;
        }
    }
}

extern "C" __global__
void k_rb_s3_mark_c4(
    const unsigned long long* __restrict__ s3_vals,
    unsigned int n_s3_c3,
    unsigned int n_s3,
    const unsigned long long* __restrict__ s3_ht_keys,
    unsigned int* __restrict__ s3_ht_idx,
    unsigned long long s3_mask
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x + (unsigned long long)n_s3_c3;
         idx < (unsigned long long)n_s3;
         idx += step) {
        unsigned long long v = s3_vals[idx];
        unsigned long long slot = rb_hash64(v) & s3_mask;
        for (unsigned int p = 0U; p < 96U; ++p) {
            unsigned long long k = s3_ht_keys[slot];
            if (k == 0ULL) break;
            if (k == v) {
                s3_ht_idx[slot] |= 0x80000000U;
                break;
            }
            slot = (slot + 1ULL) & s3_mask;
        }
    }
}

__device__ __forceinline__ void rb_record_dm_slot(
    unsigned int ti,
    unsigned int di,
    unsigned int sign,
    unsigned int tot_c,
    int cq,
    int cr,
    unsigned long long* __restrict__ dm_best_pk,
    unsigned int k_dm_slots
) {
    unsigned long long h = rb_hash64(((unsigned long long)di << 2) | (unsigned long long)(sign & 3U));
    unsigned int slot = ti * k_dm_slots + (unsigned int)(h & (unsigned long long)(k_dm_slots - 1U));
    unsigned long long pk = ((unsigned long long)(tot_c & 0xFFU) << 48)
                          | ((unsigned long long)(cq & 7U) << 45)
                          | ((unsigned long long)(cr & 7U) << 42)
                          | ((unsigned long long)(sign & 3U) << 40)
                          | (unsigned long long)(di & 0xFFFFFFFFU);
    atomicMin((unsigned long long*)&dm_best_pk[slot], pk);
}

extern "C" __global__
void k_rb_divmod_s3(
    const unsigned long long* __restrict__ targets,
    unsigned int n_t,
    const unsigned long long* __restrict__ div_vals,
    const unsigned char* __restrict__ div_costs,
    unsigned int n_div,
    unsigned long long vl,
    unsigned long long focus_hi,
    const unsigned long long* __restrict__ low_keys,
    const unsigned int* __restrict__ low_meta,
    unsigned long long low_mask,
    const unsigned long long* __restrict__ s3_ht_keys,
    const unsigned int* __restrict__ s3_ht_idx,
    unsigned long long s3_mask,
    unsigned int max_tot_cost,
    unsigned long long* __restrict__ dm_best_pk,
    unsigned int k_dm_slots
) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tot = n_t * n_div;
    if (tid >= tot) return;
    unsigned int ti = tid / n_div;
    unsigned int di = tid % n_div;
    unsigned long long t = targets[ti];
    unsigned long long d = div_vals[di];
    unsigned int cd = (unsigned int)div_costs[di];
    if (d <= 1ULL || t <= 1ULL) return;

    unsigned long long q = t / d;
    unsigned long long r = t - q * d;

    // GDDR6 bandwidth guard: skip cold S_3/HT probes when q > focus_hi for S_2/S_3 divisors
    if (focus_hi < vl && cd >= 2U && q > focus_hi) return;

    if (r == 0ULL) {
        if (q >= 2ULL) {
            int cq = rb_low_find_cost(low_keys, low_meta, low_mask, q);
            if (cq < 0 && (focus_hi >= vl || q <= focus_hi)) {
                unsigned int sq = rb_s3_find_idx(s3_ht_keys, s3_ht_idx, s3_mask, q);
                if (sq != 0xFFFFFFFFU) cq = ((sq & 0x80000000U) != 0U) ? 4 : 3;
            }
            if (cq >= 0 && cd + (unsigned int)cq + 1U <= max_tot_cost) {
                rb_record_dm_slot(ti, di, 0U, cd + (unsigned int)cq + 1U, cq, 0, dm_best_pk, k_dm_slots);
            }
        }
        return;
    }

    // Check r in low_ht (B U S_1 U S_2) FIRST before touching global s3_ht_keys; allow (S3/S4, S3/S4)
    if (q >= 1ULL) {
        int cr = rb_low_find_cost(low_keys, low_meta, low_mask, r);
        int cq = rb_low_find_cost(low_keys, low_meta, low_mask, q);
        if (cq < 0 && (focus_hi >= vl || q <= focus_hi)) {
            unsigned int sq = rb_s3_find_idx(s3_ht_keys, s3_ht_idx, s3_mask, q);
            if (sq != 0xFFFFFFFFU) {
                int cq3 = ((sq & 0x80000000U) != 0U) ? 4 : 3;
                int min_r = (cr >= 0) ? cr : 3;
                if (cd + (unsigned int)cq3 + (unsigned int)min_r + 2U <= max_tot_cost) cq = cq3;
            }
        }
        if (cq >= 0) {
            if (cr >= 0) {
                unsigned int tot_c = cd + (unsigned int)cq + (unsigned int)cr + 2U;
                if (tot_c <= max_tot_cost) {
                    rb_record_dm_slot(ti, di, 1U, tot_c, cq, cr, dm_best_pk, k_dm_slots);
                }
            } else if ((focus_hi >= vl || r <= focus_hi) && cd + (unsigned int)cq + 5U <= max_tot_cost) {
                unsigned int sr = rb_s3_find_idx(s3_ht_keys, s3_ht_idx, s3_mask, r);
                if (sr != 0xFFFFFFFFU) {
                    int cr3 = ((sr & 0x80000000U) != 0U) ? 4 : 3;
                    unsigned int tot_c = cd + (unsigned int)cq + (unsigned int)cr3 + 2U;
                    if (tot_c <= max_tot_cost) {
                        rb_record_dm_slot(ti, di, 1U, tot_c, cq, cr3, dm_best_pk, k_dm_slots);
                    }
                }
            }
        }
    }

    unsigned long long qu = q + 1ULL;
    unsigned long long ru = d - r;
    if ((focus_hi >= vl || cd < 2U || qu <= focus_hi) && __umul64hi(d, qu) == 0ULL) {
        unsigned long long hi = d * qu;
        if (hi > t && hi <= vl) {
            int cru = rb_low_find_cost(low_keys, low_meta, low_mask, ru);
            int cqu = rb_low_find_cost(low_keys, low_meta, low_mask, qu);
            if (cqu < 0 && (focus_hi >= vl || qu <= focus_hi)) {
                unsigned int squ = rb_s3_find_idx(s3_ht_keys, s3_ht_idx, s3_mask, qu);
                if (squ != 0xFFFFFFFFU) {
                    int cqu3 = ((squ & 0x80000000U) != 0U) ? 4 : 3;
                    int min_ru = (cru >= 0) ? cru : 3;
                    if (cd + (unsigned int)cqu3 + (unsigned int)min_ru + 2U <= max_tot_cost) cqu = cqu3;
                }
            }
            if (cqu >= 0) {
                if (cru >= 0) {
                    unsigned int tot_c = cd + (unsigned int)cqu + (unsigned int)cru + 2U;
                    if (tot_c <= max_tot_cost) {
                        rb_record_dm_slot(ti, di, 2U, tot_c, cqu, cru, dm_best_pk, k_dm_slots);
                    }
                } else if ((focus_hi >= vl || ru <= focus_hi) && cd + (unsigned int)cqu + 5U <= max_tot_cost) {
                    unsigned int sru = rb_s3_find_idx(s3_ht_keys, s3_ht_idx, s3_mask, ru);
                    if (sru != 0xFFFFFFFFU) {
                        int cru3 = ((sru & 0x80000000U) != 0U) ? 4 : 3;
                        unsigned int tot_c = cd + (unsigned int)cqu + (unsigned int)cru3 + 2U;
                        if (tot_c <= max_tot_cost) {
                            rb_record_dm_slot(ti, di, 2U, tot_c, cqu, cru3, dm_best_pk, k_dm_slots);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__
void k_rb_divmod_collect(
    const unsigned long long* __restrict__ dm_best_pk,
    unsigned int n_t,
    unsigned int k_dm_slots,
    const unsigned long long* __restrict__ targets,
    const unsigned long long* __restrict__ div_vals,
    const unsigned long long* __restrict__ s3_ht_keys,
    const unsigned int* __restrict__ s3_ht_idx,
    unsigned long long s3_mask,
    const unsigned int* __restrict__ s3_meta,
    const unsigned long long* __restrict__ b_vals,
    const unsigned long long* __restrict__ s1_vals,
    const unsigned long long* __restrict__ s2_vals,
    unsigned int* __restrict__ out_cnt,
    unsigned int max_out,
    unsigned long long* __restrict__ dm_meta,
    unsigned long long* __restrict__ dm_d,
    unsigned long long* __restrict__ dm_q,
    unsigned long long* __restrict__ dm_r,
    unsigned long long* __restrict__ dm_qa,
    unsigned long long* __restrict__ dm_qb,
    unsigned long long* __restrict__ dm_ra,
    unsigned long long* __restrict__ dm_rb
) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tot = n_t * k_dm_slots;
    if (tid >= tot) return;
    unsigned long long pk = dm_best_pk[tid];
    if (pk == 0xFFFFFFFFFFFFFFFFULL) return;

    unsigned int ti = tid / k_dm_slots;
    unsigned int tot_c = (unsigned int)((pk >> 48) & 0xFFU);
    int cq = (int)((pk >> 45) & 7U);
    int cr = (int)((pk >> 42) & 7U);
    unsigned int sign = (unsigned int)((pk >> 40) & 3U);
    unsigned int di = (unsigned int)(pk & 0xFFFFFFFFU);

    unsigned long long t = targets[ti];
    unsigned long long d = div_vals[di];
    unsigned long long q0 = t / d;
    unsigned long long r0 = t - q0 * d;
    unsigned long long q = (sign == 2U) ? (q0 + 1ULL) : q0;
    unsigned long long r = (sign == 0U) ? 0ULL : ((sign == 1U) ? r0 : (d - r0));

    unsigned int sq = (cq >= 3) ? rb_s3_find_idx(s3_ht_keys, s3_ht_idx, s3_mask, q) : 0xFFFFFFFFU;
    unsigned int sr = (cr >= 3) ? rb_s3_find_idx(s3_ht_keys, s3_ht_idx, s3_mask, r) : 0xFFFFFFFFU;
    if ((cq >= 3 && sq == 0xFFFFFFFFU) || (cr >= 3 && sr == 0xFFFFFFFFU)) return;
    if (sq != 0xFFFFFFFFU) sq &= 0x7FFFFFFFU;
    if (sr != 0xFFFFFFFFU) sr &= 0x7FFFFFFFU;

    rb_emit_dm(
        ti, sign, tot_c, d, q, r, cq, sq, cr, sr,
        s3_meta, b_vals, s1_vals, s2_vals, out_cnt, max_out,
        dm_meta, dm_d, dm_q, dm_r, dm_qa, dm_qb, dm_ra, dm_rb
    );
}

extern "C" __global__
void k_rb_probe_s3_batch(
    const unsigned long long* __restrict__ cands_q,
    unsigned int n_cands,
    const unsigned long long* __restrict__ s3_ht_keys,
    const unsigned int* __restrict__ s3_ht_idx,
    unsigned long long s3_mask,
    const unsigned int* __restrict__ s3_meta,
    const unsigned long long* __restrict__ b_vals,
    const unsigned long long* __restrict__ s1_vals,
    const unsigned long long* __restrict__ s2_vals,
    unsigned int* __restrict__ out_cnt,
    unsigned int max_out,
    unsigned int* __restrict__ out_cand_idx,
    unsigned long long* __restrict__ out_a,
    unsigned char* __restrict__ out_op,
    unsigned long long* __restrict__ out_b
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cands) return;
    unsigned long long q = cands_q[idx];
    unsigned int sq = rb_s3_find_idx(s3_ht_keys, s3_ht_idx, s3_mask, q);
    if (sq != 0xFFFFFFFFU) {
        sq &= 0x7FFFFFFFU;
        unsigned int oi = atomicAdd(out_cnt, 1U);
        if (oi < max_out) {
            out_cand_idx[oi] = idx;
            rb_resolve_s3(sq, s3_meta, b_vals, s1_vals, s2_vals, &out_a[oi], &out_op[oi], &out_b[oi]);
        }
    }
}

extern "C" __global__
void k_rb_bcone_insert(
    const unsigned long long* __restrict__ vals,
    const unsigned char* __restrict__ bcosts,
    unsigned int n_vals,
    unsigned long long* __restrict__ bloom64,
    unsigned long long bloom_mask,
    unsigned long long* __restrict__ b_ht_keys,
    unsigned int* __restrict__ b_ht_bcost,
    unsigned long long b_ht_mask
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < (unsigned long long)n_vals;
         idx += step) {
        unsigned long long v = vals[idx];
        if (v == 0ULL) continue;
        unsigned int bc = (unsigned int)bcosts[idx];
        unsigned long long h1 = rb_hash64(v);
        if (bloom_mask != 0ULL) {
            atomicOr((unsigned long long*)&bloom64[h1 & bloom_mask], rb_bloom_mask(v));
        }
        unsigned long long slot = h1 & b_ht_mask;
        for (unsigned int p = 0U; p < 128U; ++p) {
            unsigned long long prev = atomicCAS((unsigned long long*)&b_ht_keys[slot], 0ULL, v);
            if (prev == 0ULL || prev == v) {
                atomicMin((unsigned int*)&b_ht_bcost[slot], bc);
                break;
            }
            slot = (slot + 1ULL) & b_ht_mask;
        }
    }
}

extern "C" __global__
void k_rb_bcone_s2(
    const unsigned long long* __restrict__ targets,
    unsigned int n_t,
    const unsigned long long* __restrict__ s2_vals,
    unsigned int n_s2,
    unsigned long long vl,
    unsigned long long* __restrict__ bloom64,
    unsigned long long bloom_mask,
    unsigned long long* __restrict__ b_ht_keys,
    unsigned int* __restrict__ b_ht_bcost,
    unsigned long long b_ht_mask
) {
    unsigned long long tot = (unsigned long long)n_t * (unsigned long long)n_s2;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < tot;
         idx += step) {
        unsigned int ti = (unsigned int)(idx / (unsigned long long)n_s2);
        unsigned int si = (unsigned int)(idx - (unsigned long long)ti * (unsigned long long)n_s2);
        unsigned long long t = targets[ti];
        unsigned long long s = s2_vals[si];
        unsigned long long nv[2] = {0ULL, 0ULL};
        if (t + s > t && t + s <= vl) nv[0] = t + s;
        if (t > s) nv[1] = t - s;
        else if (s > t) nv[1] = s - t;
        for (int k = 0; k < 2; ++k) {
            unsigned long long v = nv[k];
            if (v == 0ULL || v > vl) continue;
            unsigned long long h1 = rb_hash64(v);
            if (bloom_mask != 0ULL) {
                atomicOr((unsigned long long*)&bloom64[h1 & bloom_mask], rb_bloom_mask(v));
            }
            unsigned long long slot = h1 & b_ht_mask;
            for (unsigned int p = 0U; p < 128U; ++p) {
                unsigned long long prev = atomicCAS((unsigned long long*)&b_ht_keys[slot], 0ULL, v);
                if (prev == 0ULL || prev == v) {
                    atomicMin((unsigned int*)&b_ht_bcost[slot], 3U);
                    break;
                }
                slot = (slot + 1ULL) & b_ht_mask;
            }
        }
    }
}

extern "C" __global__
void k_rb_probe_direct(
    const unsigned long long* __restrict__ vals,
    unsigned int n_vals,
    unsigned int fwd_cost,
    unsigned int max_tot_cost,
    const unsigned long long* __restrict__ bloom64,
    unsigned long long bloom_mask,
    const unsigned long long* __restrict__ b_ht_keys,
    const unsigned int* __restrict__ b_ht_bcost,
    unsigned long long b_ht_mask,
    unsigned long long* __restrict__ ht_best_hit
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < (unsigned long long)n_vals;
         idx += step) {
        unsigned long long v = vals[idx];
        if (v == 0ULL) continue;
        rb_probe_and_record(
            v, fwd_cost, 0U, 0U, (unsigned int)idx, 0U, max_tot_cost,
            bloom64, bloom_mask, b_ht_keys, b_ht_bcost, b_ht_mask, ht_best_hit
        );
    }
}

extern "C" __global__
void k_rb_stream_pairs(
    const unsigned long long* __restrict__ a_vals,
    unsigned int a_start,
    unsigned int a_end,
    const unsigned long long* __restrict__ b_vals,
    unsigned int n_b,
    unsigned int fwd_cost,
    unsigned int fwd_kind, // 1: S3 o B, 2: S2 o S1
    unsigned int max_tot_cost,
    unsigned long long vl,
    const unsigned long long* __restrict__ bloom64,
    unsigned long long bloom_mask,
    const unsigned long long* __restrict__ b_ht_keys,
    const unsigned int* __restrict__ b_ht_bcost,
    unsigned long long b_ht_mask,
    unsigned long long* __restrict__ ht_best_hit
) {
    if (a_end <= a_start) return;
    unsigned int n_a_slice = a_end - a_start;
    unsigned long long tot = (unsigned long long)n_a_slice * (unsigned long long)n_b;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         idx < tot;
         idx += step) {
        unsigned int local_ia = (unsigned int)(idx / (unsigned long long)n_b);
        unsigned int ib = (unsigned int)(idx - (unsigned long long)local_ia * (unsigned long long)n_b);
        unsigned int ia = a_start + local_ia;
        unsigned long long a = a_vals[ia];
        unsigned long long b = b_vals[ib];

        unsigned long long s = a + b;
        if (s > a && s <= vl) {
            rb_probe_and_record(
                s, fwd_cost, fwd_kind, 0U, ia, ib, max_tot_cost,
                bloom64, bloom_mask, b_ht_keys, b_ht_bcost, b_ht_mask, ht_best_hit
            );
        }
        if (a > b) {
            unsigned long long d = a - b;
            if (d <= vl) {
                rb_probe_and_record(
                    d, fwd_cost, fwd_kind, 1U, ia, ib, max_tot_cost,
                    bloom64, bloom_mask, b_ht_keys, b_ht_bcost, b_ht_mask, ht_best_hit
                );
            }
        } else if (b > a) {
            unsigned long long d = b - a;
            if (d <= vl) {
                rb_probe_and_record(
                    d, fwd_cost, fwd_kind, 2U, ia, ib, max_tot_cost,
                    bloom64, bloom_mask, b_ht_keys, b_ht_bcost, b_ht_mask, ht_best_hit
                );
            }
        }
        if (a > 1ULL && b > 1ULL && __umul64hi(a, b) == 0ULL) {
            unsigned long long pr = a * b;
            if (pr <= vl) {
                rb_probe_and_record(
                    pr, fwd_cost, fwd_kind, 3U, ia, ib, max_tot_cost,
                    bloom64, bloom_mask, b_ht_keys, b_ht_bcost, b_ht_mask, ht_best_hit
                );
            }
        }
        if (b > 1ULL && a >= b && (a % b) == 0ULL) {
            unsigned long long q = a / b;
            if (q <= vl) {
                rb_probe_and_record(
                    q, fwd_cost, fwd_kind, 4U, ia, ib, max_tot_cost,
                    bloom64, bloom_mask, b_ht_keys, b_ht_bcost, b_ht_mask, ht_best_hit
                );
            }
        } else if (a > 1ULL && b > a && (b % a) == 0ULL) {
            unsigned long long q = b / a;
            if (q <= vl) {
                rb_probe_and_record(
                    q, fwd_cost, fwd_kind, 5U, ia, ib, max_tot_cost,
                    bloom64, bloom_mask, b_ht_keys, b_ht_bcost, b_ht_mask, ht_best_hit
                );
            }
        }
    }
}

extern "C" __global__
void k_rb_collect_hits(
    const unsigned long long* __restrict__ b_ht_keys,
    const unsigned long long* __restrict__ ht_best_hit,
    unsigned long long b_ht_cap,
    const unsigned long long* __restrict__ b_vals,
    const unsigned long long* __restrict__ s1_vals,
    const unsigned long long* __restrict__ s2_vals,
    const unsigned long long* __restrict__ s3_vals,
    const unsigned int* __restrict__ s3_meta,
    unsigned int* __restrict__ out_cnt,
    unsigned int max_hits,
    unsigned long long* __restrict__ out_q,
    unsigned long long* __restrict__ out_meta,
    unsigned long long* __restrict__ out_a1,
    unsigned long long* __restrict__ out_b1,
    unsigned long long* __restrict__ out_a0,
    unsigned char* __restrict__ out_op0,
    unsigned long long* __restrict__ out_b0
) {
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long slot = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
         slot < b_ht_cap;
         slot += step) {
        unsigned long long pk = ht_best_hit[slot];
        if (pk == 0xFFFFFFFFFFFFFFFFULL) continue;
        unsigned int oi = atomicAdd(out_cnt, 1U);
        if (oi >= max_hits) return;

        unsigned int fwd_cost = (unsigned int)((pk >> 61) & 7U);
        unsigned int fwd_kind = (unsigned int)((pk >> 59) & 3U);
        unsigned int idx_a = (unsigned int)((pk >> 28) & 0x0FFFFFFFU);
        unsigned int idx_b = (unsigned int)(pk & 0x0FFFFFFFU);

        out_q[oi] = b_ht_keys[slot];
        out_meta[oi] = pk;

        unsigned long long a1 = 0ULL, b1 = 0ULL, a0 = 0ULL, b0 = 0ULL;
        unsigned char op0 = 255;
        if (fwd_kind == 1U) {
            a1 = s3_vals[idx_a];
            b1 = b_vals[idx_b];
            rb_resolve_s3(idx_a, s3_meta, b_vals, s1_vals, s2_vals, &a0, &op0, &b0);
        } else if (fwd_kind == 2U) {
            a1 = s2_vals[idx_a];
            b1 = s1_vals[idx_b];
        } else {
            if (fwd_cost == 3U) {
                a1 = s3_vals[idx_a];
                rb_resolve_s3(idx_a, s3_meta, b_vals, s1_vals, s2_vals, &a0, &op0, &b0);
            } else if (fwd_cost == 2U) {
                a1 = s2_vals[idx_a];
            } else if (fwd_cost == 1U) {
                a1 = s1_vals[idx_a];
            } else {
                a1 = b_vals[idx_a];
            }
        }
        out_a1[oi] = a1;
        out_b1[oi] = b1;
        out_a0[oi] = a0;
        out_op0[oi] = op0;
        out_b0[oi] = b0;
    }
}
"""


def _get_rb_smitm_kernels(cp, dev_id: int) -> Optional[dict]:
    """Compile and cache RB-SMitM NVRTC CUDA kernels per device under compile lock."""
    if dev_id in _RB_CUDA_KERNELS_CACHE:
        return _RB_CUDA_KERNELS_CACHE[dev_id]
    with _CUDA_COMPILE_LOCK:
        if dev_id in _RB_CUDA_KERNELS_CACHE:
            return _RB_CUDA_KERNELS_CACHE[dev_id]
        try:
            ensure_cuda_path(cp)
            raw_fn = getattr(cp, "RawKernel", None)
            if raw_fn is None:
                return None
            knames = (
                "k_rb_low_insert",
                "k_rb_s3_insert",
                "k_rb_s3_index_ht",
                "k_rb_s3_mark_c4",
                "k_rb_divmod_s3",
                "k_rb_divmod_collect",
                "k_rb_probe_s3_batch",
                "k_rb_bcone_insert",
                "k_rb_bcone_s2",
                "k_rb_probe_direct",
                "k_rb_stream_pairs",
                "k_rb_collect_hits",
            )
            with cp.cuda.Device(dev_id):
                kmap = {}
                for kn in knames:
                    kobj = raw_fn(_RB_SMITM_CUDA_SRC, kn)
                    if getattr(type(kobj), "__module__", "").startswith("cupy"):
                        _ = kobj.kernel
                    kmap[kn] = kobj
                _RB_CUDA_KERNELS_CACHE[dev_id] = kmap
            diag_info("cuda_nvrtc", f"Compiled {len(kmap)} RB-SMitM NVRTC kernels cleanly on GPU {dev_id}")
            return kmap
        except Exception as exc:
            diag_warn("cuda_nvrtc_rb", f"RB-SMitM NVRTC compile failed on GPU {dev_id}: {exc!r}", exc)
            return None


def _get_cuda_mitm_kernels(cp, dev_id: int):
    """Compile and cache NVRTC CUDA kernels per device under a strict lock; log full NVRTC errors cleanly."""
    global _CUDA_LAST_ERROR
    if dev_id in _CUDA_KERNELS_CACHE:
        return _CUDA_KERNELS_CACHE[dev_id]
    with _CUDA_COMPILE_LOCK:
        if dev_id in _CUDA_KERNELS_CACHE:
            return _CUDA_KERNELS_CACHE[dev_id]
        try:
            ensure_cuda_path(cp)
            raw_fn = getattr(cp, "RawKernel", None)
            if raw_fn is None:
                _CUDA_LAST_ERROR = "cupy.RawKernel attribute missing"
                diag_warn("cuda_nvrtc", _CUDA_LAST_ERROR, fatal_in_strict=True)
                return None
            with cp.cuda.Device(dev_id):
                k_ins = raw_fn(_CUDA_MITM_SRC, "k_ht_insert")
                k_dir = raw_fn(_CUDA_MITM_SRC, "k_mitm_direct")
                k_l1 = raw_fn(_CUDA_MITM_SRC, "k_mitm_l1_join")
                k_xy = raw_fn(_CUDA_MITM_SRC, "k_mitm_xy_probe")
                k_sq = raw_fn(_CUDA_MITM_SRC, "k_mitm_sq_probe")
                k_yj = raw_fn(_CUDA_MITM_SRC, "k_mitm_y_join")
                k_bfs = raw_fn(_CUDA_MITM_SRC, "k_bfs_expand")
                k_xytr = raw_fn(_CUDA_MITM_SRC, "k_mitm_xy_topk_rem")
                k_tp = raw_fn(_CUDA_MITM_SRC, "k_mitm_tpair_probe")
                k_res = raw_fn(_CUDA_MITM_SRC, "k_gpu_hub_resonance")
                k_back = raw_fn(_CUDA_MITM_SRC, "k_backward_cone_probe")
                k_bd1 = raw_fn(_CUDA_MITM_SRC, "k_back_expand_d1")
                k_bd2 = raw_fn(_CUDA_MITM_SRC, "k_back_expand_d2")
                k_fmb = raw_fn(_CUDA_MITM_SRC, "k_fwd_meet_back")
                k_near = raw_fn(_CUDA_MITM_SRC, "k_mitm_near_sum")
                k_lv_fwd = raw_fn(_CUDA_MITM_SRC, "k_live_fwd_expand")
                k_suf_inv = raw_fn(_CUDA_MITM_SRC, "k_suffix_inv_expand")
                k_qnear = raw_fn(_CUDA_MITM_SRC, "k_mitm_quot_near")
                k_bpf = raw_fn(_CUDA_MITM_SRC, "k_back_probe_fwd")
                k_bhist = raw_fn(_CUDA_MITM_SRC, "k_bucket_blk_hist")
                k_bscat = raw_fn(_CUDA_MITM_SRC, "k_bucket_blk_scatter")
                ks = (k_ins, k_dir, k_l1, k_xy, k_sq, k_yj, k_bfs, k_xytr, k_tp, k_res, k_back, k_bd1, k_bd2, k_fmb, k_near, k_lv_fwd, k_suf_inv, k_qnear, k_bpf, k_bhist, k_bscat)
                # Eagerly materialize NVRTC modules serially inside the compile lock so Dual-T4
                # worker threads never race in CuPy `assemble_cupy_compiler_options`.
                for k_obj in ks:
                    if getattr(type(k_obj), "__module__", "").startswith("cupy"):
                        _ = k_obj.kernel
                _CUDA_KERNELS_CACHE[dev_id] = ks
            diag_info("cuda_nvrtc", f"Compiled 21 NVRTC kernels cleanly on GPU {dev_id}")
            return _CUDA_KERNELS_CACHE[dev_id]
        except Exception as exc:
            _CUDA_LAST_ERROR = f"NVRTC compilation failed on GPU {dev_id}: {exc!r}"
            diag_warn("cuda_nvrtc", _CUDA_LAST_ERROR, exc, fatal_in_strict=True)
            return None


_MITM2_CPP_SOURCE = r'''
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#if !defined(_WIN32) || defined(_GLIBCXX_HAS_GTHREADS)
#include <thread>
#define SANTA_HAS_STD_THREAD 1
#else
#define SANTA_HAS_STD_THREAD 0
#endif

namespace {

static inline uint64_t apply_u64(uint8_t op, uint64_t a, uint64_t b, uint64_t vl) {
    if (op == 0) {
        __uint128_t r = (__uint128_t)a + (__uint128_t)b;
        return (r > 0 && r <= (__uint128_t)vl) ? (uint64_t)r : 0ULL;
    } else if (op == 1) {
        if (a <= b) return 0ULL;
        uint64_t r = a - b;
        return (r <= vl) ? r : 0ULL;
    } else if (op == 2) {
        __uint128_t r = (__uint128_t)a * (__uint128_t)b;
        return (r > 0 && r <= (__uint128_t)vl) ? (uint64_t)r : 0ULL;
    } else if (op == 3) {
        if (b == 0 || (a % b) != 0) return 0ULL;
        uint64_t r = a / b;
        return (r > 0 && r <= vl) ? r : 0ULL;
    }
    return 0ULL;
}

static inline uint64_t rb_isqrt_u64(uint64_t x) {
    if (x <= 1ULL) return x;
    uint64_t r = (uint64_t)std::sqrt((double)x);
    while ((__uint128_t)(r + 1ULL) * (r + 1ULL) <= (__uint128_t)x) ++r;
    while ((__uint128_t)r * r > (__uint128_t)x) --r;
    return r;
}

struct MNode {
    uint64_t val;
    uint32_t left;
    uint32_t right;
    uint8_t op;
    uint8_t cost; // marginal ops from base S0 (0 for S0, 1 for S1, 2 for D2, 3 for S2)
};

struct ValHT {
    uint32_t cap = 0;
    uint32_t mask = 0;
    std::vector<uint64_t> keys;
    std::vector<uint32_t> vals; // node_idx + 1 (0 = empty)

    void init(uint32_t max_nodes) {
        uint32_t c = 1024;
        while (c < max_nodes * 2u) c <<= 1;
        cap = c;
        mask = c - 1u;
        keys.assign(c, 0ULL);
        vals.assign(c, 0u);
    }

    static inline uint32_t hash64(uint64_t k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33;
        return (uint32_t)k;
    }

    inline int32_t find(uint64_t k) const {
        if (k == 0 || cap == 0) return -1;
        uint32_t h = hash64(k) & mask;
        while (keys[h] != 0ULL) {
            if (keys[h] == k) return (int32_t)(vals[h] - 1u);
            h = (h + 1u) & mask;
        }
        return -1;
    }

    inline void insert_if_absent(uint64_t k, uint32_t idx) {
        uint32_t h = hash64(k) & mask;
        while (keys[h] != 0ULL) {
            if (keys[h] == k) return;
            h = (h + 1u) & mask;
        }
        keys[h] = k;
        vals[h] = idx + 1u;
    }
};

struct MitmTable {
    uint64_t vl = 0;
    std::vector<MNode> nodes;
    ValHT ht;
    std::vector<uint32_t> sorted_idx; // indices sorted ascending by nodes[idx].val
    std::vector<uint64_t> sorted_val; // parallel array for branchless binary search
    std::vector<uint32_t> cheap_s1_order; // S0/S1 sorted ascending by (cost, val)
    uint32_t end_s0 = 0;
    uint32_t end_s1 = 0;
    uint32_t end_d2 = 0;

    void build(const uint64_t* base, int n_base, uint64_t vlim, uint32_t max_nodes) {
        vl = vlim;
        nodes.clear();
        nodes.reserve(std::min<uint32_t>(max_nodes, 2500000u));
        ht.init(max_nodes);

        auto try_add = [&](uint64_t v, uint8_t op, uint32_t l, uint32_t r, uint8_t cost) -> bool {
            if (v == 0 || v > vl || nodes.size() >= max_nodes) return false;
            int32_t ex = ht.find(v);
            if (ex >= 0) {
                if (cost < nodes[ex].cost) {
                    nodes[ex].op = op;
                    nodes[ex].left = l;
                    nodes[ex].right = r;
                    nodes[ex].cost = cost;
                }
                return false;
            }
            uint32_t idx = (uint32_t)nodes.size();
            nodes.push_back(MNode{v, l, r, op, cost});
            ht.insert_if_absent(v, idx);
            return true;
        };

        for (int i = 0; i < n_base; ++i) {
            if (base[i] > 0 && base[i] <= vl) {
                if (ht.find(base[i]) < 0) {
                    uint32_t idx = (uint32_t)nodes.size();
                    nodes.push_back(MNode{base[i], 0, 0, 255, 0});
                    ht.insert_if_absent(base[i], idx);
                }
            }
        }
        end_s0 = (uint32_t)nodes.size();

        // Always try 1 via s/s if absent
        if (end_s0 > 0 && ht.find(1ULL) < 0) {
            try_add(1ULL, 3, 0, 0, 1);
        }

        // S1: 1 op from S0 x S0
        for (uint32_t i = 0; i < end_s0; ++i) {
            uint64_t a = nodes[i].val;
            for (uint32_t j = i; j < end_s0; ++j) {
                uint64_t b = nodes[j].val;
                try_add(apply_u64(0, a, b, vl), 0, i, j, 1);
                try_add(apply_u64(2, a, b, vl), 2, i, j, 1);
                if (a > b) try_add(a - b, 1, i, j, 1);
                else if (b > a) try_add(b - a, 1, j, i, 1);
                if (b > 0 && a % b == 0) try_add(a / b, 3, i, j, 1);
                else if (a > 0 && b % a == 0 && i != j) try_add(b / a, 3, j, i, 1);
            }
        }
        end_s1 = (uint32_t)nodes.size();

        // D2: S1 op S0 (cost 2)
        for (uint32_t i = end_s0; i < end_s1 && nodes.size() < max_nodes; ++i) {
            uint64_t a = nodes[i].val;
            for (uint32_t j = 0; j < end_s0 && nodes.size() < max_nodes; ++j) {
                uint64_t b = nodes[j].val;
                try_add(apply_u64(0, a, b, vl), 0, i, j, 2);
                try_add(apply_u64(2, a, b, vl), 2, i, j, 2);
                if (a > b) try_add(a - b, 1, i, j, 2);
                else if (b > a) try_add(b - a, 1, j, i, 2);
                if (b > 0 && a % b == 0) try_add(a / b, 3, i, j, 2);
                else if (a > 0 && b % a == 0) try_add(b / a, 3, j, i, 2);
            }
        }
        end_d2 = (uint32_t)nodes.size();

        // Depth-3 D2 op S0 expansion (cost 3) before S1 op S1
        uint32_t d2_s0_cap = end_d2 + (max_nodes > end_d2 ? (max_nodes - end_d2) / 3u : 0u);
        for (uint32_t i = end_s0; i < end_d2 && nodes.size() < d2_s0_cap; ++i) {
            uint64_t a = nodes[i].val;
            uint8_t ca = nodes[i].cost;
            if (ca >= 3) continue;
            for (uint32_t j = 0; j < end_s0 && nodes.size() < d2_s0_cap; ++j) {
                uint64_t b = nodes[j].val;
                uint8_t nc = (uint8_t)(ca + 1);
                try_add(apply_u64(0, a, b, vl), 0, i, j, nc);
                try_add(apply_u64(2, a, b, vl), 2, i, j, nc);
                if (a > b) try_add(a - b, 1, i, j, nc);
                else if (b > a) try_add(b - a, 1, j, i, nc);
                if (b > 0 && a % b == 0) try_add(a / b, 3, i, j, nc);
                else if (a > 0 && b % a == 0) try_add(b / a, 3, j, i, nc);
            }
        }

        // S2: bounded S1 op S1 across bit scales (cost <= 3 from S0)
        // Prioritize balanced products & diffs from diverse S1 slice
        std::vector<uint32_t> s1_all;
        s1_all.reserve(end_s1);
        for (uint32_t i = 0; i < end_s1; ++i) s1_all.push_back(i);
        std::sort(s1_all.begin(), s1_all.end(), [&](uint32_t x, uint32_t y) {
            if (nodes[x].cost != nodes[y].cost) return nodes[x].cost < nodes[y].cost;
            return nodes[x].val < nodes[y].val;
        });
        cheap_s1_order = s1_all;
        uint32_t s1_cap = std::min<uint32_t>((uint32_t)s1_all.size(), (max_nodes >= 4000000u) ? 3200u : 2400u);
        // Always retain S0 + cheapest S1 densely before striding larger S1 values
        std::vector<uint32_t> s1_pick;
        s1_pick.reserve(s1_cap);
        if (s1_all.size() <= s1_cap) {
            s1_pick = s1_all;
        } else {
            uint32_t pin_k = std::min<uint32_t>((uint32_t)s1_all.size(), std::max<uint32_t>(end_s0, s1_cap / 2u));
            for (uint32_t k = 0; k < pin_k; ++k) s1_pick.push_back(s1_all[k]);
            uint32_t rem_cap = s1_cap - pin_k;
            if (rem_cap > 0) {
                double stride = (double)(s1_all.size() - pin_k) / (double)rem_cap;
                for (uint32_t k = 0; k < rem_cap; ++k) s1_pick.push_back(s1_all[pin_k + (size_t)(k * stride)]);
            }
        }

        uint32_t s2_budget = (max_nodes > end_d2) ? (max_nodes - end_d2) : 0;
        uint32_t mul_budget = (uint32_t)(s2_budget * 0.75);
        for (size_t ii = 0; ii < s1_pick.size() && nodes.size() < end_d2 + mul_budget; ++ii) {
            uint32_t i = s1_pick[ii];
            uint64_t a = nodes[i].val;
            if (a <= 1) continue;
            uint8_t ca = nodes[i].cost;
            for (size_t jj = ii; jj < s1_pick.size() && nodes.size() < end_d2 + mul_budget; ++jj) {
                uint32_t j = s1_pick[jj];
                uint64_t b = nodes[j].val;
                if (b <= 1) continue;
                uint8_t c_ij = (uint8_t)(ca + nodes[j].cost + 1);
                if (c_ij > 3) continue;
                __uint128_t prod = (__uint128_t)a * (__uint128_t)b;
                if (prod <= (__uint128_t)vl) {
                    try_add((uint64_t)prod, 2, i, j, c_ij);
                } else {
                    break; // s1_pick sorted by cost then val within same cost!
                }
            }
        }
        // Add/sub S1 x S1 in remaining budget (dense small sums/diffs!)
        uint32_t add_limit = std::min<uint32_t>((uint32_t)s1_pick.size(), 900u);
        for (uint32_t ii = 0; ii < add_limit && nodes.size() < max_nodes; ++ii) {
            uint32_t i = s1_pick[ii];
            uint64_t a = nodes[i].val;
            uint8_t ca = nodes[i].cost;
            for (uint32_t jj = ii; jj < add_limit && nodes.size() < max_nodes; ++jj) {
                uint32_t j = s1_pick[jj];
                uint64_t b = nodes[j].val;
                uint8_t c_ij = (uint8_t)(ca + nodes[j].cost + 1);
                if (c_ij > 3) continue;
                if (a + b <= vl) try_add(a + b, 0, i, j, c_ij);
                if (a > b) try_add(a - b, 1, i, j, c_ij);
                else if (b > a) try_add(b - a, 1, j, i, c_ij);
            }
        }

        // Build sorted index for binary searches & two-pointer scans
        uint32_t n = (uint32_t)nodes.size();
        sorted_idx.resize(n);
        for (uint32_t i = 0; i < n; ++i) sorted_idx[i] = i;
        std::sort(sorted_idx.begin(), sorted_idx.end(), [&](uint32_t x, uint32_t y) {
            return nodes[x].val < nodes[y].val;
        });
        sorted_val.resize(n);
        for (uint32_t i = 0; i < n; ++i) sorted_val[i] = nodes[sorted_idx[i]].val;
    }

    // Reconstruct true DAG dependency ops needed beyond S0 for a node index `idx`
    // Appends topological edges (op, a, b, res) to `out` avoiding duplicates
    void collect_node_dag(uint32_t idx, std::vector<uint8_t>& vis, std::vector<MNode>& out) const {
        if (idx >= nodes.size() || vis[idx] || nodes[idx].cost == 0) return;
        vis[idx] = 1;
        collect_node_dag(nodes[idx].left, vis, out);
        collect_node_dag(nodes[idx].right, vis, out);
        out.push_back(nodes[idx]);
    }
};

struct RecipeStep {
    uint64_t a, b, res;
    uint8_t op;
};

static bool solve_small_residual(
    const MitmTable& tbl,
    uint64_t rem,
    int max_cost,
    std::vector<uint32_t>& dep_nodes,
    std::vector<RecipeStep>& extra_steps,
    int& total_cost,
    bool allow_rat = true
) {
    if (rem == 0 || rem > tbl.vl) return false;
    int32_t h0 = tbl.ht.find(rem);
    if (h0 >= 0) {
        if ((int)tbl.nodes[h0].cost > max_cost) return false;
        dep_nodes.push_back((uint32_t)h0);
        total_cost = tbl.nodes[h0].cost;
        return true;
    }
    if (max_cost <= 2) return false;

    int best_c = max_cost + 1;
    std::vector<uint32_t> best_deps;
    std::vector<RecipeStep> best_extra;

    // 1. Check rem = A +- B via sorted scan over cheap nodes (D2!)
    for (uint32_t idx = 0; idx < tbl.end_d2; ++idx) {
        uint64_t b = tbl.nodes[idx].val;
        uint8_t cb = tbl.nodes[idx].cost;
        if (cb + 1 >= best_c) continue;
        if (rem + b <= tbl.vl) {
            int32_t ha = tbl.ht.find(rem + b);
            if (ha >= 0 && (int)tbl.nodes[ha].cost + (int)cb + 1 < best_c) {
                best_c = tbl.nodes[ha].cost + cb + 1;
                best_deps = {(uint32_t)ha, idx};
                best_extra = {RecipeStep{tbl.nodes[ha].val, b, rem, 1}};
            }
        }
        if (rem > b) {
            int32_t ha = tbl.ht.find(rem - b);
            if (ha >= 0 && (int)tbl.nodes[ha].cost + (int)cb + 1 < best_c) {
                best_c = tbl.nodes[ha].cost + cb + 1;
                best_deps = {(uint32_t)ha, idx};
                best_extra = {RecipeStep{tbl.nodes[ha].val, b, rem, 0}};
            }
        } else if (b > rem) {
            int32_t ha = tbl.ht.find(b - rem);
            if (ha >= 0 && (int)tbl.nodes[ha].cost + (int)cb + 1 < best_c) {
                best_c = tbl.nodes[ha].cost + cb + 1;
                best_deps = {idx, (uint32_t)ha};
                best_extra = {RecipeStep{b, tbl.nodes[ha].val, rem, 1}};
            }
        }
    }

    // 2. Check rem = X * y +- Z with cheapest cost-sorted y in S0/S1[:900], X in sorted_val
    uint32_t y_lim = std::min<uint32_t>((uint32_t)tbl.cheap_s1_order.size(), 900u);
    const auto& sv = tbl.sorted_val;
    for (uint32_t yi = 0; yi < y_lim; ++yi) {
        uint32_t y_idx = tbl.cheap_s1_order[yi];
        uint64_t y = tbl.nodes[y_idx].val;
        if (y <= 1) continue;
        uint8_t cy = tbl.nodes[y_idx].cost;
        if (cy + 2 >= best_c) continue;
        uint64_t q0 = rem / y;
        auto it = std::lower_bound(sv.begin(), sv.end(), q0);
        size_t pos = (size_t)(it - sv.begin());
        size_t lo = (pos >= 2) ? pos - 2 : 0;
        size_t hi = std::min(sv.size(), pos + 3);
        for (size_t k = lo; k < hi; ++k) {
            uint32_t x_idx = tbl.sorted_idx[k];
            uint64_t xv = tbl.nodes[x_idx].val;
            uint8_t cx = tbl.nodes[x_idx].cost;
            __uint128_t prod128 = (__uint128_t)xv * (__uint128_t)y;
            if (prod128 > (__uint128_t)tbl.vl || prod128 == 0) continue;
            uint64_t prod = (uint64_t)prod128;
            if (prod == rem) {
                int c = cx + cy + 1;
                if (c < best_c) {
                    best_c = c;
                    best_deps = {x_idx, y_idx};
                    best_extra = {RecipeStep{xv, y, rem, 2}};
                }
            } else {
                uint64_t diff = (rem > prod) ? (rem - prod) : (prod - rem);
                int32_t hz = tbl.ht.find(diff);
                if (hz >= 0) {
                    int c = cx + cy + tbl.nodes[hz].cost + 2;
                    if (c < best_c) {
                        best_c = c;
                        best_deps = {x_idx, y_idx, (uint32_t)hz};
                        if (rem > prod) {
                            best_extra = {RecipeStep{xv, y, prod, 2}, RecipeStep{prod, diff, rem, 0}};
                        } else {
                            best_extra = {RecipeStep{xv, y, prod, 2}, RecipeStep{prod, diff, rem, 1}};
                        }
                    }
                }
            }
        }
    }

    // 3. Bounded cheap rational residual rem = B / b when called top-down
    if (allow_rat && best_c > 5 && max_cost >= 4) {
        uint32_t rb_lim = std::min<uint32_t>((uint32_t)tbl.cheap_s1_order.size(), 24u);
        for (uint32_t rbi = 0; rbi < rb_lim; ++rbi) {
            uint32_t b_idx = tbl.cheap_s1_order[rbi];
            uint64_t bv = tbl.nodes[b_idx].val;
            if (bv <= 1 || bv > 64ULL) continue;
            uint8_t cb = tbl.nodes[b_idx].cost;
            if (cb + 3 >= best_c) continue;
            __uint128_t rb128 = (__uint128_t)rem * (__uint128_t)bv;
            if (rb128 > (__uint128_t)tbl.vl) continue;
            std::vector<uint32_t> d_r;
            std::vector<RecipeStep> e_r;
            int c_r = 0;
            int rem_b = std::min(max_cost, best_c - 1) - (int)cb - 1;
            if (rem_b >= 1 && solve_small_residual(tbl, (uint64_t)rb128, rem_b, d_r, e_r, c_r, false)) {
                int tot = c_r + (int)cb + 1;
                if (tot < best_c && tot <= max_cost) {
                    best_c = tot;
                    best_deps = std::move(d_r);
                    best_deps.push_back(b_idx);
                    best_extra = std::move(e_r);
                    best_extra.push_back(RecipeStep{(uint64_t)rb128, bv, rem, 3});
                }
            }
        }
    }

    if (best_c <= max_cost) {
        dep_nodes = std::move(best_deps);
        extra_steps = std::move(best_extra);
        total_cost = best_c;
        return true;
    }
    return false;
}

static bool solve_target_mitm(
    const MitmTable& tbl,
    uint64_t T,
    int max_steps_budget,
    std::vector<RecipeStep>& out_recipe,
    int& est_cost
) {
    out_recipe.clear();
    if (T == 0 || T > tbl.vl) return false;

    // Try fast exact hit or small residual (Probes 1..3)
    int best_cost = max_steps_budget + 1;
    std::vector<uint32_t> best_deps;
    std::vector<RecipeStep> best_extra;

    {
        std::vector<uint32_t> d0;
        std::vector<RecipeStep> e0;
        int c0 = 0;
        if (solve_small_residual(tbl, T, max_steps_budget, d0, e0, c0)) {
            best_cost = c0;
            best_deps = std::move(d0);
            best_extra = std::move(e0);
        }
    }

    // Probe 4: Rational multipliers b * T for b in S0 / cheap S1[:32] -> (result / b)
    if (best_cost > 5) {
        uint32_t b_lim = std::min<uint32_t>(tbl.end_s1, 48u);
        for (uint32_t b_idx = 0; b_idx < b_lim; ++b_idx) {
            uint64_t b = tbl.nodes[b_idx].val;
            if (b <= 1) continue;
            uint8_t cb = tbl.nodes[b_idx].cost;
            if (cb + 3 >= best_cost) continue;
            __uint128_t tb128 = (__uint128_t)T * (__uint128_t)b;
            if (tb128 > (__uint128_t)tbl.vl) continue;
            uint64_t tb = (uint64_t)tb128;
            std::vector<uint32_t> d1;
            std::vector<RecipeStep> e1;
            int c1 = 0;
            int rem_budget = best_cost - 1 - (int)cb - 1;
            if (rem_budget >= 1 && solve_small_residual(tbl, tb, rem_budget, d1, e1, c1)) {
                int tot = c1 + (int)cb + 1;
                if (tot < best_cost) {
                    best_cost = tot;
                    best_deps = std::move(d1);
                    best_deps.push_back(b_idx);
                    best_extra = std::move(e1);
                    best_extra.push_back(RecipeStep{tb, b, T, 3});
                }
            }
        }
    }

    // Probe 5: 60-bit Anchor-Product Shrink:
    // Find (X, Y) in sorted_val around sqrt(T) minimizing rem = |T - X*Y|,
    // keep top 20 smallest residuals and solve rem recursively!
    if (best_cost > 4 && tbl.sorted_val.size() >= 100) {
        struct CandGap { uint64_t rem; uint32_t x_idx, y_idx; uint64_t prod; int base_c; };
        std::vector<CandGap> top_gaps;
        top_gaps.reserve(64);
        const auto& sv = tbl.sorted_val;
        size_t ns = sv.size();

        uint64_t sqT = (uint64_t)std::sqrt((double)T);
        uint64_t x_lo = std::max<uint64_t>(2ULL, sqT / 2000ULL);
        uint64_t x_hi = std::min<uint64_t>(tbl.vl, sqT * 2000ULL + 16ULL);
        auto it_lo = std::lower_bound(sv.begin(), sv.end(), x_lo);
        auto it_hi = std::upper_bound(sv.begin(), sv.end(), x_hi);
        size_t i_lo = (size_t)(it_lo - sv.begin());
        size_t i_hi = (size_t)(it_hi - sv.begin());
        size_t span = (i_hi > i_lo) ? (i_hi - i_lo) : 0;
        size_t stride = (span > 6000) ? (span / 6000) : 1;

        for (size_t p = i_lo; p < i_hi; p += stride) {
            uint32_t x_idx = tbl.sorted_idx[p];
            uint64_t xv = tbl.nodes[x_idx].val;
            if (xv <= 1) continue;
            uint8_t cx = tbl.nodes[x_idx].cost;
            if (cx + 2 >= best_cost) continue;
            uint64_t q0 = T / xv;
            auto itq = std::lower_bound(sv.begin(), sv.end(), q0);
            size_t qpos = (size_t)(itq - sv.begin());
            size_t ql = (qpos >= 1) ? qpos - 1 : 0;
            size_t qh = std::min(ns, qpos + 2);
            for (size_t qp = ql; qp < qh; ++qp) {
                uint32_t y_idx = tbl.sorted_idx[qp];
                uint64_t yv = tbl.nodes[y_idx].val;
                if (yv <= 1) continue;
                uint8_t cy = tbl.nodes[y_idx].cost;
                if (cx + cy + 2 >= best_cost) continue;
                __uint128_t prod128 = (__uint128_t)xv * (__uint128_t)yv;
                if (prod128 > (__uint128_t)tbl.vl || prod128 == 0) continue;
                uint64_t prod = (uint64_t)prod128;
                uint64_t rem = (T >= prod) ? (T - prod) : (prod - T);
                if (rem == 0) {
                    int c = cx + cy + 1;
                    if (c < best_cost) {
                        best_cost = c;
                        best_deps = {x_idx, y_idx};
                        best_extra = {RecipeStep{xv, yv, T, 2}};
                    }
                    continue;
                }
                int32_t hrem = tbl.ht.find(rem);
                if (hrem >= 0) {
                    int c = cx + cy + tbl.nodes[hrem].cost + 2;
                    if (c < best_cost) {
                        best_cost = c;
                        best_deps = {x_idx, y_idx, (uint32_t)hrem};
                        if (T > prod) best_extra = {RecipeStep{xv, yv, prod, 2}, RecipeStep{prod, rem, T, 0}};
                        else best_extra = {RecipeStep{xv, yv, prod, 2}, RecipeStep{prod, rem, T, 1}};
                    }
                    continue;
                }
                if (top_gaps.size() < 8 || rem < top_gaps.back().rem) {
                    top_gaps.push_back(CandGap{rem, x_idx, y_idx, prod, (int)cx + (int)cy + 2});
                    std::sort(top_gaps.begin(), top_gaps.end(), [](const CandGap& a, const CandGap& b) {
                        return a.rem < b.rem;
                    });
                    if (top_gaps.size() > 8) top_gaps.pop_back();
                }
            }
        }

        for (const auto& cg : top_gaps) {
            int rem_budget = best_cost - 1 - cg.base_c;
            if (rem_budget <= 1) continue;
            std::vector<uint32_t> dr;
            std::vector<RecipeStep> er;
            int cr = 0;
            if (solve_small_residual(tbl, cg.rem, rem_budget, dr, er, cr)) {
                int tot = cg.base_c + cr;
                if (tot < best_cost) {
                    best_cost = tot;
                    best_deps = std::move(dr);
                    best_deps.push_back(cg.x_idx);
                    best_deps.push_back(cg.y_idx);
                    best_extra = std::move(er);
                    uint64_t xv = tbl.nodes[cg.x_idx].val;
                    uint64_t yv = tbl.nodes[cg.y_idx].val;
                    best_extra.push_back(RecipeStep{xv, yv, cg.prod, 2});
                    if (T > cg.prod) best_extra.push_back(RecipeStep{cg.prod, cg.rem, T, 0});
                    else best_extra.push_back(RecipeStep{cg.prod, cg.rem, T, 1});
                }
            }
        }
    }

    if (best_cost > max_steps_budget) return false;

    // Emit full topological dependency recipe (nodes first, then extra_steps)
    std::vector<uint8_t> vis(tbl.nodes.size(), 0);
    std::vector<MNode> dag_nodes;
    for (uint32_t dep : best_deps) {
        tbl.collect_node_dag(dep, vis, dag_nodes);
    }
    for (const auto& mn : dag_nodes) {
        out_recipe.push_back(RecipeStep{tbl.nodes[mn.left].val, tbl.nodes[mn.right].val, mn.val, mn.op});
    }
    for (const auto& es : best_extra) {
        out_recipe.push_back(es);
    }
    est_cost = (int)out_recipe.size();
    return true;
}

// ===========================================================================
// RB-SMitM C++17 Support: 64-bit Montgomery REDC, Trial Div, Deterministic MR,
// Capped Brent-Rho Batch-GCD, Canonical S1/S2 Builder & Smooth-Shift Sieve
// ===========================================================================
static inline int rb_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int c = 0;
    while ((x & 1ULL) == 0ULL) { x >>= 1; ++c; }
    return c;
#endif
}

static inline int rb_bitlen64(uint64_t x) {
    if (x == 0ULL) return 0;
#if defined(__GNUC__) || defined(__clang__)
    return 64 - __builtin_clzll(x);
#else
    int b = 0;
    while (x) { x >>= 1; ++b; }
    return b;
#endif
}

static inline uint64_t rb_gcd64(uint64_t a, uint64_t b) {
    if (!a) return b;
    if (!b) return a;
    int sh = rb_ctz64(a | b);
    a >>= rb_ctz64(a);
    do {
        b >>= rb_ctz64(b);
        if (a > b) { uint64_t t = a; a = b; b = t; }
        b -= a;
    } while (b != 0ULL);
    return a << sh;
}

struct RbMontCtx {
    uint64_t n;
    uint64_t neg_inv; // -n^{-1} mod 2^64
    uint64_t r1;      // 2^64 mod n
    uint64_t r2;      // 2^128 mod n

    static inline RbMontCtx create(uint64_t mod) {
        RbMontCtx c;
        c.n = mod;
        uint64_t inv = mod;
        for (int i = 0; i < 5; ++i) inv *= 2ULL - mod * inv;
        c.neg_inv = 0ULL - inv;
        c.r1 = (0ULL - mod) % mod;
        c.r2 = (uint64_t)(((__uint128_t)c.r1 * (__uint128_t)c.r1) % mod);
        return c;
    }

    inline uint64_t mul(uint64_t a, uint64_t b) const {
        __uint128_t t = (__uint128_t)a * b;
        uint64_t m = (uint64_t)t * neg_inv;
        __uint128_t u = t + (__uint128_t)m * n;
        uint64_t res = (uint64_t)(u >> 64);
        if (u < t) return res - n;
        return (res >= n) ? (res - n) : res;
    }

    inline uint64_t add(uint64_t a, uint64_t b) const {
        uint64_t s = a + b;
        if (s < a || s >= n) s -= n;
        return s;
    }

    inline uint64_t to_mont(uint64_t x) const {
        if (x >= n) x %= n;
        return mul(x, r2);
    }

    inline uint64_t pow_mont(uint64_t base_m, uint64_t exp) const {
        uint64_t res = r1;
        uint64_t b = base_m;
        while (exp > 0ULL) {
            if (exp & 1ULL) res = mul(res, b);
            b = mul(b, b);
            exp >>= 1;
        }
        return res;
    }
};

static bool rb_is_prime64(uint64_t n) {
    if (n < 2ULL) return false;
    static const uint16_t sp[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint16_t p : sp) {
        if (n == p) return true;
        if ((n % p) == 0ULL) return false;
    }
    if (n < 1681ULL) return true;
    RbMontCtx mc = RbMontCtx::create(n);
    uint64_t d = n - 1ULL;
    int s = rb_ctz64(d);
    d >>= s;
    uint64_t neg1 = n - mc.r1;
    static const uint64_t bases[7] = {
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL
    };
    for (uint64_t a : bases) {
        uint64_t a_red = a % n;
        if (a_red == 0ULL) continue;
        uint64_t x = mc.pow_mont(mc.to_mont(a_red), d);
        if (x == mc.r1 || x == neg1) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mc.mul(x, x);
            if (x == neg1) { composite = false; break; }
            if (x == mc.r1) return false;
        }
        if (composite) return false;
    }
    return true;
}

static uint64_t rb_brent_rho64(uint64_t n, int& budget) {
    if ((n & 1ULL) == 0ULL) return 2ULL;
    if ((n % 3ULL) == 0ULL) return 3ULL;
    RbMontCtx mc = RbMontCtx::create(n);
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ n;
    auto next_rng = [&]() -> uint64_t {
        rng += 0x9e3779b97f4a7c15ULL;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    for (int attempt = 0; attempt < 4 && budget > 0; ++attempt) {
        int att_bud = (attempt == 0 && budget >= 4096) ? ((budget * 3) / 4) : budget;
        if (att_bud <= 0) att_bud = budget;
        int att_start = att_bud;
        uint64_t c_val = (next_rng() % (n - 1ULL)) + 1ULL;
        uint64_t y = mc.to_mont((next_rng() % (n - 2ULL)) + 2ULL);
        uint64_t c_m = mc.to_mont(c_val);
        uint64_t g = 1ULL, q = mc.r1, r = 1ULL;
        uint64_t x = y, ys = y;
        while (g == 1ULL && att_bud > 0) {
            x = y;
            for (uint64_t i = 0; i < r; ++i) {
                y = mc.add(mc.mul(y, y), c_m);
            }
            uint64_t k = 0ULL;
            while (k < r && g == 1ULL && att_bud > 0) {
                ys = y;
                uint64_t lim = std::min<uint64_t>(128ULL, r - k);
                if ((int)lim > att_bud) lim = (uint64_t)att_bud;
                for (uint64_t i = 0; i < lim; ++i) {
                    y = mc.add(mc.mul(y, y), c_m);
                    uint64_t diff = (x > y) ? (x - y) : (y - x);
                    q = mc.mul(q, diff ? diff : mc.r1);
                }
                att_bud -= (int)lim;
                g = rb_gcd64(q, n);
                k += lim;
            }
            r <<= 1;
        }
        budget -= (att_start - att_bud);
        if (g == n) {
            do {
                ys = mc.add(mc.mul(ys, ys), c_m);
                uint64_t diff = (x > ys) ? (x - ys) : (ys - x);
                g = rb_gcd64(diff, n);
            } while (g == 1ULL);
        }
        if (g > 1ULL && g < n) return g;
    }
    return n;
}

static inline void rb_factor_bounded(
    uint64_t n,
    std::vector<std::pair<uint64_t, uint8_t>>& out_pe,
    int rho_steps_cap
) {
    out_pe.clear();
    if (n <= 1ULL) return;
    int c2 = rb_ctz64(n);
    if (c2 > 0) {
        out_pe.push_back({2ULL, (uint8_t)c2});
        n >>= c2;
    }
    static const uint16_t primes168[] = {
        3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,
        101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199,
        211,223,227,229,233,239,241,251,257,263,269,271,277,281,283,293,
        307,311,313,317,331,337,347,349,353,359,367,373,379,383,389,397,
        401,409,419,421,431,433,439,443,449,457,461,463,467,479,487,491,499,
        503,509,521,523,541,547,557,563,569,571,577,587,593,599,
        601,607,613,617,619,631,641,643,647,653,659,661,673,677,683,691,
        701,709,719,727,733,739,743,751,757,761,769,773,787,797,
        809,811,821,823,827,829,839,853,857,859,863,877,881,883,887,
        907,911,919,929,937,941,947,953,967,971,977,983,991,997
    };
    for (uint16_t p : primes168) {
        if ((uint64_t)p * (uint64_t)p > n) break;
        if ((n % p) == 0ULL) {
            uint8_t cnt = 0;
            do { n /= p; ++cnt; } while ((n % p) == 0ULL);
            out_pe.push_back({(uint64_t)p, cnt});
        }
    }
    if (n > 1ULL) {
        std::vector<uint64_t> stk = {n};
        std::vector<uint64_t> large_p;
        int rem_budget = rho_steps_cap;
        while (!stk.empty()) {
            uint64_t cur = stk.back();
            stk.pop_back();
            if (cur <= 1ULL) continue;
            if (cur < 1000000ULL || rb_is_prime64(cur)) {
                large_p.push_back(cur);
                continue;
            }
            if (rem_budget <= 0) {
                large_p.push_back(cur);
                continue;
            }
            uint64_t d = rb_brent_rho64(cur, rem_budget);
            if (d == cur || d <= 1ULL) {
                large_p.push_back(cur);
            } else {
                stk.push_back(d);
                stk.push_back(cur / d);
            }
        }
        std::sort(large_p.begin(), large_p.end());
        for (size_t i = 0; i < large_p.size();) {
            size_t j = i + 1;
            while (j < large_p.size() && large_p[j] == large_p[i]) ++j;
            out_pe.push_back({large_p[i], (uint8_t)(j - i)});
            i = j;
        }
    }
}

struct RbU32HT {
    uint32_t cap = 0;
    uint32_t mask = 0;
    std::vector<uint64_t> keys;
    std::vector<uint32_t> vals; // stored value + 1 (0 = empty)

    void init(uint32_t min_entries) {
        uint32_t c = 1024;
        uint64_t need = (uint64_t)std::max<uint32_t>(min_entries, 256) * 2ULL;
        while ((uint64_t)c < need && c < (1u << 28)) c <<= 1;
        cap = c;
        mask = c - 1u;
        keys.assign(c, 0ULL);
        vals.assign(c, 0u);
    }

    static inline uint32_t h32(uint64_t k) {
        k ^= k >> 30;
        k *= 0xbf58476d1ce4e5b9ULL;
        k ^= k >> 27;
        k *= 0x94d049bb133111ebULL;
        k ^= k >> 31;
        return (uint32_t)k;
    }

    inline bool find(uint64_t k, uint32_t& out_v) const {
        if (k == 0ULL || cap == 0u) return false;
        uint32_t h = h32(k) & mask;
        for (uint32_t p = 0; p < cap; ++p) {
            uint64_t cur = keys[h];
            if (cur == 0ULL) return false;
            if (cur == k) { out_v = vals[h] - 1u; return true; }
            h = (h + 1u) & mask;
        }
        return false;
    }

    inline bool insert_if_absent(uint64_t k, uint32_t v) {
        if (k == 0ULL || cap == 0u) return false;
        uint32_t h = h32(k) & mask;
        for (uint32_t p = 0; p < cap; ++p) {
            uint64_t cur = keys[h];
            if (cur == 0ULL) {
                keys[h] = k;
                vals[h] = v + 1u;
                return true;
            }
            if (cur == k) return false;
            h = (h + 1u) & mask;
        }
        return false;
    }
};

struct RbDirectHit {
    uint64_t d_val;
    uint64_t q_val;
    uint64_t s_val;
    uint16_t t_idx;
    uint8_t s_mode; // 0: t = d*q, 1: t = d*q - s, 2: t = d*q + s, 3: t = s - d*q
    uint8_t tot_cost;
};

struct RbS3Cand {
    uint64_t q_val;
    uint64_t d_val;
    uint64_t s_val;
    uint16_t t_idx;
    uint8_t s_mode;
    uint8_t back_cost;
};

struct RbBackRef {
    uint64_t d_val;
    uint64_t s_val;
    uint32_t next_ref; // 0xFFFFFFFFU = end
    uint16_t t_idx;
    uint8_t s_mode;
    uint8_t back_cost;
};

struct RbSmitmCtx {
    uint64_t vl = 0ULL;
    std::vector<uint64_t> b_vals; // cost 0 (seeds + basis, <= 64)
    std::vector<uint64_t> targets;
    std::vector<uint64_t> s1_vals;
    std::vector<uint32_t> s1_meta; // (op << 16) | (i << 8) | j
    std::vector<uint64_t> s2_vals;
    std::vector<uint32_t> s2_meta; // (s1_i << 9) | (b_j << 3) | op
    RbU32HT low_ht; // key -> (cost[2b] << 28) | idx

    // Stage 1 outputs
    std::vector<uint64_t> bcone_vals;   // back_cost <= 3
    std::vector<uint8_t> bcone_bcost;
    std::vector<uint32_t> bcone_head;   // index into back_refs
    std::vector<uint64_t> bcone4_vals;  // back_cost == 4 fallback
    std::vector<uint32_t> bcone4_head;
    std::vector<RbBackRef> back_refs;
    RbU32HT bcone_ht;
    RbU32HT bcone4_ht;

    std::vector<RbDirectHit> direct_hits;
    std::vector<RbS3Cand> s3_cands;

    static inline uint32_t pack_low(uint8_t c, uint32_t idx) {
        return ((uint32_t)(c & 3u) << 28) | (idx & 0x0FFFFFFFu);
    }

    inline void add_bcone_ref(
        uint64_t q, uint16_t t_idx, uint8_t back_cost, uint8_t s_mode, uint64_t d_val, uint64_t s_val
    ) {
        if (q == 0ULL || q > vl) return;
        if (back_cost <= 3u) {
            uint32_t idx = 0;
            if (!bcone_ht.find(q, idx)) {
                idx = (uint32_t)bcone_vals.size();
                if (!bcone_ht.insert_if_absent(q, idx)) return;
                bcone_vals.push_back(q);
                bcone_bcost.push_back(back_cost);
                bcone_head.push_back(0xFFFFFFFFu);
            } else if (back_cost < bcone_bcost[idx]) {
                bcone_bcost[idx] = back_cost;
            }
            uint32_t r_id = (uint32_t)back_refs.size();
            back_refs.push_back(RbBackRef{d_val, s_val, bcone_head[idx], t_idx, s_mode, back_cost});
            bcone_head[idx] = r_id;
        } else if (back_cost == 4u) {
            uint32_t idx = 0;
            if (!bcone4_ht.find(q, idx)) {
                idx = (uint32_t)bcone4_vals.size();
                if (!bcone4_ht.insert_if_absent(q, idx)) return;
                bcone4_vals.push_back(q);
                bcone4_head.push_back(0xFFFFFFFFu);
            }
            uint32_t r_id = (uint32_t)back_refs.size();
            back_refs.push_back(RbBackRef{d_val, s_val, bcone4_head[idx], t_idx, s_mode, back_cost});
            bcone4_head[idx] = r_id;
        }
    }

    void init_tables(
        const uint64_t* b_ptr, int n_b,
        const uint64_t* t_ptr, int n_t,
        uint64_t value_limit,
        uint32_t max_s2
    ) {
        vl = value_limit;
        b_vals.assign(b_ptr, b_ptr + n_b);
        targets.assign(t_ptr, t_ptr + n_t);

        uint32_t max_s2_eff = std::min<uint32_t>(max_s2, 327680u);
        low_ht.init(n_b + 4096u + max_s2_eff + 4096u);
        for (int i = 0; i < n_b; ++i) {
            low_ht.insert_if_absent(b_vals[i], pack_low(0, (uint32_t)i));
        }

        // Build S_1 = B o B (strict cost 1)
        for (int i = 0; i < n_b; ++i) {
            uint64_t a = b_vals[i];
            for (int j = i; j < n_b; ++j) {
                uint64_t b = b_vals[j];
                uint64_t cands[6] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
                uint8_t ops[6] = {0, 1, 2, 3, 4, 5}; // +, a-b, b-a, *, a/b, b/a
                __uint128_t s128 = (__uint128_t)a + b;
                if (s128 > 0 && s128 <= vl) cands[0] = (uint64_t)s128;
                if (a > b) cands[1] = (a - b <= vl) ? (a - b) : 0ULL;
                else if (b > a) cands[2] = (b - a <= vl) ? (b - a) : 0ULL;
                if (a > 1ULL && b > 1ULL) {
                    __uint128_t p128 = (__uint128_t)a * b;
                    if (p128 <= vl) cands[3] = (uint64_t)p128;
                }
                if (b > 1ULL && (a % b) == 0ULL) cands[4] = a / b;
                if (a > 1ULL && b != a && (b % a) == 0ULL) cands[5] = b / a;
                for (int k = 0; k < 6; ++k) {
                    uint64_t rv = cands[k];
                    if (rv > 0ULL && rv <= vl && s1_vals.size() < 8190u) {
                        uint32_t idx = (uint32_t)s1_vals.size();
                        if (low_ht.insert_if_absent(rv, pack_low(1, idx))) {
                            s1_vals.push_back(rv);
                            s1_meta.push_back(((uint32_t)ops[k] << 16) | ((uint32_t)i << 8) | (uint32_t)j);
                        }
                    }
                }
            }
        }

        // Build S_2 = S_1 o B (strict cost 2), stratified evenly across bit lengths
        std::vector<uint64_t> tmp_v;
        std::vector<uint32_t> tmp_m;
        tmp_v.reserve(s1_vals.size() * (size_t)n_b * 3u);
        tmp_m.reserve(s1_vals.size() * (size_t)n_b * 3u);
        RbU32HT dedup_s2;
        dedup_s2.init((uint32_t)std::min<size_t>(max_s2_eff * 3u, 1100000u));
        uint32_t band_cnt[65] = {0};
        uint32_t band_cap = std::max<uint32_t>(4096u, max_s2_eff / 14u);
        uint64_t s2_sqrt_hi = vl;
        if (vl >= (1ULL << 46)) {
            uint64_t sr = rb_isqrt_u64(vl);
            __uint128_t sh128 = (__uint128_t)sr * 2ULL + (1ULL << 28);
            s2_sqrt_hi = (sh128 < (__uint128_t)vl) ? (uint64_t)sh128 : vl;
        }
        uint32_t s2_hi_cap = (vl >= (1ULL << 46)) ? ((max_s2_eff * 35u) / 100u) : max_s2_eff;
        uint32_t s2_hi_cnt = 0u;
        uint32_t band_cap_lo = std::max<uint32_t>(4096u, max_s2_eff / 10u);
        uint32_t pri_mid_cnt[65] = {0};
        uint32_t pri_mid_cap = (vl >= (1ULL << 46)) ? 3600u : 0u;
        std::vector<uint64_t> pri_mid_v, pri_lo_v, pri_hi_v, overflow_v;
        std::vector<uint32_t> pri_mid_m, pri_lo_m, pri_hi_m, overflow_m;
        pri_mid_v.reserve(65536u);
        pri_mid_m.reserve(65536u);

        for (size_t si = 0; si < s1_vals.size(); ++si) {
            uint64_t a = s1_vals[si];
            for (int bi = 0; bi < n_b; ++bi) {
                uint64_t b = b_vals[bi];
                uint64_t cands[6] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
                __uint128_t s128 = (__uint128_t)a + b;
                if (s128 > 0 && s128 <= vl) cands[0] = (uint64_t)s128;
                if (a > b) cands[1] = (a - b <= vl) ? (a - b) : 0ULL;
                else if (b > a) cands[2] = (b - a <= vl) ? (b - a) : 0ULL;
                if (a > 1ULL && b > 1ULL) {
                    __uint128_t p128 = (__uint128_t)a * b;
                    if (p128 <= vl) cands[3] = (uint64_t)p128;
                }
                if (b > 1ULL && (a % b) == 0ULL) cands[4] = a / b;
                if (a > 1ULL && b != a && (b % a) == 0ULL) cands[5] = b / a;
                for (int k = 0; k < 6; ++k) {
                    uint64_t rv = cands[k];
                    if (rv == 0ULL || rv > vl) continue;
                    uint32_t dummy = 0;
                    if (low_ht.find(rv, dummy)) continue;
                    if (!dedup_s2.insert_if_absent(rv, 1u)) continue;
                    uint32_t meta = ((uint32_t)si << 9) | ((uint32_t)bi << 3) | (uint32_t)k;
                    int bl = rb_bitlen64(rv);
                    bool is_hi_s2 = (s2_sqrt_hi < vl && rv > s2_sqrt_hi);
                    if (!is_hi_s2 && bl >= 14 && bl <= 64 && pri_mid_cnt[bl] < pri_mid_cap && pri_mid_v.size() < 65536u) {
                        pri_mid_v.push_back(rv);
                        pri_mid_m.push_back(meta);
                        ++pri_mid_cnt[bl];
                        ++band_cnt[bl];
                    } else if (!is_hi_s2 && (bl < 14 || band_cnt[bl] < band_cap_lo)) {
                        if (tmp_v.size() + pri_mid_v.size() + pri_lo_v.size() < max_s2_eff) {
                            if (bl < 14) {
                                pri_lo_v.push_back(rv);
                                pri_lo_m.push_back(meta);
                            } else {
                                tmp_v.push_back(rv);
                                tmp_m.push_back(meta);
                            }
                            if (bl >= 0 && bl <= 64) ++band_cnt[bl];
                        }
                    } else if (is_hi_s2 && s2_hi_cnt < s2_hi_cap && band_cnt[bl] < band_cap) {
                        pri_hi_v.push_back(rv);
                        pri_hi_m.push_back(meta);
                        if (bl >= 0 && bl <= 64) ++band_cnt[bl];
                        ++s2_hi_cnt;
                    } else if (overflow_v.size() < max_s2_eff) {
                        overflow_v.push_back(rv);
                        overflow_m.push_back(meta);
                    }
                }
            }
        }
        std::vector<uint64_t> merged_v;
        std::vector<uint32_t> merged_m;
        merged_v.reserve(max_s2_eff);
        merged_m.reserve(max_s2_eff);
        auto _append_part = [&](const std::vector<uint64_t>& pv, const std::vector<uint32_t>& pm) {
            for (size_t k = 0; k < pv.size() && merged_v.size() < max_s2_eff; ++k) {
                merged_v.push_back(pv[k]);
                merged_m.push_back(pm[k]);
            }
        };
        _append_part(pri_mid_v, pri_mid_m);
        _append_part(tmp_v, tmp_m);
        _append_part(pri_lo_v, pri_lo_m);
        _append_part(pri_hi_v, pri_hi_m);
        _append_part(overflow_v, overflow_m);
        s2_vals.swap(merged_v);
        s2_meta.swap(merged_m);
        for (size_t i = 0; i < s2_vals.size(); ++i) {
            low_ht.insert_if_absent(s2_vals[i], pack_low(2, (uint32_t)i));
        }
    }

    void run_stage1_sieve(int n_threads, int max_shift_s1, int max_ms_rho) {
        size_t nt = targets.size();
        size_t nb = b_vals.size();
        size_t ns1 = s1_vals.size();

        bcone_ht.init(1u << 21); // up to ~1M host-side mult/S1 B_cone nodes
        bcone4_ht.init(1u << 19);

        // Step A: Direct algebraic templates into B_cone (zero rho needed)
        // 1) Targets themselves (back_cost=0), t +- b (back_cost=1), t +- s1 (back_cost=2)
        // 2) Exact quotients (t +- b) / d and (t +- s1) / d for d in B (fast exact mod)
        for (size_t ti = 0; ti < nt; ++ti) {
            uint64_t t = targets[ti];
            uint32_t dummy = 0;
            if (low_ht.find(t, dummy)) {
                direct_hits.push_back(RbDirectHit{1ULL, t, 0ULL, (uint16_t)ti, 0, (uint8_t)(dummy >> 28)});
            }
            add_bcone_ref(t, (uint16_t)ti, 0, 0, 1ULL, 0ULL);
            for (size_t bi = 0; bi < nb; ++bi) {
                uint64_t b = b_vals[bi];
                if (t + b <= vl) {
                    uint64_t nv = t + b;
                    add_bcone_ref(nv, (uint16_t)ti, 1, 1, 1ULL, b);
                    if (b > 1ULL && (nv % b) == 0ULL && nv / b >= 2ULL) {
                        add_bcone_ref(nv / b, (uint16_t)ti, 2, 1, b, b);
                    }
                }
                if (t > b) {
                    uint64_t nv = t - b;
                    add_bcone_ref(nv, (uint16_t)ti, 1, 2, 1ULL, b);
                } else if (b > t) {
                    uint64_t nv = b - t;
                    add_bcone_ref(nv, (uint16_t)ti, 1, 3, 1ULL, b);
                }
                if (b > 1ULL && (t % b) == 0ULL && t / b >= 2ULL) {
                    add_bcone_ref(t / b, (uint16_t)ti, 1, 0, b, 0ULL);
                }
            }
            // Exact divisions (t +- b) / d for d in B (cost 2) and (t +- s1) / d for d in B (cost 3)
            for (size_t di = 0; di < nb; ++di) {
                uint64_t d = b_vals[di];
                if (d <= 1ULL) continue;
                for (size_t si = 0; si < nb; ++si) {
                    uint64_t s = b_vals[si];
                    if (t + s <= vl && ((t + s) % d) == 0ULL) {
                        uint64_t q = (t + s) / d;
                        if (q >= 2ULL) add_bcone_ref(q, (uint16_t)ti, 2, 1, d, s);
                    }
                    if (t > s && ((t - s) % d) == 0ULL) {
                        uint64_t q = (t - s) / d;
                        if (q >= 2ULL) add_bcone_ref(q, (uint16_t)ti, 2, 2, d, s);
                    } else if (s > t && ((s - t) % d) == 0ULL) {
                        uint64_t q = (s - t) / d;
                        if (q >= 2ULL) add_bcone_ref(q, (uint16_t)ti, 2, 3, d, s);
                    }
                }
            }
            // t +- s1 (back_cost=2) and exact (t +- s1) / d for d in B (back_cost=3)
            for (size_t si = 0; si < ns1; ++si) {
                uint64_t s = s1_vals[si];
                if (t + s <= vl) {
                    uint64_t nv = t + s;
                    add_bcone_ref(nv, (uint16_t)ti, 2, 1, 1ULL, s);
                    for (size_t di = 0; di < nb; ++di) {
                        uint64_t d = b_vals[di];
                        if (d > 1ULL && (nv % d) == 0ULL && nv / d >= 2ULL) {
                            add_bcone_ref(nv / d, (uint16_t)ti, 3, 1, d, s);
                        }
                    }
                }
                if (t > s) {
                    uint64_t nv = t - s;
                    add_bcone_ref(nv, (uint16_t)ti, 2, 2, 1ULL, s);
                    for (size_t di = 0; di < nb; ++di) {
                        uint64_t d = b_vals[di];
                        if (d > 1ULL && (nv % d) == 0ULL && nv / d >= 2ULL) {
                            add_bcone_ref(nv / d, (uint16_t)ti, 3, 2, d, s);
                        }
                    }
                } else if (s > t) {
                    uint64_t nv = s - t;
                    add_bcone_ref(nv, (uint16_t)ti, 2, 3, 1ULL, s);
                    for (size_t di = 0; di < nb; ++di) {
                        uint64_t d = b_vals[di];
                        if (d > 1ULL && (nv % d) == 0ULL && nv / d >= 2ULL) {
                            add_bcone_ref(nv / d, (uint16_t)ti, 3, 3, d, s);
                        }
                    }
                }
            }
        }

        // Step B: Smooth-Shift Jobs via C++17 Montgomery-REDC Brent Rho
        struct ShiftJob {
            uint64_t num;
            uint64_t s_val;
            uint16_t t_idx;
            uint8_t s_mode;
            uint8_t sc; // 0 for s=0 or s in B, 1 for s in S_1
        };
        // Select at most 80 cheapest S_1 shifts; run all {0} U B shifts BEFORE any S_1 shifts under <=2.0s deadline
        int eff_max_s1 = std::min(max_shift_s1, 80);
        std::vector<ShiftJob> jobs;
        jobs.reserve(nt * (1u + nb * 2u + (size_t)std::max(0, eff_max_s1) * 2u));

        std::vector<size_t> s1_picks;
        if (ns1 > 0 && eff_max_s1 > 0) {
            std::vector<size_t> by_small(ns1);
            for (size_t i = 0; i < ns1; ++i) by_small[i] = i;
            std::sort(by_small.begin(), by_small.end(), [&](size_t a, size_t b) {
                return s1_vals[a] < s1_vals[b];
            });
            size_t take_s1 = (size_t)std::min<int>(eff_max_s1, (int)ns1);
            s1_picks.assign(by_small.begin(), by_small.begin() + take_s1);
        }

        // Phase 1 jobs: ALL sc == 0 (s in {0} U B) across every target
        for (size_t ti = 0; ti < nt; ++ti) {
            uint64_t t = targets[ti];
            jobs.push_back(ShiftJob{t, 0ULL, (uint16_t)ti, 0, 0});
            for (size_t bi = 0; bi < nb; ++bi) {
                uint64_t b = b_vals[bi];
                if (t + b <= vl) jobs.push_back(ShiftJob{t + b, b, (uint16_t)ti, 1, 0});
                if (t > b) jobs.push_back(ShiftJob{t - b, b, (uint16_t)ti, 2, 0});
                else if (b > t) jobs.push_back(ShiftJob{b - t, b, (uint16_t)ti, 3, 0});
            }
        }
        // Phase 2 jobs: top <= 80 cheapest S_1 shifts (GPU DivMod handles general low_ht shifts)
        for (size_t ti = 0; ti < nt; ++ti) {
            uint64_t t = targets[ti];
            for (size_t idx_p : s1_picks) {
                uint64_t s = s1_vals[idx_p];
                if (t + s <= vl) jobs.push_back(ShiftJob{t + s, s, (uint16_t)ti, 1, 1});
                if (t > s) jobs.push_back(ShiftJob{t - s, s, (uint16_t)ti, 2, 1});
                else if (s > t) jobs.push_back(ShiftJob{s - t, s, (uint16_t)ti, 3, 1});
            }
        }

        uint64_t max_low_val = 0ULL;
        for (uint64_t v : b_vals) if (v > max_low_val) max_low_val = v;
        for (uint64_t v : s1_vals) if (v > max_low_val) max_low_val = v;
        for (uint64_t v : s2_vals) if (v > max_low_val) max_low_val = v;
        uint64_t sqrt_lo = 2ULL;
        uint64_t sqrt_hi = vl;
        if (vl >= (1ULL << 46)) {
            uint64_t sr = rb_isqrt_u64(vl);
            sqrt_lo = std::max<uint64_t>(2ULL, sr / 8ULL);
            __uint128_t sh128 = (__uint128_t)sr * 2ULL + (1ULL << 28);
            sqrt_hi = (sh128 < (__uint128_t)vl) ? (uint64_t)sh128 : vl;
        }
        uint64_t div_hi = std::max<uint64_t>(max_low_val, sqrt_hi);

        struct LocalFindings {
            std::vector<RbDirectHit> direct;
            std::vector<RbS3Cand> s3_c;
            std::vector<RbS3Cand> bcone_c; // reusing RbS3Cand struct: back_cost <= 4
        };
        int eff_t = std::max(1, std::min<int>(n_threads, (int)jobs.size()));
#if !SANTA_HAS_STD_THREAD
        eff_t = 1;
#endif
        std::vector<LocalFindings> t_out((size_t)eff_t);
        std::atomic<size_t> next_job(0);
        auto t_start = std::chrono::steady_clock::now();
        long long hard_ms = (max_ms_rho > 0) ? (long long)std::min(max_ms_rho, 2000) : 2000LL;
        long long s1_ms = (max_ms_rho > 0) ? (long long)std::min(max_ms_rho, 1200) : 1200LL;

        auto worker_fn = [&](int tid) {
            LocalFindings& lf = t_out[(size_t)tid];
            std::vector<std::pair<uint64_t, uint8_t>> pe;
            std::vector<uint64_t> divs;
            divs.reserve(512);
            while (true) {
                size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                if (ji >= jobs.size()) break;
                const ShiftJob& jb = jobs[ji];
                if ((ji & 31u) == 0u) {
                    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t_start
                    ).count();
                    if (elapsed >= hard_ms || (jb.sc > 0 && elapsed >= s1_ms)) break;
                }
                uint64_t num = jb.num;
                if (num <= 3ULL) continue;
                int rho_cap = (jb.sc == 0) ? 16384 : 4096;
                rb_factor_bounded(num, pe, rho_cap);

                // Build divisors cleanly, keeping small factors and pruning strictly above vl
                divs.clear();
                divs.push_back(1ULL);
                for (const auto& kv : pe) {
                    uint64_t p = kv.first;
                    uint8_t ex = kv.second;
                    size_t cur_sz = divs.size();
                    for (size_t d_i = 0; d_i < cur_sz; ++d_i) {
                        uint64_t cur = divs[d_i];
                        for (uint8_t e = 1; e <= ex; ++e) {
                            __uint128_t nxt = (__uint128_t)cur * p;
                            if (nxt > div_hi && (num / (uint64_t)nxt) > div_hi) break;
                            if (nxt >= num) break;
                            cur = (uint64_t)nxt;
                            divs.push_back(cur);
                            if (divs.size() >= 1024u) break;
                        }
                        if (divs.size() >= 1024u) break;
                    }
                    if (divs.size() >= 1024u) break;
                }

                uint8_t add_s = (jb.s_mode > 0) ? 1u : 0u;
                for (size_t di = 1; di < divs.size(); ++di) {
                    uint64_t d = divs[di];
                    uint64_t q = num / d;
                    if (q < 2ULL || d < 2ULL) continue;
                    // Test d in low_ht -> cofactor q
                    uint32_t lm_d = 0;
                    if (low_ht.find(d, lm_d)) {
                        uint8_t dc = (uint8_t)(lm_d >> 28);
                        uint8_t b_cost = (uint8_t)(jb.sc + dc + 1u + add_s);
                        if (b_cost <= 4u) {
                            uint32_t lm_q = 0;
                            if (low_ht.find(q, lm_q)) {
                                uint8_t qc = (uint8_t)(lm_q >> 28);
                                if ((uint8_t)(qc + b_cost) <= 8u) {
                                    lf.direct.push_back(RbDirectHit{d, q, jb.s_val, jb.t_idx, jb.s_mode, (uint8_t)(qc + b_cost)});
                                }
                            } else {
                                lf.s3_c.push_back(RbS3Cand{q, d, jb.s_val, jb.t_idx, jb.s_mode, b_cost});
                                if (b_cost <= 4u) {
                                    lf.bcone_c.push_back(RbS3Cand{q, d, jb.s_val, jb.t_idx, jb.s_mode, b_cost});
                                }
                            }
                        }
                    }
                    // Symmetric check: q in low_ht -> cofactor d
                    uint32_t lm_q2 = 0;
                    bool d_in_low = low_ht.find(d, lm_d);
                    if (low_ht.find(q, lm_q2)) {
                        uint8_t dc2 = (uint8_t)(lm_q2 >> 28);
                        uint8_t b_cost2 = (uint8_t)(jb.sc + dc2 + 1u + add_s);
                        if (b_cost2 <= 4u) {
                            if (!d_in_low) {
                                lf.s3_c.push_back(RbS3Cand{d, q, jb.s_val, jb.t_idx, jb.s_mode, b_cost2});
                                if (b_cost2 <= 4u) {
                                    lf.bcone_c.push_back(RbS3Cand{d, q, jb.s_val, jb.t_idx, jb.s_mode, b_cost2});
                                }
                            } else {
                                uint8_t tot_sym = (uint8_t)(b_cost2 + (uint8_t)(lm_d >> 28));
                                if (tot_sym <= 8u) {
                                    lf.direct.push_back(RbDirectHit{d, q, jb.s_val, jb.t_idx, jb.s_mode, tot_sym});
                                }
                            }
                        }
                    } else if (!d_in_low && vl >= (1ULL << 46) && d >= sqrt_lo && d <= sqrt_hi && q >= sqrt_lo && q <= sqrt_hi && jb.sc <= 1) {
                        uint8_t b_cost3 = (uint8_t)(jb.sc + 3u + 1u + add_s);
                        if (b_cost3 <= 5u && lf.s3_c.size() < 60000u) {
                            lf.s3_c.push_back(RbS3Cand{q, d, jb.s_val, jb.t_idx, jb.s_mode, b_cost3});
                        }
                    }
                }
            }
        };

#if SANTA_HAS_STD_THREAD
        if (eff_t > 1) {
            std::vector<std::thread> ths;
            for (int t = 0; t < eff_t; ++t) ths.emplace_back(worker_fn, t);
            for (auto& th : ths) th.join();
        } else {
            worker_fn(0);
        }
#else
        worker_fn(0);
#endif

        // Merge thread-local findings cleanly
        RbU32HT seen_s3;
        seen_s3.init(1u << 19);
        for (const auto& lf : t_out) {
            direct_hits.insert(direct_hits.end(), lf.direct.begin(), lf.direct.end());
            for (const auto& scnd : lf.bcone_c) {
                add_bcone_ref(scnd.q_val, scnd.t_idx, scnd.back_cost, scnd.s_mode, scnd.d_val, scnd.s_val);
            }
            for (const auto& scnd : lf.s3_c) {
                if (s3_cands.size() < 400000u) {
                    uint64_t sig = scnd.q_val ^ ((uint64_t)(scnd.t_idx + 1u) * 0x9e3779b97f4a7c15ULL);
                    if (seen_s3.insert_if_absent(sig, 1u)) {
                        s3_cands.push_back(scnd);
                    }
                }
            }
        }
    }
};

} // namespace

extern "C" {

void* mitm2_create(const uint64_t* base, int n_base, uint64_t vl, uint32_t max_nodes) {
    MitmTable* tbl = new MitmTable();
    tbl->build(base, n_base, vl, max_nodes);
    return (void*)tbl;
}

void mitm2_free(void* handle) {
    delete (MitmTable*)handle;
}

uint32_t mitm2_size(void* handle) {
    if (!handle) return 0;
    return (uint32_t)((MitmTable*)handle)->nodes.size();
}

int mitm2_solve_one(
    void* handle,
    uint64_t target,
    int max_steps,
    int allow_anchor,
    uint8_t* out_ops,
    uint64_t* out_a,
    uint64_t* out_b,
    uint64_t* out_res,
    int max_out
) {
    if (!handle) return -1;
    const MitmTable* tbl = (const MitmTable*)handle;
    std::vector<RecipeStep> rec;
    int est = 0;
    // Temporarily run Probes 1..4 always, and Probe 5 only if allow_anchor != 0!
    if (allow_anchor) {
        if (!solve_target_mitm(*tbl, target, max_steps, rec, est)) return -1;
    } else {
        std::vector<uint32_t> deps;
        std::vector<RecipeStep> extra;
        int best_c = max_steps + 1;
        std::vector<uint32_t> best_deps;
        std::vector<RecipeStep> best_extra;
        int c0 = 0;
        if (solve_small_residual(*tbl, target, max_steps, deps, extra, c0)) {
            best_c = c0; best_deps = std::move(deps); best_extra = std::move(extra);
        }
        if (best_c > 4 && target <= (1ULL << 42)) {
            auto t_q0 = std::chrono::steady_clock::now();
            uint32_t b_lim = std::min<uint32_t>(tbl->end_s1, 12u);
            for (uint32_t b_idx = 0; b_idx < b_lim; ++b_idx) {
                if (b_idx > 0u) {
                    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t_q0
                    ).count();
                    if (elapsed_ms >= 12) break;
                }
                uint64_t b = tbl->nodes[b_idx].val;
                if (b <= 1) continue;
                uint8_t cb = tbl->nodes[b_idx].cost;
                if (cb + 3 >= best_c) continue;
                __uint128_t tb128 = (__uint128_t)target * (__uint128_t)b;
                if (tb128 > (__uint128_t)tbl->vl) continue;
                uint64_t tb = (uint64_t)tb128;
                std::vector<uint32_t> d1; std::vector<RecipeStep> e1; int c1 = 0;
                int rb = best_c - 1 - (int)cb - 1;
                if (rb >= 1 && solve_small_residual(*tbl, tb, rb, d1, e1, c1)) {
                    int tot = c1 + (int)cb + 1;
                    if (tot < best_c) {
                        best_c = tot;
                        best_deps = std::move(d1); best_deps.push_back(b_idx);
                        best_extra = std::move(e1); best_extra.push_back(RecipeStep{tb, b, target, 3});
                    }
                }
            }
        }
        if (best_c > max_steps) return -1;
        std::vector<uint8_t> vis(tbl->nodes.size(), 0);
        std::vector<MNode> dag_nodes;
        for (uint32_t dep : best_deps) tbl->collect_node_dag(dep, vis, dag_nodes);
        for (const auto& mn : dag_nodes) rec.push_back(RecipeStep{tbl->nodes[mn.left].val, tbl->nodes[mn.right].val, mn.val, mn.op});
        for (const auto& es : best_extra) rec.push_back(es);
    }
    int m = (int)rec.size();
    if (m > max_out) return -1;
    for (int i = 0; i < m; ++i) {
        out_ops[i] = rec[i].op;
        out_a[i] = rec[i].a;
        out_b[i] = rec[i].b;
        out_res[i] = rec[i].res;
    }
    return m;
}

void* rb_smitm_create(
    const uint64_t* b_vals, int n_b,
    const uint64_t* targets, int n_t,
    uint64_t vl,
    uint32_t max_s2,
    int n_threads,
    int max_shift_s1,
    int max_ms_rho
) {
    RbSmitmCtx* ctx = new RbSmitmCtx();
    ctx->init_tables(b_vals, n_b, targets, n_t, vl, max_s2);
    ctx->run_stage1_sieve(n_threads, max_shift_s1, max_ms_rho);
    return (void*)ctx;
}

void rb_smitm_free(void* handle) {
    delete (RbSmitmCtx*)handle;
}

void rb_smitm_counts(
    void* handle,
    uint32_t* out_counts // [n_s1, n_s2, n_bcone, n_bcone4, n_direct, n_s3_cands]
) {
    if (!handle || !out_counts) return;
    const RbSmitmCtx* ctx = (const RbSmitmCtx*)handle;
    out_counts[0] = (uint32_t)ctx->s1_vals.size();
    out_counts[1] = (uint32_t)ctx->s2_vals.size();
    out_counts[2] = (uint32_t)ctx->bcone_vals.size();
    out_counts[3] = (uint32_t)ctx->bcone4_vals.size();
    out_counts[4] = (uint32_t)ctx->direct_hits.size();
    out_counts[5] = (uint32_t)ctx->s3_cands.size();
}

void rb_smitm_copy_tables(
    void* handle,
    uint64_t* out_s1_vals,
    uint32_t* out_s1_meta,
    uint64_t* out_s2_vals,
    uint32_t* out_s2_meta,
    uint64_t* out_bcone_vals,
    uint8_t* out_bcone_bcost,
    uint64_t* out_bcone4_vals
) {
    if (!handle) return;
    const RbSmitmCtx* ctx = (const RbSmitmCtx*)handle;
    if (out_s1_vals && !ctx->s1_vals.empty())
        std::memcpy(out_s1_vals, ctx->s1_vals.data(), ctx->s1_vals.size() * sizeof(uint64_t));
    if (out_s1_meta && !ctx->s1_meta.empty())
        std::memcpy(out_s1_meta, ctx->s1_meta.data(), ctx->s1_meta.size() * sizeof(uint32_t));
    if (out_s2_vals && !ctx->s2_vals.empty())
        std::memcpy(out_s2_vals, ctx->s2_vals.data(), ctx->s2_vals.size() * sizeof(uint64_t));
    if (out_s2_meta && !ctx->s2_meta.empty())
        std::memcpy(out_s2_meta, ctx->s2_meta.data(), ctx->s2_meta.size() * sizeof(uint32_t));
    if (out_bcone_vals && !ctx->bcone_vals.empty())
        std::memcpy(out_bcone_vals, ctx->bcone_vals.data(), ctx->bcone_vals.size() * sizeof(uint64_t));
    if (out_bcone_bcost && !ctx->bcone_bcost.empty())
        std::memcpy(out_bcone_bcost, ctx->bcone_bcost.data(), ctx->bcone_bcost.size() * sizeof(uint8_t));
    if (out_bcone4_vals && !ctx->bcone4_vals.empty())
        std::memcpy(out_bcone4_vals, ctx->bcone4_vals.data(), ctx->bcone4_vals.size() * sizeof(uint64_t));
}

void rb_smitm_copy_direct_and_s3_cands(
    void* handle,
    uint64_t* dm_d, uint64_t* dm_q, uint64_t* dm_s, uint16_t* dm_ti, uint8_t* dm_mode, uint8_t* dm_cost,
    uint64_t* s3_q, uint64_t* s3_d, uint64_t* s3_s, uint16_t* s3_ti, uint8_t* s3_mode, uint8_t* s3_bcost
) {
    if (!handle) return;
    const RbSmitmCtx* ctx = (const RbSmitmCtx*)handle;
    for (size_t i = 0; i < ctx->direct_hits.size(); ++i) {
        const auto& h = ctx->direct_hits[i];
        dm_d[i] = h.d_val; dm_q[i] = h.q_val; dm_s[i] = h.s_val;
        dm_ti[i] = h.t_idx; dm_mode[i] = h.s_mode; dm_cost[i] = h.tot_cost;
    }
    for (size_t i = 0; i < ctx->s3_cands.size(); ++i) {
        const auto& c = ctx->s3_cands[i];
        s3_q[i] = c.q_val; s3_d[i] = c.d_val; s3_s[i] = c.s_val;
        s3_ti[i] = c.t_idx; s3_mode[i] = c.s_mode; s3_bcost[i] = c.back_cost;
    }
}

int rb_smitm_fanout_q(
    void* handle,
    uint64_t q_val,
    int max_out,
    uint16_t* out_ti,
    uint8_t* out_smode,
    uint8_t* out_bcost,
    uint64_t* out_d,
    uint64_t* out_s
) {
    if (!handle || q_val == 0ULL || max_out <= 0) return 0;
    const RbSmitmCtx* ctx = (const RbSmitmCtx*)handle;
    int written = 0;
    auto emit = [&](uint16_t ti, uint8_t sm, uint8_t bc, uint64_t d, uint64_t s) {
        if (written >= max_out) return;
        out_ti[written] = ti;
        out_smode[written] = sm;
        out_bcost[written] = bc;
        out_d[written] = d;
        out_s[written] = s;
        ++written;
    };
    uint32_t idx = 0;
    if (ctx->bcone_ht.find(q_val, idx)) {
        uint32_t rid = ctx->bcone_head[idx];
        while (rid != 0xFFFFFFFFu && written < max_out) {
            const auto& r = ctx->back_refs[rid];
            emit(r.t_idx, r.s_mode, r.back_cost, r.d_val, r.s_val);
            rid = r.next_ref;
        }
    }
    if (ctx->bcone4_ht.find(q_val, idx)) {
        uint32_t rid = ctx->bcone4_head[idx];
        while (rid != 0xFFFFFFFFu && written < max_out) {
            const auto& r = ctx->back_refs[rid];
            emit(r.t_idx, r.s_mode, r.back_cost, r.d_val, r.s_val);
            rid = r.next_ref;
        }
    }
    // Check GPU-generated additive shifts t_i +- s across B / S_1 / S_2 via O(n_t) low_ht probes
    for (size_t ti = 0; ti < ctx->targets.size() && written < max_out; ++ti) {
        uint64_t t = ctx->targets[ti];
        if (q_val == t) {
            emit((uint16_t)ti, 0, 0, 1ULL, 0ULL);
            continue;
        }
        uint64_t diff = (t > q_val) ? (t - q_val) : (q_val - t);
        uint32_t lm = 0;
        if (ctx->low_ht.find(diff, lm)) {
            uint8_t sc = (uint8_t)(lm >> 28);
            uint8_t sm = (t > q_val) ? 2u : 1u; // t = q + diff (2) or t = q - diff (1)
            emit((uint16_t)ti, sm, (uint8_t)(sc + 1u), 1ULL, diff);
        }
    }
    return written;
}

int rb_factor_u64(
    uint64_t n,
    int rho_steps_cap,
    uint64_t* out_primes,
    uint8_t* out_exps,
    uint8_t* out_complete,
    int max_out
) {
    if (out_complete) *out_complete = 1;
    if (n <= 1ULL || max_out <= 0) return 0;
    std::vector<std::pair<uint64_t, uint8_t>> pe;
    rb_factor_bounded(n, pe, std::max(256, rho_steps_cap));
    std::sort(pe.begin(), pe.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    uint8_t complete = 1u;
    int k = 0;
    for (const auto& item : pe) {
        if (k < max_out) {
            out_primes[k] = item.first;
            out_exps[k] = item.second;
            ++k;
        } else {
            complete = 0u;
        }
        if (item.first >= 1000000ULL && !rb_is_prime64(item.first)) {
            complete = 0u;
        }
    }
    if (out_complete) *out_complete = complete;
    return k;
}

} // extern "C"
'''

_MITM2_LIB_CACHE: Optional[ctypes.CDLL] = None
_MITM2_LIB_FAILED: bool = False
_M_OP_STR = ("+", "-", "*", "/")


def get_mitm2_clib() -> Optional[ctypes.CDLL]:
    """Lazily compile and load the C++17 Multi-Step MITM shared library."""
    global _MITM2_LIB_CACHE, _MITM2_LIB_FAILED
    if _MITM2_LIB_CACHE is not None:
        return _MITM2_LIB_CACHE
    if _MITM2_LIB_FAILED:
        return None
    gxx = shutil.which("g++")
    if gxx is None:
        _MITM2_LIB_FAILED = True
        diag_warn("mitm2_build", "g++ compiler not found in PATH", fatal_in_strict=True)
        return None

    try:
        tag = f"m2_{zlib.crc32(_MITM2_CPP_SOURCE.encode('utf-8')):08x}"
        ext = ".dll" if os.name == "nt" else ".so"
        tdir = tempfile.gettempdir()
        so_path = os.path.join(tdir, f"santa2026_mitm2_{tag}{ext}")
        if not os.path.exists(so_path):
            pid = os.getpid()
            cpp_path = os.path.join(tdir, f"santa2026_mitm2_{tag}_{pid}.cpp")
            tmp_so = os.path.join(tdir, f"santa2026_mitm2_{tag}_{pid}{ext}")
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(_MITM2_CPP_SOURCE)
            flags = [gxx, "-O3", "-std=c++17", "-shared", "-fPIC"]
            if os.name == "nt":
                flags += ["-static-libgcc", "-static-libstdc++"]
            else:
                flags += ["-march=native", "-pthread"]
            r_gxx = subprocess.run(
                flags + [cpp_path, "-o", tmp_so],
                capture_output=True,
                text=True,
                timeout=45,
            )
            if r_gxx.returncode != 0:
                raise RuntimeError(f"g++ mitm2 failed (rc={r_gxx.returncode}): {(r_gxx.stderr or '').strip()[:500]}")
            try:
                os.replace(tmp_so, so_path)
            except OSError:
                if not os.path.exists(so_path):
                    so_path = tmp_so
            try:
                os.remove(cpp_path)
            except OSError:
                pass

        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(os.path.dirname(os.path.abspath(gxx)))
            except OSError:
                pass

        lib = ctypes.CDLL(so_path)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        u16_p = ctypes.POINTER(ctypes.c_uint16)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        lib.mitm2_create.argtypes = [u64_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint32]
        lib.mitm2_create.restype = ctypes.c_void_p
        lib.mitm2_free.argtypes = [ctypes.c_void_p]
        lib.mitm2_size.argtypes = [ctypes.c_void_p]
        lib.mitm2_size.restype = ctypes.c_uint32
        lib.mitm2_solve_one.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
            u8_p, u64_p, u64_p, u64_p, ctypes.c_int,
        ]
        lib.mitm2_solve_one.restype = ctypes.c_int
        lib.rb_smitm_create.argtypes = [
            u64_p, ctypes.c_int, u64_p, ctypes.c_int,
            ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.rb_smitm_create.restype = ctypes.c_void_p
        lib.rb_smitm_free.argtypes = [ctypes.c_void_p]
        lib.rb_smitm_counts.argtypes = [ctypes.c_void_p, u32_p]
        lib.rb_smitm_copy_tables.argtypes = [
            ctypes.c_void_p, u64_p, u32_p, u64_p, u32_p, u64_p, u8_p, u64_p,
        ]
        lib.rb_smitm_copy_direct_and_s3_cands.argtypes = [
            ctypes.c_void_p,
            u64_p, u64_p, u64_p, u16_p, u8_p, u8_p,
            u64_p, u64_p, u64_p, u16_p, u8_p, u8_p,
        ]
        lib.rb_smitm_fanout_q.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int,
            u16_p, u8_p, u8_p, u64_p, u64_p,
        ]
        lib.rb_smitm_fanout_q.restype = ctypes.c_int
        lib.rb_factor_u64.argtypes = [
            ctypes.c_uint64, ctypes.c_int, u64_p, u8_p, u8_p, ctypes.c_int,
        ]
        lib.rb_factor_u64.restype = ctypes.c_int
        _MITM2_LIB_CACHE = lib
        return lib
    except Exception as exc:
        _MITM2_LIB_FAILED = True
        diag_warn("mitm2_build", "Failed to compile/load C++17 mitm2 library", exc, fatal_in_strict=True)
        return None


class Mitm2Context:
    """RAII wrapper around C++17 `MitmTable` built from a live register/hub basis."""

    def __init__(self, base_vals: list[int], vl: int, max_nodes: int = 800_000):
        self.vl = int(vl)
        self.lib = get_mitm2_clib()
        self.handle = None
        self.base_set = {v for v in base_vals if 0 < v <= self.vl}
        clean_base = sorted(self.base_set)[:128]
        if self.lib is not None and clean_base:
            arr = (ctypes.c_uint64 * len(clean_base))(*clean_base)
            self.handle = self.lib.mitm2_create(arr, len(clean_base), ctypes.c_uint64(self.vl), int(max_nodes))
        self.size = int(self.lib.mitm2_size(self.handle)) if (self.lib and self.handle) else 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        if self.handle is not None and self.lib is not None:
            self.lib.mitm2_free(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def solve_target(
        self, target: int, max_steps: int = 10, *, allow_anchor: bool = True
    ) -> Optional[list[tuple[str, int, int, int]]]:
        """Return topological ValueOp list `[(op, a, b, res), ...]` building `target` from `base_set`."""
        if self.handle is None or self.lib is None:
            return None
        max_out = 64
        o_op = (ctypes.c_uint8 * max_out)()
        o_a = (ctypes.c_uint64 * max_out)()
        o_b = (ctypes.c_uint64 * max_out)()
        o_res = (ctypes.c_uint64 * max_out)()
        m = self.lib.mitm2_solve_one(
            self.handle, ctypes.c_uint64(target), int(max_steps), 1 if allow_anchor else 0,
            o_op, o_a, o_b, o_res, max_out,
        )
        if m <= 0:
            return None
        steps: list[tuple[str, int, int, int]] = []
        seen_vals = set(self.base_set)
        for i in range(m):
            op = _M_OP_STR[o_op[i]]
            a, b, res = int(o_a[i]), int(o_b[i]), int(o_res[i])
            if res in seen_vals:
                continue
            rv = apply_op(op, a, b, self.vl)
            if rv != res:
                return None
            seen_vals.add(res)
            steps.append((op, a, b, res))
        return steps


def rb_factor_u64(n: int, rho_cap: int = 8192) -> tuple[list[tuple[int, int]], bool]:
    """Factor uint64 `n` using C++17 Montgomery-REDC Brent-Rho. Returns `([(p, e), ...], complete)`."""
    iv = int(n)
    if iv <= 1:
        return [], True
    lib = get_mitm2_clib()
    if lib is None:
        return [(iv, 1)], False
    p_buf = (ctypes.c_uint64 * 64)()
    e_buf = (ctypes.c_uint8 * 64)()
    c_flag = ctypes.c_uint8(1)
    k = int(lib.rb_factor_u64(ctypes.c_uint64(iv), int(rho_cap), p_buf, e_buf, ctypes.byref(c_flag), 64))
    return [(int(p_buf[i]), int(e_buf[i])) for i in range(max(0, k))], bool(c_flag.value)


def _bop_tail_edge(bop: int, bn: int, qv: int, tv: int) -> Optional[tuple[str, int, int, int]]:
    """Decode query-base wrapper `bop` into its single closing ValueOp edge toward `tv`."""
    if bop == 1:
        return ("+", bn, qv, tv)
    if bop == 2:
        return ("-", bn, qv, tv)
    if bop == 3:
        return ("-", qv, bn, tv)
    if bop == 4:
        return ("/", qv, bn, tv)
    if bop == 5:
        return ("*", qv, bn, tv)
    return None


def _build_target_query_list(
    tv: int,
    basis_sorted: list[int],
    small_d: list[int],
    vl: int,
    *,
    neighbor_rad: int = 10,
) -> list[tuple[int, int, int, int]]:
    """Generate `(query_val, base_cost, bop, bn)` probes around `tv` against `basis_sorted`."""
    ql: list[tuple[int, int, int, int]] = [(tv, 0, 0, 0)]
    pos = bisect.bisect_left(basis_sorted, tv)
    for bn in basis_sorted[max(0, pos - neighbor_rad) : min(len(basis_sorted), pos + neighbor_rad)]:
        if tv > bn:
            ql.append((tv - bn, 1, 1, bn))
        elif bn > tv:
            ql.append((bn - tv, 1, 2, bn))
        if tv + bn <= vl:
            ql.append((tv + bn, 1, 3, bn))
    for bn in small_d:
        if tv <= vl // bn:
            ql.append((tv * bn, 1, 4, bn))
        if tv % bn == 0 and tv > bn:
            ql.append((tv // bn, 1, 5, bn))
    return ql


def _expand_hit_parts_and_tail(
    qv: int, yv: int, xv: int, off_b: int, qop: int, vl: int
) -> Optional[tuple[list[int], list[tuple[str, int, int, int]]]]:
    """Expand `(qop, off_b, qv, yv, xv)` into required base parts and closing ValueOps."""
    if qop == 0:
        return [qv], []
    if (off_b == 118 and yv <= 1) or (off_b == 116 and yv <= 0):
        return None
    if off_b == 116 or off_b == 118:
        add_op, sub1_op, sub2_op, mul_op, div_op = (
            (4, 5, 6, 1, 7) if off_b == 116 else (11, 12, 13, 15, 14)
        )
        if qop == add_op and qv > yv:
            xv_u = qv - yv; return [xv_u, yv], [("+", xv_u, yv, qv)]
        if qop == sub1_op and qv + yv <= vl:
            xv_u = qv + yv; return [xv_u, yv], [("-", xv_u, yv, qv)]
        if qop == sub2_op and yv > qv:
            xv_u = yv - qv; return [xv_u, yv], [("-", yv, xv_u, qv)]
        if qop == mul_op and qv % yv == 0 and qv > yv:
            xv_u = qv // yv; return [xv_u, yv], [("*", xv_u, yv, qv)]
        if qop == div_op and qv <= vl // yv:
            xv_u = qv * yv; return [xv_u, yv], [("/", xv_u, yv, qv)]
        return None
    if off_b == 117:
        sq = yv * yv
        if yv <= 1 or sq > vl or sq == 0:
            return None
        if qop == 8 and sq == qv:
            return [yv], [("*", yv, yv, sq)]
        if qop == 9 and qv > sq:
            rv = qv - sq; return [yv, rv], [("*", yv, yv, sq), ("+", sq, rv, qv)]
        if qop == 10 and sq > qv:
            rv = sq - qv; return [yv, rv], [("*", yv, yv, sq), ("-", sq, rv, qv)]
        return None
    if xv <= 1 or yv <= 1:
        return None
    pv = xv * yv
    if pv > vl or pv == 0:
        return None
    if qop == 1 and pv == qv:
        return [xv, yv], [("*", xv, yv, pv)]
    if qop == 2 and qv > pv:
        rv = qv - pv; return [xv, yv, rv], [("*", xv, yv, pv), ("+", pv, rv, qv)]
    if qop == 3 and pv > qv:
        rv = pv - qv; return [xv, yv, rv], [("*", xv, yv, pv), ("-", pv, rv, qv)]
    return None


def _bucketed_sort_dict(
    cp,
    dict_vals_gpu,
    dict_vals_h,
    dict_meta_h,
    n_dict: int,
    *,
    bucket_max: int = 8_000_000,
    zero_copy_meta_gpu=None,
    k_hist=None,
    k_scatter=None,
    release_vals_cb=None,
):
    """
    Sort `n_dict` unique `uint64` dictionary keys on GPU using quantile-split recursive
    bucketing so peak Thrust `cp.argsort` temporary allocation never exceeds ~200 MB.
    When NVRTC `k_hist` / `k_scatter` are supplied, performs a 2-pass zero-sync block-privatized
    scatter directly into contiguous `(pool_gpu, pool_didx)` and immediately releases `dict_vals`
    (`~1.3-1.9 GB`) before sorting buckets in-place.
    """
    import numpy as np  # type: ignore

    use_zc = zero_copy_meta_gpu is not None
    if n_dict <= 0:
        return (
            cp.empty(0, dtype=cp.uint64),
            cp.empty(0, dtype=cp.uint8),
            cp.empty(0, dtype=cp.uint32) if use_zc else np.empty(0, dtype=np.uint32),
        )

    dv_view = dict_vals_gpu[:n_dict]
    if n_dict <= max(4096, int(bucket_max)):
        ord_all = cp.argsort(dv_view).astype(cp.uint32)
        pool_gpu = cp.ascontiguousarray(dv_view[ord_all])
        dv_view = None
        dict_vals_gpu = None
        if callable(release_vals_cb):
            release_vals_cb()
        if use_zc:
            cost_gpu = cp.ascontiguousarray((zero_copy_meta_gpu[ord_all] & cp.uint64(0x3F)).astype(cp.uint8))
            return pool_gpu, cost_gpu, ord_all
        pool_didx_h = cp.asnumpy(ord_all).astype(np.uint32, copy=False)
        cost_gpu = cp.asarray((dict_meta_h[pool_didx_h] & np.uint64(0x3F)).astype(np.uint8))
        del ord_all
        return pool_gpu, cost_gpu, pool_didx_h

    pool_gpu = cp.empty(n_dict, dtype=cp.uint64)
    n_buckets = max(16, min(64, (n_dict + max(1, int(bucket_max) // 2) - 1) // max(1, int(bucket_max) // 2)))
    sample_step = max(1, n_dict // 65536)
    samp_raw = dict_vals_h[:n_dict:sample_step] if dict_vals_h is not None else cp.asnumpy(dv_view[:n_dict:sample_step])
    samp = np.sort(samp_raw)
    split_pos = np.linspace(0, len(samp) - 1, n_buckets + 1, dtype=np.int64)[1:-1]
    splits = [int(x) for x in np.unique(samp[split_pos])] if len(samp) > 2 else []

    is_cupy_arr = getattr(type(dv_view), "__module__", "").startswith("cupy")
    use_cuda_part = (
        is_cupy_arr
        and k_hist is not None
        and k_scatter is not None
        and 1 <= len(splits) <= 63
        and n_dict < 0xFFFFFFFF
    )
    if use_cuda_part:
        nb_part = len(splits) + 1
        didx_g = cp.empty(n_dict, dtype=cp.uint32)
        splits_g = cp.asarray(np.array(splits, dtype=np.uint64))
        blk_p = 256
        grid_p = max(128, min(2048, (n_dict + blk_p - 1) // blk_p))
        blk_hist_g = cp.empty((nb_part, grid_p), dtype=cp.uint32)
        k_hist(
            (grid_p,), (blk_p,),
            (dv_view, np.uint32(n_dict), splits_g, np.uint32(len(splits)), np.uint32(grid_p), blk_hist_g),
        )
        flat_h = blk_hist_g.ravel().astype(cp.uint64, copy=False)
        incl_h = cp.cumsum(flat_h, dtype=cp.uint64)
        tot_sc = int(incl_h[-1].item())
        assert tot_sc == n_dict, f"CUDA bucket hist count mismatch: {tot_sc} != {n_dict}"
        blk_excl_g = (incl_h - flat_h).astype(cp.uint32)
        b_starts_np = cp.asnumpy(blk_excl_g[::grid_p]).astype(np.int64, copy=False)
        del blk_hist_g, flat_h, incl_h

        k_scatter(
            (grid_p,), (blk_p,),
            (
                dv_view, np.uint32(n_dict), splits_g, np.uint32(len(splits)),
                np.uint32(grid_p), blk_excl_g, pool_gpu, didx_g,
            ),
        )
        del blk_excl_g, splits_g
        # Scatter complete: release `dict_vals` (`~1.3-1.9 GB`) BEFORE allocating `cost_gpu` or sorting slices.
        dv_view = None
        dict_vals_gpu = None
        if callable(release_vals_cb):
            release_vals_cb()

        def _sort_slice_inplace(s_pos: int, e_pos: int) -> None:
            m = e_pos - s_pos
            if m <= 1:
                return
            if m > int(bucket_max):
                sub_v = pool_gpu[s_pos:e_pos]
                sub_i = didx_g[s_pos:e_pos]
                step_s = max(1, m // 4096)
                samp_sub = np.sort(cp.asnumpy(sub_v[::step_s]))
                mid_v = int(samp_sub[len(samp_sub) // 2])
                lo_mask = sub_v < cp.uint64(mid_v)
                n_lo = int(cp.sum(lo_mask).item())
                if 0 < n_lo < m:
                    lo_v = cp.ascontiguousarray(sub_v[lo_mask])
                    hi_v = cp.ascontiguousarray(sub_v[~lo_mask])
                    lo_i = cp.ascontiguousarray(sub_i[lo_mask])
                    hi_i = cp.ascontiguousarray(sub_i[~lo_mask])
                    del lo_mask, sub_v, sub_i
                    pool_gpu[s_pos : s_pos + n_lo] = lo_v
                    pool_gpu[s_pos + n_lo : e_pos] = hi_v
                    didx_g[s_pos : s_pos + n_lo] = lo_i
                    didx_g[s_pos + n_lo : e_pos] = hi_i
                    del lo_v, hi_v, lo_i, hi_i
                    _sort_slice_inplace(s_pos, s_pos + n_lo)
                    _sort_slice_inplace(s_pos + n_lo, e_pos)
                    return
                del lo_mask, sub_v, sub_i
            sub_v = pool_gpu[s_pos:e_pos]
            ord_b = cp.argsort(sub_v).astype(cp.uint32)
            sorted_v = sub_v[ord_b]
            del sub_v
            pool_gpu[s_pos:e_pos] = sorted_v
            del sorted_v
            sorted_i = didx_g[s_pos:e_pos][ord_b]
            del ord_b
            didx_g[s_pos:e_pos] = sorted_i
            del sorted_i

        b_bounds = [int(x) for x in b_starts_np] + [n_dict]
        for bi in range(nb_part):
            _sort_slice_inplace(b_bounds[bi], b_bounds[bi + 1])

        cost_gpu = cp.empty(n_dict, dtype=cp.uint8)
        chunk_c = 8_000_000
        if use_zc:
            for cs_b in range(0, n_dict, chunk_c):
                ce_b = min(n_dict, cs_b + chunk_c)
                idx_c = didx_g[cs_b:ce_b]
                cost_gpu[cs_b:ce_b] = (zero_copy_meta_gpu[idx_c] & cp.uint64(0x3F)).astype(cp.uint8)
            return pool_gpu, cost_gpu, didx_g
        pool_didx_out = np.empty(n_dict, dtype=np.uint32)
        for cs_b in range(0, n_dict, chunk_c):
            ce_b = min(n_dict, cs_b + chunk_c)
            sel_np = cp.asnumpy(didx_g[cs_b:ce_b]).astype(np.uint32, copy=False)
            pool_didx_out[cs_b:ce_b] = sel_np
            cost_gpu[cs_b:ce_b] = cp.asarray((dict_meta_h[sel_np] & np.uint64(0x3F)).astype(np.uint8))
        del didx_g
        return pool_gpu, cost_gpu, pool_didx_out

    cost_gpu = cp.empty(n_dict, dtype=cp.uint8)
    pool_didx_out = cp.empty(n_dict, dtype=cp.uint32) if use_zc else np.empty(n_dict, dtype=np.uint32)

    wpos = 0

    def _emit_sorted_slice(idx_b) -> None:
        nonlocal wpos
        m = int(len(idx_b))
        if m == 0:
            return
        if m > int(bucket_max):
            # Subdivide skewed bucket cleanly by exact uint64 median without float64 precision loss
            step_s = max(1, m // 4096)
            sub_vals = dv_view[idx_b]
            if dict_vals_h is not None:
                sub_idx_s = cp.asnumpy(idx_b[::step_s])
                mid_v = int(np.sort(dict_vals_h[sub_idx_s])[len(sub_idx_s) // 2])
            else:
                sub_s = np.sort(cp.asnumpy(sub_vals[::step_s]))
                mid_v = int(sub_s[len(sub_s) // 2])
            lo_mask = sub_vals < cp.uint64(mid_v)
            n_lo = int(cp.sum(lo_mask).item())
            if 0 < n_lo < m:
                lo_idx = idx_b[lo_mask]
                hi_idx = idx_b[~lo_mask]
                del sub_vals, lo_mask
                _emit_sorted_slice(lo_idx)
                del lo_idx
                _emit_sorted_slice(hi_idx)
                del hi_idx
                return
            del sub_vals, lo_mask
        sub_vals = dv_view[idx_b]
        ord_b = cp.argsort(sub_vals).astype(cp.uint32)
        del sub_vals
        sel_idx = idx_b[ord_b]
        del ord_b
        pool_gpu[wpos : wpos + m] = dv_view[sel_idx]
        if use_zc:
            pool_didx_out[wpos : wpos + m] = sel_idx
            cost_gpu[wpos : wpos + m] = (zero_copy_meta_gpu[sel_idx] & cp.uint64(0x3F)).astype(cp.uint8)
            del sel_idx
        else:
            sel_np = cp.asnumpy(sel_idx).astype(np.uint32, copy=False)
            del sel_idx
            pool_didx_out[wpos : wpos + m] = sel_np
            cost_gpu[wpos : wpos + m] = cp.asarray((dict_meta_h[sel_np] & np.uint64(0x3F)).astype(np.uint8))
        wpos += m

    ranges: list[tuple[Optional[int], Optional[int]]] = []
    if not splits:
        ranges.append((None, None))
    else:
        ranges.append((None, splits[0]))
        for bi in range(len(splits) - 1):
            ranges.append((splits[bi], splits[bi + 1]))
        ranges.append((splits[-1], None))

    use_chunked_where = bool(n_dict > 16_000_000 and callable(getattr(cp, "concatenate", None)))
    chunk_scan = 8_000_000
    for lo_v, hi_v in ranges:
        if use_chunked_where:
            chunk_parts = []
            for cs_b in range(0, n_dict, chunk_scan):
                ce_b = min(n_dict, cs_b + chunk_scan)
                sub_dv = dv_view[cs_b:ce_b]
                if lo_v is None and hi_v is None:
                    m_sub = cp.ones(ce_b - cs_b, dtype=cp.bool_)
                elif lo_v is None:
                    m_sub = sub_dv < cp.uint64(hi_v)
                elif hi_v is None:
                    m_sub = sub_dv >= cp.uint64(lo_v)
                else:
                    m_sub = (sub_dv >= cp.uint64(lo_v)) & (sub_dv < cp.uint64(hi_v))
                loc_i = cp.where(m_sub)[0].astype(cp.uint32)
                del m_sub, sub_dv
                if len(loc_i) > 0:
                    if cs_b > 0:
                        loc_i = loc_i + cp.uint32(cs_b)
                    chunk_parts.append(loc_i)
            if not chunk_parts:
                continue
            idx_b = chunk_parts[0] if len(chunk_parts) == 1 else cp.concatenate(chunk_parts)
            chunk_parts.clear()
        else:
            if lo_v is None and hi_v is None:
                mask = cp.ones(n_dict, dtype=cp.bool_)
            elif lo_v is None:
                mask = dv_view < cp.uint64(hi_v)
            elif hi_v is None:
                mask = dv_view >= cp.uint64(lo_v)
            else:
                mask = (dv_view >= cp.uint64(lo_v)) & (dv_view < cp.uint64(hi_v))
            idx_b = cp.where(mask)[0].astype(cp.uint32)
            del mask
        _emit_sorted_slice(idx_b)
        del idx_b

    assert wpos == n_dict, f"Bucket sort count mismatch: {wpos} != {n_dict}"
    return pool_gpu, cost_gpu, pool_didx_out


def _gpu_searchsorted_u64(cp, pool_gpu, val: int) -> int:
    """Scalar uint64 searchsorted compatible with real CuPy (rejects np.uint64 scalars) and NumPy."""
    import numpy as np  # type: ignore

    res = cp.searchsorted(pool_gpu, cp.asarray(np.array([int(val)], dtype=np.uint64)))
    return int(res[0].item())


def _build_y_bank(
    cp,
    pool_gpu,
    cost_gpu,
    s0_gpu,
    s1_gpu,
    eff_max_y: int,
    y_shard_offset: int,
    sh_u,
    tag_mask: int,
    s0_costs_gpu=None,
):
    """Build <=31b-stratified GPU multiplier bank `y_arr` (all `L0>1`, `L1>1`, plus dense <=31b + strided >31b `pool_gpu`)."""
    n_pool = int(len(pool_gpu))
    s0_mask = s0_gpu > 1
    s0_gt1 = s0_gpu[s0_mask]
    s0_gt1_costs = (
        s0_costs_gpu[s0_mask]
        if s0_costs_gpu is not None and int(len(s0_costs_gpu)) == int(len(s0_gpu))
        else cp.zeros(int(len(s0_gt1)), dtype=cp.uint8)
    )
    s1_gt1 = s1_gpu[s1_gpu > 1] if len(s1_gpu) > 0 else s1_gpu
    rem_y = max(1, eff_max_y - int(len(s0_gt1)) - int(len(s1_gt1)))
    try:
        split_32 = _gpu_searchsorted_u64(cp, pool_gpu, 1 << 32)
    except Exception:
        split_32 = 0
    if split_32 > 0:
        has_hi = split_32 < n_pool
        lo_budget = max(1, int(rem_y * 0.68)) if has_hi else rem_y
        lo_vals = pool_gpu[:split_32]
        lo_costs_s = cost_gpu[:split_32]
        # Always pin cost<=3 / <2^22 small multipliers densely (head exact + strided tail) before striding up to 2^32
        pin_mask = (lo_costs_s <= 3) | (lo_vals < (1 << 22))
        pin_vals = lo_vals[pin_mask]
        pin_costs = lo_costs_s[pin_mask]
        pin_cap = max(1, (lo_budget * 2) // 3) if int(len(pin_vals)) > lo_budget else int(len(pin_vals))
        if int(len(pin_vals)) > pin_cap:
            p_head = max(1, (pin_cap * 3) // 4)
            p_tail_cap = pin_cap - p_head
            if p_tail_cap > 0 and int(len(pin_vals)) > p_head:
                p_stride = max(1, (int(len(pin_vals)) - p_head) // p_tail_cap)
                pin_vals = cp.concatenate([pin_vals[:p_head], pin_vals[p_head::p_stride][:p_tail_cap]])
                pin_costs = cp.concatenate([pin_costs[:p_head], pin_costs[p_head::p_stride][:p_tail_cap]])
            else:
                pin_vals = pin_vals[:pin_cap]
                pin_costs = pin_costs[:pin_cap]
        rem_lo_b = max(0, lo_budget - int(len(pin_vals)))
        if rem_lo_b > 0:
            lo_stride = max(1, split_32 // rem_lo_b)
            lo_start = (lo_stride // 2) if ((y_shard_offset & 1) and lo_stride > 1) else 0
            lo_idx = cp.arange(lo_start, split_32, lo_stride, dtype=cp.int64)[:rem_lo_b]
            lo_pick_v = pool_gpu[lo_idx]
            lo_pick_c = cost_gpu[lo_idx]
        else:
            lo_pick_v = lo_vals[:0]
            lo_pick_c = lo_costs_s[:0]
        if has_hi:
            hi_budget = max(1, rem_y - int(len(pin_vals)) - int(len(lo_pick_v)))
            hi_span = n_pool - split_32
            hi_stride = max(1, hi_span // hi_budget)
            hi_start = split_32 + ((hi_stride // 2) if ((y_shard_offset & 1) and hi_stride > 1) else 0)
            hi_idx = cp.arange(hi_start, n_pool, hi_stride, dtype=cp.int64)[:hi_budget]
            y_init = cp.concatenate([s0_gt1, s1_gt1, pin_vals, lo_pick_v, pool_gpu[hi_idx]])
            yc_init = cp.concatenate([
                s0_gt1_costs.astype(cp.uint8),
                cp.ones(int(len(s1_gt1)), dtype=cp.uint8),
                pin_costs,
                lo_pick_c,
                cost_gpu[hi_idx],
            ])
            del hi_idx
        else:
            y_init = cp.concatenate([s0_gt1, s1_gt1, pin_vals, lo_pick_v])
            yc_init = cp.concatenate([
                s0_gt1_costs.astype(cp.uint8),
                cp.ones(int(len(s1_gt1)), dtype=cp.uint8),
                pin_costs,
                lo_pick_c,
            ])
        del lo_pick_v, lo_pick_c, pin_vals, pin_costs, pin_mask
    else:
        stride_y = max(1, n_pool // rem_y)
        y_start = (stride_y // 2) if ((y_shard_offset & 1) and stride_y > 1) else 0
        y_idx = cp.arange(y_start, n_pool, stride_y, dtype=cp.int64)[:rem_y]
        y_init = cp.concatenate([s0_gt1, s1_gt1, pool_gpu[y_idx]])
        yc_init = cp.concatenate([
            s0_gt1_costs.astype(cp.uint8),
            cp.ones(int(len(s1_gt1)), dtype=cp.uint8),
            cost_gpu[y_idx],
        ])
        del y_idx
    clip_fn = getattr(cp, "clip", None)
    yc_tag = clip_fn(yc_init, 0, int(tag_mask)).astype(cp.uint64) if callable(clip_fn) else yc_init.astype(cp.uint64)
    y_packed = cp.sort((y_init << sh_u) | yc_tag)
    del y_init, yc_init, yc_tag
    y_s = y_packed >> sh_u
    yc_s = (y_packed & cp.uint64(tag_mask)).astype(cp.uint8)
    del y_packed
    ym = cp.empty(len(y_s), dtype=cp.bool_)
    ym[0] = True
    ym[1:] = y_s[1:] != y_s[:-1]
    y_arr = y_s[ym][:eff_max_y]
    yc_arr = yc_s[ym][:eff_max_y]
    del y_s, yc_s, ym
    y_ok = y_arr > 1
    y_arr = cp.ascontiguousarray(y_arr[y_ok])
    yc_arr = cp.ascontiguousarray(yc_arr[y_ok])
    del y_ok
    return y_arr, yc_arr


def _build_r2_plan_from_spec(
    r2_spec: dict,
    cur_hits: Optional[dict],
    cur_topk: Optional[dict],
    cur_hubs: Optional[list[int]],
    seeds_set: set[int],
    vl: int,
):
    """Build pickle-safe Round-2 resident GPU query plan from discovered hubs & partial hits."""
    cone_targets = r2_spec.get("cone_targets") or ()
    anchor_vals = set(r2_spec.get("anchor_vals") or ())
    basis_sorted = list(r2_spec.get("basis_sorted") or ())
    max_anchors = int(r2_spec.get("max_anchors") or max(64, len(basis_sorted)))
    r2_rad = int(r2_spec.get("r2_rad") or 32)
    r1_freq: dict[int, int] = defaultdict(int)
    for hv in (cur_hubs or ())[:96]:
        if 16 <= hv <= vl and hv not in seeds_set:
            r1_freq[hv] += 4
    for tv_h, (_, steps_h) in (cur_hits or {}).items():
        if 100 <= tv_h <= vl and tv_h not in seeds_set:
            r1_freq[tv_h] += 2
        for _, _, _, rv_h in steps_h:
            if 100 <= rv_h <= vl and rv_h not in seeds_set:
                r1_freq[rv_h] += 1
    for _, recs_h in (cur_topk or {}).items():
        for _, steps_h in recs_h[:8]:
            for _, _, _, rv_h in steps_h:
                if 100 <= rv_h <= vl and rv_h not in seeds_set:
                    r1_freq[rv_h] += 1
    r1_new = [
        v for v, _ in sorted(r1_freq.items(), key=lambda kv: (-kv[1], kv[0]))
        if v not in anchor_vals
    ][:64]
    if not r1_new:
        return None
    basis_r2 = sorted(set(basis_sorted) | set(r1_new))[: max_anchors + 64]
    small_d2 = [bn for bn in basis_r2 if 2 <= bn <= 128][:32]
    r2_cands: list[tuple[int, int, int, int]] = []
    for tv, cap_c in cone_targets:
        prev_h = (cur_hits or {}).get(tv)
        if prev_h is None or prev_h[0] >= 10:
            eff_cap = cap_c if prev_h is None else min(cap_c, prev_h[0])
            prio = prev_h[0] if prev_h is not None else max(40, cap_c)
            r2_cands.append((0 if prev_h is None else 1, -prio, tv, eff_cap))
    r2_cands.sort()
    rem_q2: list[tuple[int, int, list[tuple[int, int, int, int]]]] = [
        (tv, eff_cap, _build_target_query_list(tv, basis_r2, small_d2, vl, neighbor_rad=14))
        for _, _, tv, eff_cap in r2_cands[:16]
    ]
    if not rem_q2:
        return None
    return r1_new, rem_q2, r2_rad


def _gpu_probe_queries(
    base_vals: list[int],
    target_queries: list[tuple[int, int, list[tuple[int, int, int, int]]]],
    vl: int,
    *,
    max_s2: int = 180_000_000,
    max_y: int = 262_144,
    max_base: int = 200,
    off_rad: int = 10,
    dev_override: Optional[int] = None,
    y_shard_offset: int = 0,
    multi_gpu: Optional[bool] = None,
    out_topk: Optional[dict[int, list[tuple[int, list[tuple[str, int, int, int]]]]]] = None,
    out_tpair_edges: Optional[list[tuple[str, int, int, int]]] = None,
    out_hubs: Optional[list[int]] = None,
    tpair_targets: Optional[list[int]] = None,
    enable_stage2: bool = True,
    alt_base_vals: Optional[list[int]] = None,
    residual_hops: int = 3,
    require_nvrtc: bool = False,
    base_costs: Optional[dict[int, int]] = None,
    round2_expand_fn=None,
    round2_spec: Optional[dict] = None,
    hback_cap: Optional[int] = None,
) -> dict[int, tuple[int, list[tuple[str, int, int, int]]]]:
    """
    Batched CuPy CUDA MITM solver for arbitrary `(target, cost_cap, [(qv, bc, bop, bn), ...])`.
    When NVRTC is available on NVIDIA GPUs:
      - Expands native reconstructible `L1..L5` seed-specific BFS dictionary directly in VRAM
        with exact 64-bit `(pa:28 | pb:28 | op:2 | cost:6)` parent pointers (`dict_meta`).
      - Fuses `best_gpu`, Top-32 cross-target recipes (`topk_gpu`), and Stage-2 small-residual
        collection (`rem_slots`) in one pass (`k_mitm_xy_topk_rem`).
      - Runs Multi-Hop Residual MITM (`Stage 1 -> Stage 2 -> Stage 3+`) and Native Target-Pair
        Affine Bridges (`k_mitm_tpair_probe`) on resident VRAM.
      - Cooperatively launches asymmetric twin-basis + sharded `y_arr` probes across dual T4 GPUs.
    Returns `{target: (marginal_op_count, [(op, a, b, rv), ...])}`.
    """
    global _CUDA_LAST_ERROR
    if _GPU_RPC_CLIENT is not None and not _GPU_SERVER_LOCAL:
        return _gpu_rpc_probe_queries(
            base_vals, target_queries, vl,
            max_s2=max_s2, max_y=max_y, max_base=max_base, off_rad=off_rad,
            dev_override=dev_override, y_shard_offset=y_shard_offset, multi_gpu=multi_gpu,
            out_topk=out_topk, out_tpair_edges=out_tpair_edges, out_hubs=out_hubs,
            tpair_targets=tpair_targets, enable_stage2=enable_stage2,
            alt_base_vals=alt_base_vals, residual_hops=residual_hops, require_nvrtc=require_nvrtc,
            base_costs=base_costs, round2_spec=round2_spec, hback_cap=hback_cap,
        )
    if not has_gpu_mitm() or not target_queries or not base_vals:
        return {}
    if vl >= (1 << 62):
        return {}

    shift = 3 if vl < (1 << 61) else 2
    max_cost_pool = 6 if (shift == 3 and max_s2 >= 48_000_000) else (5 if shift == 3 else 2)
    tag_mask = (1 << shift) - 1
    eff_off_rad = max(1, min(int(off_rad), 63))
    eff_hops = max(1, min(int(residual_hops), 6))

    dev_id_box: list[Optional[int]] = [None]
    retry_half_s2 = False
    try:
        import cupy as cp  # type: ignore

        n_devs = max(1, int(cp.cuda.runtime.getDeviceCount()))
        use_multi = _GPU_MULTI_ACTIVE if multi_gpu is None else bool(multi_gpu)
        if use_multi and dev_override is None and n_devs >= 2 and (len(target_queries) >= 2 or alt_base_vals):
            from concurrent.futures import ThreadPoolExecutor
            n_g = min(2, n_devs)
            # Compile/warm NVRTC kernels serially on the main thread BEFORE concurrent GPU threads
            ensure_cuda_path(cp)
            for d_w in range(n_g):
                _get_cuda_mitm_kernels(cp, d_w)
            sub_topks: list[Optional[dict[int, list[tuple[int, list[tuple[str, int, int, int]]]]]]] = [
                ({} if out_topk is not None else None) for _ in range(n_g)
            ]
            sub_tpairs: list[Optional[list[tuple[str, int, int, int]]]] = [
                ([] if out_tpair_edges is not None else None) for _ in range(n_g)
            ]
            sub_hubs: list[Optional[list[int]]] = [
                ([] if out_hubs is not None else None) for _ in range(n_g)
            ]
            r2_sub_specs = [
                (dict(round2_spec) if (round2_spec is not None and d_i == 0) else None)
                for d_i in range(n_g)
            ]
            with ThreadPoolExecutor(max_workers=n_g) as ex:
                futs = [
                    ex.submit(
                        _gpu_probe_queries,
                        (base_vals if (d_i == 0 or not alt_base_vals) else alt_base_vals),
                        target_queries, vl,
                        max_s2=max_s2, max_y=max_y, max_base=max_base, off_rad=eff_off_rad,
                        dev_override=d_i, y_shard_offset=d_i, multi_gpu=False,
                        out_topk=sub_topks[d_i], out_tpair_edges=sub_tpairs[d_i],
                        out_hubs=sub_hubs[d_i],
                        tpair_targets=tpair_targets, enable_stage2=enable_stage2,
                        alt_base_vals=None, residual_hops=eff_hops, require_nvrtc=require_nvrtc,
                        base_costs=base_costs,
                        round2_expand_fn=(round2_expand_fn if d_i == 0 else None),
                        round2_spec=r2_sub_specs[d_i],
                        hback_cap=hback_cap,
                    )
                    for d_i in range(n_g)
                ]
                merged: dict[int, tuple[int, list[tuple[str, int, int, int]]]] = {}
                for d_i, fut in enumerate(futs):
                    res_d = fut.result()
                    if round2_spec is not None and r2_sub_specs[d_i] and r2_sub_specs[d_i].get("__ran__"):
                        round2_spec["__ran__"] = True
                    for tv_k, val_pair in res_d.items():
                        prev_m = merged.get(tv_k)
                        if prev_m is None or val_pair[0] < prev_m[0]:
                            merged[tv_k] = val_pair
                    if out_topk is not None and sub_topks[d_i]:
                        for tv_k, recs in sub_topks[d_i].items():
                            out_topk.setdefault(tv_k, []).extend(recs)
                    if out_tpair_edges is not None and sub_tpairs[d_i]:
                        out_tpair_edges.extend(sub_tpairs[d_i])
                    if out_hubs is not None and sub_hubs[d_i]:
                        out_hubs.extend(sub_hubs[d_i])
                if out_hubs is not None:
                    seen_hb: set[int] = set()
                    out_hubs[:] = [h for h in out_hubs if not (h in seen_hb or seen_hb.add(h))][:256]
                if out_topk is not None:
                    for tv_k, recs in list(out_topk.items()):
                        recs.sort(key=lambda item: item[0])
                        seen_sigs: set[tuple[tuple[str, int, int, int], ...]] = set()
                        dedup: list[tuple[int, list[tuple[str, int, int, int]]]] = []
                        for c_r, st_r in recs:
                            sig = tuple(st_r)
                            if sig not in seen_sigs:
                                seen_sigs.add(sig)
                                dedup.append((c_r, st_r))
                            if len(dedup) >= 32:
                                break
                        out_topk[tv_k] = dedup
                return merged

        s0_raw = sorted({v for v in base_vals if 0 < v <= vl})[:max_base]
        s0_set = set(s0_raw)
        if not s0_raw:
            return {}
        if base_costs:
            s0_pairs = sorted(
                ((max(0, min(15, int(base_costs.get(v, 0)))), v) for v in s0_raw),
                key=lambda pc: (pc[0], pc[1]),
            )
            s0 = [v for _, v in s0_pairs]
            s0_costs = [c for c, _ in s0_pairs]
            n_bfs_roots = sum(1 for c in s0_costs if c <= 4)
            if n_bfs_roots < min(len(s0), 48):
                n_bfs_roots = min(len(s0), 48)
        else:
            s0 = s0_raw
            s0_costs = [0] * len(s0)
            n_bfs_roots = len(s0)

        dev_pref = _select_gpu_device(n_devs) if dev_override is None else (int(dev_override) % n_devs)
        return _gpu_probe_queries_exec(
            cp, dev_pref, n_devs, dev_id_box,
            s0, s0_set, s0_costs, n_bfs_roots, target_queries, vl, shift, max_cost_pool, tag_mask,
            max_s2, max_y, eff_off_rad, eff_hops, dev_override, y_shard_offset,
            out_topk, out_tpair_edges, out_hubs, tpair_targets, enable_stage2, require_nvrtc,
            round2_expand_fn, round2_spec=round2_spec, hback_cap=hback_cap,
        )
    except Exception as exc:
        err_dev = dev_id_box[0]
        _CUDA_LAST_ERROR = f"GPU probe failed on device={err_dev}: {exc!r}"
        is_oom = "OutOfMemory" in type(exc).__name__ or "out of memory" in str(exc).lower()
        diag_warn("gpu_mitm2", _CUDA_LAST_ERROR, exc, fatal_in_strict=(not is_oom))
        exc.__traceback__ = None
        _clear_exc_chain(exc)
        del exc
        gc.collect()
        try:
            import cupy as cp_e  # type: ignore
            if err_dev is not None:
                _release_cupy_dev_memory(cp_e, err_dev)
        except Exception:
            pass
        if require_nvrtc and not is_oom:
            raise RuntimeError(_CUDA_LAST_ERROR)
        if is_oom and max_s2 > 2_000_000:
            retry_half_s2 = True
        else:
            return {}
    finally:
        err_dev_f = dev_id_box[0]
        try:
            import cupy as cp_f  # type: ignore
            _release_cupy_dev_memory(cp_f, err_dev_f, do_gc=True, free_all_pinned=True)
        except Exception as exc_f:
            diag_warn("gpu_cleanup", f"Failed freeing CuPy memory pool on GPU {err_dev_f}", exc_f)
            _clear_exc_chain(exc_f)
    if retry_half_s2:
        diag_info("gpu_mitm2", f"Retrying _gpu_probe_queries at half VRAM pool ({max_s2 // 2})")
        return _gpu_probe_queries(
            base_vals, target_queries, vl,
            max_s2=max_s2 // 2, max_y=max(32_768, max_y // 2),
            max_base=max_base, off_rad=eff_off_rad,
            dev_override=dev_override, y_shard_offset=y_shard_offset, multi_gpu=multi_gpu,
            out_topk=out_topk, out_tpair_edges=out_tpair_edges, out_hubs=out_hubs,
            tpair_targets=tpair_targets, enable_stage2=enable_stage2,
            alt_base_vals=alt_base_vals, residual_hops=eff_hops, require_nvrtc=require_nvrtc,
            base_costs=base_costs, round2_expand_fn=round2_expand_fn, round2_spec=round2_spec,
            hback_cap=hback_cap,
        )
    return {}


def _gpu_probe_queries_exec(
    cp,
    dev_pref: int,
    n_devs: int,
    dev_id_box: list[Optional[int]],
    s0: list[int],
    s0_set: set[int],
    s0_costs: list[int],
    n_bfs_roots: int,
    target_queries: list[tuple[int, int, list[tuple[int, int, int, int]]]],
    vl: int,
    shift: int,
    max_cost_pool: int,
    tag_mask: int,
    max_s2: int,
    max_y: int,
    eff_off_rad: int,
    eff_hops: int,
    dev_override: Optional[int],
    y_shard_offset: int,
    out_topk,
    out_tpair_edges,
    out_hubs,
    tpair_targets,
    enable_stage2: bool,
    require_nvrtc: bool,
    round2_expand_fn,
    round2_spec: Optional[dict] = None,
    hback_cap: Optional[int] = None,
) -> dict[int, tuple[int, list[tuple[str, int, int, int]]]]:
    """Single isolated GPU probe execution frame so all CuPy buffers clear deterministically before retry/exit."""
    import numpy as np  # type: ignore

    dev_id: Optional[int] = None
    ht_gpu = dict_vals = dict_meta = d_count = s1_gpu = s0_gpu = s0_costs_g = None
    dict_vals_h = dict_meta_h = pool_gpu = cost_gpu = pool_didx_h = pool_didx_gpu = None
    y_arr = yc_arr = pivots_gpu = best_gpu = topk_gpu = rem_slots_gpu = None
    _expand_bfs = _reconstruct_batch = _run_probe_pass = _extract_topk_pks = _decode_pk_batch = None
    with _gpu_device_lock(
        dev_pref, n_devs=n_devs, allow_steal=(dev_override is None and not _GPU_SERVER_LOCAL)
    ) as dev_id:
        dev_id_box[0] = dev_id
        with cp.cuda.Device(dev_id):
            try:
                pool_obj = cp.get_default_memory_pool()
                try:
                    stream_n0 = getattr(getattr(cp.cuda, "Stream", None), "null", None)
                    if callable(getattr(stream_n0, "synchronize", None)):
                        stream_n0.synchronize()
                    pool_obj.free_all_blocks()
                except Exception:
                    pass
                used_fn = getattr(pool_obj, "used_bytes", None)
                pool_used_b = int(used_fn()) if callable(used_fn) else 0
                if pool_used_b > 0:
                    if _PERSISTENT_GPU_LATTICE is None:
                        _release_cupy_dev_memory(cp, dev_id, do_gc=True)
                    else:
                        gc.collect()
                        try:
                            pool_obj.free_all_blocks()
                            cp.get_default_pinned_memory_pool().free_all_blocks()
                        except Exception:
                            pass
                    pool_used_b = int(used_fn()) if callable(used_fn) else 0
                eff_max_s2 = int(max_s2)
                if vl > 0 and vl < eff_max_s2 and int(max_s2) <= (1 << 28):
                    eff_max_s2 = max(16_384, min(eff_max_s2, int(vl)))
                eff_max_y = min(16_000_000, int(max_y), max(8_192, int(vl))) if (vl > 0 and int(max_s2) <= (1 << 28)) else min(16_000_000, int(max_y))
                mem_info_fn = getattr(getattr(cp.cuda, "runtime", None), "memGetInfo", None)
                safe_vram = 13 << 30
                if callable(mem_info_fn):
                    try:
                        try:
                            cp.cuda.Stream.null.synchronize()
                        except Exception:
                            pass
                        try:
                            cp.get_default_memory_pool().free_all_blocks()
                        except Exception:
                            pass
                        try:
                            cp.get_default_pinned_memory_pool().free_all_blocks()
                        except Exception:
                            pass
                        free_b, total_b = mem_info_fn()
                        safe_vram = max(256 << 20, min(int(free_b) - (420 << 20), int(total_b * 0.94) - pool_used_b))
                        eff_max_s2 = min(eff_max_s2, max(200_000, int(max(0, safe_vram - (1024 << 20))) // 22))
                        pool_obj.set_limit(size=min(int(total_b * 0.94), pool_used_b + safe_vram))
                    except Exception:
                        try:
                            pool_obj.set_limit(fraction=0.93)
                        except Exception:
                            pass
                else:
                    try:
                        pool_obj.set_limit(size=pool_used_b + safe_vram)
                    except Exception:
                        try:
                            pool_obj.set_limit(fraction=0.92)
                        except Exception:
                            pass

                vl_u = cp.uint64(vl)
                sh_u = cp.uint64(shift)
                s0_gpu = cp.asarray(np.array(s0, dtype=np.uint64))
                kernels = _get_cuda_mitm_kernels(cp, dev_id)

                if kernels is not None:
                    k_ins, k_dir, k_l1, _, k_sq, k_yj, k_bfs, k_xytr, k_tp, k_res = kernels[:10]
                    k_back = kernels[10] if len(kernels) >= 11 else None
                    k_bd1 = kernels[11] if len(kernels) >= 12 else None
                    k_bd2 = kernels[12] if len(kernels) >= 13 else None
                    k_fmb = kernels[13] if len(kernels) >= 14 else None
                    k_near = kernels[14] if len(kernels) >= 15 else None
                    k_qnear = kernels[17] if len(kernels) >= 18 else None
                    k_bpf = kernels[18] if len(kernels) >= 19 else None
                    try:
                        cp.get_default_memory_pool().free_all_blocks()
                    except Exception:
                        pass

                    # Choose (ht_pow, max_n_native) strictly within 28-bit `dict_meta` addressing (`<= 2^28 - 2`),
                    # sizing peak VRAM (~30 B/node incl. dict + bucket scratch) so Zero-Copy GPU sort fits cleanly.
                    max_28b_alloc = (1 << 28) - 2
                    max_28b_native = 266_500_000
                    zc_b_per_node = 30 if (len(kernels) >= 21) else 28
                    _ht_target_slots = min(1 << 29, max(1 << 18, int(eff_max_s2) * 2))
                    ht_pow = min(29, max(18, (_ht_target_slots - 1).bit_length()))
                    while ht_pow > 18:
                        ht_bytes = (1 << ht_pow) * 8
                        if ht_bytes <= int(safe_vram * 0.56):
                            max_fit_p = int((1 << ht_pow) * 0.62)
                            rem_vram = max(0, int(safe_vram) - ht_bytes - (460 << 20))
                            max_n_by_mem = rem_vram // zc_b_per_node
                            cand_n = min(eff_max_s2, max_fit_p, max_n_by_mem, max_28b_native)
                            if ht_pow == 29 and cand_n <= int((1 << 28) * 0.62):
                                ht_pow -= 1
                                continue
                            if (1 << (ht_pow - 1)) * 0.60 >= cand_n * 1.02:
                                ht_pow -= 1
                                continue
                            break
                        ht_pow -= 1
                    ht_cap = 1 << ht_pow
                    max_fit = int(ht_cap * 0.62)
                    rem_vram = max(0, int(safe_vram) - ht_cap * 8 - (460 << 20))
                    max_n_native = max(50_000, min(eff_max_s2, max_fit, rem_vram // zc_b_per_node, max_28b_native))
                    dict_margin = min(1_572_864, max(131_072, max_n_native // 12))
                    dict_alloc = min(max_28b_alloc, max_n_native + dict_margin)
                    if max_n_native >= dict_alloc - 131_072:
                        max_n_native = max(50_000, dict_alloc - 131_072)
                    n_0 = len(s0)
                    if n_0 >= max_n_native:
                        max_n_native = min(max_28b_alloc - 4096, n_0 + 1024)
                        dict_alloc = min(max_28b_alloc, max_n_native + 4096)

                    ht_gpu = dict_vals = dict_meta = d_count = s1_gpu = None
                    dict_vals_h = dict_meta_h = pool_gpu = cost_gpu = pool_didx_h = pool_didx_gpu = None
                    y_arr = yc_arr = pivots_gpu = best_gpu = topk_gpu = rem_slots_gpu = None
                    dense_y_g = dense_yc_g = dense_best_g = near_best_g = near_rem_g = None
                    tp_vals_g = tp_mvals_g = tp_mcost_g = tp_best_g = tp_rem_g = None
                    tp_vals_res_g = top_hubs_g = back_t_g = back_mv_g = back_mc_g = back_best_g = None
                    hb_t_g = hb_mv_g = hb_mc_g = ht_bk_g = ht_bs_g = b_vals_g = b_meta_g = b_cnt_g = meet_best_g = None
                    _t_k0 = time.perf_counter()
                    _ev_dt = {}
                    _ev_cnt = {}
                    _emit_gpu_event(
                        "probe_init", dev_id,
                        max_s2=int(eff_max_s2), safe_vram_mb=round(safe_vram / (1024 * 1024), 1),
                        ht_pow=int(ht_pow), max_n_native=int(max_n_native), dict_alloc=int(dict_alloc),
                        n_queries=sum(len(q[2]) for q in target_queries), n_tgts=len(target_queries),
                    )
                    try:
                        ht_gpu = cp.zeros(ht_cap, dtype=cp.uint64)
                        ht_mask = np.uint64(ht_cap - 1)
                        dict_vals = cp.zeros(dict_alloc, dtype=cp.uint64)
                        dict_meta = cp.zeros(dict_alloc, dtype=cp.uint64)
                        dict_vals[:n_0] = s0_gpu
                        seed_sentinels = np.array(
                            [(0xFFFFFFF << 36) | (0xFFFFFFF << 8) | (3 << 6) | (c0 & 0x3F) for c0 in s0_costs],
                            dtype=np.uint64,
                        )
                        dict_meta[:n_0] = cp.asarray(seed_sentinels)
                        d_count = cp.asarray(np.array([n_0], dtype=np.uint32))
                        blk = 256
                        s0_costs_g = cp.asarray(np.array(s0_costs, dtype=np.uint8))
                        k_ins(((n_0 + blk - 1) // blk,), (blk,), (s0_gpu, s0_costs_g, np.uint32(n_0), ht_gpu, ht_mask, np.uint32(shift)))

                        def _expand_bfs(a_s: int, a_e: int, b_s: int, b_e: int, same_s: int, max_c: int, cap_n: int, md: int = 1) -> int:
                            cur_c = int(d_count.item())
                            guard_m = min(131_072, max(1024, dict_alloc - max_n_native))
                            stop_t = min(max_n_native, cap_n, dict_alloc - guard_m)
                            if cur_c >= stop_t or a_e <= a_s or b_e <= b_s:
                                return cur_c
                            na_t = a_e - a_s
                            nb_t = b_e - b_s
                            rem_e = max(1, stop_t - cur_c)
                            est_p = (na_t * (na_t + 1) // 2) if same_s else (na_t * nb_t)
                            a_step = max(1, min(na_t, est_p // max(1, rem_e * 8))) if est_p > rem_e * 10 else 1
                            a_off = (y_shard_offset % a_step) if (a_step > 1) else 0
                            a_cnt = ((a_e - (a_s + a_off) + a_step - 1) // a_step) if (a_s + a_off < a_e) else 0
                            ak = 0
                            while ak < a_cnt and cur_c < stop_t and cur_c < (dict_alloc - guard_m):
                                chunk_a = min(a_cnt - ak, max(1, 48_000_000 // max(1, nb_t)))
                                if chunk_a == 1 and nb_t > 48_000_000:
                                    ia_one = a_s + a_off + ak * a_step
                                    for bo in range(b_s, b_e, 48_000_000):
                                        if cur_c >= stop_t or cur_c >= (dict_alloc - guard_m):
                                            break
                                        nb_s = min(48_000_000, b_e - bo)
                                        k_bfs(
                                            ((nb_s + blk - 1) // blk,), (blk,),
                                            (
                                                dict_vals, dict_meta, d_count,
                                                np.uint32(stop_t), np.uint32(dict_alloc),
                                                np.uint32(ia_one), np.uint32(1), np.uint32(1), np.uint32(0),
                                                np.uint32(bo), np.uint32(nb_s), np.uint32(same_s),
                                                np.uint32(max_c), np.uint32(md),
                                                np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift),
                                            ),
                                        )
                                        cur_c = int(d_count.item())
                                    ak += 1
                                    continue
                                tot_p = chunk_a * nb_t
                                k_bfs(
                                    ((tot_p + blk - 1) // blk,), (blk,),
                                    (
                                        dict_vals, dict_meta, d_count,
                                        np.uint32(stop_t), np.uint32(dict_alloc),
                                        np.uint32(a_s + a_off + ak * a_step), np.uint32(chunk_a), np.uint32(a_step), np.uint32(0),
                                        np.uint32(b_s), np.uint32(nb_t), np.uint32(same_s),
                                        np.uint32(max_c), np.uint32(md),
                                        np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift),
                                    ),
                                )
                                cur_c = int(d_count.item())
                                ak += chunk_a
                            return cur_c

                        l1_e = _expand_bfs(0, n_bfs_roots, 0, n_bfs_roots, 1, min(1, max_cost_pool), max_n_native)
                        if l1_e <= n_0:
                            # If pure-seed c=0 yielded no L1 (e.g., all non-seed roots have c>=1), retry at min(3, max_cost_pool)
                            if any(c > 0 for c in s0_costs[:n_bfs_roots]):
                                l1_e = _expand_bfs(0, n_bfs_roots, 0, n_bfs_roots, 1, min(3, max_cost_pool), max_n_native)
                            if l1_e <= n_0:
                                return {}
                        s1_gpu = cp.ascontiguousarray(dict_vals[n_0:l1_e])
                        # Cross non-zero-cost committed/anchor/extreme hubs cleanly while preserving exact true costs in dict_meta & ht_gpu
                        l1_hub_e = l1_e
                        has_hub_roots = any(c > 0 for c in s0_costs[:n_bfs_roots])
                        if has_hub_roots and max_cost_pool >= 2 and l1_e < max_n_native:
                            hub_cap = min(max_n_native, max(65_536, int(max_n_native * 0.10)))
                            l1_hub_e = _expand_bfs(0, n_bfs_roots, 0, n_bfs_roots, 1, min(10, max_cost_pool + 6), hub_cap)
                            if n_0 > n_bfs_roots and l1_hub_e < max_n_native:
                                hi_hub_cap = min(max_n_native, max(131_072, int(max_n_native * 0.16)))
                                l1_hub_e = _expand_bfs(n_bfs_roots, n_0, 0, n_bfs_roots, 0, min(14, max_cost_pool + 10), hi_hub_cap)
                        eff_l1 = l1_hub_e if (has_hub_roots and l1_hub_e > l1_e + 16) else l1_e
                        l1_cross_top = min(eff_l1, n_0 + 24_576)
                        c_l2 = min(12, max_cost_pool + 8) if has_hub_roots else min(2, max_cost_pool)
                        c_l3 = min(14, max_cost_pool + 10) if has_hub_roots else 3
                        c_l4 = min(15, max_cost_pool + 11) if has_hub_roots else 4
                        c_l5 = min(16, max_cost_pool + 12) if has_hub_roots else 5
                        c_l6 = min(18, max_cost_pool + 13) if has_hub_roots else 6
                        l2_e = _expand_bfs(n_0, eff_l1, 0, n_bfs_roots, 0, c_l2, max_n_native)
                        l3_e = l2_e
                        if max_cost_pool >= 3 and l3_e < max_n_native:
                            _expand_bfs(n_0, l1_cross_top, n_0, l1_cross_top, 1, c_l3, int(max_n_native * 0.50))
                            l3_e = _expand_bfs(eff_l1, l2_e, 0, n_bfs_roots, 0, c_l3, int(max_n_native * 0.72))
                        l4_e = l3_e
                        if max_cost_pool >= 4 and l4_e < max_n_native:
                            _expand_bfs(eff_l1, l2_e, n_0, l1_cross_top, 0, c_l4, int(max_n_native * 0.88))
                            l4_e = _expand_bfs(l2_e, l3_e, 0, n_bfs_roots, 0, c_l4, max_n_native)
                        l5_e = l4_e
                        if max_cost_pool >= 5 and l4_e < max_n_native:
                            l5_e = _expand_bfs(l2_e, l3_e, n_0, l1_cross_top, 0, c_l5, int(max_n_native * 0.92))
                            if l5_e < max_n_native:
                                l5_e = _expand_bfs(l3_e, l4_e, 0, n_bfs_roots, 0, c_l5, max_n_native)
                        l6_top = l5_e
                        if max_cost_pool >= 6 and l5_e < max_n_native:
                            l6_top = _expand_bfs(l2_e, l3_e, n_0, l2_e, 0, c_l6, int(max_n_native * 0.94))
                            if l6_top < max_n_native:
                                l6_top = _expand_bfs(l3_e, l4_e, n_0, l1_cross_top, 0, c_l6, max_n_native)
                            if l6_top < max_n_native:
                                l6_top = _expand_bfs(l4_e, l5_e, 0, n_bfs_roots, 0, c_l6, max_n_native)
                        if max_cost_pool >= 5 and l6_top < int(max_n_native * 0.92) and l5_e > l4_e:
                            l6_top = _expand_bfs(l4_e, l5_e, n_0, l1_cross_top, 0, min(20, c_l6 + 2), max_n_native)
                            if l6_top < int(max_n_native * 0.92) and l6_top > l5_e:
                                _expand_bfs(l5_e, l6_top, 0, n_bfs_roots, 0, min(20, c_l6 + 2), max_n_native)

                        n_dict = min(int(d_count.item()), dict_alloc)
                        d_count = None
                        _ev_dt["bfs"] = time.perf_counter() - _t_k0
                        _emit_gpu_event(
                            "probe_bfs", dev_id,
                            n_dict=n_dict, ht_pow=int(ht_pow),
                            load_pct=round(100.0 * n_dict / float(1 << ht_pow), 1),
                            dt_s=round(_ev_dt["bfs"], 4),
                        )
                        # Record BFS peak VRAM and select Zero-Copy GPU metadata when free VRAM permits
                        # (avoids >2.5 GB Host<->GPU PCIe DMA per wave), else offload metadata to Host RAM.
                        _record_gpu_peak_stats(dev_id, n_dict, 0, cp)
                        is_real_cupy = getattr(type(dict_vals), "__module__", "").startswith("cupy")
                        ht_bytes_cur = (1 << ht_pow) * 8
                        dict_bytes_cur = int(dict_alloc) * 16
                        avail_zc = max(0, int(safe_vram) - ht_bytes_cur - dict_bytes_cur)
                        k_bhist_s = kernels[19] if len(kernels) >= 21 else None
                        k_bscat_s = kernels[20] if len(kernels) >= 21 else None
                        zc_headroom = (320 << 20) if (k_bhist_s is not None and k_bscat_s is not None) else (680 << 20)
                        use_zero_copy = bool(is_real_cupy and avail_zc >= int(n_dict) * 13 + zc_headroom)
                        sort_bmax = 4_500_000 if n_dict >= 180_000_000 else 6_000_000
                        _t_sort0 = time.perf_counter()
                        try:
                            cp.get_default_memory_pool().free_all_blocks()
                        except Exception:
                            pass

                        def _release_dict_vals() -> None:
                            nonlocal dict_vals
                            dict_vals = None
                            try:
                                cp.get_default_memory_pool().free_all_blocks()
                            except Exception:
                                pass

                        if use_zero_copy:
                            pool_gpu, cost_gpu, pool_didx_gpu = _bucketed_sort_dict(
                                cp, dict_vals, None, None, n_dict,
                                bucket_max=sort_bmax, zero_copy_meta_gpu=dict_meta,
                                k_hist=k_bhist_s, k_scatter=k_bscat_s, release_vals_cb=_release_dict_vals,
                            )
                            _release_dict_vals()
                        else:
                            dict_vals_h = cp.asnumpy(dict_vals[:n_dict])
                            dict_meta_h = cp.asnumpy(dict_meta[:n_dict])
                            dict_meta = None
                            try:
                                cp.get_default_memory_pool().free_all_blocks()
                            except Exception:
                                pass
                            pool_gpu, cost_gpu, pool_didx_h = _bucketed_sort_dict(
                                cp, dict_vals, dict_vals_h, dict_meta_h, n_dict, bucket_max=sort_bmax,
                                k_hist=k_bhist_s, k_scatter=k_bscat_s, release_vals_cb=_release_dict_vals,
                            )
                            dict_vals = None
                        _record_gpu_peak_stats(dev_id, n_dict, 0, cp)
                        n_pool = int(len(pool_gpu))
                        if n_pool == 0:
                            return {}
                        try:
                            cp.get_default_memory_pool().free_all_blocks()
                        except Exception:
                            pass

                        _ev_dt["sort"] = time.perf_counter() - _t_sort0
                        _t_y0 = time.perf_counter()
                        y_arr, yc_arr = _build_y_bank(
                            cp, pool_gpu, cost_gpu, s0_gpu, s1_gpu, eff_max_y, y_shard_offset, sh_u, tag_mask,
                            s0_costs_gpu=s0_costs_g,
                        )
                        del s0_costs_g
                        n_y = int(len(y_arr))
                        _ev_dt["y_bank"] = time.perf_counter() - _t_y0
                        if _GPU_AUDIT_HOOK is not None:
                            _v_free_mb = 0.0
                            if callable(mem_info_fn):
                                try:
                                    _v_free_mb = round(mem_info_fn()[0] / (1024 * 1024), 1)
                                except Exception:
                                    pass
                            _emit_gpu_event(
                                "probe_sort_y", dev_id,
                                zero_copy=bool(use_zero_copy), n_pool=n_pool, n_y=n_y,
                                dt_sort_s=round(_ev_dt["sort"], 4), dt_y_s=round(_ev_dt["y_bank"], 4),
                                free_mb=_v_free_mb,
                            )
                        if n_y == 0:
                            return {}

                        piv_step = max(1, (n_pool + 65535) // 65536)
                        pivots_gpu = cp.ascontiguousarray(pool_gpu[::piv_step][:65536])
                        n_piv = int(len(pivots_gpu))

                        memo_didx: dict[int, tuple[int, int, int, int]] = {}
                        memo_val_recs: dict[int, Optional[list[tuple[str, int, int, int]]]] = {}

                        def _reconstruct_batch(vals_req: list[int]) -> None:
                            pend_v = sorted({int(v) for v in vals_req if int(v) > 0 and int(v) not in memo_val_recs})
                            if not pend_v:
                                return
                            v_arr = cp.asarray(np.array(pend_v, dtype=np.uint64))
                            pos_v = cp.clip(cp.searchsorted(pool_gpu, v_arr), 0, n_pool - 1)
                            fv = cp.asnumpy(pool_gpu[pos_v])
                            if pool_didx_gpu is not None:
                                fd = cp.asnumpy(pool_didx_gpu[pos_v])
                            else:
                                pos_h = cp.asnumpy(pos_v)
                                fd = pool_didx_h[pos_h]
                            val_to_didx: dict[int, int] = {}
                            frontier: set[int] = set()
                            for orig_v, got_v, d_i in zip(pend_v, fv, fd):
                                if int(got_v) == orig_v:
                                    di = int(d_i)
                                    val_to_didx[orig_v] = di
                                    if di not in memo_didx:
                                        frontier.add(di)
                                else:
                                    memo_val_recs[orig_v] = None
                            for _ in range(14):
                                fetch = sorted(di for di in frontier if di not in memo_didx and 0 <= di < n_dict)
                                if not fetch:
                                    break
                                if pool_didx_gpu is not None:
                                    fetch_non0: list[int] = []
                                    for di in fetch:
                                        if di < n_0:
                                            memo_didx[di] = (int(s0[di]), -1, -1, -1)
                                        else:
                                            fetch_non0.append(di)
                                    if not fetch_non0:
                                        frontier = set()
                                        break
                                    f_idx_g = cp.asarray(np.array(fetch_non0, dtype=np.uint32))
                                    f_m = cp.asnumpy(dict_meta[f_idx_g])
                                    f_v = cp.asnumpy(dict_vals[f_idx_g]) if dict_vals is not None else None
                                    next_f: set[int] = set()
                                    for idx_r, (di, dm) in enumerate(zip(fetch_non0, f_m)):
                                        dv_i = int(f_v[idx_r]) if f_v is not None else -1
                                        dm_i = int(dm)
                                        pa = (dm_i >> 36) & 0xFFFFFFF
                                        pb = (dm_i >> 8) & 0xFFFFFFF
                                        opc = (dm_i >> 6) & 3
                                        if pa == 0xFFFFFFF or (dv_i >= 0 and dv_i in s0_set):
                                            if dv_i >= 0:
                                                memo_didx[di] = (dv_i, -1, -1, -1)
                                        else:
                                            memo_didx[di] = (dv_i, pa, pb, opc)
                                            if pa not in memo_didx:
                                                next_f.add(pa)
                                            if pb not in memo_didx:
                                                next_f.add(pb)
                                else:
                                    f_v = dict_vals_h[fetch]
                                    f_m = dict_meta_h[fetch]
                                    next_f = set()
                                    for di, dv, dm in zip(fetch, f_v, f_m):
                                        dv_i = int(dv); dm_i = int(dm)
                                        pa = (dm_i >> 36) & 0xFFFFFFF
                                        pb = (dm_i >> 8) & 0xFFFFFFF
                                        opc = (dm_i >> 6) & 3
                                        if di < n_0 or pa == 0xFFFFFFF or dv_i in s0_set:
                                            memo_didx[di] = (dv_i, -1, -1, -1)
                                        else:
                                            memo_didx[di] = (dv_i, pa, pb, opc)
                                            if pa not in memo_didx:
                                                next_f.add(pa)
                                            if pb not in memo_didx:
                                                next_f.add(pb)
                                frontier = next_f

                            def _trace_d(di: int, seen_l: set[int], vis_stk: set[int], out_l: list[tuple[str, int, int, int]]) -> bool:
                                node = memo_didx.get(di)
                                if node is None:
                                    return False
                                dv_i, pa, pb, opc = node
                                if pa < 0 or (dv_i >= 0 and dv_i in s0_set):
                                    return True
                                if dv_i >= 0 and dv_i in seen_l:
                                    return True
                                if di in vis_stk or len(vis_stk) > 24:
                                    return False
                                vis_stk.add(di)
                                if not (_trace_d(pa, seen_l, vis_stk, out_l) and _trace_d(pb, seen_l, vis_stk, out_l)):
                                    vis_stk.remove(di)
                                    return False
                                vis_stk.remove(di)
                                va_i = memo_didx[pa][0]
                                vb_i = memo_didx[pb][0]
                                op_s = _M_OP_STR[opc]
                                calc_v = apply_op(op_s, va_i, vb_i, vl)
                                if calc_v is None or (dv_i >= 0 and calc_v != dv_i):
                                    return False
                                if dv_i < 0:
                                    memo_didx[di] = (calc_v, pa, pb, opc)
                                if calc_v in s0_set or calc_v in seen_l:
                                    return True
                                seen_l.add(calc_v)
                                out_l.append((op_s, va_i, vb_i, calc_v))
                                return True

                            for orig_v, di in val_to_didx.items():
                                if orig_v in s0_set:
                                    memo_val_recs[orig_v] = []
                                else:
                                    st_out: list[tuple[str, int, int, int]] = []
                                    ok_t = _trace_d(di, set(s0_set), set(), st_out) and (memo_didx.get(di, (-1,))[0] == orig_v)
                                    memo_val_recs[orig_v] = st_out if ok_t else None
                            _trace_d = None

                        flat_q: list[tuple[int, int, int, int, int]] = []
                        for ti, (_, _, qlist) in enumerate(target_queries):
                            for qv, bc, bop, bn in qlist:
                                if 0 < qv <= vl:
                                    flat_q.append((qv, ti, bc, bop, bn))
                        if not flat_q:
                            return {}

                        n_q_all = len(flat_q)
                        n_tgt_q = len(target_queries)
                        best_init = np.array([(min(255, int(cq[1])) << 56) | 0x00FFFFFFFFFFFFFF for cq in target_queries], dtype=np.uint64)
                        best_gpu = cp.asarray(best_init)
                        sentinel_fill = np.uint64((99 << 56) | 0x00FFFFFFFFFFFFFF)
                        topk_gpu = cp.asarray(np.full(n_tgt_q * 32, sentinel_fill, dtype=np.uint64)) if out_topk is not None else 0
                        max_rem_bits = min(56, max(24, vl.bit_length() - 3))
                        rem_slots_gpu = cp.asarray(np.full(n_tgt_q * 64, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)) if enable_stage2 else 0

                        def _run_probe_pass(qv_g, qt_g, qbc_g, nq_c: int, out_best_g, topk_g=0, rem_g=0, coll_rem: int = 0, rad_override: Optional[int] = None, y_arr_override=None, yc_arr_override=None):
                            use_y_arr = y_arr if y_arr_override is None else y_arr_override
                            use_yc_arr = yc_arr if yc_arr_override is None else yc_arr_override
                            use_ny = int(len(use_y_arr))
                            use_rad = max(1, min(63, int(eff_off_rad if rad_override is None else rad_override)))
                            k_dir(((nq_c + blk - 1) // blk,), (blk,), (qv_g, qt_g, qbc_g, np.uint32(nq_c), ht_gpu, ht_mask, np.uint32(shift), out_best_g))
                            nl1 = int(len(s1_gpu))
                            if nl1 > 0:
                                tot_l1 = nq_c * nl1
                                k_l1(((tot_l1 + blk - 1) // blk,), (blk,), (qv_g, qt_g, qbc_g, np.uint32(nq_c), s1_gpu, np.uint32(nl1), np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift), out_best_g))
                            q_chunk = max(1, min(nq_c, 48_000_000 // max(1, use_ny)))
                            for q_off in range(0, nq_c, q_chunk):
                                qc = min(q_chunk, nq_c - q_off)
                                tot_xy = qc * use_ny
                                grid_xy = ((tot_xy + blk - 1) // blk,)
                                k_yj(grid_xy, (blk,), (qv_g, qt_g, qbc_g, np.uint32(q_off), np.uint32(qc), use_y_arr, use_yc_arr, np.uint32(use_ny), np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift), out_best_g))
                                k_sq(grid_xy, (blk,), (qv_g, qt_g, qbc_g, np.uint32(q_off), np.uint32(qc), use_y_arr, use_yc_arr, np.uint32(use_ny), np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift), out_best_g))
                                k_xytr(
                                    grid_xy, (blk,),
                                    (
                                        qv_g, qt_g, qbc_g, np.uint32(q_off), np.uint32(qc),
                                        pool_gpu, cost_gpu, np.uint32(n_pool),
                                        pivots_gpu, np.uint32(n_piv), np.uint32(piv_step),
                                        use_y_arr, use_yc_arr, np.uint32(use_ny),
                                        np.uint64(vl), np.int32(use_rad),
                                        np.uint32(max_rem_bits), np.uint32(coll_rem),
                                        ht_gpu, ht_mask, np.uint32(shift),
                                        out_best_g, topk_g, rem_g,
                                    ),
                                )
                            try:
                                cp.cuda.Stream.null.synchronize()
                            except Exception:
                                pass

                        def _extract_topk_pks(topk_arr_h, q_specs):
                            n_rows_t = len(q_specs)
                            if n_rows_t == 0:
                                return []
                            tk_arr = np.asarray(topk_arr_h, dtype=np.uint64).reshape(n_rows_t, 32)
                            tk_gates = np.array([min(98, int(cq[1]) + 4) for cq in q_specs], dtype=np.uint64)
                            tk_ok = (
                                (tk_arr != np.uint64(sentinel_fill))
                                & ((tk_arr & np.uint64(0x00FFFFFFFFFFFFFF)) != np.uint64(0x00FFFFFFFFFFFFFF))
                                & (((tk_arr >> np.uint64(56)) & np.uint64(0xFF)) < tk_gates[:, None])
                            )
                            tk_rows, tk_cols = np.nonzero(tk_ok)
                            if len(tk_rows) == 0:
                                return []
                            by_row_tk: dict[int, list[int]] = defaultdict(list)
                            for r_tk, c_tk in zip(tk_rows.tolist(), tk_cols.tolist()):
                                by_row_tk[r_tk].append(int(tk_arr[r_tk, c_tk]))
                            out_pks = []
                            for ti_r, row_pks in by_row_tk.items():
                                tv_r_k = q_specs[ti_r][0]
                                gate_t_r = int(tk_gates[ti_r])
                                if gate_t_r < 18 and len(row_pks) > 8:
                                    row_pks.sort(key=lambda pk_v: (pk_v >> 56) & 0xFF)
                                    row_pks = row_pks[:8]
                                for pk_v in row_pks:
                                    out_pks.append((pk_v, tv_r_k, gate_t_r, []))
                            return out_pks

                        def _decode_pk_batch(pk_tuples: list[tuple[int, int, int, list[tuple[str, int, int, int]]]], src_fq: list[tuple[int, int, int, int, int]], src_y_arr=None):
                            # pk_tuples elements: (pk, tv_override_or_None, cap_gate, prefix_steps)
                            y_src = y_arr if src_y_arr is None else src_y_arr
                            raw_dec = []
                            y_idxs: set[int] = set()
                            s1_idxs: set[int] = set()
                            for pk, tv_ov, gate_c, pref_st in pk_tuples:
                                tc = (pk >> 56) & 0xFF
                                if tc >= gate_c or (pk & 0x00FFFFFFFFFFFFFF) == 0x00FFFFFFFFFFFFFF:
                                    continue
                                qi = (pk >> 40) & 0xFFFF
                                yi = (pk >> 12) & 0xFFFFFFF
                                off_b = (pk >> 4) & 0xFF
                                qop = pk & 0xF
                                if qi >= len(src_fq):
                                    continue
                                qv, ti_f, _, bop, bn = src_fq[qi]
                                raw_dec.append((pk, tv_ov if tv_ov is not None else target_queries[ti_f][0], gate_c, pref_st, qv, bop, bn, yi, off_b, qop))
                                if qop != 0:
                                    if off_b == 116:
                                        s1_idxs.add(yi)
                                    else:
                                        y_idxs.add(yi)
                            y_lookup: dict[int, int] = {}
                            if y_idxs:
                                y_list = sorted(i for i in y_idxs if 0 <= i < int(len(y_src)))
                                if y_list:
                                    yv_host = cp.asnumpy(y_src[cp.asarray(np.array(y_list, dtype=np.int64))])
                                    y_lookup = {idx_y: int(val_y) for idx_y, val_y in zip(y_list, yv_host)}
                            s1_lookup: dict[int, int] = {}
                            if s1_idxs:
                                s1_list = sorted(i for i in s1_idxs if 0 <= i < len(s1_gpu))
                                if s1_list:
                                    sv_host = cp.asnumpy(s1_gpu[cp.asarray(np.array(s1_list, dtype=np.int64))])
                                    s1_lookup = {idx_s: int(val_s) for idx_s, val_s in zip(s1_list, sv_host)}
                            xy_queries = []
                            for r_i, (_, _, _, _, qv, _, _, yi, off_b, qop) in enumerate(raw_dec):
                                if qop != 0 and off_b not in (116, 117, 118):
                                    yv_u = y_lookup.get(yi, 0)
                                    if yv_u > 1:
                                        signed_off = (off_b - 256 - 16) if off_b >= 200 else (off_b - 16)
                                        xy_queries.append((r_i, qv // yv_u, signed_off))
                            x_lookup: dict[int, int] = {}
                            if xy_queries:
                                bi_h = cp.asnumpy(cp.searchsorted(pool_gpu, cp.asarray(np.array([item[1] for item in xy_queries], dtype=np.uint64))))
                                c_pidx: list[int] = []
                                v_map: list[tuple[int, int]] = []
                                for k_i, (r_i, _, off_s) in enumerate(xy_queries):
                                    pidx = int(bi_h[k_i]) + off_s
                                    if 0 <= pidx < n_pool:
                                        v_map.append((r_i, len(c_pidx)))
                                        c_pidx.append(pidx)
                                if c_pidx:
                                    psel = cp.asnumpy(pool_gpu[cp.asarray(np.array(c_pidx, dtype=np.int64))])
                                    for r_i, pk_k in v_map:
                                        x_lookup[r_i] = int(psel[pk_k])

                            expanded = []
                            all_parts: list[int] = []
                            for r_i, (_, tv_out, gate_c, pref_st, qv, bop, bn, yi, off_b, qop) in enumerate(raw_dec):
                                yv_h = s1_lookup.get(yi, 0) if off_b == 116 else y_lookup.get(yi, 0)
                                xv_h = x_lookup.get(r_i, 0)
                                pt = _expand_hit_parts_and_tail(qv, yv_h, xv_h, off_b, qop, vl)
                                if pt is not None:
                                    parts, tails = pt
                                    expanded.append((tv_out, gate_c, pref_st, qv, bop, bn, parts, tails))
                                    all_parts.extend(parts)
                            _reconstruct_batch(all_parts)

                            decoded_recs: list[tuple[int, list[tuple[str, int, int, int]]]] = []
                            for tv_out, gate_c, pref_st, qv, bop, bn, parts, tails in expanded:
                                steps_q: list[tuple[str, int, int, int]] = []
                                seen_w = set(s0_set)
                                ok_r = True
                                for st in pref_st:
                                    if st[3] not in seen_w:
                                        seen_w.add(st[3])
                                        steps_q.append(st)
                                for vp in parts:
                                    rp = memo_val_recs.get(vp)
                                    if rp is None:
                                        ok_r = False
                                        break
                                    for st in rp:
                                        if st[3] not in seen_w:
                                            seen_w.add(st[3])
                                            steps_q.append(st)
                                if not ok_r:
                                    continue
                                for st in tails:
                                    if st[3] not in seen_w:
                                        seen_w.add(st[3])
                                        steps_q.append(st)
                                be = None
                                if bop != 0 and not pref_st and tv_out not in seen_w:
                                    be = _bop_tail_edge(bop, bn, qv, tv_out)
                                    if be is not None and be[3] not in seen_w:
                                        steps_q.append(be)
                                        seen_w.add(be[3])
                                if tv_out in seen_w and len(steps_q) < gate_c:
                                    # `_reconstruct_batch` already verified every dict step; verify spliced prefix & tails cleanly
                                    tail_chk = list(tails)
                                    if bop != 0 and not pref_st and be is not None and be in steps_q:
                                        tail_chk.append(be)
                                    chk_edges = (list(pref_st) + tail_chk) if pref_st else tail_chk
                                    if all(apply_op(st[0], st[1], st[2], vl) == st[3] for st in chk_edges):
                                        decoded_recs.append((tv_out, steps_q))
                            return decoded_recs

                        results: dict[int, tuple[int, list[tuple[str, int, int, int]]]] = {}
                        # Dense Low-Cost Exact Join (`k_mitm_y_join` across ALL cost<=5 nodes up to 524k on raw bop==0 core queries)
                        _t_dense0 = time.perf_counter()
                        try:
                            core_fq = [it for it in flat_q if it[3] == 0 and it[0] > 1]
                            if core_fq and n_pool >= 16:
                                n_low_d = 327_680
                                max_dy_cap = 524_288
                                if n_pool <= 1_000_000 or not callable(getattr(cp, "concatenate", None)):
                                    le5_idx_g = cp.where(cost_gpu <= 5)[0]
                                    if len(le5_idx_g) > max_dy_cap and callable(getattr(cp, "concatenate", None)):
                                        rem_hi_d = max_dy_cap - n_low_d
                                        hi_tail_g = le5_idx_g[n_low_d:]
                                        stride_d = max(1, int(len(hi_tail_g)) // rem_hi_d)
                                        dense_idx_g = cp.concatenate([le5_idx_g[:n_low_d], hi_tail_g[::stride_d][:rem_hi_d]])
                                        del hi_tail_g
                                    else:
                                        dense_idx_g = le5_idx_g[:max_dy_cap]
                                    del le5_idx_g
                                else:
                                    # Scan in bounded 4M chunks to avoid a 266M*8B (2.1GB) cp.where cumsum spike
                                    low_parts = []
                                    low_got = 0
                                    scan_end = 0
                                    for c_off in range(0, n_pool, 4_000_000):
                                        c_end = min(n_pool, c_off + 4_000_000)
                                        loc_le5 = cp.where(cost_gpu[c_off:c_end] <= 5)[0]
                                        if len(loc_le5) > 0:
                                            take = min(int(len(loc_le5)), n_low_d - low_got)
                                            low_parts.append(loc_le5[:take] + c_off)
                                            low_got += take
                                        del loc_le5
                                        scan_end = c_end
                                        if low_got >= n_low_d:
                                            break
                                    if scan_end < n_pool and low_got < max_dy_cap:
                                        rem_hi_d = max_dy_cap - low_got
                                        stride_tail = max(1, (n_pool - scan_end) // 600_000)
                                        tail_loc = cp.where(cost_gpu[scan_end::stride_tail] <= 5)[0]
                                        if len(tail_loc) > 0:
                                            t_step = max(1, int(len(tail_loc)) // rem_hi_d)
                                            low_parts.append((tail_loc[::t_step][:rem_hi_d] * stride_tail) + scan_end)
                                        del tail_loc
                                    dense_idx_g = (
                                        low_parts[0] if len(low_parts) == 1
                                        else (cp.concatenate(low_parts) if low_parts else cp.empty(0, dtype=cp.int64))
                                    )
                                    low_parts.clear()
                                n_dy = int(len(dense_idx_g))
                                if n_dy > 0:
                                    dense_y_g = cp.ascontiguousarray(pool_gpu[dense_idx_g])
                                    dense_yc_g = cp.ascontiguousarray(cost_gpu[dense_idx_g])
                                    del dense_idx_g
                                    core_sub = core_fq[:256]
                                    nc_q = len(core_sub)
                                    cq_v_g = cp.asarray(np.array([x[0] for x in core_sub], dtype=np.uint64))
                                    cq_t_g = cp.asarray(np.array([x[1] for x in core_sub], dtype=np.uint32))
                                    cq_b_g = cp.asarray(np.array([x[2] for x in core_sub], dtype=np.uint8))
                                    dense_best_g = cp.asarray(best_init.copy())
                                    dq_chunk = max(1, min(nc_q, 48_000_000 // max(1, n_dy)))
                                    for d_off in range(0, nc_q, dq_chunk):
                                        d_qc = min(dq_chunk, nc_q - d_off)
                                        d_tot = d_qc * n_dy
                                        k_yj(((d_tot + blk - 1) // blk,), (blk,), (cq_v_g, cq_t_g, cq_b_g, np.uint32(d_off), np.uint32(d_qc), dense_y_g, dense_yc_g, np.uint32(n_dy), np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift), dense_best_g))
                                    db_h = cp.asnumpy(dense_best_g)
                                    d_pks = [(int(db_h[ti]), None, c_cap, []) for ti, (_, c_cap, _) in enumerate(target_queries)]
                                    for tv_r, st_r in _decode_pk_batch(d_pks, core_sub, src_y_arr=dense_y_g):
                                        prev_r = results.get(tv_r)
                                        if prev_r is None or len(st_r) < prev_r[0]:
                                            results[tv_r] = (len(st_r), st_r)
                                        if out_topk is not None:
                                            out_topk.setdefault(tv_r, []).append((len(st_r), st_r))
                                    del cq_v_g, cq_t_g, cq_b_g, dense_best_g, dense_y_g, dense_yc_g
                                    dense_best_g = dense_y_g = dense_yc_g = None
                        except Exception as exc:
                            diag_warn("gpu_mitm_k_yj", "Dense cost<=5 join fallback", exc)
                            _clear_exc_chain(exc)
                            dense_y_g = dense_yc_g = dense_best_g = near_best_g = near_rem_g = None
                        _ev_dt["dense"] = time.perf_counter() - _t_dense0
                        _ev_cnt["dense_hits"] = len(results)

                        _ev_dt["s1"] = 0.0
                        _ev_dt["near"] = 0.0
                        _ev_cnt["s1_chunks"] = 0
                        _ev_cnt["near_hits"] = 0
                        s1_rem_chunks: list[tuple] = []
                        near_s2_items: list[tuple[int, int, int, int, list[tuple[str, int, int, int]], list[tuple[str, int, int, int]], bool]] = []
                        if n_y > 65_536 and callable(getattr(cp, "concatenate", None)):
                            _y_sub_step = max(1, (n_y - 1024) // 48_128)
                            y_sub = cp.ascontiguousarray(cp.concatenate([y_arr[:1024], y_arr[1024::_y_sub_step][:48_128]]))
                            yc_sub = cp.ascontiguousarray(cp.concatenate([yc_arr[:1024], yc_arr[1024::_y_sub_step][:48_128]]))
                        else:
                            y_sub = y_arr
                            yc_sub = yc_arr
                        _core_q = [it for it in flat_q if it[3] == 0]
                        _bop_q = sorted((it for it in flat_q if it[3] != 0), key=lambda it: (it[2], it[1]))
                        _pass_chunks: list[tuple[list[tuple[int, int, int, int, int]], object, object, int, int]] = []
                        for _q_off in range(0, len(_core_q), 60_000):
                            _sub = _core_q[_q_off : _q_off + 60_000]
                            _pass_chunks.append((_sub, y_arr, yc_arr, eff_off_rad, len(_sub)))
                        for _q_off in range(0, len(_bop_q), 60_000):
                            _sub = _bop_q[_q_off : _q_off + 60_000]
                            _pass_chunks.append((_sub, y_sub, yc_sub, min(eff_off_rad, 3), 256 if _q_off == 0 else 0))
                        for fq_off_idx, (fq_sub, y_use, yc_use, rad_use, near_cap_q) in enumerate(_pass_chunks):
                            n_q = len(fq_sub)
                            if fq_off_idx > 0:
                                del best_gpu
                                if not isinstance(topk_gpu, int):
                                    del topk_gpu
                                if not isinstance(rem_slots_gpu, int):
                                    del rem_slots_gpu
                                try:
                                    cp.get_default_memory_pool().free_all_blocks()
                                except Exception:
                                    pass
                                cur_b = np.array(
                                    [(min(255, min(int(cq[1]), results[cq[0]][0] if cq[0] in results else int(cq[1]))) << 56) | 0x00FFFFFFFFFFFFFF for cq in target_queries],
                                    dtype=np.uint64,
                                )
                                best_gpu = cp.asarray(cur_b)
                                if out_topk is not None:
                                    topk_gpu = cp.asarray(np.full(n_tgt_q * 32, sentinel_fill, dtype=np.uint64))
                                if enable_stage2:
                                    rem_slots_gpu = cp.asarray(np.full(n_tgt_q * 64, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64))
                            q_vals_g = cp.asarray(np.array([x[0] for x in fq_sub], dtype=np.uint64))
                            q_tidx_g = cp.asarray(np.array([x[1] for x in fq_sub], dtype=np.uint32))
                            q_basec_g = cp.asarray(np.array([x[2] for x in fq_sub], dtype=np.uint8))
                            _t_s1c0 = time.perf_counter()
                            _run_probe_pass(
                                q_vals_g, q_tidx_g, q_basec_g, n_q, best_gpu, topk_gpu, rem_slots_gpu,
                                1 if enable_stage2 else 0, rad_override=rad_use, y_arr_override=y_use, yc_arr_override=yc_use,
                            )
                            _ev_dt["s1"] += time.perf_counter() - _t_s1c0
                            _ev_cnt["s1_chunks"] += max(1, (n_q + max(1, min(n_q, 48_000_000 // max(1, int(len(y_use))))) - 1) // max(1, min(n_q, 48_000_000 // max(1, int(len(y_use))))))
                            _t_nr0 = time.perf_counter()
                            n_q_near = min(n_q, near_cap_q)
                            if k_near is not None and n_pool >= 16 and n_q_near > 0:
                                try:
                                    near_best_g = cp.asarray(np.full(n_tgt_q * 8, sentinel_fill, dtype=np.uint64))
                                    near_rem_g = cp.asarray(np.full(n_tgt_q * 16, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)) if enable_stage2 else 0
                                    k_near(
                                        ((((n_q_near * 32) + blk - 1) // blk),), (blk,),
                                        (
                                            q_vals_g, q_tidx_g, q_basec_g, np.uint32(0), np.uint32(n_q_near),
                                            pool_gpu, cost_gpu, np.uint32(n_pool),
                                            pivots_gpu, np.uint32(n_piv), np.uint32(piv_step),
                                            np.uint32(384), np.uint32(max_rem_bits),
                                            ht_gpu, ht_mask, np.uint32(shift),
                                            near_best_g, near_rem_g,
                                        ),
                                    )
                                    nb_h = cp.asnumpy(near_best_g)
                                    nr_h = cp.asnumpy(near_rem_g) if enable_stage2 else ()
                                    del near_best_g
                                    if not isinstance(near_rem_g, int):
                                        del near_rem_g
                                    near_best_g = near_rem_g = None
                                    raw_nb = []
                                    raw_nr = []
                                    near_pis: set[int] = set()
                                    nb_np = np.asarray(nb_h, dtype=np.uint64)
                                    nb_ok = nb_np[(nb_np != np.uint64(sentinel_fill)) & (((nb_np >> np.uint64(58)) & np.uint64(0x3F)) < np.uint64(63))]
                                    for pk_i in nb_ok.tolist():
                                        qi_n = (pk_i >> 42) & 0xFFFF
                                        pidx_n = (pk_i >> 14) & 0xFFFFFFF
                                        sgn_n = pk_i & 1
                                        if qi_n < n_q and pidx_n < n_pool:
                                            raw_nb.append((qi_n, pidx_n, sgn_n))
                                            near_pis.add(pidx_n)
                                    if enable_stage2 and len(nr_h) > 0:
                                        nr_np = np.asarray(nr_h, dtype=np.uint64)
                                        nr_ok = nr_np[nr_np != np.uint64(0xFFFFFFFFFFFFFFFF)]
                                        for rk_i in nr_ok.tolist():
                                            bl_n = (rk_i >> 58) & 0x3F
                                            qi_n = (rk_i >> 42) & 0xFFFF
                                            pidx_n = (rk_i >> 14) & 0xFFFFFFF
                                            sgn_n = rk_i & 1
                                            if qi_n < n_q and pidx_n < n_pool:
                                                raw_nr.append((bl_n, qi_n, pidx_n, sgn_n))
                                                near_pis.add(pidx_n)
                                    if near_pis:
                                        pi_l = sorted(near_pis)
                                        pv_arr = cp.asnumpy(pool_gpu[cp.asarray(np.array(pi_l, dtype=np.int64))])
                                        pi_vmap = {pi_v: int(val_p) for pi_v, val_p in zip(pi_l, pv_arr)}
                                        nb_recs = []
                                        nr_recs = []
                                        near_parts: list[int] = []
                                        for qi_n, pidx_n, sgn_n in raw_nb:
                                            qv_n, ti_n, _, bop_n, bn_n = fq_sub[qi_n]
                                            tv_n, c_cap_n, _ = target_queries[ti_n]
                                            xv_n = pi_vmap.get(pidx_n, 0)
                                            if xv_n <= 1:
                                                continue
                                            rem_n = (qv_n - xv_n) if (sgn_n == 0 and qv_n > xv_n) else ((xv_n - qv_n) if (sgn_n == 1 and xv_n > qv_n) else 0)
                                            if rem_n > 0 and rem_n <= vl:
                                                nb_recs.append((tv_n, c_cap_n, qv_n, bop_n, bn_n, xv_n, rem_n, sgn_n))
                                                near_parts.extend((xv_n, rem_n))
                                        for bl_n, qi_n, pidx_n, sgn_n in raw_nr:
                                            qv_n, ti_n, _, bop_n, bn_n = fq_sub[qi_n]
                                            tv_n, c_cap_n, _ = target_queries[ti_n]
                                            xv_n = pi_vmap.get(pidx_n, 0)
                                            if xv_n <= 1:
                                                continue
                                            rem_n = (qv_n - xv_n) if (sgn_n == 0 and qv_n > xv_n) else ((xv_n - qv_n) if (sgn_n == 1 and xv_n > qv_n) else 0)
                                            if 1 < rem_n < qv_n and rem_n <= vl:
                                                nr_recs.append((bl_n, tv_n, c_cap_n, qv_n, bop_n, bn_n, xv_n, rem_n, sgn_n))
                                                near_parts.append(xv_n)
                                        _reconstruct_batch(near_parts)
                                        for tv_n, c_cap_n, qv_n, bop_n, bn_n, xv_n, rem_n, sgn_n in nb_recs:
                                            rx_n = memo_val_recs.get(xv_n)
                                            rr_n = memo_val_recs.get(rem_n)
                                            if rx_n is None or rr_n is None:
                                                continue
                                            seq_n: list[tuple[str, int, int, int]] = []
                                            seen_n = set(s0_set)
                                            for st in rx_n + rr_n:
                                                if st[3] not in seen_n:
                                                    seen_n.add(st[3])
                                                    seq_n.append(st)
                                            op_n = "+" if sgn_n == 0 else "-"
                                            if qv_n not in seen_n and apply_op(op_n, xv_n, rem_n, vl) == qv_n:
                                                seq_n.append((op_n, xv_n, rem_n, qv_n))
                                                seen_n.add(qv_n)
                                            if bop_n != 0 and tv_n not in seen_n:
                                                be_n = _bop_tail_edge(bop_n, bn_n, qv_n, tv_n)
                                                if be_n is not None and apply_op(be_n[0], be_n[1], be_n[2], vl) == tv_n:
                                                    seq_n.append(be_n)
                                                    seen_n.add(tv_n)
                                            if tv_n in seen_n and len(seq_n) < c_cap_n + (4 if out_topk is not None else 0):
                                                if all(apply_op(s_t[0], s_t[1], s_t[2], vl) == s_t[3] for s_t in seq_n):
                                                    if len(seq_n) < c_cap_n:
                                                        prev_r = results.get(tv_n)
                                                        if prev_r is None or len(seq_n) < prev_r[0]:
                                                            results[tv_n] = (len(seq_n), seq_n)
                                                    if out_topk is not None:
                                                        out_topk.setdefault(tv_n, []).append((len(seq_n), seq_n))
                                        nr_by_t: dict[int, list] = defaultdict(list)
                                        seen_nr_k: set[tuple[int, int]] = set()
                                        for bl_n, tv_n, c_cap_n, qv_n, bop_n, bn_n, xv_n, rem_n, sgn_n in nr_recs:
                                            if (tv_n, rem_n) in seen_nr_k:
                                                continue
                                            rx_n = memo_val_recs.get(xv_n)
                                            if rx_n is None:
                                                continue
                                            op_n = "+" if sgn_n == 0 else "-"
                                            if apply_op(op_n, xv_n, rem_n, vl) != qv_n:
                                                continue
                                            be_n = _bop_tail_edge(bop_n, bn_n, qv_n, tv_n) if bop_n != 0 else None
                                            tail_n = [(op_n, xv_n, rem_n, qv_n)] + ([be_n] if be_n is not None else [])
                                            base_c_n = len(rx_n) + len(tail_n)
                                            gate_cur = min(c_cap_n, results[tv_n][0]) if tv_n in results else c_cap_n
                                            if base_c_n + 2 < gate_cur or (out_topk is not None and base_c_n + 1 < gate_cur + 4):
                                                seen_nr_k.add((tv_n, rem_n))
                                                nr_by_t[tv_n].append((bl_n, base_c_n, tv_n, c_cap_n, rem_n, base_c_n, list(rx_n), tail_n))
                                        for lst_nr in nr_by_t.values():
                                            lst_nr.sort(key=lambda z: (z[0], z[1]))
                                            for _, _, tv_n, c_cap_n, rem_n, base_c_n, pref_nr, tail_nr in lst_nr[:8]:
                                                near_s2_items.append((tv_n, c_cap_n, rem_n, base_c_n, pref_nr, tail_nr, False))
                                except Exception as exc:
                                    diag_warn("gpu_mitm_k_near", "Near-quotient probe fallback", exc)
                                    _clear_exc_chain(exc)
                                    near_best_g = near_rem_g = None
                            del q_vals_g, q_tidx_g, q_basec_g
                            best_host = cp.asnumpy(best_gpu)
                            s1_pk_list = [(int(best_host[ti]), None, c_cap, []) for ti, (_, c_cap, _) in enumerate(target_queries)]
                            for tv_r, st_r in _decode_pk_batch(s1_pk_list, fq_sub, src_y_arr=y_use):
                                prev_r = results.get(tv_r)
                                if prev_r is None or len(st_r) < prev_r[0]:
                                    results[tv_r] = (len(st_r), st_r)

                            if out_topk is not None:
                                topk_host = cp.asnumpy(topk_gpu)
                                tk_list = _extract_topk_pks(topk_host, target_queries)
                                if tk_list:
                                    for tv_r, st_r in _decode_pk_batch(tk_list, fq_sub, src_y_arr=y_use):
                                        out_topk.setdefault(tv_r, []).append((len(st_r), st_r))

                            if enable_stage2:
                                s1_rem_chunks.append((cp.asnumpy(rem_slots_gpu), fq_sub, y_use))
                            _ev_dt["near"] += time.perf_counter() - _t_nr0

                        _ev_cnt["s1_hits"] = len(results)
                        # Quotient-Sorted Binary Search around `qv // d` across full `266M` `pool_gpu`
                        _t_qn0 = time.perf_counter()
                        if k_qnear is not None and n_pool >= 16 and n_y >= 2 and flat_q:
                            try:
                                qn_queries = [it for it in flat_q if it[3] == 0 and it[0] > 1][:256]
                                if qn_queries:
                                    n_qn = len(qn_queries)
                                else:
                                    n_qn = 0
                                if n_qn > 0:
                                    # Build stratified divisor bank spanning tiny multipliers (head) AND medium <=32b divisors across y_arr
                                    try:
                                        y_sp32 = _gpu_searchsorted_u64(cp, y_arr, 1 << 32)
                                    except Exception:
                                        y_sp32 = n_y
                                    div_span = min(n_y, max(1024, y_sp32))
                                    if div_span <= 1536:
                                        qdiv_y_g = y_arr[:div_span]
                                        qdiv_yc_g = yc_arr[:div_span]
                                    else:
                                        q_head = 256
                                        q_rem = 1536 - q_head
                                        q_step = max(1, (div_span - q_head) // q_rem)
                                        q_idx_s = cp.concatenate([
                                            cp.arange(q_head, dtype=cp.int64),
                                            cp.arange(q_head, div_span, q_step, dtype=cp.int64)[:q_rem],
                                        ])
                                        qdiv_y_g = y_arr[q_idx_s]
                                        qdiv_yc_g = yc_arr[q_idx_s]
                                        del q_idx_s
                                    n_qdiv = int(len(qdiv_y_g))
                                    qn_qv_g = cp.asarray(np.array([x[0] for x in qn_queries], dtype=np.uint64))
                                    qn_qt_g = cp.asarray(np.array([x[1] for x in qn_queries], dtype=np.uint32))
                                    qn_qb_g = cp.asarray(np.array([x[2] for x in qn_queries], dtype=np.uint8))
                                    qn_best_g = cp.asarray(np.full(n_tgt_q * 8, sentinel_fill, dtype=np.uint64))
                                    qn_rem_g = cp.asarray(np.full(n_tgt_q * 16, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)) if enable_stage2 else 0
                                    qn_tot = n_qn * n_qdiv
                                    k_qnear(
                                        ((qn_tot + blk - 1) // blk,), (blk,),
                                        (
                                            qn_qv_g, qn_qt_g, qn_qb_g, np.uint32(n_qn),
                                            qdiv_y_g, qdiv_yc_g, np.uint32(n_qdiv),
                                            pool_gpu, cost_gpu, np.uint32(n_pool),
                                            pivots_gpu, np.uint32(n_piv), np.uint32(piv_step),
                                            np.uint32(16), np.uint32(max_rem_bits), np.uint64(vl),
                                            ht_gpu, ht_mask, np.uint32(shift),
                                            qn_best_g, qn_rem_g,
                                        ),
                                    )
                                    qnb_h = cp.asnumpy(qn_best_g)
                                    qnr_h = cp.asnumpy(qn_rem_g) if enable_stage2 else ()
                                    del qn_qv_g, qn_qt_g, qn_qb_g, qn_best_g
                                    if not isinstance(qn_rem_g, int):
                                        del qn_rem_g
                                    qn_best_g = qn_rem_g = None
                                    raw_qnb = []
                                    raw_qnr = []
                                    qn_pis: set[int] = set()
                                    qnb_np = np.asarray(qnb_h, dtype=np.uint64)
                                    qnb_ok = qnb_np[(qnb_np != np.uint64(sentinel_fill)) & (((qnb_np >> np.uint64(58)) & np.uint64(0x3F)) < np.uint64(63))]
                                    for pk_i in qnb_ok.tolist():
                                        qi_n = (pk_i >> 50) & 0xFF
                                        di_n = (pk_i >> 39) & 0x7FF
                                        pidx_n = (pk_i >> 11) & 0xFFFFFFF
                                        sgn_n = pk_i & 3
                                        if qi_n < n_qn and di_n < n_qdiv and pidx_n < n_pool:
                                            raw_qnb.append((qi_n, di_n, pidx_n, sgn_n))
                                            qn_pis.add(pidx_n)
                                    if enable_stage2 and len(qnr_h) > 0:
                                        qnr_np = np.asarray(qnr_h, dtype=np.uint64)
                                        qnr_ok = qnr_np[qnr_np != np.uint64(0xFFFFFFFFFFFFFFFF)]
                                        for rk_i in qnr_ok.tolist():
                                            bl_n = (rk_i >> 58) & 0x3F
                                            qi_n = (rk_i >> 50) & 0xFF
                                            di_n = (rk_i >> 39) & 0x7FF
                                            pidx_n = (rk_i >> 11) & 0xFFFFFFF
                                            sgn_n = rk_i & 3
                                            if qi_n < n_qn and di_n < n_qdiv and pidx_n < n_pool:
                                                raw_qnr.append((bl_n, qi_n, di_n, pidx_n, sgn_n))
                                                qn_pis.add(pidx_n)
                                    if qn_pis:
                                        qdiv_list = cp.asnumpy(qdiv_y_g).tolist()
                                    del qdiv_y_g, qdiv_yc_g
                                    if qn_pis:
                                        qpi_l = sorted(qn_pis)
                                        qpv_arr = cp.asnumpy(pool_gpu[cp.asarray(np.array(qpi_l, dtype=np.int64))])
                                        qpi_vmap = {pi_v: int(val_p) for pi_v, val_p in zip(qpi_l, qpv_arr)}
                                        qnb_recs = []
                                        qnr_recs = []
                                        qn_parts: list[int] = []
                                        for qi_n, di_n, pidx_n, sgn_n in raw_qnb:
                                            qv_n, ti_n, _, bop_n, bn_n = qn_queries[qi_n]
                                            tv_n, c_cap_n, _ = target_queries[ti_n]
                                            xv_n = qpi_vmap.get(pidx_n, 0)
                                            dv_n = int(qdiv_list[di_n])
                                            if xv_n <= 1 or dv_n <= 1 or xv_n > vl // dv_n:
                                                continue
                                            prod_n = xv_n * dv_n
                                            if sgn_n == 2 and prod_n == qv_n:
                                                qnb_recs.append((tv_n, c_cap_n, qv_n, bop_n, bn_n, xv_n, dv_n, prod_n, 0, 2))
                                                qn_parts.extend((xv_n, dv_n))
                                            else:
                                                rem_n = (qv_n - prod_n) if (sgn_n == 0 and qv_n > prod_n) else ((prod_n - qv_n) if (sgn_n == 1 and prod_n > qv_n) else 0)
                                                if 0 < rem_n <= vl:
                                                    qnb_recs.append((tv_n, c_cap_n, qv_n, bop_n, bn_n, xv_n, dv_n, prod_n, rem_n, sgn_n))
                                                    qn_parts.extend((xv_n, dv_n, rem_n))
                                        for bl_n, qi_n, di_n, pidx_n, sgn_n in raw_qnr:
                                            qv_n, ti_n, _, bop_n, bn_n = qn_queries[qi_n]
                                            tv_n, c_cap_n, _ = target_queries[ti_n]
                                            xv_n = qpi_vmap.get(pidx_n, 0)
                                            dv_n = int(qdiv_list[di_n])
                                            if xv_n <= 1 or dv_n <= 1 or xv_n > vl // dv_n:
                                                continue
                                            prod_n = xv_n * dv_n
                                            rem_n = (qv_n - prod_n) if (sgn_n == 0 and qv_n > prod_n) else ((prod_n - qv_n) if (sgn_n == 1 and prod_n > qv_n) else 0)
                                            if 1 < rem_n < qv_n and rem_n <= vl:
                                                qnr_recs.append((bl_n, tv_n, c_cap_n, qv_n, bop_n, bn_n, xv_n, dv_n, prod_n, rem_n, sgn_n))
                                                qn_parts.extend((xv_n, dv_n))
                                        _reconstruct_batch(qn_parts)
                                        for tv_n, c_cap_n, qv_n, bop_n, bn_n, xv_n, dv_n, prod_n, rem_n, sgn_n in qnb_recs:
                                            rx_n = memo_val_recs.get(xv_n)
                                            rd_n = memo_val_recs.get(dv_n)
                                            rr_n = [] if sgn_n == 2 else memo_val_recs.get(rem_n)
                                            if rx_n is None or rd_n is None or rr_n is None:
                                                continue
                                            seq_n: list[tuple[str, int, int, int]] = []
                                            seen_n = set(s0_set)
                                            for st in rx_n + rd_n + rr_n:
                                                if st[3] not in seen_n:
                                                    seen_n.add(st[3])
                                                    seq_n.append(st)
                                            if prod_n not in seen_n and apply_op("*", xv_n, dv_n, vl) == prod_n:
                                                seq_n.append(("*", xv_n, dv_n, prod_n))
                                                seen_n.add(prod_n)
                                            if sgn_n != 2:
                                                op_n = "+" if sgn_n == 0 else "-"
                                                if qv_n not in seen_n and apply_op(op_n, prod_n, rem_n, vl) == qv_n:
                                                    seq_n.append((op_n, prod_n, rem_n, qv_n))
                                                    seen_n.add(qv_n)
                                            if bop_n != 0 and tv_n not in seen_n:
                                                be_n = _bop_tail_edge(bop_n, bn_n, qv_n, tv_n)
                                                if be_n is not None and apply_op(be_n[0], be_n[1], be_n[2], vl) == tv_n:
                                                    seq_n.append(be_n)
                                                    seen_n.add(tv_n)
                                            if tv_n in seen_n and len(seq_n) < c_cap_n + (4 if out_topk is not None else 0):
                                                if all(apply_op(s_t[0], s_t[1], s_t[2], vl) == s_t[3] for s_t in seq_n):
                                                    if len(seq_n) < c_cap_n:
                                                        prev_r = results.get(tv_n)
                                                        if prev_r is None or len(seq_n) < prev_r[0]:
                                                            results[tv_n] = (len(seq_n), seq_n)
                                                    if out_topk is not None:
                                                        out_topk.setdefault(tv_n, []).append((len(seq_n), seq_n))
                                        qnr_by_t: dict[int, list] = defaultdict(list)
                                        seen_qnr_k: set[tuple[int, int]] = set()
                                        for bl_n, tv_n, c_cap_n, qv_n, bop_n, bn_n, xv_n, dv_n, prod_n, rem_n, sgn_n in qnr_recs:
                                            if (tv_n, rem_n) in seen_qnr_k:
                                                continue
                                            rx_n = memo_val_recs.get(xv_n)
                                            rd_n = memo_val_recs.get(dv_n)
                                            if rx_n is None or rd_n is None or apply_op("*", xv_n, dv_n, vl) != prod_n:
                                                continue
                                            op_n = "+" if sgn_n == 0 else "-"
                                            if apply_op(op_n, prod_n, rem_n, vl) != qv_n:
                                                continue
                                            pref_qn: list[tuple[str, int, int, int]] = []
                                            seen_pq = set(s0_set)
                                            for st in rx_n + rd_n:
                                                if st[3] not in seen_pq:
                                                    seen_pq.add(st[3])
                                                    pref_qn.append(st)
                                            if prod_n not in seen_pq:
                                                pref_qn.append(("*", xv_n, dv_n, prod_n))
                                            be_n = _bop_tail_edge(bop_n, bn_n, qv_n, tv_n) if bop_n != 0 else None
                                            tail_n = [(op_n, prod_n, rem_n, qv_n)] + ([be_n] if be_n is not None else [])
                                            base_c_n = len(pref_qn) + len(tail_n)
                                            gate_cur = min(c_cap_n, results[tv_n][0]) if tv_n in results else c_cap_n
                                            if base_c_n + 2 < gate_cur or (out_topk is not None and base_c_n + 1 < gate_cur + 4):
                                                seen_qnr_k.add((tv_n, rem_n))
                                                qnr_by_t[tv_n].append((bl_n, base_c_n, tv_n, c_cap_n, rem_n, base_c_n, pref_qn, tail_n))
                                        for lst_nr in qnr_by_t.values():
                                            lst_nr.sort(key=lambda z: (z[0], z[1]))
                                            for _, _, tv_n, c_cap_n, rem_n, base_c_n, pref_nr, tail_nr in lst_nr[:8]:
                                                near_s2_items.append((tv_n, c_cap_n, rem_n, base_c_n, pref_nr, tail_nr, False))
                            except Exception as exc:
                                diag_warn("gpu_mitm_k_qnear", "Quotient-near probe fallback", exc)
                                _clear_exc_chain(exc)
                                qn_best_g = qn_rem_g = None

                        _ev_dt["qnear"] = time.perf_counter() - _t_qn0
                        _ev_cnt["qnear_hits"] = max(0, len(results) - _ev_cnt["s1_hits"])
                        _t_tp0 = time.perf_counter()
                        # Native GPU Target-Pair Affine Bridges + Multi-Hop Stage-2/3+ Residual Cascade
                        # tuple: (tv_out, gate_c, rem_v, base_c, pref_edges, tail_suffix, is_tpair)
                        s2_items: list[tuple[int, int, int, int, list[tuple[str, int, int, int]], list[tuple[str, int, int, int]], bool]] = list(near_s2_items)
                        tp_mults: list[tuple[int, int]] = []
                        tp_t_list: list[int] = []
                        if out_tpair_edges is not None or out_hubs is not None:
                            tp_t_list = [int(t) for t in (tpair_targets if tpair_targets is not None else [cq[0] for cq in target_queries]) if 0 < t <= vl][:256]
                            if len(tp_t_list) >= 2 and out_tpair_edges is not None:
                                end_4k = _gpu_searchsorted_u64(cp, pool_gpu, 4097)
                                lo_p4 = pool_gpu[:end_4k]
                                lo_c4 = cost_gpu[:end_4k]
                                if len(lo_p4) > 2_000_000:
                                    st_4k = max(1, len(lo_p4) // 32_768)
                                    lo_p4_s = lo_p4[::st_4k]
                                    lo_c4_s = lo_c4[::st_4k]
                                    tp_pool_extra = [int(v) for v in cp.asnumpy(lo_p4_s[(lo_c4_s <= 2) & (lo_p4_s >= 2)])[:96]]
                                    del lo_p4_s, lo_c4_s
                                else:
                                    tp_mask_4 = (lo_c4 <= 2) & (lo_p4 >= 2)
                                    tp_pool_extra = [int(v) for v in cp.asnumpy(lo_p4[cp.where(tp_mask_4)[0][:96]])]
                                    del tp_mask_4
                                del lo_p4, lo_c4
                                m_cands = sorted(
                                    {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24, 25, 27, 30, 32, 36, 48, 64}
                                    | {v for v in s0 if 1 <= v <= 1024}
                                    | set(tp_pool_extra)
                                )[:256]
                                m_arr_np = np.array(m_cands, dtype=np.uint64)
                                m_pos = cp.clip(cp.searchsorted(pool_gpu, cp.asarray(m_arr_np)), 0, n_pool - 1)
                                m_fv = cp.asnumpy(pool_gpu[m_pos])
                                m_fc = cp.asnumpy(cost_gpu[m_pos])
                                for mv, fv, fc in zip(m_cands, m_fv, m_fc):
                                    if mv == 1 or int(fv) == mv:
                                        tp_mults.append((mv, 0 if mv == 1 else int(fc)))
                        if len(tp_t_list) >= 2 and out_hubs is not None:
                            tp_vals_res_g = cp.asarray(np.array(tp_t_list[:256], dtype=np.uint64))
                            top_hubs_g = cp.asarray(np.full(256, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64))
                            k_res(
                                ((n_y + blk - 1) // blk,), (blk,),
                                (
                                    tp_vals_res_g, np.uint32(min(256, len(tp_t_list))),
                                    y_arr, yc_arr, np.uint32(n_y),
                                    ht_gpu, ht_mask, np.uint32(shift), top_hubs_g,
                                ),
                            )
                            hub_pks = cp.asnumpy(top_hubs_g)
                            hub_yis = [
                                (int(pk >> 48) & 0xFFFF, int(pk >> 44) & 0xF, int(pk) & 0xFFFFFFFFFFF)
                                for pk in hub_pks if int(pk) != 0xFFFFFFFFFFFFFFFF
                            ]
                            hub_yis.sort()
                            sel_yis = [h[2] for h in hub_yis[:160] if h[2] < n_y]
                            if sel_yis:
                                hub_vals_h = [int(v) for v in cp.asnumpy(y_arr[cp.asarray(np.array(sel_yis, dtype=np.int64))])]
                                res_q_parts: list[int] = list(hub_vals_h)
                                res_bridge_cands: list[tuple[int, int, int, int, str]] = []
                                for hv in hub_vals_h[:80]:
                                    if hv <= 15:
                                        continue
                                    for tv_h in tp_t_list:
                                        if tv_h <= hv:
                                            continue
                                        qh, rh = divmod(tv_h, hv)
                                        if rh == 0:
                                            res_bridge_cands.append((tv_h, hv, qh, 0, "+"))
                                            res_q_parts.append(qh)
                                        else:
                                            if qh >= 1:
                                                res_bridge_cands.append((tv_h, hv, qh, rh, "+"))
                                                res_q_parts.append(qh)
                                                res_q_parts.append(rh)
                                            if (qh + 1) * hv <= vl:
                                                res_bridge_cands.append((tv_h, hv, qh + 1, hv - rh, "-"))
                                                res_q_parts.append(qh + 1)
                                                res_q_parts.append(hv - rh)
                                _reconstruct_batch(res_q_parts)
                                for hv in hub_vals_h:
                                    rh = memo_val_recs.get(hv)
                                    if rh is not None:
                                        out_hubs.append(hv)
                                        if out_tpair_edges is not None:
                                            for st in rh:
                                                if apply_op(st[0], st[1], st[2], vl) == st[3]:
                                                    out_tpair_edges.append(st)
                                res_stage2_cands: list[tuple[int, int, int, int, list[tuple[str, int, int, int]], list[tuple[str, int, int, int]], bool]] = []
                                tp_gate_map = {cq[0]: int(cq[1]) for cq in target_queries}
                                for tv_h, hv, qv, rem_v, op_sgn in res_bridge_cands:
                                    r_h = memo_val_recs.get(hv)
                                    r_q = [] if qv == 1 else memo_val_recs.get(qv)
                                    r_r = [] if rem_v == 0 else memo_val_recs.get(rem_v)
                                    prod_h = hv * qv
                                    if prod_h <= 0 or prod_h > vl:
                                        continue
                                    if r_h is not None and r_q is not None and r_r is None and enable_stage2 and 16 <= rem_v < (1 << 28):
                                        pref_res: list[tuple[str, int, int, int]] = []
                                        seen_pr = set(s0_set)
                                        for st in r_h + r_q:
                                            if st[3] not in seen_pr:
                                                seen_pr.add(st[3])
                                                pref_res.append(st)
                                        if qv > 1 and prod_h not in seen_pr:
                                            pref_res.append(("*", hv, qv, prod_h))
                                        base_cr = len(pref_res) + 1
                                        g_res = tp_gate_map.get(tv_h, 36)
                                        if base_cr + 2 <= g_res:
                                            res_stage2_cands.append((tv_h, g_res, rem_v, base_cr, pref_res, [(op_sgn, prod_h, rem_v, tv_h)], False))
                                        continue
                                    if r_h is None or r_q is None or r_r is None:
                                        continue
                                    b_seq: list[tuple[str, int, int, int]] = []
                                    seen_b = set(s0_set)
                                    for st in r_h + r_q + r_r:
                                        if st[3] not in seen_b:
                                            seen_b.add(st[3])
                                            b_seq.append(st)
                                    if qv > 1 and prod_h not in seen_b:
                                        b_seq.append(("*", hv, qv, prod_h))
                                        seen_b.add(prod_h)
                                    if rem_v > 0 and tv_h not in seen_b:
                                        b_seq.append((op_sgn, prod_h, rem_v, tv_h))
                                        seen_b.add(tv_h)
                                    if tv_h in seen_b and b_seq and all(apply_op(st[0], st[1], st[2], vl) == st[3] for st in b_seq):
                                        avail_b = set(s0_set)
                                        if all((st[1] in avail_b and st[2] in avail_b and (avail_b.add(st[3]) or True)) for st in b_seq):
                                            prev_r = results.get(tv_h)
                                            if prev_r is None or len(b_seq) < prev_r[0]:
                                                results[tv_h] = (len(b_seq), b_seq)
                                            if out_topk is not None:
                                                out_topk.setdefault(tv_h, []).append((len(b_seq), b_seq))
                                            if out_tpair_edges is not None:
                                                out_tpair_edges.extend(b_seq)
                                if res_stage2_cands:
                                    res_stage2_cands.sort(key=lambda it: (it[3], it[2].bit_length()))
                                    s2_items.extend(res_stage2_cands[:96])
                            del tp_vals_res_g, top_hubs_g
                        if len(tp_t_list) >= 2 and tp_mults:
                            n_tp = len(tp_t_list)
                            n_tm = len(tp_mults)
                            tp_vals_g = cp.asarray(np.array(tp_t_list, dtype=np.uint64))
                            tp_mvals_g = cp.asarray(np.array([x[0] for x in tp_mults], dtype=np.uint64))
                            tp_mcost_g = cp.asarray(np.array([x[1] for x in tp_mults], dtype=np.uint8))
                            tp_best_g = cp.asarray(np.full(n_tp, sentinel_fill, dtype=np.uint64))
                            tp_rem_g = cp.asarray(np.full(n_tp * 32, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)) if enable_stage2 else 0
                            tot_tp = n_tp * n_tp * n_tm
                            k_tp(
                                ((tot_tp + blk - 1) // blk,), (blk,),
                                (
                                    tp_vals_g, np.uint32(n_tp), tp_mvals_g, tp_mcost_g, np.uint32(n_tm),
                                    np.uint64(vl), np.uint32(max_rem_bits), ht_gpu, ht_mask, np.uint32(shift),
                                    tp_best_g, tp_rem_g,
                                ),
                            )
                            tp_best_h = cp.asnumpy(tp_best_g)
                            tp_parts: list[int] = []
                            tp_hits_dec: list[tuple[int, int, int, int, int]] = []
                            for j_t, pk in enumerate(tp_best_h):
                                pk_i = int(pk)
                                tc = (pk_i >> 56) & 0xFF
                                if tc >= 32 or (pk_i & 0x00FFFFFFFFFFFFFF) == 0x00FFFFFFFFFFFFFF:
                                    continue
                                i_t = (pk_i >> 40) & 0xFFFF
                                mi_t = (pk_i >> 24) & 0xFFFF
                                op_m = (pk_i >> 20) & 0xF
                                if i_t >= n_tp or mi_t >= n_tm or i_t == j_t:
                                    continue
                                T_j, T_i = tp_t_list[j_t], tp_t_list[i_t]
                                mv = tp_mults[mi_t][0]
                                prod = mv * T_i
                                if prod == 0 or prod > vl:
                                    continue
                                diff = abs(T_j - prod)
                                tp_hits_dec.append((T_j, T_i, mv, prod, op_m))
                                if mv > 1:
                                    tp_parts.append(mv)
                                if diff > 0:
                                    tp_parts.append(diff)
                            _reconstruct_batch(tp_parts)
                            for T_j, T_i, mv, prod, op_m in tp_hits_dec:
                                diff = abs(T_j - prod)
                                rm = [] if mv == 1 else memo_val_recs.get(mv)
                                rd = [] if diff == 0 else memo_val_recs.get(diff)
                                if rm is None or rd is None:
                                    continue
                                cand_e = list(rm) + list(rd)
                                if mv > 1:
                                    cand_e.append(("*", T_i, mv, prod))
                                if diff > 0 and op_m in (1, 2):
                                    cand_e.append(("+" if op_m == 1 else "-", prod, diff, T_j))
                                if out_tpair_edges is not None:
                                    for st in cand_e:
                                        if apply_op(st[0], st[1], st[2], vl) == st[3]:
                                            out_tpair_edges.append(st)
                            if enable_stage2:
                                tp_rem_h = cp.asnumpy(tp_rem_g)
                                rem_tp_reqs: list[tuple[int, int, int, int, int, int]] = []
                                tp_rem_np = np.asarray(tp_rem_h, dtype=np.uint64)
                                for rk in tp_rem_np[tp_rem_np != np.uint64(0xFFFFFFFFFFFFFFFF)].tolist():
                                    m_ops = (rk >> 48) & 0x3F
                                    j_t = (rk >> 32) & 0xFFFF
                                    i_t = (rk >> 16) & 0xFFFF
                                    mi_t = (rk >> 8) & 0xFF
                                    sgn = rk & 0xFF
                                    if j_t < n_tp and i_t < n_tp and mi_t < n_tm and i_t != j_t:
                                        T_j, T_i = tp_t_list[j_t], tp_t_list[i_t]
                                        mv = tp_mults[mi_t][0]
                                        prod = mv * T_i
                                        if 0 < prod <= vl:
                                            diff = (T_j - prod) if sgn == 1 else (prod - T_j)
                                            if 0 < diff < (T_j >> 1):
                                                rem_tp_reqs.append((T_j, T_i, mv, prod, diff, int(m_ops)))
                                _reconstruct_batch([x[2] for x in rem_tp_reqs if x[2] > 1])
                                seen_tp_rem: set[tuple[int, int, int]] = set()
                                for T_j, T_i, mv, prod, diff, _ in rem_tp_reqs:
                                    key_tp = (T_j, T_i, diff)
                                    if key_tp in seen_tp_rem:
                                        continue
                                    rm = [] if mv == 1 else memo_val_recs.get(mv)
                                    if rm is None:
                                        continue
                                    seen_tp_rem.add(key_tp)
                                    pref_tp = list(rm)
                                    tail_list_tp = ([("*", T_i, mv, prod)] if mv > 1 else []) + [("+" if T_j > prod else "-", prod, diff, T_j)]
                                    s2_items.append((T_j, 24, diff, len(pref_tp) + len(tail_list_tp), pref_tp, tail_list_tp, True))
                            tp_vals_g = tp_mvals_g = tp_mcost_g = tp_best_g = tp_rem_g = None

                        def _extract_shrinking_residuals(rem_host_arr, parents_meta, src_y_arr=None) -> list[tuple[int, int, int, list[tuple[str, int, int, int]], list[tuple[str, int, int, int]], bool]]:
                            # parents_meta[i] = (tv_out, gate_c, cur_v, base_c, pref_edges, tail_suffix, is_tpair, slots_per_parent, q_tuples_slice)
                            if not parents_meta:
                                return []
                            y_src_r = y_arr if src_y_arr is None else src_y_arr
                            ny_src_r = int(len(y_src_r))
                            raw_r = []
                            need_y_idxs: set[int] = set()
                            active_pis = [
                                pi for pi, pmeta in enumerate(parents_meta)
                                if (min(pmeta[1], results[pmeta[0]][0]) if (not pmeta[6] and pmeta[0] in results) else pmeta[1]) > pmeta[3] + 1
                            ]
                            if not active_pis:
                                return []
                            rem_np = np.asarray(rem_host_arr, dtype=np.uint64).reshape(len(parents_meta), -1)
                            sub_rem = rem_np[active_pis]
                            r_rows, r_cols = np.nonzero(sub_rem != np.uint64(0xFFFFFFFFFFFFFFFF))
                            if len(r_rows) == 0:
                                return []
                            for a_idx, _sl in zip(r_rows.tolist(), r_cols.tolist()):
                                pi = active_pis[a_idx]
                                rk = int(sub_rem[a_idx, _sl])
                                q_map = parents_meta[pi][8]
                                qi = (rk >> 33) & 0xFFFF
                                yi = (rk >> 8) & 0x1FFFFFF
                                off_s = ((rk >> 1) & 0x7F) - 64
                                sgn = rk & 1
                                if qi < len(q_map) and yi < ny_src_r:
                                    raw_r.append((pi, qi, yi, off_s, sgn))
                                    need_y_idxs.add(yi)
                            if not raw_r:
                                return []
                            ry_list = sorted(need_y_idxs)
                            ry_v = cp.asnumpy(y_src_r[cp.asarray(np.array(ry_list, dtype=np.int64))])
                            ry_map = {iy: int(vy) for iy, vy in zip(ry_list, ry_v)}
                            qdiv_np = np.array([parents_meta[x[0]][8][x[1]][0] // max(1, ry_map[x[2]]) for x in raw_r], dtype=np.uint64)
                            r_pos_h = cp.asnumpy(cp.searchsorted(pool_gpu, cp.asarray(qdiv_np)))
                            rx_pidxs: list[int] = []
                            rx_map_i: list[tuple[int, int]] = []
                            for idx_rr, (_, _, _, off_s, _) in enumerate(raw_r):
                                p_i = int(r_pos_h[idx_rr]) + off_s
                                if 0 <= p_i < n_pool:
                                    rx_map_i.append((idx_rr, len(rx_pidxs)))
                                    rx_pidxs.append(p_i)
                            if not rx_pidxs:
                                return []
                            rx_sel = cp.asnumpy(pool_gpu[cp.asarray(np.array(rx_pidxs, dtype=np.int64))])
                            x_for_rr = {idx_rr: int(rx_sel[pk_j]) for idx_rr, pk_j in rx_map_i}
                            cands_r = []
                            r_parts: list[int] = []
                            for idx_rr, (pi, qi, yi, _, sgn) in enumerate(raw_r):
                                xv_r = x_for_rr.get(idx_rr, 0)
                                yv_r = ry_map.get(yi, 0)
                                if xv_r <= 1 or yv_r <= 1 or xv_r > vl // yv_r:
                                    continue
                                tv_q, gate_c, cur_v, _, pref_e, tail_s, is_tp, _, q_map = parents_meta[pi]
                                qv_r, _, bc_r, bop_r, bn_r = q_map[qi]
                                pv_r = xv_r * yv_r
                                rem_r = (qv_r - pv_r) if (sgn == 0 and qv_r > pv_r) else (pv_r - qv_r if (sgn == 1 and pv_r > qv_r) else 0)
                                if 0 < rem_r < cur_v and rem_r < qv_r and rem_r <= vl:
                                    cands_r.append((pi, qv_r, bop_r, bn_r, xv_r, yv_r, pv_r, rem_r, bc_r))
                                    r_parts.append(xv_r)
                                    r_parts.append(yv_r)
                            _reconstruct_batch(r_parts)
                            by_parent_rem: dict[tuple[int, bool], list] = defaultdict(list)
                            seen_pr: set[tuple[int, int, bool]] = set()
                            out_items: list[tuple[int, int, int, int, list[tuple[str, int, int, int]], list[tuple[str, int, int, int]], bool]] = []
                            for pi, qv_r, bop_r, bn_r, xv_r, yv_r, pv_r, rem_r, bc_r in cands_r:
                                tv_q, gate_c, _, _, pref_e, tail_s, is_tp, _, _ = parents_meta[pi]
                                if (tv_q, rem_r, is_tp) in seen_pr:
                                    continue
                                rx_s = memo_val_recs.get(xv_r)
                                ry_s = memo_val_recs.get(yv_r)
                                if rx_s is None or ry_s is None:
                                    continue
                                new_pref: list[tuple[str, int, int, int]] = []
                                seen_np = set(s0_set)
                                for st in pref_e + rx_s + ry_s + [("*", xv_r, yv_r, pv_r)]:
                                    if st[3] not in seen_np:
                                        seen_np.add(st[3])
                                        new_pref.append(st)
                                close_op = ("+", pv_r, rem_r, qv_r) if qv_r > pv_r else ("-", pv_r, rem_r, qv_r)
                                b_ed = _bop_tail_edge(bop_r, bn_r, qv_r, tv_q) if bop_r != 0 else None
                                new_tail = [close_op] + ([] if b_ed is None else [b_ed]) + list(tail_s)
                                new_base_c = len(new_pref) + len(new_tail)
                                cur_gate = min(gate_c, results[tv_q][0]) if (not is_tp and tv_q in results) else gate_c
                                if new_base_c + 1 < cur_gate or (out_topk is not None and not is_tp and new_base_c < cur_gate + 4):
                                    seen_pr.add((tv_q, rem_r, is_tp))
                                    by_parent_rem[(tv_q, is_tp)].append((rem_r.bit_length(), new_base_c, tv_q, gate_c, rem_r, new_base_c, new_pref, new_tail, is_tp))
                            for _, clist in by_parent_rem.items():
                                clist.sort(key=lambda z: (z[0], z[1]))
                                for _, _, tv_q, gate_c, rem_r, new_base_c, new_pref, new_tail, is_tp in clist[:32]:
                                    out_items.append((tv_q, gate_c, rem_r, new_base_c, new_pref, new_tail, is_tp))
                            return out_items

                        if enable_stage2:
                            for rem_h, fq_sub, y_rem_src in s1_rem_chunks:
                                s1_pmeta = [
                                    (
                                        tv_q, c_cap, tv_q, 0, [], [], False, 64, fq_sub,
                                    )
                                    for ti, (tv_q, c_cap, _) in enumerate(target_queries)
                                ]
                                s2_items.extend(_extract_shrinking_residuals(rem_h, s1_pmeta, src_y_arr=y_rem_src))
                        _ev_dt["tp_res"] = time.perf_counter() - _t_tp0
                        _ev_cnt["tp_edges"] = len(out_tpair_edges) if out_tpair_edges is not None else 0
                        _ev_cnt["hubs"] = len(out_hubs) if out_hubs is not None else 0

                        # Iterative Multi-Hop Stage-2 -> Stage-3 -> Stage-4 Residual Cascade on Resident GPU VRAM
                        _t_hop0 = time.perf_counter()
                        _pre_hop_hits = len(results)
                        _n_tgt_q = max(1, len({cq[0] for cq in target_queries}))
                        seen_hop_rems: set[tuple[int, int, int]] = set()
                        cur_hop_items = s2_items
                        s2_rad = min(eff_off_rad, 3)
                        for hop_idx in range(eff_hops):
                            if not cur_hop_items:
                                break
                            _hop_res0 = len(results)
                            _hop_tp0 = len(out_tpair_edges) if out_tpair_edges is not None else 0
                            tp_hops = [it for it in cur_hop_items if it[6]]
                            std_by_t: dict[int, list] = defaultdict(list)
                            for it in cur_hop_items:
                                if it[6]:
                                    continue
                                if it[0] in results and results[it[0]][0] <= it[3] + (1 if out_topk is None else 0):
                                    continue
                                std_by_t[it[0]].append(it)
                            sel_hops: list = []
                            rem_fill: list = []
                            per_t_quota = max(4, min(16, 640 // max(1, len(std_by_t)))) if std_by_t else 0
                            solved_quota = 2 if (out_topk is not None and len(results) >= int(0.65 * _n_tgt_q)) else per_t_quota
                            for tv_h, lst_h in sorted(std_by_t.items(), key=lambda kv: (0 if kv[0] not in results else 1, kv[0])):
                                lst_h.sort(key=lambda it: (it[3], it[2].bit_length()))
                                t_q = per_t_quota if tv_h not in results else solved_quota
                                sel_hops.extend(lst_h[:t_q])
                                rem_fill.extend(lst_h[t_q : t_q + 6])
                            rem_fill.sort(key=lambda it: (0 if it[0] not in results else 1, it[3], it[2].bit_length()))
                            tp_hops.sort(key=lambda it: (it[3], it[2].bit_length()))
                            sel_hops.extend(tp_hops[:128])
                            if len(sel_hops) < 768 and rem_fill:
                                sel_hops.extend(rem_fill[: 768 - len(sel_hops)])
                            sel_hops.sort(key=lambda it: (0 if it[0] not in results else 1, it[3], it[2].bit_length(), 1 if it[6] else 0))
                            cur_hop_items = sel_hops[:1024]
                            next_hop_items: list[tuple[int, int, int, int, list[tuple[str, int, int, int]], list[tuple[str, int, int, int]], bool]] = []
                            need_next_hop = (hop_idx + 1) < eff_hops
                            # Process up to 512 top shrinking residuals cleanly in one compact GPU pass
                            for ch_start in range(0, len(cur_hop_items), 512):
                                ch_items = cur_hop_items[ch_start : ch_start + 512]
                                n_ch = len(ch_items)
                                ch_fq = [(it[2], i_s, it[3], 0, 0) for i_s, it in enumerate(ch_items)]
                                ch_qv_g = cp.asarray(np.array([it[2] for it in ch_items], dtype=np.uint64))
                                ch_qt_g = cp.asarray(np.arange(n_ch, dtype=np.uint32))
                                ch_bc_g = cp.asarray(np.array([min(250, it[3]) for it in ch_items], dtype=np.uint8))
                                ch_best_init = np.array([(min(255, max(it[1] + (0 if it[6] or out_topk is None else 4), it[3] + 2)) << 56) | 0x00FFFFFFFFFFFFFF for it in ch_items], dtype=np.uint64)
                                ch_best_g = cp.asarray(ch_best_init)
                                ch_rem_g = cp.asarray(np.full(n_ch * 64, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)) if (enable_stage2 and need_next_hop) else 0
                                try:
                                    _run_probe_pass(
                                        ch_qv_g, ch_qt_g, ch_bc_g, n_ch, ch_best_g, 0, ch_rem_g,
                                        1 if (enable_stage2 and need_next_hop) else 0, rad_override=s2_rad,
                                        y_arr_override=y_sub, yc_arr_override=yc_sub,
                                    )
                                    ch_bh = cp.asnumpy(ch_best_g)
                                    sub_reqs = [
                                        (int(ch_bh[i_s]), it[2], max(it[1] + (0 if it[6] or out_topk is None else 4), it[3] + 2), [])
                                        for i_s, it in enumerate(ch_items)
                                    ]
                                    rem_steps_by_val: dict[int, list[list[tuple[str, int, int, int]]]] = defaultdict(list)
                                    for r_tv, r_st in _decode_pk_batch(sub_reqs, ch_fq, src_y_arr=y_sub):
                                        rem_steps_by_val[r_tv].append(r_st)
                                    solved_tv_rem: set[tuple[int, int, bool]] = set()
                                    for it in ch_items:
                                        tv_out, gate_c, rem_v, _, pref_edges, tail_suffix, is_tp = it
                                        r_cands = rem_steps_by_val.get(rem_v)
                                        if not r_cands:
                                            continue
                                        r_st = min(r_cands, key=len)
                                        full_st: list[tuple[str, int, int, int]] = []
                                        seen_st = set(s0_set)
                                        for st in pref_edges + r_st + tail_suffix:
                                            if st[3] not in seen_st:
                                                seen_st.add(st[3])
                                                full_st.append(st)
                                        avail_chk = set(s0_set)
                                        ok_seq = True
                                        for sop, sa, sb, srv in full_st:
                                            if not is_tp and (sa not in avail_chk or sb not in avail_chk):
                                                ok_seq = False
                                                break
                                            if apply_op(sop, sa, sb, vl) != srv:
                                                ok_seq = False
                                                break
                                            avail_chk.add(srv)
                                        if not ok_seq:
                                            continue
                                        if is_tp:
                                            if out_tpair_edges is not None:
                                                out_tpair_edges.extend(full_st)
                                        elif tv_out in avail_chk:
                                            solved_tv_rem.add((tv_out, rem_v, False))
                                            prev_r = results.get(tv_out)
                                            if (len(full_st) < gate_c or (prev_r is None and len(full_st) <= gate_c + 8)) and (
                                                prev_r is None or len(full_st) < prev_r[0]
                                            ):
                                                results[tv_out] = (len(full_st), full_st)
                                            if out_topk is not None and len(full_st) < gate_c + 4:
                                                out_topk.setdefault(tv_out, []).append((len(full_st), full_st))
                                    if enable_stage2 and need_next_hop:
                                        if any((it[0], it[2], it[6]) not in solved_tv_rem for it in ch_items):
                                            ch_rem_h = cp.asnumpy(ch_rem_g)
                                            ch_pmeta_all = [
                                                (
                                                    it[0], it[1], it[2], it[3], it[4], it[5], it[6], 64, ch_fq,
                                                )
                                                for it in ch_items
                                            ]
                                            for nit in _extract_shrinking_residuals(ch_rem_h, ch_pmeta_all, src_y_arr=y_sub):
                                                key_n = (nit[0], nit[2], len(nit[5]))
                                                if key_n not in seen_hop_rems:
                                                    seen_hop_rems.add(key_n)
                                                    next_hop_items.append(nit)
                                finally:
                                    del ch_qv_g, ch_qt_g, ch_bc_g, ch_best_g
                                    if not isinstance(ch_rem_g, int):
                                        del ch_rem_g
                                    ch_qv_g = ch_qt_g = ch_bc_g = ch_best_g = ch_rem_g = None
                            cur_hop_items = next_hop_items
                            _hop_new_tp = (len(out_tpair_edges) if out_tpair_edges is not None else 0) - _hop_tp0
                            if len(results) == _hop_res0 and _hop_new_tp == 0:
                                if _pre_hop_hits >= int(0.8 * _n_tgt_q) or hop_idx >= 1:
                                    break

                        if out_topk is not None:
                            for tv_k, recs in list(out_topk.items()):
                                recs.sort(key=lambda item: item[0])
                                seen_k: set[tuple[tuple[str, int, int, int], ...]] = set()
                                clean_k: list[tuple[int, list[tuple[str, int, int, int]]]] = []
                                for c_k, s_k in recs:
                                    sig = tuple(s_k)
                                    if sig not in seen_k:
                                        seen_k.add(sig)
                                        clean_k.append((c_k, s_k))
                                    if len(clean_k) >= 32:
                                        break
                                out_topk[tv_k] = clean_k

                        _ev_dt["hops"] = time.perf_counter() - _t_hop0
                        _ev_cnt["hop_hits"] = max(0, len(results) - _pre_hop_hits)
                        best_gpu = topk_gpu = rem_slots_gpu = None
                        try:
                            cp.get_default_memory_pool().free_all_blocks()
                        except Exception:
                            pass

                        # GPU 2-Hop Backward Target-Cone MITM Probe (`k_backward_cone_probe`)
                        _t_kb0 = time.perf_counter()
                        _pre_kb_hits = len(results)
                        if k_back is not None and len(target_queries) > 0 and (vl < (1 << 48) or len(results) > 0):
                            try:
                                prio_q = [cq for cq in target_queries if 0 < cq[0] <= vl and (cq[0] not in results or results[cq[0]][0] >= 10) and (len(cq[2]) > 1 or int(cq[1]) >= 8)]
                                if not prio_q:
                                    prio_q = [cq for cq in target_queries if 0 < cq[0] <= vl]
                                prio_q.sort(key=lambda cq: -int(cq[1]))
                                bk_tgts = [cq[0] for cq in prio_q[:128]]
                                bk_gates = {cq[0]: int(cq[1]) for cq in prio_q[:128]}
                                bk_m_pool = [v for v in s0 if 2 <= v <= 500_000][:128]
                                if n_y > 0 and len(bk_m_pool) < 384:
                                    y_step_b = max(1, n_y // 768)
                                    y_samp_h = cp.asnumpy(y_arr[::y_step_b][:768])
                                    bk_m_pool.extend([int(v) for v in y_samp_h if 2 <= int(v) <= min(vl, 1 << 26)])
                                if tpair_targets:
                                    bk_m_pool.extend([int(v) for v in tpair_targets if 2 <= int(v) <= min(vl, 1 << 26)][:32])
                                bk_m_uniq = sorted({int(v) for v in bk_m_pool if 2 <= int(v) <= vl})[:384]
                                if bk_tgts and bk_m_uniq:
                                    bm_np = np.array(bk_m_uniq, dtype=np.uint64)
                                    bm_pos = cp.clip(cp.searchsorted(pool_gpu, cp.asarray(bm_np)), 0, n_pool - 1)
                                    bm_fv = cp.asnumpy(pool_gpu[bm_pos])
                                    bm_fc = cp.asnumpy(cost_gpu[bm_pos])
                                    bk_mults = [
                                        (mv, int(fc)) for mv, fv, fc in zip(bk_m_uniq, bm_fv, bm_fc)
                                        if int(fv) == mv and int(fc) <= 6
                                    ]
                                    if bk_mults:
                                        n_bt = len(bk_tgts)
                                        n_bm = len(bk_mults)
                                        back_t_g = cp.asarray(np.array(bk_tgts, dtype=np.uint64))
                                        back_mv_g = cp.asarray(np.array([x[0] for x in bk_mults], dtype=np.uint64))
                                        back_mc_g = cp.asarray(np.array([x[1] for x in bk_mults], dtype=np.uint8))
                                        back_best_g = cp.asarray(np.full(n_bt * 16, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64))
                                        tot_bk = n_bt * n_bm * n_bm
                                        k_back(
                                            ((tot_bk + blk - 1) // blk,), (blk,),
                                            (
                                                back_t_g, np.uint32(n_bt), back_mv_g, back_mc_g, np.uint32(n_bm),
                                                np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift), back_best_g,
                                            ),
                                        )
                                        bk_host = cp.asnumpy(back_best_g)
                                        del back_t_g, back_mv_g, back_mc_g, back_best_g
                                        back_t_g = back_mv_g = back_mc_g = back_best_g = None
                                        bk_decoded = []
                                        bk_recon: list[int] = []
                                        for raw_pk in bk_host:
                                            pk_i = int(raw_pk)
                                            if pk_i == 0xFFFFFFFFFFFFFFFF:
                                                continue
                                            mode = (pk_i >> 54) & 0xF
                                            mi_b = (pk_i >> 45) & 0x1FF
                                            mj_b = (pk_i >> 36) & 0x1FF
                                            ti_b = (pk_i >> 28) & 0xFF
                                            if ti_b >= n_bt or mi_b >= n_bm or mj_b >= n_bm or mode > 9:
                                                continue
                                            Tv = bk_tgts[ti_b]
                                            m1 = bk_mults[mi_b][0]
                                            m2 = bk_mults[mj_b][0]
                                            e1 = e2 = None
                                            qv = 0
                                            if mode == 0 and m1 <= vl - Tv and (Tv + m1) % m2 == 0:
                                                u1 = Tv + m1; qv = u1 // m2; e1 = ("*", qv, m2, u1); e2 = ("-", u1, m1, Tv)
                                            elif mode == 1 and m1 <= vl - Tv and (Tv + m1) <= vl // m2:
                                                u1 = Tv + m1; qv = u1 * m2; e1 = ("/", qv, m2, u1); e2 = ("-", u1, m1, Tv)
                                            elif mode == 2 and Tv > m1 and (Tv - m1) % m2 == 0:
                                                u1 = Tv - m1; qv = u1 // m2; e1 = ("*", qv, m2, u1); e2 = ("+", u1, m1, Tv)
                                            elif mode == 3 and Tv > m1 and (Tv - m1) <= vl // m2:
                                                u1 = Tv - m1; qv = u1 * m2; e1 = ("/", qv, m2, u1); e2 = ("+", u1, m1, Tv)
                                            elif mode == 4 and Tv <= vl // m1 and Tv * m1 > m2:
                                                u1 = Tv * m1; qv = u1 - m2; e1 = ("+", qv, m2, u1); e2 = ("/", u1, m1, Tv)
                                            elif mode == 5 and Tv <= vl // m1 and m2 <= vl - Tv * m1:
                                                u1 = Tv * m1; qv = u1 + m2; e1 = ("-", qv, m2, u1); e2 = ("/", u1, m1, Tv)
                                            elif mode == 6 and Tv <= vl // m1 and (Tv * m1) % m2 == 0:
                                                u1 = Tv * m1; qv = u1 // m2; e1 = ("*", qv, m2, u1); e2 = ("/", u1, m1, Tv)
                                            elif mode == 7 and Tv % m1 == 0 and m2 <= vl - (Tv // m1):
                                                u1 = Tv // m1; qv = u1 + m2; e1 = ("-", qv, m2, u1); e2 = ("*", u1, m1, Tv)
                                            elif mode == 8 and Tv % m1 == 0 and (Tv // m1) > m2:
                                                u1 = Tv // m1; qv = u1 - m2; e1 = ("+", qv, m2, u1); e2 = ("*", u1, m1, Tv)
                                            elif mode == 9 and Tv % m1 == 0 and m2 > (Tv // m1):
                                                u1 = Tv // m1; qv = m2 - u1; e1 = ("-", m2, qv, u1); e2 = ("*", u1, m1, Tv)
                                            if qv > 0 and e1 is not None and e2 is not None:
                                                bk_decoded.append((Tv, qv, m1, m2, e1, e2))
                                                bk_recon.extend((qv, m1, m2))
                                        if bk_recon:
                                            _reconstruct_batch(bk_recon)
                                            for Tv, qv, m1, m2, e1, e2 in bk_decoded:
                                                rq = memo_val_recs.get(qv)
                                                rm1 = memo_val_recs.get(m1)
                                                rm2 = memo_val_recs.get(m2)
                                                if rq is None or rm1 is None or rm2 is None:
                                                    continue
                                                seq_b: list[tuple[str, int, int, int]] = []
                                                seen_b = set(s0_set)
                                                for st in rq + rm1 + rm2 + [e1, e2]:
                                                    if st[3] not in seen_b:
                                                        seen_b.add(st[3])
                                                        seq_b.append(st)
                                                avail_b = set(s0_set)
                                                ok_b = True
                                                for sop, sa, sb, srv in seq_b:
                                                    if sa not in avail_b or sb not in avail_b or apply_op(sop, sa, sb, vl) != srv:
                                                        ok_b = False
                                                        break
                                                    avail_b.add(srv)
                                                if ok_b and Tv in avail_b and seq_b:
                                                    g_cap = bk_gates.get(Tv, 60)
                                                    if len(seq_b) < g_cap:
                                                        prev_r = results.get(Tv)
                                                        if prev_r is None or len(seq_b) < prev_r[0]:
                                                            results[Tv] = (len(seq_b), seq_b)
                                                    if out_topk is not None:
                                                        out_topk.setdefault(Tv, []).append((len(seq_b), seq_b))
                                                    if out_tpair_edges is not None:
                                                        out_tpair_edges.extend(seq_b)
                            except Exception as exc_kb:
                                exc_kb.__traceback__ = None
                                diag_warn("cuda_k_back", f"k_backward_cone_probe failed on GPU {dev_id}", exc_kb)
                                _clear_exc_chain(exc_kb)
                                exc_kb = None

                        _ev_dt["kback"] = time.perf_counter() - _t_kb0
                        _ev_cnt["kback_hits"] = max(0, len(results) - _pre_kb_hits)
                        _t_hb0 = time.perf_counter()
                        _pre_hb_hits = len(results)
                        _ev_cnt["hb_n_b"] = 0
                        # True GPU Bidirectional Meet-in-the-Middle: 1-hop & 2-hop Backward Target-Cone Hash Table (`H_back` >< `D_fwd`)
                        if k_bd1 is not None and k_bd2 is not None and k_fmb is not None and len(target_queries) > 0 and n_pool >= 16 and (vl < (1 << 48) or len(results) > 0):
                            try:
                                prio_hq = [cq for cq in target_queries if 0 < cq[0] <= vl and (cq[0] not in results or results[cq[0]][0] >= 10) and (len(cq[2]) > 1 or int(cq[1]) >= 8)]
                                if not prio_hq:
                                    prio_hq = [cq for cq in target_queries if 0 < cq[0] <= vl]
                                tp_prio_set = set(tpair_targets) if tpair_targets else set()
                                prio_hq.sort(key=lambda cq: (0 if (not tp_prio_set or cq[0] in tp_prio_set) else 1, -int(cq[1]), -cq[0].bit_length()))
                                n_lanes_max = 1 if vl >= (1 << 61) else (8 if vl >= (1 << 60) else 16)
                                max_hb_tot = (min(96, max(48, len(prio_hq))) if n_lanes_max >= 8 else 8)
                                if hback_cap is not None and int(hback_cap) > 0:
                                    max_hb_tot = min(max_hb_tot, int(hback_cap))
                                hb_tgts_all = [cq[0] for cq in prio_hq[:max_hb_tot]]
                                hb_gates = {cq[0]: int(cq[1]) for cq in prio_hq[:max_hb_tot]}
                                hb_m_cands: list[int] = [int(v) for v in s0 if 2 <= v <= 100_000]
                                hb_m_cands.extend([int(v) for v in s0 if v > 100_000][:256])
                                if tpair_targets:
                                    hb_m_cands.extend(sorted(int(t) for t in tpair_targets if 2 <= int(t) <= min(vl, 1 << 32))[:64])
                                end_1m = _gpu_searchsorted_u64(cp, pool_gpu, 1_000_001)
                                if end_1m > 0:
                                    if end_1m > 2_000_000:
                                        st_lo_s = max(1, end_1m // 32_768)
                                        lo_p_s = pool_gpu[:end_1m:st_lo_s]
                                        lo_c_s = cost_gpu[:end_1m:st_lo_s]
                                        lo_hb_vals = cp.asnumpy(lo_p_s[(lo_c_s <= 4) & (lo_p_s >= 2)])
                                        hb_m_cands.extend(int(v) for v in lo_hb_vals[:1800])
                                        del lo_p_s, lo_c_s, lo_hb_vals
                                    else:
                                        lo_hb_idx = cp.where((cost_gpu[:end_1m] <= 4) & (pool_gpu[:end_1m] >= 2))[0]
                                        if len(lo_hb_idx) > 0:
                                            st_lo_h = max(1, int(len(lo_hb_idx)) // 1800)
                                            hb_m_cands.extend(int(v) for v in cp.asnumpy(pool_gpu[:end_1m][lo_hb_idx[::st_lo_h][:1800]]))
                                        del lo_hb_idx
                                hi_lim_hb = min(vl, 1 << 32)
                                if hi_lim_hb > 1_000_000:
                                    end_hi_hb = _gpu_searchsorted_u64(cp, pool_gpu, hi_lim_hb + 1)
                                    span_hi_hb = end_hi_hb - end_1m
                                    if span_hi_hb > 0:
                                        if span_hi_hb > 2_000_000:
                                            st_hi_s = max(1, span_hi_hb // 32_768)
                                            hi_p_s = pool_gpu[end_1m:end_hi_hb:st_hi_s]
                                            hi_c_s = cost_gpu[end_1m:end_hi_hb:st_hi_s]
                                            hi_hb_vals = cp.asnumpy(hi_p_s[hi_c_s <= 5])
                                            hb_m_cands.extend(int(v) for v in hi_hb_vals[:1800])
                                            del hi_p_s, hi_c_s, hi_hb_vals
                                        else:
                                            hi_hb_idx = cp.where(cost_gpu[end_1m:end_hi_hb] <= 5)[0]
                                            if len(hi_hb_idx) > 0:
                                                st_hi_h = max(1, int(len(hi_hb_idx)) // 1800)
                                                hb_m_cands.extend(int(v) for v in cp.asnumpy(pool_gpu[end_1m:end_hi_hb][hi_hb_idx[::st_hi_h][:1800]]))
                                            del hi_hb_idx
                                if len(hb_m_cands) < 512 and n_y > 0:
                                    hb_m_cands.extend(int(v) for v in cp.asnumpy(y_arr[:1024]) if 2 <= int(v) <= hi_lim_hb)
                                hb_m_uniq = sorted({v for v in hb_m_cands if 2 <= v <= vl})[:3584]
                                if hb_tgts_all and hb_m_uniq:
                                    hm_np = np.array(hb_m_uniq, dtype=np.uint64)
                                    hm_pos = cp.clip(cp.searchsorted(pool_gpu, cp.asarray(hm_np)), 0, n_pool - 1)
                                    hm_fv = cp.asnumpy(pool_gpu[hm_pos])
                                    hm_fc = cp.asnumpy(cost_gpu[hm_pos])
                                    hb_mults = [
                                        (mv, int(fc)) for mv, fv, fc in zip(hb_m_uniq, hm_fv, hm_fc)
                                        if int(fv) == mv and int(fc) <= 6
                                    ]
                                    _hb_by_band: dict[int, list[tuple[int, int]]] = {0: [], 1: [], 2: [], 3: []}
                                    for _it in sorted(hb_mults, key=lambda it: (0 if (it[0] & (it[0] - 1)) == 0 else 1, it[1], it[0])):
                                        _bl = int(_it[0]).bit_length()
                                        _bk = 0 if _bl <= 10 else (1 if _bl <= 20 else (2 if _bl <= 32 else 3))
                                        _hb_by_band[_bk].append(_it)
                                    _hb_strat: list[tuple[int, int]] = []
                                    _hb_idx = {0: 0, 1: 0, 2: 0, 3: 0}
                                    while len(_hb_strat) < len(hb_mults):
                                        _prog = False
                                        for _bk in (2, 1, 0, 3, 2, 1):
                                            _i = _hb_idx[_bk]
                                            if _i < len(_hb_by_band[_bk]):
                                                _hb_strat.append(_hb_by_band[_bk][_i])
                                                _hb_idx[_bk] = _i + 1
                                                _prog = True
                                        if not _prog:
                                            break
                                    hb_mults = _hb_strat
                                    if hb_mults:
                                        n_hm = len(hb_mults)
                                        b_free_now = int(safe_vram)
                                        if callable(mem_info_fn):
                                            try:
                                                try:
                                                    cp.get_default_memory_pool().free_all_blocks()
                                                except Exception:
                                                    pass
                                                try:
                                                    cp.get_default_pinned_memory_pool().free_all_blocks()
                                                except Exception:
                                                    pass
                                                b_free_now = int(mem_info_fn()[0])
                                            except Exception:
                                                pass
                                        if n_pool >= 500_000 and b_free_now >= (2800 << 20):
                                            b_ht_pow = 26
                                            max_b = 16_777_215
                                        elif n_pool >= 200_000 and b_free_now >= (1600 << 20):
                                            b_ht_pow = 25
                                            max_b = 12_000_000
                                        elif n_pool >= 80_000 and b_free_now >= (450 << 20):
                                            b_ht_pow = 23
                                            max_b = 4_000_000
                                        elif n_pool >= 10_000 and b_free_now >= (200 << 20):
                                            b_ht_pow = 21
                                            max_b = 900_000
                                        else:
                                            b_ht_pow = 16
                                            max_b = 20_000
                                        b_ht_cap = 1 << b_ht_pow
                                        b_mask = np.uint64(b_ht_cap - 1)
                                        hb_mv_g = cp.asarray(np.array([x[0] for x in hb_mults], dtype=np.uint64))
                                        hb_mc_g = cp.asarray(np.array([x[1] for x in hb_mults], dtype=np.uint8))
                                        ht_bk_g = cp.zeros(b_ht_cap, dtype=cp.uint64)
                                        ht_bs_g = cp.zeros(b_ht_cap, dtype=cp.uint32)
                                        b_vals_g = cp.zeros(max_b, dtype=cp.uint64)
                                        b_meta_g = cp.zeros(max_b, dtype=cp.uint64)
                                        b_cnt_g = cp.zeros(1, dtype=cp.uint32)
                                        meet_best_g = cp.empty(n_lanes_max * 16, dtype=cp.uint64)
                                        all_hb_decoded: list[tuple[int, list[int], list[tuple[str, int, int, int]]]] = []
                                        all_hb_recon: list[int] = []

                                        def _back_step_edge(mode: int, m_val: int, u_prev: int, u_next: int) -> Optional[tuple[str, int, int, int]]:
                                            if mode == 0 and u_prev == u_next + m_val:
                                                return ("-", u_prev, m_val, u_next)
                                            if mode == 1 and u_prev + m_val == u_next:
                                                return ("+", u_prev, m_val, u_next)
                                            if mode == 2 and m_val > u_prev and m_val - u_prev == u_next:
                                                return ("-", m_val, u_prev, u_next)
                                            if mode == 3 and m_val > 1 and u_prev * m_val == u_next:
                                                return ("*", u_prev, m_val, u_next)
                                            if mode == 4 and m_val > 1 and (u_prev % m_val) == 0 and (u_prev // m_val) == u_next:
                                                return ("/", u_prev, m_val, u_next)
                                            return None

                                        for hb_off in range(0, len(hb_tgts_all), n_lanes_max):
                                            hb_batch = hb_tgts_all[hb_off : hb_off + n_lanes_max]
                                            n_ht_t = len(hb_batch)
                                            if hb_off > 0:
                                                ht_bk_g.fill(0)
                                                ht_bs_g.fill(0)
                                                b_cnt_g.fill(0)
                                            meet_slice = meet_best_g[: n_ht_t * 16]
                                            meet_slice.fill(np.uint64(0xFFFFFFFFFFFFFFFF))
                                            hb_t_g = cp.asarray(np.array(hb_batch, dtype=np.uint64))
                                            tot_d1 = n_ht_t * n_hm
                                            k_bd1(
                                                ((tot_d1 + blk - 1) // blk,), (blk,),
                                                (
                                                    hb_t_g, np.uint32(n_ht_t), hb_mv_g, hb_mc_g, np.uint32(n_hm),
                                                    np.uint64(vl), ht_bk_g, ht_bs_g, b_mask,
                                                    b_vals_g, b_meta_g, b_cnt_g, np.uint32(max_b),
                                                ),
                                            )
                                            del hb_t_g
                                            n_d1 = min(int(b_cnt_g.item()), max_b)
                                            if n_d1 > 0 and max_b > n_d1 + 1024:
                                                fast_hb = (hback_cap is not None and 0 < int(hback_cap) <= 32)
                                                if fast_hb:
                                                    n_m2 = min(n_hm, 640)
                                                    d1_lim = min(n_d1, 96_000)
                                                else:
                                                    n_m2 = min(n_hm, 960 if max_b >= 8_000_000 else 512)
                                                    d1_lim = min(n_d1, 160_000 if max_b >= 8_000_000 else 64_000)
                                                    if max_b >= 16_000_000:
                                                        n_m2 = min(n_hm, 1280)
                                                        d1_lim = min(n_d1, 240_000)
                                                tot_d2 = d1_lim * n_m2
                                                k_bd2(
                                                    ((tot_d2 + blk - 1) // blk,), (blk,),
                                                    (
                                                        np.uint32(0), np.uint32(d1_lim), hb_mv_g, hb_mc_g, np.uint32(n_m2),
                                                        np.uint64(vl), ht_bk_g, ht_bs_g, b_mask,
                                                        b_vals_g, b_meta_g, b_cnt_g, np.uint32(max_b),
                                                    ),
                                                )
                                            n_b = min(int(b_cnt_g.item()), max_b)
                                            _ev_cnt["hb_n_b"] = max(_ev_cnt["hb_n_b"], n_b)
                                            if n_b <= 0:
                                                continue
                                            hb_lanes = min(n_lanes_max, n_ht_t)
                                            if k_bpf is not None:
                                                k_bpf(
                                                    ((n_b + blk - 1) // blk,), (blk,),
                                                    (
                                                        b_vals_g, b_meta_g, np.uint32(n_b),
                                                        ht_gpu, ht_mask, np.uint32(shift),
                                                        meet_slice,
                                                    ),
                                                )
                                            else:
                                                k_fmb(
                                                    ((n_pool + blk - 1) // blk,), (blk,),
                                                    (
                                                        pool_gpu, cost_gpu, np.uint32(n_pool),
                                                        ht_bk_g, ht_bs_g, b_mask, b_meta_g, np.uint32(n_b),
                                                        np.uint32(hb_lanes), meet_slice,
                                                    ),
                                                )
                                            meet_np = np.asarray(cp.asnumpy(meet_slice), dtype=np.uint64)
                                            hit_pks = meet_np[meet_np != np.uint64(0xFFFFFFFFFFFFFFFF)].tolist()
                                            if not hit_pks:
                                                continue
                                            need_slots = sorted({pk & 0xFFFFFF for pk in hit_pks if (pk & 0xFFFFFF) < n_b})
                                            slot_idx_g = cp.asarray(np.array(need_slots, dtype=np.int64))
                                            sl_vals_h = cp.asnumpy(b_vals_g[slot_idx_g])
                                            sl_meta_h = cp.asnumpy(b_meta_g[slot_idx_g])
                                            del slot_idx_g
                                            b_slot_map = {sl: (int(vv), int(mm)) for sl, vv, mm in zip(need_slots, sl_vals_h, sl_meta_h)}
                                            par_slots = sorted({
                                                (mm >> 8) & 0xFFFFFF for _, (_, mm) in b_slot_map.items()
                                                if ((mm >> 48) & 3) == 2 and ((mm >> 8) & 0xFFFFFF) < n_b and ((mm >> 8) & 0xFFFFFF) not in b_slot_map
                                            })
                                            if par_slots:
                                                p_idx_g = cp.asarray(np.array(par_slots, dtype=np.int64))
                                                pv_h = cp.asnumpy(b_vals_g[p_idx_g])
                                                pm_h = cp.asnumpy(b_meta_g[p_idx_g])
                                                del p_idx_g
                                                for sl, vv, mm in zip(par_slots, pv_h, pm_h):
                                                    b_slot_map[sl] = (int(vv), int(mm))

                                            hit_pis = sorted({(pk >> 24) & 0xFFFFFFF for pk in hit_pks if ((pk >> 62) & 1) == 0 and ((pk >> 24) & 0xFFFFFFF) < n_pool})
                                            pi_val_map = (
                                                dict(zip(hit_pis, [int(x) for x in cp.asnumpy(pool_gpu[cp.asarray(np.array(hit_pis, dtype=np.int64))])]))
                                                if hit_pis else {}
                                            )
                                            for pk in hit_pks:
                                                sl = pk & 0xFFFFFF
                                                if sl not in b_slot_map:
                                                    continue
                                                b_val, b_m = b_slot_map[sl]
                                                if (pk >> 62) & 1:
                                                    v_fwd = b_val
                                                else:
                                                    pi = (pk >> 24) & 0xFFFFFFF
                                                    if pi >= n_pool:
                                                        continue
                                                    v_fwd = pi_val_map.get(pi, -1)
                                                    if v_fwd != b_val:
                                                        continue
                                                ti_h = (b_m >> 50) & 0xFF
                                                hop_h = (b_m >> 48) & 3
                                                mode_h = (b_m >> 44) & 0xF
                                                mi_h = (b_m >> 32) & 0xFFF
                                                par_h = (b_m >> 8) & 0xFFFFFF
                                                if ti_h >= n_ht_t or mi_h >= n_hm:
                                                    continue
                                                Tv = hb_batch[ti_h]
                                                m_cur = hb_mults[mi_h][0]
                                                if hop_h == 1:
                                                    e1 = _back_step_edge(mode_h, m_cur, v_fwd, Tv)
                                                    if e1 is not None:
                                                        all_hb_decoded.append((Tv, [v_fwd, m_cur], [e1]))
                                                        all_hb_recon.extend((v_fwd, m_cur))
                                                elif hop_h == 2 and par_h in b_slot_map:
                                                    u1_val, p_meta = b_slot_map[par_h]
                                                    p_mode = (p_meta >> 44) & 0xF
                                                    p_mi = (p_meta >> 32) & 0xFFF
                                                    p_ti = (p_meta >> 50) & 0xFF
                                                    if p_ti == ti_h and p_mi < n_hm:
                                                        m_par = hb_mults[p_mi][0]
                                                        e1 = _back_step_edge(mode_h, m_cur, v_fwd, u1_val)
                                                        e2 = _back_step_edge(p_mode, m_par, u1_val, Tv)
                                                        if e1 is not None and e2 is not None:
                                                            all_hb_decoded.append((Tv, [v_fwd, m_cur, m_par], [e1, e2]))
                                                            all_hb_recon.extend((v_fwd, m_cur, m_par))
                                        if all_hb_recon:
                                            _reconstruct_batch(all_hb_recon)
                                            for Tv, need_parts, tail_e in all_hb_decoded:
                                                part_recs = [memo_val_recs.get(vp) for vp in need_parts]
                                                if any(pr is None for pr in part_recs):
                                                    continue
                                                seq_h: list[tuple[str, int, int, int]] = []
                                                seen_h = set(s0_set)
                                                for pr in part_recs:
                                                    for st in pr:  # type: ignore[union-attr]
                                                        if st[3] not in seen_h:
                                                            seen_h.add(st[3])
                                                            seq_h.append(st)
                                                ok_h = True
                                                for sop, sa, sb, srv in tail_e:
                                                    if sa not in seen_h or sb not in seen_h or apply_op(sop, sa, sb, vl) != srv:
                                                        ok_h = False
                                                        break
                                                    seen_h.add(srv)
                                                    seq_h.append((sop, sa, sb, srv))
                                                if ok_h and Tv in seen_h and seq_h:
                                                    g_cap = hb_gates.get(Tv, 60)
                                                    if len(seq_h) < g_cap:
                                                        prev_r = results.get(Tv)
                                                        if prev_r is None or len(seq_h) < prev_r[0]:
                                                            results[Tv] = (len(seq_h), seq_h)
                                                    if out_topk is not None:
                                                        out_topk.setdefault(Tv, []).append((len(seq_h), seq_h))
                                                    if out_tpair_edges is not None:
                                                        out_tpair_edges.extend(seq_h)
                                _record_gpu_peak_stats(dev_id, n_dict, n_y, cp)
                            except Exception as exc_hb:
                                exc_hb.__traceback__ = None
                                diag_warn("cuda_h_back", f"H_back probe failed on GPU {dev_id}", exc_hb)
                                _clear_exc_chain(exc_hb)
                                exc_hb = None
                            finally:
                                hb_t_g = hb_mv_g = hb_mc_g = ht_bk_g = ht_bs_g = b_vals_g = b_meta_g = b_cnt_g = meet_best_g = meet_slice = _back_step_edge = None
                                try:
                                    cp.get_default_memory_pool().free_all_blocks()
                                except Exception:
                                    pass

                        _ev_dt["hback"] = time.perf_counter() - _t_hb0
                        _ev_cnt["hback_hits"] = max(0, len(results) - _pre_hb_hits)
                        _t_r20 = time.perf_counter()
                        if (round2_expand_fn is not None or round2_spec is not None) and n_pool >= 16:
                            try:
                                if callable(round2_expand_fn):
                                    r2_plan = round2_expand_fn(results, out_topk, out_hubs, out_tpair_edges)
                                else:
                                    r2_plan = _build_r2_plan_from_spec(
                                        round2_spec, results, out_topk, out_hubs, s0_set, vl,  # type: ignore[arg-type]
                                    )
                                if round2_spec is not None:
                                    round2_spec["__ran__"] = True
                                if r2_plan:
                                    r2_hubs, r2_rem_q, r2_rad = r2_plan
                                    if r2_hubs:
                                        r2_arr_np = np.array([int(v) for v in r2_hubs if 1 < int(v) <= vl], dtype=np.uint64)
                                        if len(r2_arr_np) > 0:
                                            r2_pos_g = cp.clip(cp.searchsorted(pool_gpu, cp.asarray(r2_arr_np)), 0, n_pool - 1)
                                            r2_fv_h = cp.asnumpy(pool_gpu[r2_pos_g])
                                            r2_in_pool = [int(v) for v, fv in zip(r2_arr_np, r2_fv_h) if int(fv) == int(v)]
                                            del r2_pos_g
                                            if r2_in_pool:
                                                r2_add_g = cp.asarray(np.array(r2_in_pool, dtype=np.uint64))
                                                r2_c_g = cp.clip(cost_gpu[cp.searchsorted(pool_gpu, r2_add_g)], 0, int(tag_mask)).astype(cp.uint64)
                                                yc_u = cp.clip(yc_arr, 0, int(tag_mask)).astype(cp.uint64)
                                                yp_cat = cp.sort(cp.concatenate([(y_arr << sh_u) | yc_u, (r2_add_g << sh_u) | r2_c_g]))
                                                del r2_add_g, r2_c_g, yc_u
                                                ys2 = yp_cat >> sh_u
                                                yc2 = (yp_cat & cp.uint64(tag_mask)).astype(cp.uint8)
                                                del yp_cat
                                                ym2 = cp.empty(len(ys2), dtype=cp.bool_)
                                                ym2[0] = True
                                                ym2[1:] = ys2[1:] != ys2[:-1]
                                                y_arr = cp.ascontiguousarray(ys2[ym2])
                                                yc_arr = cp.ascontiguousarray(yc2[ym2])
                                                del ys2, yc2, ym2
                                                n_y = int(len(y_arr))
                                    flat_q2: list[tuple[int, int, int, int, int]] = []
                                    for ti2, (_, _, qlist2) in enumerate(r2_rem_q):
                                        for qv2, bc2, bop2, bn2 in qlist2:
                                            if 0 < qv2 <= vl:
                                                flat_q2.append((qv2, ti2, bc2, bop2, bn2))
                                    if flat_q2:
                                        n_q2_tot = len(flat_q2)
                                        n_r2_t = len(r2_rem_q)
                                        for fq2_off in range(0, n_q2_tot, 60000):
                                            fq2_sub = flat_q2[fq2_off : fq2_off + 60000]
                                            nq2 = len(fq2_sub)
                                            best2_init = np.array(
                                                [(min(255, min(int(cq[1]), results[cq[0]][0] if cq[0] in results else int(cq[1]))) << 56) | 0x00FFFFFFFFFFFFFF for cq in r2_rem_q],
                                                dtype=np.uint64,
                                            )
                                            best2_g = cp.asarray(best2_init)
                                            topk2_g = (
                                                cp.asarray(np.full(n_r2_t * 32, sentinel_fill, dtype=np.uint64))
                                                if out_topk is not None else 0
                                            )
                                            q2_v_g = cp.asarray(np.array([x[0] for x in fq2_sub], dtype=np.uint64))
                                            q2_t_g = cp.asarray(np.array([x[1] for x in fq2_sub], dtype=np.uint32))
                                            q2_b_g = cp.asarray(np.array([x[2] for x in fq2_sub], dtype=np.uint8))
                                            try:
                                                _run_probe_pass(q2_v_g, q2_t_g, q2_b_g, nq2, best2_g, topk2_g, 0, 0, rad_override=int(r2_rad))
                                                b2_h = cp.asnumpy(best2_g)
                                                r2_pks = [(int(b2_h[ti2]), r2_rem_q[ti2][0], int(r2_rem_q[ti2][1]), []) for ti2 in range(n_r2_t)]
                                                for tv_r2, st_r2 in _decode_pk_batch(r2_pks, fq2_sub):
                                                    prev_r2 = results.get(tv_r2)
                                                    if prev_r2 is None or len(st_r2) < prev_r2[0]:
                                                        results[tv_r2] = (len(st_r2), st_r2)
                                                    if out_tpair_edges is not None:
                                                        out_tpair_edges.extend(st_r2)
                                                if out_topk is not None:
                                                    tk2_h = cp.asnumpy(topk2_g)
                                                    tk2_list = _extract_topk_pks(tk2_h, r2_rem_q)
                                                    if tk2_list:
                                                        for tv_r2, st_r2 in _decode_pk_batch(tk2_list, fq2_sub):
                                                            out_topk.setdefault(tv_r2, []).append((len(st_r2), st_r2))
                                            finally:
                                                del q2_v_g, q2_t_g, q2_b_g, best2_g
                                                if not isinstance(topk2_g, int):
                                                    del topk2_g
                            except Exception as exc_r2:
                                diag_warn("gpu_disc_r2_resident", f"Resident Round-2 pass failed on GPU {dev_id}", exc_r2)
                                exc_r2.__traceback__ = None
                                _clear_exc_chain(exc_r2)

                        _ev_dt["r2"] = time.perf_counter() - _t_r20
                        _record_gpu_peak_stats(dev_id, n_dict, n_y, cp)
                        _emit_gpu_event(
                            "probe_kernels", dev_id,
                            n_q=n_q_all, q_chunks=_ev_cnt.get("s1_chunks", 0),
                            dt_dense_s=round(_ev_dt.get("dense", 0.0), 4), hits_dense=_ev_cnt.get("dense_hits", 0),
                            dt_s1_s=round(_ev_dt.get("s1", 0.0), 4), hits_s1=_ev_cnt.get("s1_hits", 0),
                            dt_near_s=round(_ev_dt.get("near", 0.0), 4),
                            dt_qnear_s=round(_ev_dt.get("qnear", 0.0), 4), hits_qnear=_ev_cnt.get("qnear_hits", 0),
                            dt_tp_s=round(_ev_dt.get("tp_res", 0.0), 4), tp_edges=_ev_cnt.get("tp_edges", 0), hubs=_ev_cnt.get("hubs", 0),
                            dt_hops_s=round(_ev_dt.get("hops", 0.0), 4), hits_hop=_ev_cnt.get("hop_hits", 0),
                            dt_kback_s=round(_ev_dt.get("kback", 0.0), 4), hits_kback=_ev_cnt.get("kback_hits", 0),
                            dt_hback_s=round(_ev_dt.get("hback", 0.0), 4), hb_n_b=_ev_cnt.get("hb_n_b", 0), hits_hback=_ev_cnt.get("hback_hits", 0),
                            dt_r2_s=round(_ev_dt.get("r2", 0.0), 4), total_hits=len(results),
                        )
                        return results

                    finally:
                        _nd_cl = locals().get('n_dict', 0)
                        _expand_bfs = _reconstruct_batch = _run_probe_pass = _extract_topk_pks = _decode_pk_batch = _extract_shrinking_residuals = round2_expand_fn = None
                        _release_dict_vals = None
                        ht_gpu = dict_vals = dict_meta = d_count = s1_gpu = s0_gpu = s0_costs_g = vl_u = sh_u = None
                        dict_vals_h = dict_meta_h = pool_gpu = cost_gpu = pool_didx_h = pool_didx_gpu = None
                        y_arr = yc_arr = pivots_gpu = best_gpu = topk_gpu = rem_slots_gpu = None
                        dense_y_g = dense_yc_g = dense_best_g = near_best_g = near_rem_g = None
                        tp_vals_g = tp_mvals_g = tp_mcost_g = tp_best_g = tp_rem_g = None
                        tp_vals_res_g = top_hubs_g = back_t_g = back_mv_g = back_mc_g = back_best_g = None
                        hb_t_g = hb_mv_g = hb_mc_g = ht_bk_g = ht_bs_g = b_vals_g = b_meta_g = b_cnt_g = meet_best_g = None
                        ch_qv_g = ch_qt_g = ch_bc_g = ch_best_g = ch_rem_g = lo_p4 = lo_c4 = None
                        q_vals_g = q_tidx_g = q_basec_g = cq_v_g = cq_t_g = cq_b_g = dense_idx_g = None
                        r2_pos_g = r2_add_g = r2_c_g = q2_v_g = q2_t_g = q2_b_g = best2_g = topk2_g = None
                        y_sub = yc_sub = y_use = yc_use = qdiv_y_g = qdiv_yc_g = qn_best_g = qn_rem_g = None
                        bm_pos = bm_fv = bm_fc = bm_np = r2_arr_np = r2_fv_h = exc_kb = exc_hb = exc_r2 = None
                        _pass_chunks = _core_q = _bop_q = fq_sub = _sub = fq2_sub = best2_init = b2_h = tk2_h = None
                        s1_rem_chunks = s2_items = cur_hop_items = near_s2_items = r2_rem_q = flat_q2 = r2_fb = None
                        _release_cupy_dev_memory(cp, dev_id, do_gc=True, free_all_pinned=True)

                if require_nvrtc and callable(getattr(cp, "RawKernel", None)):
                    raise RuntimeError(_CUDA_LAST_ERROR or f"NVRTC CUDA kernels unavailable on GPU {dev_id}")

                # Vectorized CuPy fallback (environments without NVRTC RawKernel, e.g. mocked test backends)
                eff_max_s2 = min(eff_max_s2, 120_000)
                eff_max_y = min(eff_max_y, 8_192)
                s1_map: dict[int, tuple[str, int, int]] = {}
                for i, a in enumerate(s0):
                    for b in s0[i:]:
                        for op in ("+", "*", "-", "/"):
                            rv = apply_op(op, a, b, vl)
                            if rv is not None and rv not in s0_set and rv not in s1_map:
                                s1_map[rv] = (op, a, b)
                        if a != b:
                            for op in ("-", "/"):
                                rv = apply_op(op, b, a, vl)
                                if rv is not None and rv not in s0_set and rv not in s1_map:
                                    s1_map[rv] = (op, b, a)
                s1_vals = sorted(s1_map.keys())
                if not s1_vals:
                    return {}
                s1_gpu = cp.asarray(np.array(s1_vals, dtype=np.uint64))

                def _pack(arr, cost_tag: int):
                    c_u = cp.uint64(min(cost_tag, tag_mask))
                    return (arr << sh_u) | c_u

                def _gen_op_chunks(src_gpu, rhs_gpu, cost_tag: int, max_emit: int):
                    parts = []
                    emitted = 0
                    rhs_nz = rhs_gpu[rhs_gpu > 0]
                    c_rows = max(256, min(4096, 1_500_000 // max(1, len(rhs_gpu))))
                    n_src = int(len(src_gpu))
                    est_raw = n_src * max(1, len(rhs_gpu)) * 4
                    stride = max(1, est_raw // max(1, max_emit))
                    for p_off in range(stride):
                        sub_src = src_gpu[p_off::stride] if stride > 1 else src_gpu
                        for st in range(0, len(sub_src), c_rows):
                            if emitted >= max_emit:
                                break
                            blk = sub_src[st : st + c_rows]
                            sums = (blk[:, None] + rhs_gpu[None, :]).ravel()
                            sums = sums[(sums > 0) & (sums <= vl_u)]
                            diffs = cp.abs(blk[:, None].astype(cp.int64) - rhs_gpu[None, :].astype(cp.int64)).ravel().astype(cp.uint64)
                            diffs = diffs[(diffs > 0) & (diffs <= vl_u)]
                            q_lim = vl_u // rhs_nz[None, :]
                            prods = (blk[:, None] * rhs_nz[None, :])[blk[:, None] <= q_lim]
                            prods = prods[(prods > 0) & (prods <= vl_u)]
                            blk_cat = cp.concatenate([_pack(sums, cost_tag), _pack(diffs, cost_tag), _pack(prods, cost_tag)])
                            if len(blk_cat) > 0:
                                parts.append(blk_cat)
                                emitted += int(len(blk_cat))
                        if emitted >= max_emit:
                            break
                    return parts

                def _sort_dedup(raw_parts: list, cap: int):
                    packed = cp.concatenate(raw_parts)
                    raw_parts.clear()
                    sp = cp.sort(packed)
                    del packed
                    vs = sp >> sh_u
                    cs = (sp & cp.uint64(tag_mask)).astype(cp.uint8)
                    del sp
                    um = cp.empty(len(vs), dtype=cp.bool_)
                    um[0] = True
                    um[1:] = vs[1:] != vs[:-1]
                    out_v = cp.ascontiguousarray(vs[um][:cap])
                    out_c = cp.ascontiguousarray(cs[um][:cap])
                    del vs, cs, um
                    return out_v, out_c

                raw_l2 = [_pack(s0_gpu[s0_gpu > 0], 0), _pack(s1_gpu, 1)]
                raw_l2.extend(_gen_op_chunks(s1_gpu, s0_gpu, 2, max_emit=max(50_000, eff_max_s2)))
                pool_gpu, cost_gpu = _sort_dedup(raw_l2, eff_max_s2)

                sqrt_vl = int(math.isqrt(vl))
                s1_lo_cpu = [v for v in s1_vals if 1 < v <= sqrt_vl][:7500]
                s1_lo_set = set(s1_lo_cpu)
                s1_small_cpu = [v for v in s1_vals if v > 1][:1200]
                s1_small_set = set(s1_small_cpu)
                step_b1 = max(1, len(s1_vals) // 650)
                s1_off = 1 if (y_shard_offset & 1) else 0
                s1_bank_raw = sorted(
                    set(s1_vals[s1_off:320:2] if len(s1_vals) > 800 else s1_vals[:320])
                    | set(s1_vals[s1_off::step_b1])
                    | set(s1_vals[-140:])
                )[:850]
                s1_bank_cpu = (
                    (list(reversed(s1_bank_raw)) if (y_shard_offset & 1) else s1_bank_raw)
                    if max_cost_pool >= 4 else []
                )

                if max_cost_pool >= 3 and len(pool_gpu) < int(eff_max_s2 * 0.90):
                    rem_slots = eff_max_s2 - int(len(pool_gpu))
                    l2_only = pool_gpu[cost_gpu == 2]
                    extra_parts = [((pool_gpu << sh_u) | cost_gpu.astype(cp.uint64))]
                    if len(l2_only) > 0:
                        extra_parts.extend(_gen_op_chunks(l2_only, s0_gpu, 3, max_emit=int(rem_slots * 0.72)))
                    if s1_lo_cpu:
                        s1_lo_gpu = cp.asarray(np.array(s1_lo_cpu[:5000], dtype=np.uint64))
                        p2_ok = s1_lo_gpu[:, None] <= (vl_u // s1_lo_gpu[None, :])
                        p2 = (s1_lo_gpu[:, None] * s1_lo_gpu[None, :])[p2_ok]
                        p2 = p2[(p2 > 0) & (p2 <= vl_u)][: max(50_000, int(rem_slots * 0.25))]
                        if len(p2) > 0:
                            extra_parts.append(_pack(p2, 3))
                        del s1_lo_gpu, p2_ok, p2
                    if len(s1_small_cpu) >= 2 and rem_slots > 40_000:
                        s1_sm_gpu = cp.asarray(np.array(s1_small_cpu[:1200], dtype=np.uint64))
                        s_add = (s1_sm_gpu[:, None] + s1_sm_gpu[None, :]).ravel()
                        s_add = s_add[(s_add > 0) & (s_add <= vl_u)]
                        s_sub = cp.abs(s1_sm_gpu[:, None].astype(cp.int64) - s1_sm_gpu[None, :].astype(cp.int64)).ravel().astype(cp.uint64)
                        s_sub = s_sub[(s_sub > 0) & (s_sub <= vl_u)]
                        if len(s_add) > 0:
                            extra_parts.append(_pack(s_add[: int(rem_slots * 0.12)], 3))
                        if len(s_sub) > 0:
                            extra_parts.append(_pack(s_sub[: int(rem_slots * 0.12)], 3))
                        del s1_sm_gpu, s_add, s_sub
                    if max_cost_pool >= 4 and s1_bank_cpu and len(l2_only) > 0 and rem_slots > 200_000:
                        s1_bk_gpu = cp.asarray(np.array(s1_bank_cpu, dtype=np.uint64))
                        extra_parts.extend(_gen_op_chunks(l2_only, s1_bk_gpu, 4, max_emit=max(50_000, int(rem_slots * 0.35))))
                        del s1_bk_gpu
                    del l2_only, pool_gpu, cost_gpu
                    pool_gpu, cost_gpu = _sort_dedup(extra_parts, eff_max_s2)

                n_pool = int(len(pool_gpu))
                if n_pool == 0:
                    return {}
                y_arr, yc_arr = _build_y_bank(cp, pool_gpu, cost_gpu, s0_gpu, s1_gpu, eff_max_y, y_shard_offset, sh_u, tag_mask)
                n_y = int(len(y_arr))

                def _rec_l2(val: int) -> Optional[list[tuple[str, int, int, int]]]:
                    if val in s0_set:
                        return []
                    if val in s1_map:
                        op, a, b = s1_map[val]
                        return [(op, a, b, val)]
                    for b in s0:
                        if val > b and (val - b) in s1_map:
                            a = val - b; op1, p1, q1 = s1_map[a]
                            return [(op1, p1, q1, a), ("+", a, b, val)]
                        if val + b <= vl and (val + b) in s1_map:
                            a = val + b; op1, p1, q1 = s1_map[a]
                            return [(op1, p1, q1, a), ("-", a, b, val)]
                        if b > val and (b - val) in s1_map:
                            a = b - val; op1, p1, q1 = s1_map[a]
                            return [(op1, p1, q1, a), ("-", b, a, val)]
                        if b > 1 and val % b == 0 and (val // b) in s1_map:
                            a = val // b; op1, p1, q1 = s1_map[a]
                            return [(op1, p1, q1, a), ("*", a, b, val)]
                    return None

                def _cand_inv_l2(target_v: int, rhs_list: list[int], *, rhs_is_s1: bool) -> Optional[list[tuple[str, int, int, int]]]:
                    for b in rhs_list:
                        cands = []
                        if target_v > b:
                            cands.append((target_v - b, "+", target_v - b, b))
                        if target_v + b <= vl:
                            cands.append((target_v + b, "-", target_v + b, b))
                        if b > target_v:
                            cands.append((b - target_v, "-", b, b - target_v))
                        if b > 1 and target_v % b == 0:
                            cands.append((target_v // b, "*", target_v // b, b))
                        for base_sub, tail_op, oa, ob in cands:
                            st = _rec_l2(base_sub)
                            if st is not None:
                                if rhs_is_s1:
                                    opb, pb, qb = s1_map[b]
                                    return st + [(opb, pb, qb, b), (tail_op, oa, ob, target_v)]
                                return st + [(tail_op, oa, ob, target_v)]
                    return None

                def _reconstruct_val(target_v: int) -> Optional[list[tuple[str, int, int, int]]]:
                    r2 = _rec_l2(target_v)
                    if r2 is not None:
                        return r2
                    rsq = math.isqrt(target_v)
                    if rsq > 1 and rsq * rsq == target_v and rsq in s1_map:
                        op1, p1, q1 = s1_map[rsq]
                        return [(op1, p1, q1, rsq), ("*", rsq, rsq, target_v)]
                    for a in s1_lo_cpu:
                        if target_v % a == 0:
                            b = target_v // a
                            if b in s1_lo_set:
                                op1, p1, q1 = s1_map[a]
                                st = [(op1, p1, q1, a)]
                                if b != a:
                                    op2, p2, q2 = s1_map[b]
                                    st.append((op2, p2, q2, b))
                                st.append(("*", a, b, target_v))
                                return st
                    if max_cost_pool >= 3 and s1_small_cpu:
                        for a in s1_small_cpu:
                            b_add = target_v - a
                            if b_add > 0 and b_add in s1_small_set:
                                op1, p1, q1 = s1_map[a]
                                st = [(op1, p1, q1, a)]
                                if b_add != a:
                                    op2, p2, q2 = s1_map[b_add]
                                    st.append((op2, p2, q2, b_add))
                                st.append(("+", a, b_add, target_v))
                                return st
                            b_sub = target_v + a
                            if b_sub <= vl and b_sub in s1_small_set:
                                op1, p1, q1 = s1_map[b_sub]
                                op2, p2, q2 = s1_map[a]
                                st = [(op1, p1, q1, b_sub)]
                                if a != b_sub:
                                    st.append((op2, p2, q2, a))
                                st.append(("-", b_sub, a, target_v))
                                return st
                    if max_cost_pool >= 3:
                        st3 = _cand_inv_l2(target_v, s0, rhs_is_s1=False)
                        if st3 is not None:
                            return st3
                    if max_cost_pool >= 4 and s1_bank_cpu:
                        return _cand_inv_l2(target_v, s1_bank_cpu, rhs_is_s1=True)
                    return None

                def _vec_xy_probe(q_val: int, bc_val: int, cap_c: int, *, collect_small: bool = False):
                    qu = cp.uint64(q_val)
                    di = _gpu_searchsorted_u64(cp, pool_gpu, q_val)
                    out_direct = None
                    if di < n_pool and int(pool_gpu[di].item()) == q_val:
                        rx_d = _reconstruct_val(q_val)
                        if rx_d is not None:
                            out_direct = rx_d
                    if n_y == 0 or bc_val + 2 >= cap_c:
                        return out_direct, None, []
                    q_arr = qu // y_arr
                    pos = cp.searchsorted(pool_gpu, q_arr)
                    best_h = None
                    cands_h = []
                    small_rems: list[tuple[int, int, int, int, int]] = []
                    max_x_for_y = vl_u // y_arr
                    for offset in (-1, 0, 1):
                        idx_arr = cp.clip(pos + offset, 0, n_pool - 1)
                        x_cand = pool_gpu[idx_arr]
                        xc_cand = cost_gpu[idx_arr]
                        valid_mul = (x_cand > 1) & (x_cand <= max_x_for_y)
                        prod_c = x_cand * y_arr
                        rem_c = cp.where(qu >= prod_c, qu - prod_c, prod_c - qu)
                        r_pos = cp.clip(cp.searchsorted(pool_gpu, rem_c), 0, n_pool - 1)
                        r_exact = (pool_gpu[r_pos] == rem_c)
                        rc_cand = cp.where(rem_c == 0, cp.uint8(0), cost_gpu[r_pos])
                        hit_mask = valid_mul & ((rem_c == 0) | r_exact)
                        hits = cp.where(hit_mask)[0]
                        if len(hits) > 0:
                            tot_costs = (
                                xc_cand[hits].astype(cp.int32)
                                + yc_arr[hits].astype(cp.int32)
                                + rc_cand[hits].astype(cp.int32)
                                + cp.where(rem_c[hits] == 0, 1, 2)
                                + bc_val
                            )
                            ord_h = cp.argsort(tot_costs)
                            for ko in range(min(4, int(len(ord_h)))):
                                hi = int(hits[int(ord_h[ko].item())].item())
                                tc = int(tot_costs[int(ord_h[ko].item())].item())
                                tup = (tc, int(x_cand[hi].item()), int(y_arr[hi].item()), int(prod_c[hi].item()), int(rem_c[hi].item()))
                                cands_h.append(tup)
                                if best_h is None or tc < best_h[0]:
                                    best_h = tup
                        elif collect_small:
                            miss_m = valid_mul & (rem_c > 0) & (rem_c < qu)
                            miss_i = cp.where(miss_m)[0]
                            if len(miss_i) > 0:
                                k_sm = int(cp.argmin(rem_c[miss_i]).item())
                                mi = int(miss_i[k_sm].item())
                                small_rems.append((int(rem_c[mi].item()), int(x_cand[mi].item()), int(y_arr[mi].item()), int(prod_c[mi].item()), int(xc_cand[mi].item()) + int(yc_arr[mi].item()) + 2 + bc_val))
                    return out_direct, cands_h, small_rems

                results_fb: dict[int, tuple[int, list[tuple[str, int, int, int]]]] = {}
                for tv, c_cap, qlist in target_queries:
                    best_local: Optional[tuple[int, list[tuple[str, int, int, int]]]] = None
                    fb_smalls: list[tuple[int, int, int, int, int, int, int, int]] = []
                    for qv, bc, bop, bn in qlist[:16]:
                        if bc >= c_cap or qv <= 0 or qv > vl:
                            continue
                        b_edge_fb = _bop_tail_edge(bop, bn, qv, tv)
                        b_tail = [] if b_edge_fb is None else [b_edge_fb]
                        rx_d, cands_h, s_rems = _vec_xy_probe(qv, bc, c_cap, collect_small=(enable_stage2 and best_local is None))
                        if rx_d is not None:
                            cand_s = list(rx_d) + b_tail
                            if len(cand_s) < c_cap:
                                if out_topk is not None:
                                    out_topk.setdefault(tv, []).append((len(cand_s), cand_s))
                                if best_local is None or len(cand_s) < best_local[0]:
                                    best_local = (len(cand_s), cand_s)
                        if cands_h:
                            for _, xv, yv, pv, rv in cands_h:
                                rx = _reconstruct_val(xv)
                                ry = _reconstruct_val(yv)
                                rz = [] if rv == 0 else _reconstruct_val(rv)
                                if rx is not None and ry is not None and rz is not None:
                                    comb: list[tuple[str, int, int, int]] = []
                                    seen_w = set(s0_set)
                                    for st in rx + ry + rz + [("*", xv, yv, pv)] + ([] if rv == 0 else [("+" if qv > pv else "-", pv, rv, qv)]) + b_tail:
                                        if st[3] not in seen_w:
                                            seen_w.add(st[3])
                                            comb.append(st)
                                    if tv in seen_w and len(comb) < c_cap:
                                        if out_topk is not None:
                                            out_topk.setdefault(tv, []).append((len(comb), comb))
                                        if best_local is None or len(comb) < best_local[0]:
                                            best_local = (len(comb), comb)
                        for rem_v, xv, yv, pv, b_c in s_rems:
                            fb_smalls.append((rem_v, qv, bop, bn, xv, yv, pv, b_c))
                    if enable_stage2 and (best_local is None or best_local[0] >= 7) and fb_smalls:
                        fb_smalls.sort(key=lambda z: (z[0].bit_length(), z[7]))
                        for rem_v, qv, bop, bn, xv, yv, pv, b_c in fb_smalls[:4]:
                            rx = _reconstruct_val(xv); ry = _reconstruct_val(yv)
                            if rx is None or ry is None:
                                continue
                            rx_d2, cands_2, _ = _vec_xy_probe(rem_v, b_c, c_cap, collect_small=False)
                            b_edge_fb = _bop_tail_edge(bop, bn, qv, tv)
                            b_tail = [] if b_edge_fb is None else [b_edge_fb]
                            rem_steps_l = []
                            if rx_d2 is not None:
                                rem_steps_l.append(rx_d2)
                            if cands_2:
                                for _, x2, y2, p2, r2 in cands_2[:2]:
                                    rx2 = _reconstruct_val(x2); ry2 = _reconstruct_val(y2); rz2 = [] if r2 == 0 else _reconstruct_val(r2)
                                    if rx2 is not None and ry2 is not None and rz2 is not None:
                                        rem_steps_l.append(rx2 + ry2 + rz2 + [("*", x2, y2, p2)] + ([] if r2 == 0 else [("+" if rem_v > p2 else "-", p2, r2, rem_v)]))
                            for r_st2 in rem_steps_l:
                                comb2: list[tuple[str, int, int, int]] = []
                                seen_w2 = set(s0_set)
                                for st in rx + ry + r_st2 + [("*", xv, yv, pv), ("+" if qv > pv else "-", pv, rem_v, qv)] + b_tail:
                                    if st[3] not in seen_w2:
                                        seen_w2.add(st[3])
                                        comb2.append(st)
                                if tv in seen_w2 and len(comb2) < c_cap and all(apply_op(s[0], s[1], s[2], vl) == s[3] for s in comb2):
                                    if out_topk is not None:
                                        out_topk.setdefault(tv, []).append((len(comb2), comb2))
                                    if best_local is None or len(comb2) < best_local[0]:
                                        best_local = (len(comb2), comb2)
                    if best_local is not None:
                        results_fb[tv] = best_local
                _record_gpu_peak_stats(dev_id, n_pool, n_y, cp)
                diag_warn("cuda_fallback", f"Used vectorized CuPy probe fallback on GPU {dev_id} because NVRTC kernels were unavailable")
                return results_fb
            finally:
                s0_gpu = vl_u = sh_u = s1_gpu = pool_gpu = cost_gpu = y_arr = yc_arr = None
                try:
                    cp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass



def _gpu_batch_2step_probe(
    base_vals: list[int],
    targets: list[int],
    vl: int,
    max_s2: int = 20_000_000,
    max_y: int = 32_768,
    max_base: int = 68,
) -> dict[int, list[tuple[str, int, int, int]]]:
    """
    CuPy CUDA GPU exact batched MITM probe (`X * Y +- R`) over packed `uint64` S2/D3 tables.
    Preserved public signature backed by `_gpu_probe_queries`.
    """
    if not targets:
        return {}
    t_queries = [(int(t), 99, [(int(t), 0, 0, 0)]) for t in targets]
    res = _gpu_probe_queries(
        base_vals, t_queries, vl, max_s2=max_s2, max_y=max_y, max_base=max_base
    )
    return {tv: steps for tv, (_, steps) in res.items()}


def build_seed_foundation(seeds: list[int], vl: int, max_size: int = 28) -> tuple[list[int], dict[int, tuple[str, int, int]]]:
    """
    Construct a balanced multi-scale ~24..28 value foundation `S0` from `seeds`:
    includes `1`, small powers `2,4,8,16,32`, seed differences/sums/squares, and
    log-spaced `12..28`-bit multipliers so `S1`/`D2` spans the full `[1..vl]` range.
    """
    vals = list(seeds)
    seen = set(vals)
    defs: dict[int, tuple[str, int, int]] = {}

    def _add(op: str, a: int, b: int) -> Optional[int]:
        rv = apply_op(op, a, b, vl)
        if rv is not None and rv not in seen:
            seen.add(rv)
            vals.append(rv)
            defs[rv] = (op, a, b)
            return rv
        return None

    if 1 not in seen and seeds:
        _add("/", seeds[0], seeds[0])
    cur = 1
    while cur < 256 and cur * 2 <= vl:
        nxt = _add("+", cur, cur)
        if nxt is None:
            cur *= 2
        else:
            cur = nxt
    if max_size >= 24:
        # Cleanly synthesize high-leverage power-of-2 anchors (2^10..2^36) in ~8 multiplications
        for pa_s, pb_s in (
            (32, 32), (64, 64), (256, 256), (1 << 16, 16), (1 << 16, 256),
            (1 << 20, 256), (1 << 24, 64), (1 << 16, 1 << 16), (1 << 32, 16),
        ):
            if len(vals) >= max_size:
                break
            if pa_s in seen and pb_s in seen and pa_s * pb_s <= vl:
                _add("*", pa_s, pb_s)
    # 2 rounds of log-spaced bit-bucket selection
    for _ in range(2):
        if len(vals) >= max_size:
            break
        cur_snap = list(vals)
        cands = []
        for i, a in enumerate(cur_snap):
            for b in cur_snap[i:]:
                for op in ("+", "*", "-"):
                    rv = apply_op(op, a, b, vl) if op != "-" or a >= b else apply_op("-", b, a, vl)
                    if rv is not None and rv not in seen:
                        oa, ob = (b, a) if (op == "-" and b > a) else (a, b)
                        cands.append((rv.bit_length(), rv, op, oa, ob))
        # Pick 1..2 representatives per 4-bit bucket
        by_b: dict[int, list] = defaultdict(list)
        for item in cands:
            by_b[item[0] // 4].append(item)
        for bk in sorted(by_b.keys()):
            if len(vals) >= max_size:
                break
            by_b[bk].sort()
            _add(by_b[bk][0][2], by_b[bk][0][3], by_b[bk][0][4])
    return vals, defs


def _select_diverse_basis(
    surv_vals: set[int],
    seeds: list[int],
    val_users: Optional[dict[int, list[int]]] = None,
    cap: int = 40,
) -> list[int]:
    """
    Pick up to `cap` highest-utility basis values across bit-buckets
    instead of taking only the numerically smallest values `< 256`.
    """
    basis: list[int] = list(seeds)
    b_set = set(basis)
    by_bucket: dict[int, list[tuple[int, int]]] = defaultdict(list)
    u_map = val_users or {}
    for v in surv_vals:
        if v not in b_set and v > 0:
            # Bucket 0..14 (every 4 bits); prioritize high fanout + 16..36b shared hubs + small seeds
            deg = len(u_map.get(v, ()))
            bl_v = v.bit_length()
            mid_bonus = 18 if 16 <= bl_v <= 36 else (8 if 8 <= bl_v < 16 else 0)
            pow2_bonus = 14 if (v & (v - 1)) == 0 else 0
            score = deg * 14 + mid_bonus + pow2_bonus + (6 if v <= 64 else 0)
            by_bucket[bl_v // 4].append((-score, v))
    # Round-robin across non-empty bit buckets
    b_keys = sorted(by_bucket.keys())
    for bk in b_keys:
        by_bucket[bk].sort()
    idxs = {bk: 0 for bk in b_keys}
    while len(basis) < cap:
        progressed = False
        for bk in b_keys:
            if len(basis) >= cap:
                break
            pos = idxs[bk]
            if pos < len(by_bucket[bk]):
                v = by_bucket[bk][pos][1]
                idxs[bk] = pos + 1
                if v not in b_set:
                    b_set.add(v)
                    basis.append(v)
                progressed = True
        if not progressed:
            break
    return sorted(basis)


def _cf_rational_bridge_ops(
    src_val: int,
    tgt_val: int,
    vl: int,
    avail_costs: dict[int, int],
    max_denom: int = 64,
    max_num: int = 128,
) -> Optional[list[tuple[str, int, int, int]]]:
    """
    Search exact Continued-Fraction rational bridge:
        tgt_val = (b * src_val +- err) / a
    using cheap constants `a, b, err` already reachable in `avail_costs` (or 1-2 op).
    """
    if src_val <= 1 or tgt_val <= 1 or src_val == tgt_val:
        return None
    best: Optional[tuple[int, list[tuple[str, int, int, int]]]] = None
    avail_set = set(avail_costs.keys())

    # Direct integer multiplier q * src_val +- r
    q0 = tgt_val // src_val
    for q in (q0, q0 + 1):
        if 1 <= q <= max_num and q * src_val <= vl and (q == 1 or q in avail_set):
            prod = q * src_val
            if prod == tgt_val:
                return [("*", src_val, q, prod)]
            err = abs(tgt_val - prod)
            if err in avail_set:
                op_e = "+" if tgt_val > prod else "-"
                steps = ([] if q == 1 else [("*", src_val, q, prod)]) + [(op_e, prod, err, tgt_val)]
                if best is None or len(steps) < best[0]:
                    best = (len(steps), steps)

    # Rational CF convergents a * tgt_val ~ b * src_val
    p0, q_0, p1, q_1 = 0, 1, 1, 0
    x, y = tgt_val, src_val
    while y:
        k = x // y
        p2, q2 = k * p1 + p0, k * q_1 + q_0
        if q2 > max_denom:
            break
        p0, q_0, p1, q_1 = p1, q_1, p2, q2
        x, y = y, x - k * y
        if q_1 <= 1 or p1 <= 0 or p1 > max_num:
            continue
        if q_1 not in avail_set or (p1 > 1 and p1 not in avail_set):
            continue
        lhs = p1 * src_val
        rhs = q_1 * tgt_val
        if max(lhs, rhs) > vl:
            continue
        if lhs == rhs:
            steps = ([] if p1 == 1 else [("*", src_val, p1, lhs)]) + [("/", lhs, q_1, tgt_val)]
            if best is None or len(steps) < best[0]:
                best = (len(steps), steps)
        else:
            err = abs(rhs - lhs)
            if err in avail_set:
                op_e = "+" if rhs > lhs else "-"
                steps = ([] if p1 == 1 else [("*", src_val, p1, lhs)]) + [
                    (op_e, lhs, err, rhs),
                    ("/", rhs, q_1, tgt_val),
                ]
                if best is None or len(steps) < best[0]:
                    best = (len(steps), steps)
    return best[1] if best is not None else None


def mitm2_solve_puzzle(
    puzzle: Puzzle,
    *,
    hubs: Optional[list[int]] = None,
    hub_defs: Optional[dict[int, tuple[str, int, int]]] = None,
    max_nodes: int = 850_000,
    max_steps_per_target: int = 11,
    allow_anchor_fallback: bool = False,
    collect_recipes: Optional[dict[int, list[dict[int, tuple[str, int, int]]]]] = None,
) -> Optional[list[Instruction]]:
    """
    Construct a valid `48`-register program using rolling Live-Pool 2-step/3-step MITM
    plus Target-to-Target rational/affine bridges (`_cf_rational_bridge_ops`).
    Builds targets dynamically in greedy cheapest-next marginal order!
    """
    seeds_set = set(puzzle.seeds)
    rem_targets = sorted(set(puzzle.targets) - seeds_set)
    if not rem_targets:
        return []
    if len(rem_targets) > 128 or puzzle.value_limit < 20:
        return None

    defs: dict[int, tuple[str, int, int]] = {}
    pool_set: set[int] = set(puzzle.seeds)
    if hub_defs:
        for v, op_ab in hub_defs.items():
            if v not in pool_set and 0 < v <= puzzle.value_limit:
                defs[v] = op_ab
                pool_set.add(v)
    else:
        _, f_defs = build_seed_foundation(puzzle.seeds, puzzle.value_limit, max_size=26)
        for v, op_ab in f_defs.items():
            if v not in pool_set:
                defs[v] = op_ab
                pool_set.add(v)
    if 1 not in pool_set and puzzle.seeds:
        defs[1] = ("/", puzzle.seeds[0], puzzle.seeds[0])
        pool_set.add(1)

    for v, (op, a, b) in list(defs.items()):
        if apply_op(op, a, b, puzzle.value_limit) != v:
            return None

    unsolved = set(rem_targets)
    built_targets: list[int] = []
    basis0 = _select_diverse_basis(pool_set, puzzle.seeds, cap=38)
    ctx = Mitm2Context(basis0, puzzle.value_limit, max_nodes=max_nodes)
    try:
        steps_since_rebuild = 0
        while unsolved:
            if steps_since_rebuild >= 5:
                ctx.close()
                basis = _select_diverse_basis(pool_set | set(built_targets), puzzle.seeds, cap=40)
                ctx = Mitm2Context(basis, puzzle.value_limit, max_nodes=max_nodes)
                steps_since_rebuild = 0

            avail_small = {v: 0 for v in pool_set if v <= 200_000}
            best_t = None
            best_recipe: Optional[list[tuple[str, int, int, int]]] = None
            best_marg = 999

            # Fast pass (allow_anchor=False -> <0.5ms/target!) over ALL remaining targets
            for t in sorted(unsolved):
                if t in pool_set:
                    best_t = t; best_recipe = []; best_marg = 0
                    break
                for src in built_targets[-16:]:
                    br = _cf_rational_bridge_ops(src, t, puzzle.value_limit, avail_small)
                    if br is not None:
                        mc = sum(1 for st in br if st[3] not in pool_set)
                        if mc < best_marg:
                            best_t = t; best_recipe = br; best_marg = mc
                if best_marg <= 2:
                    break
                cap_s = max_steps_per_target if best_marg > max_steps_per_target else (best_marg - 1)
                if cap_s >= 1:
                    rec = ctx.solve_target(t, max_steps=cap_s, allow_anchor=False)
                    if rec is not None:
                        mc = sum(1 for st in rec if st[3] not in pool_set)
                        if mc < best_marg:
                            best_t = t; best_recipe = rec; best_marg = mc

                for src in built_targets[-6:]:
                    diff = abs(t - src)
                    cap_d = min(max_steps_per_target, best_marg) - 2
                    if diff > 0 and cap_d >= 1 and diff.bit_length() + 4 <= t.bit_length():
                        rec_d = ctx.solve_target(diff, max_steps=cap_d, allow_anchor=False)
                        if rec_d is not None:
                            op_d = "+" if t > src else "-"
                            if apply_op(op_d, src, diff, puzzle.value_limit) == t:
                                full_r = rec_d + [(op_d, src, diff, t)]
                                mc = sum(1 for st in full_r if st[3] not in pool_set)
                                if mc < best_marg:
                                    best_t = t; best_recipe = full_r; best_marg = mc

            # Deep anchor pass only if explicitly enabled and fast pass missed / high cost
            if allow_anchor_fallback and (best_recipe is None or best_marg >= 8):
                # Test up to 3 candidate targets sorted by smallest bit-length or closest diff to built
                deep_cands = sorted(
                    unsolved,
                    key=lambda x: min([x.bit_length()] + [(abs(x - bt)).bit_length() for bt in built_targets[-10:]]),
                )[:3]
                for t in deep_cands:
                    cap_s = min(max_steps_per_target, best_marg - 1)
                    if cap_s >= 4:
                        rec = ctx.solve_target(t, max_steps=cap_s, allow_anchor=True)
                        if rec is not None:
                            mc = sum(1 for st in rec if st[3] not in pool_set)
                            if mc < best_marg:
                                best_t = t; best_recipe = rec; best_marg = mc
                    for src in built_targets[-3:]:
                        diff = abs(t - src)
                        cap_d = min(max_steps_per_target, best_marg) - 2
                        if diff > 0 and cap_d >= 4:
                            rec_d = ctx.solve_target(diff, max_steps=cap_d, allow_anchor=True)
                            if rec_d is not None:
                                op_d = "+" if t > src else "-"
                                if apply_op(op_d, src, diff, puzzle.value_limit) == t:
                                    full_r = rec_d + [(op_d, src, diff, t)]
                                    mc = sum(1 for st in full_r if st[3] not in pool_set)
                                    if mc < best_marg:
                                        best_t = t; best_recipe = full_r; best_marg = mc

            if best_t is None or best_recipe is None:
                return None

            local_dag: dict[int, tuple[str, int, int]] = {}
            for op, a, b, res in best_recipe:
                if res not in pool_set and res not in defs:
                    if a in pool_set and b in pool_set:
                        defs[res] = (op, a, b)
                        local_dag[res] = (op, a, b)
                        pool_set.add(res)
            if best_t not in pool_set:
                return None
            if collect_recipes is not None and local_dag:
                collect_recipes[best_t].append(local_dag)
            unsolved.remove(best_t)
            built_targets.append(best_t)
            steps_since_rebuild += 1
    finally:
        ctx.close()

    # Compile acyclic DAG cleanly onto 48 registers
    prog = remove_dead_ops(puzzle, compile_dag(puzzle, defs, n_trials=64))
    return prog if verify_program(puzzle, prog).valid else None


def mitm2_lns_optimize(
    puzzle: Puzzle,
    program: list[Instruction],
    *,
    max_nodes: int = 600_000,
    max_hubs: int = 8,
    time_budget: float = 1.5,
) -> list[Instruction]:
    """
    Hub-Cluster & Target-Cone LNS Optimizer powered by `Mitm2Context`:
    Unlike single-leaf LNS, rips BOTH:
      1. Small `hub(2..5)` clusters (`hub + all 2..5 dependent targets`), AND
      2. High-cost single targets (`cone >= 5` or `1-step` dependencies)
    and rebuilds them jointly from the best surviving register snapshots using
    C++17 2-Step MITM + Rational Target Bridges + re-compilation!
    """
    if len(program) <= 12 or puzzle.value_limit < 40:
        return program
    t0 = time.monotonic()
    cur = remove_dead_ops(puzzle, program)
    seeds_set = set(puzzle.seeds)
    tgt_set = set(puzzle.targets) - seeds_set
    if not tgt_set:
        return cur

    # Extract acyclic value DAG from `cur`
    from src.sa_engine import extract_program_defs
    cur_defs = extract_program_defs(puzzle, cur)
    if not cur_defs or any(t not in cur_defs for t in tgt_set):
        return cur

    def prune_defs(dmap: dict[int, tuple[str, int, int]], req: list[int]) -> dict[int, tuple[str, int, int]]:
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
            stk.append(a); stk.append(b)
        return keep

    # Identify hub(2..5) clusters in DAG space
    anc_by_tgt: dict[int, set[int]] = {}
    val_users: dict[int, list[int]] = defaultdict(list)
    for t in tgt_set:
        stk = [t]
        vis = set()
        while stk:
            u = stk.pop()
            if u in vis or u in seeds_set or u not in cur_defs:
                continue
            vis.add(u)
            val_users[u].append(t)
            _, a, b = cur_defs[u]
            stk.append(a); stk.append(b)
        anc_by_tgt[t] = vis

    clusters: list[list[int]] = []
    seen_cl: set[tuple[int, ...]] = set()
    for v, us in val_users.items():
        if 2 <= len(us) <= 8:
            ck = tuple(sorted(us))
            if ck not in seen_cl:
                seen_cl.add(ck)
                clusters.append(list(ck))
    # Also include individual expensive targets (`private_cone >= 5`)
    for t in sorted(tgt_set, key=lambda x: -len(anc_by_tgt[x])):
        ck = (t,)
        if ck not in seen_cl:
            seen_cl.add(ck)
            clusters.append([t])

    # Sort clusters by estimated freeable ops!
    def est_saved(cl: list[int]) -> int:
        others = [x for x in tgt_set if x not in set(cl)]
        keep = prune_defs(cur_defs, others)
        return len(cur_defs) - len(keep)

    def _apply_suffix_patches(
        base_prog: list[Instruction],
        base_defs: dict[int, tuple[str, int, int]],
        suf_hits: dict[int, tuple[int, list[tuple[str, int, int, int]]]],
        *,
        compile_bud: float = 0.55,
    ) -> tuple[list[Instruction], dict[int, tuple[str, int, int]]]:
        cur_p = base_prog
        cur_d = base_defs
        if not suf_hits or len(cur_d) <= 4:
            return cur_p, cur_d
        ranked_hits = sorted(
            suf_hits.items(),
            key=lambda kv: (len(kv[1][1]) - len(anc_by_tgt.get(kv[0], ())), kv[1][0], kv[0]),
        )
        greedy_d = dict(cur_d)
        any_patched = False
        for tv_s, (_, st_s) in ranked_hits:
            if not st_s:
                continue
            cand_one = dict(greedy_d)
            ok_st = True
            for sop, sa, sb, srv in st_s:
                if apply_op(sop, sa, sb, puzzle.value_limit) != srv:
                    ok_st = False
                    break
                if srv not in seeds_set:
                    cand_one[srv] = (sop, sa, sb)
            if not ok_st:
                continue
            pr_one = prune_defs(cand_one, list(tgt_set))
            if (
                len(pr_one) <= len(greedy_d) + (2 if len(cur_p) > len(cur_d) else 0)
                and all(t in pr_one or t in seeds_set for t in tgt_set)
            ):
                # Quick cycle check via Kahn degree walk
                vis_ok = set(seeds_set)
                pend_nodes = dict(pr_one)
                while pend_nodes:
                    prog_n = [k for k, (_, a, b) in pend_nodes.items() if a in vis_ok and b in vis_ok]
                    if not prog_n:
                        break
                    for k in prog_n:
                        vis_ok.add(k)
                        del pend_nodes[k]
                if not pend_nodes:
                    greedy_d = pr_one
                    any_patched = True
        if any_patched and len(greedy_d) < len(cur_p):
            try:
                cp_suf = remove_dead_ops(
                    puzzle,
                    compile_dag(puzzle, greedy_d, n_trials=48, max_time_s=max(0.15, compile_bud)),
                )
                if len(cp_suf) < len(cur_p) and verify_program(puzzle, cp_suf).valid:
                    nd = extract_program_defs(puzzle, cp_suf) or greedy_d
                    return cp_suf, nd
            except Exception as exc_slns:
                diag_warn("mitm2_lns_suf", f"{puzzle.id} compile_dag failed", exc_slns)
        return cur_p, cur_d

    if has_gpu_mitm() and len(tgt_set) >= 3 and (time_budget - (time.monotonic() - t0)) >= 0.55:
        try:
            suf_hits_lns, _ = gpu_rebuild_suffix_cones(
                puzzle, cur, max_targets=min(24, len(tgt_set)), max_sf=1_500_000, max_inv=120_000,
            )
            if suf_hits_lns:
                cur, cur_defs = _apply_suffix_patches(
                    cur, cur_defs, suf_hits_lns, compile_bud=min(0.60, max(0.15, time_budget - (time.monotonic() - t0))),
                )
                for t in tgt_set:
                    stk = [t]; vis = set()
                    while stk:
                        u = stk.pop()
                        if u in vis or u in seeds_set or u not in cur_defs:
                            continue
                        vis.add(u)
                        _, a, b = cur_defs[u]
                        stk.append(a); stk.append(b)
                    anc_by_tgt[t] = vis
        except Exception as exc_s_lns:
            diag_warn("mitm2_lns_suf", f"{puzzle.id} suffix cones failed", exc_s_lns)

    clusters.sort(key=est_saved, reverse=True)
    extra_spill_h = min(3, max(0, len(cur) - len(cur_defs)))
    tried = 0
    for cl in clusters:
        rem_lns = time_budget - (time.monotonic() - t0)
        if rem_lns < 0.45 or tried >= max_hubs:
            break
        cl_set = set(cl)
        others = sorted(tgt_set - cl_set)
        keep_defs = prune_defs(cur_defs, others)
        freed = len(cur_defs) - len(keep_defs)
        if freed <= 2 + len(cl):
            continue
        tried += 1

        # Build bit-diverse high-utility S0 basis from surviving DAG
        surv_vals = set(keep_defs.keys()) | seeds_set
        basis = _select_diverse_basis(surv_vals, puzzle.seeds, val_users=val_users, cap=42)
        surv_sorted = sorted(surv_vals)

        ctx_nodes = min(int(max_nodes), 1_500_000 if rem_lns < 1.8 else 2_500_000)
        with Mitm2Context(basis, puzzle.value_limit, max_nodes=ctx_nodes) as ctx:
            # When ripping a multi-target cluster (`len(cl) >= 2`), first attempt an exact joint
            # CP-SAT hypergraph rebuild pooling MitM2 + CF bridges across ALL targets in `cl` at once.
            if len(cl) >= 2 and (time_budget - (time.monotonic() - t0)) >= 0.40:
                try:
                    from src.recombiner import _solve_recombine_cpsat
                    cl_edges: list[tuple[str, int, int, int]] = []
                    avail_sm_j = {v: 0 for v in surv_vals if v <= 200_000}
                    near_cl = list(others[-12:]) + sorted(cl) + [
                        v for v in surv_sorted if v > 1000 and any(abs(tc - v).bit_length() + 4 <= tc.bit_length() for tc in cl)
                    ][-6:]
                    for tc in sorted(cl):
                        for src in near_cl:
                            if src == tc:
                                continue
                            br_j = _cf_rational_bridge_ops(src, tc, puzzle.value_limit, avail_sm_j)
                            if br_j:
                                cl_edges.extend(br_j)
                        rec_j = ctx.solve_target(tc, max_steps=min(freed + extra_spill_h + 2, 10), allow_anchor=True)
                        if rec_j:
                            cl_edges.extend(rec_j)
                    cl_edges_u = list(dict.fromkeys(
                        e for e in cl_edges
                        if e[3] not in surv_vals and apply_op(e[0], e[1], e[2], puzzle.value_limit) == e[3]
                    ))
                    if cl_edges_u:
                        cp_cl = _solve_recombine_cpsat(
                            sorted(cl), surv_vals, cl_edges_u, freed + extra_spill_h - 1,
                            time_limit=min(0.25, max(0.10, (time_budget - (time.monotonic() - t0)) * 0.35)),
                        )
                        if cp_cl and all(tc in cp_cl or tc in surv_vals for tc in cl):
                            joint_defs = dict(keep_defs)
                            joint_defs.update(cp_cl)
                            joint_pruned = prune_defs(joint_defs, list(tgt_set))
                            if len(joint_pruned) < len(cur):
                                c_jbud = min(0.55, max(0.15, time_budget - (time.monotonic() - t0)))
                                j_prog = remove_dead_ops(puzzle, compile_dag(puzzle, joint_pruned, n_trials=48, max_time_s=c_jbud))
                                if len(j_prog) < len(cur) and verify_program(puzzle, j_prog).valid:
                                    cur = j_prog
                                    cur_defs = extract_program_defs(puzzle, cur) or joint_pruned
                                    extra_spill_h = min(3, max(0, len(cur) - len(cur_defs)))
                                    keep_defs = prune_defs(cur_defs, [x for x in tgt_set if x not in cl_set])
                                    surv_vals = set(keep_defs.keys()) | seeds_set
                                    surv_sorted = sorted(surv_vals)
                except Exception:
                    pass

            cand_defs = dict(keep_defs)
            pool_c = set(surv_vals)
            ok_all = True
            rem_cl = set(cl)
            while rem_cl:
                if (time.monotonic() - t0) >= time_budget:
                    ok_all = False
                    break
                budget_left = freed + extra_spill_h - (len(cand_defs) - len(keep_defs)) - 1
                if budget_left < len(rem_cl):
                    ok_all = False
                    break
                avail_sm = {v: 0 for v in pool_c if v <= 200_000}
                best_t = None
                best_rec = None
                best_marg = 999
                for t in sorted(rem_cl):
                    if (time.monotonic() - t0) >= time_budget:
                        break
                    if t in pool_c:
                        best_t = t; best_rec = []; best_marg = 0
                        break
                    # Check CF rational & delta bridges against surviving `others` + nearby `surv_sorted`!
                    near_cands = list(others[-12:]) + [
                        v for v in surv_sorted if v > 1000 and abs(t - v).bit_length() + 4 <= t.bit_length()
                    ][-6:]
                    for src in near_cands:
                        br = _cf_rational_bridge_ops(src, t, puzzle.value_limit, avail_sm)
                        if br is not None:
                            mc = sum(1 for st in br if st[3] not in pool_c)
                            if mc < best_marg:
                                best_t = t; best_rec = br; best_marg = mc
                    cap_s = min(budget_left + 3, 10)
                    rec = ctx.solve_target(t, max_steps=cap_s, allow_anchor=(best_marg >= 7 and t.bit_length() >= 36))
                    if rec is not None:
                        mc = sum(1 for st in rec if st[3] not in pool_c)
                        if mc <= budget_left and mc < best_marg:
                            best_t = t; best_rec = rec; best_marg = mc
                    # Also test delta from surviving near_cands (fast Probes 1..3 only)
                    for src in near_cands[-4:]:
                        diff = abs(t - src)
                        if diff > 0 and diff.bit_length() + 3 <= t.bit_length():
                            rec_d = ctx.solve_target(diff, max_steps=min(budget_left + 2, 8), allow_anchor=False)
                            if rec_d is not None:
                                op_d = "+" if t > src else "-"
                                if apply_op(op_d, src, diff, puzzle.value_limit) == t:
                                    full_r = rec_d + [(op_d, src, diff, t)]
                                    mc = sum(1 for st in full_r if st[3] not in pool_c)
                                    if mc <= budget_left and mc < best_marg:
                                        best_t = t; best_rec = full_r; best_marg = mc
                if best_t is None or best_rec is None or best_marg > budget_left:
                    ok_all = False
                    break
                for op, a, b, res in best_rec:
                    if res not in cand_defs and res not in seeds_set:
                        cand_defs[res] = (op, a, b)
                        pool_c.add(res)
                rem_cl.remove(best_t)
                others.append(best_t)

            if ok_all:
                cand_pruned = prune_defs(cand_defs, list(tgt_set))
                if len(cand_pruned) < len(cur):
                    c_bud = min(0.65, max(0.15, time_budget - (time.monotonic() - t0)))
                    c_prog = remove_dead_ops(puzzle, compile_dag(puzzle, cand_pruned, n_trials=48, max_time_s=c_bud))
                    if len(c_prog) < len(cur) and verify_program(puzzle, c_prog).valid:
                        cur = c_prog
                        cur_defs = extract_program_defs(puzzle, cur)
                        if cur_defs is None:
                            cur_defs = cand_pruned
                        extra_spill_h = min(3, max(0, len(cur) - len(cur_defs)))
                        keep_defs = prune_defs(cur_defs, [x for x in tgt_set if x not in cl_set])
                        surv_vals = set(keep_defs.keys()) | seeds_set

        # Bounded fast GPU LNS cluster pass only when substantial time remains (never overrun time_budget)
        if has_gpu_mitm() and tried <= 1 and freed >= 5 and (time_budget - (time.monotonic() - t0)) >= 1.4:
            gpu_basis = _select_diverse_basis(surv_vals, puzzle.seeds, val_users=val_users, cap=128)
            gpu_hits = _gpu_batch_2step_probe(
                gpu_basis, list(cl), puzzle.value_limit, max_s2=16_000_000, max_y=65_536, max_base=128
            )
            if gpu_hits and all(t in gpu_hits for t in cl):
                g_defs = dict(keep_defs)
                for t_g in cl:
                    for op, a, b, res in gpu_hits[t_g]:
                        if res not in g_defs and res not in seeds_set and apply_op(op, a, b, puzzle.value_limit) == res:
                            g_defs[res] = (op, a, b)
                if all(t in g_defs or t in seeds_set for t in tgt_set):
                    g_pruned = prune_defs(g_defs, list(tgt_set))
                    if len(g_pruned) < len(cur):
                        try:
                            cg_bud = min(0.65, max(0.15, time_budget - (time.monotonic() - t0)))
                            cg_prog = remove_dead_ops(puzzle, compile_dag(puzzle, g_pruned, n_trials=48, max_time_s=cg_bud))
                            if len(cg_prog) < len(cur) and verify_program(puzzle, cg_prog).valid:
                                cur = cg_prog
                                cur_defs = extract_program_defs(puzzle, cur) or g_pruned
                        except Exception as exc_gpu_lns:
                            diag_warn("mitm2_lns_gpu", f"{puzzle.id} compile_dag failed", exc_gpu_lns)
    return cur


def mitm2_gpu_assist(
    puzzle: Puzzle,
    *,
    seed_prog: Optional[list[Instruction]] = None,
    max_s2: int = 96_000_000,
    compile_trials: int = 64,
) -> Optional[list[Instruction]]:
    """
    Use CuPy CUDA GPU batched MITM to rip and replace high-cone targets
    with 100% rip-safe basis & liveness-windowed register localization:
      1. Pass 1 (all puzzles): Liveness-Windowed pass (`birth <= w1` and
         `last_use >= w0 - 42` for nodes outside the window) -> zero-spill cuts.
      2. Pass 2 (when `len <= 275`): Roomy-Global Shared-Trunk pass -> deep cross-cone cuts.
      3. Cold-start synthesis fallback when no valid `seed_prog` exists.
    """
    if not has_gpu_mitm() or puzzle.value_limit < 40 or not puzzle.targets:
        return None
    import bisect
    from src.sa_engine import extract_program_defs, slack_anneal_program

    seeds_set = set(puzzle.seeds)
    targets = sorted(set(puzzle.targets) - seeds_set)
    vl = puzzle.value_limit
    if not targets:
        return []

    def _prune_defs(dmap: dict[int, tuple[str, int, int]], req: list[int]) -> dict[int, tuple[str, int, int]]:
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
            stk.append(a); stk.append(b)
        return keep

    def _compute_liveness(prog: list[Instruction]) -> tuple[dict[int, int], dict[int, int]]:
        regs: list[Optional[int]] = [None] * puzzle.registers
        for idx_s, sv in enumerate(puzzle.seeds):
            regs[idx_s] = sv
        birth = {s: -1 for s in puzzle.seeds}
        last_use = {s: -1 for s in puzzle.seeds}
        for si, ins in enumerate(prog):
            va, vb = regs[ins.src1], regs[ins.src2]
            if va is not None:
                last_use[va] = si
            if vb is not None:
                last_use[vb] = si
            rv = apply_op(ins.op, va, vb, vl) if (va is not None and vb is not None) else None
            if rv is not None:
                regs[ins.dst] = rv
                if rv not in birth:
                    birth[rv] = si
                last_use[rv] = max(last_use.get(rv, si), si)
        for tv in targets:
            last_use[tv] = len(prog)
        return birth, last_use

    def _build_aug_queries(
        w_cones: list[tuple[int, int, int]], l0_sorted: list[int]
    ) -> list[tuple[int, int, list[tuple[int, int, int, int]]]]:
        small_d = [bn for bn in l0_sorted if 2 <= bn <= 64]
        return [
            (tv, old_priv, _build_target_query_list(tv, l0_sorted, small_d, vl, neighbor_rad=22))
            for _, tv, old_priv in w_cones
        ]

    def _apply_gpu_batch(
        l0_vals: list[int],
        w_cones: list[tuple[int, int, int]],
        cur_p: list[Instruction],
        cur_d: dict[int, tuple[str, int, int]],
        *,
        pool_cap: Optional[int] = None,
    ) -> tuple[list[Instruction], dict[int, tuple[str, int, int]]]:
        eff_pool = max_s2 if pool_cap is None else int(pool_cap)
        use_y = 786_432 if eff_pool >= 200_000_000 else (524_288 if eff_pool >= 120_000_000 else 262_144)
        use_rad = 12 if eff_pool >= 200_000_000 else (10 if eff_pool >= 120_000_000 else 6)
        use_base = 240 if eff_pool >= 200_000_000 else (200 if eff_pool >= 120_000_000 else 160)
        q_items = _build_aug_queries(w_cones, l0_vals)
        gpu_recs = _gpu_probe_queries(
            l0_vals, q_items, vl, max_s2=eff_pool, max_y=use_y, max_base=use_base, off_rad=use_rad
        )
        snap_d = dict(cur_d)
        for _, tv, old_priv in w_cones:
            rec_pair = gpu_recs.get(tv)
            if not rec_pair:
                continue
            new_c, rec = rec_pair
            if new_c >= old_priv:
                continue
            ko = _prune_defs(cur_d, [x for x in targets if x != tv])
            if tv in ko:
                cur_d = ko
                continue
            cand_d = dict(ko)
            seen_r = set(ko.keys()) | seeds_set
            ok_r = True
            for op, a, b, rv in rec:
                for dep_v in (a, b):
                    if dep_v not in seen_r and dep_v in snap_d:
                        rep_sub = _prune_defs(snap_d, [dep_v])
                        for rk, rv_def in rep_sub.items():
                            if rk not in seeds_set and rk not in cand_d:
                                cand_d[rk] = rv_def
                            seen_r.add(rk)
                if a not in seen_r or b not in seen_r or apply_op(op, a, b, vl) != rv:
                    ok_r = False
                    break
                if rv not in seeds_set and rv not in cand_d:
                    cand_d[rv] = (op, a, b)
                seen_r.add(rv)
            if not ok_r or tv not in cand_d:
                continue
            cand_p = _prune_defs(cand_d, targets)
            if len(cand_p) < len(cur_d):
                try:
                    p_try = remove_dead_ops(puzzle, compile_dag(puzzle, cand_p, n_trials=compile_trials))
                    if len(p_try) >= len(cur_p) and len(cand_p) <= len(cur_d) - 1:
                        p_sa = slack_anneal_program(puzzle, p_try, time_budget=0.22)
                        if len(p_sa) < len(p_try):
                            p_try = p_sa
                    if len(p_try) < len(cur_p) and verify_program(puzzle, p_try).valid:
                        cur_p = p_try
                        cur_d = extract_program_defs(puzzle, cur_p)
                except Exception as exc_assist:
                    diag_warn("mitm2_gpu_assist", f"{puzzle.id} compile_dag failed", exc_assist)
        return cur_p, cur_d

    cur_prog: Optional[list[Instruction]] = None
    cur_defs: dict[int, tuple[str, int, int]] = {}
    if seed_prog and verify_program(puzzle, seed_prog).valid:
        cur_prog = remove_dead_ops(puzzle, seed_prog)
        cur_defs = extract_program_defs(puzzle, cur_prog)

    if cur_prog is not None and cur_defs and all(t in cur_defs for t in targets):
        def _collect_state(p_cur: list[Instruction], d_cur: dict[int, tuple[str, int, int]]):
            birth, last_use = _compute_liveness(p_cur)
            val_users: dict[int, set[int]] = defaultdict(set)
            for t in targets:
                stk = [t]
                vis = set(seeds_set)
                while stk:
                    u = stk.pop()
                    if u in vis or u not in d_cur:
                        continue
                    vis.add(u)
                    val_users[u].add(t)
                    _, oa, ob = d_cur[u]
                    stk.append(oa); stk.append(ob)
            cones: list[tuple[int, int, int]] = []
            for t in targets:
                ko = _prune_defs(d_cur, [x for x in targets if x != t])
                priv = len(d_cur) - len(ko)
                if priv >= 4:
                    cones.append((birth.get(t, 0), t, priv))
            cones.sort()
            return birth, last_use, val_users, cones

        # Pass 1: Liveness-Windowed pass (`span <= 44`, zero-spill replacements; tight groups for high hit rate)
        birth, last_use, val_users, cones = _collect_state(cur_prog, cur_defs)
        eff_max_s2 = min(max_s2, 64_000_000) if len(cur_prog) < 100 else max_s2
        if cones:
            n_win = min(5, max(2, len(cones) // 4)) if len(cones) >= 4 else 1
            win_sz = max(1, (len(cones) + n_win - 1) // n_win)
            for wi in range(n_win):
                w_cones = cones[wi * win_sz : (wi + 1) * win_sz]
                if not w_cones:
                    continue
                w_tset = {c[1] for c in w_cones}
                w0 = min(c[0] for c in w_cones)
                w1 = max(c[0] for c in w_cones)
                l0_win = sorted(
                    seeds_set
                    | {
                        u for u, us in val_users.items()
                        if (us - w_tset) and birth.get(u, 9999) <= w1 and last_use.get(u, -999) >= (w0 - 44)
                    }
                )
                if len(l0_win) >= 3:
                    prev_len = len(cur_prog)
                    cur_prog, cur_defs = _apply_gpu_batch(
                        l0_win, w_cones, cur_prog, cur_defs, pool_cap=eff_max_s2
                    )
                    if len(cur_prog) < prev_len:
                        birth, last_use, val_users, _ = _collect_state(cur_prog, cur_defs)

        # Pass 2: Full-Scale Shared-Trunk pass across ALL puzzle sizes (`len <= 460`, removes 275-op ceiling!)
        if len(cur_prog) <= 460:
            birth, last_use, val_users, cones_g = _collect_state(cur_prog, cur_defs)
            cones_g = [c for c in cones_g if c[2] >= 5]
            if cones_g:
                shared_global = sorted(seeds_set | {u for u, us in val_users.items() if len(us) >= 2})
                if len(shared_global) >= 3:
                    cur_prog, cur_defs = _apply_gpu_batch(
                        shared_global, cones_g, cur_prog, cur_defs, pool_cap=max_s2
                    )

        # Pass 3: Heavy-Cone Exact Prefix-Live GPU Re-synthesis (top cones with >= 6 private ops)
        if len(cur_prog) <= 460:
            birth, last_use, val_users, cones_h = _collect_state(cur_prog, cur_defs)
            heavy = sorted([c for c in cones_h if c[2] >= 6], key=lambda c: -c[2])[:8]
            if heavy:
                w0_h = min(c[0] for c in heavy)
                w1_h = max(c[0] for c in heavy)
                h_tset = {c[1] for c in heavy}
                l0_heavy = sorted(
                    seeds_set
                    | {u for u, us in val_users.items() if len(us) >= 2 and (us - h_tset)}
                    | {
                        u for u, us in val_users.items()
                        if (us - h_tset) and birth.get(u, 9999) <= w1_h and last_use.get(u, -999) >= (w0_h - 40)
                    }
                )
                if len(l0_heavy) >= 4:
                    cur_prog, cur_defs = _apply_gpu_batch(
                        l0_heavy, heavy, cur_prog, cur_defs, pool_cap=max_s2
                    )
        return cur_prog

    # Cold-start GPU synthesis when no valid seed_prog exists
    basis, s0_defs = build_seed_foundation(puzzle.seeds, vl, max_size=32)
    gpu_recs = _gpu_batch_2step_probe(basis, targets, vl, max_s2=max_s2, max_y=131_072)
    if not gpu_recs or not all(t in gpu_recs for t in targets):
        return cur_prog
    cold_defs = dict(s0_defs)
    for t in targets:
        for op, a, b, rv in gpu_recs[t]:
            if rv not in seeds_set and rv not in cold_defs and apply_op(op, a, b, vl) == rv:
                cold_defs[rv] = (op, a, b)
    if not all(t in cold_defs for t in targets):
        return cur_prog
    cold_pruned = _prune_defs(cold_defs, targets)
    try:
        prog = remove_dead_ops(puzzle, compile_dag(puzzle, cold_pruned, n_trials=compile_trials))
        if verify_program(puzzle, prog).valid:
            return prog
    except Exception as exc_cold:
        diag_warn("mitm2_gpu_cold", f"{puzzle.id} cold compile_dag failed", exc_cold)
    return cur_prog


def gpu_discover_puzzle_edges(
    puzzle: Puzzle,
    candidate_progs: list[list[Instruction]],
    *,
    max_s2: int = 260_000_000,
    max_anchors: int = 240,
    extra_basis: Optional[list[int]] = None,
    dev_override: Optional[int] = None,
) -> list[tuple[str, int, int, int]]:
    """
    Upstream Batched CuPy CUDA `RawKernel` MITM2 Hyperedge Discovery.
    Uses `seed_foundation` + shared multi-target hubs (`val_users >= 2`) from ALL
    candidate solutions (or `extra_basis` when running before synthesis) to probe
    ALL non-seed targets, target differences, and high-cone intermediates in one GPU launch,
    feeding discovered ValueOp recipes directly into `dag_synthesizer`, `egglog`, & CP-SAT.
    """
    if _GPU_RPC_CLIENT is not None and not _GPU_SERVER_LOCAL:
        res_rpc, st_map = _gpu_rpc_call(
            "discover_edges",
            {
                "puzzle": puzzle,
                "candidate_progs": candidate_progs,
                "max_s2": max_s2,
                "max_anchors": max_anchors,
                "extra_basis": extra_basis,
            },
            target_gpu=dev_override,
            prefer_free_vram=(int(max_s2) >= 180_000_000),
        )
        merge_gpu_peak_stats(st_map)
        return res_rpc or []
    if not has_gpu_mitm() or puzzle.value_limit < 40 or not puzzle.targets:
        return []
    t0 = time.perf_counter()
    from src.sa_engine import extract_program_defs

    seeds_set = set(puzzle.seeds)
    vl = puzzle.value_limit
    targets = sorted(set(puzzle.targets) - seeds_set)
    if not targets:
        return []

    _, s0_defs = build_seed_foundation(puzzle.seeds, vl, max_size=(48 if not candidate_progs else 36))
    anchor_vals: set[int] = set(seeds_set) | set(s0_defs.keys())
    if extra_basis:
        for ev in extra_basis:
            if 0 < ev <= vl:
                anchor_vals.add(ev)
    val_users: dict[int, set[int]] = defaultdict(set)
    cone_targets: list[tuple[int, int]] = []  # (val, cap_ops)

    best_p = min((p for p in candidate_progs if p), key=len, default=None)
    if best_p is not None:
        d_best = extract_program_defs(puzzle, best_p)
        for t in targets:
            stk = [t]
            vis = set(seeds_set)
            cone_n = 0
            while stk:
                u = stk.pop()
                if u in vis or u not in d_best:
                    continue
                vis.add(u)
                cone_n += 1
                val_users[u].add(t)
                _, oa, ob = d_best[u]
                stk.append(oa)
                stk.append(ob)
            if t in d_best:
                cone_targets.append((t, max(4, min(22, cone_n))))
        for u, us in val_users.items():
            if len(us) >= 2 and u not in set(targets):
                anchor_vals.add(u)
    else:
        cone_targets = [(t, max(6, min(22, t.bit_length() // 3))) for t in targets]

    # Collect genuine multi-target shared hubs across ALL secondary variants too
    t_set = set(targets)
    for p_alt in candidate_progs[:8]:
        if p_alt is best_p or not p_alt:
            continue
        da = extract_program_defs(puzzle, p_alt)
        if len(da) > 2:
            da_users: dict[int, set[int]] = defaultdict(set)
            for t in targets:
                stk = [t]
                vis = set(seeds_set)
                while stk:
                    u = stk.pop()
                    if u in vis or u not in da:
                        continue
                    vis.add(u)
                    da_users[u].add(t)
                    val_users[u].add(t)
                    _, oa, ob = da[u]
                    stk.append(oa)
                    stk.append(ob)
            for u, us in da_users.items():
                if len(us) >= 2 and u not in t_set:
                    anchor_vals.add(u)
        for t in targets:
            if t not in dict(cone_targets):
                cone_targets.append((t, 16))

    # Mine shared pairwise GCD / shifted-GCD trunk hubs across non-seed targets
    gcd_hits: dict[int, int] = defaultdict(int)
    for i_t, ti_v in enumerate(targets[:28]):
        for tj_v in targets[i_t + 1 : 32]:
            for sh_d in (0, -1, 1):
                g_val = math.gcd(ti_v + sh_d, tj_v) if ti_v + sh_d > 0 else 0
                if 100 <= g_val <= vl and g_val not in t_set and g_val not in seeds_set:
                    gcd_hits[g_val] += 1
    gcd_hubs = [gv for gv, cnt in sorted(gcd_hits.items(), key=lambda kv: (-kv[1], kv[0])) if cnt >= 2][:16]
    anchor_vals.update(gcd_hubs)

    basis = _select_diverse_basis(sorted(anchor_vals), puzzle.seeds, val_users=val_users, cap=max_anchors)
    if len(basis) < 2:
        return []
    basis_sorted = sorted(set(basis))
    small_d = [bn for bn in basis_sorted if 2 <= bn <= 128][:32]
    queries: list[tuple[int, int, list[tuple[int, int, int, int]]]] = []
    seen_qt: set[int] = set()
    for tv, cap_c in cone_targets:
        if tv in seen_qt or tv in seeds_set:
            continue
        seen_qt.add(tv)
        queries.append((tv, cap_c, _build_target_query_list(tv, basis_sorted, small_d, vl, neighbor_rad=14)))

    for gv in gcd_hubs:
        if gv not in seen_qt:
            seen_qt.add(gv)
            queries.append((gv, 12, _build_target_query_list(gv, basis_sorted, small_d, vl, neighbor_rad=10)))

    # On cold/large puzzles (>=44b), also probe 30-bit split quotients & remainders t = q30 * 2^30 +- r30
    split30_links: list[tuple[int, int, int, int, int, str]] = []
    bp30_g = 1 << 30
    if (not candidate_progs or vl >= (1 << 44)) and bp30_g <= vl and bp30_g in anchor_vals:
        heavy_ts = [t for t in targets if t.bit_length() >= 44]
        for t_s in heavy_ts[:16]:
            qt, rt = divmod(t_s, bp30_g)
            if rt > bp30_g // 2 and (qt + 1) * bp30_g <= vl:
                q_s, r_s, sgn_s = qt + 1, (qt + 1) * bp30_g - t_s, "-"
            else:
                q_s, r_s, sgn_s = qt, rt, "+"
            prod_s = q_s * bp30_g
            if prod_s <= vl:
                split30_links.append((t_s, q_s, r_s, bp30_g, prod_s, sgn_s))
                for sub_q in (q_s, r_s):
                    if sub_q > 100 and sub_q not in seen_qt and sub_q not in seeds_set and 12 <= sub_q.bit_length() <= 38:
                        seen_qt.add(sub_q)
                        queries.append((sub_q, 10, _build_target_query_list(sub_q, basis_sorted, small_d, vl, neighbor_rad=8)))

    # Sort ALL C(n,2) pairwise target differences |t_j - t_i| by bit-length and probe closest bridges
    diff_cands: list[tuple[int, int, int, int]] = []
    for i_t, ti_v in enumerate(targets):
        for tj_v in targets[i_t + 1 :]:
            dv = tj_v - ti_v if tj_v >= ti_v else ti_v - tj_v
            if dv > 1 and dv not in seeds_set and dv not in seen_qt:
                diff_cands.append((dv.bit_length(), dv, min(ti_v, tj_v), max(ti_v, tj_v)))
    diff_cands.sort()
    diff_link_map: dict[int, tuple[int, int]] = {}
    diff_cap = max(24, min(32, len(targets) * 2)) if max_s2 <= 48_000_000 else max(40, min(64, len(targets) * 2))
    added_d = 0
    for _, dv, t_lo, t_hi in diff_cands:
        if dv in seen_qt:
            continue
        seen_qt.add(dv)
        diff_link_map[dv] = (t_lo, t_hi)
        queries.append((dv, 12, _build_target_query_list(dv, basis_sorted, small_d, vl, neighbor_rad=6)))
        added_d += 1
        if added_d >= diff_cap:
            break

    if not queries:
        return []

    use_y = 262_144 if max_s2 >= 220_000_000 else (196_608 if max_s2 >= 140_000_000 else (114_688 if max_s2 >= 90_000_000 else 65_536))
    use_rad = 14 if max_s2 >= 180_000_000 else (10 if max_s2 >= 90_000_000 else 8)
    topk_hits: dict[int, list[tuple[int, list[tuple[str, int, int, int]]]]] = {}
    tpair_edges: list[tuple[str, int, int, int]] = []
    res_hubs: list[int] = []

    want_r2 = bool(max_s2 >= 160_000_000 and len(targets) >= 2)
    r2_spec_d: Optional[dict] = (
        {
            "cone_targets": cone_targets,
            "anchor_vals": sorted(anchor_vals),
            "basis_sorted": basis_sorted,
            "max_anchors": max_anchors,
            "r2_rad": min(22, use_rad + 8),
        }
        if want_r2 else None
    )

    def _build_r2_plan(cur_hits, cur_topk, cur_hubs):
        return _build_r2_plan_from_spec(
            r2_spec_d or {
                "cone_targets": cone_targets,
                "anchor_vals": sorted(anchor_vals),
                "basis_sorted": basis_sorted,
                "max_anchors": max_anchors,
                "r2_rad": min(22, use_rad + 8),
            },
            cur_hits, cur_topk, cur_hubs, seeds_set, vl,
        )

    r2_resident_ran = [False]

    def _r2_resident_cb(cur_hits, cur_topk, cur_hubs, _cur_tp):
        r2_resident_ran[0] = True
        return _build_r2_plan(cur_hits, cur_topk, cur_hubs)

    gpu_hits = _gpu_probe_queries(
        basis_sorted, queries, vl, max_s2=max_s2, max_y=use_y, max_base=max_anchors, off_rad=use_rad,
        dev_override=dev_override, out_topk=topk_hits, out_tpair_edges=tpair_edges, out_hubs=res_hubs,
        tpair_targets=targets, enable_stage2=True, residual_hops=3,
        round2_expand_fn=(_r2_resident_cb if (want_r2 and _GPU_RPC_CLIENT is None and dev_override is not None) else None),
        round2_spec=r2_spec_d,
        hback_cap=24,
    )

    # Round-2 Iterative GPU Hub Deepening fallback ONLY if resident VRAM hook didn't execute
    ran_res_r2 = r2_resident_ran[0] or bool(r2_spec_d and r2_spec_d.get("__ran__"))
    if want_r2 and not ran_res_r2:
        r2_fb = _build_r2_plan(gpu_hits, topk_hits, res_hubs)
        if r2_fb is not None:
            r1_new_hubs, rem_q, r2_rad = r2_fb
            basis_r2 = sorted(set(basis_sorted) | set(r1_new_hubs))[: max_anchors + 64]
            topk_r2: dict[int, list[tuple[int, list[tuple[str, int, int, int]]]]] = {}
            tpair_r2: list[tuple[str, int, int, int]] = []
            hits_r2 = _gpu_probe_queries(
                basis_r2, rem_q, vl, max_s2=max_s2, max_y=use_y, max_base=len(basis_r2), off_rad=r2_rad,
                dev_override=dev_override, out_topk=topk_r2, out_tpair_edges=tpair_r2, tpair_targets=targets, enable_stage2=True, residual_hops=4,
                hback_cap=32,
            )
            for tv_k, val_r2 in hits_r2.items():
                prev_h = gpu_hits.get(tv_k)
                if prev_h is None or val_r2[0] < prev_h[0]:
                    gpu_hits[tv_k] = val_r2
            for tv_k, recs_r2 in topk_r2.items():
                topk_hits.setdefault(tv_k, []).extend(recs_r2)
            tpair_edges.extend(tpair_r2)

    out_edges: set[tuple[str, int, int, int]] = set()
    for rv, (op, a, b) in s0_defs.items():
        if apply_op(op, a, b, vl) == rv:
            out_edges.add((op, a, b, rv))
    for dv_h, (_, steps) in gpu_hits.items():
        for op, a, b, rv in steps:
            if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
                out_edges.add((op, a, b, rv))
        if dv_h in diff_link_map:
            t_lo, t_hi = diff_link_map[dv_h]
            if apply_op("+", t_lo, dv_h, vl) == t_hi:
                out_edges.add(("+", t_lo, dv_h, t_hi))
            if apply_op("-", t_hi, dv_h, vl) == t_lo:
                out_edges.add(("-", t_hi, dv_h, t_lo))
    for _, recs in topk_hits.items():
        recs_s = sorted(recs, key=lambda x: x[0])[:8]
        for _, steps in recs_s:
            for op, a, b, rv in steps:
                if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
                    out_edges.add((op, a, b, rv))
    for op, a, b, rv in tpair_edges:
        if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
            out_edges.add((op, a, b, rv))
    resolved_nodes = set(seeds_set) | set(anchor_vals) | set(gpu_hits.keys()) | set(topk_hits.keys()) | {e[3] for e in out_edges}
    for t_s, q_s, r_s, bp30_g, prod_s, sgn_s in split30_links:
        q_ok_g = (q_s == 1 or q_s in resolved_nodes)
        r_ok_g = (r_s == 0 or r_s in resolved_nodes)
        if q_ok_g and r_ok_g and bp30_g in resolved_nodes:
            if q_s > 1 and prod_s not in seeds_set and apply_op("*", q_s, bp30_g, vl) == prod_s:
                out_edges.add(("*", q_s, bp30_g, prod_s))
            if r_s == 0:
                if t_s not in seeds_set and apply_op("*", q_s, bp30_g, vl) == t_s:
                    out_edges.add(("*", q_s, bp30_g, t_s))
            elif t_s not in seeds_set and apply_op(sgn_s, prod_s, r_s, vl) == t_s:
                out_edges.add((sgn_s, prod_s, r_s, t_s))
    dt = time.perf_counter() - t0
    record_stage_time("gpu_upstream", dt)
    diag_info("gpu_upstream", f"{puzzle.id}: queries={len(queries)} hits={len(gpu_hits)} topk_t={len(topk_hits)} hubs={len(res_hubs)} tpair={len(tpair_edges)} edges={len(out_edges)} in {dt:.3f}s")
    return sorted(out_edges)


def gpu_probe_cluster_targets(
    cluster_targets: list[int],
    keep_defs: dict[int, tuple[str, int, int]],
    seeds: list[int],
    vl: int,
    *,
    max_s2: int = 128_000_000,
    max_anchors: int = 160,
) -> Optional[dict[int, tuple[str, int, int]]]:
    """
    Re-synthesize a ripped target cluster jointly on GPU against `(seeds | keep_defs)`
    without duplicating query or reconstruction code. Returns complete merged DAG dict
    covering `keep_defs U cluster_targets` if valid and acyclic, else `None`.
    """
    if not has_gpu_mitm() or not cluster_targets or vl < 40:
        return None
    seeds_set = set(seeds)
    req_targets = [t for t in cluster_targets if t not in seeds_set and t not in keep_defs]
    if not req_targets:
        return dict(keep_defs)

    s0_d: dict[int, tuple[str, int, int]] = {}
    anchor_pool: set[int] = set(seeds_set) | {v for v in keep_defs if 0 < v <= vl}
    if len(anchor_pool) < max_anchors // 2:
        _, s0_d = build_seed_foundation(seeds, vl, max_size=28)
        anchor_pool.update(s0_d.keys())
    val_u: dict[int, set[int]] = defaultdict(set)
    for kv, (_, ka, kb) in keep_defs.items():
        if ka not in seeds_set:
            val_u[ka].add(kv)
        if kb not in seeds_set:
            val_u[kb].add(kv)

    basis = _select_diverse_basis(sorted(anchor_pool), seeds, val_users=val_u, cap=max_anchors)
    if len(basis) < 2:
        return None
    basis_sorted = sorted(set(basis))
    small_d = [bn for bn in basis_sorted if 2 <= bn <= 64][:24]
    queries = [
        (tv, 16, _build_target_query_list(tv, basis_sorted, small_d, vl, neighbor_rad=8))
        for tv in req_targets
    ]
    use_y = 65_536 if max_s2 >= 120_000_000 else 32_768
    gpu_hits = _gpu_probe_queries(
        basis_sorted, queries, vl, max_s2=max_s2, max_y=use_y, max_base=max_anchors, off_rad=8
    )
    if not gpu_hits or not all(tv in gpu_hits for tv in req_targets):
        return None

    cand_d = dict(keep_defs)
    seen_r = set(cand_d.keys()) | seeds_set

    def _ensure_s0_anc(val: int, vis_stk: set[int]) -> bool:
        if val in seen_r:
            return True
        if val not in s0_d or val in vis_stk:
            return False
        vis_stk.add(val)
        sop, sa, sb = s0_d[val]
        if not (_ensure_s0_anc(sa, vis_stk) and _ensure_s0_anc(sb, vis_stk)):
            return False
        if apply_op(sop, sa, sb, vl) != val:
            return False
        cand_d[val] = (sop, sa, sb)
        seen_r.add(val)
        return True

    for tv in req_targets:
        _, rec = gpu_hits[tv]
        for op, a, b, rv in rec:
            if a not in seen_r and not _ensure_s0_anc(a, set()):
                return None
            if b not in seen_r and not _ensure_s0_anc(b, set()):
                return None
            if apply_op(op, a, b, vl) != rv:
                return None
            if rv not in seeds_set and rv not in cand_d:
                cand_d[rv] = (op, a, b)
            seen_r.add(rv)
        if tv not in cand_d:
            return None
    return cand_d


_PERSISTENT_GPU_LATTICE: Optional[dict] = None
_PERSISTENT_GPU_LOCK = threading.Lock()


def release_persistent_gpu_lattice() -> None:
    """Release persistent GPU reference lattice buffers cleanly."""
    global _PERSISTENT_GPU_LATTICE
    with _PERSISTENT_GPU_LOCK:
        lat = _PERSISTENT_GPU_LATTICE
        _PERSISTENT_GPU_LATTICE = None
    if lat is not None:
        dev_id = int(lat.get("dev_id", 0))
        lat.clear()
        try:
            import cupy as cp  # type: ignore
            with _gpu_device_lock(dev_id):
                with cp.cuda.Device(dev_id):
                    gc.collect()
                    cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass


def init_persistent_gpu_lattice(
    max_nodes: int = 32_000_000,
    vl: int = (1 << 60) - 1,
    dev_override: Optional[int] = None,
) -> dict:
    """
    Build and pin a canonical `{1}`-seeded Reference Lattice once on GPU 1 (or `dev_override` / GPU 0)
    using depth-layered arithmetic expansion (`max_c=0`, up to `32M` nodes) so every puzzle can
    probe millions of `{1}` paths + 2-hop backward cones in ~0.2s without rebuilding `{1}` paths
    1,000 times. Safe no-op under mocked or low-VRAM backends.
    """
    global _PERSISTENT_GPU_LATTICE
    with _PERSISTENT_GPU_LOCK:
        _t_lat0 = time.perf_counter()
        if _PERSISTENT_GPU_LATTICE is not None:
            return {
                "ready": True,
                "dev_id": _PERSISTENT_GPU_LATTICE["dev_id"],
                "n_dict": _PERSISTENT_GPU_LATTICE["n_dict"],
            }
        if not has_gpu_mitm():
            return {"ready": False, "reason": "no_gpu"}
        try:
            import cupy as cp  # type: ignore
            import numpy as np  # type: ignore
            if not callable(getattr(cp, "RawKernel", None)):
                return {"ready": False, "reason": "no_nvrtc"}
            n_devs = max(1, int(cp.cuda.runtime.getDeviceCount()))
            dev_id = (int(dev_override) % n_devs) if dev_override is not None else (1 if n_devs >= 2 else 0)
            kernels = _get_cuda_mitm_kernels(cp, dev_id)
            if kernels is None:
                return {"ready": False, "reason": "kernel_compile_failed"}
            k_ins, _, _, _, _, _, k_bfs, _, _, _ = kernels[:10]
            if not getattr(type(k_ins), "__module__", "").startswith("cupy"):
                return {"ready": False, "reason": "mocked_cupy"}

            with _gpu_device_lock(dev_id):
                with cp.cuda.Device(dev_id):
                    _release_cupy_dev_memory(cp, dev_id, do_gc=False, free_all_pinned=True)
                    mem_fn = getattr(getattr(cp.cuda, "runtime", None), "memGetInfo", None)
                    free_b = 14 << 30
                    if callable(mem_fn):
                        free_b, _ = mem_fn()
                    # Reserve at least ~13 GB free VRAM on GPU 1 for Twin-GPU zero-copy wave sweeps
                    if free_b < (13 << 30):
                        max_nodes = min(max_nodes, 24_000_000)
                    ht_pow = 27 if max_nodes >= 40_000_000 else 26
                    ht_cap = 1 << ht_pow
                    max_n_cap = min(int(max_nodes), int(ht_cap * 0.56))
                    dict_alloc = max_n_cap + min(524_288, max(65_536, max_n_cap // 16))
                    shift = 3
                    tag_mask = 7
                    blk = 256

                    ht_gpu = cp.zeros(ht_cap, dtype=cp.uint64)
                    ht_mask = np.uint64(ht_cap - 1)
                    dict_vals = cp.zeros(dict_alloc, dtype=cp.uint64)
                    dict_meta = cp.zeros(dict_alloc, dtype=cp.uint64)
                    s0 = [1]
                    dict_vals[:1] = cp.asarray(np.array(s0, dtype=np.uint64))
                    seed_sentinel = np.uint64((0xFFFFFFF << 36) | (0xFFFFFFF << 8) | (3 << 6) | 0)
                    dict_meta[:1] = cp.asarray(np.array([seed_sentinel], dtype=np.uint64))
                    d_count = cp.asarray(np.array([1], dtype=np.uint32))
                    k_ins(((1 + blk - 1) // blk,), (blk,), (dict_vals[:1], cp.zeros(1, dtype=np.uint8), np.uint32(1), ht_gpu, ht_mask, np.uint32(shift)))

                    def _exp_lat(a_s: int, a_e: int, b_s: int, b_e: int, same_s: int, max_c: int, cap_n: int) -> int:
                        cur_c = int(d_count.item())
                        guard_m = min(131_072, max(1024, dict_alloc // 4))
                        stop_t = min(max_n_cap, cap_n, max(1024, dict_alloc - guard_m))
                        if cur_c >= stop_t or a_e <= a_s or b_e <= b_s:
                            return cur_c
                        na_t = a_e - a_s
                        nb_t = b_e - b_s
                        rem_e = max(1, stop_t - cur_c)
                        est_p = (na_t * (na_t + 1) // 2) if same_s else (na_t * nb_t)
                        a_step = max(1, min(na_t, est_p // max(1, rem_e * 8))) if est_p > rem_e * 10 else 1
                        a_cnt = (na_t + a_step - 1) // a_step
                        ak = 0
                        while ak < a_cnt and cur_c < stop_t:
                            chunk_a = min(a_cnt - ak, max(1, 48_000_000 // max(1, nb_t)))
                            if chunk_a == 1 and nb_t > 48_000_000:
                                ia_one = a_s + ak * a_step
                                for bo in range(b_s, b_e, 48_000_000):
                                    if cur_c >= stop_t:
                                        break
                                    nb_s = min(48_000_000, b_e - bo)
                                    k_bfs(
                                        ((nb_s + blk - 1) // blk,), (blk,),
                                        (
                                            dict_vals, dict_meta, d_count,
                                            np.uint32(stop_t), np.uint32(dict_alloc),
                                            np.uint32(ia_one), np.uint32(1), np.uint32(1), np.uint32(0),
                                            np.uint32(bo), np.uint32(nb_s), np.uint32(same_s),
                                            np.uint32(max_c), np.uint32(1),
                                            np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift),
                                        ),
                                    )
                                    cur_c = int(d_count.item())
                                ak += 1
                                continue
                            tot_p = chunk_a * nb_t
                            k_bfs(
                                ((tot_p + blk - 1) // blk,), (blk,),
                                (
                                    dict_vals, dict_meta, d_count,
                                    np.uint32(stop_t), np.uint32(dict_alloc),
                                    np.uint32(a_s + ak * a_step), np.uint32(chunk_a), np.uint32(a_step), np.uint32(0),
                                    np.uint32(b_s), np.uint32(nb_t), np.uint32(same_s),
                                    np.uint32(max_c), np.uint32(1),
                                    np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift),
                                ),
                            )
                            cur_c = int(d_count.item())
                            ak += chunk_a
                        return cur_c

                    # Depth-layered BFS (max_c=0 -> unconditional depth expansion, tree cost clamped at 63)
                    d1_e = _exp_lat(0, 1, 0, 1, 1, 0, max_n_cap)
                    d2_e = _exp_lat(0, d1_e, 0, d1_e, 1, 0, max_n_cap)
                    d3_e = _exp_lat(0, d2_e, 0, d2_e, 1, 0, max_n_cap)
                    d4_e = _exp_lat(0, d3_e, 0, d3_e, 1, 0, max_n_cap)
                    d5_e = _exp_lat(0, d4_e, 0, d4_e, 1, 0, min(max_n_cap, 2_000_000))
                    d6_core = _exp_lat(d4_e, d5_e, 0, d4_e, 0, 0, int(max_n_cap * 0.25))
                    d6_e = _exp_lat(d4_e, d5_e, d4_e, d5_e, 1, 0, int(max_n_cap * 0.45))
                    d6_top = max(d6_core, d6_e)
                    d7_e = _exp_lat(d5_e, d6_top, 0, d5_e, 0, 0, int(max_n_cap * 0.78))
                    if d7_e < int(max_n_cap * 0.92):
                        d7_e = _exp_lat(d5_e, d6_top, d5_e, d6_top, 1, 0, max_n_cap)
                    if d7_e < int(max_n_cap * 0.90) and d4_e > 1:
                        _exp_lat(d6_top, d7_e, 0, d4_e, 0, 0, max_n_cap)
                    l1_e = min(256, d4_e if d4_e > 1 else d1_e)

                    n_dict = min(int(d_count.item()), dict_alloc)
                    dict_vals_h = cp.asnumpy(dict_vals[:n_dict])
                    dict_meta_h = cp.asnumpy(dict_meta[:n_dict])
                    dict_meta = None
                    d_count = None
                    s1_gpu = cp.ascontiguousarray(dict_vals[1:l1_e]) if l1_e > 1 else cp.empty(0, dtype=cp.uint64)
                    k_bhist_l = kernels[19] if len(kernels) >= 21 else None
                    k_bscat_l = kernels[20] if len(kernels) >= 21 else None

                    def _drop_lat_vals() -> None:
                        nonlocal dict_vals
                        dict_vals = None
                        try:
                            cp.get_default_memory_pool().free_all_blocks()
                        except Exception:
                            pass

                    pool_gpu, cost_gpu, pool_didx_h = _bucketed_sort_dict(
                        cp, dict_vals, dict_vals_h, dict_meta_h, n_dict, bucket_max=8_000_000,
                        k_hist=k_bhist_l, k_scatter=k_bscat_l, release_vals_cb=_drop_lat_vals,
                    )
                    dict_vals = None
                    y_arr, yc_arr = _build_y_bank(
                        cp, pool_gpu, cost_gpu, cp.asarray(np.array([1], dtype=np.uint64)),
                        s1_gpu, 65_536, 0, cp.uint64(shift), tag_mask,
                    )
                    n_pool = int(len(pool_gpu))
                    piv_step = max(1, (n_pool + 65535) // 65536)
                    pivots_gpu = cp.ascontiguousarray(pool_gpu[::piv_step][:65536])
                    gc.collect()
                    cp.get_default_memory_pool().free_all_blocks()
                    _record_gpu_peak_stats(dev_id, n_dict, int(len(y_arr)), cp)
                    _PERSISTENT_GPU_LATTICE = {
                        "dev_id": dev_id,
                        "vl": int(vl),
                        "shift": shift,
                        "n_dict": n_dict,
                        "n_pool": n_pool,
                        "piv_step": piv_step,
                        "ht_gpu": ht_gpu,
                        "ht_mask": ht_mask,
                        "pool_gpu": pool_gpu,
                        "cost_gpu": cost_gpu,
                        "s1_gpu": s1_gpu,
                        "y_arr": y_arr,
                        "yc_arr": yc_arr,
                        "pivots_gpu": pivots_gpu,
                        "dict_vals_h": dict_vals_h,
                        "dict_meta_h": dict_meta_h,
                        "pool_didx_h": pool_didx_h,
                    }
                    _emit_gpu_event("lat_build", dev_id, n_dict=n_dict, ht_pow=int(ht_pow), dt_s=round(time.perf_counter() - _t_lat0, 4))
                    return {"ready": True, "dev_id": dev_id, "n_dict": n_dict}
        except Exception as exc_lat:
            diag_warn("gpu_persistent_lattice", "Failed init persistent GPU lattice", exc_lat)
            try:
                import cupy as cp_clean  # type: ignore
                cp_clean.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass
            return {"ready": False, "reason": repr(exc_lat)}


def probe_persistent_gpu1_lattice(
    targets: list[int],
    seeds: list[int],
    vl: int,
    *,
    out_edges: Optional[set[tuple[str, int, int, int]]] = None,
    out_by_target: Optional[dict[int, list[tuple[int, list[tuple[str, int, int, int]]]]]] = None,
) -> int:
    """
    Query the persistent `{1}` GPU Reference Lattice in <0.25s with zero BFS rebuild cost.
    Prepends `1 = s0 / s0` when `1 not in seeds` and validates every step against `vl`.
    """
    if _GPU_RPC_CLIENT is not None and not _GPU_SERVER_LOCAL:
        _tgt_lat = max(0, int(_GPU_RPC_CLIENT[3]) - 1)
        res_rpc, st_map = _gpu_rpc_call(
            "probe_lat",
            {"targets": list(targets), "seeds": list(seeds), "vl": int(vl)},
            target_gpu=_tgt_lat,
        )
        merge_gpu_peak_stats(st_map)
        if not res_rpc:
            return 0
        edges_r, by_t_r, hits_r = res_rpc
        if out_edges is not None and edges_r:
            out_edges.update(edges_r)
        if out_by_target is not None and by_t_r:
            for tv_k, recs_k in by_t_r.items():
                out_by_target.setdefault(tv_k, []).extend(recs_k)
        return int(hits_r)
    lat = _PERSISTENT_GPU_LATTICE
    if lat is None or not targets or not seeds:
        return 0
    dev_id = int(lat["dev_id"])
    vl_lat = int(lat["vl"])
    seeds_set = set(seeds)
    sv_one = 1 if 1 in seeds_set else min(s for s in seeds if s > 0)
    need_one_op = (1 not in seeds_set)
    t_orig = sorted(t for t in targets if 0 < t <= vl and t not in seeds_set)
    t_orig_set = set(t_orig)
    t_req = [t for t in t_orig if t <= vl_lat]
    diff_link_lat: dict[int, list[tuple[int, int]]] = defaultdict(list)
    mul_link_lat: dict[int, list[tuple[int, int]]] = defaultdict(list)
    seen_q_lat = set(t_req)
    lat_probe_cap = min(vl, vl_lat, 1 << 52)
    # Probe closest pairwise target differences, exact quotients, and pairwise GCDs (unlocks >44b & 60b puzzles)
    diff_lat_cands: list[tuple[int, int]] = []
    gcd_lat_counts: Counter[int] = Counter()
    for i_l, ti_v in enumerate(t_orig[:32]):
        for tj_v in t_orig[i_l + 1 : 32]:
            dv = tj_v - ti_v
            if 1 < dv <= lat_probe_cap and dv not in seeds_set:
                diff_lat_cands.append((dv.bit_length(), dv))
                diff_link_lat[dv].append((ti_v, tj_v))
            if ti_v > 1 and (tj_v % ti_v) == 0:
                ql_v = tj_v // ti_v
                if 1 < ql_v <= lat_probe_cap and ql_v not in seeds_set:
                    diff_lat_cands.append((ql_v.bit_length(), ql_v))
                    mul_link_lat[ql_v].append((ti_v, tj_v))
            gv = math.gcd(ti_v, tj_v)
            if 16 <= gv <= lat_probe_cap and gv not in seeds_set:
                gcd_lat_counts[gv] += 1
    for gv, cnt_g in gcd_lat_counts.most_common(16):
        if cnt_g >= 2 and gv not in seen_q_lat and len(t_req) < 240:
            seen_q_lat.add(gv)
            t_req.append(gv)
    diff_lat_cands.sort()
    for _, dv in diff_lat_cands[:64]:
        if len(t_req) >= 240:
            break
        if dv not in seen_q_lat:
            seen_q_lat.add(dv)
            t_req.append(dv)
    if not t_req:
        return 0
    _t_lp0 = time.perf_counter()
    hits_added = 0
    try:
        import cupy as cp  # type: ignore
        import numpy as np  # type: ignore
        kernels = _get_cuda_mitm_kernels(cp, dev_id)
        if kernels is None:
            return 0
        _, k_dir, k_l1, _, k_sq, k_yj, _, k_xytr, _, _ = kernels[:10]
        k_near = kernels[14] if len(kernels) >= 15 else None
        ht_gpu = lat["ht_gpu"]
        ht_mask = lat["ht_mask"]
        shift = int(lat["shift"])
        pool_gpu = lat["pool_gpu"]
        y_arr = lat["y_arr"]
        yc_arr = lat["yc_arr"]
        pivots_gpu = lat["pivots_gpu"]
        cost_gpu = lat["cost_gpu"]
        s1_gpu = lat["s1_gpu"]
        n_pool = int(lat["n_pool"])
        n_y = int(len(y_arr))
        n_piv = int(len(pivots_gpu))
        piv_step = int(lat["piv_step"])
        n_dict = int(lat["n_dict"])
        dict_vals_h = lat["dict_vals_h"]
        dict_meta_h = lat["dict_meta_h"]
        pool_didx_h = lat["pool_didx_h"]
        if n_pool == 0 or n_y == 0:
            return 0

        with _gpu_device_lock(dev_id):
            with cp.cuda.Device(dev_id):
                blk = 256
                nq = len(t_req)
                q_vals_g = cp.asarray(np.array(t_req, dtype=np.uint64))
                q_tidx_g = cp.arange(nq, dtype=np.uint32)
                q_bc_g = cp.zeros(nq, dtype=np.uint8)
                best_g = cp.asarray(np.full(nq, np.uint64((36 << 56) | 0x00FFFFFFFFFFFFFF), dtype=np.uint64))
                k_dir(((nq + blk - 1) // blk,), (blk,), (q_vals_g, q_tidx_g, q_bc_g, np.uint32(nq), ht_gpu, ht_mask, np.uint32(shift), best_g))
                nl1 = int(len(s1_gpu))
                if nl1 > 0:
                    k_l1(((nq * nl1 + blk - 1) // blk,), (blk,), (q_vals_g, q_tidx_g, q_bc_g, np.uint32(nq), s1_gpu, np.uint32(nl1), np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift), best_g))
                tot_xy = nq * n_y
                k_yj(((tot_xy + blk - 1) // blk,), (blk,), (q_vals_g, q_tidx_g, q_bc_g, np.uint32(0), np.uint32(nq), y_arr, yc_arr, np.uint32(n_y), np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift), best_g))
                k_sq(((tot_xy + blk - 1) // blk,), (blk,), (q_vals_g, q_tidx_g, q_bc_g, np.uint32(0), np.uint32(nq), y_arr, yc_arr, np.uint32(n_y), np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift), best_g))
                k_xytr(
                    ((tot_xy + blk - 1) // blk,), (blk,),
                    (
                        q_vals_g, q_tidx_g, q_bc_g, np.uint32(0), np.uint32(nq),
                        pool_gpu, cost_gpu, np.uint32(n_pool),
                        pivots_gpu, np.uint32(n_piv), np.uint32(piv_step),
                        y_arr, yc_arr, np.uint32(n_y),
                        np.uint64(vl), np.int32(8), np.uint32(48), np.uint32(0),
                        ht_gpu, ht_mask, np.uint32(shift), best_g, 0, 0,
                    ),
                )
                near_h = ()
                if k_near is not None and n_pool >= 16:
                    try:
                        sentinel_near = np.uint64((99 << 56) | 0x00FFFFFFFFFFFFFF)
                        near_best_g = cp.asarray(np.full(nq * 8, sentinel_near, dtype=np.uint64))
                        k_near(
                            ((((nq * 32) + blk - 1) // blk),), (blk,),
                            (
                                q_vals_g, q_tidx_g, q_bc_g, np.uint32(0), np.uint32(nq),
                                pool_gpu, cost_gpu, np.uint32(n_pool),
                                pivots_gpu, np.uint32(n_piv), np.uint32(piv_step),
                                np.uint32(384), np.uint32(min(48, max(24, vl.bit_length()))),
                                ht_gpu, ht_mask, np.uint32(shift),
                                near_best_g, 0,
                            ),
                        )
                        near_h = cp.asnumpy(near_best_g)
                        del near_best_g
                    except Exception:
                        near_h = ()
                best_h = cp.asnumpy(best_g)
                del q_vals_g, q_tidx_g, q_bc_g, best_g

                # Batch-decode all matched y, s1, x, and near-sum pool indices in minimal PCIe roundtrips
                raw_lat = []
                lat_y_idxs: set[int] = set()
                lat_s1_idxs: set[int] = set()
                for ti_l, raw_pk in enumerate(best_h):
                    pk = int(raw_pk)
                    tc = (pk >> 56) & 0xFF
                    if tc >= 36 or (pk & 0x00FFFFFFFFFFFFFF) == 0x00FFFFFFFFFFFFFF:
                        continue
                    yi = (pk >> 12) & 0xFFFFFFF
                    off_b = (pk >> 4) & 0xFF
                    qop = pk & 0xF
                    raw_lat.append((t_req[ti_l], yi, off_b, qop))
                    if qop != 0:
                        if off_b == 116:
                            lat_s1_idxs.add(yi)
                        else:
                            lat_y_idxs.add(yi)

                lat_y_map: dict[int, int] = {}
                if lat_y_idxs:
                    yl = sorted(i for i in lat_y_idxs if 0 <= i < n_y)
                    if yl:
                        yvh = cp.asnumpy(y_arr[cp.asarray(np.array(yl, dtype=np.int64))])
                        lat_y_map = {idx_y: int(vy) for idx_y, vy in zip(yl, yvh)}
                lat_s1_map: dict[int, int] = {}
                if lat_s1_idxs:
                    sl_l = sorted(i for i in lat_s1_idxs if 0 <= i < nl1)
                    if sl_l:
                        svh = cp.asnumpy(s1_gpu[cp.asarray(np.array(sl_l, dtype=np.int64))])
                        lat_s1_map = {idx_s: int(vs) for idx_s, vs in zip(sl_l, svh)}

                xy_lat_q = []
                for idx_l, (tv, yi, off_b, qop) in enumerate(raw_lat):
                    if qop != 0 and off_b not in (116, 117, 118):
                        yv_u = lat_y_map.get(yi, 0)
                        if yv_u > 1:
                            so = (off_b - 256 - 16) if off_b >= 200 else (off_b - 16)
                            xy_lat_q.append((idx_l, tv // yv_u, so))
                x_lat_map: dict[int, int] = {}
                if xy_lat_q:
                    pos_xy = cp.asnumpy(cp.searchsorted(pool_gpu, cp.asarray(np.array([it[1] for it in xy_lat_q], dtype=np.uint64))))
                    pidxs_l = []
                    rmap_l = []
                    for k_l, (idx_l, _, so) in enumerate(xy_lat_q):
                        pi_l = int(pos_xy[k_l]) + so
                        if 0 <= pi_l < n_pool:
                            rmap_l.append((idx_l, len(pidxs_l)))
                            pidxs_l.append(pi_l)
                    if pidxs_l:
                        xsel = cp.asnumpy(pool_gpu[cp.asarray(np.array(pidxs_l, dtype=np.int64))])
                        for idx_l, px in rmap_l:
                            x_lat_map[idx_l] = int(xsel[px])

                near_lat_raw = []
                near_pis_l: set[int] = set()
                for pk_n in near_h:
                    pk_i = int(pk_n)
                    tc_n = (pk_i >> 58) & 0x3F
                    if tc_n >= 36 or (pk_i & 0x00FFFFFFFFFFFFFF) == 0x00FFFFFFFFFFFFFF:
                        continue
                    qi_n = (pk_i >> 42) & 0xFFFF
                    pidx_n = (pk_i >> 14) & 0xFFFFFFF
                    sgn_n = pk_i & 1
                    if qi_n < nq and pidx_n < n_pool:
                        near_lat_raw.append((t_req[qi_n], pidx_n, sgn_n))
                        near_pis_l.add(pidx_n)
                pi_vmap_lat: dict[int, int] = {}
                if near_pis_l:
                    pl_s = sorted(near_pis_l)
                    pvh = cp.asnumpy(pool_gpu[cp.asarray(np.array(pl_s, dtype=np.int64))])
                    pi_vmap_lat = {pi_v: int(val_p) for pi_v, val_p in zip(pl_s, pvh)}

                lat_cand_entries = []
                all_lat_parts: set[int] = set()
                for idx_l, (tv, yi, off_b, qop) in enumerate(raw_lat):
                    yv_h = lat_s1_map.get(yi, 0) if off_b == 116 else lat_y_map.get(yi, 0)
                    xv_h = x_lat_map.get(idx_l, 0)
                    pt = _expand_hit_parts_and_tail(tv, yv_h, xv_h, off_b, qop, vl)
                    if pt is not None:
                        parts, tails = pt
                        lat_cand_entries.append((tv, parts, tails))
                        for vp in parts:
                            if vp > 1 and vp not in seeds_set:
                                all_lat_parts.add(vp)
                for tv, pidx_n, sgn_n in near_lat_raw:
                    xv_n = pi_vmap_lat.get(pidx_n, 0)
                    if xv_n <= 1:
                        continue
                    rem_n = (tv - xv_n) if (sgn_n == 0 and tv > xv_n) else ((xv_n - tv) if (sgn_n == 1 and xv_n > tv) else 0)
                    if 0 < rem_n <= vl:
                        op_n = "+" if sgn_n == 0 else "-"
                        if apply_op(op_n, xv_n, rem_n, vl) == tv:
                            lat_cand_entries.append((tv, [xv_n, rem_n], [(op_n, xv_n, rem_n, tv)]))
                            for vp in (xv_n, rem_n):
                                if vp > 1 and vp not in seeds_set:
                                    all_lat_parts.add(vp)

                val_to_didx_lat: dict[int, int] = {}
                if all_lat_parts:
                    lp_s = sorted(all_lat_parts)
                    pos_lp = cp.asnumpy(cp.clip(cp.searchsorted(pool_gpu, cp.asarray(np.array(lp_s, dtype=np.uint64))), 0, n_pool - 1))
                    fv_lp = cp.asnumpy(pool_gpu[cp.asarray(pos_lp)])
                    fd_lp = pool_didx_h[pos_lp]
                    for ov, fv_v, di_v in zip(lp_s, fv_lp, fd_lp):
                        if int(fv_v) == ov:
                            val_to_didx_lat[ov] = int(di_v)

                def _trace_one_lat(val: int) -> Optional[list[tuple[str, int, int, int]]]:
                    if val == 1:
                        return [("/", sv_one, sv_one, 1)] if need_one_op else []
                    if val in seeds_set:
                        return []
                    root_di = val_to_didx_lat.get(val)
                    if root_di is None:
                        return None
                    out_ops: list[tuple[str, int, int, int]] = []
                    seen_v = {1} | seeds_set
                    if need_one_op:
                        out_ops.append(("/", sv_one, sv_one, 1))
                    vis_s: set[int] = set()

                    def _dfs(di: int) -> bool:
                        if di <= 0 or di >= n_dict:
                            return int(dict_vals_h[0]) in seen_v
                        dv = int(dict_vals_h[di])
                        if dv in seen_v:
                            return True
                        if di in vis_s or len(vis_s) > 24:
                            return False
                        dm = int(dict_meta_h[di])
                        pa = (dm >> 36) & 0xFFFFFFF
                        pb = (dm >> 8) & 0xFFFFFFF
                        opc = (dm >> 6) & 3
                        if pa == 0xFFFFFFF:
                            return dv in seen_v
                        vis_s.add(di)
                        if not (_dfs(pa) and _dfs(pb)):
                            vis_s.remove(di)
                            return False
                        vis_s.remove(di)
                        va = int(dict_vals_h[pa])
                        vb = int(dict_vals_h[pb])
                        ops = _M_OP_STR[opc]
                        if apply_op(ops, va, vb, vl) != dv:
                            return False
                        seen_v.add(dv)
                        out_ops.append((ops, va, vb, dv))
                        return True

                    return out_ops if _dfs(root_di) else None

                for tv, parts, tails in lat_cand_entries:
                    seq_l: list[tuple[str, int, int, int]] = []
                    seen_w = set(seeds_set)
                    ok_l = True
                    for vp in parts:
                        rp = _trace_one_lat(vp)
                        if rp is None:
                            ok_l = False
                            break
                        for st in rp:
                            if st[3] not in seen_w and apply_op(st[0], st[1], st[2], vl) == st[3]:
                                seen_w.add(st[3])
                                seq_l.append(st)
                    if not ok_l:
                        continue
                    for st in tails:
                        if st[3] not in seen_w and apply_op(st[0], st[1], st[2], vl) == st[3]:
                            seen_w.add(st[3])
                            seq_l.append(st)
                    if tv in seen_w and seq_l:
                        avail_c = set(seeds_set)
                        if all((st[1] in avail_c and st[2] in avail_c and apply_op(st[0], st[1], st[2], vl) == st[3] and (avail_c.add(st[3]) or True)) for st in seq_l):
                            if out_edges is not None:
                                out_edges.update(seq_l)
                                for t_lo, t_hi in diff_link_lat.get(tv, ()):
                                    if apply_op("+", t_lo, tv, vl) == t_hi:
                                        out_edges.add(("+", t_lo, tv, t_hi))
                                    if apply_op("-", t_hi, tv, vl) == t_lo:
                                        out_edges.add(("-", t_hi, tv, t_lo))
                                for t_lo, t_hi in mul_link_lat.get(tv, ()):
                                    if apply_op("*", t_lo, tv, vl) == t_hi:
                                        out_edges.add(("*", t_lo, tv, t_hi))
                                    if apply_op("/", t_hi, t_lo, vl) == tv:
                                        out_edges.add(("/", t_hi, t_lo, tv))
                            if out_by_target is not None and tv in t_orig_set:
                                out_by_target[tv].append((len(seq_l), seq_l))
                            hits_added += 1
    except Exception as exc_lp:
        diag_warn("gpu_persistent_lattice_probe", f"Persistent GPU lattice probe failed on GPU {dev_id}", exc_lp)
        return hits_added
    _emit_gpu_event("lat_probe", dev_id, targets_n=len(t_req), hits=hits_added, dt_s=round(time.perf_counter() - _t_lp0, 4))
    return hits_added


def _score_saddle_worst_branches(
    puzzle: Puzzle,
    program: list[Instruction],
    defs: dict[int, tuple[str, int, int]],
    targets: list[int],
    seeds_set: set[int],
    *,
    pathway_by_target: Optional[dict[int, list]] = None,
) -> tuple[list[int], set[int]]:
    """
    Identify the highest-waste & highest-slack private branches at a feasible Saddle State
    and return `(worst_targets, F_keep)` where `F_keep` freezes surviving shared trunks.
    """
    if not defs or not targets:
        return list(targets), set(seeds_set)

    step_pos: dict[int, int] = {}
    regs_p: list[Optional[int]] = [None] * puzzle.registers
    for i_s, sv in enumerate(puzzle.seeds):
        regs_p[i_s] = sv
    for st_i, ins in enumerate(program):
        va = regs_p[ins.src1]
        vb = regs_p[ins.src2]
        rv = apply_op(ins.op, va, vb, puzzle.value_limit) if (va is not None and vb is not None) else None
        if rv is not None:
            regs_p[ins.dst] = rv
            step_pos.setdefault(rv, st_i)

    users: dict[int, set[int]] = defaultdict(set)
    for rv, (_, a, b) in defs.items():
        if a not in seeds_set:
            users[a].add(rv)
        if b not in seeds_set:
            users[b].add(rv)

    t_set = set(targets)
    pbt = pathway_by_target or {}
    scored: list[tuple[float, int, set[int]]] = []
    for tv in targets:
        if tv in seeds_set or tv not in defs:
            continue
        cone: set[int] = set()
        stk = [tv]
        while stk:
            u = stk.pop()
            if u in seeds_set or u in cone or u not in defs:
                continue
            cone.add(u)
            _, pa, pb = defs[u]
            stk.append(pa)
            stk.append(pb)
        excl = {u for u in cone if len(users.get(u, ())) <= 1 and (u == tv or u not in t_set)}
        shared_cnt = len(cone) - len(excl)
        spill_risk = 0
        for u in cone:
            _, pa, pb = defs[u]
            pu = step_pos.get(u, -1)
            for p_in in (pa, pb):
                pp = step_pos.get(p_in, -1)
                if pu >= 0 and pp >= 0 and (pu - pp) > 26:
                    spill_risk += 1
        recs_tv = pbt.get(tv) or ()
        alt_min = min((c for c, _ in recs_tv), default=len(excl))
        disc_slack = max(0, len(excl) - alt_min)
        bit_scale = max(3.5, tv.bit_length() / 5.5)
        bit_excess = max(0.0, float(len(excl)) - bit_scale)
        ratio_excess = max(0.0, (float(alt_min) / bit_scale) - 1.0) * 1.35
        scarcity_bonus = 1.2 if (len(recs_tv) <= 1 and len(excl) >= 6) else 0.0
        waste = (
            float(len(excl))
            + 1.5 * float(spill_risk)
            + 2.0 * float(disc_slack)
            + 0.75 * bit_excess
            + ratio_excess
            + scarcity_bonus
            - 0.35 * float(shared_cnt)
        )
        scored.append((waste, tv, excl))

    if not scored:
        return list(targets), set(defs.keys()) | seeds_set

    scored.sort(key=lambda x: (-x[0], -x[1]))
    k_pick = min(len(scored), max(4, (len(targets) * 2) // 5 if len(targets) >= 20 else len(targets) // 3))
    worst_items = [it for it in scored[:k_pick] if it[0] >= 2.5] or scored[:k_pick]
    worst_targets = [it[1] for it in worst_items]
    worst_excl: set[int] = set()
    for _, _, ex in worst_items:
        worst_excl.update(ex)
    f_keep = {u for u in defs if u not in worst_excl}
    return worst_targets, f_keep


def _hypergraph_bellman_ford_defs(
    edges_pool: set[tuple[str, int, int, int]] | list[tuple[str, int, int, int]],
    seeds_set: set[int],
    targets: list[int],
    vl: int,
    *,
    mode: str = "shortest",
    share_weights: Optional[dict[int, float]] = None,
    maxima_bonus_vals: Optional[set[int]] = None,
    max_rounds: int = 24,
    max_time_s: float = 0.25,
) -> tuple[set[int], dict[int, tuple[str, int, int]], dict[int, float]]:
    """
    Global frontier Bellman-Ford shortest-path & Steiner relaxation over a 2-input
    arithmetic hypergraph `edges_pool = {(op, a, b, rv)}`.

    Unlike single-pass FIFO BFS (`_reachable_defs_from_edges`), iteratively relaxes
    all reachable hyperedges up to `max_rounds` using exact deduplicated ancestor cones
    (`cone_nodes[a] | cone_nodes[b]`) and live-parent acyclicity checks, optimizing:
      - `mode="shortest"`: exact minimum shared DAG cone cost per node.
      - `mode="steiner"`: amortized global Steiner objective weighted by target support.
      - `mode="maxima"`: upper-extreme backbone-weighted global DAG relaxation.
    Returns `(reached_values, acyclic_defs_map, best_scores)`.
    """
    t0_bf = time.perf_counter()
    valid_edges: list[tuple[str, int, int, int]] = []
    by_arg: dict[int, list[tuple[str, int, int, int]]] = defaultdict(list)
    seen_e: set[tuple[str, int, int, int]] = set()
    for ed in sorted(edges_pool):
        op, a, b, rv = ed
        if rv in seeds_set or rv == a or rv == b or ed in seen_e:
            continue
        if apply_op(op, a, b, vl) != rv:
            continue
        seen_e.add(ed)
        valid_edges.append(ed)
        by_arg[a].append(ed)
        if b != a:
            by_arg[b].append(ed)

    reached: set[int] = set(seeds_set)
    defs_out: dict[int, tuple[str, int, int]] = {}
    cone_nodes: dict[int, frozenset[int]] = {s: frozenset() for s in seeds_set}
    best_score: dict[int, float] = {s: 0.0 for s in seeds_set}
    best_sz: dict[int, int] = {s: 0 for s in seeds_set}
    if not valid_edges:
        return reached, defs_out, best_score

    node_w: dict[int, float] = {}
    if mode != "shortest":
        sw = share_weights or {}
        mb = maxima_bonus_vals or set()
        for _, a, b, rv in valid_edges:
            for nv in (a, b, rv):
                if nv in seeds_set or nv in node_w:
                    continue
                sup = max(1.0, float(sw.get(nv, 1.0)))
                w_v = 1.0 / min(5.0, 1.0 + 0.65 * max(0.0, sup - 1.0))
                if mode == "maxima" and nv in mb:
                    w_v *= 0.55
                node_w[nv] = w_v

    def _depends_on(start_u: int, forbidden_v: int) -> bool:
        if start_u in seeds_set or start_u not in defs_out:
            return False
        if start_u == forbidden_v:
            return True
        stk_c = [start_u]
        vis_c = set(seeds_set)
        while stk_c:
            cur_u = stk_c.pop()
            if cur_u == forbidden_v:
                return True
            if cur_u in vis_c or cur_u not in defs_out:
                continue
            vis_c.add(cur_u)
            _, ca, cb = defs_out[cur_u]
            stk_c.append(ca)
            stk_c.append(cb)
        return False

    frontier: set[int] = set(seeds_set)
    for _ in range(max_rounds):
        if not frontier or (time.perf_counter() - t0_bf) > max_time_s:
            break
        cand_edges: list[tuple[str, int, int, int]] = []
        seen_re: set[tuple[str, int, int, int]] = set()
        for u_f in frontier:
            for ed in by_arg.get(u_f, ()):
                if ed not in seen_re:
                    seen_re.add(ed)
                    cand_edges.append(ed)
        next_frontier: set[int] = set()
        for op, a, b, rv in cand_edges:
            if a not in reached or b not in reached:
                continue
            same_active = (defs_out.get(rv) == (op, a, b))
            w_rv = 1.0 if mode == "shortest" else node_w.get(rv, 1.0)
            lb = w_rv + max(best_score[a], best_score[b])
            if not same_active and rv in best_score and lb > best_score[rv] + 1e-9:
                continue
            ca = cone_nodes[a]
            cb = cone_nodes[b]
            if rv in ca or rv in cb:
                continue
            u_set = ca | cb
            cand_sz = 1 + len(u_set)
            if mode == "shortest":
                cand_score = float(cand_sz)
            else:
                cand_score = w_rv + sum(node_w.get(x, 1.0) for x in u_set)
            new_cone = u_set | {rv}
            cur_sc = best_score.get(rv)
            if cur_sc is not None:
                cur_sz = best_sz[rv]
                is_strictly_better = (
                    cand_score < cur_sc - 1e-9
                    or (abs(cand_score - cur_sc) <= 1e-9 and cand_sz < cur_sz)
                )
                if not is_strictly_better and not (same_active and new_cone != cone_nodes.get(rv)):
                    continue
            if rv in defs_out and (_depends_on(a, rv) or _depends_on(b, rv)):
                continue
            reached.add(rv)
            defs_out[rv] = (op, a, b)
            cone_nodes[rv] = new_cone
            best_score[rv] = cand_score
            best_sz[rv] = cand_sz
            next_frontier.add(rv)
        frontier = next_frontier

    return reached, defs_out, best_score


def gpu_native_solve_puzzle(
    puzzle: Puzzle,
    *,
    seed_prog: Optional[list[Instruction]] = None,
    max_s2: int = 260_000_000,
    compile_trials: int = 128,
    max_no_improve_waves: int = 3,
    extra_basis: Optional[list[int]] = None,
    extra_recipes: Optional[list[tuple[str, int, int, int]]] = None,
    wave0_cap: Optional[int] = None,
    wave_max_cap: Optional[int] = None,
    time_budget_s: float = 20.0,
    max_saddle_cuts: int = 3,
    cpsat_workers: Optional[int] = None,
    sa_time: float = 0.8,
    sa_threads: int = 1,
    multi_gpu: Optional[bool] = None,
    require_nvrtc: bool = False,
    run_host_sync: Optional[bool] = None,
    extra_seed_progs: Optional[list[list[Instruction]]] = None,
    pre_probed_by_target: Optional[dict[int, list[tuple[int, list[tuple[str, int, int, int]]]]]] = None,
    out_diag: Optional[dict] = None,
) -> list[Instruction]:
    """
    GPU-Native Dual-T4 Infinite-Pathway Solver with Discrete Optimal Commitment:
      1. Runs multi-wave asymmetric twin-basis GPU probes concurrently across both
         Tesla T4 GPUs (`base_vals` on GPU 0, `alt_base_vals` on GPU 1) with unbounded
         `flat_q` slicing, multi-hop residual cascade (`Stage 1 -> Stage 2 -> Stage 3+`),
         Top-32 per-target recipe slots, 256-bucket GPU hub resonance, and target-pair
         affine bridges.
      2. Accumulates all discovered verified pathways (`pathway_edges`, `pathway_by_target`,
         `discovered_hubs`) all the way to complete end-to-end programs (using GPU-guided
         residual closure on any cold-start tail without falling back to CPU-only solvers).
      3. Ranks multi-path assemblies via ML (`score_future_delta_batch`, `predict_remaining_steps`),
         runs global discrete CP-SAT / E-graph recombination (`recombine_variants`), and
         refines via `setwalk_optimize_program` + `slack_anneal_program`.
      4. ONLY after confirming a strictly shorter valid discrete program (`verify_program`),
         commits it and discards superseded dominated pathways before launching deeper waves
         until convergence (`no_improve >= max_no_improve_waves`).
    """
    t_start = time.perf_counter()
    vl = int(puzzle.value_limit)
    seeds_set = set(puzzle.seeds)
    targets = sorted(set(puzzle.targets) - seeds_set)
    if not targets:
        return []

    from src.sa_engine import extract_all_program_recipes, extract_program_defs, slack_anneal_program
    from src.setwalk_engine import setwalk_optimize_program

    best_prog: Optional[list[Instruction]] = None
    best_len = 10**9
    if seed_prog is not None and verify_program(puzzle, seed_prog).valid:
        cand0 = remove_dead_ops(puzzle, seed_prog)
        if verify_program(puzzle, cand0).valid:
            best_prog = cand0
            best_len = len(cand0)

    extra_valid_progs: list[list[Instruction]] = []
    if extra_seed_progs:
        seen_ep = {tuple((ins.op, ins.src1, ins.src2, ins.dst) for ins in best_prog)} if best_prog else set()
        for ep in extra_seed_progs:
            if not ep or not verify_program(puzzle, ep).valid:
                continue
            ep_c = remove_dead_ops(puzzle, ep)
            if not verify_program(puzzle, ep_c).valid:
                continue
            sig_ep = tuple((ins.op, ins.src1, ins.src2, ins.dst) for ins in ep_c)
            if sig_ep not in seen_ep:
                seen_ep.add(sig_ep)
                extra_valid_progs.append(ep_c)
                if len(ep_c) < best_len:
                    best_prog = ep_c
                    best_len = len(ep_c)
            if len(extra_valid_progs) >= 5:
                break

    if vl < 40:
        if best_prog is None:
            from src.solvers import tiny_bfs
            try:
                tp = remove_dead_ops(puzzle, tiny_bfs.solve(puzzle))
                if verify_program(puzzle, tp).valid:
                    best_prog = tp
                    best_len = len(tp)
            except Exception as exc_t:
                diag_warn("gpu_native_tiny", f"{puzzle.id} tiny_bfs failed", exc_t)
        if best_prog is not None and best_len > 2:
            try:
                opt_p = remove_dead_ops(
                    puzzle,
                    setwalk_optimize_program(
                        puzzle, best_prog, time_budget=max(0.15, float(sa_time) * 0.5),
                        compile_trials=max(32, compile_trials // 2), n_threads=max(1, int(sa_threads)),
                    ),
                )
                if verify_program(puzzle, opt_p).valid and len(opt_p) < best_len:
                    best_prog = opt_p
            except Exception:
                pass
        return best_prog if best_prog is not None else []

    if not has_gpu_mitm():
        if require_nvrtc:
            raise RuntimeError(get_cuda_last_error() or "GPU-native solver requires CuPy + CUDA device")
    from src.ml_ranker import (
        calibrate_recipe_score,
        compute_puzzle_affinity,
        score_future_delta_batch,
        score_recipe_delta_batch,
    )
    from src.ml_tree_policy import predict_remaining_steps
    from src.recombiner import recombine_variants

    puzzle_aff = compute_puzzle_affinity(puzzle.targets)

    def _is_defs_acyclic(dmap: dict[int, tuple[str, int, int]], roots: list[int]) -> bool:
        vis_s: dict[int, int] = {}
        for rk in roots:
            if rk in vis_s:
                continue
            stk_a: list[tuple[int, int]] = [(rk, 0)]
            while stk_a:
                nv, ph = stk_a.pop()
                if nv in seeds_set or nv not in dmap:
                    continue
                if ph == 0:
                    sn = vis_s.get(nv, 0)
                    if sn == 2:
                        continue
                    if sn == 1:
                        return False
                    vis_s[nv] = 1
                    stk_a.append((nv, 1))
                    _, pa, pb = dmap[nv]
                    stk_a.append((pa, 0))
                    stk_a.append((pb, 0))
                else:
                    vis_s[nv] = 2
        return True

    def _prune_defs(dmap: dict[int, tuple[str, int, int]], req: list[int]) -> dict[int, tuple[str, int, int]]:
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

    def _reachable_defs_from_edges(edges_pool: set[tuple[str, int, int, int]]) -> tuple[set[int], dict[int, tuple[str, int, int]]]:
        """Forward BFS over sorted `edges_pool` from `puzzle.seeds` yielding deterministic acyclic defs."""
        reach = set(seeds_set)
        by_arg: dict[int, list[tuple[str, int, int, int]]] = defaultdict(list)
        for ed in sorted(edges_pool):
            op, a, b, rv = ed
            if rv in seeds_set or apply_op(op, a, b, vl) != rv:
                continue
            by_arg[a].append(ed)
            if b != a:
                by_arg[b].append(ed)
        defs_out: dict[int, tuple[str, int, int]] = {}
        q_idx = 0
        q_list = list(seeds_set)
        while q_idx < len(q_list):
            u = q_list[q_idx]
            q_idx += 1
            for op, a, b, rv in by_arg.get(u, ()):
                if rv not in reach and a in reach and b in reach:
                    reach.add(rv)
                    defs_out[rv] = (op, a, b)
                    q_list.append(rv)
        return reach, defs_out

    def _close_unreached_on_gpu(
        unreached: list[int],
        edges_pool: set[tuple[str, int, int, int]],
        hubs_pool: set[int],
        *,
        allow_gpu_retry: bool = True,
    ) -> None:
        """Close any cold-start tail targets directly using focused Dual-T4 waves + quotient reduction."""
        reach, _ = _reachable_defs_from_edges(edges_pool)
        rem_t = [t for t in unreached if t not in reach]
        if not rem_t:
            return
        if allow_gpu_retry:
            cur_basis = _select_diverse_basis(sorted(reach | hubs_pool), puzzle.seeds, cap=240)
            small_d = [b for b in cur_basis if 2 <= b <= 128][:32]
            qs = [(t, 42, _build_target_query_list(t, cur_basis, small_d, vl, neighbor_rad=16)) for t in rem_t]
            hits_c = _gpu_probe_queries(
                cur_basis, qs, vl, max_s2=min(max_s2, 96_000_000), max_y=98_304, max_base=240, off_rad=16,
                out_hubs=None, tpair_targets=rem_t, enable_stage2=True, residual_hops=3,
                require_nvrtc=require_nvrtc, hback_cap=16,
            )
            for _, steps in hits_c.values():
                for st in steps:
                    if st[3] not in seeds_set and apply_op(st[0], st[1], st[2], vl) == st[3]:
                        edges_pool.add(st)

        reach, _ = _reachable_defs_from_edges(edges_pool)
        rem_t = [t for t in unreached if t not in reach]
        if not rem_t:
            return
        # Iterative quotient / difference reduction probing residuals on Dual-T4 GPUs
        if 1 not in reach:
            for sv in sorted(reach):
                d1 = apply_op("/", sv, sv, vl)
                if d1 == 1:
                    edges_pool.add(("/", sv, sv, 1))
                    reach.add(1)
                    break
        if 2 not in reach and 1 in reach:
            edges_pool.add(("+", 1, 1, 2))
            reach.add(2)
        pow2s = [1]
        while (pow2s[-1] << 1) <= vl:
            nxt = pow2s[-1] << 1
            if nxt not in reach and pow2s[-1] in reach:
                edges_pool.add(("+", pow2s[-1], pow2s[-1], nxt))
                reach.add(nxt)
            pow2s.append(nxt)

        cur_vals = {t_miss: t_miss for t_miss in rem_t if t_miss not in reach}
        # Batch quotient/difference reductions across ALL remaining targets cleanly (<= 2 compact GPU waves)
        for _step_i in range(2):
            if not cur_vals:
                break
            rem_batch: dict[int, list[int]] = defaultdict(list)
            cand_anchors_all = [u for u in (reach | hubs_pool) if 2 <= u <= vl and u in reach]
            for t_miss, cur_v in list(cur_vals.items()):
                if cur_v in reach:
                    cur_vals.pop(t_miss, None)
                    continue
                near_c = sorted(cand_anchors_all, key=lambda u: abs(cur_v - u))[:24]
                small_c = sorted(cand_anchors_all)[:16]
                seen_ca: set[int] = set()
                cand_anchors = [u for u in (near_c + small_c) if not (u in seen_ca or seen_ca.add(u))]
                best_r = None
                for h in cand_anchors:
                    if h <= cur_v and (cur_v - h) < (best_r[0] if best_r else cur_v):
                        best_r = (cur_v - h, ("+", h, cur_v - h, cur_v), cur_v - h)
                    elif h > cur_v and (h - cur_v) < (best_r[0] if best_r else h):
                        best_r = (h - cur_v, ("-", h, h - cur_v, cur_v), h - cur_v)
                    q_div = cur_v // h
                    for q_c in (q_div, q_div + 1):
                        if q_c >= 2 and q_c in reach:
                            pv = q_c * h
                            if 0 < pv <= vl:
                                rem_q = abs(cur_v - pv)
                                if rem_q < (best_r[0] if best_r else cur_v):
                                    if rem_q == 0:
                                        edges_pool.add(("*", q_c, h, cur_v))
                                        reach.add(cur_v)
                                        best_r = None
                                        break
                                    e_q = ("+", pv, rem_q, cur_v) if cur_v > pv else ("-", pv, rem_q, cur_v)
                                    best_r = (rem_q, e_q, rem_q, ("*", q_c, h, pv))
                    if cur_v in reach:
                        break
                if cur_v in reach:
                    cur_vals.pop(t_miss, None)
                    continue
                if best_r is None or best_r[0] == 0 or best_r[0] >= cur_v:
                    continue
                if len(best_r) == 4:
                    edges_pool.add(best_r[3])
                    reach.add(best_r[3][3])
                edges_pool.add(best_r[1])
                rem_next = best_r[2]
                cur_vals[t_miss] = rem_next
                if rem_next not in reach:
                    rem_batch[rem_next].append(t_miss)
            if rem_batch and allow_gpu_retry:
                r_basis = _select_diverse_basis(sorted(reach | hubs_pool), puzzle.seeds, cap=200)
                r_small = [b for b in r_basis if 2 <= b <= 64][:24]
                r_qs = [
                    (rv_b, 36, _build_target_query_list(rv_b, r_basis, r_small, vl, neighbor_rad=12))
                    for rv_b in sorted(rem_batch.keys())
                ]
                probe_res = _gpu_probe_queries(
                    r_basis, r_qs, vl,
                    max_s2=min(max_s2, 48_000_000), max_y=65_536, max_base=200, off_rad=12,
                    enable_stage2=True, residual_hops=2, require_nvrtc=require_nvrtc, hback_cap=16,
                )
                for rv_b, (_, steps_b) in probe_res.items():
                    for st in steps_b:
                        if st[3] not in seeds_set and apply_op(st[0], st[1], st[2], vl) == st[3]:
                            edges_pool.add(st)
                reach, _ = _reachable_defs_from_edges(edges_pool)
                for t_miss, cur_v in list(cur_vals.items()):
                    if cur_v in reach:
                        cur_vals.pop(t_miss, None)
        # Exact power-of-2 fallback closure ONLY on any isolated remaining integer `cur_v`
        for t_miss, cur_v in cur_vals.items():
            if cur_v not in reach and cur_v > 0:
                bits = [1 << k for k in range(cur_v.bit_length()) if (cur_v >> k) & 1]
                acc = bits[-1]
                for b_low in reversed(bits[:-1]):
                    nxt_a = acc + b_low
                    if apply_op("+", acc, b_low, vl) == nxt_a:
                        edges_pool.add(("+", acc, b_low, nxt_a))
                        reach.add(nxt_a)
                    acc = nxt_a
                reach, _ = _reachable_defs_from_edges(edges_pool)

    class _PathwayDE:
        """Minimal lookup shim over GPU-discovered per-target recipe costs for ML tree policy."""

        def __init__(self, pbt: dict[int, list[tuple[int, list[tuple[str, int, int, int]]]]]):
            self._seeds: set[int] = set(seeds_set)
            self._costs: dict[int, int] = {s: 0 for s in seeds_set}
            for tv_k, recs_k in pbt.items():
                if recs_k:
                    c_min = min(c for c, _ in recs_k)
                    if tv_k not in self._costs or c_min < self._costs[tv_k]:
                        self._costs[tv_k] = c_min

        def has(self, t_val: int) -> bool:
            return t_val in self._seeds or t_val in self._costs

        def lookup_cost(self, t_val: int) -> int:
            c = self._costs.get(t_val)
            if c is not None:
                return c
            if t_val <= 0:
                return 1
            return max(1, min(28, (t_val.bit_length() + 1) // 3 + bin(t_val).count("1") // 5))

    pathway_edges: set[tuple[str, int, int, int]] = set()
    pathway_by_target: dict[int, list[tuple[int, list[tuple[str, int, int, int]]]]] = defaultdict(list)
    discovered_hubs: set[int] = set()
    committed_hubs: set[int] = set()

    _, s0_defs = build_seed_foundation(puzzle.seeds, vl, max_size=36)
    anchor_pool: set[int] = set(seeds_set) | set(s0_defs.keys())
    for rv, (op, a, b) in s0_defs.items():
        if apply_op(op, a, b, vl) == rv:
            pathway_edges.add((op, a, b, rv))
    if extra_basis:
        anchor_pool.update(v for v in extra_basis if 0 < v <= vl)
    if extra_recipes:
        for e_op, e_a, e_b, e_rv in extra_recipes:
            if e_rv not in seeds_set and apply_op(e_op, e_a, e_b, vl) == e_rv:
                pathway_edges.add((e_op, e_a, e_b, e_rv))
                if 16 <= e_rv <= vl:
                    anchor_pool.add(e_rv)
    for ep_v in extra_valid_progs:
        for rv_e, (e_op, e_a, e_b) in extract_program_defs(puzzle, ep_v).items():
            if rv_e not in seeds_set and apply_op(e_op, e_a, e_b, vl) == rv_e:
                pathway_edges.add((e_op, e_a, e_b, rv_e))
                if 16 <= rv_e <= vl:
                    anchor_pool.add(rv_e)
        for e_op, e_a, e_b, e_rv in extract_all_program_recipes(puzzle, ep_v):
            if e_rv not in seeds_set and apply_op(e_op, e_a, e_b, vl) == e_rv:
                pathway_edges.add((e_op, e_a, e_b, e_rv))

    # Reuse Stage 1 Persistent Lattice probe hits if provided; otherwise probe once in <0.25s
    if pre_probed_by_target is not None:
        for tv_p, recs_p in pre_probed_by_target.items():
            for c_p, st_p in recs_p:
                valid_st_p = [st for st in st_p if st[3] not in seeds_set and apply_op(st[0], st[1], st[2], vl) == st[3]]
                if valid_st_p:
                    pathway_edges.update(valid_st_p)
                    pathway_by_target[tv_p].append((len(valid_st_p), valid_st_p))
    else:
        probe_persistent_gpu1_lattice(
            targets, puzzle.seeds, vl,
            out_edges=pathway_edges, out_by_target=pathway_by_target,
        )

    # Mine pairwise GCD trunks for twin-GPU complementary seeding
    t_set = set(targets)
    gcd_hits: dict[int, int] = defaultdict(int)
    for i_t, ti_v in enumerate(targets):
        for tj_v in targets[i_t + 1 :]:
            for sh_d in (0, -1, 1):
                g_val = math.gcd(ti_v + sh_d, tj_v) if ti_v + sh_d > 0 else 0
                if 16 <= g_val <= vl and g_val not in t_set and g_val not in seeds_set:
                    gcd_hits[g_val] += 1
    gcd_hubs = [gv for gv, cnt in sorted(gcd_hits.items(), key=lambda kv: (-kv[1], kv[0])) if cnt >= 2][:48]
    anchor_pool.update(gcd_hubs)

    diff_cands: list[tuple[int, int, int, int]] = []
    cf_cands: list[tuple[int, int, int, int, int, int, bool]] = []
    for i_t, ti_v in enumerate(targets):
        for tj_v in targets[i_t + 1 :]:
            dv = tj_v - ti_v if tj_v >= ti_v else ti_v - tj_v
            if dv > 1 and dv not in seeds_set and dv not in t_set:
                diff_cands.append((dv.bit_length(), dv, min(ti_v, tj_v), max(ti_v, tj_v)))
            t_lo, t_hi = (ti_v, tj_v) if ti_v < tj_v else (tj_v, ti_v)
            if t_lo > 100 and t_hi > t_lo:
                p0, q_0, p1, q_1 = 0, 1, 1, 0
                x_cf, y_cf = t_hi, t_lo
                max_bit_sum = min(42, max(12, t_hi.bit_length() - 8))
                while y_cf:
                    k_cf = x_cf // y_cf
                    p2, q2 = k_cf * p1 + p0, k_cf * q_1 + q_0
                    if q2 > 4096 or p2 > 65536:
                        break
                    p0, q_0, p1, q_1 = p1, q_1, p2, q2
                    x_cf, y_cf = y_cf, x_cf - k_cf * y_cf
                    if q_1 >= 2 and p1 >= 1:
                        lhs_c = p1 * t_lo
                        rhs_c = q_1 * t_hi
                        if max(lhs_c, rhs_c) <= vl:
                            err_c = abs(rhs_c - lhs_c)
                            bsum = p1.bit_length() + q_1.bit_length() + (err_c.bit_length() if err_c > 0 else 0)
                            if err_c == 0 or (err_c <= (1 << 30) and bsum <= max_bit_sum):
                                cf_cands.append((bsum, t_lo, t_hi, p1, q_1, err_c, rhs_c >= lhs_c))
    diff_cands.sort()
    diff_link_map: dict[int, tuple[int, int]] = {}
    for _, dv, t_lo, t_hi in diff_cands[: max(96, len(targets) * 2)]:
        diff_link_map.setdefault(dv, (t_lo, t_hi))
    cf_cands.sort()
    cf_bridges: list[tuple[int, int, int, int, int, bool]] = []
    seen_cf_pairs: set[tuple[int, int, int]] = set()
    cf_probe_set: set[int] = set()
    for _, t_lo, t_hi, p_k, q_k, err_k, r_gt in cf_cands:
        key_c = (t_lo, t_hi, q_k)
        if key_c in seen_cf_pairs:
            continue
        seen_cf_pairs.add(key_c)
        cf_bridges.append((t_lo, t_hi, p_k, q_k, err_k, r_gt))
        for pv_c in (p_k, q_k, err_k):
            if pv_c > 1 and pv_c not in seeds_set and pv_c <= vl:
                cf_probe_set.add(pv_c)
        if len(cf_bridges) >= 48:
            break
    cf_probe_vals = sorted(cf_probe_set, key=lambda v: (v.bit_length(), v))[:32]

    # Mine Both Extremes (minima <-> maxima quotients, remainders, overshoot & top-bit shared MSB trunks)
    t_smalls = [t for t in targets[:4] if t >= 2]
    extreme_links: list[tuple[int, int, int, int, bool]] = []  # (t_lo, t_hi, q_ex, rem_ex, sub_mode)
    extreme_probe_set: set[int] = set()
    msb_counts: dict[int, int] = defaultdict(int)
    for t_hi in targets:
        bl_t = t_hi.bit_length()
        for sh_m in (12, 16, 20, 24, 28, 32, 36):
            if bl_t > sh_m + 6:
                msb_v = t_hi >> sh_m
                if 16 <= msb_v <= vl and msb_v not in seeds_set and msb_v not in t_set:
                    msb_counts[msb_v] += 1
        for t_lo in t_smalls:
            if t_hi <= t_lo:
                continue
            q_ex, r_ex = divmod(t_hi, t_lo)
            if q_ex >= 2 and q_ex <= vl and r_ex <= (t_lo >> 1 or 1) and (r_ex == 0 or r_ex.bit_length() <= max(16, bl_t - 10)):
                extreme_links.append((t_lo, t_hi, q_ex, r_ex, False))
                for ev in (q_ex, r_ex):
                    if 2 <= ev <= vl and ev not in seeds_set:
                        extreme_probe_set.add(ev)
            r_up = t_lo - r_ex if r_ex > 0 else 0
            q_up = q_ex + 1
            if r_up > 0 and q_up * t_lo <= vl and r_up.bit_length() <= max(16, bl_t - 10):
                extreme_links.append((t_lo, t_hi, q_up, r_up, True))
                for ev in (q_up, r_up):
                    if 2 <= ev <= vl and ev not in seeds_set:
                        extreme_probe_set.add(ev)
    msb_hubs = [mv for mv, cnt in sorted(msb_counts.items(), key=lambda kv: (-kv[1], -kv[0].bit_length(), kv[0])) if cnt >= 2][:16]
    extreme_probe_set.update(msb_hubs)
    anchor_pool.update(extreme_probe_set)
    extreme_probe_vals = sorted(extreme_probe_set, key=lambda v: (v.bit_length(), v))[:24]

    prev_multi = _GPU_MULTI_ACTIVE
    eff_multi_solve = (
        (_GPU_MULTI_ACTIVE if (_GPU_RPC_CLIENT is not None and not _GPU_SERVER_LOCAL) else True)
        if multi_gpu is None else bool(multi_gpu)
    )
    set_gpu_multi_active(eff_multi_solve)
    no_improve = 0
    wave = 0
    waves_gt0 = 0
    saddle_commits = 0
    last_t_worst: list[int] = []
    max_waves_lim = max(1, min(5, 1 + int(max_saddle_cuts)))
    eff_t_budget = max(4.0, float(time_budget_s))
    eff_wmax_cfg = min(int(max_s2), int(wave_max_cap)) if wave_max_cap else min(int(max_s2), 160_000_000)
    try:
        while no_improve < max(1, int(max_no_improve_waves)) and wave < max_waves_lim:
            elapsed_g = time.perf_counter() - t_start
            if no_improve == 0:
                w2_bud_mult = (1.52 if wave >= 3 else 1.40) if eff_wmax_cfg >= 260_000_000 else (1.36 if wave >= 3 else 1.28)
            else:
                w2_bud_mult = 1.18 if (wave == 2 and eff_wmax_cfg >= 260_000_000) else 1.02
            if wave >= 2 and best_prog is not None and elapsed_g > eff_t_budget * w2_bud_mult:
                break
            if wave == 1 and best_prog is not None and elapsed_g > eff_t_budget * 1.25:
                break
            if wave >= 1:
                waves_gt0 += 1
            val_users: dict[int, set[int]] = defaultdict(set)
            committed_defs: dict[int, tuple[str, int, int]] = {}
            committed_cone_costs: dict[int, int] = {}
            f_keep: set[int] = set()
            t_worst_list: list[int] = list(targets)
            if best_prog is not None:
                committed_defs = extract_program_defs(puzzle, best_prog)
                for tv in targets:
                    stk = [tv]
                    vis_t = set(seeds_set)
                    cone_e = 0
                    while stk:
                        u = stk.pop()
                        if u in vis_t or u not in committed_defs:
                            continue
                        vis_t.add(u)
                        cone_e += 1
                        _, oa, ob = committed_defs[u]
                        stk.append(oa)
                        stk.append(ob)
                    committed_cone_costs[tv] = cone_e
                for rv, (op, a, b) in committed_defs.items():
                    if apply_op(op, a, b, vl) == rv:
                        pathway_edges.add((op, a, b, rv))
                for rv, (_, ua, ub) in committed_defs.items():
                    val_users[ua].add(rv)
                    val_users[ub].add(rv)
                committed_hubs = {
                    u for u, us in val_users.items()
                    if len(us) >= 2 and 0 < u <= vl and u not in seeds_set
                }
                for op, a, b, rv in extract_all_program_recipes(puzzle, best_prog):
                    if apply_op(op, a, b, vl) == rv:
                        pathway_edges.add((op, a, b, rv))
                if committed_defs:
                    t_worst_list, f_keep = _score_saddle_worst_branches(
                        puzzle, best_prog, committed_defs, targets, seeds_set,
                        pathway_by_target=pathway_by_target,
                    )
                    last_t_worst = list(t_worst_list)

            t_worst_set = set(t_worst_list)
            seed_basis_src = (
                (anchor_pool | committed_hubs | discovered_hubs | f_keep)
                if f_keep
                else (anchor_pool | committed_hubs | discovered_hubs | set(committed_defs.keys()))
            )
            full_pool = sorted(seed_basis_src)
            cap_base = min(400, 272 + wave * 64) if (wave >= 1 and f_keep) else min(288, 224 + wave * 24)
            basis_0 = sorted(set(_select_diverse_basis(full_pool, puzzle.seeds, val_users=val_users, cap=cap_base)))
            if wave >= 1 and f_keep:
                # Guarantee all surviving `F_keep` trunks stay pinned in `basis_0` (`0` marginal cost on GPU!)
                fk_extras = sorted(v for v in f_keep if v not in set(basis_0) and 0 < v <= vl)
                if fk_extras:
                    basis_0 = sorted(set(basis_0 + fk_extras[: max(0, cap_base - len(basis_0))]))
            if wave >= 1 and committed_hubs:
                # Asymmetric Anti-Saddle Extremes Twin-GPU basis on GPU 1: escape `committed_hubs` local basin
                # via extremes (quotients/MSB hubs + GCD + non-committed discovered hubs + full_pool alt slices)
                escape_cands = (
                    list(seeds_set)
                    + [v for v in full_pool if 2 <= v <= 512][:48]
                    + gcd_hubs
                    + extreme_probe_vals
                    + sorted((discovered_hubs - committed_hubs), key=lambda x: (-x.bit_length(), x))[:96]
                    + sorted(f_keep)[:64]
                    + [v for idx_v, v in enumerate(full_pool) if (idx_v % 2) == 1]
                )
                basis_1 = sorted({v for v in escape_cands if 0 < v <= vl})[:cap_base]
            else:
                alt_cands = (
                    list(seeds_set)
                    + [v for v in full_pool if 2 <= v <= 512][:40]
                    + gcd_hubs
                    + extreme_probe_vals
                    + sorted((v for v in f_keep if v.bit_length() >= 16), key=lambda x: (-len(val_users.get(x, ())), -x.bit_length()))[:96]
                    + sorted(f_keep | committed_hubs | discovered_hubs)
                    + [v for idx_v, v in enumerate(full_pool) if (idx_v % 2) == 1]
                )
                basis_1 = sorted({v for v in alt_cands if 0 < v <= vl})[:cap_base]
            if len(basis_1) < 2:
                basis_1 = list(basis_0)
            basis_cost_map: dict[int, int] = {sv: 0 for sv in seeds_set}
            for _rv_s0 in s0_defs:
                basis_cost_map.setdefault(_rv_s0, max(1, min(6, _rv_s0.bit_length() // 8 + 1)))
            if committed_defs:
                _cdepth_memo: dict[int, int] = {sv: 0 for sv in seeds_set}
                for _bv in set(basis_0) | set(basis_1):
                    if _bv in _cdepth_memo or _bv not in committed_defs:
                        continue
                    _st_cd = [(_bv, 0)]
                    while _st_cd:
                        _nv, _ph = _st_cd.pop()
                        if _nv in _cdepth_memo or _nv not in committed_defs:
                            continue
                        if _ph == 0:
                            _st_cd.append((_nv, 1))
                            _, _ca, _cb = committed_defs[_nv]
                            _st_cd.append((_ca, 0))
                            _st_cd.append((_cb, 0))
                        else:
                            _, _ca, _cb = committed_defs[_nv]
                            _da = _cdepth_memo.get(_ca, 8)
                            _db = _cdepth_memo.get(_cb, 8)
                            _cdepth_memo[_nv] = min(12, 1 + _da + (0 if _cb == _ca else _db))
                    if _bv in _cdepth_memo:
                        basis_cost_map[_bv] = min(12, _cdepth_memo[_bv])
            for _bv in set(basis_0) | set(basis_1):
                if _bv not in basis_cost_map:
                    basis_cost_map[_bv] = max(2, min(10, _bv.bit_length() // 6))
            small_d = [b for b in sorted(set(basis_0) | set(basis_1)) if 2 <= b <= 128][:32]

            vl_bits = vl.bit_length()
            default_w0 = 32_000_000 if vl_bits < 36 else (48_000_000 if vl_bits < 50 else 64_000_000)
            eff_w0 = min(int(max_s2), int(wave0_cap)) if wave0_cap else min(int(max_s2), default_w0)
            eff_wmax = min(int(max_s2), int(wave_max_cap)) if wave_max_cap else min(int(max_s2), 160_000_000)
            if wave == 0:
                eff_s2 = eff_w0
            elif wave == 1 and best_prog is not None:
                w1_tgt = (
                    240_000_000 if (vl_bits >= 54 and eff_wmax >= 240_000_000)
                    else (192_000_000 if (vl_bits >= 48 and eff_wmax >= 192_000_000) else 160_000_000)
                )
                eff_s2 = min(eff_wmax, max(eff_w0, w1_tgt if vl_bits >= 48 else eff_w0))
            else:
                eff_s2 = eff_wmax
            base_y_w = 32_768 if vl_bits < 28 else (65_536 if vl_bits < 50 else 131_072)
            eff_y = min(393_216, int(base_y_w * (1.0 + 0.65 * min(wave, 2))))
            base_rad_w = 8 if vl_bits < 36 else 10
            eff_rad = min(20, base_rad_w + wave * 5)
            eff_hops = min(4, 2 + wave)
            q_nrad = min(14, 6 + wave * 4)

            queries: list[tuple[int, int, list[tuple[int, int, int, int]]]] = []
            seen_qt: set[int] = set()
            for tv in targets:
                seen_qt.add(tv)
                cone_c = committed_cone_costs.get(tv)
                c_cap = max(8, (40 if cone_c is None else cone_c + 4))
                if wave > 0 and cone_c is not None and cone_c <= 5:
                    # Pin ultra-cheap leaves cleanly while keeping multiplicative bridges active on non-worst targets
                    queries.append((tv, c_cap, [(tv, 0, 0, 0)]))
                elif wave > 0 and best_prog is not None and tv not in t_worst_set and ((wave & 1) == 1 or len(targets) > 16):
                    queries.append((tv, c_cap, _build_target_query_list(tv, basis_0, small_d, vl, neighbor_rad=0)))
                else:
                    rad_tv = min(18, q_nrad + (3 if (wave > 0 and tv in t_worst_set) else 0))
                    queries.append((tv, c_cap, _build_target_query_list(tv, basis_0, small_d, vl, neighbor_rad=rad_tv)))
            for hv in gcd_hubs[:12]:
                if hv not in seen_qt:
                    seen_qt.add(hv)
                    queries.append((hv, 12, _build_target_query_list(hv, basis_0, small_d, vl, neighbor_rad=8)))
            for dv in list(diff_link_map.keys())[: min(16, len(targets))]:
                if dv not in seen_qt:
                    seen_qt.add(dv)
                    queries.append((dv, 14, _build_target_query_list(dv, basis_0, small_d, vl, neighbor_rad=8)))
            for cv in cf_probe_vals[:24]:
                if cv not in seen_qt:
                    seen_qt.add(cv)
                    queries.append((cv, 12, _build_target_query_list(cv, basis_0, small_d, vl, neighbor_rad=6)))
            for ev in extreme_probe_vals[:16]:
                if ev not in seen_qt:
                    seen_qt.add(ev)
                    queries.append((ev, 12, _build_target_query_list(ev, basis_0, small_d, vl, neighbor_rad=6)))

            # Synchronize Host-RAM C99 Universal U discovery (Wave 0 cold start) OR concurrent
            # CPU SetWalk / Recombiner refinement while GPU Server processes run CUDA sweeps.
            sync_ex = None
            sync_fut = None
            sync_kind = ""
            do_host_sync = (seed_prog is None) if run_host_sync is None else bool(run_host_sync)
            rem_wall_w = eff_t_budget - (time.perf_counter() - t_start)
            try:
                from concurrent.futures import ThreadPoolExecutor as _SyncExec
            except Exception:
                _SyncExec = None  # type: ignore[assignment]
            _DE_cls = globals().get("DictEngine")
            _get_live_u_fn = globals().get("get_live_univ_ctx")
            _univ_ctx_live = None
            if wave == 0 and do_host_sync:
                if _DE_cls is None or _get_live_u_fn is None:
                    try:
                        import importlib
                        _fe_m = importlib.import_module("src.solvers.fast_engine")
                        _DE_cls = getattr(_fe_m, "DictEngine", _DE_cls)
                        _get_live_u_fn = getattr(_fe_m, "get_live_univ_ctx", _get_live_u_fn)
                    except Exception:
                        pass
                if callable(_get_live_u_fn):
                    _univ_ctx_live = _get_live_u_fn()

            if wave == 0 and do_host_sync and _DE_cls is not None and _SyncExec is not None:
                try:
                    def _run_host_cpu_dict_sync(tgt_vals: list[int], b0_snap: list[int]):
                        s_hubs: set[int] = set()
                        s_edges: set[tuple[str, int, int, int]] = set()
                        s_by_t: dict[int, list[tuple[int, list[tuple[str, int, int, int]]]]] = defaultdict(list)
                        try:
                            with _DE_cls(puzzle, ram_gb=16.0, max_nodes=2_000_000) as de:
                                for hv in de.discover_bidir_hubs(tgt_vals, K=12):
                                    if 16 <= hv <= vl and hv not in seeds_set:
                                        s_hubs.add(hv)
                                for mv in de.discover_shared_muls(tgt_vals, K=12):
                                    if 16 <= mv <= vl and mv not in seeds_set:
                                        s_hubs.add(mv)
                                for br in de.discover_steiner_bridges(tgt_vals, max_diff=65_536, K=20):
                                    for bk in ("q1", "q2", "d1", "d2", "r1", "r2"):
                                        bv = int(br.get(bk, 0))
                                        if 16 <= bv <= vl and bv not in seeds_set:
                                            s_hubs.add(bv)

                                sv_one = min(seeds_set) if seeds_set else None

                                def _unwind_val(root_v: int) -> Optional[list[tuple[str, int, int, int]]]:
                                    if root_v in seeds_set:
                                        return []
                                    if root_v <= 0 or root_v > vl:
                                        return None
                                    vis_d: set[int] = set(seeds_set)
                                    in_s: set[int] = set()
                                    stk_w: list[tuple[int, int]] = [(root_v, 0)]
                                    seq_w: list[tuple[str, int, int, int]] = []
                                    while stk_w:
                                        u, ph = stk_w.pop()
                                        if u in vis_d:
                                            continue
                                        if u == 1 and sv_one is not None:
                                            vis_d.add(1)
                                            seq_w.append(("/", sv_one, sv_one, 1))
                                            continue
                                        if ph == 0:
                                            if u in in_s or len(seq_w) > 128:
                                                return None
                                            du = de.get_dict_def(u)
                                            if du is None:
                                                return None
                                            opu, au, bu = du
                                            if apply_op(opu, au, bu, vl) != u:
                                                return None
                                            in_s.add(u)
                                            stk_w.append((u, 1))
                                            if bu not in vis_d:
                                                stk_w.append((bu, 0))
                                            if au not in vis_d:
                                                stk_w.append((au, 0))
                                        else:
                                            in_s.discard(u)
                                            du = de.get_dict_def(u)
                                            if du is None:
                                                return None
                                            opu, au, bu = du
                                            if au not in vis_d or bu not in vis_d:
                                                return None
                                            vis_d.add(u)
                                            seq_w.append((opu, au, bu, u))
                                    return seq_w

                                for tv_s in tgt_vals:
                                    direct_seq = _unwind_val(tv_s)
                                    if direct_seq:
                                        s_edges.update(direct_seq)
                                        s_by_t[tv_s].append((len(direct_seq), direct_seq))
                                    for op1, a1, b1, rv1 in de.find_active_1ops(tv_s, b0_snap[:240], max_hits=12):
                                        if rv1 != tv_s or rv1 in seeds_set or apply_op(op1, a1, b1, vl) != rv1:
                                            continue
                                        s_edges.add((op1, a1, b1, rv1))
                                        ch_a = _unwind_val(a1)
                                        ch_b = _unwind_val(b1)
                                        if ch_b:
                                            s_edges.update(ch_b)
                                        if ch_a:
                                            s_edges.update(ch_a)
                                        if ch_a is not None and ch_b is not None:
                                            comb_s = ch_a + [st for st in ch_b if st not in set(ch_a)] + [(op1, a1, b1, rv1)]
                                            s_by_t[tv_s].append((len(comb_s), comb_s))
                                    for db_hit in de.deep_bidir_probe(tv_s, b0_snap[:240], beam_w=48, max_depth=4, K=4, fast=True):
                                        lf_v = int(db_hit.get("leaf", 0))
                                        if 16 <= lf_v <= vl and lf_v not in seeds_set:
                                            s_hubs.add(lf_v)
                                            ch_lf = _unwind_val(lf_v)
                                            if ch_lf:
                                                s_edges.update(ch_lf)
                                        p2_info = db_hit.get("p2")
                                        if p2_info is not None:
                                            for p2v in p2_info[:3]:
                                                if 16 <= int(p2v) <= vl and int(p2v) not in seeds_set:
                                                    s_hubs.add(int(p2v))

                                for hv_s in list(s_hubs):
                                    ch_h = _unwind_val(hv_s)
                                    if ch_h:
                                        s_edges.update(ch_h)
                        except Exception as exc_hs:
                            diag_warn("gpu_native_host_dict", f"{puzzle.id} host_dict sync failed", exc_hs)
                        return s_hubs, s_edges, s_by_t

                    sync_ex = _SyncExec(max_workers=1)
                    sync_fut = sync_ex.submit(_run_host_cpu_dict_sync, list(targets), list(basis_0))
                    sync_kind = "host_dict"
                except Exception:
                    sync_ex = None
                    sync_fut = None
            elif (
                best_prog is not None
                and len(best_prog) >= 10
                and rem_wall_w > 1.2
                and sa_time > 0.0
                and _SyncExec is not None
            ):
                try:
                    def _run_cpu_polish_overlap(
                        prog_snap: list[Instruction],
                        alt_snaps: list[list[Instruction]],
                        edge_snap: list[tuple[str, int, int, int]],
                        cpu_bud: float,
                    ) -> list[list[Instruction]]:
                        out_ov: list[list[Instruction]] = []
                        t_ov0 = time.perf_counter()
                        cur_ov = prog_snap
                        try:
                            sw_ov = remove_dead_ops(
                                puzzle,
                                setwalk_optimize_program(
                                    puzzle,
                                    cur_ov,
                                    time_budget=min(1.5, cpu_bud * 0.48),
                                    enable_pass3=(len(cur_ov) <= 450),
                                    compile_trials=max(32, compile_trials // 2),
                                    n_threads=max(1, int(sa_threads)),
                                ),
                            )
                            if verify_program(puzzle, sw_ov).valid and len(sw_ov) < len(cur_ov):
                                out_ov.append(sw_ov)
                                cur_ov = sw_ov
                        except Exception:
                            pass
                        rem_ov = cpu_bud - (time.perf_counter() - t_ov0)
                        if len(alt_snaps) >= 2 and rem_ov >= 0.45:
                            try:
                                ov_rec = recombine_variants(
                                    puzzle,
                                    [cur_ov] + alt_snaps[:3],
                                    extra_recipes=edge_snap[:512] or None,
                                    cpsat_workers=max(1, min(16, int(cpsat_workers or sa_threads))),
                                    time_limit=min(1.5, rem_ov * 0.72),
                                    compile_trials=max(32, compile_trials // 2),
                                )
                                if ov_rec is not None and verify_program(puzzle, ov_rec).valid:
                                    ov_c = remove_dead_ops(puzzle, ov_rec)
                                    if verify_program(puzzle, ov_c).valid and len(ov_c) < len(cur_ov):
                                        out_ov.append(ov_c)
                                        cur_ov = ov_c
                            except Exception:
                                pass
                        rem_sa_ov = cpu_bud - (time.perf_counter() - t_ov0)
                        if rem_sa_ov >= 0.30 and len(cur_ov) >= 6:
                            try:
                                sa_ov = remove_dead_ops(
                                    puzzle,
                                    slack_anneal_program(
                                        puzzle,
                                        cur_ov,
                                        time_budget=min(1.1, rem_sa_ov),
                                        max_slack=8,
                                        seed=97 + wave * 31,
                                        n_threads=max(1, int(sa_threads)),
                                    ),
                                )
                                if verify_program(puzzle, sa_ov).valid and len(sa_ov) < len(cur_ov):
                                    out_ov.append(sa_ov)
                            except Exception:
                                pass
                        return out_ov

                    ov_bud = min(3.4, max(0.50, float(sa_time) * 1.25))
                    ov_pool = [list(best_prog)] + [list(vp) for vp in extra_valid_progs[:3]]
                    sync_ex = _SyncExec(max_workers=1)
                    sync_fut = sync_ex.submit(
                        _run_cpu_polish_overlap, list(best_prog), ov_pool, list(pathway_edges), ov_bud,
                    )
                    sync_kind = "cpu_polish"
                except Exception:
                    sync_ex = None
                    sync_fut = None

            topk_w: dict[int, list[tuple[int, list[tuple[str, int, int, int]]]]] = {}
            tpair_w: list[tuple[str, int, int, int]] = []
            hubs_w: list[int] = []
            wave_overlap_progs: list[list[Instruction]] = []
            prev_edge_count = len(pathway_edges)
            _t_gpup0 = time.perf_counter()
            try:
                use_multi_wave = (
                    bool(multi_gpu)
                    if multi_gpu is not None
                    else (
                        is_gpu_pair_idle()
                        if (_GPU_RPC_CLIENT is not None and not _GPU_SERVER_LOCAL and _GPU_RPC_CLIENT[4] is not None)
                        else (_GPU_MULTI_ACTIVE or is_gpu_pair_idle())
                    )
                )
                wave_base = (
                    basis_1
                    if (not use_multi_wave and (wave & 1) == 1 and len(basis_1) >= 2)
                    else basis_0
                )
                gpu_hits = _gpu_probe_queries(
                    wave_base, queries, vl,
                    max_s2=eff_s2, max_y=eff_y, max_base=cap_base, off_rad=eff_rad,
                    y_shard_offset=(0 if use_multi_wave else (wave & 1)),
                    multi_gpu=use_multi_wave, alt_base_vals=(basis_0 if wave_base is basis_1 else basis_1), residual_hops=eff_hops,
                    out_topk=topk_w, out_tpair_edges=tpair_w, out_hubs=hubs_w,
                    tpair_targets=targets, enable_stage2=True, require_nvrtc=require_nvrtc,
                    base_costs=basis_cost_map,
                    hback_cap=(24 if wave == 0 else None),
                )
            finally:
                if sync_ex is not None:
                    try:
                        if sync_fut is not None:
                            if sync_kind == "host_dict":
                                s_hubs_res, s_edges_res, s_by_t_res = sync_fut.result()
                                for hv_r in s_hubs_res:
                                    discovered_hubs.add(hv_r)
                                    anchor_pool.add(hv_r)
                                for ed_r in s_edges_res:
                                    if ed_r[3] not in seeds_set and apply_op(ed_r[0], ed_r[1], ed_r[2], vl) == ed_r[3]:
                                        pathway_edges.add(ed_r)
                                        if 16 <= ed_r[3] <= vl:
                                            anchor_pool.add(ed_r[3])
                                for tv_r, recs_r in s_by_t_res.items():
                                    if tv_r in t_set:
                                        for c_r, st_r in recs_r:
                                            pathway_by_target[tv_r].append((c_r, st_r))
                            elif sync_kind == "cpu_polish":
                                wave_overlap_progs.extend(sync_fut.result())
                    except Exception:
                        pass
                    finally:
                        sync_ex.shutdown(wait=True)

            for hv in hubs_w:
                if 16 <= hv <= vl and hv not in seeds_set:
                    discovered_hubs.add(hv)
                    anchor_pool.add(hv)
            for op, a, b, rv in tpair_w:
                if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
                    pathway_edges.add((op, a, b, rv))
                    if 16 <= rv <= vl:
                        discovered_hubs.add(rv)
            for dv_h, (cost_h, steps_h) in gpu_hits.items():
                valid_st = [st for st in steps_h if st[3] not in seeds_set and apply_op(st[0], st[1], st[2], vl) == st[3]]
                for st in valid_st:
                    pathway_edges.add(st)
                    if 16 <= st[3] <= vl:
                        anchor_pool.add(st[3])
                if dv_h in t_set and valid_st:
                    pathway_by_target[dv_h].append((len(valid_st), valid_st))
                if dv_h in diff_link_map and valid_st:
                    t_lo, t_hi = diff_link_map[dv_h]
                    e_plus = ("+", t_lo, dv_h, t_hi)
                    e_minus = ("-", t_hi, dv_h, t_lo)
                    if apply_op(*e_plus[:3], vl) == t_hi:
                        pathway_edges.add(e_plus)
                    if apply_op(*e_minus[:3], vl) == t_lo:
                        pathway_edges.add(e_minus)
            for tv_k, recs_k in topk_w.items():
                for _, steps_k in recs_k:
                    valid_st = [st for st in steps_k if st[3] not in seeds_set and apply_op(st[0], st[1], st[2], vl) == st[3]]
                    for st in valid_st:
                        pathway_edges.add(st)
                    if tv_k in t_set and valid_st:
                        pathway_by_target[tv_k].append((len(valid_st), valid_st))

            # Global shortest-path & Steiner Bellman-Ford relaxation across ALL discovered hyperedges
            def _solve_global_bellman_ford_pack():
                r_s, d_s, _ = _hypergraph_bellman_ford_defs(pathway_edges, seeds_set, targets, vl, mode="shortest")
                r_f, d_f = _reachable_defs_from_edges(pathway_edges)
                for rv_f, df_v in d_f.items():
                    if rv_f not in r_s:
                        r_s.add(rv_f)
                        d_s[rv_f] = df_v
                sup_w: dict[int, float] = defaultdict(float)
                max_backbone: set[int] = set()
                hi_thresh_idx = max(0, (len(targets) * 3) // 4)
                hi_tgts = set(targets[hi_thresh_idx:]) if targets else set()
                for tv_u in targets:
                    stk_u = [tv_u]
                    vis_u = set(seeds_set)
                    is_max_t = (tv_u in hi_tgts)
                    while stk_u:
                        uu = stk_u.pop()
                        if uu in vis_u or uu not in d_s:
                            continue
                        vis_u.add(uu)
                        sup_w[uu] += 1.0
                        if is_max_t:
                            max_backbone.add(uu)
                        _, ua, ub = d_s[uu]
                        stk_u.append(ua)
                        stk_u.append(ub)
                for tv_u, recs_u in pathway_by_target.items():
                    seen_rec_u: set[int] = set()
                    for _, st_u in recs_u[:6]:
                        for _, _, _, rvu in st_u:
                            if rvu not in seeds_set and rvu not in seen_rec_u:
                                seen_rec_u.add(rvu)
                                sup_w[rvu] += 0.35
                _, d_st, _ = _hypergraph_bellman_ford_defs(
                    pathway_edges, seeds_set, targets, vl, mode="steiner", share_weights=sup_w,
                )
                for rv_f, df_v in d_s.items():
                    if rv_f not in d_st:
                        d_st[rv_f] = df_v
                d_mx: dict[int, tuple[str, int, int]] = {}
                if max_backbone:
                    _, d_mx, _ = _hypergraph_bellman_ford_defs(
                        pathway_edges, seeds_set, targets, vl, mode="maxima",
                        share_weights=sup_w, maxima_bonus_vals=max_backbone,
                    )
                return r_s, d_s, d_st, d_mx

            reach_chk, _ = _reachable_defs_from_edges(pathway_edges)
            added_bridges = False
            if cf_bridges:
                for t_lo, t_hi, p_k, q_k, err_k, r_gt in cf_bridges:
                    if (p_k > 1 and p_k not in reach_chk) or (q_k > 1 and q_k not in reach_chk) or (err_k > 0 and err_k not in reach_chk):
                        continue
                    lhs = t_lo * p_k
                    if lhs <= 0 or lhs > vl:
                        continue
                    rhs = q_k * t_hi
                    if rhs <= 0 or rhs > vl:
                        continue
                    cf_st: list[tuple[str, int, int, int]] = []
                    ok_cf = True
                    if p_k > 1:
                        if apply_op("*", t_lo, p_k, vl) != lhs:
                            ok_cf = False
                        else:
                            cf_st.append(("*", t_lo, p_k, lhs))
                    if ok_cf and err_k > 0:
                        eop = "+" if r_gt else "-"
                        if apply_op(eop, lhs, err_k, vl) != rhs:
                            ok_cf = False
                        else:
                            cf_st.append((eop, lhs, err_k, rhs))
                    if ok_cf and q_k > 1:
                        if apply_op("/", rhs, q_k, vl) != t_hi:
                            ok_cf = False
                        else:
                            cf_st.append(("/", rhs, q_k, t_hi))
                    if ok_cf and cf_st:
                        for st in cf_st:
                            if st[3] not in seeds_set:
                                pathway_edges.add(st)
                                added_bridges = True
                        pathway_by_target[t_hi].append((len(cf_st) + 4, cf_st))
                if added_bridges and extreme_links:
                    reach_chk, _ = _reachable_defs_from_edges(pathway_edges)
            if extreme_links:
                for t_lo, t_hi, q_ex, r_ex, sub_mode in extreme_links:
                    if q_ex not in reach_chk or (r_ex > 0 and r_ex not in reach_chk):
                        continue
                    prod_ex = q_ex * t_lo
                    if prod_ex <= 0 or prod_ex > vl:
                        continue
                    ex_st: list[tuple[str, int, int, int]] = [("*", q_ex, t_lo, prod_ex)]
                    if r_ex > 0:
                        ex_op = "-" if sub_mode else "+"
                        if apply_op(ex_op, prod_ex, r_ex, vl) != t_hi:
                            continue
                        ex_st.append((ex_op, prod_ex, r_ex, t_hi))
                    elif prod_ex != t_hi:
                        continue
                    for st in ex_st:
                        if st[3] not in seeds_set:
                            pathway_edges.add(st)
                            added_bridges = True
                    pathway_by_target[t_hi].append((len(ex_st) + 4, ex_st))
            if added_bridges:
                reach_chk, _ = _reachable_defs_from_edges(pathway_edges)
            if any(t not in reach_chk for t in targets) and best_prog is None:
                _close_unreached_on_gpu(
                    targets, pathway_edges, discovered_hubs | committed_hubs,
                    allow_gpu_retry=(wave > 0 or eff_s2 >= eff_wmax),
                )
            reach_chk, defs_short, defs_steiner, defs_maxima = _solve_global_bellman_ford_pack()
            defs_reach = defs_steiner or defs_short

            # Assemble candidate complete end-to-end programs (Global Bellman-Ford, Steiner/Maxima, & ML-guided)
            variant_progs: list[list[Instruction]] = []
            if wave_overlap_progs:
                variant_progs.extend(wave_overlap_progs)
            if best_prog is not None:
                variant_progs.append(best_prog)
            if wave == 0 and extra_valid_progs:
                variant_progs.extend(extra_valid_progs)

            assembled_dags: list[dict[int, tuple[str, int, int]]] = []
            seen_dag_sigs: set[frozenset[tuple[int, str, int, int]]] = set()
            seen_compiled_sigs: set[frozenset[tuple[int, str, int, int]]] = set()

            def _record_assembled_dag(d_raw: dict[int, tuple[str, int, int]]) -> frozenset[tuple[int, str, int, int]]:
                sig_d = frozenset((k, op, a, b) for k, (op, a, b) in d_raw.items())
                if d_raw and sig_d not in seen_dag_sigs:
                    seen_dag_sigs.add(sig_d)
                    assembled_dags.append(d_raw)
                return sig_d

            t_post_gpu = time.perf_counter()
            w0_fast_seed = (wave == 0 and max_waves_lim >= 2 and best_prog is not None and bool(extra_recipes))
            min_cpu_slice = min(eff_t_budget * 0.45, (1.8 if w0_fast_seed else 2.6) if wave == 0 else (3.6 if wave == 1 else 3.0))
            rem_wave_s = max(0.0, (t_start + eff_t_budget * (1.20 if wave == 1 else 1.05)) - t_post_gpu)
            w_cpu_end = t_post_gpu + max(min_cpu_slice, min(5.0 if w0_fast_seed else 6.5, rem_wave_s * 0.65))

            # Launch GPU Bidirectional Live-Register Suffix & Cone Rebuilder early (overlapped
            # on Dual-T4 GPU while CPU compiles Bellman-Ford DAGs, so `w_cpu_end` never starves it).
            _t_suf0 = time.perf_counter()
            _suf_hits_n = 0
            _dt_suf_w = 0.0
            _suf_ex = None
            _suf_fut = None
            if wave >= 1 and best_prog is not None and committed_defs and len(targets) >= 3 and (_GPU_RPC_CLIENT is None or _GPU_SERVER_LOCAL or is_gpu_pair_idle()):
                try:
                    comb_suf_hubs = sorted(discovered_hubs | committed_hubs)[:64]
                    if _SyncExec is not None and _GPU_RPC_CLIENT is not None and not _GPU_SERVER_LOCAL:
                        _suf_ex = _SyncExec(max_workers=1)
                        _suf_fut = _suf_ex.submit(
                            gpu_rebuild_suffix_cones,
                            puzzle, best_prog,
                            max_targets=min(32, max(8, len(targets))),
                            extra_vals=comb_suf_hubs or None,
                        )
                    else:
                        suf_hits_imm, suf_edges_imm = gpu_rebuild_suffix_cones(
                            puzzle, best_prog,
                            max_targets=min(32, max(8, len(targets))),
                            extra_vals=comb_suf_hubs or None,
                        )
                        _suf_hits_n = len(suf_hits_imm or ())
                        _dt_suf_w = time.perf_counter() - _t_suf0
                except Exception as exc_suf:
                    diag_warn("gpu_suffix_cone", f"{puzzle.id} suffix rebuilder failed", exc_suf)
                    suf_hits_imm, suf_edges_imm = {}, []
            else:
                suf_hits_imm, suf_edges_imm = {}, []

            def _try_compile_defs(raw_defs: dict[int, tuple[str, int, int]], *, fast_screen: bool = False) -> None:
                pruned = _prune_defs(raw_defs, targets)
                if not all(t in pruned or t in seeds_set for t in targets):
                    return
                sig_p = _record_assembled_dag(pruned)
                if sig_p in seen_compiled_sigs:
                    return
                now_c = time.perf_counter()
                if variant_progs and fast_screen and now_c > w_cpu_end:
                    return
                seen_compiled_sigs.add(sig_p)
                try:
                    full_tr = max(64, (compile_trials * 3) // 4) if compile_trials >= 64 else max(24, compile_trials)
                    cur_min_w = min((len(p) for p in variant_progs), default=10**9)
                    rem_c_w = max(0.30, w_cpu_end - now_c)
                    if fast_screen and cur_min_w < 10**9:
                        sc_tr = min(24, max(8, compile_trials // 4))
                        cand_p = remove_dead_ops(puzzle, compile_dag(puzzle, pruned, n_trials=sc_tr, max_time_s=min(0.32, rem_c_w), n_threads=max(1, int(sa_threads))))
                        rem_hi_w = w_cpu_end - time.perf_counter()
                        if len(cand_p) <= cur_min_w + 12 and full_tr > sc_tr and rem_hi_w >= 0.35:
                            cand_hi = remove_dead_ops(puzzle, compile_dag(puzzle, pruned, n_trials=full_tr, max_time_s=min(1.5, rem_hi_w * 0.55), n_threads=max(1, int(sa_threads))))
                            if len(cand_hi) < len(cand_p) and verify_program(puzzle, cand_hi).valid:
                                cand_p = cand_hi
                    else:
                        c_cap_s = min(1.8 if variant_progs else 2.4, max(0.35, rem_c_w * 0.65))
                        cand_p = remove_dead_ops(puzzle, compile_dag(puzzle, pruned, n_trials=full_tr, max_time_s=c_cap_s, n_threads=max(1, int(sa_threads))))
                    if verify_program(puzzle, cand_p).valid:
                        variant_progs.append(cand_p)
                except Exception as exc_tc:
                    diag_warn("gpu_native_compile", f"{puzzle.id} wave={wave} compile_dag failed", exc_tc)

            if all(t in reach_chk for t in targets):
                _try_compile_defs(defs_steiner)
                if defs_short and defs_short != defs_steiner:
                    _try_compile_defs(defs_short, fast_screen=True)
                if defs_maxima and defs_maxima != defs_steiner and defs_maxima != defs_short:
                    _try_compile_defs(defs_maxima, fast_screen=True)

            # Collect overlapped suffix-cone discoveries and apply acyclic patches + edge injections
            if _suf_fut is not None:
                try:
                    suf_hits_imm, suf_edges_imm = _suf_fut.result()
                    _suf_hits_n = len(suf_hits_imm or ())
                except Exception as exc_suf:
                    diag_warn("gpu_suffix_cone", f"{puzzle.id} suffix async rebuilder failed", exc_suf)
                    suf_hits_imm, suf_edges_imm = {}, []
                finally:
                    if _suf_ex is not None:
                        _suf_ex.shutdown(wait=True)
                _dt_suf_w = time.perf_counter() - _t_suf0
            if suf_edges_imm:
                for ed_s in suf_edges_imm:
                    if ed_s[3] not in seeds_set and apply_op(ed_s[0], ed_s[1], ed_s[2], vl) == ed_s[3]:
                        pathway_edges.add(ed_s)
            if suf_hits_imm and committed_defs and len(committed_defs) > 4:
                for tv_s, (_, st_s) in sorted(suf_hits_imm.items(), key=lambda kv: (len(kv[1][1]) - committed_cone_costs.get(kv[0], 0), kv[0])):
                    if not st_s:
                        continue
                    valid_st = [
                        st for st in st_s
                        if st[3] not in seeds_set and apply_op(st[0], st[1], st[2], vl) == st[3]
                    ]
                    if len(valid_st) == len(st_s):
                        pathway_by_target[tv_s].append((max(1, len(st_s)), st_s))
                greedy_suf = dict(committed_defs)
                any_suf_ok = False
                for tv_s, (_, st_s) in sorted(suf_hits_imm.items(), key=lambda kv: (len(kv[1][1]) - committed_cone_costs.get(kv[0], 0), kv[0])):
                    if not st_s:
                        continue
                    cand_s = dict(greedy_suf)
                    ok_s = True
                    for sop, sa, sb, srv in st_s:
                        if apply_op(sop, sa, sb, vl) != srv:
                            ok_s = False
                            break
                        if srv not in seeds_set:
                            cand_s[srv] = (sop, sa, sb)
                    if not ok_s:
                        continue
                    pr_s = _prune_defs(cand_s, targets)
                    if (
                        all(t in pr_s or t in seeds_set for t in targets)
                        and _is_defs_acyclic(pr_s, list(pr_s.keys()))
                        and len(pr_s) <= len(greedy_suf) + 4
                    ):
                        greedy_suf = pr_s
                        any_suf_ok = True
                if any_suf_ok and greedy_suf != committed_defs:
                    _try_compile_defs(greedy_suf, fast_screen=True)

            # ML-ranked shared assembly across `pathway_by_target` using calibrated `score_recipe_delta_batch`
            if all(t in reach_chk for t in targets):
                de_shim = _PathwayDE(pathway_by_target)
                hub_freq: dict[int, int] = defaultdict(int)
                for tv_h, recs_h in pathway_by_target.items():
                    seen_n_tv: set[int] = set()
                    for _, st_h in recs_h[:12]:
                        for _, _, _, rv_h in st_h:
                            if rv_h not in seeds_set and rv_h != tv_h and rv_h not in seen_n_tv:
                                seen_n_tv.add(rv_h)
                                hub_freq[rv_h] += 1
                shared_hub_nodes = {hv_n for hv_n, hcnt in hub_freq.items() if hcnt >= 2}
                shared_t_score: dict[int, int] = {}
                for tv_h in targets:
                    best_sh_t = 0
                    for _, st_h in (pathway_by_target.get(tv_h) or ())[:8]:
                        sc_h = sum(hub_freq.get(st[3], 0) for st in st_h if st[3] in shared_hub_nodes)
                        if sc_h > best_sh_t:
                            best_sh_t = sc_h
                    shared_t_score[tv_h] = best_sh_t

                def _ground_cand(
                    base_d: dict[int, tuple[str, int, int]],
                    cand_sub: dict[int, tuple[str, int, int]],
                ) -> Optional[dict[int, tuple[str, int, int]]]:
                    """Resolve any anchor-hub leaves in `cand_sub` from `defs_reach` and guarantee acyclicity."""
                    ext = dict(cand_sub)
                    stk_g = [x for _, a, b in ext.values() for x in (a, b)]
                    vis_g: set[int] = set(seeds_set) | set(base_d.keys())
                    while stk_g:
                        u_g = stk_g.pop()
                        if u_g in vis_g or u_g in ext:
                            continue
                        if u_g not in defs_reach:
                            return None
                        vis_g.add(u_g)
                        op_g, ga, gb = defs_reach[u_g]
                        ext[u_g] = (op_g, ga, gb)
                        stk_g.append(ga)
                        stk_g.append(gb)
                        if len(ext) > 256:
                            return None
                    merged_g = dict(base_d)
                    merged_g.update(ext)
                    if not all(
                        (va in seeds_set or va in merged_g) and (vb in seeds_set or vb in merged_g)
                        for _, va, vb in ext.values()
                    ):
                        return None
                    pr_g = _prune_defs(merged_g, list(targets))
                    if not _is_defs_acyclic(pr_g, list(pr_g.keys())):
                        return None
                    return ext

                def _assemble_ml_defs(
                    init_defs: dict[int, tuple[str, int, int]],
                    order_mode: str = "rarest",
                ) -> dict[int, tuple[str, int, int]]:
                    cur_defs = dict(init_defs)
                    rem_t_set = set(targets)
                    lookahead_budget = min(20, max(8, len(targets) // 2))
                    if order_mode == "hardest_v":
                        t_order = sorted(
                            targets,
                            key=lambda x: (
                                -min((c for c, _ in pathway_by_target.get(x, ())), default=32),
                                -x.bit_length(),
                                len(pathway_by_target.get(x, ())),
                            ),
                        )
                    elif order_mode == "hub_first":
                        t_order = sorted(
                            targets,
                            key=lambda x: (
                                -shared_t_score.get(x, 0),
                                min((c for c, _ in pathway_by_target.get(x, ())), default=32),
                                -x.bit_length(),
                            ),
                        )
                    else:
                        t_order = sorted(
                            targets,
                            key=lambda x: (
                                len(pathway_by_target.get(x, ())) if pathway_by_target.get(x) else 9999,
                                -x.bit_length(),
                            ),
                        )
                    for tv in t_order:
                        cands_tv = pathway_by_target.get(tv)
                        if not cands_tv:
                            if tv not in cur_defs and tv in defs_reach:
                                fb_ext = _ground_cand(cur_defs, _prune_defs(defs_reach, [tv]))
                                if fb_ext:
                                    cur_defs.update(fb_ext)
                            rem_t_set.discard(tv)
                            continue
                        cands_sorted = sorted(cands_tv, key=lambda it: it[0])[:18]
                        ml_items: list[tuple[int, dict[int, tuple[str, int, int]]]] = []
                        cand_dicts: list[dict[int, tuple[str, int, int]]] = []
                        for _, st_list in cands_sorted:
                            nd_c = {st[3]: (st[0], st[1], st[2]) for st in st_list if st[3] not in seeds_set}
                            if tv in nd_c:
                                g_ext = _ground_cand(cur_defs, nd_c)
                                if g_ext and tv in g_ext:
                                    ml_items.append((tv, g_ext))
                                    cand_dicts.append(g_ext)
                        if not ml_items:
                            if tv not in cur_defs and tv in defs_reach:
                                fb_ext = _ground_cand(cur_defs, _prune_defs(defs_reach, [tv]))
                                if fb_ext:
                                    cur_defs.update(fb_ext)
                            rem_t_set.discard(tv)
                            continue
                        marg_list = [
                            sum(1 for rv_c in cand_dicts[idx_m] if rv_c not in cur_defs)
                            for idx_m in range(len(cand_dicts))
                        ]
                        min_marg = min(marg_list)
                        sh_hits_list = [
                            sum(
                                1 for rv_c in cand_dicts[idx_m]
                                if rv_c not in cur_defs and rv_c in shared_hub_nodes
                            )
                            for idx_m in range(len(cand_dicts))
                        ]
                        try:
                            ml_futs, ml_tots = score_recipe_delta_batch(
                                ml_items, max(1, min_marg), cur_defs, seeds_set,
                                sorted(rem_t_set), puzzle_aff=puzzle_aff,
                            )
                        except Exception:
                            ml_futs = [0.0] * len(ml_items)
                            ml_tots = [0.0] * len(ml_items)
                        scored_idx = sorted(
                            range(len(ml_items)),
                            key=lambda idx_m: (
                                calibrate_recipe_score(
                                    marg_list[idx_m],
                                    ml_futs[idx_m],
                                    ml_tots[idx_m],
                                    0.0,
                                    len_rem=len(rem_t_set),
                                    shared_hub_hits=sh_hits_list[idx_m],
                                    puzzle_aff=puzzle_aff,
                                ),
                                len(cand_dicts[idx_m]),
                            ),
                        )
                        rem_after = sorted(x for x in rem_t_set if x != tv)
                        if lookahead_budget > 0 and len(scored_idx) >= 2 and rem_after and (time.perf_counter() - t_start) < eff_t_budget:
                            best_look: list[tuple[float, int]] = []
                            n_probe_l = 3 if (len(scored_idx) >= 3 and lookahead_budget >= 6) else 2
                            for idx_l in scored_idx[:n_probe_l]:
                                m_cand = dict(cur_defs)
                                m_cand.update(cand_dicts[idx_l])
                                lookahead_budget -= 1
                                try:
                                    v_est = predict_remaining_steps(m_cand, rem_after, seeds_set, de_shim, puzzle_aff=puzzle_aff)
                                except Exception:
                                    v_est = float(len(rem_after))
                                comb_obj = calibrate_recipe_score(
                                    marg_list[idx_l],
                                    ml_futs[idx_l],
                                    ml_tots[idx_l],
                                    v_est,
                                    len_rem=len(rem_after),
                                    shared_hub_hits=sh_hits_list[idx_l],
                                    puzzle_aff=puzzle_aff,
                                )
                                best_look.append((comb_obj, idx_l))
                            if best_look:
                                best_look.sort(key=lambda it: it[0])
                                top_ids = [it[1] for it in best_look]
                                scored_idx = top_ids + [i_r for i_r in scored_idx if i_r not in top_ids]
                        for idx_pick in scored_idx:
                            cand_d = cand_dicts[idx_pick]
                            merged_test = dict(cur_defs)
                            merged_test.update(cand_d)
                            pruned_t = _prune_defs(merged_test, list(targets))
                            if _is_defs_acyclic(pruned_t, list(pruned_t.keys())):
                                cur_defs.update(cand_d)
                                break
                        if tv not in cur_defs and tv in defs_reach:
                            fb_ext = _ground_cand(cur_defs, _prune_defs(defs_reach, [tv]))
                            if fb_ext:
                                cur_defs.update(fb_ext)
                        rem_t_set.discard(tv)
                    return _prune_defs(cur_defs, targets)

                base_seed_d = dict(committed_defs) if committed_defs else {}
                ml_defs = _assemble_ml_defs(base_seed_d, "rarest")
                _try_compile_defs(ml_defs)
                if time.perf_counter() < w_cpu_end:
                    ml_defs_hard = _assemble_ml_defs(base_seed_d, "hardest_v")
                    if ml_defs_hard != ml_defs:
                        _try_compile_defs(ml_defs_hard, fast_screen=True)
                if shared_hub_nodes and time.perf_counter() < w_cpu_end:
                    ml_defs_hub = _assemble_ml_defs(base_seed_d, "hub_first")
                    if ml_defs_hub != ml_defs:
                        _try_compile_defs(ml_defs_hub, fast_screen=True)
                if committed_defs and time.perf_counter() < w_cpu_end:
                    # Also build fresh un-anchored Steiner assemblies (`{}`) and `F_keep`-seeded DAGs
                    fresh_defs = _assemble_ml_defs({}, "rarest")
                    _try_compile_defs(fresh_defs, fast_screen=True)
                    if shared_hub_nodes and time.perf_counter() < w_cpu_end:
                        fresh_hub = _assemble_ml_defs({}, "hub_first")
                        if fresh_hub != fresh_defs:
                            _try_compile_defs(fresh_hub, fast_screen=True)
                    if f_keep and time.perf_counter() < w_cpu_end:
                        fkeep_seed = {rv: d_val for rv, d_val in committed_defs.items() if rv in f_keep}
                        fkeep_defs = _assemble_ml_defs(fkeep_seed, "hardest_v")
                        _try_compile_defs(fkeep_defs, fast_screen=True)

                # Localized single-cone / top-hub batch substitution over committed_defs
                if best_prog is not None and committed_defs and time.perf_counter() < w_cpu_end:
                    min_defs = dict(committed_defs)
                    for _, st_list in sorted(
                        ((c, sl) for tv_k, recs_k in pathway_by_target.items() for c, sl in recs_k[:4]),
                        key=lambda it: it[0],
                    )[:24]:
                        loc_d = dict(min_defs)
                        for op, a, b, rv in st_list:
                            if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
                                loc_d[rv] = (op, a, b)
                        pruned_l = _prune_defs(loc_d, targets)
                        if _is_defs_acyclic(pruned_l, list(pruned_l.keys())):
                            min_defs = loc_d
                    _try_compile_defs(min_defs, fast_screen=True)

            # Global CP-SAT / E-graph discrete path recombination + SetWalk / Slack-Anneal verification
            if variant_progs:
                ov_sw_sigs = {
                    tuple((ins.op, ins.src1, ins.src2, ins.dst) for ins in p_ov)
                    for p_ov in wave_overlap_progs
                }
                eff_cpsat_w = max(1, int(cpsat_workers)) if cpsat_workers is not None else min(16, max(1, os.cpu_count() or 2))
                rem_w_post = w_cpu_end - time.perf_counter()
                if rem_w_post >= 0.35 or wave >= 1 or (max_waves_lim == 1):
                    try:
                        rec_bud_w = max(0.45, min(max(1.0, float(sa_time) * 1.5), rem_w_post if rem_w_post >= 0.45 else 0.7))
                        if w0_fast_seed:
                            rec_bud_w = min(rec_bud_w, 0.85)
                        rec_p = recombine_variants(
                            puzzle,
                            variant_progs,
                            extra_defs=assembled_dags[:6] or None,
                            extra_recipes=list(pathway_edges),
                            cpsat_workers=eff_cpsat_w,
                            time_limit=rec_bud_w,
                            compile_trials=min(48 if (wave == 0 and max_waves_lim >= 2) else compile_trials, compile_trials),
                        )
                        if rec_p is not None and verify_program(puzzle, rec_p).valid:
                            variant_progs.append(remove_dead_ops(puzzle, rec_p))
                    except Exception as exc_rec:
                        diag_warn("gpu_native_recombine", f"{puzzle.id} recombine failed", exc_rec)

                # Refine current wave's shortest verified candidates discretely (skip duplicate SetWalk if overlap or unchanged Wave-0 seed)
                variant_progs.sort(key=len)
                top_c = remove_dead_ops(puzzle, variant_progs[0])
                top_sig = tuple((ins.op, ins.src1, ins.src2, ins.dst) for ins in top_c)
                best_sig = tuple((ins.op, ins.src1, ins.src2, ins.dst) for ins in best_prog) if best_prog is not None else None
                unchanged_w0_seed = (wave == 0 and max_waves_lim >= 2 and best_sig is not None and top_sig == best_sig)
                rem_w_sw = w_cpu_end - time.perf_counter()
                if (not unchanged_w0_seed) and top_sig not in ov_sw_sigs and (rem_w_sw >= 0.25 or wave >= 1 or max_waves_lim == 1):
                    try:
                        sw_bud_w = max(0.25, min(max(0.25, float(sa_time) * 0.6), rem_w_sw if rem_w_sw >= 0.25 else 0.4))
                        sw_p = remove_dead_ops(
                            puzzle,
                            setwalk_optimize_program(
                                puzzle,
                                top_c,
                                time_budget=sw_bud_w,
                                enable_pass3=(len(top_c) <= 450),
                                compile_trials=(24 if (wave == 0 and max_waves_lim >= 2) else compile_trials),
                                n_threads=max(1, int(sa_threads)),
                            ),
                        )
                        if verify_program(puzzle, sw_p).valid:
                            variant_progs.append(sw_p)
                            top_c = min([top_c, sw_p], key=len)
                    except Exception as exc_gsw:
                        diag_warn("gpu_native_setwalk", f"{puzzle.id} wave={wave} setwalk failed", exc_gsw)
                if sa_time > 0.0 and (not unchanged_w0_seed) and (wave >= 1 or max_waves_lim == 1 or time.perf_counter() < w_cpu_end):
                    try:
                        sa_p = remove_dead_ops(
                            puzzle,
                            slack_anneal_program(
                                puzzle,
                                top_c,
                                time_budget=max(0.2, float(sa_time) * 0.4),
                                seed=42 + wave * 17,
                                n_threads=max(1, int(sa_threads)),
                            ),
                        )
                        if verify_program(puzzle, sa_p).valid:
                            variant_progs.append(sa_p)
                    except Exception as exc_gsa:
                        diag_warn("gpu_native_sa", f"{puzzle.id} wave={wave} slack_anneal failed", exc_gsa)

            # Discrete Confirmation & Superseded-Direction Pruning
            valid_cands = [remove_dead_ops(puzzle, cp_i) for cp_i in variant_progs]
            valid_cands = [cp_i for cp_i in valid_cands if verify_program(puzzle, cp_i).valid]
            wave_best = min(valid_cands, key=len) if valid_cands else None
            _wave_committed = False
            if wave_best is not None and len(wave_best) < best_len:
                _wave_committed = True
                if best_prog is not None and wave >= 1:
                    saddle_commits += 1
                best_prog = wave_best
                best_len = len(wave_best)
                no_improve = 0
                # Discard superseded dominated pathways ONLY AFTER confirming a discrete optimal step,
                # while preserving shared-hub, marginal-cheap, and direct seed-rooted recipes.
                new_defs = extract_program_defs(puzzle, best_prog)
                new_users: dict[int, int] = defaultdict(int)
                for _, (_, ua, ub) in new_defs.items():
                    new_users[ua] += 1
                    new_users[ub] += 1
                comm_keep = {u for u, cnt in new_users.items() if cnt >= 2 and u not in seeds_set} | set(new_defs.keys())
                rec_hub_cnt: dict[int, int] = defaultdict(int)
                for tv_r, rlist_r in pathway_by_target.items():
                    seen_r_n: set[int] = set()
                    for _, st_r in rlist_r[:10]:
                        for _, _, _, rv_r in st_r:
                            if rv_r not in seeds_set and rv_r != tv_r and rv_r not in seen_r_n:
                                seen_r_n.add(rv_r)
                                rec_hub_cnt[rv_r] += 1
                keep_shared = comm_keep | {u for u, cnt in rec_hub_cnt.items() if cnt >= 2}

                for tv_k in list(pathway_by_target.keys()):
                    recs_k = pathway_by_target[tv_k]
                    if not recs_k:
                        continue
                    best_c_tv = min(r[0] for r in recs_k)
                    def _ret_key(item: tuple[int, list[tuple[str, int, int, int]]]) -> tuple[int, int, int]:
                        raw_c, st_l = item
                        marg_c = sum(1 for st in st_l if st[3] not in seeds_set and st[3] not in keep_shared)
                        sh_ov = sum(1 for st in st_l if st[3] in keep_shared and st[3] != tv_k)
                        return (marg_c, raw_c, -sh_ov)

                    ranked_k = sorted(recs_k, key=_ret_key)
                    kept_tv = [r for r in ranked_k if r[0] <= best_c_tv + 8][:18]
                    seen_sigs_k = {tuple(r[1]) for r in kept_tv}
                    for r_s in sorted(recs_k, key=lambda it: it[0]):
                        if len(kept_tv) >= 24:
                            break
                        sig_s = tuple(r_s[1])
                        if r_s[0] <= best_c_tv + 8 and sig_s not in seen_sigs_k:
                            seen_sigs_k.add(sig_s)
                            kept_tv.append(r_s)
                    # Preserve direct seed-rooted paths so 1-hop hub suffixes never evict optimal seed trees
                    for r_d in sorted(recs_k, key=lambda it: it[0]):
                        if len(kept_tv) >= 28:
                            break
                        sig_d = tuple(r_d[1])
                        if sig_d not in seen_sigs_k and r_d[1] and r_d[1][0][1] in seeds_set and r_d[1][0][2] in seeds_set:
                            seen_sigs_k.add(sig_d)
                            kept_tv.append(r_d)
                    pathway_by_target[tv_k] = kept_tv
                kept_edges: set[tuple[str, int, int, int]] = set()
                for defs_keep in (new_defs, defs_short, defs_steiner, defs_maxima):
                    if defs_keep:
                        for rv, (op, a, b) in defs_keep.items():
                            if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
                                kept_edges.add((op, a, b, rv))
                for recs_k in pathway_by_target.values():
                    for _, st_l in recs_k:
                        kept_edges.update(st_l)
                for op, a, b, rv in tpair_w:
                    if apply_op(op, a, b, vl) == rv:
                        kept_edges.add((op, a, b, rv))
                pathway_edges = kept_edges
            else:
                no_improve += 1
                _early_stop_w2 = (wave >= 2 and len(pathway_edges) == prev_edge_count and no_improve >= 2)
                _early_stop_w0_low_roi = (
                    wave == 0
                    and vl >= (1 << 48)
                    and seed_prog is not None
                    and best_prog is not None
                    and len(best_prog) <= max(20, len(targets) * 14)
                    and no_improve >= 1
                    and len(tpair_w) < 3500
                    and _suf_hits_n == 0
                )
                if _early_stop_w2 or _early_stop_w0_low_roi:
                    _emit_gpu_event(
                        "wave_summary", 0,
                        puzzle_id=puzzle.id, wave=int(wave), eff_s2=int(eff_s2), eff_y=int(eff_y),
                        n_queries=len(queries), dt_gpu_s=round(t_post_gpu - _t_gpup0, 3),
                        dt_cpu_s=round(time.perf_counter() - t_post_gpu, 3),
                        dt_suf_s=round(_dt_suf_w, 3), suf_hits=_suf_hits_n,
                        edges_after=len(pathway_edges), best_len=int(best_len), committed=False, early_stop=True,
                    )
                    wave += 1
                    break
            _emit_gpu_event(
                "wave_summary", 0,
                puzzle_id=puzzle.id, wave=int(wave), eff_s2=int(eff_s2), eff_y=int(eff_y),
                n_queries=len(queries), dt_gpu_s=round(t_post_gpu - _t_gpup0, 3),
                dt_cpu_s=round(time.perf_counter() - t_post_gpu, 3),
                dt_suf_s=round(_dt_suf_w, 3), suf_hits=_suf_hits_n,
                edges_after=len(pathway_edges), best_len=int(best_len), committed=_wave_committed, early_stop=False,
            )
            wave += 1
    finally:
        set_gpu_multi_active(prev_multi)
        record_stage_time("gpu_native_solve", time.perf_counter() - t_start)
        if out_diag is not None:
            out_diag["pathway_edges"] = sorted(pathway_edges)
            out_diag["discovered_hubs"] = sorted(discovered_hubs | committed_hubs)
            out_diag["waves_run"] = int(wave)
            out_diag["waves_gt0"] = int(waves_gt0)
            out_diag["saddle_commits"] = int(saddle_commits)
            out_diag["worst_targets"] = list(last_t_worst)

    return best_prog if best_prog is not None else []


# ---------------------------------------------------------------------------
# Dedicated Persistent Dual-T4 GPU Server Pool (Fork-Safe Multi-Core Client)
# ---------------------------------------------------------------------------

def detect_cuda_devices_safely() -> int:
    """
    Detect visible NVIDIA GPUs WITHOUT importing/initializing CuPy in the caller
    (prevents corrupting CUDA driver state before Linux `fork()`).
    """
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=index", "--format=csv,noheader"],
                text=True, stderr=subprocess.DEVNULL, timeout=2.0,
            )
            lines = [ln.strip() for ln in out.splitlines() if ln.strip().isdigit()]
            if lines:
                return len(lines)
        except Exception:
            pass
    try:
        r = subprocess.run(
            [sys.executable, "-c", "import cupy as cp; print(int(cp.cuda.runtime.getDeviceCount()))"],
            capture_output=True, text=True, timeout=8.0,
        )
        if r.returncode == 0:
            for tok in reversed(r.stdout.strip().split()):
                if tok.isdigit():
                    return int(tok)
    except Exception:
        pass
    return 0


def _detect_cupy_gpu_count(cp=None) -> int:
    """Return active CUDA device count when CuPy has already been imported by the caller."""
    try:
        if cp is None:
            return detect_cuda_devices_safely()
        return max(0, int(cp.cuda.runtime.getDeviceCount()))
    except Exception:
        return detect_cuda_devices_safely()


_GPU_RPC_RR_LOCK = threading.Lock()
_GPU_RPC_RR_TICK = 0


def _pick_gpu_rpc_queue(
    target_gpu: Optional[int] = None,
    *,
    prefer_free_vram: bool = False,
) -> tuple[object, int, object]:
    """Select target GPU RPC queue (`len(req_qs) == 1` preserves single-queue test mocks)."""
    global _GPU_RPC_RR_TICK
    slot_id, req_qs, _, n_gpus, busy_arr = _GPU_RPC_CLIENT
    rr_base = 0
    if not prefer_free_vram:
        with _GPU_RPC_RR_LOCK:
            rr_base = _GPU_RPC_RR_TICK
            _GPU_RPC_RR_TICK = (_GPU_RPC_RR_TICK + 1) % max(1, len(req_qs))
    if len(req_qs) == 1:
        gi = 0
    elif target_gpu is not None:
        gi = int(target_gpu) % len(req_qs)
    elif busy_arr is not None:
        try:
            with busy_arr.get_lock():
                free_tiers = None
                if len(req_qs) >= 2 and _GPU_FREE_MB_ARR is not None:
                    try:
                        vals_f = [int(_GPU_FREE_MB_ARR[d]) for d in range(len(req_qs))]
                        if any(v > 0 for v in vals_f):
                            free_tiers = vals_f
                    except Exception:
                        free_tiers = None
                if prefer_free_vram and len(req_qs) >= 2:
                    if free_tiers is not None:
                        gi = min(
                            range(len(req_qs)),
                            key=lambda d: (
                                int(busy_arr[d]),
                                -(free_tiers[d] // 512),
                                1 if d == len(req_qs) - 1 else 0,
                                (d - slot_id) % len(req_qs),
                            ),
                        )
                    else:
                        gi = min(
                            range(len(req_qs)),
                            key=lambda d: (int(busy_arr[d]), 1 if d == len(req_qs) - 1 else 0, (d - slot_id) % len(req_qs)),
                        )
                else:
                    if free_tiers is not None:
                        gi = min(
                            range(len(req_qs)),
                            key=lambda d: (
                                int(busy_arr[d]),
                                1 if free_tiers[d] < 9_500 else 0,
                                (d - slot_id - rr_base) % len(req_qs),
                            ),
                        )
                    else:
                        gi = min(range(len(req_qs)), key=lambda d: (int(busy_arr[d]), (d - slot_id - rr_base) % len(req_qs)))
        except Exception:
            gi = (slot_id + rr_base) % len(req_qs)
    else:
        gi = (slot_id + rr_base) % len(req_qs)
    if busy_arr is not None:
        try:
            with busy_arr.get_lock():
                busy_arr[gi] = int(busy_arr[gi]) + 1
        except Exception:
            pass
    return req_qs[gi], gi, busy_arr


def _rpc_q_get(q_obj, timeout_s: float = 300.0):
    """Fetch one item from an RPC reply queue with deadlock timeout while staying mock-compatible."""
    try:
        return q_obj.get(timeout=timeout_s)
    except TypeError:
        return q_obj.get()


def _gpu_rpc_call(
    fn_name: str,
    payload: dict,
    *,
    sub_slot: int = 0,
    raise_on_error: bool = False,
    target_gpu: Optional[int] = None,
    prefer_free_vram: bool = False,
) -> tuple[object, dict[int, dict[str, float]]]:
    if _GPU_RPC_CLIENT is None:
        return None, {}
    slot_id, _, reply_qs, _, _ = _GPU_RPC_CLIENT
    q_idx = min(max(0, int(sub_slot)), len(reply_qs) - 1)
    q_dest, gi_picked, busy_ref = _pick_gpu_rpc_queue(target_gpu, prefer_free_vram=prefer_free_vram)
    try:
        q_dest.put((int(slot_id), q_idx, fn_name, payload))
    except Exception:
        if busy_ref is not None:
            try:
                with busy_ref.get_lock():
                    busy_ref[gi_picked] = max(0, int(busy_ref[gi_picked]) - 1)
            except Exception:
                pass
        raise
    try:
        out_val, st_map = _rpc_q_get(reply_qs[q_idx], timeout_s=300.0)
    except Exception as exc_get:
        if raise_on_error:
            raise RuntimeError(f"{fn_name} GPU RPC timed out/failed: {exc_get!r}") from exc_get
        diag_warn("gpu_rpc_client", f"{fn_name} GPU RPC get failed", exc_get)
        return None, {}
    if isinstance(out_val, tuple) and len(out_val) == 2 and out_val[0] == "__RPC_ERROR__":
        if raise_on_error:
            raise RuntimeError(str(out_val[1]))
        diag_warn("gpu_rpc_client", f"{fn_name} RPC failed: {out_val[1]}")
        return None, st_map
    return out_val, st_map


def _gpu_rpc_probe_queries(
    base_vals: list[int],
    target_queries: list[tuple[int, int, list[tuple[int, int, int, int]]]],
    vl: int,
    *,
    max_s2: int = 180_000_000,
    max_y: int = 262_144,
    max_base: int = 200,
    off_rad: int = 10,
    dev_override: Optional[int] = None,
    y_shard_offset: int = 0,
    multi_gpu: Optional[bool] = None,
    out_topk: Optional[dict[int, list[tuple[int, list[tuple[str, int, int, int]]]]]] = None,
    out_tpair_edges: Optional[list[tuple[str, int, int, int]]] = None,
    out_hubs: Optional[list[int]] = None,
    tpair_targets: Optional[list[int]] = None,
    enable_stage2: bool = True,
    alt_base_vals: Optional[list[int]] = None,
    residual_hops: int = 3,
    require_nvrtc: bool = False,
    base_costs: Optional[dict[int, int]] = None,
    round2_expand_fn=None,
    round2_spec: Optional[dict] = None,
    hback_cap: Optional[int] = None,
) -> dict[int, tuple[int, list[tuple[str, int, int, int]]]]:
    if _GPU_RPC_CLIENT is None:
        return {}
    slot_id, _, reply_qs, n_gpus, _ = _GPU_RPC_CLIENT
    use_multi = (_GPU_MULTI_ACTIVE if multi_gpu is None else bool(multi_gpu)) and dev_override is None and n_gpus >= 2 and len(reply_qs) >= 2 and (len(target_queries) >= 2 or bool(alt_base_vals))

    def _mk_payload(bvals, ys_off: int, r2_s=None):
        return {
            "base_vals": bvals,
            "target_queries": target_queries,
            "vl": int(vl),
            "max_s2": int(max_s2),
            "max_y": int(max_y),
            "max_base": int(max_base),
            "off_rad": int(off_rad),
            "y_shard_offset": int(ys_off),
            "want_topk": (out_topk is not None),
            "want_tpair": (out_tpair_edges is not None),
            "want_hubs": (out_hubs is not None),
            "tpair_targets": tpair_targets,
            "enable_stage2": bool(enable_stage2),
            "residual_hops": int(residual_hops),
            "require_nvrtc": bool(require_nvrtc),
            "base_costs": base_costs,
            "round2_spec": r2_s,
            "hback_cap": hback_cap,
        }

    shards = (
        [(0, _mk_payload(base_vals, 0, round2_spec), 0), (1, _mk_payload(alt_base_vals or base_vals, 1, None), 1)]
        if use_multi else
        [(0, _mk_payload(base_vals, y_shard_offset, round2_spec), dev_override)]
    )
    dispatched_shards: list[int] = []
    for sub_i, pl, tg_gpu in shards:
        q_dest, gi_picked, busy_ref = _pick_gpu_rpc_queue(
            tg_gpu, prefer_free_vram=(not use_multi and int(max_s2) >= 180_000_000),
        )
        try:
            q_dest.put((int(slot_id), int(sub_i), "probe_queries", pl))
            dispatched_shards.append(sub_i)
        except Exception:
            if busy_ref is not None:
                try:
                    with busy_ref.get_lock():
                        busy_ref[gi_picked] = max(0, int(busy_ref[gi_picked]) - 1)
                except Exception:
                    pass
            raise

    merged: dict[int, tuple[int, list[tuple[str, int, int, int]]]] = {}
    rpc_errs: list[str] = []
    # Always drain every reply queue for dispatched shards before checking errors (prevents queue desync)
    for sub_i in dispatched_shards:
        try:
            res_pack, st_map = _rpc_q_get(reply_qs[sub_i], timeout_s=300.0)
        except Exception as exc_sh:
            rpc_errs.append(f"shard {sub_i} timed out/failed: {exc_sh!r}")
            continue
        merge_gpu_peak_stats(st_map)
        if isinstance(res_pack, tuple) and len(res_pack) == 2 and res_pack[0] == "__RPC_ERROR__":
            rpc_errs.append(str(res_pack[1]))
            continue
        if not res_pack:
            continue
        if len(res_pack) >= 5:
            res_d, s_topk, s_tp, s_hubs, r2_ran_r = res_pack[:5]
            if r2_ran_r and round2_spec is not None:
                round2_spec["__ran__"] = True
        else:
            res_d, s_topk, s_tp, s_hubs = res_pack
        for tv_k, vp in res_d.items():
            prev_m = merged.get(tv_k)
            if prev_m is None or vp[0] < prev_m[0]:
                merged[tv_k] = vp
        if out_topk is not None and s_topk:
            for tv_k, recs in s_topk.items():
                out_topk.setdefault(tv_k, []).extend(recs)
        if out_tpair_edges is not None and s_tp:
            out_tpair_edges.extend(s_tp)
        if out_hubs is not None and s_hubs:
            out_hubs.extend(s_hubs)

    if rpc_errs and (require_nvrtc or len(rpc_errs) >= len(shards)):
        raise RuntimeError("; ".join(rpc_errs))

    if out_hubs is not None:
        seen_hb: set[int] = set()
        out_hubs[:] = [h for h in out_hubs if not (h in seen_hb or seen_hb.add(h))][:256]
    if out_topk is not None:
        for tv_k, recs in list(out_topk.items()):
            recs.sort(key=lambda item: item[0])
            seen_sigs: set[tuple[tuple[str, int, int, int], ...]] = set()
            dedup: list[tuple[int, list[tuple[str, int, int, int]]]] = []
            for c_r, st_r in recs:
                sig = tuple(st_r)
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    dedup.append((c_r, st_r))
                if len(dedup) >= 32:
                    break
            out_topk[tv_k] = dedup
    return merged


def _extract_live_suffix_inputs(
    puzzle: Puzzle,
    prog: list[Instruction],
    max_targets: int = 32,
    extra_vals: Optional[list[int]] = None,
) -> tuple[list[tuple[int, int]], list[int], list[int], list[int]]:
    """
    Simulate `prog` to extract:
      - worst high-cost targets `[(tv, cone_ops_est)]`
      - shared live-register snapshot values (`live_vals`) available at suffixes
      - inverse multiplier/offset bank (`m_vals`, `m_costs`)
    """
    vl = int(puzzle.value_limit)
    seeds_set = set(puzzle.seeds)
    regs: list[Optional[int]] = [None] * puzzle.registers
    for si, sv in enumerate(puzzle.seeds):
        regs[si] = sv

    t_set = set(puzzle.targets) - seeds_set
    if not t_set or not prog:
        return [], list(puzzle.seeds), [], []

    seen_vals: set[int] = set(puzzle.seeds)
    def_step: dict[int, int] = {s: -1 for s in seeds_set}
    defs_p: dict[int, tuple[str, int, int]] = {}
    live_snaps: dict[int, list[int]] = {}
    for st_i, ins in enumerate(prog):
        va, vb = regs[ins.src1], regs[ins.src2]
        rv = apply_op(ins.op, va, vb, vl) if (va is not None and vb is not None) else None
        if rv is None:
            return [], list(puzzle.seeds), [], []
        if rv not in seen_vals:
            seen_vals.add(rv)
            def_step[rv] = st_i
            defs_p[rv] = (ins.op, va, vb)  # type: ignore[arg-type]
        if rv in t_set and rv not in live_snaps:
            snap = [v for v in regs if v is not None and 0 < v <= vl]
            live_snaps[rv] = snap
        regs[ins.dst] = rv

    children_u: dict[int, int] = defaultdict(int)
    for _, (_, ca, cb) in defs_p.items():
        children_u[ca] += 1
        if cb != ca:
            children_u[cb] += 1

    worst_tgts: list[tuple[int, int]] = []
    for tv in sorted(t_set):
        stk = [tv]
        vis = set(seeds_set)
        priv_c = 0
        while stk:
            u = stk.pop()
            if u in vis or u not in defs_p:
                continue
            vis.add(u)
            priv_c += 1
            _, ca, cb = defs_p[u]
            if ca not in vis and children_u.get(ca, 0) <= 1:
                stk.append(ca)
            if cb not in vis and children_u.get(cb, 0) <= 1:
                stk.append(cb)
        if priv_c >= 3:
            worst_tgts.append((tv, priv_c))
    worst_tgts.sort(key=lambda it: (-it[1], it[0]))
    worst_tgts = worst_tgts[:max_targets]
    if not worst_tgts:
        return [], list(puzzle.seeds), [], []

    live_freq: dict[int, int] = defaultdict(int)
    for tv, _ in worst_tgts:
        for lv in live_snaps.get(tv, ()):
            live_freq[lv] += 1
    ranked_live = [
        v for v, _ in sorted(
            live_freq.items(),
            key=lambda kv: (0 if kv[0] in seeds_set else 1, -kv[1], def_step.get(kv[0], 9999), kv[0]),
        )
    ]
    live_vals = ranked_live[:192]
    for s in puzzle.seeds:
        if 0 < s <= vl and s not in live_vals:
            live_vals.append(s)

    m_map: dict[int, int] = {}
    for lv in live_vals[:96]:
        m_map[lv] = 0 if lv in seeds_set else 1
    pw = 1
    c_pw = 0
    while pw <= min(vl, 1 << 28) and c_pw <= 28:
        if pw not in m_map or c_pw < m_map[pw]:
            m_map[pw] = 0 if pw in seeds_set else max(1, c_pw)
        pw *= 2
        c_pw += 1
    for sm in range(1, 65):
        if sm <= vl and sm not in m_map:
            m_map[sm] = 0 if sm in seeds_set else 2
    if extra_vals:
        for ev in extra_vals[:64]:
            if 0 < ev <= vl and ev not in m_map:
                m_map[ev] = 2

    m_items = sorted(m_map.items(), key=lambda kv: (kv[1], kv[0]))[:256]
    m_vals = [kv[0] for kv in m_items]
    m_costs = [kv[1] for kv in m_items]
    return worst_tgts, live_vals, m_vals, m_costs


def _gpu_suffix_cones_exec(
    tgt_vals: list[int],
    live_vals: list[int],
    m_vals: list[int],
    m_costs: list[int],
    vl: int,
    *,
    max_sf: int = 750_000,
    max_inv: int = 40_000,
    dev_override: Optional[int] = None,
) -> tuple[dict[int, tuple[int, list[tuple[str, int, int, int]]]], list[tuple[str, int, int, int]]]:
    """
    GPU Exact Bidirectional Live-Register Suffix Cone Rebuilder:
      1. Forward pass (`k_live_fwd_expand`): expands 1-op & selective 2-op values anchored
         at already-live registers `live_vals`.
      2. Inverse pass (`k_suffix_inv_expand`): expands 1-hop & 2-hop inverse suffixes from
         worst targets `tgt_vals` and atomically meets `ht_sf_key` in VRAM.
    Returns `(hits_by_target, flat_verified_edges)`.
    """
    if not tgt_vals or not live_vals or not m_vals:
        return {}, []
    try:
        ensure_cuda_path()
        import cupy as cp  # type: ignore
        import numpy as np  # type: ignore
    except Exception:
        return {}, []

    n_devs = _detect_cupy_gpu_count(cp)
    if n_devs <= 0:
        return {}, []
    dev_id = (int(dev_override) % n_devs) if dev_override is not None else _select_gpu_device(n_devs)

    live_seen = set(live_vals)
    sf_src = list(live_vals)
    sf_src_c = [0] * len(live_vals)
    for mv, mc in zip(m_vals, m_costs):
        if mv not in live_seen and len(sf_src) < 1024:
            live_seen.add(mv)
            sf_src.append(mv)
            sf_src_c.append(int(mc))
    n_live = len(live_vals)
    n_src = len(sf_src)
    n_tgt = min(254, len(tgt_vals))
    tgt_list = [int(t) for t in tgt_vals[:n_tgt]]
    n_m = min(4094, len(m_vals))
    m_list = [int(m) for m in m_vals[:n_m]]
    mc_list = [int(c) for c in m_costs[:n_m]]

    eff_max_sf = min(int(max_sf), 3_800_000)
    eff_max_inv = min(int(max_inv), 240_000)

    ht_sf_key = ht_sf_info = sf_vals_g = sf_meta_g = sf_cnt_g = None
    inv_vals_g = inv_meta_g = inv_cnt_g = suf_best_g = None
    src_g = srcc_g = tgt_g = mv_g = mc_g = None
    results: dict[int, tuple[int, list[tuple[str, int, int, int]]]] = {}
    all_edges: list[tuple[str, int, int, int]] = []
    seen_all_ed: set[tuple[str, int, int, int]] = set()

    with _gpu_device_lock(dev_id, n_devs=n_devs, allow_steal=(dev_override is None and not _GPU_SERVER_LOCAL)) as d_id:
        _t_sf0 = time.perf_counter()
        with cp.cuda.Device(d_id):
            try:
                ks = _get_cuda_mitm_kernels(cp, d_id)
                if ks is None or len(ks) < 17:
                    return {}, []
                k_lv_fwd, k_suf_inv = ks[15], ks[16]
                _release_cupy_dev_memory(cp, d_id, do_gc=False, free_all_pinned=True)
                mem_info_fn = getattr(getattr(cp.cuda, "runtime", None), "memGetInfo", None)
                if callable(mem_info_fn):
                    try:
                        free_b, _ = mem_info_fn()
                        if free_b < (512 << 20):
                            eff_max_sf = min(eff_max_sf, 400_000)
                            eff_max_inv = min(eff_max_inv, 40_000)
                    except Exception:
                        pass
                sf_ht_pow = 19
                while (1 << sf_ht_pow) < eff_max_sf * 2 and sf_ht_pow < 23:
                    sf_ht_pow += 1
                sf_ht_cap = 1 << sf_ht_pow
                sf_mask = np.uint64(sf_ht_cap - 1)
                eff_max_sf = min(eff_max_sf, int(sf_ht_cap * 0.60))

                ht_sf_key = cp.zeros(sf_ht_cap, dtype=cp.uint64)
                ht_sf_info = cp.zeros(sf_ht_cap, dtype=cp.uint32)
                sf_vals_g = cp.zeros(eff_max_sf, dtype=cp.uint64)
                sf_meta_g = cp.zeros(eff_max_sf, dtype=cp.uint64)
                sf_cnt_g = cp.zeros(1, dtype=cp.uint32)

                src_g = cp.asarray(np.array(sf_src, dtype=np.uint64))
                srcc_g = cp.asarray(np.array(sf_src_c, dtype=np.uint8))
                tgt_g = cp.asarray(np.array(tgt_list, dtype=np.uint64))
                mv_g = cp.asarray(np.array(m_list, dtype=np.uint64))
                mc_g = cp.asarray(np.array(mc_list, dtype=np.uint8))

                blk = 256
                tot0 = n_live * n_src
                if tot0 > 0:
                    k_lv_fwd(
                        ((tot0 + blk - 1) // blk,), (blk,),
                        (src_g, srcc_g, np.uint32(n_live), np.uint32(n_src), np.uint32(0), np.uint32(0),
                         np.uint64(vl), np.uint32(0), ht_sf_key, ht_sf_info, sf_mask,
                         sf_vals_g, sf_meta_g, sf_cnt_g, np.uint32(eff_max_sf)),
                    )
                n_h1 = min(eff_max_sf, int(cp.asnumpy(sf_cnt_g)[0]))
                n_p1_base = min(n_h1, 16_000)
                n_p1_args = min(n_src, max(n_live, 64))
                tot1 = n_p1_base * n_p1_args
                if tot1 > 0:
                    k_lv_fwd(
                        ((tot1 + blk - 1) // blk,), (blk,),
                        (src_g, srcc_g, np.uint32(n_live), np.uint32(n_src), np.uint32(n_p1_base), np.uint32(n_p1_args),
                         np.uint64(vl), np.uint32(1), ht_sf_key, ht_sf_info, sf_mask,
                         sf_vals_g, sf_meta_g, sf_cnt_g, np.uint32(eff_max_sf)),
                    )
                n_sf = min(eff_max_sf, int(cp.asnumpy(sf_cnt_g)[0]))
                if n_sf == 0:
                    return {}, []

                inv_vals_g = cp.zeros(eff_max_inv, dtype=cp.uint64)
                inv_meta_g = cp.zeros(eff_max_inv, dtype=cp.uint64)
                inv_cnt_g = cp.zeros(1, dtype=cp.uint32)
                suf_best_g = cp.full(n_tgt * 4, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=cp.uint64)

                tot_inv0 = n_tgt * n_m
                k_suf_inv(
                    ((tot_inv0 + blk - 1) // blk,), (blk,),
                    (tgt_g, np.uint32(n_tgt), mv_g, mc_g, np.uint32(n_m), np.uint64(vl), np.uint32(0), np.uint32(0),
                     ht_sf_key, ht_sf_info, sf_mask, inv_vals_g, inv_meta_g, inv_cnt_g, np.uint32(eff_max_inv), suf_best_g),
                )
                n_inv_d1 = min(eff_max_inv, int(cp.asnumpy(inv_cnt_g)[0]))
                if n_inv_d1 > 0:
                    tot_inv1 = n_inv_d1 * n_m
                    k_suf_inv(
                        ((tot_inv1 + blk - 1) // blk,), (blk,),
                        (tgt_g, np.uint32(n_tgt), mv_g, mc_g, np.uint32(n_m), np.uint64(vl), np.uint32(1), np.uint32(n_inv_d1),
                         ht_sf_key, ht_sf_info, sf_mask, inv_vals_g, inv_meta_g, inv_cnt_g, np.uint32(eff_max_inv), suf_best_g),
                    )

                suf_h = cp.asnumpy(suf_best_g)
                inv_hits_pk: list[tuple[int, int]] = []
                sf_needed: set[int] = set()
                inv_needed: set[int] = set()
                for idx_pk in range(len(suf_h)):
                    pk = int(suf_h[idx_pk])
                    if pk == 0xFFFFFFFFFFFFFFFF:
                        continue
                    tc = (pk >> 58) & 0x3F
                    if tc >= 63:
                        continue
                    ni_h = (pk >> 55) & 3
                    sf_i = pk & 0x3FFFFF
                    inv_i = (pk >> 22) & 0x3FFFF
                    if sf_i < n_sf and (ni_h < 2 or inv_i < n_inv_d1):
                        inv_hits_pk.append((idx_pk >> 2, pk))
                        sf_needed.add(sf_i)
                        if ni_h == 2:
                            inv_needed.add(inv_i)

                if not inv_hits_pk:
                    return {}, []

                sf_memo: dict[int, tuple[int, int]] = {}
                sf_front = set(sf_needed)
                for _ in range(3):
                    fetch_sf = sorted(si for si in sf_front if si not in sf_memo and si < n_sf)
                    if not fetch_sf:
                        break
                    fg = cp.asarray(np.array(fetch_sf, dtype=np.uint32))
                    fvals = cp.asnumpy(sf_vals_g[fg])
                    fmetas = cp.asnumpy(sf_meta_g[fg])
                    nxt_f: set[int] = set()
                    for si, fv, fm in zip(fetch_sf, fvals, fmetas):
                        fm_i = int(fm)
                        sf_memo[si] = (int(fv), fm_i)
                        hop = (fm_i >> 56) & 3
                        psl = (fm_i >> 28) & 0xFFFFFF
                        if hop == 2 and psl not in sf_memo:
                            nxt_f.add(psl)
                    sf_front = nxt_f

                inv_memo: dict[int, tuple[int, int]] = {}
                if inv_needed:
                    in_list = sorted(inv_needed)
                    ig = cp.asarray(np.array(in_list, dtype=np.uint32))
                    ivals = cp.asnumpy(inv_vals_g[ig])
                    imetas = cp.asnumpy(inv_meta_g[ig])
                    for ii, iv, im in zip(in_list, ivals, imetas):
                        inv_memo[ii] = (int(iv), int(im))

                def _trace_sf(si: int, out_ops: list[tuple[str, int, int, int]], seen_s: set[int]) -> Optional[int]:
                    ent = sf_memo.get(si)
                    if ent is None:
                        return None
                    fval, fm = ent
                    hop = (fm >> 56) & 3
                    op_c = (fm >> 54) & 3
                    ord_c = (fm >> 53) & 1
                    par = (fm >> 28) & 0xFFFFFF
                    arg_i = (fm >> 12) & 0xFFFF
                    if arg_i >= n_src:
                        return None
                    if hop == 1:
                        if par >= n_src:
                            return None
                        va_p = sf_src[par]
                    else:
                        va_p = _trace_sf(par, out_ops, seen_s)
                        if va_p is None:
                            return None
                    vb_p = sf_src[arg_i]
                    a_fin, b_fin = (va_p, vb_p) if ord_c == 0 else (vb_p, va_p)
                    op_s = _M_OP_STR[op_c]
                    if apply_op(op_s, a_fin, b_fin, vl) != fval:
                        return None
                    if fval not in seen_s:
                        seen_s.add(fval)
                        out_ops.append((op_s, a_fin, b_fin, fval))
                    return fval

                for ti, pk in inv_hits_pk:
                    tv = tgt_list[ti]
                    ni_h = (pk >> 55) & 3
                    op2_c = (pk >> 53) & 3
                    ord2_c = (pk >> 52) & 1
                    m2_i = (pk >> 40) & 0xFFF
                    inv_i = (pk >> 22) & 0x3FFFF
                    sf_i = pk & 0x3FFFFF
                    if m2_i >= n_m:
                        continue
                    ops_seq: list[tuple[str, int, int, int]] = []
                    seen_cur = set(sf_src[:n_live])
                    sf_v = _trace_sf(sf_i, ops_seq, seen_cur)
                    if sf_v is None:
                        continue
                    cur_v = sf_v
                    if ni_h >= 1:
                        m2v = m_list[m2_i]
                        op2_s = _M_OP_STR[op2_c]
                        a2, b2 = (cur_v, m2v) if ord2_c == 0 else (m2v, cur_v)
                        nxt_v = apply_op(op2_s, a2, b2, vl)
                        if nxt_v is None:
                            continue
                        if nxt_v not in seen_cur:
                            seen_cur.add(nxt_v)
                            ops_seq.append((op2_s, a2, b2, nxt_v))
                        cur_v = nxt_v
                    if ni_h == 2:
                        ient = inv_memo.get(inv_i)
                        if ient is None:
                            continue
                        inv_v, im = ient
                        if inv_v != cur_v:
                            continue
                        op1_c = (im >> 48) & 3
                        ord1_c = (im >> 47) & 1
                        m1_i = im & 0xFFF
                        if m1_i >= n_m:
                            continue
                        m1v = m_list[m1_i]
                        op1_s = _M_OP_STR[op1_c]
                        a1, b1 = (cur_v, m1v) if ord1_c == 0 else (m1v, cur_v)
                        fin_v = apply_op(op1_s, a1, b1, vl)
                        if fin_v != tv:
                            continue
                        if fin_v not in seen_cur:
                            seen_cur.add(fin_v)
                            ops_seq.append((op1_s, a1, b1, fin_v))
                        cur_v = fin_v
                    if cur_v != tv or not ops_seq:
                        continue
                    prev_best = results.get(tv)
                    if prev_best is None or len(ops_seq) < prev_best[0]:
                        results[tv] = (len(ops_seq), ops_seq)
                    for ed_s in ops_seq:
                        if ed_s not in seen_all_ed:
                            seen_all_ed.add(ed_s)
                            all_edges.append(ed_s)
                _emit_gpu_event(
                    "suffix_cones", d_id,
                    n_tgt=n_tgt, n_sf=n_sf, n_inv=n_inv_d1,
                    dt_s=round(time.perf_counter() - _t_sf0, 4),
                    hits=len(results), edges=len(all_edges),
                )
                return results, all_edges
            finally:
                ht_sf_key = ht_sf_info = sf_vals_g = sf_meta_g = sf_cnt_g = None
                inv_vals_g = inv_meta_g = inv_cnt_g = suf_best_g = None
                src_g = srcc_g = tgt_g = mv_g = mc_g = None
                _release_cupy_dev_memory(cp, d_id, do_gc=True, free_all_pinned=True)


def gpu_rebuild_suffix_cones(
    puzzle: Puzzle,
    prog: list[Instruction],
    *,
    max_targets: int = 32,
    extra_vals: Optional[list[int]] = None,
    max_sf: int = 750_000,
    max_inv: int = 40_000,
    dev_override: Optional[int] = None,
) -> tuple[dict[int, tuple[int, list[tuple[str, int, int, int]]]], list[tuple[str, int, int, int]]]:
    """
    Dispatch Bidirectional Live-Register Suffix & Cone rebuilding via Dual-T4 RPC Servers
    (or locally inside GPU server process) for `prog`'s worst target cones.
    """
    if not has_gpu_mitm():
        return {}, []
    worst_tgts, live_vals, m_vals, m_costs = _extract_live_suffix_inputs(
        puzzle, prog, max_targets=max_targets, extra_vals=extra_vals,
    )
    if not worst_tgts or not live_vals or not m_vals:
        return {}, []
    tgt_vals = [tv for tv, _ in worst_tgts]
    # Keep only acyclic-safe `live_vals` computed strictly before the earliest target in `tgt_vals`.
    if prog:
        try:
            _seeds_sf = set(puzzle.seeds)
            _regs_sf: list[Optional[int]] = [None] * puzzle.registers
            for _si, _sv in enumerate(puzzle.seeds):
                _regs_sf[_si] = _sv
            _vorder_sf: dict[int, int] = {_sv: -1 for _sv in _seeds_sf}
            for _idx_sf, _ins_sf in enumerate(prog):
                _va = _regs_sf[_ins_sf.src1]
                _vb = _regs_sf[_ins_sf.src2]
                _rv = apply_op(_ins_sf.op, _va, _vb, int(puzzle.value_limit)) if (_va is not None and _vb is not None) else None
                if _rv is not None:
                    _regs_sf[_ins_sf.dst] = _rv
                    if _rv not in _vorder_sf:
                        _vorder_sf[_rv] = _idx_sf
            _min_t_idx = min((_vorder_sf[tv] for tv in tgt_vals if tv in _vorder_sf), default=len(prog))
            _acyc_live = [lv for lv in live_vals if lv in _seeds_sf or _vorder_sf.get(lv, len(prog)) < _min_t_idx]
            if _acyc_live:
                live_vals = _acyc_live
            else:
                live_vals = [sv for sv in puzzle.seeds if sv > 0]
        except Exception:
            pass
    if not live_vals:
        return {}, []
    if _GPU_RPC_CLIENT is not None and not _GPU_SERVER_LOCAL:
        out_val, st_map = _gpu_rpc_call(
            "suffix_cones",
            {
                "tgt_vals": tgt_vals,
                "live_vals": live_vals,
                "m_vals": m_vals,
                "m_costs": m_costs,
                "vl": int(puzzle.value_limit),
                "max_sf": int(max_sf),
                "max_inv": int(max_inv),
            },
            target_gpu=dev_override,
            prefer_free_vram=False,
        )
        merge_gpu_peak_stats(st_map)
        if isinstance(out_val, tuple) and len(out_val) == 2:
            return out_val[0], out_val[1]
        return {}, []
    return _gpu_suffix_cones_exec(
        tgt_vals, live_vals, m_vals, m_costs, int(puzzle.value_limit),
        max_sf=max_sf, max_inv=max_inv, dev_override=dev_override,
    )


def _gpu_server_loop(
    dev_id: int,
    req_q,
    reply_map: dict,
    init_q,
    lat_max_nodes: int,
    build_lat: bool = True,
    busy_arr=None,
    free_mb_arr=None,
    enable_audit: bool = False,
) -> None:
    """Persistent GPU Server daemon owning exclusively one CUDA GPU (`dev_id`)."""
    global _GPU_SERVER_LOCAL, _GPU_ALLOW_CUPY_INIT, _HAS_CUPY_GPU
    _GPU_SERVER_LOCAL = True
    _GPU_ALLOW_CUPY_INIT = True
    _HAS_CUPY_GPU = None
    if enable_audit:
        enable_gpu_audit(True)
    set_gpu_worker_slot(dev_id)
    set_gpu_multi_active(False)

    t_s = time.monotonic()
    warm_n = 0
    lat_rep: dict = {"ready": False}
    cp = None
    def _publish_free_mb() -> None:
        if free_mb_arr is None or cp is None:
            return
        try:
            with cp.cuda.Device(dev_id):
                free_now, _ = cp.cuda.runtime.memGetInfo()
                free_mb_arr[dev_id] = max(1, int(free_now // (1024 * 1024)))
        except Exception:
            pass
    try:
        ensure_cuda_path()
        import cupy as cp  # type: ignore
        with cp.cuda.Device(dev_id):
            if _get_cuda_mitm_kernels(cp, dev_id) is not None:
                warm_n = 1
            _get_rb_smitm_kernels(cp, dev_id)
            _get_cone_kernels(cp, dev_id)
            if build_lat and int(lat_max_nodes) > 0:
                lat_rep = init_persistent_gpu_lattice(max_nodes=lat_max_nodes, dev_override=dev_id)
            _publish_free_mb()
    except Exception as exc_s:
        lat_rep = {"ready": False, "reason": repr(exc_s)}
        _clear_exc_chain(exc_s)
    init_q.put({"dev_id": dev_id, "warm": warm_n, "lat": lat_rep, "dt": time.monotonic() - t_s, "audit": (drain_gpu_audit() if enable_audit else [])})

    try:
        while True:
            item = req_q.get()
            if item is None:
                break
            slot_id, sub_idx, fn_name, pl = item
            out_val = None
            try:
                if fn_name == "probe_lat":
                    ed_s: set[tuple[str, int, int, int]] = set()
                    bt_d: dict[int, list] = defaultdict(list)
                    hits = probe_persistent_gpu1_lattice(
                        pl["targets"], pl["seeds"], pl["vl"],
                        out_edges=ed_s, out_by_target=bt_d,
                    )
                    out_val = (list(ed_s), dict(bt_d), hits)
                elif fn_name == "discover_edges":
                    out_val = gpu_discover_puzzle_edges(
                        pl["puzzle"], pl["candidate_progs"],
                        max_s2=pl["max_s2"], max_anchors=pl["max_anchors"],
                        extra_basis=pl["extra_basis"], dev_override=dev_id,
                    )
                elif fn_name == "probe_queries":
                    s_topk = {} if pl["want_topk"] else None
                    s_tp = [] if pl["want_tpair"] else None
                    s_hubs = [] if pl["want_hubs"] else None
                    r2_spec_srv = dict(pl["round2_spec"]) if pl.get("round2_spec") else None
                    res_d = _gpu_probe_queries(
                        pl["base_vals"], pl["target_queries"], pl["vl"],
                        max_s2=pl["max_s2"], max_y=pl["max_y"], max_base=pl["max_base"],
                        off_rad=pl["off_rad"], dev_override=dev_id,
                        y_shard_offset=pl["y_shard_offset"], multi_gpu=False,
                        out_topk=s_topk, out_tpair_edges=s_tp, out_hubs=s_hubs,
                        tpair_targets=pl["tpair_targets"], enable_stage2=pl["enable_stage2"],
                        residual_hops=pl["residual_hops"], require_nvrtc=pl["require_nvrtc"],
                        base_costs=pl.get("base_costs"), round2_spec=r2_spec_srv,
                        hback_cap=pl.get("hback_cap"),
                    )
                    out_val = (res_d, s_topk, s_tp, s_hubs, bool(r2_spec_srv and r2_spec_srv.get("__ran__")))
                elif fn_name == "suffix_cones":
                    out_val = _gpu_suffix_cones_exec(
                        pl["tgt_vals"], pl["live_vals"], pl["m_vals"], pl["m_costs"],
                        pl["vl"], max_sf=pl["max_sf"], max_inv=pl["max_inv"],
                        dev_override=dev_id,
                    )
                elif fn_name == "rb_smitm_wave":
                    out_val = _rb_smitm_gpu_wave_exec(
                        pl["b_arr"], pl["s1_arr"], pl["s2_arr"], pl["targets_arr"],
                        int(pl["vl"]), pl["bcone_vals"], pl["bcone_bcost"],
                        s3_probe_q=pl.get("s3_probe_q"),
                        s3_shard_id=int(pl.get("s3_shard_id", 0)),
                        s3_shard_count=int(pl.get("s3_shard_count", 1)),
                        run_divmod=bool(pl.get("run_divmod", True)),
                        max_s3=int(pl.get("max_s3", 44_000_000)),
                        max_tot_cost=int(pl.get("max_tot_cost", 7)),
                        include_s2_bcone=bool(pl.get("include_s2_bcone", True)),
                        exact_l2_ht=bool(pl.get("exact_l2_ht", False)),
                        dev_override=dev_id,
                    )
                elif fn_name == "gpu_cone_wave":
                    out_val = _gpu_cone_wave_exec(
                        pl["b_arr"], pl["s1_arr"], pl["s2_arr"], pl["o_arr"],
                        int(pl["vl"]),
                        max_s3=int(pl.get("max_s3", 12_000_000)),
                        max_tot_cost=int(pl.get("max_tot_cost", 6)),
                        dev_override=dev_id,
                    )
            except Exception as exc_rpc:
                err_rpc_msg = f"GPU{dev_id} {fn_name}: {type(exc_rpc).__name__}: {exc_rpc}"
                diag_warn("gpu_server_rpc", f"GPU{dev_id} {fn_name} failed", exc_rpc)
                exc_rpc.__traceback__ = None
                _clear_exc_chain(exc_rpc)
                del exc_rpc
                out_val = ("__RPC_ERROR__", err_rpc_msg)
                if cp is not None:
                    try:
                        _release_cupy_dev_memory(cp, dev_id, do_gc=True)
                    except Exception:
                        pass
            finally:
                pl = None
                item = None
                if fn_name in ("discover_edges", "probe_queries", "suffix_cones", "rb_smitm_wave", "gpu_cone_wave") and cp is not None:
                    try:
                        with cp.cuda.Device(dev_id):
                            _release_cupy_dev_memory(cp, dev_id, do_gc=True, free_all_pinned=True)
                            pool_chk = cp.get_default_memory_pool()
                            p_used = int(pool_chk.used_bytes())
                            p_tot = int(pool_chk.total_bytes())
                            if _PERSISTENT_GPU_LATTICE is None and (p_used > (32 << 20) or p_tot > (64 << 20)):
                                try:
                                    pool_chk.set_limit(fraction=1.0)
                                except Exception:
                                    pass
                                if p_used > (32 << 20):
                                    import traceback as _tb_cl
                                    import types as _types_cl
                                    for _obj_g in gc.get_objects():
                                        try:
                                            if isinstance(_obj_g, _types_cl.TracebackType):
                                                _tb_cl.clear_frames(_obj_g)
                                            elif isinstance(_obj_g, cp.ndarray):
                                                for _ref in gc.get_referrers(_obj_g):
                                                    if isinstance(_ref, list) and _ref is not sys.modules and len(_ref) <= 256:
                                                        _ref.clear()
                                        except Exception:
                                            pass
                                gc.collect()
                                _release_cupy_dev_memory(cp, dev_id, do_gc=True, free_all_pinned=True)
                                p_used = int(pool_chk.used_bytes())
                                p_tot = int(pool_chk.total_bytes())
                            if _PERSISTENT_GPU_LATTICE is None:
                                free_chk, tot_chk = cp.cuda.runtime.memGetInfo()
                                min_idle_free_b = int(14.5 * (1024 ** 3))
                                if int(lat_max_nodes) == 0 and int(tot_chk) >= (15 << 30) and int(free_chk) < min_idle_free_b:
                                    gc.collect()
                                    _release_cupy_dev_memory(cp, dev_id, do_gc=True, free_all_pinned=True)
                                    free_chk, tot_chk = cp.cuda.runtime.memGetInfo()
                                    p_used = int(pool_chk.used_bytes())
                                    p_tot = int(pool_chk.total_bytes())
                                ctx_used_b = max(0, int(tot_chk) - int(free_chk))
                                if int(lat_max_nodes) == 0 and int(tot_chk) >= (15 << 30):
                                    idle_ok = bool(int(free_chk) >= min_idle_free_b)
                                    _emit_gpu_event(
                                        "idle_vram_check", dev_id,
                                        fn=fn_name,
                                        free_gb=round(float(free_chk) / float(1024 ** 3), 3),
                                        used_mb=round(float(ctx_used_b) / float(1024 * 1024), 1),
                                        ok=idle_ok,
                                    )
                                    try:
                                        assert idle_ok, (
                                            f"GPU{dev_id} idle free VRAM {free_chk / (1024 ** 3):.2f} GB < 14.50 GB "
                                            f"after {fn_name} (used={ctx_used_b / (1024 * 1024):.0f}MB, "
                                            f"pool_used={p_used / (1024 * 1024):.0f}MB, pool_tot={p_tot / (1024 * 1024):.0f}MB)"
                                        )
                                    except AssertionError as exc_vram:
                                        diag_warn("gpu_idle_vram", str(exc_vram), exc_vram, fatal_in_strict=True)
                                        if ctx_used_b > (2048 << 20):
                                            out_val = ("__RPC_ERROR__", str(exc_vram))
                                if ctx_used_b > (2048 << 20):
                                    apps_info = ""
                                    smi_exe_g = shutil.which("nvidia-smi")
                                    if smi_exe_g:
                                        try:
                                            apps_info = subprocess.check_output(
                                                [
                                                    smi_exe_g,
                                                    "-i", str(dev_id),
                                                    "--query-compute-apps=pid,process_name,used_memory",
                                                    "--format=csv,noheader,nounits",
                                                ],
                                                text=True, stderr=subprocess.DEVNULL, timeout=1.0,
                                            ).strip().replace("\n", "; ")
                                        except Exception:
                                            apps_info = ""
                                    msg_leak = (
                                        f"GPU{dev_id} retained {ctx_used_b / (1024 * 1024):.0f}MB after {fn_name} "
                                        f"(pool_used={p_used / (1024 * 1024):.0f}MB, pool_tot={p_tot / (1024 * 1024):.0f}MB, "
                                        f"pid={os.getpid()}, apps=[{apps_info}])"
                                    )
                                    diag_warn("gpu_idle_vram", msg_leak)
                                    _emit_gpu_event(
                                        "idle_vram_warn", dev_id,
                                        fn=fn_name,
                                        ctx_used_mb=round(ctx_used_b / (1024 * 1024), 1),
                                        pool_used_mb=round(p_used / (1024 * 1024), 1),
                                        pool_tot_mb=round(p_tot / (1024 * 1024), 1),
                                    )
                    except Exception:
                        pass
                _publish_free_mb()
                if busy_arr is not None:
                    try:
                        with busy_arr.get_lock():
                            busy_arr[dev_id] = max(0, int(busy_arr[dev_id]) - 1)
                    except Exception:
                        pass
            st_snap = snapshot_gpu_peak_stats()
            if enable_audit:
                aud_ev = drain_gpu_audit()
                if aud_ev:
                    st_snap[-1] = {"events": aud_ev}
            reply_map[int(slot_id)][int(sub_idx)].put((out_val, st_snap))
    finally:
        release_persistent_gpu_lattice()


def start_gpu_servers(
    mp_ctx,
    num_workers: int,
    n_gpus: int,
    *,
    lat_max_nodes: int = 0,
    enable_audit: bool = False,
) -> dict:
    """
    Launch `n_gpus` dedicated persistent GPU Server child processes BEFORE CUDA init in parent
    with per-device RPC queues (`req_qs`), shared busy tracking, and Persistent Lattice pinned on GPU `n_gpus - 1`.
    """
    n_g = max(1, min(2, int(n_gpus)))
    req_qs = [mp_ctx.Queue() for _ in range(n_g)]
    busy_arr = mp_ctx.Array("i", [0] * n_g)
    free_mb_arr = mp_ctx.Array("i", [0] * n_g)
    init_q = mp_ctx.Queue()
    reply_map = {
        slot: [mp_ctx.Queue(), mp_ctx.Queue()]
        for slot in range(max(1, int(num_workers)))
    }
    procs = []
    # Launch sequentially/with tiny stagger so NVRTC disk cache initializes cleanly across GPU 0..N-1
    for d_id in range(n_g):
        p = mp_ctx.Process(
            target=_gpu_server_loop,
            args=(d_id, req_qs[d_id], reply_map, init_q, int(lat_max_nodes), (d_id == n_g - 1), busy_arr, free_mb_arr, bool(enable_audit)),
            name=f"santa-gpu-server-{d_id}",
        )
        p.start()
        procs.append(p)
    init_reports = []
    for _ in range(n_g):
        init_reports.append(init_q.get())
    init_reports.sort(key=lambda r: int(r.get("dev_id", 0)))
    return {
        "req_q": req_qs[0],
        "req_qs": req_qs,
        "busy_arr": busy_arr,
        "free_mb_arr": free_mb_arr,
        "reply_map": reply_map,
        "procs": procs,
        "n_gpus": n_g,
        "init_reports": init_reports,
    }


def stop_gpu_servers(srv_handle: Optional[dict]) -> None:
    """Gracefully shut down dedicated persistent Dual-GPU Server processes."""
    if not srv_handle:
        return
    req_qs = srv_handle.get("req_qs") or ([srv_handle.get("req_q")] if srv_handle.get("req_q") is not None else [])
    procs = srv_handle.get("procs") or []
    for rq in req_qs:
        try:
            if rq is not None:
                rq.put(None)
        except Exception:
            pass
    for p in procs:
        try:
            p.join(timeout=8.0)
            if p.is_alive():
                p.terminate()
        except Exception:
            pass


# ===========================================================================
# Step 1 Resident-Basis Streaming MitM (RB-SMitM) GPU + Dual-T4 + CP-SAT
# ===========================================================================
def _rb_decode_op6(op_c: int, a: int, b: int, vl: int) -> Optional[tuple[str, int, int, int]]:
    """Decode opcode 0..5 (`+, a-b, b-a, *, a/b, b/a`) and verify cleanly with `apply_op`."""
    if op_c == 0:
        s, x, y = "+", a, b
    elif op_c == 1:
        s, x, y = "-", a, b
    elif op_c == 2:
        s, x, y = "-", b, a
    elif op_c == 3:
        s, x, y = "*", a, b
    elif op_c == 4:
        s, x, y = "/", a, b
    elif op_c == 5:
        s, x, y = "/", b, a
    else:
        return None
    rv = apply_op(s, x, y, vl)
    if rv is None or rv <= 0 or rv > vl:
        return None
    return (s, x, y, rv)


def _rb_trace_s_mode_back(
    q: int, d: int, s: int, s_mode: int, t_val: int, vl: int
) -> Optional[list[tuple[str, int, int, int]]]:
    """Reconstruct and strictly verify backward edges from `q` to `t_val`."""
    edges: list[tuple[str, int, int, int]] = []
    cur = q
    if d != 1:
        if d <= 0 or q <= 0:
            return None
        prod = apply_op("*", d, q, vl)
        if prod is None:
            return None
        edges.append(("*", d, q, prod))
        cur = prod
    if s_mode == 0:
        return edges if cur == t_val else None
    if s <= 0:
        return None
    if s_mode == 1:
        rv = apply_op("-", cur, s, vl)
        if rv != t_val:
            return None
        edges.append(("-", cur, s, t_val))
        return edges
    if s_mode == 2:
        rv = apply_op("+", cur, s, vl)
        if rv != t_val:
            return None
        edges.append(("+", cur, s, t_val))
        return edges
    if s_mode == 3:
        rv = apply_op("-", s, cur, vl)
        if rv != t_val:
            return None
        edges.append(("-", s, cur, t_val))
        return edges
    return None


def _rb_smitm_gpu_wave_exec(
    b_arr,
    s1_arr,
    s2_arr,
    targets_arr,
    vl: int,
    bcone_vals,
    bcone_bcost,
    *,
    s3_probe_q=None,
    s3_shard_id: int = 0,
    s3_shard_count: int = 1,
    run_divmod: bool = True,
    max_s3: int = 44_000_000,
    max_tot_cost: int = 7,
    include_s2_bcone: bool = True,
    exact_l2_ht: bool = False,
    dev_override: Optional[int] = None,
) -> dict:
    """
    Execute one RB-SMitM wave on a single GPU device cleanly with strict phased VRAM cleanup:
      Phase A: Build S_3 (`S_1 o S_1` + `S_2 o B`) -> `DivMod` + `probe_s3_batch` (when `run_divmod`) -> free `s3_ht`.
      Phase B: Build `Blocked-Bloom64(k=8)` + `b_ht` + `t_i +- S_2` -> direct probes + `S_3[shard] o B` + `S_2[shard] o S_1` -> `collect_hits`.
    Returns compact verified edge payloads (`< 15 MB`), leaving zero residual idle VRAM.
    """
    out: dict = {
        "dm_hits": None,
        "s3_probe_hits": None,
        "stream_hits": None,
        "n_s3": 0,
    }
    if not has_gpu_mitm():
        return out
    import numpy as np  # type: ignore
    import cupy as cp  # type: ignore

    dev_id = int(dev_override) if dev_override is not None else _select_gpu_device(
        max(1, int(cp.cuda.runtime.getDeviceCount()))
    )
    kmap = _get_rb_smitm_kernels(cp, dev_id)
    if not kmap:
        return out

    gpu_objs: list = []
    with cp.cuda.Device(dev_id):
        try:
            _release_cupy_dev_memory(cp, dev_id, do_gc=False, free_all_pinned=True)
            free_vram, _ = cp.cuda.runtime.memGetInfo()
            if free_vram >= (9 << 30):
                s3_ht_pow = 27
                max_s3_eff = min(int(max_s3), 44_000_000)
            elif free_vram >= (5 << 30):
                s3_ht_pow = 26
                max_s3_eff = min(int(max_s3), 28_000_000)
            else:
                s3_ht_pow = 25
                max_s3_eff = min(int(max_s3), 12_000_000)

            b_g = cp.asarray(np.ascontiguousarray(b_arr, dtype=np.uint64))
            s1_g = cp.asarray(np.ascontiguousarray(s1_arr, dtype=np.uint64)) if len(s1_arr) > 0 else cp.zeros(1, dtype=np.uint64)
            s2_g = cp.asarray(np.ascontiguousarray(s2_arr, dtype=np.uint64)) if len(s2_arr) > 0 else cp.zeros(1, dtype=np.uint64)
            tgt_g = cp.asarray(np.ascontiguousarray(targets_arr, dtype=np.uint64))
            gpu_objs.extend([b_g, s1_g, s2_g, tgt_g])

            n_b = int(len(b_arr))
            n_s1 = int(len(s1_arr))
            n_s2 = int(len(s2_arr))
            n_t = int(len(targets_arr))

            # Build low_ht (`2M` slots = 24 MB) covering B (0), S1 (1), S2 (2)
            low_pow = 21
            low_cap = 1 << low_pow
            low_mask = low_cap - 1
            low_keys_g = cp.zeros(low_cap, dtype=cp.uint64)
            low_meta_g = cp.full(low_cap, np.uint32(0xFFFFFFFF), dtype=cp.uint32)
            blk = 256
            if n_b > 0:
                kmap["k_rb_low_insert"](((n_b + blk - 1) // blk,), (blk,), (b_g, np.uint32(n_b), np.uint32(0), low_keys_g, low_meta_g, np.uint64(low_mask)))
            if n_s1 > 0:
                kmap["k_rb_low_insert"](((n_s1 + blk - 1) // blk,), (blk,), (s1_g, np.uint32(n_s1), np.uint32(1), low_keys_g, low_meta_g, np.uint64(low_mask)))
            if n_s2 > 0:
                kmap["k_rb_low_insert"](((n_s2 + blk - 1) // blk,), (blk,), (s2_g, np.uint32(n_s2), np.uint32(2), low_keys_g, low_meta_g, np.uint64(low_mask)))

            # Build S_3 (`S_1 o S_1` balanced + `S_2 o B` chains)
            s3_cap_ht = 1 << s3_ht_pow
            s3_mask = s3_cap_ht - 1
            s3_ht_keys_g = cp.zeros(s3_cap_ht, dtype=cp.uint64)
            s3_vals_g = cp.zeros(max_s3_eff, dtype=cp.uint64)
            s3_meta_g = cp.zeros(max_s3_eff, dtype=cp.uint32)
            s3_cnt_g = cp.zeros(1, dtype=cp.uint32)
            band_cnt_g = cp.zeros(65, dtype=cp.uint32)
            band_cap = max(250_000, max_s3_eff // 18)
            sqrt_hi_s3 = min(int(vl), 2 * math.isqrt(int(vl)) + (1 << 28)) if int(vl) >= (1 << 46) else int(vl)
            hi_cap_s3 = max(1, max_s3_eff // 4) if int(vl) >= (1 << 46) else max_s3_eff
            gpu_objs.extend([s3_vals_g, s3_meta_g])

            if n_s1 > 0:
                tot0 = n_s1 * n_s1
                grid0 = min(4096, max(128, (tot0 + blk - 1) // blk))
                kmap["k_rb_s3_insert"](
                    (grid0,), (blk,),
                    (np.uint32(0), s1_g, np.uint32(n_s1), s1_g, np.uint32(n_s1), np.uint64(vl),
                     low_keys_g, np.uint64(low_mask), s3_ht_keys_g, np.uint64(s3_mask),
                     s3_vals_g, s3_meta_g, s3_cnt_g, np.uint32(max_s3_eff), band_cnt_g, np.uint32(band_cap),
                     np.uint64(sqrt_hi_s3), np.uint32(hi_cap_s3)),
                )
            if n_s2 > 0 and n_b > 0:
                tot1 = n_s2 * n_b
                grid1 = min(4096, max(128, (tot1 + blk - 1) // blk))
                kmap["k_rb_s3_insert"](
                    (grid1,), (blk,),
                    (np.uint32(1), s2_g, np.uint32(n_s2), b_g, np.uint32(n_b), np.uint64(vl),
                     low_keys_g, np.uint64(low_mask), s3_ht_keys_g, np.uint64(s3_mask),
                     s3_vals_g, s3_meta_g, s3_cnt_g, np.uint32(max_s3_eff), band_cnt_g, np.uint32(band_cap),
                     np.uint64(sqrt_hi_s3), np.uint32(hi_cap_s3)),
                )
            n_s3_c3 = min(max_s3_eff, int(cp.asnumpy(s3_cnt_g)[0]))
            if int(vl) >= (1 << 46) and n_s3_c3 < (max_s3_eff // 2) and n_s2 > 0 and n_s1 > 0 and n_s2 <= (1 << 21):
                n_a2 = min(n_s2, 65536)
                n_b2 = min(n_s1, 2048)
                tot2 = n_a2 * n_b2
                grid2 = min(4096, max(128, (tot2 + blk - 1) // blk))
                kmap["k_rb_s3_insert"](
                    (grid2,), (blk,),
                    (np.uint32(2), s2_g, np.uint32(n_a2), s1_g, np.uint32(n_b2), np.uint64(vl),
                     low_keys_g, np.uint64(low_mask), s3_ht_keys_g, np.uint64(s3_mask),
                     s3_vals_g, s3_meta_g, s3_cnt_g, np.uint32(max_s3_eff), band_cnt_g, np.uint32(band_cap),
                     np.uint64(sqrt_hi_s3), np.uint32(hi_cap_s3)),
                )
            n_s3 = min(max_s3_eff, int(cp.asnumpy(s3_cnt_g)[0]))
            out["n_s3"] = n_s3
            out["n_s3_c3"] = n_s3_c3

            # Phase A lookups: `DivMod` (B + S1 + S2 + S3[sqrt/8..sqrt_hi] + S4) + `probe_s3_batch`
            if run_divmod and n_s3 > 0 and n_t > 0:
                s3_ht_idx_g = cp.full(s3_cap_ht, np.uint32(0xFFFFFFFF), dtype=cp.uint32)
                g_idx = min(4096, max(128, (n_s3 + blk - 1) // blk))
                kmap["k_rb_s3_index_ht"](
                    (g_idx,), (blk,),
                    (s3_vals_g, np.uint32(n_s3), s3_ht_keys_g, s3_ht_idx_g, np.uint64(s3_mask)),
                )
                if n_s3 > n_s3_c3:
                    g_m4 = min(4096, max(128, ((n_s3 - n_s3_c3) + blk - 1) // blk))
                    kmap["k_rb_s3_mark_c4"](
                        (g_m4,), (blk,),
                        (s3_vals_g, np.uint32(n_s3_c3), np.uint32(n_s3), s3_ht_keys_g, s3_ht_idx_g, np.uint64(s3_mask)),
                    )

                sqrt_lo_dm = max(2, math.isqrt(int(vl)) // 8) if int(vl) >= (1 << 46) else 2
                div_parts_v = []
                div_parts_c = []
                if int(s3_shard_id) == 0:
                    if n_b > 0:
                        div_parts_v.append(np.asarray(b_arr, dtype=np.uint64))
                        div_parts_c.append(np.zeros(n_b, dtype=np.uint8))
                    if n_s1 > 0:
                        div_parts_v.append(np.asarray(s1_arr, dtype=np.uint64))
                        div_parts_c.append(np.ones(n_s1, dtype=np.uint8))
                    if n_s2 > 0:
                        s2_np_dm = np.asarray(s2_arr, dtype=np.uint64)
                        if int(vl) >= (1 << 46):
                            s2_np_dm = s2_np_dm[(s2_np_dm >= np.uint64(sqrt_lo_dm)) & (s2_np_dm <= np.uint64(sqrt_hi_s3))]
                        if len(s2_np_dm) > 0:
                            div_parts_v.append(s2_np_dm)
                            div_parts_c.append(np.full(len(s2_np_dm), 2, dtype=np.uint8))
                div_v_lo = cp.asarray(np.concatenate(div_parts_v)) if div_parts_v else cp.zeros(0, dtype=cp.uint64)
                div_c_lo = cp.asarray(np.concatenate(div_parts_c)) if div_parts_c else cp.zeros(0, dtype=np.uint8)

                sc_dm = max(1, int(s3_shard_count))
                si_dm = max(0, min(sc_dm - 1, int(s3_shard_id)))
                max_s3_div = 2_000_000
                s3_c3_slice = s3_vals_g[:n_s3_c3] if n_s3_c3 > 0 else cp.zeros(0, dtype=cp.uint64)
                if len(s3_c3_slice) > 0 and int(vl) >= (1 << 46):
                    s3_c3_filt = s3_c3_slice[(s3_c3_slice >= np.uint64(sqrt_lo_dm)) & (s3_c3_slice <= np.uint64(sqrt_hi_s3))]
                else:
                    s3_c3_filt = s3_c3_slice
                s3_dm_c3 = s3_c3_filt[si_dm::sc_dm]
                s3_c4_slice = s3_vals_g[n_s3_c3:n_s3] if n_s3 > n_s3_c3 else cp.zeros(0, dtype=cp.uint64)
                s3_dm_c4 = s3_c4_slice[si_dm::sc_dm] if len(s3_c4_slice) > 0 else s3_c4_slice

                c3_cap = 1_200_000 if len(s3_dm_c4) > 0 else max_s3_div
                if int(len(s3_dm_c3)) > c3_cap:
                    stride_c3 = max(1, int(len(s3_dm_c3)) // c3_cap)
                    s3_dm_c3 = s3_dm_c3[::stride_c3][:c3_cap]
                c4_cap = max(0, max_s3_div - int(len(s3_dm_c3)))
                if int(len(s3_dm_c4)) > c4_cap and c4_cap > 0:
                    stride_c4 = max(1, int(len(s3_dm_c4)) // c4_cap)
                    s3_dm_c4 = s3_dm_c4[::stride_c4][:c4_cap]
                elif c4_cap <= 0:
                    s3_dm_c4 = cp.zeros(0, dtype=cp.uint64)

                n_s3_div = int(len(s3_dm_c3)) + int(len(s3_dm_c4))
                if n_s3_div > 0:
                    dv_cat = [div_v_lo]
                    dc_cat = [div_c_lo]
                    if len(s3_dm_c3) > 0:
                        dv_cat.append(s3_dm_c3)
                        dc_cat.append(cp.full(int(len(s3_dm_c3)), 3, dtype=np.uint8))
                    if len(s3_dm_c4) > 0:
                        dv_cat.append(s3_dm_c4)
                        dc_cat.append(cp.full(int(len(s3_dm_c4)), 4, dtype=np.uint8))
                    div_v_g = cp.concatenate(dv_cat)
                    div_c_g = cp.concatenate(dc_cat)
                else:
                    div_v_g = div_v_lo
                    div_c_g = div_c_lo
                del div_v_lo, div_c_lo, s3_c3_slice, s3_c3_filt, s3_dm_c3, s3_c4_slice, s3_dm_c4
                n_div = int(len(div_v_g))
                if n_div > 0:
                    max_dm = 32_768
                    k_dm_slots = 512 if (n_t * 512 <= max_dm) else (256 if (n_t * 256 <= max_dm) else 128)
                    dm_slots_tot = max(1, n_t * k_dm_slots)
                    eff_dm_cost = max(int(max_tot_cost), 12 if int(vl) >= (1 << 46) else int(max_tot_cost))
                    dm_best_pk_g = cp.full(dm_slots_tot, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=cp.uint64)
                    dm_cnt_g = cp.zeros(1, dtype=cp.uint32)
                    dm_meta_g = cp.zeros(max_dm, dtype=cp.uint64)
                    dm_d_g = cp.zeros(max_dm, dtype=cp.uint64)
                    dm_q_g = cp.zeros(max_dm, dtype=cp.uint64)
                    dm_r_g = cp.zeros(max_dm, dtype=cp.uint64)
                    dm_qa_g = cp.zeros(max_dm, dtype=cp.uint64)
                    dm_qb_g = cp.zeros(max_dm, dtype=cp.uint64)
                    dm_ra_g = cp.zeros(max_dm, dtype=cp.uint64)
                    dm_rb_g = cp.zeros(max_dm, dtype=cp.uint64)
                    tot_dm = n_t * n_div
                    kmap["k_rb_divmod_s3"](
                        ((tot_dm + blk - 1) // blk,), (blk,),
                        (tgt_g, np.uint32(n_t), div_v_g, div_c_g, np.uint32(n_div), np.uint64(vl),
                         np.uint64(sqrt_hi_s3), low_keys_g, low_meta_g, np.uint64(low_mask),
                         s3_ht_keys_g, s3_ht_idx_g, np.uint64(s3_mask),
                         np.uint32(eff_dm_cost), dm_best_pk_g, np.uint32(k_dm_slots)),
                    )
                n_ud = min(max_dm, int(cp.asnumpy(dm_cnt_g)[0])) if False else 0
                del dm_cnt_g
                # Gather packed `dm_best_pk` (ranked by atomicMin total_cost) and close S_3 d defs
                if True:
                    dm_cnt_g2 = cp.zeros(1, dtype=cp.uint32)
                    kmap["k_rb_divmod_collect"](
                        ((dm_slots_tot + blk - 1) // blk,), (blk,),
                        (dm_best_pk_g, np.uint32(n_t), np.uint32(k_dm_slots), tgt_g, div_v_g,
                         s3_ht_keys_g, s3_ht_idx_g, np.uint64(s3_mask), s3_meta_g,
                         b_g, s1_g, s2_g, dm_cnt_g2, np.uint32(max_dm),
                         dm_meta_g, dm_d_g, dm_q_g, dm_r_g, dm_qa_g, dm_qb_g, dm_ra_g, dm_rb_g),
                    )
                    del dm_best_pk_g
                    n_dm = min(max_dm, int(cp.asnumpy(dm_cnt_g2)[0]))
                    if n_dm > 0:
                        dm_m_h = cp.asnumpy(dm_meta_g[:n_dm])
                        dm_ord = np.argsort(dm_m_h >> np.uint64(60), kind="stable")
                        out["dm_hits"] = (
                            dm_m_h[dm_ord],
                            cp.asnumpy(dm_d_g[:n_dm])[dm_ord],
                            cp.asnumpy(dm_q_g[:n_dm])[dm_ord],
                            cp.asnumpy(dm_r_g[:n_dm])[dm_ord],
                            cp.asnumpy(dm_qa_g[:n_dm])[dm_ord],
                            cp.asnumpy(dm_qb_g[:n_dm])[dm_ord],
                            cp.asnumpy(dm_ra_g[:n_dm])[dm_ord],
                            cp.asnumpy(dm_rb_g[:n_dm])[dm_ord],
                        )
                        if n_s3_div > 0:
                            uniq_d_g = cp.unique(dm_d_g[:n_dm])
                            n_ud = int(len(uniq_d_g))
                            if n_ud > 0:
                                max_ud_h = min(65_536, max(1024, n_ud))
                                ud_cnt_g = cp.zeros(1, dtype=cp.uint32)
                                ud_cidx_g = cp.zeros(max_ud_h, dtype=cp.uint32)
                                ud_a_g = cp.zeros(max_ud_h, dtype=cp.uint64)
                                ud_op_g = cp.zeros(max_ud_h, dtype=cp.uint8)
                                ud_b_g = cp.zeros(max_ud_h, dtype=cp.uint64)
                                kmap["k_rb_probe_s3_batch"](
                                    ((n_ud + blk - 1) // blk,), (blk,),
                                    (uniq_d_g, np.uint32(n_ud), s3_ht_keys_g, s3_ht_idx_g, np.uint64(s3_mask),
                                     s3_meta_g, b_g, s1_g, s2_g, ud_cnt_g, np.uint32(max_ud_h),
                                     ud_cidx_g, ud_a_g, ud_op_g, ud_b_g),
                                )
                                n_udh = min(max_ud_h, int(cp.asnumpy(ud_cnt_g)[0]))
                                if n_udh > 0:
                                    ud_h = cp.asnumpy(uniq_d_g)
                                    ci_h = cp.asnumpy(ud_cidx_g[:n_udh])
                                    ua_h = cp.asnumpy(ud_a_g[:n_udh])
                                    uop_h = cp.asnumpy(ud_op_g[:n_udh])
                                    ub_h = cp.asnumpy(ud_b_g[:n_udh])
                                    out["d_s3_defs"] = {
                                        int(ud_h[int(ci_h[ui])]): (int(ua_h[ui]), int(uop_h[ui]), int(ub_h[ui]))
                                        for ui in range(n_udh)
                                        if int(ci_h[ui]) < n_ud
                                    }
                                del ud_cnt_g, ud_cidx_g, ud_a_g, ud_op_g, ud_b_g
                            del uniq_d_g
                    del div_v_g, div_c_g, dm_cnt_g2, dm_meta_g, dm_d_g, dm_q_g, dm_r_g, dm_qa_g, dm_qb_g, dm_ra_g, dm_rb_g

                if s3_probe_q is not None and len(s3_probe_q) > 0:
                    sq_arr_g = cp.asarray(np.ascontiguousarray(s3_probe_q, dtype=np.uint64))
                    n_sq = int(len(s3_probe_q))
                    max_sq_h = min(131_072, max(1024, n_sq))
                    sq_cnt_g = cp.zeros(1, dtype=cp.uint32)
                    sq_cidx_g = cp.zeros(max_sq_h, dtype=cp.uint32)
                    sq_a_g = cp.zeros(max_sq_h, dtype=cp.uint64)
                    sq_op_g = cp.zeros(max_sq_h, dtype=cp.uint8)
                    sq_b_g = cp.zeros(max_sq_h, dtype=cp.uint64)
                    kmap["k_rb_probe_s3_batch"](
                        ((n_sq + blk - 1) // blk,), (blk,),
                        (sq_arr_g, np.uint32(n_sq), s3_ht_keys_g, s3_ht_idx_g, np.uint64(s3_mask),
                         s3_meta_g, b_g, s1_g, s2_g, sq_cnt_g, np.uint32(max_sq_h),
                         sq_cidx_g, sq_a_g, sq_op_g, sq_b_g),
                    )
                    n_sq_h = min(max_sq_h, int(cp.asnumpy(sq_cnt_g)[0]))
                    if n_sq_h > 0:
                        out["s3_probe_hits"] = (
                            cp.asnumpy(sq_cidx_g[:n_sq_h]),
                            cp.asnumpy(sq_a_g[:n_sq_h]),
                            cp.asnumpy(sq_op_g[:n_sq_h]),
                            cp.asnumpy(sq_b_g[:n_sq_h]),
                        )
                    del sq_arr_g, sq_cnt_g, sq_cidx_g, sq_a_g, sq_op_g, sq_b_g
                del s3_ht_idx_g

            # Explicitly release Phase-A hash tables BEFORE allocating Bloom64 & b_ht
            del s3_ht_keys_g, band_cnt_g, s3_cnt_g, low_keys_g, low_meta_g
            _release_cupy_dev_memory(cp, dev_id, do_gc=False, free_all_pinned=True)

            # Phase B: Exact L2-Resident HT (MID-40B-PEEL, <= 3.0 MB read-hot) OR Blocked-Bloom64(k=8) + b_ht
            free_vram2, _ = cp.cuda.runtime.memGetInfo()
            base_b = int(len(bcone_vals))
            est_b = base_b + (2 * n_t * n_s2 if include_s2_bcone else 0)
            use_l2_exact = bool(exact_l2_ht and base_b <= 120_000) or (est_b <= 96_000)
            if use_l2_exact:
                s2_bc_cap = min(n_s2, 1600) if exact_l2_ht else n_s2
                est_l2 = base_b + (2 * n_t * s2_bc_cap if include_s2_bcone else 0)
                b_ht_pow = max(13, min(18, max(1, est_l2 * 2 - 1).bit_length()))
                b_ht_cap = 1 << b_ht_pow
                b_ht_mask = b_ht_cap - 1
                bloom_cap = 1
                bloom_mask = 0
            else:
                b_ht_pow = 26 if (est_b > 17_000_000 and free_vram2 >= (3_500 << 20)) else 25
                b_ht_cap = 1 << b_ht_pow
                b_ht_mask = b_ht_cap - 1
                bloom_pow = 26
                bloom_cap = 1 << bloom_pow
                bloom_mask = bloom_cap - 1

            bloom64_g = cp.zeros(bloom_cap, dtype=cp.uint64)
            b_ht_keys_g = cp.zeros(b_ht_cap, dtype=cp.uint64)
            b_ht_bcost_g = cp.full(b_ht_cap, np.uint32(255), dtype=cp.uint32)
            ht_best_hit_g = cp.full(b_ht_cap, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=cp.uint64)
            gpu_objs.extend([bloom64_g, b_ht_keys_g, b_ht_bcost_g, ht_best_hit_g])

            if len(bcone_vals) > 0:
                bcv_g = cp.asarray(np.ascontiguousarray(bcone_vals, dtype=np.uint64))
                bcc_g = cp.asarray(np.ascontiguousarray(bcone_bcost, dtype=np.uint8))
                n_bc = int(len(bcone_vals))
                g_bc = min(4096, max(128, (n_bc + blk - 1) // blk))
                kmap["k_rb_bcone_insert"](
                    (g_bc,), (blk,),
                    (bcv_g, bcc_g, np.uint32(n_bc), bloom64_g, np.uint64(bloom_mask),
                     b_ht_keys_g, b_ht_bcost_g, np.uint64(b_ht_mask)),
                )
                del bcv_g, bcc_g

            if include_s2_bcone and n_t > 0 and n_s2 > 0:
                if use_l2_exact:
                    room = max(0, (b_ht_cap // 2) - base_b)
                    s2_for_bc = min(n_s2, room // max(1, 2 * n_t))
                else:
                    s2_for_bc = n_s2 if b_ht_pow >= 26 else min(n_s2, max(1, (20_000_000 - base_b) // max(1, 2 * n_t)))
                if s2_for_bc > 0:
                    tot_s2bc = n_t * s2_for_bc
                    g_s2bc = min(4096, max(128, (tot_s2bc + blk - 1) // blk))
                    kmap["k_rb_bcone_s2"](
                        (g_s2bc,), (blk,),
                        (tgt_g, np.uint32(n_t), s2_g, np.uint32(s2_for_bc), np.uint64(vl),
                         bloom64_g, np.uint64(bloom_mask), b_ht_keys_g, b_ht_bcost_g, np.uint64(b_ht_mask)),
                    )

            # Direct probes (B, S_1, S_2, S_3) ensure lower forward cost wins `atomicMin` cleanly
            if n_b > 0 and s3_shard_id == 0:
                kmap["k_rb_probe_direct"](
                    (max(1, (n_b + blk - 1) // blk),), (blk,),
                    (b_g, np.uint32(n_b), np.uint32(0), np.uint32(max_tot_cost),
                     bloom64_g, np.uint64(bloom_mask), b_ht_keys_g, b_ht_bcost_g, np.uint64(b_ht_mask), ht_best_hit_g),
                )
            if n_s1 > 0 and s3_shard_id == 0:
                g_s1p = min(2048, max(1, (n_s1 + blk - 1) // blk))
                kmap["k_rb_probe_direct"](
                    (g_s1p,), (blk,),
                    (s1_g, np.uint32(n_s1), np.uint32(1), np.uint32(max_tot_cost),
                     bloom64_g, np.uint64(bloom_mask), b_ht_keys_g, b_ht_bcost_g, np.uint64(b_ht_mask), ht_best_hit_g),
                )
            if n_s2 > 0 and s3_shard_id == 0:
                g_s2p = min(4096, max(128, (n_s2 + blk - 1) // blk))
                kmap["k_rb_probe_direct"](
                    (g_s2p,), (blk,),
                    (s2_g, np.uint32(n_s2), np.uint32(2), np.uint32(max_tot_cost),
                     bloom64_g, np.uint64(bloom_mask), b_ht_keys_g, b_ht_bcost_g, np.uint64(b_ht_mask), ht_best_hit_g),
                )
            if n_s3_c3 > 0 and s3_shard_id == 0:
                g_s3p = min(4096, max(128, (n_s3_c3 + blk - 1) // blk))
                kmap["k_rb_probe_direct"](
                    (g_s3p,), (blk,),
                    (s3_vals_g, np.uint32(n_s3_c3), np.uint32(3), np.uint32(max_tot_cost),
                     bloom64_g, np.uint64(bloom_mask), b_ht_keys_g, b_ht_bcost_g, np.uint64(b_ht_mask), ht_best_hit_g),
                )

            # Symmetric sharded Dual-T4 Streaming: `S_3[shard] o B` + `S_2[shard] o S_1`
            sc = max(1, int(s3_shard_count))
            si = max(0, min(sc - 1, int(s3_shard_id)))
            s3_lo = (n_s3_c3 * si) // sc
            s3_hi = (n_s3_c3 * (si + 1)) // sc
            if s3_hi > s3_lo and n_b > 0:
                tot_s3b = (s3_hi - s3_lo) * n_b
                g_s3b = min(4096, max(256, (tot_s3b + blk - 1) // blk))
                kmap["k_rb_stream_pairs"](
                    (g_s3b,), (blk,),
                    (s3_vals_g, np.uint32(s3_lo), np.uint32(s3_hi), b_g, np.uint32(n_b),
                     np.uint32(4), np.uint32(1), np.uint32(max_tot_cost), np.uint64(vl),
                     bloom64_g, np.uint64(bloom_mask), b_ht_keys_g, b_ht_bcost_g, np.uint64(b_ht_mask), ht_best_hit_g),
                )

            s2_lo = (n_s2 * si) // sc
            s2_hi = (n_s2 * (si + 1)) // sc
            if s2_hi > s2_lo and n_s1 > 0:
                tot_s21 = (s2_hi - s2_lo) * n_s1
                g_s21 = min(4096, max(256, (tot_s21 + blk - 1) // blk))
                kmap["k_rb_stream_pairs"](
                    (g_s21,), (blk,),
                    (s2_g, np.uint32(s2_lo), np.uint32(s2_hi), s1_g, np.uint32(n_s1),
                     np.uint32(4), np.uint32(2), np.uint32(max_tot_cost), np.uint64(vl),
                     bloom64_g, np.uint64(bloom_mask), b_ht_keys_g, b_ht_bcost_g, np.uint64(b_ht_mask), ht_best_hit_g),
                )

            # Collect & resolve winners on-GPU (`< 12 MB` back to host)
            max_hits = 262_144
            hit_cnt_g = cp.zeros(1, dtype=cp.uint32)
            out_q_g = cp.zeros(max_hits, dtype=cp.uint64)
            out_meta_g = cp.zeros(max_hits, dtype=cp.uint64)
            out_a1_g = cp.zeros(max_hits, dtype=cp.uint64)
            out_b1_g = cp.zeros(max_hits, dtype=cp.uint64)
            out_a0_g = cp.zeros(max_hits, dtype=cp.uint64)
            out_op0_g = cp.zeros(max_hits, dtype=cp.uint8)
            out_b0_g = cp.zeros(max_hits, dtype=cp.uint64)
            gpu_objs.extend([hit_cnt_g, out_q_g, out_meta_g, out_a1_g, out_b1_g, out_a0_g, out_op0_g, out_b0_g])

            kmap["k_rb_collect_hits"](
                (4096,), (blk,),
                (b_ht_keys_g, ht_best_hit_g, np.uint64(b_ht_cap), b_g, s1_g, s2_g, s3_vals_g, s3_meta_g,
                 hit_cnt_g, np.uint32(max_hits), out_q_g, out_meta_g, out_a1_g, out_b1_g, out_a0_g, out_op0_g, out_b0_g),
            )
            n_hits = min(max_hits, int(cp.asnumpy(hit_cnt_g)[0]))
            if n_hits > 0:
                out["stream_hits"] = (
                    cp.asnumpy(out_q_g[:n_hits]),
                    cp.asnumpy(out_meta_g[:n_hits]),
                    cp.asnumpy(out_a1_g[:n_hits]),
                    cp.asnumpy(out_b1_g[:n_hits]),
                    cp.asnumpy(out_a0_g[:n_hits]),
                    cp.asnumpy(out_op0_g[:n_hits]),
                    cp.asnumpy(out_b0_g[:n_hits]),
                )
        finally:
            for obj in gpu_objs:
                try:
                    del obj
                except Exception:
                    pass
            gpu_objs.clear()
            _release_cupy_dev_memory(cp, dev_id, do_gc=True, free_all_pinned=True)
    return out


def _rb_smitm_dispatch_gpu_wave(payload_common: dict, *, multi_gpu: bool = True) -> list[dict]:
    """
    Dispatch RB-SMitM wave onto BOTH GPUs concurrently (`GPU0` & `GPU1`) when idle pair is free,
    otherwise fall back safely to single-GPU RPC or local CuPy without deadlocking.
    """
    if _GPU_RPC_CLIENT is not None and not _GPU_SERVER_LOCAL:
        slot_id, req_qs, reply_qs, n_gpus, busy_arr = _GPU_RPC_CLIENT
        use_pair = bool(multi_gpu) and n_gpus >= 2 and len(req_qs) >= 2 and len(reply_qs) >= 2 and is_gpu_pair_idle()
        if use_pair:
            if busy_arr is not None:
                try:
                    with busy_arr.get_lock():
                        busy_arr[0] = int(busy_arr[0]) + 1
                        busy_arr[1] = int(busy_arr[1]) + 1
                except Exception:
                    pass
            p0 = dict(payload_common, s3_shard_id=0, s3_shard_count=2, run_divmod=True)
            p1 = dict(payload_common, s3_shard_id=1, s3_shard_count=2, run_divmod=True)
            try:
                req_qs[0].put((int(slot_id), 0, "rb_smitm_wave", p0))
                req_qs[1].put((int(slot_id), 1, "rb_smitm_wave", p1))
                out0, st0 = _rpc_q_get(reply_qs[0], timeout_s=300.0)
                out1, st1 = _rpc_q_get(reply_qs[1], timeout_s=300.0)
                merge_gpu_peak_stats(st0)
                merge_gpu_peak_stats(st1)
                res_l: list[dict] = []
                for ov in (out0, out1):
                    if isinstance(ov, dict):
                        res_l.append(ov)
                return res_l
            except Exception as exc_p:
                if busy_arr is not None:
                    try:
                        with busy_arr.get_lock():
                            busy_arr[0] = max(0, int(busy_arr[0]) - 1)
                            busy_arr[1] = max(0, int(busy_arr[1]) - 1)
                    except Exception:
                        pass
                diag_warn("rb_smitm_pair_rpc", f"Dual-T4 RB-SMitM pair RPC fallback: {exc_p!r}", exc_p)
        p_single = dict(payload_common, s3_shard_id=0, s3_shard_count=1, run_divmod=True)
        out_s, st_s = _gpu_rpc_call("rb_smitm_wave", p_single, prefer_free_vram=True)
        merge_gpu_peak_stats(st_s)
        return [out_s] if isinstance(out_s, dict) else []

    out_loc = _rb_smitm_gpu_wave_exec(
        payload_common["b_arr"], payload_common["s1_arr"], payload_common["s2_arr"],
        payload_common["targets_arr"], int(payload_common["vl"]),
        payload_common["bcone_vals"], payload_common["bcone_bcost"],
        s3_probe_q=payload_common.get("s3_probe_q"),
        s3_shard_id=0, s3_shard_count=1, run_divmod=True,
        max_s3=int(payload_common.get("max_s3", 44_000_000)),
        max_tot_cost=int(payload_common.get("max_tot_cost", 7)),
        include_s2_bcone=bool(payload_common.get("include_s2_bcone", True)),
        exact_l2_ht=bool(payload_common.get("exact_l2_ht", False)),
    )
    return [out_loc]


def _select_rb_basis(
    puzzle: Puzzle,
    *,
    max_basis_deps: int = 40,
    seed_prog: Optional[list[Instruction]] = None,
    extra_basis: Optional[list[int]] = None,
    fixed_defs: Optional[dict[int, tuple[str, int, int]]] = None,
    forced_roots: Optional[list[int]] = None,
    target_focus: Optional[list[int]] = None,
) -> tuple[list[int], dict[int, tuple[str, int, int]]]:
    """
    Build a strictly acyclic closed-DAG Resident Basis `B` (`|deps(B)| <= max_basis_deps`)
    working uniformly for 1..6 seeds, maximizing multi-scale bit-band diversity.
    """
    vl = int(puzzle.value_limit)
    seeds_set = {s for s in puzzle.seeds if 0 < s <= vl}
    raw_tgts = target_focus if target_focus is not None else puzzle.targets
    targets = [t for t in raw_tgts if t not in seeds_set]
    b_defs: dict[int, tuple[str, int, int]] = {}
    b_set: set[int] = set(seeds_set)

    # On >=46b puzzles, concentrate 34..36/40 basis registers inside [1, 2*isqrt(vl)] so GPU S_2/S_3
    # band focus receives rich 1..16b multipliers and 16..31b anchors (at most 4..6 registers > 31b).
    is_hi_vl = vl >= (1 << 46)
    focus_hi_b = min(vl, 2 * math.isqrt(vl)) if is_hi_vl else vl
    hi_cap_b = (min(5, max(1, max_basis_deps - 35)) if max_basis_deps >= 40 else max(1, max_basis_deps // 8)) if is_hi_vl else max_basis_deps

    def _hi_cnt() -> int:
        return sum(1 for v in b_set if v > focus_hi_b) if is_hi_vl else 0

    if fixed_defs:
        rem = {k: v for k, v in fixed_defs.items() if k not in seeds_set and 0 < k <= vl}
        prog = True
        while rem and prog and len(b_set) < max_basis_deps:
            prog = False
            for rv, (op, a, b) in sorted(rem.items(), key=lambda it: (0 if it[0] <= focus_hi_b else 1, it[0].bit_length())):
                if is_hi_vl and rv > focus_hi_b and _hi_cnt() >= hi_cap_b:
                    continue
                if a in b_set and b in b_set and apply_op(op, a, b, vl) == rv:
                    b_defs[rv] = (op, a, b)
                    b_set.add(rv)
                    del rem[rv]
                    prog = True
                    if len(b_set) >= max_basis_deps:
                        break

    pool_defs: dict[int, tuple[str, int, int]] = {}
    if seed_prog:
        from src.sa_engine import extract_program_defs
        try:
            sd = extract_program_defs(puzzle, seed_prog)
            if sd:
                for k, (op, a, b) in sd.items():
                    if apply_op(op, a, b, vl) == k:
                        pool_defs[k] = (op, a, b)
        except Exception:
            pass

    def _closure_cost(val: int, dmap: dict[int, tuple[str, int, int]]) -> Optional[list[tuple[int, str, int, int]]]:
        if val in b_set:
            return []
        stk: list[tuple[int, int]] = [(val, 0)]
        vis: set[int] = set()
        order: list[tuple[int, str, int, int]] = []
        while stk:
            v, ph = stk.pop()
            if v in b_set or v in vis:
                continue
            if ph == 0:
                spec = dmap.get(v)
                if spec is None:
                    return None
                op, a, b = spec
                if apply_op(op, a, b, vl) != v:
                    return None
                stk.append((v, 1))
                if a not in b_set and a not in vis:
                    stk.append((a, 0))
                if b not in b_set and b != a and b not in vis:
                    stk.append((b, 0))
            else:
                op, a, b = dmap[v]
                vis.add(v)
                order.append((v, op, a, b))
        return order

    def _try_add(val: int, dmap: dict[int, tuple[str, int, int]]) -> bool:
        cl = _closure_cost(val, dmap)
        if cl is None or len(b_set) + len(cl) > max_basis_deps:
            return False
        if is_hi_vl:
            new_hi = sum(1 for rv, _, _, _ in cl if rv not in b_set and rv > focus_hi_b)
            if _hi_cnt() + new_hi > hi_cap_b:
                return False
        for rv, op, a, b in cl:
            if rv not in b_set:
                b_defs[rv] = (op, a, b)
                b_set.add(rv)
        return True

    # Ensure `1` and small constants exist cleanly for 1-seed / narrow-seed puzzles (`0183`)
    if len(b_set) < max_basis_deps and seeds_set:
        s0 = min(seeds_set)
        if 1 not in b_set and apply_op("/", s0, s0, vl) == 1:
            b_defs[1] = ("/", s0, s0)
            b_set.add(1)
        if 2 not in b_set and 1 in b_set and apply_op("+", 1, 1, vl) == 2:
            b_defs[2] = ("+", 1, 1)
            b_set.add(2)
        if 3 not in b_set and 1 in b_set and 2 in b_set and apply_op("+", 2, 1, vl) == 3:
            b_defs[3] = ("+", 2, 1)
            b_set.add(3)

    if forced_roots and pool_defs:
        for fr in sorted(forced_roots, key=lambda v: (0 if v <= focus_hi_b else 1, v.bit_length())):
            if len(b_set) >= max_basis_deps:
                break
            _try_add(fr, pool_defs)

    with Mitm2Context(sorted(b_set), vl, max_nodes=240_000) as mc:
        cand_targets: list[tuple[int, int]] = []
        if is_hi_vl:
            for p in (5, 7, 11, 13):
                if p <= vl and p not in b_set:
                    cand_targets.append((0, p))
            if extra_basis:
                for eb in extra_basis[:10]:
                    if 0 < eb <= focus_hi_b and eb not in b_set:
                        cand_targets.append((1, eb))
            for tv in targets[:12]:
                for sh in (32, 36, 40):
                    pv = tv >> sh
                    if 16 <= pv <= focus_hi_b and pv not in b_set:
                        cand_targets.append((2, pv))
            if extra_basis:
                for eb in extra_basis[:6]:
                    if focus_hi_b < eb <= vl and eb not in b_set:
                        cand_targets.append((3, eb))
        else:
            if extra_basis:
                for eb in extra_basis[:24]:
                    if 0 < eb <= vl and eb not in b_set:
                        cand_targets.append((0, eb))
            for tv in targets[:16]:
                for sh in (32, 36, 40, 24):
                    pv = tv >> sh
                    if 16 <= pv <= vl and pv not in b_set:
                        cand_targets.append((1, pv))
            for p in (5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 43, 53, 61, 64, 128, 256, 1024, 65536):
                if p <= vl and p not in b_set:
                    cand_targets.append((2, p))
        for _, cv in cand_targets:
            cand_lim = min(14, max_basis_deps - hi_cap_b - 8) if is_hi_vl else (max_basis_deps - 8)
            if len(b_set) >= cand_lim:
                break
            steps = mc.solve_target(cv, max_steps=3, allow_anchor=False)
            lim_c = min(16, max_basis_deps - hi_cap_b) if is_hi_vl else (max_basis_deps - 4)
            if steps and len(b_set) + len(steps) <= lim_c:
                new_hi = sum(1 for _, _, _, rv in steps if rv not in b_set and rv > focus_hi_b) if is_hi_vl else 0
                if is_hi_vl and (_hi_cnt() + new_hi > hi_cap_b):
                    continue
                for op, a, b, rv in steps:
                    if rv not in b_set and a in b_set and b in b_set and len(b_set) < max_basis_deps:
                        b_defs[rv] = (op, a, b)
                        b_set.add(rv)

    def _bucket(v: int) -> int:
        bl = v.bit_length()
        if is_hi_vl:
            if bl <= 8: return 0
            if bl <= 16: return 1
            if bl <= 24: return 2
            if v <= focus_hi_b: return 3
            return 4
        if bl <= 8: return 0
        if bl <= 16: return 1
        if bl <= 26: return 2
        if bl <= 38: return 3
        if bl <= 49: return 4
        return 5

    lo_cap_b = max(1, max_basis_deps - hi_cap_b) if is_hi_vl else max_basis_deps
    # Balanced target quotas for >=46b (`40` basis): `[5 (1..8b), 9 (9..16b), 10 (17..24b), 11 (25b..2*isqrt), 5 (>31b)]`
    if is_hi_vl:
        q0 = min(6, max(2, lo_cap_b // 7))
        q1 = min(10, max(4, (lo_cap_b * 9) // 35))
        q2 = max(4, (lo_cap_b * 10) // 35)
        q3 = max(3, lo_cap_b - q0 - q1 - q2)
        target_bk = [q0, q1, q2, q3, hi_cap_b, 0]
    else:
        target_bk = [max(2, max_basis_deps // 6)] * 6

    max_no_prog = 0
    while len(b_set) < max_basis_deps and max_no_prog < 4:
        b_counts = [0] * 6
        for bv in b_set:
            b_counts[_bucket(bv)] += 1
        cur_hi = _hi_cnt() if is_hi_vl else 0
        cur_lo = len(b_set) - cur_hi
        want_hi_now = is_hi_vl and (cur_lo >= lo_cap_b) and (cur_hi < hi_cap_b) and (max_no_prog == 0)
        cur_list = sorted(b_set)
        cands_step: list[tuple[int, int, str, int, int, int]] = []
        n_c = len(cur_list)
        for i in range(n_c):
            a = cur_list[i]
            for j in range(i, n_c):
                b = cur_list[j]
                for op in ("+", "*", "-", "/"):
                    pairs_o = ((a, b), (b, a)) if (op in ("-", "/") and a != b) else ((a, b),)
                    for x, y in pairs_o:
                        rv = apply_op(op, x, y, vl)
                        if rv is None or rv <= 0 or rv in b_set:
                            continue
                        if is_hi_vl:
                            if rv > focus_hi_b:
                                if cur_hi >= hi_cap_b or (cur_lo < lo_cap_b and max_no_prog == 0):
                                    continue
                            elif want_hi_now:
                                continue
                        bk = _bucket(rv)
                        odd_bon = 0 if (rv & 1) else 1
                        if is_hi_vl:
                            deficit = max(0, target_bk[bk] - b_counts[bk])
                            overfill = max(0, b_counts[bk] - target_bk[bk])
                            score = -180 * deficit + 400 * overfill + b_counts[bk] * 30 + odd_bon * 5 - min(14, rv.bit_length() // 4)
                        else:
                            score = b_counts[bk] * 100 + odd_bon * 5 - min(12, rv.bit_length() // 5)
                        cands_step.append((score, rv.bit_length(), op, x, y, rv))
        if not cands_step:
            max_no_prog += 1
            continue
        cands_step.sort(key=lambda it: (it[0], -it[1], it[5]))
        added = 0
        picked_bk: set[int] = set()
        step_cap = 2 if is_hi_vl else 4
        for _, _, op, x, y, rv in cands_step:
            if len(b_set) >= max_basis_deps:
                break
            if is_hi_vl:
                cur_hi_now = _hi_cnt()
                cur_lo_now = len(b_set) - cur_hi_now
                if rv > focus_hi_b and cur_hi_now >= hi_cap_b:
                    continue
                if rv <= focus_hi_b and cur_lo_now >= lo_cap_b and cur_hi_now < hi_cap_b and max_no_prog == 0:
                    continue
            bk = _bucket(rv)
            if not want_hi_now and bk in picked_bk and len(picked_bk) < 3:
                continue
            b_defs[rv] = (op, x, y)
            b_set.add(rv)
            picked_bk.add(bk)
            added += 1
            if added >= step_cap:
                break
        if added == 0:
            max_no_prog += 1
        else:
            max_no_prog = 0

    b_ordered = sorted(seeds_set) + sorted(b_set - seeds_set)
    return b_ordered[:max_basis_deps], b_defs


def _rb_smitm_exec_wave_on_targets(
    lib,
    vl: int,
    seeds_set: set[int],
    b_list: list[int],
    b_defs: dict[int, tuple[str, int, int]],
    wave_targets: list[int],
    *,
    eff_max_s2: int,
    max_s3: int,
    eff_thr: int,
    mid40_l2_ht: bool,
    multi_gpu: bool,
    max_tot_cost: int = 7,
    use_fallback_4: bool = False,
    max_shift_s1: int = 80,
    max_ms_rho: int = 1500,
    target_best_recipes: Optional[dict[int, list[tuple[int, tuple[tuple[str, int, int, int], ...]]]]] = None,
    seen_t_sigs: Optional[dict[int, set[tuple[tuple[str, int, int, int], ...]]]] = None,
    basis_hit_counts: Optional[Counter[int]] = None,
) -> tuple[dict[int, int], dict[int, list[tuple[int, tuple[tuple[str, int, int, int], ...]]]]]:
    """
    Execute one C++ Stage-1 sieve + Dual-T4/Single-T4 RB-SMitM wave (`S_3 o B` + `S_2 o S_1` + DivMod)
    on `wave_targets` over `b_list`, returning `(min_hit_cost, step_recipes_by_target)`.
    """
    import numpy as np  # type: ignore

    n_b = len(b_list)
    n_t = len(wave_targets)
    if n_b == 0 or n_t == 0:
        return {}, {}
    b_c = (ctypes.c_uint64 * n_b)(*b_list)
    t_c = (ctypes.c_uint64 * n_t)(*wave_targets)
    ctx_h = lib.rb_smitm_create(
        b_c, n_b, t_c, n_t, ctypes.c_uint64(vl),
        ctypes.c_uint32(eff_max_s2), int(eff_thr), int(max_shift_s1), int(max_ms_rho),
    )
    if not ctx_h:
        return {}, {}
    step_recipes: dict[int, list[tuple[int, tuple[tuple[str, int, int, int], ...]]]] = defaultdict(list)
    step_seen: dict[int, set[tuple[tuple[str, int, int, int], ...]]] = defaultdict(set)
    try:
        cnts = (ctypes.c_uint32 * 6)()
        lib.rb_smitm_counts(ctx_h, cnts)
        n_s1, n_s2, n_bc, n_bc4, n_dir, n_s3c = [int(cnts[i]) for i in range(6)]

        s1_v = np.empty(max(1, n_s1), dtype=np.uint64)
        s1_m = np.empty(max(1, n_s1), dtype=np.uint32)
        s2_v = np.empty(max(1, n_s2), dtype=np.uint64)
        s2_m = np.empty(max(1, n_s2), dtype=np.uint32)
        bc_v = np.empty(max(1, n_bc), dtype=np.uint64)
        bc_c = np.empty(max(1, n_bc), dtype=np.uint8)
        bc4_v = np.empty(max(1, n_bc4), dtype=np.uint64)

        lib.rb_smitm_copy_tables(
            ctx_h,
            s1_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n_s1 > 0 else None,
            s1_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if n_s1 > 0 else None,
            s2_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n_s2 > 0 else None,
            s2_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if n_s2 > 0 else None,
            bc_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n_bc > 0 else None,
            bc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if n_bc > 0 else None,
            bc4_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n_bc4 > 0 else None,
        )

        dm_d = np.empty(max(1, n_dir), dtype=np.uint64)
        dm_q = np.empty(max(1, n_dir), dtype=np.uint64)
        dm_s = np.empty(max(1, n_dir), dtype=np.uint64)
        dm_ti = np.empty(max(1, n_dir), dtype=np.uint16)
        dm_md = np.empty(max(1, n_dir), dtype=np.uint8)
        dm_cs = np.empty(max(1, n_dir), dtype=np.uint8)
        s3_q = np.empty(max(1, n_s3c), dtype=np.uint64)
        s3_d = np.empty(max(1, n_s3c), dtype=np.uint64)
        s3_s = np.empty(max(1, n_s3c), dtype=np.uint64)
        s3_ti = np.empty(max(1, n_s3c), dtype=np.uint16)
        s3_md = np.empty(max(1, n_s3c), dtype=np.uint8)
        s3_bc = np.empty(max(1, n_s3c), dtype=np.uint8)
        if n_dir > 0 or n_s3c > 0:
            lib.rb_smitm_copy_direct_and_s3_cands(
                ctx_h,
                dm_d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                dm_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                dm_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                dm_ti.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                dm_md.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                dm_cs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                s3_q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                s3_d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                s3_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                s3_ti.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                s3_md.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                s3_bc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )

        b_set = set(b_list)
        low_val_edge: dict[int, list[tuple[str, int, int, int]]] = {}
        for i in range(n_s1):
            sv = int(s1_v[i])
            m = int(s1_m[i])
            op_c = (m >> 16) & 0xF
            bi = (m >> 8) & 0xFF
            bj = m & 0xFF
            ed = _rb_decode_op6(op_c, b_list[bi], b_list[bj], vl)
            if ed is not None and ed[3] == sv:
                low_val_edge[sv] = [ed]
        for i in range(n_s2):
            sv = int(s2_v[i])
            m = int(s2_m[i])
            si = (m >> 9)
            bi = (m >> 3) & 0x3F
            op_c = m & 7
            a_v = int(s1_v[si])
            b_v = b_list[bi]
            ed = _rb_decode_op6(op_c, a_v, b_v, vl)
            if ed is not None and ed[3] == sv:
                eds: list[tuple[str, int, int, int]] = []
                if a_v in low_val_edge:
                    eds.extend(low_val_edge[a_v])
                eds.append(ed)
                low_val_edge[sv] = eds

        def _trace_low(v: int) -> Optional[list[tuple[str, int, int, int]]]:
            if v in b_set:
                return []
            return low_val_edge.get(v)

        min_hit_cost: dict[int, int] = {}

        def _record_target_edges(t_val: int, raw_edges: list[tuple[str, int, int, int]]) -> None:
            clean: list[tuple[str, int, int, int]] = []
            seen_res: set[int] = set(b_set)
            for op, a, b, rv in raw_edges:
                if rv in seeds_set or rv in seen_res:
                    continue
                if apply_op(op, a, b, vl) != rv:
                    return
                clean.append((op, a, b, rv))
                seen_res.add(rv)
            if not clean or t_val not in seen_res:
                return
            marg_c = len(clean)
            sig = tuple(sorted(set(clean)))
            if basis_hit_counts is not None:
                for _, aa, bb, _ in clean:
                    if aa in b_set:
                        basis_hit_counts[aa] += 1
                    if bb in b_set and bb != aa:
                        basis_hit_counts[bb] += 1
            if sig not in step_seen[t_val]:
                step_seen[t_val].add(sig)
                s_recs = step_recipes[t_val]
                s_recs.append((marg_c, tuple(clean)))
                if len(s_recs) > 36:
                    s_recs.sort(key=lambda it: (it[0], len(it[1])))
                    del s_recs[24:]
            if target_best_recipes is not None and seen_t_sigs is not None:
                if sig not in seen_t_sigs[t_val]:
                    seen_t_sigs[t_val].add(sig)
                    recs = target_best_recipes[t_val]
                    recs.append((marg_c, tuple(clean)))
                    if len(recs) > 36:
                        recs.sort(key=lambda it: (it[0], len(it[1])))
                        del recs[24:]
            prev_mc = min_hit_cost.get(t_val, 999)
            if marg_c < prev_mc:
                min_hit_cost[t_val] = marg_c

        for i in range(n_dir):
            ti = int(dm_ti[i])
            if ti >= n_t:
                continue
            tv = wave_targets[ti]
            d_v = int(dm_d[i]); q_v = int(dm_q[i]); s_v = int(dm_s[i]); sm = int(dm_md[i])
            td = _trace_low(d_v)
            tq = _trace_low(q_v)
            ts = [] if s_v == 0 else _trace_low(s_v)
            be = _rb_trace_s_mode_back(q_v, d_v, s_v, sm, tv, vl)
            if td is not None and tq is not None and ts is not None and be is not None:
                _record_target_edges(tv, td + tq + ts + be)

        b_np = np.asarray(b_list, dtype=np.uint64)
        s1_np = s1_v[:n_s1] if n_s1 > 0 else np.zeros(0, dtype=np.uint64)
        s2_np = s2_v[:n_s2] if n_s2 > 0 else np.zeros(0, dtype=np.uint64)
        t_np = np.asarray(wave_targets, dtype=np.uint64)
        if use_fallback_4 and n_bc4 > 0:
            bc_vals_np = np.concatenate([bc_v[:n_bc], bc4_v[:n_bc4]])
            bc_cost_np = np.concatenate([bc_c[:n_bc], np.full(n_bc4, 4, dtype=np.uint8)])
        else:
            bc_vals_np = bc_v[:n_bc]
            bc_cost_np = bc_c[:n_bc]
        sq_np = np.unique(np.concatenate([s3_q[:n_s3c], s3_d[:n_s3c]])) if n_s3c > 0 else None

        wave_res_list = _rb_smitm_dispatch_gpu_wave(
            {
                "b_arr": b_np,
                "s1_arr": s1_np,
                "s2_arr": s2_np,
                "targets_arr": t_np,
                "vl": vl,
                "bcone_vals": bc_vals_np,
                "bcone_bcost": bc_cost_np,
                "s3_probe_q": sq_np,
                "max_s3": max_s3,
                "max_tot_cost": max_tot_cost,
                "include_s2_bcone": True,
                "exact_l2_ht": mid40_l2_ht,
            },
            multi_gpu=multi_gpu,
        )

        # Merge S_3 definitions across both Dual-T4 shards BEFORE resolving dm_hits & cross-GPU (S_3, S_3) pairs
        s3_resolved: dict[int, tuple[int, int, int]] = {}
        for res_g in wave_res_list:
            ds3_m = res_g.get("d_s3_defs")
            if ds3_m:
                for dv_k, def_t in ds3_m.items():
                    s3_resolved.setdefault(int(dv_k), def_t)
            s3h_tup = res_g.get("s3_probe_hits")
            if s3h_tup is not None and sq_np is not None:
                h_cidx, h_a, h_op, h_b = s3h_tup
                for k_i in range(len(h_cidx)):
                    ci = int(h_cidx[k_i])
                    if ci < len(sq_np):
                        qv_h = int(sq_np[ci])
                        s3_resolved.setdefault(qv_h, (int(h_a[k_i]), int(h_op[k_i]), int(h_b[k_i])))

        s3_edge_cache: dict[int, list[tuple[str, int, int, int]]] = {}
        def _trace_low_or_s3(v: int) -> Optional[list[tuple[str, int, int, int]]]:
            tl = _trace_low(v)
            if tl is not None:
                return tl
            if v in s3_edge_cache:
                return s3_edge_cache[v]
            sdef = s3_resolved.get(v)
            if sdef is None:
                return None
            va, vop, vb = sdef
            ta, tb = _trace_low(va), _trace_low(vb)
            ed_v = _rb_decode_op6(vop, va, vb, vl)
            if ta is None or tb is None or ed_v is None or ed_v[3] != v:
                return None
            res_ed = list(ta) + list(tb) + [ed_v]
            s3_edge_cache[v] = res_ed
            return res_ed

        fo_max = 64
        fo_ti = (ctypes.c_uint16 * fo_max)()
        fo_sm = (ctypes.c_uint8 * fo_max)()
        fo_bc = (ctypes.c_uint8 * fo_max)()
        fo_d = (ctypes.c_uint64 * fo_max)()
        fo_s = (ctypes.c_uint64 * fo_max)()

        # Reconstruct smooth-shift (S_3, low U S_3) candidates using merged cross-GPU S_3 resolution
        for ci in range(n_s3c):
            q_v = int(s3_q[ci]); d_v = int(s3_d[ci]); s_v = int(s3_s[ci])
            ti = int(s3_ti[ci]); sm = int(s3_md[ci])
            if ti >= n_t:
                continue
            tq = _trace_low_or_s3(q_v)
            if tq is None:
                continue
            td = _trace_low_or_s3(d_v)
            if td is None:
                continue
            tv = wave_targets[ti]
            ts = [] if s_v == 0 else _trace_low(s_v)
            be = _rb_trace_s_mode_back(q_v, d_v, s_v, sm, tv, vl)
            if ts is not None and be is not None:
                _record_target_edges(tv, list(tq) + list(td) + list(ts) + be)

        for res_g in wave_res_list:
            dm_tup = res_g.get("dm_hits")
            if dm_tup is not None:
                dm_m, dm_dv, dm_qv, dm_rv, dm_qav, dm_qbv, dm_rav, dm_rbv = dm_tup
                for k_i in range(len(dm_m)):
                    mk = int(dm_m[k_i])
                    sign = (mk >> 58) & 3
                    cq = (mk >> 55) & 7
                    cr = (mk >> 52) & 7
                    ti = (mk >> 44) & 0xFF
                    if ti >= n_t:
                        continue
                    tv = wave_targets[ti]
                    q_pop = (mk >> 8) & 0xFF
                    r_pop = mk & 0xFF
                    d_v = int(dm_dv[k_i]); q_v = int(dm_qv[k_i]); r_v = int(dm_rv[k_i])
                    ed_list: list[tuple[str, int, int, int]] = []
                    td = _trace_low_or_s3(d_v)
                    if td is None:
                        continue
                    ed_list.extend(td)
                    ok_dm = True
                    if cq >= 3:
                        qa, qb = int(dm_qav[k_i]), int(dm_qbv[k_i])
                        ta, tb = _trace_low(qa), _trace_low(qb)
                        q_ed = _rb_decode_op6(q_pop, qa, qb, vl)
                        if ta is None or tb is None or q_ed is None or q_ed[3] != q_v:
                            ok_dm = False
                        else:
                            ed_list.extend(ta); ed_list.extend(tb); ed_list.append(q_ed)
                    elif q_v > 1:
                        tq = _trace_low(q_v)
                        if tq is None:
                            ok_dm = False
                        else:
                            ed_list.extend(tq)
                    if not ok_dm:
                        continue
                    if sign != 0 and r_v > 0:
                        if cr >= 3:
                            ra, rb = int(dm_rav[k_i]), int(dm_rbv[k_i])
                            ta, tb = _trace_low(ra), _trace_low(rb)
                            r_ed = _rb_decode_op6(r_pop, ra, rb, vl)
                            if ta is None or tb is None or r_ed is None or r_ed[3] != r_v:
                                ok_dm = False
                            else:
                                ed_list.extend(ta); ed_list.extend(tb); ed_list.append(r_ed)
                        else:
                            tr = _trace_low(r_v)
                            if tr is None:
                                ok_dm = False
                            else:
                                ed_list.extend(tr)
                    if not ok_dm:
                        continue
                    if sign == 0:
                        pr = apply_op("*", d_v, q_v, vl)
                        if pr == tv:
                            ed_list.append(("*", d_v, q_v, tv))
                            _record_target_edges(tv, ed_list)
                    else:
                        pr = apply_op("*", d_v, q_v, vl)
                        if pr is None:
                            continue
                        ed_list.append(("*", d_v, q_v, pr))
                        op_cls = "+" if sign == 1 else "-"
                        if apply_op(op_cls, pr, r_v, vl) == tv:
                            ed_list.append((op_cls, pr, r_v, tv))
                            _record_target_edges(tv, ed_list)

            # (s3_probe_hits already merged cleanly across Dual-T4 shards above!)

            sh_tup = res_g.get("stream_hits")
            if sh_tup is not None:
                sq_v, sm_v, sa1, sb1, sa0, sop0, sb0 = sh_tup
                for k_i in range(len(sq_v)):
                    q_v = int(sq_v[k_i])
                    pk = int(sm_v[k_i])
                    fwd_cost = (pk >> 61) & 7
                    fwd_kind = (pk >> 59) & 3
                    op_top = (pk >> 56) & 7
                    a1, b1 = int(sa1[k_i]), int(sb1[k_i])
                    a0, op0, b0 = int(sa0[k_i]), int(sop0[k_i]), int(sb0[k_i])
                    fwd_edges: list[tuple[str, int, int, int]] = []
                    ok_f = True
                    if fwd_kind == 1:
                        s3_ed = _rb_decode_op6(op0, a0, b0, vl)
                        top_ed = _rb_decode_op6(op_top, a1, b1, vl)
                        ta0, tb0, tb1 = _trace_low(a0), _trace_low(b0), _trace_low(b1)
                        if s3_ed and top_ed and s3_ed[3] == a1 and top_ed[3] == q_v and ta0 is not None and tb0 is not None and tb1 is not None:
                            fwd_edges = ta0 + tb0 + [s3_ed] + tb1 + [top_ed]
                        else:
                            ok_f = False
                    elif fwd_kind == 2:
                        top_ed = _rb_decode_op6(op_top, a1, b1, vl)
                        ta1, tb1 = _trace_low(a1), _trace_low(b1)
                        if top_ed and top_ed[3] == q_v and ta1 is not None and tb1 is not None:
                            fwd_edges = ta1 + tb1 + [top_ed]
                        else:
                            ok_f = False
                    else:
                        if fwd_cost == 3:
                            s3_ed = _rb_decode_op6(op0, a0, b0, vl)
                            ta0, tb0 = _trace_low(a0), _trace_low(b0)
                            if s3_ed and s3_ed[3] == q_v and ta0 is not None and tb0 is not None:
                                fwd_edges = ta0 + tb0 + [s3_ed]
                            else:
                                ok_f = False
                        else:
                            tl = _trace_low(q_v)
                            if tl is not None:
                                fwd_edges = list(tl)
                            else:
                                ok_f = False
                    if not ok_f:
                        continue

                    nf = lib.rb_smitm_fanout_q(
                        ctx_h, ctypes.c_uint64(q_v), fo_max,
                        fo_ti, fo_sm, fo_bc, fo_d, fo_s,
                    )
                    for fi in range(nf):
                        ti = int(fo_ti[fi])
                        if ti >= n_t:
                            continue
                        tv = wave_targets[ti]
                        sm_b = int(fo_sm[fi])
                        d_b = int(fo_d[fi]); s_b = int(fo_s[fi])
                        td_b = [] if d_b == 1 else _trace_low(d_b)
                        ts_b = [] if s_b == 0 else _trace_low(s_b)
                        be = _rb_trace_s_mode_back(q_v, d_b, s_b, sm_b, tv, vl)
                        if td_b is not None and ts_b is not None and be is not None:
                            _record_target_edges(tv, fwd_edges + td_b + ts_b + be)
        return min_hit_cost, dict(step_recipes)
    finally:
        lib.rb_smitm_free(ctx_h)


def rb_smitm_solve_puzzle(
    puzzle: Puzzle,
    *,
    seed_prog: Optional[list[Instruction]] = None,
    extra_basis: Optional[list[int]] = None,
    extra_recipes: Optional[list[tuple[str, int, int, int]]] = None,
    target_subset: Optional[list[int]] = None,
    fixed_defs: Optional[dict[int, tuple[str, int, int]]] = None,
    forced_roots: Optional[list[int]] = None,
    skip_compile: bool = False,
    exact_l2_ht: Optional[bool] = None,
    max_waves: int = 2,
    max_basis_deps: int = 40,
    max_s2: int = 262_144,
    max_s3: int = 44_000_000,
    sa_threads: int = 1,
    time_budget_s: float = 35.0,
    multi_gpu: bool = True,
    compile_trials: int = 160,
    out_diag: Optional[dict] = None,
) -> Optional[list[Instruction]]:
    """
    Step 1 Resident-Basis Streaming Meet-in-the-Middle (`RB-SMitM`) Solver:
      - Strictly bounded closed-DAG basis `|deps(B)| <= 40` (supporting 1..6 seeds uniformly).
      - C++17 Montgomery-REDC Miller-Rabin + capped Brent-Rho smooth-shift sieve (`back_cost <= 3`).
      - Symmetric Dual-T4 GPU `S_3` builder (`S_1 o S_1` + `S_2 o B`), `< 5ms` `DivMod` over `B U S_1`,
        and `Blocked-Bloom64(k=8)` + `atomicMin` streaming over `S_3 o B` & `S_2 o S_1`.
      - Multi-target fan-out, Top-30 recipes/target hypergraph selection via OR-Tools CP-SAT,
        plus Rolling Basis Wave-1 refresh for remaining uncovered/cost-8 targets.
      - Optional `target_subset`, `fixed_defs`, `forced_roots`, and `skip_compile` support for
        peeled-hard composition (`MIX-HYB`).
    """
    from src.recombiner import _solve_recombine_cpsat, recombine_variants
    from src.sa_engine import extract_program_defs
    from src.solvers import binary_shared
    import numpy as np  # type: ignore

    t0 = time.monotonic()
    vl = int(puzzle.value_limit)
    seeds_set = {s for s in puzzle.seeds if 0 < s <= vl}
    targets = [t for t in puzzle.targets if t not in seeds_set]
    if not targets:
        return []
    if target_subset is not None:
        sub_s = {int(t) for t in target_subset if t not in seeds_set}
        active_targets = [t for t in targets if t in sub_s]
    else:
        active_targets = list(targets)
    lib = get_mitm2_clib()
    if lib is None:
        return None if skip_compile else seed_prog

    eff_thr = max(1, int(sa_threads))
    mid40_l2_ht = bool(exact_l2_ht) if exact_l2_ht is not None else (
        bool(active_targets) and max(active_targets) <= (1 << 45) and len(active_targets) <= 24
    )
    eff_max_s2 = int(max_s2)
    basis_defs_list: list[dict[int, tuple[str, int, int]]] = []
    fallback_edges: list[tuple[str, int, int, int]] = []
    target_best_recipes: dict[int, list[tuple[int, tuple[tuple[str, int, int, int], ...]]]] = defaultdict(list)
    seen_t_sigs: dict[int, set[tuple[tuple[str, int, int, int], ...]]] = defaultdict(set)

    def _run_basis_wave(
        b_list: list[int],
        b_defs: dict[int, tuple[str, int, int]],
        wave_targets: list[int],
        *,
        max_tot_cost: int = 7,
        use_fallback_4: bool = False,
        max_shift_s1: int = 80,
        max_ms_rho: int = 1500,
    ) -> dict[int, int]:
        basis_defs_list.append(b_defs)
        mc, _ = _rb_smitm_exec_wave_on_targets(
            lib, vl, seeds_set, b_list, b_defs, wave_targets,
            eff_max_s2=eff_max_s2, max_s3=max_s3, eff_thr=eff_thr,
            mid40_l2_ht=mid40_l2_ht, multi_gpu=multi_gpu,
            max_tot_cost=max_tot_cost, use_fallback_4=use_fallback_4,
            max_shift_s1=max_shift_s1, max_ms_rho=max_ms_rho,
            target_best_recipes=target_best_recipes, seen_t_sigs=seen_t_sigs,
        )
        return mc

    b0_list, b0_defs = _select_rb_basis(
        puzzle,
        max_basis_deps=max_basis_deps,
        seed_prog=seed_prog,
        extra_basis=extra_basis,
        fixed_defs=fixed_defs,
        forced_roots=forced_roots,
        target_focus=active_targets or targets,
    )
    w0_costs: dict[int, int] = {}
    if active_targets:
        w0_costs = _run_basis_wave(
            b0_list, b0_defs, active_targets, max_tot_cost=7, use_fallback_4=False, max_shift_s1=80, max_ms_rho=1500,
        )

    uncov = [t for t in active_targets if t not in target_best_recipes]
    rem_bud = float(time_budget_s) - (time.monotonic() - t0)
    if int(max_waves) >= 2 and uncov and rem_bud > 3.5:
        used_in_w0: Counter[int] = Counter()
        for t in active_targets:
            recs = target_best_recipes.get(t)
            if recs:
                _, top_e = min(recs, key=lambda it: it[0])
                for _, a, b, _ in top_e:
                    if a in b0_defs:
                        used_in_w0[a] += 1
                    if b in b0_defs:
                        used_in_w0[b] += 1
        keep_hubs = [bv for bv, _ in used_in_w0.most_common(18)]
        if forced_roots:
            for fr in forced_roots:
                if fr in b0_defs and fr not in keep_hubs and len(keep_hubs) < 20:
                    keep_hubs.append(fr)
        b1_list, b1_defs = _select_rb_basis(
            puzzle,
            max_basis_deps=max_basis_deps,
            seed_prog=seed_prog,
            extra_basis=[t >> 28 for t in uncov[:8] if (t >> 28) > 16] + [t for t in active_targets if t in target_best_recipes][:4],
            fixed_defs={k: b0_defs[k] for k in b0_defs if k in keep_hubs},
            forced_roots=keep_hubs[:12],
            target_focus=uncov,
        )
        _run_basis_wave(
            b1_list, b1_defs, uncov,
            max_tot_cost=8, use_fallback_4=True, max_shift_s1=80, max_ms_rho=1200,
        )

    if extra_recipes:
        for op, a, b, rv in extra_recipes[:4000]:
            if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
                fallback_edges.append((op, a, b, rv))

    extra_prods = {e[3] for e in fallback_edges}
    missing_final = [t for t in active_targets if not target_best_recipes.get(t) and t not in extra_prods]
    if missing_final:
        with Mitm2Context(b0_list, vl, max_nodes=350_000) as mc_fb:
            for t in missing_final:
                st_fb = mc_fb.solve_target(t, max_steps=12, allow_anchor=True)
                if st_fb:
                    fallback_edges.extend(st_fb)
    missing_any = [t for t in targets if not target_best_recipes.get(t) and t not in extra_prods]
    bin_fb_prog: Optional[list[Instruction]] = None
    if (not skip_compile) and (missing_final or missing_any):
        try:
            bin_fb = binary_shared.solve(puzzle)
            if bin_fb:
                if verify_program(puzzle, bin_fb).valid:
                    bin_fb_prog = bin_fb
                bdefs_bin = extract_program_defs(puzzle, bin_fb)
                if bdefs_bin:
                    for rv, (op, a, b) in bdefs_bin.items():
                        fallback_edges.append((op, a, b, rv))
        except Exception:
            pass

    # Assemble clean compact hypergraph (`<= 6,500` edges: basis closures + Top-20/target + fallback)
    pool_edges: list[tuple[str, int, int, int]] = []
    for bd in basis_defs_list:
        for rv, (op, a, b) in bd.items():
            if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
                pool_edges.append((op, a, b, rv))
    for t in active_targets:
        recs = sorted(target_best_recipes.get(t, ()), key=lambda it: (it[0], len(it[1])))[:20]
        for _, etup in recs:
            pool_edges.extend(etup)
    pool_edges.extend(fallback_edges)
    dedup_edges = list(dict.fromkeys(
        e for e in pool_edges if e[3] not in seeds_set and apply_op(e[0], e[1], e[2], vl) == e[3]
    ))

    best_prog: Optional[list[Instruction]] = seed_prog if (seed_prog and verify_program(puzzle, seed_prog).valid) else None
    if best_prog is None and (not skip_compile) and bin_fb_prog is not None:
        best_prog = bin_fb_prog
    if not skip_compile:
        from src.recombiner import prune_edges_ancestor_safe
        base_defs_seed = extract_program_defs(puzzle, best_prog) if best_prog else None
        cp_edges = prune_edges_ancestor_safe(
            targets, seeds_set, dedup_edges,
            priority_vals=set(targets) | set(b0_list),
            base_defs=base_defs_seed,
            max_edges=5500,
            vl=vl,
        )
        cur_best_len = len(best_prog) if best_prog is not None else 10**9
        rem_cp = max(1.2, min(4.0, float(time_budget_s) - (time.monotonic() - t0)))
        cpsat_defs = _solve_recombine_cpsat(
            targets, seeds_set, cp_edges, cur_best_len,
            base_defs=base_defs_seed,
            num_workers=eff_thr,
            time_limit=rem_cp,
            max_cand_edges=5500,
        )
        if cpsat_defs and all(t in cpsat_defs or t in seeds_set for t in targets):
            try:
                cp_prog = remove_dead_ops(
                    puzzle, compile_dag(puzzle, cpsat_defs, n_trials=int(compile_trials), n_threads=eff_thr)
                )
                if cp_prog and verify_program(puzzle, cp_prog).valid:
                    if best_prog is None or len(cp_prog) < len(best_prog):
                        best_prog = cp_prog
            except Exception as exc_c:
                diag_warn("rb_smitm_compile", f"{puzzle.id} CP-SAT compile_dag failed", exc_c)

        if best_prog is not None and len(targets) >= 4:
            rem_rec = float(time_budget_s) - (time.monotonic() - t0)
            if rem_rec >= 1.5:
                try:
                    rec_p = recombine_variants(
                        puzzle,
                        [best_prog] + ([seed_prog] if seed_prog and seed_prog is not best_prog else []),
                        extra_recipes=dedup_edges[:6000],
                        cpsat_workers=eff_thr,
                        time_limit=min(2.5, rem_rec),
                        compile_trials=min(128, int(compile_trials)),
                    )
                    if rec_p and verify_program(puzzle, rec_p).valid and len(rec_p) < len(best_prog):
                        best_prog = rec_p
                except Exception:
                    pass

    if out_diag is not None:
        out_diag.clear()
        out_diag.update({
            "basis_len": len(b0_list),
            "targets_hit_w0": len(w0_costs),
            "targets_hit_total": sum(1 for t in active_targets if target_best_recipes.get(t)),
            "targets_total": len(active_targets),
            "edges_collected": len(dedup_edges),
            "pathway_edges": dedup_edges,
            "target_min_cost": {
                t: min(it[0] for it in recs)
                for t, recs in target_best_recipes.items()
                if recs
            },
            "best_len": len(best_prog) if best_prog is not None else -1,
            "dt_s": time.monotonic() - t0,
        })
    return None if skip_compile else best_prog


def mid40b_peel_gpu(
    puzzle: Puzzle,
    *,
    target_subset: Optional[list[int]] = None,
    seed_prog: Optional[list[Instruction]] = None,
    fixed_defs: Optional[dict[int, tuple[str, int, int]]] = None,
    forced_roots: Optional[list[int]] = None,
    extra_basis: Optional[list[int]] = None,
    extra_recipes: Optional[list[tuple[str, int, int, int]]] = None,
    sa_threads: int = 1,
    time_budget_s: float = 4.5,
    skip_compile: bool = True,
    out_diag: Optional[dict] = None,
) -> Optional[list[Instruction]]:
    """
    Single-T4 `MID-40B-PEEL` Exact L2-HT GPU solver for `32b < vl <= 45b` targets or peeled cofactors:
      - Absorbs Stage 1B spine into a <= 40-register closed basis.
      - Uses <= 3.0 MB read-hot L2-resident exact HT (`bloom_mask = 0`) for S_3 o B + S_2 o S_1 + DivMod.
      - Runs on 1 free T4 via `prefer_free_vram=True`, keeping parallel CoW workers unblocked.
    """
    return rb_smitm_solve_puzzle(
        puzzle,
        seed_prog=seed_prog,
        extra_basis=extra_basis,
        extra_recipes=extra_recipes,
        target_subset=target_subset,
        fixed_defs=fixed_defs,
        forced_roots=forced_roots,
        skip_compile=skip_compile,
        exact_l2_ht=True,
        max_waves=1,
        max_basis_deps=40,
        max_s2=262_144,
        max_s3=24_000_000,
        sa_threads=sa_threads,
        time_budget_s=time_budget_s,
        multi_gpu=False,
        compile_trials=128,
        out_diag=out_diag,
    )


def rb_smitm_rolling_absorb(
    puzzle: Puzzle,
    *,
    seed_prog: Optional[list[Instruction]] = None,
    extra_basis: Optional[list[int]] = None,
    extra_recipes: Optional[list[tuple[str, int, int, int]]] = None,
    fixed_defs: Optional[dict[int, tuple[str, int, int]]] = None,
    forced_roots: Optional[list[int]] = None,
    target_subset: Optional[list[int]] = None,
    n_trajectories: int = 3,
    max_steps: int = 12,
    max_basis_deps: int = 40,
    max_s2: int = 262_144,
    max_s3: int = 44_000_000,
    sa_threads: int = 1,
    time_budget_s: float = 45.0,
    multi_gpu: bool = True,
    compile_trials: int = 192,
    out_diag: Optional[dict] = None,
) -> Optional[list[Instruction]]:
    """
    Closer 1 (`RB-SMitM v2` Rolling Register Absorption):
      Breaks static-40-basis saturation by committing 2..4 cheapest verified targets
      per wave, absorbing committed targets + top shared intermediates into `live_basis`
      at 0 extra op cost, evicting lowest hit-participation basis nodes (`|live| <= 40`),
      and consolidating 2..3 diverse trajectories via `_solve_recombine_cpsat(..., max_cand_edges=3500)`.
    """
    from src.recombiner import _solve_recombine_cpsat, recombine_variants
    from src.sa_engine import extract_program_defs
    from src.solvers import binary_shared

    t0 = time.monotonic()
    vl = int(puzzle.value_limit)
    seeds_set = {s for s in puzzle.seeds if 0 < s <= vl}
    targets = [t for t in puzzle.targets if t not in seeds_set]
    if not targets:
        return []
    sub_s = {int(t) for t in target_subset if t not in seeds_set} if target_subset is not None else set(targets)
    active_targets = [t for t in targets if t in sub_s] or list(targets)
    best_prog: Optional[list[Instruction]] = seed_prog if (seed_prog and verify_program(puzzle, seed_prog).valid) else None
    lib = get_mitm2_clib()
    if lib is None or not has_gpu_mitm():
        return best_prog

    eff_thr = max(1, int(sa_threads))
    max_b_cap = min(64, max(10, int(max_basis_deps)))
    init_b_cap = min(38, max_b_cap)
    seed_defs = extract_program_defs(puzzle, best_prog) if best_prog else {}

    pooled_target_recipes: dict[int, list[tuple[int, tuple[tuple[str, int, int, int], ...]]]] = defaultdict(list)
    seen_t_sigs: dict[int, set[tuple[tuple[str, int, int, int], ...]]] = defaultdict(set)
    all_committed_edges: list[tuple[str, int, int, int]] = []
    traj_progs: list[list[Instruction]] = []

    # Prepare Trajectory 1 (mid-heavy 20b-35b) and Trajectory 2 (incumbent high-fanout hubs)
    mid_cands: list[int] = []
    for tv in active_targets[:16]:
        for sh in (20, 24, 28, 32, 36):
            sv = tv >> sh
            if (1 << 19) <= sv <= (1 << 35):
                mid_cands.append(sv)
    if seed_defs:
        sd_freq: Counter[int] = Counter()
        for rv, (_, a, b) in seed_defs.items():
            if a not in seeds_set:
                sd_freq[a] += 1
            if b not in seeds_set and b != a:
                sd_freq[b] += 1
        inc_hubs = [v for v, c in sd_freq.most_common(18) if c >= 2]
        mid_cands.extend(v for v in inc_hubs if 18 <= v.bit_length() <= 35)
    else:
        inc_hubs = []

    n_traj = max(1, min(3, int(n_trajectories)))
    tot_waves_run = 0
    tot_commits = 0

    for traj_id in range(n_traj):
        rem_tot = float(time_budget_s) - (time.monotonic() - t0)
        if rem_tot < (4.5 if traj_id > 0 else 2.5):
            break
        traj_dl = t0 + float(time_budget_s) * ((traj_id + 1) / float(n_traj)) * 0.85

        if traj_id == 0:
            b_init, defs_init = _select_rb_basis(
                puzzle, max_basis_deps=init_b_cap, seed_prog=best_prog,
                extra_basis=extra_basis, fixed_defs=fixed_defs, forced_roots=forced_roots,
                target_focus=active_targets,
            )
        elif traj_id == 1:
            b_init, defs_init = _select_rb_basis(
                puzzle, max_basis_deps=init_b_cap, seed_prog=best_prog,
                extra_basis=list(dict.fromkeys(mid_cands + list(extra_basis or ())))[:24],
                fixed_defs=None, forced_roots=None,
                target_focus=sorted(active_targets, reverse=True),
            )
        else:
            b_init, defs_init = _select_rb_basis(
                puzzle, max_basis_deps=init_b_cap, seed_prog=best_prog,
                extra_basis=inc_hubs[:16] or extra_basis,
                fixed_defs=seed_defs if inc_hubs else fixed_defs,
                forced_roots=inc_hubs[:12] or forced_roots,
                target_focus=active_targets,
            )

        live_set: set[int] = set(b_init) | seeds_set
        committed_defs: dict[int, tuple[str, int, int]] = dict(defs_init)
        small_keep = sorted(v for v in (live_set - seeds_set) if v > 0)[:6]
        protected_live: set[int] = set(seeds_set) | ({1} if 1 in live_set else set()) | set(small_keep)
        committed_tgts: set[int] = set()
        remaining_tgts = [t for t in active_targets if t not in seeds_set]
        wave_hit_cnt: Counter[int] = Counter()
        stalled_last = False

        for step_idx in range(max_steps):
            if not remaining_tgts or time.monotonic() >= traj_dl:
                break

            # Commit 0-op or 1-op immediate hits in `live_set` at zero GPU cost
            b_sorted = sorted(live_set)
            imm_commits: list[int] = []
            for tv in list(remaining_tgts):
                if tv in live_set:
                    imm_commits.append(tv)
                    committed_tgts.add(tv)
                    continue
                hit_1: Optional[tuple[str, int, int, int]] = None
                for a in b_sorted:
                    for op in ("+", "-", "*", "/"):
                        if op == "+" and tv > a:
                            cand_b = tv - a
                        elif op == "-" and tv < a:
                            cand_b = a - tv
                        elif op == "*" and a > 1 and (tv % a) == 0:
                            cand_b = tv // a
                        elif op == "/" and a > tv and (a % tv) == 0:
                            cand_b = a // tv
                        else:
                            continue
                        if cand_b in live_set and apply_op(op, a, cand_b, vl) == tv:
                            hit_1 = (op, min(a, cand_b) if op in ("+", "*") else a, max(a, cand_b) if op in ("+", "*") else cand_b, tv)
                            break
                    if hit_1 is not None:
                        break
                if hit_1 is not None:
                    committed_defs[tv] = hit_1[:3]
                    all_committed_edges.append(hit_1)
                    if tv not in seen_t_sigs or (hit_1,) not in seen_t_sigs[tv]:
                        seen_t_sigs[tv].add((hit_1,))
                        pooled_target_recipes[tv].append((1, (hit_1,)))
                    imm_commits.append(tv)
                    committed_tgts.add(tv)
            if imm_commits:
                rem_set = set(imm_commits)
                remaining_tgts = [t for t in remaining_tgts if t not in rem_set]
                for cv in imm_commits:
                    if len(live_set) < max_b_cap:
                        live_set.add(cv)
                if not remaining_tgts:
                    break

            wave_hits_step: Counter[int] = Counter()
            max_tc = 8 if stalled_last else 7
            _, step_recs = _rb_smitm_exec_wave_on_targets(
                lib, vl, seeds_set, sorted(live_set), committed_defs, remaining_tgts,
                eff_max_s2=int(max_s2), max_s3=int(max_s3), eff_thr=eff_thr,
                mid40_l2_ht=False, multi_gpu=multi_gpu,
                max_tot_cost=max_tc, use_fallback_4=stalled_last,
                max_shift_s1=80, max_ms_rho=1400,
                target_best_recipes=pooled_target_recipes, seen_t_sigs=seen_t_sigs,
                basis_hit_counts=wave_hits_step,
            )
            tot_waves_run += 1
            for bk, bv in wave_hits_step.items():
                wave_hit_cnt[bk] += bv

            # Score targets with recipes by (tier<=6 / <=7 / >7, marginal_cost, -intermediate_reuse)
            rem_inter_freq: Counter[int] = Counter()
            for tv_r, rec_list in step_recs.items():
                for _, etup in rec_list[:6]:
                    for _, _, _, rv in etup:
                        if rv != tv_r and rv not in live_set:
                            rem_inter_freq[rv] += 1

            batch_cands: list[tuple[int, int, int, int, int, tuple[tuple[str, int, int, int], ...]]] = []
            for tv_r in remaining_tgts:
                recs_r = step_recs.get(tv_r)
                if not recs_r:
                    continue
                best_e_r = min(
                    recs_r,
                    key=lambda it: (it[0], -sum(rem_inter_freq.get(e[3], 0) for e in it[1]), len(it[1])),
                )
                mc_r, etup_r = best_e_r
                tier_r = 0 if mc_r <= 6 else (1 if mc_r <= 7 else 2)
                reuse_r = sum(rem_inter_freq.get(e[3], 0) for e in etup_r)
                batch_cands.append((tier_r, mc_r, -reuse_r, -tv_r.bit_length(), tv_r, etup_r))

            if not batch_cands:
                if not stalled_last:
                    stalled_last = True
                    continue
                break
            stalled_last = False
            batch_cands.sort(key=lambda it: (it[0], it[1], it[2], it[3]))
            k_commit = min(4, max(2, len(batch_cands))) if len(batch_cands) >= 2 else 1
            chosen = batch_cands[:k_commit]

            picked_tgts: list[int] = []
            picked_inter: Counter[int] = Counter()
            for _, _, _, _, tv_c, etup_c in chosen:
                picked_tgts.append(tv_c)
                committed_tgts.add(tv_c)
                for op_c, aa_c, bb_c, rv_c in etup_c:
                    if rv_c not in seeds_set and rv_c not in committed_defs:
                        committed_defs[rv_c] = (op_c, aa_c, bb_c)
                    all_committed_edges.append((op_c, aa_c, bb_c, rv_c))
                    if rv_c != tv_c and rv_c not in live_set:
                        picked_inter[rv_c] += 1 + rem_inter_freq.get(rv_c, 0)
            tot_commits += len(picked_tgts)
            picked_set = set(picked_tgts)
            remaining_tgts = [t for t in remaining_tgts if t not in picked_set]

            # Absorb committed target values + up to 2 highest-reuse intermediates (|live| <= max_b_cap)
            absorb_vals = list(picked_tgts) + [v for v, _ in picked_inter.most_common(4) if v not in picked_set][:2]
            new_to_add = [v for v in absorb_vals if v not in live_set and 0 < v <= vl]
            if new_to_add:
                need_evict = (len(live_set) + len(new_to_add)) - max_b_cap
                if need_evict > 0:
                    evict_pool = [
                        bv for bv in live_set
                        if bv not in protected_live and bv not in picked_set and bv not in new_to_add
                    ]
                    evict_pool.sort(
                        key=lambda bv: (
                            0 if (bv in committed_tgts and wave_hits_step.get(bv, 0) == 0) else 1,
                            wave_hits_step.get(bv, 0),
                            wave_hit_cnt.get(bv, 0),
                            rem_inter_freq.get(bv, 0),
                            +bv.bit_length(),
                        )
                    )
                    for ev in evict_pool[:need_evict]:
                        live_set.discard(ev)
                for nv in new_to_add:
                    if len(live_set) < max_b_cap:
                        live_set.add(nv)

        if len(remaining_tgts) < len(active_targets):
            all_committed_edges.extend(
                (op, a, b, rv) for rv, (op, a, b) in committed_defs.items() if rv not in seeds_set
            )

    # Assemble cross-trajectory pool (<=7-op recipes preferred + committed closures + extra + Mitm2 bridge)
    pool_edges: list[tuple[str, int, int, int]] = list(all_committed_edges)
    if seed_defs:
        for rv, (op, a, b) in seed_defs.items():
            if rv not in seeds_set:
                pool_edges.append((op, a, b, rv))
    if extra_recipes:
        for op, a, b, rv in extra_recipes[:4000]:
            if rv not in seeds_set and apply_op(op, a, b, vl) == rv:
                pool_edges.append((op, a, b, rv))
    for t in targets:
        recs_t = sorted(pooled_target_recipes.get(t, ()), key=lambda it: (0 if it[0] <= 7 else 1, it[0], len(it[1])))
        for _, etup in recs_t[:24]:
            pool_edges.extend(etup)

    edge_prods = {e[3] for e in pool_edges}
    missing_tgts = [t for t in targets if t not in edge_prods and t not in seeds_set]
    if missing_tgts:
        b_fb, _ = _select_rb_basis(
            puzzle, max_basis_deps=max_b_cap, seed_prog=best_prog, extra_basis=extra_basis, target_focus=missing_tgts,
        )
        with Mitm2Context(b_fb, vl, max_nodes=350_000) as mc_fb:
            for t in missing_tgts:
                st_fb = mc_fb.solve_target(t, max_steps=12, allow_anchor=True)
                if st_fb:
                    pool_edges.extend(st_fb)
        if not best_prog:
            try:
                bin_fb = binary_shared.solve(puzzle)
                if bin_fb:
                    for rv, (op, a, b) in (extract_program_defs(puzzle, bin_fb) or {}).items():
                        pool_edges.append((op, a, b, rv))
            except Exception:
                pass

    dedup_edges = list(dict.fromkeys(
        e for e in pool_edges if e[3] not in seeds_set and apply_op(e[0], e[1], e[2], vl) == e[3]
    ))
    cur_best_len = len(best_prog) if best_prog is not None else 10**9
    rem_cp = max(1.5, min(6.0, float(time_budget_s) - (time.monotonic() - t0)))
    cpsat_defs = _solve_recombine_cpsat(
        targets, seeds_set, dedup_edges, cur_best_len,
        base_defs=(seed_defs or None),
        num_workers=eff_thr,
        time_limit=rem_cp,
        max_cand_edges=5500,
    )
    if cpsat_defs and all(t in cpsat_defs or t in seeds_set for t in targets):
        try:
            cp_prog = remove_dead_ops(
                puzzle, compile_dag(puzzle, cpsat_defs, n_trials=int(compile_trials), n_threads=eff_thr)
            )
            if cp_prog and verify_program(puzzle, cp_prog).valid:
                traj_progs.append(cp_prog)
                if best_prog is None or len(cp_prog) < len(best_prog):
                    best_prog = cp_prog
        except Exception as exc_rc:
            diag_warn("rb_smitm_v2_compile", f"{puzzle.id} CP-SAT compile failed", exc_rc)

    if best_prog is not None and len(targets) >= 4:
        rem_rec = float(time_budget_s) - (time.monotonic() - t0)
        if rem_rec >= 1.5:
            try:
                rec_p = recombine_variants(
                    puzzle,
                    list(traj_progs) + ([seed_prog] if seed_prog and seed_prog is not best_prog else []),
                    extra_recipes=dedup_edges[:4000],
                    cpsat_workers=eff_thr,
                    time_limit=min(3.0, rem_rec),
                    compile_trials=min(128, int(compile_trials)),
                )
                if rec_p and verify_program(puzzle, rec_p).valid and len(rec_p) < len(best_prog):
                    best_prog = rec_p
            except Exception:
                pass

    if out_diag is not None:
        out_diag.clear()
        out_diag.update({
            "waves_run": tot_waves_run,
            "commits": tot_commits,
            "recipes_targets": sum(1 for t in active_targets if pooled_target_recipes.get(t)),
            "edges_collected": len(dedup_edges),
            "best_len": len(best_prog) if best_prog is not None else -1,
            "dt_s": time.monotonic() - t0,
        })
    return best_prog


def _gpu_cone_wave_exec(
    b_arr,
    s1_arr,
    s2_arr,
    o_arr,
    vl: int,
    *,
    max_s3: int = 1_500_000,
    max_tot_cost: int = 6,
    dev_override: Optional[int] = None,
) -> dict:
    """
    Single-T4 `GPU-CONE-LNS` kernel wave (~0.25-0.40s, ~420 MB peak VRAM):
      1. Build S_3 = S_1 o S_1 + S_2 o B_live in `ht_pow=25` (~420 MB).
      2. Build L2-resident exact B_<=2(O_W) in `ht_pow=17` (1.5 MB hot keys+bcost).
      3. Run `k_rb_divmod_s3` + `k_cone_probe_s3` + `k_cone_stream_s4` + `k_cone_collect_hits`.
      4. Release all VRAM cleanly via `_release_cupy_dev_memory`.
    """
    import cupy as cp  # type: ignore
    import numpy as np  # type: ignore

    dev_id = int(dev_override) if dev_override is not None else 0
    out: dict = {"n_s3": 0, "dm_hits": None, "cone_hits": None}
    with cp.cuda.Device(dev_id):
        kmap_rb = _get_rb_smitm_kernels(cp, dev_id)
        kmap_cn = _get_cone_kernels(cp, dev_id)
        if not kmap_rb or not kmap_cn:
            return out
        gpu_objs: list = []
        try:
            _release_cupy_dev_memory(cp, dev_id, do_gc=False, free_all_pinned=True)
            blk = 256
            b_g = cp.asarray(np.ascontiguousarray(b_arr, dtype=np.uint64))
            n_b = int(len(b_arr))
            n_s1 = int(len(s1_arr))
            n_s2 = int(len(s2_arr))
            n_o = int(len(o_arr))
            s1_g = cp.asarray(np.ascontiguousarray(s1_arr, dtype=np.uint64)) if n_s1 > 0 else cp.zeros(1, dtype=cp.uint64)
            s2_g = cp.asarray(np.ascontiguousarray(s2_arr, dtype=np.uint64)) if n_s2 > 0 else cp.zeros(1, dtype=cp.uint64)
            o_g = cp.asarray(np.ascontiguousarray(o_arr, dtype=np.uint64)) if n_o > 0 else cp.zeros(1, dtype=cp.uint64)
            gpu_objs.extend([b_g, s1_g, s2_g, o_g])

            low_tot = max(1024, (n_b + n_s1 + n_s2) * 2)
            low_pow = max(12, min(20, (low_tot - 1).bit_length()))
            low_cap = 1 << low_pow
            low_mask = low_cap - 1
            low_keys_g = cp.zeros(low_cap, dtype=cp.uint64)
            low_meta_g = cp.full(low_cap, np.uint32(0xFFFFFFFF), dtype=cp.uint32)
            gpu_objs.extend([low_keys_g, low_meta_g])

            if n_b > 0:
                kmap_rb["k_rb_low_insert"]((max(1, (n_b + blk - 1) // blk),), (blk,), (b_g, np.uint32(n_b), np.uint32(0), low_keys_g, low_meta_g, np.uint64(low_mask)))
            if n_s1 > 0:
                kmap_rb["k_rb_low_insert"]((max(1, (n_s1 + blk - 1) // blk),), (blk,), (s1_g, np.uint32(n_s1), np.uint32(1), low_keys_g, low_meta_g, np.uint64(low_mask)))
            if n_s2 > 0:
                kmap_rb["k_rb_low_insert"]((max(1, (n_s2 + blk - 1) // blk),), (blk,), (s2_g, np.uint32(n_s2), np.uint32(2), low_keys_g, low_meta_g, np.uint64(low_mask)))

            s3_cap_ht = 1 << 22  # 4.2M slots (~50 MB VRAM per window!)
            s3_mask = s3_cap_ht - 1
            max_s3_eff = min(int(max_s3), 1_500_000)
            s3_ht_keys_g = cp.zeros(s3_cap_ht, dtype=cp.uint64)
            s3_vals_g = cp.zeros(max_s3_eff, dtype=cp.uint64)
            s3_meta_g = cp.zeros(max_s3_eff, dtype=cp.uint32)
            s3_cnt_g = cp.zeros(1, dtype=cp.uint32)
            band_cnt_g = cp.zeros(65, dtype=cp.uint32)
            gpu_objs.extend([s3_ht_keys_g, s3_vals_g, s3_meta_g, s3_cnt_g, band_cnt_g])

            band_cap = max(8192, max_s3_eff // 20)
            sqrt_hi_cn = min(int(vl), 2 * math.isqrt(int(vl)) + (1 << 28)) if int(vl) >= (1 << 46) else int(vl)
            hi_cap_cn = max(1, max_s3_eff // 4) if int(vl) >= (1 << 46) else max_s3_eff
            if n_s1 > 0:
                tot0 = n_s1 * n_s1
                kmap_rb["k_rb_s3_insert"](
                    (min(4096, max(128, (tot0 + blk - 1) // blk)),), (blk,),
                    (np.uint32(0), s1_g, np.uint32(n_s1), s1_g, np.uint32(n_s1), np.uint64(vl),
                     low_keys_g, np.uint64(low_mask), s3_ht_keys_g, np.uint64(s3_mask),
                     s3_vals_g, s3_meta_g, s3_cnt_g, np.uint32(max_s3_eff), band_cnt_g, np.uint32(band_cap),
                     np.uint64(sqrt_hi_cn), np.uint32(hi_cap_cn)),
                )
            if n_s2 > 0 and n_b > 0:
                tot1 = n_s2 * n_b
                kmap_rb["k_rb_s3_insert"](
                    (min(4096, max(128, (tot1 + blk - 1) // blk)),), (blk,),
                    (np.uint32(1), s2_g, np.uint32(n_s2), b_g, np.uint32(n_b), np.uint64(vl),
                     low_keys_g, np.uint64(low_mask), s3_ht_keys_g, np.uint64(s3_mask),
                     s3_vals_g, s3_meta_g, s3_cnt_g, np.uint32(max_s3_eff), band_cnt_g, np.uint32(band_cap),
                     np.uint64(sqrt_hi_cn), np.uint32(hi_cap_cn)),
                )
            n_s3 = min(max_s3_eff, int(cp.asnumpy(s3_cnt_g)[0]))
            out["n_s3"] = n_s3

            if n_s3 > 0 and n_o > 0 and (n_b + n_s1) > 0:
                s3_ht_idx_g = cp.full(s3_cap_ht, np.uint32(0xFFFFFFFF), dtype=cp.uint32)
                kmap_rb["k_rb_s3_index_ht"](
                    (min(4096, max(128, (n_s3 + blk - 1) // blk)),), (blk,),
                    (s3_vals_g, np.uint32(n_s3), s3_ht_keys_g, s3_ht_idx_g, np.uint64(s3_mask)),
                )
                div_v_h = np.concatenate([
                    np.asarray(b_arr, dtype=np.uint64),
                    np.asarray(s1_arr, dtype=np.uint64) if n_s1 > 0 else np.zeros(0, dtype=np.uint64),
                ])
                div_c_h = np.concatenate([
                    np.zeros(n_b, dtype=np.uint8),
                    np.ones(n_s1, dtype=np.uint8),
                ])
                n_div = int(len(div_v_h))
                div_v_g = cp.asarray(div_v_h)
                div_c_g = cp.asarray(div_c_h)
                max_dm = 16_384
                k_dm_slots = 512 if (n_o * 512 <= max_dm) else 256
                dm_slots_tot = max(1, n_o * k_dm_slots)
                dm_best_pk_g = cp.full(dm_slots_tot, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=cp.uint64)
                dm_cnt_g = cp.zeros(1, dtype=cp.uint32)
                dm_meta_g = cp.zeros(max_dm, dtype=cp.uint64)
                dm_d_g = cp.zeros(max_dm, dtype=cp.uint64)
                dm_q_g = cp.zeros(max_dm, dtype=cp.uint64)
                dm_r_g = cp.zeros(max_dm, dtype=cp.uint64)
                dm_qa_g = cp.zeros(max_dm, dtype=cp.uint64)
                dm_qb_g = cp.zeros(max_dm, dtype=cp.uint64)
                dm_ra_g = cp.zeros(max_dm, dtype=cp.uint64)
                dm_rb_g = cp.zeros(max_dm, dtype=cp.uint64)
                tot_dm = n_o * n_div
                kmap_rb["k_rb_divmod_s3"](
                    (max(1, (tot_dm + blk - 1) // blk),), (blk,),
                    (o_g, np.uint32(n_o), div_v_g, div_c_g, np.uint32(n_div), np.uint64(vl),
                     np.uint64(sqrt_hi_cn), low_keys_g, low_meta_g, np.uint64(low_mask),
                     s3_ht_keys_g, s3_ht_idx_g, np.uint64(s3_mask),
                     np.uint32(max_tot_cost), dm_best_pk_g, np.uint32(k_dm_slots)),
                )
                kmap_rb["k_rb_divmod_collect"](
                    (max(1, (dm_slots_tot + blk - 1) // blk),), (blk,),
                    (dm_best_pk_g, np.uint32(n_o), np.uint32(k_dm_slots), o_g, div_v_g,
                     s3_ht_keys_g, s3_ht_idx_g, np.uint64(s3_mask), s3_meta_g,
                     b_g, s1_g, s2_g, dm_cnt_g, np.uint32(max_dm),
                     dm_meta_g, dm_d_g, dm_q_g, dm_r_g, dm_qa_g, dm_qb_g, dm_ra_g, dm_rb_g),
                )
                del dm_best_pk_g
                n_dm = min(max_dm, int(cp.asnumpy(dm_cnt_g)[0]))
                if n_dm > 0:
                    dm_m_h = cp.asnumpy(dm_meta_g[:n_dm])
                    dm_ord = np.argsort(dm_m_h >> np.uint64(60), kind="stable")
                    out["dm_hits"] = (
                        dm_m_h[dm_ord],
                        cp.asnumpy(dm_d_g[:n_dm])[dm_ord],
                        cp.asnumpy(dm_q_g[:n_dm])[dm_ord],
                        cp.asnumpy(dm_r_g[:n_dm])[dm_ord],
                        cp.asnumpy(dm_qa_g[:n_dm])[dm_ord],
                        cp.asnumpy(dm_qb_g[:n_dm])[dm_ord],
                        cp.asnumpy(dm_ra_g[:n_dm])[dm_ord],
                        cp.asnumpy(dm_rb_g[:n_dm])[dm_ord],
                    )
                del s3_ht_idx_g, div_v_g, div_c_g, dm_cnt_g, dm_meta_g, dm_d_g, dm_q_g, dm_r_g, dm_qa_g, dm_qb_g, dm_ra_g, dm_rb_g

            del s3_ht_keys_g, band_cnt_g, s3_cnt_g, low_keys_g, low_meta_g
            _release_cupy_dev_memory(cp, dev_id, do_gc=False, free_all_pinned=True)

            # Build exact L2-resident backward cone B_<=2(O_W) in 262,144 slots (3.0 MB hot)
            b_ht_cap = 1 << 18
            b_ht_mask = b_ht_cap - 1
            b_ht_keys_g = cp.zeros(b_ht_cap, dtype=cp.uint64)
            b_ht_bcost_g = cp.full(b_ht_cap, np.uint32(255), dtype=cp.uint32)
            b_ht_back_g = cp.zeros(b_ht_cap, dtype=cp.uint64)
            ht_best_hit_g = cp.full(b_ht_cap, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=cp.uint64)
            max_d1 = 1024
            d1_vals_g = cp.zeros(max_d1, dtype=cp.uint64)
            d1_meta_g = cp.zeros(max_d1, dtype=cp.uint32)
            d1_cnt_g = cp.zeros(1, dtype=cp.uint32)
            gpu_objs.extend([b_ht_keys_g, b_ht_bcost_g, b_ht_back_g, ht_best_hit_g, d1_vals_g, d1_meta_g, d1_cnt_g])

            if n_o > 0:
                kmap_cn["k_cone_bcone_d0"]((1,), (max(32, n_o),), (o_g, np.uint32(n_o), b_ht_keys_g, b_ht_bcost_g, b_ht_back_g, np.uint64(b_ht_mask)))
                if n_b > 0:
                    tot_d1 = n_o * n_b
                    kmap_cn["k_cone_bcone_d1"](
                        (max(1, (tot_d1 + blk - 1) // blk),), (blk,),
                        (o_g, np.uint32(n_o), b_g, np.uint32(n_b), np.uint64(vl),
                         b_ht_keys_g, b_ht_bcost_g, b_ht_back_g, np.uint64(b_ht_mask),
                         d1_vals_g, d1_meta_g, d1_cnt_g, np.uint32(max_d1)),
                    )
                if n_s1 > 0:
                    tot_ds1 = n_o * n_s1
                    kmap_cn["k_cone_bcone_d2_s1"](
                        (min(4096, max(128, (tot_ds1 + blk - 1) // blk)),), (blk,),
                        (o_g, np.uint32(n_o), s1_g, np.uint32(n_s1), np.uint64(vl),
                         b_ht_keys_g, b_ht_bcost_g, b_ht_back_g, np.uint64(b_ht_mask)),
                    )
                n_d1 = min(max_d1, int(cp.asnumpy(d1_cnt_g)[0]))
                if n_d1 > 0 and n_b > 0:
                    tot_dd1 = n_d1 * n_b
                    kmap_cn["k_cone_bcone_d2_d1"](
                        (min(4096, max(128, (tot_dd1 + blk - 1) // blk)),), (blk,),
                        (d1_vals_g, d1_meta_g, np.uint32(n_d1), b_g, np.uint32(n_b), np.uint64(vl),
                         b_ht_keys_g, b_ht_bcost_g, b_ht_back_g, np.uint64(b_ht_mask)),
                    )

            # Probe S_0..S_3 directly, then stream S_3 o B_live and S_2 o S_1 against L2 B_<=2
            if n_b > 0:
                kmap_cn["k_cone_probe_s3"]((max(1, (n_b + blk - 1) // blk),), (blk,), (b_g, np.uint32(n_b), np.uint32(0), np.uint32(max_tot_cost), b_ht_keys_g, b_ht_bcost_g, np.uint64(b_ht_mask), ht_best_hit_g))
            if n_s1 > 0:
                kmap_cn["k_cone_probe_s3"]((min(2048, max(1, (n_s1 + blk - 1) // blk)),), (blk,), (s1_g, np.uint32(n_s1), np.uint32(1), np.uint32(max_tot_cost), b_ht_keys_g, b_ht_bcost_g, np.uint64(b_ht_mask), ht_best_hit_g))
            if n_s2 > 0:
                kmap_cn["k_cone_probe_s3"]((min(4096, max(64, (n_s2 + blk - 1) // blk)),), (blk,), (s2_g, np.uint32(n_s2), np.uint32(2), np.uint32(max_tot_cost), b_ht_keys_g, b_ht_bcost_g, np.uint64(b_ht_mask), ht_best_hit_g))
            if n_s3 > 0:
                kmap_cn["k_cone_probe_s3"]((min(4096, max(128, (n_s3 + blk - 1) // blk)),), (blk,), (s3_vals_g, np.uint32(n_s3), np.uint32(3), np.uint32(max_tot_cost), b_ht_keys_g, b_ht_bcost_g, np.uint64(b_ht_mask), ht_best_hit_g))
            if n_s3 > 0 and n_b > 0:
                tot_s3b = n_s3 * n_b
                kmap_cn["k_cone_stream_s4"](
                    (min(4096, max(256, (tot_s3b + blk - 1) // blk)),), (blk,),
                    (s3_vals_g, np.uint32(n_s3), b_g, np.uint32(n_b), np.uint32(1), np.uint32(max_tot_cost), np.uint64(vl),
                     b_ht_keys_g, b_ht_bcost_g, np.uint64(b_ht_mask), ht_best_hit_g),
                )
            if n_s2 > 0 and n_s1 > 0:
                tot_s21 = n_s2 * n_s1
                kmap_cn["k_cone_stream_s4"](
                    (min(4096, max(256, (tot_s21 + blk - 1) // blk)),), (blk,),
                    (s2_g, np.uint32(n_s2), s1_g, np.uint32(n_s1), np.uint32(2), np.uint32(max_tot_cost), np.uint64(vl),
                     b_ht_keys_g, b_ht_bcost_g, np.uint64(b_ht_mask), ht_best_hit_g),
                )

            max_hits = 65_536
            hit_cnt_g = cp.zeros(1, dtype=cp.uint32)
            out_q_g = cp.zeros(max_hits, dtype=cp.uint64)
            out_meta_g = cp.zeros(max_hits, dtype=cp.uint64)
            out_back_g = cp.zeros(max_hits, dtype=cp.uint64)
            out_a1_g = cp.zeros(max_hits, dtype=cp.uint64)
            out_b1_g = cp.zeros(max_hits, dtype=cp.uint64)
            out_a0_g = cp.zeros(max_hits, dtype=cp.uint64)
            out_op0_g = cp.zeros(max_hits, dtype=cp.uint8)
            out_b0_g = cp.zeros(max_hits, dtype=cp.uint64)
            gpu_objs.extend([hit_cnt_g, out_q_g, out_meta_g, out_back_g, out_a1_g, out_b1_g, out_a0_g, out_op0_g, out_b0_g])

            kmap_cn["k_cone_collect_hits"](
                (2048,), (blk,),
                (b_ht_keys_g, b_ht_back_g, ht_best_hit_g, np.uint64(b_ht_cap),
                 b_g, s1_g, s2_g, s3_vals_g, s3_meta_g,
                 hit_cnt_g, np.uint32(max_hits),
                 out_q_g, out_meta_g, out_back_g, out_a1_g, out_b1_g, out_a0_g, out_op0_g, out_b0_g),
            )
            n_hits = min(max_hits, int(cp.asnumpy(hit_cnt_g)[0]))
            if n_hits > 0:
                out["cone_hits"] = (
                    cp.asnumpy(out_q_g[:n_hits]),
                    cp.asnumpy(out_meta_g[:n_hits]),
                    cp.asnumpy(out_back_g[:n_hits]),
                    cp.asnumpy(out_a1_g[:n_hits]),
                    cp.asnumpy(out_b1_g[:n_hits]),
                    cp.asnumpy(out_a0_g[:n_hits]),
                    cp.asnumpy(out_op0_g[:n_hits]),
                    cp.asnumpy(out_b0_g[:n_hits]),
                )
        finally:
            for obj in gpu_objs:
                try:
                    del obj
                except Exception:
                    pass
            gpu_objs.clear()
            _release_cupy_dev_memory(cp, dev_id, do_gc=True, free_all_pinned=True)
    return out


def _gpu_cone_dispatch(payload: dict) -> Optional[dict]:
    """Dispatch single-T4 `GPU-CONE-LNS` wave on free T4 (RPC-safe or local)."""
    if _GPU_RPC_CLIENT is not None and not _GPU_SERVER_LOCAL:
        out_v, st_v = _gpu_rpc_call("gpu_cone_wave", payload, prefer_free_vram=True)
        merge_gpu_peak_stats(st_v)
        return out_v if isinstance(out_v, dict) else None
    return _gpu_cone_wave_exec(
        payload["b_arr"], payload["s1_arr"], payload["s2_arr"], payload["o_arr"],
        int(payload["vl"]),
        max_s3=int(payload.get("max_s3", 1_500_000)),
        max_tot_cost=int(payload.get("max_tot_cost", 6)),
        dev_override=payload.get("dev_override"),
    )


def _gpu_cone_extract_recipes(
    lib,
    b_list: list[int],
    o_vals: list[int],
    vl: int,
    *,
    sa_threads: int = 1,
    max_s2: int = 24_576,
    max_s3: int = 1_500_000,
    max_tot_cost: int = 6,
    dev_override: Optional[int] = None,
) -> tuple[dict[int, list[list[tuple[str, int, int, int]]]], list[int]]:
    """Build B_live tables via C++ `rb_smitm_create(..., max_shift_s1=0, max_ms_rho=0)` & run single-T4 `_gpu_cone_dispatch`."""
    import numpy as np  # type: ignore

    n_b = len(b_list)
    n_o = len(o_vals)
    if n_b == 0 or n_o == 0:
        return {}, []
    b_c = (ctypes.c_uint64 * n_b)(*b_list)
    o_c = (ctypes.c_uint64 * n_o)(*o_vals)
    ctx_h = lib.rb_smitm_create(
        b_c, n_b, o_c, n_o, ctypes.c_uint64(vl),
        ctypes.c_uint32(max_s2), max(1, int(sa_threads)), 0, 0,
    )
    if not ctx_h:
        return {}, []
    try:
        cnts = (ctypes.c_uint32 * 6)()
        lib.rb_smitm_counts(ctx_h, cnts)
        n_s1, n_s2, _, _, _, _ = [int(cnts[i]) for i in range(6)]
        s1_v = np.empty(max(1, n_s1), dtype=np.uint64)
        s1_m = np.empty(max(1, n_s1), dtype=np.uint32)
        s2_v = np.empty(max(1, n_s2), dtype=np.uint64)
        s2_m = np.empty(max(1, n_s2), dtype=np.uint32)
        lib.rb_smitm_copy_tables(
            ctx_h,
            s1_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n_s1 > 0 else None,
            s1_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if n_s1 > 0 else None,
            s2_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if n_s2 > 0 else None,
            s2_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if n_s2 > 0 else None,
            None, None, None,
        )

        b_set = set(b_list)
        low_edge: dict[int, list[tuple[str, int, int, int]]] = {}
        s1_py: list[int] = [int(s1_v[i]) for i in range(n_s1)]
        for i in range(n_s1):
            sv = s1_py[i]
            m = int(s1_m[i])
            ed = _rb_decode_op6((m >> 16) & 0xF, b_list[(m >> 8) & 0xFF], b_list[m & 0xFF], vl)
            if ed is not None and ed[3] == sv:
                low_edge[sv] = [ed]
        for i in range(n_s2):
            sv = int(s2_v[i])
            m = int(s2_m[i])
            a_v = s1_py[m >> 9]
            ed = _rb_decode_op6(m & 7, a_v, b_list[(m >> 3) & 0x3F], vl)
            if ed is not None and ed[3] == sv and a_v in low_edge:
                low_edge[sv] = list(low_edge[a_v]) + [ed]

        def _tl(v: int) -> Optional[list[tuple[str, int, int, int]]]:
            if v in b_set:
                return []
            return low_edge.get(v)

        res_g = _gpu_cone_dispatch({
            "b_arr": np.asarray(b_list, dtype=np.uint64),
            "s1_arr": s1_v[:n_s1] if n_s1 > 0 else np.zeros(0, dtype=np.uint64),
            "s2_arr": s2_v[:n_s2] if n_s2 > 0 else np.zeros(0, dtype=np.uint64),
            "o_arr": np.asarray(o_vals, dtype=np.uint64),
            "vl": vl,
            "max_s3": max_s3,
            "max_tot_cost": max_tot_cost,
            "dev_override": dev_override,
        })
        if not res_g:
            return {}, s1_py

        out_recs: dict[int, list[list[tuple[str, int, int, int]]]] = defaultdict(list)
        seen_sigs: dict[int, set[tuple[tuple[str, int, int, int], ...]]] = defaultdict(set)

        def _reg(ov: int, raw: list[tuple[str, int, int, int]]) -> None:
            clean: list[tuple[str, int, int, int]] = []
            seen_r = set(b_set)
            for op, a, b, rv in raw:
                if rv in seen_r:
                    continue
                if apply_op(op, a, b, vl) != rv:
                    return
                clean.append((op, a, b, rv))
                seen_r.add(rv)
            if ov not in seen_r:
                return
            sig = tuple(sorted(set(clean)))
            if sig not in seen_sigs[ov]:
                seen_sigs[ov].add(sig)
                out_recs[ov].append(clean)

        # 0-op / 1-op / 2-op direct hits
        for ov in o_vals:
            if ov in b_set:
                _reg(ov, [])
            elif ov in low_edge:
                _reg(ov, low_edge[ov])

        # DivMod hits
        dm_tup = res_g.get("dm_hits")
        if dm_tup is not None:
            dm_m, dm_dv, dm_qv, dm_rv, dm_qav, dm_qbv, dm_rav, dm_rbv = dm_tup
            for k_i in range(len(dm_m)):
                mk = int(dm_m[k_i])
                sign = (mk >> 58) & 3
                cq = (mk >> 55) & 7
                cr = (mk >> 52) & 7
                oi = (mk >> 44) & 0xFF
                if oi >= n_o:
                    continue
                ov = o_vals[oi]
                d_v = int(dm_dv[k_i]); q_v = int(dm_qv[k_i]); r_v = int(dm_rv[k_i])
                td = _tl(d_v)
                if td is None:
                    continue
                eds = list(td)
                ok_d = True
                if cq == 3:
                    qa, qb = int(dm_qav[k_i]), int(dm_qbv[k_i])
                    ta, tb = _tl(qa), _tl(qb)
                    qed = _rb_decode_op6((mk >> 8) & 0xFF, qa, qb, vl)
                    if ta is None or tb is None or qed is None or qed[3] != q_v:
                        ok_d = False
                    else:
                        eds.extend(ta + tb + [qed])
                elif q_v > 1:
                    tq = _tl(q_v)
                    if tq is None:
                        ok_d = False
                    else:
                        eds.extend(tq)
                if not ok_d:
                    continue
                if sign != 0 and r_v > 0:
                    if cr == 3:
                        ra, rb = int(dm_rav[k_i]), int(dm_rbv[k_i])
                        ta, tb = _tl(ra), _tl(rb)
                        red = _rb_decode_op6(mk & 0xFF, ra, rb, vl)
                        if ta is None or tb is None or red is None or red[3] != r_v:
                            ok_d = False
                        else:
                            eds.extend(ta + tb + [red])
                    else:
                        tr = _tl(r_v)
                        if tr is None:
                            ok_d = False
                        else:
                            eds.extend(tr)
                if not ok_d:
                    continue
                pr = apply_op("*", d_v, q_v, vl)
                if pr is None:
                    continue
                eds.append(("*", d_v, q_v, pr))
                if sign == 0 and pr == ov:
                    _reg(ov, eds)
                elif sign != 0:
                    op_c = "+" if sign == 1 else "-"
                    if apply_op(op_c, pr, r_v, vl) == ov:
                        eds.append((op_c, pr, r_v, ov))
                        _reg(ov, eds)

        # Forward + B_<=2 L2 Cone hits
        ch_tup = res_g.get("cone_hits")
        if ch_tup is not None:
            sq_v, sm_v, sback_v, sa1, sb1, sa0, sop0, sb0 = ch_tup
            for k_i in range(len(sq_v)):
                q_v = int(sq_v[k_i])
                pk = int(sm_v[k_i])
                bpk = int(sback_v[k_i])
                fwd_cost = (pk >> 61) & 7
                fwd_kind = (pk >> 59) & 3
                op_top = (pk >> 56) & 7
                a1, b1 = int(sa1[k_i]), int(sb1[k_i])
                a0, op0, b0 = int(sa0[k_i]), int(sop0[k_i]), int(sb0[k_i])
                fwd_edges: list[tuple[str, int, int, int]] = []
                if fwd_kind == 1:
                    s3e = _rb_decode_op6(op0, a0, b0, vl)
                    te = _rb_decode_op6(op_top, a1, b1, vl)
                    ta0, tb0, tb1 = _tl(a0), _tl(b0), _tl(b1)
                    if not (s3e and te and s3e[3] == a1 and te[3] == q_v and ta0 is not None and tb0 is not None and tb1 is not None):
                        continue
                    fwd_edges = ta0 + tb0 + [s3e] + tb1 + [te]
                elif fwd_kind == 2:
                    te = _rb_decode_op6(op_top, a1, b1, vl)
                    ta1, tb1 = _tl(a1), _tl(b1)
                    if not (te and te[3] == q_v and ta1 is not None and tb1 is not None):
                        continue
                    fwd_edges = ta1 + tb1 + [te]
                elif fwd_cost == 3:
                    s3e = _rb_decode_op6(op0, a0, b0, vl)
                    ta0, tb0 = _tl(a0), _tl(b0)
                    if not (s3e and s3e[3] == q_v and ta0 is not None and tb0 is not None):
                        continue
                    fwd_edges = ta0 + tb0 + [s3e]
                else:
                    tl_q = _tl(q_v)
                    if tl_q is None:
                        continue
                    fwd_edges = list(tl_q)

                tag = (bpk >> 62) & 3
                oi = (bpk >> 58) & 3
                if oi < n_o:
                    ov = o_vals[oi]
                    if tag == 0 and q_v == ov:
                        _reg(ov, fwd_edges)
                    elif tag == 1:
                        m1 = (bpk >> 16) & 0x7
                        bi = bpk & 0xFF
                        if bi < n_b:
                            ed1 = _rb_decode_op6(m1, q_v, b_list[bi], vl)
                            if ed1 is not None and ed1[3] == ov:
                                _reg(ov, fwd_edges + [ed1])
                    elif tag == 2:
                        m1 = (bpk >> 16) & 0x7
                        si = bpk & 0xFFFF
                        if si < n_s1 and s1_py[si] in low_edge:
                            ed1 = _rb_decode_op6(m1, q_v, s1_py[si], vl)
                            if ed1 is not None and ed1[3] == ov:
                                _reg(ov, fwd_edges + list(low_edge[s1_py[si]]) + [ed1])
                    elif tag == 3:
                        m1 = (bpk >> 24) & 0x7
                        b1i = (bpk >> 16) & 0xFF
                        m2 = (bpk >> 8) & 0x7
                        b2i = bpk & 0xFF
                        if b1i < n_b and b2i < n_b:
                            edb = _rb_decode_op6(m2, q_v, b_list[b2i], vl)
                            if edb is not None:
                                edt = _rb_decode_op6(m1, edb[3], b_list[b1i], vl)
                                if edt is not None and edt[3] == ov:
                                    _reg(ov, fwd_edges + [edb, edt])

                # Also check 1-hop backward extensions against all O_W outputs
                for ov2 in o_vals:
                    if ov2 == q_v:
                        _reg(ov2, fwd_edges)
                    for bv in b_list:
                        for op_c in range(6):
                            ed_x = _rb_decode_op6(op_c, q_v, bv, vl)
                            if ed_x is not None and ed_x[3] == ov2:
                                _reg(ov2, fwd_edges + [ed_x])

        for ov in out_recs:
            out_recs[ov].sort(key=len)
            del out_recs[ov][24:]
        return dict(out_recs), s1_py
    finally:
        lib.rb_smitm_free(ctx_h)


def _assemble_multi_output_cone(
    o_vals: list[int],
    recs_by_o: dict[int, list[list[tuple[str, int, int, int]]]],
    b_list: list[int],
    s1_list: list[int],
    vl: int,
    max_ops: int,
) -> Optional[list[tuple[str, int, int, int]]]:
    """Select shortest acyclic DAG covering all `o_vals` (`<= max_ops`), including 1-hop `o2 = o1 op s`."""
    b_set = set(b_list)
    b_and_s1 = list(dict.fromkeys(b_list + s1_list[:512]))
    best_dag: Optional[list[tuple[str, int, int, int]]] = None

    def _topo_dedup(raw: list[tuple[str, int, int, int]]) -> Optional[list[tuple[str, int, int, int]]]:
        by_rv: dict[int, tuple[str, int, int, int]] = {}
        for op, a, b, rv in raw:
            if rv in b_set or rv in by_rv:
                continue
            if apply_op(op, a, b, vl) != rv:
                return None
            by_rv[rv] = (op, a, b, rv)
        # Emit topological order covering o_vals
        order: list[tuple[str, int, int, int]] = []
        vis: dict[int, int] = {}
        def _dfs(u: int) -> bool:
            if u in b_set:
                return True
            st = vis.get(u, 0)
            if st == 2:
                return True
            if st == 1 or u not in by_rv:
                return False
            vis[u] = 1
            op, a, b, rv = by_rv[u]
            if not _dfs(a) or not _dfs(b):
                return False
            vis[u] = 2
            order.append((op, a, b, rv))
            return True
        for ov in o_vals:
            if not _dfs(ov):
                return None
        return order

    if len(o_vals) == 1:
        for r in recs_by_o.get(o_vals[0], ()):
            td = _topo_dedup(r)
            if td is not None and len(td) < max_ops and (best_dag is None or len(td) < len(best_dag)):
                best_dag = td
        return best_dag

    if len(o_vals) == 2:
        o1, o2 = o_vals
        r1s = recs_by_o.get(o1, ())[:24]
        r2s = recs_by_o.get(o2, ())[:24]
        for e1 in r1s:
            for e2 in r2s:
                td = _topo_dedup(e1 + e2)
                if td is not None and len(td) < max_ops and (best_dag is None or len(td) < len(best_dag)):
                    best_dag = td
        # Check direct 1-hop `o2 = o1 op s` or `o1 = o2 op s` (using B U S1)
        s1_defs: dict[int, tuple[str, int, int, int]] = {}
        for i in range(len(b_list)):
            for j in range(i, len(b_list)):
                for oc in range(6):
                    ed = _rb_decode_op6(oc, b_list[i], b_list[j], vl)
                    if ed is not None and ed[3] not in b_set and ed[3] not in s1_defs:
                        s1_defs[ed[3]] = ed
        for first_o, second_o, r_first in ((o1, o2, r1s), (o2, o1, r2s)):
            for ef in r_first:
                ext_pool = list(dict.fromkeys(b_and_s1 + [e[3] for e in ef]))
                for xv in ext_pool:
                    for oc in range(6):
                        bridge = _rb_decode_op6(oc, first_o, xv, vl)
                        if bridge is not None and bridge[3] == second_o:
                            cand_raw = list(ef)
                            if xv not in b_set and xv not in {e[3] for e in ef} and xv in s1_defs:
                                cand_raw.append(s1_defs[xv])
                            cand_raw.append(bridge)
                            td = _topo_dedup(cand_raw)
                            if td is not None and len(td) < max_ops and (best_dag is None or len(td) < len(best_dag)):
                                best_dag = td
        return best_dag

    # len(o_vals) == 3: direct union + 1-hop `o_j -> o_k` pair bridging
    r0s = recs_by_o.get(o_vals[0], ())[:6]
    r1s = recs_by_o.get(o_vals[1], ())[:6]
    r2s = recs_by_o.get(o_vals[2], ())[:6]
    for e0 in r0s:
        for e1 in r1s:
            if len(e0) + len(e1) >= max_ops:
                continue
            for e2 in r2s:
                td = _topo_dedup(e0 + e1 + e2)
                if td is not None and len(td) < max_ops and (best_dag is None or len(td) < len(best_dag)):
                    best_dag = td

    s1_defs_3: dict[int, tuple[str, int, int, int]] = {}
    for i in range(len(b_list)):
        for j in range(i, len(b_list)):
            for oc in range(6):
                ed = _rb_decode_op6(oc, b_list[i], b_list[j], vl)
                if ed is not None and ed[3] not in b_set and ed[3] not in s1_defs_3:
                    s1_defs_3[ed[3]] = ed
    r_lists_3 = [recs_by_o.get(ov, ())[:4] for ov in o_vals]
    for idx_j in range(3):
        for idx_k in range(3):
            if idx_k == idx_j:
                continue
            idx_m = 3 - idx_j - idx_k
            o_j, o_k = o_vals[idx_j], o_vals[idx_k]
            for ej in r_lists_3[idx_j]:
                ext_3 = list(dict.fromkeys(b_and_s1 + [e[3] for e in ej]))
                for xv in ext_3:
                    for oc in range(6):
                        br = _rb_decode_op6(oc, o_j, xv, vl)
                        if br is not None and br[3] == o_k:
                            cand_p = list(ej)
                            if xv not in b_set and xv not in {e[3] for e in ej} and xv in s1_defs_3:
                                cand_p.append(s1_defs_3[xv])
                            cand_p.append(br)
                            for em in r_lists_3[idx_m]:
                                td = _topo_dedup(cand_p + list(em))
                                if td is not None and len(td) < max_ops and (best_dag is None or len(td) < len(best_dag)):
                                    best_dag = td
    return best_dag


def _compile_cone_slice_repl(
    regs_at_L: list[Optional[int]],
    preserved_regs: set[int],
    reg_outputs: list[tuple[int, int]],
    edges_ordered: list[tuple[str, int, int, int]],
    vl: int,
    n_regs: int,
) -> Optional[list[Instruction]]:
    """
    Lower acyclic replacement `edges_ordered` directly onto `[0..n_regs-1]` without disturbing
    `preserved_regs`, leaving every `(r_out, v_out)` in `reg_outputs` at window exit.
    """
    out_val_to_reg: dict[int, int] = {}
    out_reg_to_val: dict[int, int] = {}
    for r_o, v_o in reg_outputs:
        if r_o in preserved_regs or v_o in out_val_to_reg or r_o in out_reg_to_val:
            return None
        out_val_to_reg[v_o] = r_o
        out_reg_to_val[r_o] = v_o

    # Schedule edges in dependency- & register-liveness order so multi-output writes land cleanly into target regs
    cur_regs = list(regs_at_L)
    out_vals_needed = set(out_val_to_reg.keys())
    repl: list[Instruction] = []
    rem_edges = list(edges_ordered)

    def _find_reg(val: int) -> Optional[int]:
        for r in preserved_regs:
            if cur_regs[r] == val:
                return r
        for r, v in enumerate(cur_regs):
            if v == val:
                return r
        return None

    while rem_edges:
        use_rem: Counter[int] = Counter()
        for _, ua, ub, _ in rem_edges:
            use_rem[ua] += 1
            if ub != ua:
                use_rem[ub] += 1

        def _ready_score(ei: int) -> Optional[tuple[int, int, int]]:
            op_e, ea, eb, erv = rem_edges[ei]
            ra_e = _find_reg(ea)
            rb_e = _find_reg(eb)
            if ra_e is None or rb_e is None:
                return None
            after_n = {x for x, cnt_x in use_rem.items() if cnt_x > ((1 if x == ea else 0) + (1 if x == eb else 0))} | out_vals_needed
            def _safe_r(r: int) -> bool:
                if r in preserved_regs:
                    return False
                cv = cur_regs[r]
                if cv is None:
                    return True
                if cv in out_val_to_reg and out_val_to_reg[cv] == r and cv != erv:
                    return False
                if cv in after_n:
                    return any(r2 != r and cur_regs[r2] == cv for r2 in range(n_regs))
                return True
            t_r = out_val_to_reg.get(erv)
            lands_target = 1 if (t_r is not None and _safe_r(t_r)) else 0
            # Count how many pending output registers have their blocker's last read satisfied by this edge
            unblocks = 0
            for ro, vo in out_reg_to_val.items():
                cv_ro = cur_regs[ro]
                if cv_ro is not None and cv_ro != vo and cv_ro in (ea, eb) and cv_ro not in after_n:
                    unblocks += 1
            is_dead_or_scratch = 0 if (t_r is None or lands_target) else -1
            return (lands_target, unblocks, is_dead_or_scratch)

        best_ei = None
        best_sc = None
        for ei in range(len(rem_edges)):
            sc_e = _ready_score(ei)
            if sc_e is not None:
                if best_sc is None or sc_e > best_sc:
                    best_sc = sc_e
                    best_ei = ei
        if best_ei is None:
            return None

        op, a, b, rv = rem_edges.pop(best_ei)
        ra = _find_reg(a)
        rb = _find_reg(b)
        if ra is None or rb is None or apply_op(op, a, b, vl) != rv:
            return None

        future_needed: set[int] = set(out_vals_needed)
        for _, ua, ub, _ in rem_edges:
            future_needed.add(ua)
            future_needed.add(ub)

        target_r = out_val_to_reg.get(rv)
        dst: Optional[int] = None
        def _is_safe_dst(r: int) -> bool:
            if r in preserved_regs:
                return False
            cv = cur_regs[r]
            if cv is None:
                return True
            if cv in out_val_to_reg and out_val_to_reg[cv] == r and cv != rv:
                return False
            if cv in future_needed:
                return any(r2 != r and cur_regs[r2] == cv for r2 in range(n_regs))
            return True

        if target_r is not None and _is_safe_dst(target_r):
            dst = target_r
        else:
            for r in range(n_regs):
                if cur_regs[r] is None and r not in preserved_regs and r not in out_reg_to_val:
                    dst = r
                    break
            if dst is None:
                for r in range(n_regs):
                    if _is_safe_dst(r) and r not in out_reg_to_val:
                        dst = r
                        break
            if dst is None:
                for r in range(n_regs):
                    if _is_safe_dst(r):
                        dst = r
                        break
        if dst is None:
            return None
        repl.append(Instruction(op=op, src1=ra, src2=rb, dst=dst))
        cur_regs[dst] = rv

    for r_o, v_o in reg_outputs:
        if cur_regs[r_o] != v_o:
            return None
    for r_p in preserved_regs:
        if cur_regs[r_p] != regs_at_L[r_p]:
            return None
    return repl


def gpu_cone_lns_polish(
    puzzle: Puzzle,
    prog: list[Instruction],
    *,
    time_budget_s: float = 20.0,
    sa_threads: int = 1,
    max_s2: int = 24_576,
    max_s3: int = 1_500_000,
    out_diag: Optional[dict] = None,
) -> list[Instruction]:
    """
    Closer 2 (`GPU-CONE-LNS`) Single-T4 Depth-5/6 Macro-Window GPU Rebuilder:
      - Window Type A: Contiguous 48-reg slices `[L, R]` (`6 <= R-L <= 14`) spliced cleanly with 0 spills.
      - Window Type B: Exclusive DAG target/trunk cones (`|W| = 6..16` ops, `|B_live| <= 42`) lowered via `compile_dag`.
    """
    from src.sa_engine import extract_program_defs

    t0 = time.monotonic()
    best = list(prog)
    if len(best) < 8 or not has_gpu_mitm():
        return best
    lib = get_mitm2_clib()
    if lib is None:
        return best

    vl = int(puzzle.value_limit)
    n_regs = int(puzzle.registers)
    seeds_set = {s for s in puzzle.seeds if 0 < s <= vl}
    targets_set = set(puzzle.targets)
    windows_run = 0
    commits = 0
    dev_pick = 0

    def _replay_trace(p_cur: list[Instruction]) -> tuple[list[list[Optional[int]]], list[set[int]]]:
        states: list[list[Optional[int]]] = []
        prods: list[set[int]] = []
        regs: list[Optional[int]] = [None] * n_regs
        for i_s, sv in enumerate(puzzle.seeds):
            if i_s < n_regs:
                regs[i_s] = sv
        states.append(list(regs))
        prod_now = set(seeds_set)
        prods.append(set(prod_now))
        for ins in p_cur:
            a = regs[ins.src1]; b = regs[ins.src2]
            rv = apply_op(ins.op, a, b, vl) if (a is not None and b is not None) else None
            if rv is None:
                return [], []
            regs[ins.dst] = rv
            prod_now.add(rv)
            states.append(list(regs))
            prods.append(set(prod_now))
        return states, prods

    # Pass A: Window Type A (48-Reg Contiguous Slices `[L, R]`)
    improved_round = True
    while improved_round and (time.monotonic() - t0) < float(time_budget_s) * 0.40:
        improved_round = False
        states, prods = _replay_trace(best)
        if not states:
            break
        n_inst = len(best)
        cand_windows: list[tuple[int, int, list[int], list[tuple[int, int]], set[int], list[int]]] = []
        # Step windows across [6..14] prioritizing longer windows with few outputs
        for wlen in (12, 10, 8, 14, 6):
            if wlen >= n_inst:
                continue
            step_str = max(2, wlen // 3)
            for L in range(0, n_inst - wlen + 1, step_str):
                R = L + wlen
                regs_L = states[L]
                regs_R = states[R]
                b_vals = sorted({v for v in regs_L if v is not None and 0 < v <= vl})
                if not (3 <= len(b_vals) <= 48):
                    continue
                # Backward liveness over suffix prog[R:]
                written_suf: set[int] = set()
                live_in_suf: set[int] = set()
                for ins_s in best[R:]:
                    if ins_s.src1 not in written_suf:
                        live_in_suf.add(ins_s.src1)
                    if ins_s.src2 not in written_suf:
                        live_in_suf.add(ins_s.src2)
                    written_suf.add(ins_s.dst)
                # Exclude targets produced anywhere outside [L, R)
                prod_suf = set()
                rr_tmp = list(regs_R)
                for ins_s in best[R:]:
                    av, bv = rr_tmp[ins_s.src1], rr_tmp[ins_s.src2]
                    if av is not None and bv is not None:
                        rv_s = apply_op(ins_s.op, av, bv, vl)
                        if rv_s is not None:
                            rr_tmp[ins_s.dst] = rv_s
                            prod_suf.add(rv_s)
                prod_out_lr = prods[L] | prod_suf
                slice_tgts = [t for t in targets_set if t in prods[R] and t not in prod_out_lr]

                preserved_regs = {r for r in live_in_suf if regs_L[r] is not None and regs_R[r] == regs_L[r]}
                reg_outs = [(r, int(regs_R[r])) for r in sorted(live_in_suf) if r not in preserved_regs and regs_R[r] is not None]
                # Skip tricky windows needing same value copied into 2 regs or invalid state
                out_v_list = [v for _, v in reg_outs]
                if len(set(out_v_list)) != len(out_v_list):
                    continue
                o_vals = list(dict.fromkeys(out_v_list + slice_tgts))
                if 1 <= len(o_vals) <= 3:
                    cand_windows.append((wlen, -len(o_vals), [L, R], reg_outs, preserved_regs, o_vals))

        cand_windows.sort(key=lambda it: (len(it[5]), -it[0]))
        tried_lr: set[tuple[int, int]] = set()
        for wlen, _, lr, reg_outs, preserved_regs, o_vals in cand_windows[:40]:
            if (time.monotonic() - t0) >= float(time_budget_s) * 0.40:
                break
            L, R = lr
            if (L, R) in tried_lr:
                continue
            tried_lr.add((L, R))
            b_vals = sorted({int(v) for v in states[L] if v is not None and 0 < v <= vl})[:48]
            windows_run += 1
            recs_by_o, s1_py = _gpu_cone_extract_recipes(
                lib, b_vals, o_vals, vl, sa_threads=sa_threads, max_s2=max_s2, max_s3=max_s3,
                max_tot_cost=(7 if (len(o_vals) == 1 or wlen >= 9) else 6),
                dev_override=(dev_pick % 2) if _GPU_RPC_CLIENT is None else None,
            )
            dev_pick += 1
            dag_e = _assemble_multi_output_cone(o_vals, recs_by_o, b_vals, s1_py, vl, max_ops=wlen)
            if not dag_e or len(dag_e) >= wlen:
                continue
            repl = _compile_cone_slice_repl(states[L], preserved_regs, reg_outs, dag_e, vl, n_regs)
            if repl is not None and len(repl) < wlen:
                cand_p = best[:L] + repl + best[R:]
                ok_v, _, _ = quick_verify(puzzle, cand_p)
                if ok_v and len(cand_p) < len(best):
                    best = remove_dead_ops(puzzle, cand_p)
                    commits += 1
                    improved_round = True
                    break

    # Pass B: Window Type B (Exclusive DAG Target-Cone Rebuilder `|W| = 6..16`, `|B_live| <= 42`)
    while (time.monotonic() - t0) < float(time_budget_s) - 0.8:
        cur_defs = extract_program_defs(puzzle, best) or {}
        if not cur_defs:
            break
        consumers: dict[int, set[int]] = defaultdict(set)
        for rv, (_, a, b) in cur_defs.items():
            if a in cur_defs:
                consumers[a].add(rv)
            if b in cur_defs and b != a:
                consumers[b].add(rv)
        # Estimate marginal exclusive cone size per target / high-fanout trunk
        excl_cones: list[tuple[int, list[int], set[int]]] = []
        non_s_tgts = [t for t in puzzle.targets if t in cur_defs]
        def _exclusive_cone(roots: list[int]) -> set[int]:
            cone: set[int] = set(roots)
            changed_c = True
            while changed_c:
                changed_c = False
                for u in list(cone):
                    _, a, b = cur_defs[u]
                    for p in (a, b):
                        if p in cur_defs and p not in cone and consumers[p].issubset(cone):
                            cone.add(p)
                            changed_c = True
            return cone

        for t in non_s_tgts:
            ec = _exclusive_cone([t])
            if 5 <= len(ec) <= 16:
                excl_cones.append((len(ec), [t], ec))
        # Also include high-fanout internal hub cones and nearby target pairs
        hub_cands = sorted(
            [rv for rv, cs in consumers.items() if rv not in targets_set and len(cs) >= 2],
            key=lambda rv: (-len(consumers[rv]), -rv.bit_length()),
        )[:24]
        for hv in hub_cands:
            ec = _exclusive_cone([hv])
            if 5 <= len(ec) <= 16:
                excl_cones.append((len(ec), [hv], ec))
        # Also try pairs of nearby targets sharing intermediates
        for idx_i in range(min(len(non_s_tgts), 24)):
            ti = non_s_tgts[idx_i]
            for idx_j in range(idx_i + 1, min(len(non_s_tgts), idx_i + 4)):
                tj = non_s_tgts[idx_j]
                ec = _exclusive_cone([ti, tj])
                if 7 <= len(ec) <= 16:
                    excl_cones.append((len(ec), [ti, tj], ec))
        excl_cones.sort(key=lambda it: (-it[0], len(it[1])))
        if not excl_cones:
            break

        committed_b = False
        for w_sz, o_vals, ec_set in excl_cones[:16]:
            if (time.monotonic() - t0) >= float(time_budget_s) - 0.8:
                break
            surviving = {k: v for k, v in cur_defs.items() if k not in ec_set}
            # Direct boundary inputs consumed inside ec_set + smallest/highest-fanout surviving nodes (<= 42)
            req_b_in: list[int] = []
            for u in ec_set:
                _, a, b = cur_defs[u]
                if a not in ec_set and a not in req_b_in:
                    req_b_in.append(a)
                if b not in ec_set and b not in req_b_in:
                    req_b_in.append(b)
            # Filter out values depending on ec_set to preserve strict DAG acyclicity
            surv_anc_ok: set[int] = set(seeds_set)
            prog_ok = True
            while prog_ok:
                prog_ok = False
                for rv, (_, a, b) in surviving.items():
                    if rv not in surv_anc_ok and a in surv_anc_ok and b in surv_anc_ok:
                        surv_anc_ok.add(rv)
                        prog_ok = True
            b_live_cands = [v for v in req_b_in if v in surv_anc_ok]
            extra_surv = sorted(
                (v for v in surv_anc_ok if v not in b_live_cands),
                key=lambda v: (0 if v in seeds_set else 1, -len(consumers.get(v, ())), v.bit_length()),
            )
            b_vals = list(dict.fromkeys(b_live_cands + extra_surv))[:42]
            if len(b_vals) < 3:
                continue
            windows_run += 1
            recs_by_o, s1_py = _gpu_cone_extract_recipes(
                lib, b_vals, o_vals, vl, sa_threads=sa_threads, max_s2=max_s2, max_s3=max_s3,
                max_tot_cost=(7 if (len(o_vals) == 1 or w_sz >= 9) else 6),
                dev_override=(dev_pick % 2) if _GPU_RPC_CLIENT is None else None,
            )
            dev_pick += 1
            dag_e = _assemble_multi_output_cone(o_vals, recs_by_o, b_vals, s1_py, vl, max_ops=w_sz)
            if not dag_e or len(dag_e) >= w_sz:
                continue
            cand_defs = dict(surviving)
            for op, a, b, rv in dag_e:
                if rv in surviving or rv in seeds_set:
                    continue
                cand_defs[rv] = (op, a, b)
            try:
                p_new = remove_dead_ops(
                    puzzle,
                    compile_dag(puzzle, cand_defs, n_trials=64, max_time_s=0.65, n_threads=max(1, int(sa_threads))),
                )
                ok_n, _, _ = quick_verify(puzzle, p_new)
                if ok_n and len(p_new) < len(best):
                    best = p_new
                    commits += 1
                    committed_b = True
                    break
            except Exception:
                pass
        if not committed_b:
            break

    if out_diag is not None:
        out_diag.clear()
        out_diag.update({
            "windows_run": windows_run,
            "commits": commits,
            "start_len": len(prog),
            "best_len": len(best),
            "dt_s": time.monotonic() - t0,
        })
    return best
