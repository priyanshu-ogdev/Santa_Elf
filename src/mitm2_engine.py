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
from collections import defaultdict
from typing import Optional

from src.utils import Instruction, Puzzle, apply_op, diag_info, diag_warn, ensure_cuda_path, record_stage_time
from src.verifier import verify_program
from src.dag_compiler import compile_dag
from src.postpass import remove_dead_ops

import contextlib
import gc
import threading

# Detect optional CuPy CUDA GPU support gracefully (never required on CPU systems)
_HAS_CUPY_GPU: Optional[bool] = None
_GPU_WORKER_SLOT: Optional[int] = None
_GPU_MULTI_ACTIVE: bool = False
_GPU_SERVER_LOCAL: bool = False
_GPU_ALLOW_CUPY_INIT: bool = True
_GPU_RPC_CLIENT: Optional[tuple] = None  # (slot_id, req_qs_list, reply_qs, n_gpus, busy_arr)
_CUDA_COMPILE_LOCK = threading.Lock()
_CUDA_KERNELS_CACHE: dict[int, tuple] = {}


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


def set_gpu_rpc_client(slot: int, req_q, reply_qs: list, n_gpus: int = 2, busy_arr=None) -> None:
    """Route worker GPU probes to dedicated persistent Dual-T4 GPU Server processes."""
    global _GPU_RPC_CLIENT
    req_qs = list(req_q) if isinstance(req_q, (list, tuple)) else [req_q]
    _GPU_RPC_CLIENT = (int(slot), req_qs, list(reply_qs), max(1, int(n_gpus)), busy_arr)


def clear_gpu_rpc_client() -> None:
    """Detach worker GPU RPC client cleanly."""
    global _GPU_RPC_CLIENT
    _GPU_RPC_CLIENT = None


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
    if _GPU_ALLOW_CUPY_INIT and _GPU_RPC_CLIENT is None:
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
        if ((old >> shift) == rv) return;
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
        if (old == key) return;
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
"""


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
                ks = (k_ins, k_dir, k_l1, k_xy, k_sq, k_yj, k_bfs, k_xytr, k_tp, k_res, k_back, k_bd1, k_bd2, k_fmb, k_near)
                # Eagerly materialize NVRTC modules serially inside the compile lock so Dual-T4
                # worker threads never race in CuPy `assemble_cupy_compiler_options`.
                for k_obj in ks:
                    if getattr(type(k_obj), "__module__", "").startswith("cupy"):
                        _ = k_obj.kernel
                _CUDA_KERNELS_CACHE[dev_id] = ks
            diag_info("cuda_nvrtc", f"Compiled 15 NVRTC kernels cleanly on GPU {dev_id}")
            return _CUDA_KERNELS_CACHE[dev_id]
        except Exception as exc:
            _CUDA_LAST_ERROR = f"NVRTC compilation failed on GPU {dev_id}: {exc!r}"
            diag_warn("cuda_nvrtc", _CUDA_LAST_ERROR, exc, fatal_in_strict=True)
            return None


_MITM2_CPP_SOURCE = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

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
        uint32_t s1_cap = std::min<uint32_t>((uint32_t)s1_all.size(), 2400u);
        // Step through s1_all evenly if larger than 2400
        std::vector<uint32_t> s1_pick;
        s1_pick.reserve(s1_cap);
        if (s1_all.size() <= s1_cap) {
            s1_pick = s1_all;
        } else {
            double stride = (double)s1_all.size() / (double)s1_cap;
            for (uint32_t k = 0; k < s1_cap; ++k) s1_pick.push_back(s1_all[(size_t)(k * stride)]);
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
    int& total_cost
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

    // 2. Check rem = X * y +- Z with y in S0/S1[:600], X in sorted_val
    uint32_t y_lim = std::min<uint32_t>(tbl.end_s1, 900u);
    const auto& sv = tbl.sorted_val;
    for (uint32_t y_idx = 0; y_idx < y_lim; ++y_idx) {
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
        if (best_c > 4) {
            uint32_t b_lim = std::min<uint32_t>(tbl->end_s1, 32u);
            for (uint32_t b_idx = 0; b_idx < b_lim; ++b_idx) {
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
    if off_b == 116 or off_b == 118:
        if yv <= 1 or (off_b == 116 and yv <= 0):
            return None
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
):
    """
    Sort `n_dict` unique `uint64` dictionary keys on GPU using quantile-split recursive
    bucketing so peak Thrust `cp.argsort` temporary allocation never exceeds ~400 MB.
    When `zero_copy_meta_gpu` is supplied, extracts costs and keeps `pool_didx` directly on
    GPU to avoid >1.5 GB Host<->GPU PCIe transfers; otherwise returns host `uint32` `pool_didx_h`.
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
        if use_zc:
            cost_gpu = cp.ascontiguousarray((zero_copy_meta_gpu[ord_all] & cp.uint64(0x3F)).astype(cp.uint8))
            return pool_gpu, cost_gpu, ord_all
        pool_didx_h = cp.asnumpy(ord_all).astype(np.uint32, copy=False)
        cost_gpu = cp.asarray((dict_meta_h[pool_didx_h] & np.uint64(0x3F)).astype(np.uint8))
        del ord_all
        return pool_gpu, cost_gpu, pool_didx_h

    pool_gpu = cp.empty(n_dict, dtype=cp.uint64)
    cost_gpu = cp.empty(n_dict, dtype=cp.uint8)
    pool_didx_out = cp.empty(n_dict, dtype=cp.uint32) if use_zc else np.empty(n_dict, dtype=np.uint32)

    n_buckets = max(8, min(20, n_dict // max(1, int(bucket_max) // 2)))
    sample_step = max(1, n_dict // 65536)
    samp_raw = dict_vals_h[:n_dict:sample_step] if dict_vals_h is not None else cp.asnumpy(dv_view[:n_dict:sample_step])
    samp = np.sort(samp_raw)
    split_pos = np.linspace(0, len(samp) - 1, n_buckets + 1, dtype=np.int64)[1:-1]
    splits = [int(x) for x in np.unique(samp[split_pos])] if len(samp) > 2 else []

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
    if 0 < split_32 < n_pool:
        lo_budget = max(1, int(rem_y * 0.65))
        lo_stride = max(1, split_32 // lo_budget)
        lo_start = (lo_stride // 2) if ((y_shard_offset & 1) and lo_stride > 1) else 0
        lo_idx = cp.arange(lo_start, split_32, lo_stride, dtype=cp.int64)[:lo_budget]
        hi_budget = max(1, rem_y - int(len(lo_idx)))
        hi_span = n_pool - split_32
        hi_stride = max(1, hi_span // hi_budget)
        hi_start = split_32 + ((hi_stride // 2) if ((y_shard_offset & 1) and hi_stride > 1) else 0)
        hi_idx = cp.arange(hi_start, n_pool, hi_stride, dtype=cp.int64)[:hi_budget]
        y_idx = cp.concatenate([lo_idx, hi_idx])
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
            base_costs=base_costs,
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
                    )
                    for d_i in range(n_g)
                ]
                merged: dict[int, tuple[int, list[tuple[str, int, int, int]]]] = {}
                for d_i, fut in enumerate(futs):
                    res_d = fut.result()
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
            round2_expand_fn,
        )
    except Exception as exc:
        err_dev = dev_id_box[0]
        _CUDA_LAST_ERROR = f"GPU probe failed on device={err_dev}: {exc!r}"
        is_oom = "OutOfMemory" in type(exc).__name__ or "out of memory" in str(exc).lower()
        diag_warn("gpu_mitm2", _CUDA_LAST_ERROR, exc, fatal_in_strict=(not is_oom))
        exc.__traceback__ = None
        del exc
        gc.collect()
        try:
            import cupy as cp_e  # type: ignore
            if err_dev is not None:
                with cp_e.cuda.Device(err_dev):
                    cp_e.get_default_memory_pool().free_all_blocks()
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
            if err_dev_f is not None:
                with cp_f.cuda.Device(err_dev_f):
                    cp_f.get_default_memory_pool().free_all_blocks()
        except Exception as exc_f:
            diag_warn("gpu_cleanup", f"Failed freeing CuPy memory pool on GPU {err_dev_f}", exc_f)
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
            base_costs=base_costs, round2_expand_fn=round2_expand_fn,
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
) -> dict[int, tuple[int, list[tuple[str, int, int, int]]]]:
    """Single isolated GPU probe execution frame so all CuPy buffers clear deterministically before retry/exit."""
    import numpy as np  # type: ignore

    dev_id: Optional[int] = None
    ht_gpu = dict_vals = dict_meta = d_count = s1_gpu = s0_gpu = s0_costs_g = None
    dict_vals_h = dict_meta_h = pool_gpu = cost_gpu = pool_didx_h = pool_didx_gpu = None
    y_arr = yc_arr = pivots_gpu = best_gpu = topk_gpu = rem_slots_gpu = None
    with _gpu_device_lock(
        dev_pref, n_devs=n_devs, allow_steal=(dev_override is None and not _GPU_SERVER_LOCAL)
    ) as dev_id:
        dev_id_box[0] = dev_id
        with cp.cuda.Device(dev_id):
            try:
                pool_obj = cp.get_default_memory_pool()
                try:
                    pool_obj.free_all_blocks()
                except Exception:
                    pass
                used_fn = getattr(pool_obj, "used_bytes", None)
                pool_used_b = int(used_fn()) if callable(used_fn) else 0
                eff_max_s2 = int(max_s2)
                eff_max_y = min(16_000_000, int(max_y))
                mem_info_fn = getattr(getattr(cp.cuda, "runtime", None), "memGetInfo", None)
                safe_vram = 13 << 30
                if callable(mem_info_fn):
                    try:
                        free_b, total_b = mem_info_fn()
                        safe_vram = max(256 << 20, min(int(free_b) - (550 << 20), int(total_b * 0.92) - pool_used_b))
                        eff_max_s2 = min(eff_max_s2, max(200_000, int(max(0, safe_vram - (2 << 30))) // 22))
                        pool_obj.set_limit(size=min(int(total_b * 0.93), pool_used_b + safe_vram))
                    except Exception:
                        try:
                            pool_obj.set_limit(fraction=0.92)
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
                    try:
                        cp.get_default_memory_pool().free_all_blocks()
                    except Exception:
                        pass

                    # Choose (ht_pow, max_n_native) strictly within 28-bit `dict_meta` addressing (`<= 2^28 - 2`),
                    # post-offload bucketed sort (`~24 B/node` peak VRAM, <= 0.60 load).
                    max_28b_alloc = (1 << 28) - 2
                    max_28b_native = 266_500_000
                    ht_pow = 29
                    while ht_pow > 18:
                        ht_bytes = (1 << ht_pow) * 8
                        if ht_bytes <= int(safe_vram * 0.56):
                            max_fit_p = int((1 << ht_pow) * 0.60)
                            rem_vram = max(0, int(safe_vram) - ht_bytes - (650 << 20))
                            max_n_by_mem = rem_vram // 24
                            cand_n = min(eff_max_s2, max_fit_p, max_n_by_mem, max_28b_native)
                            if ht_pow == 29 and cand_n <= int((1 << 28) * 0.58):
                                ht_pow -= 1
                                continue
                            if (1 << (ht_pow - 1)) * 0.58 >= cand_n * 1.02:
                                ht_pow -= 1
                                continue
                            break
                        ht_pow -= 1
                    ht_cap = 1 << ht_pow
                    max_fit = int(ht_cap * 0.60)
                    rem_vram = max(0, int(safe_vram) - ht_cap * 8 - (650 << 20))
                    max_n_native = max(50_000, min(eff_max_s2, max_fit, rem_vram // 24, max_28b_native))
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
                                chunk_a = min(a_cnt - ak, max(1, 32_000_000 // max(1, nb_t)))
                                if chunk_a == 1 and nb_t > 32_000_000:
                                    ia_one = a_s + a_off + ak * a_step
                                    for bo in range(b_s, b_e, 32_000_000):
                                        if cur_c >= stop_t or cur_c >= (dict_alloc - guard_m):
                                            break
                                        nb_s = min(32_000_000, b_e - bo)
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
                        # Record BFS peak VRAM and select Zero-Copy GPU metadata when free VRAM permits
                        # (avoids >2.5 GB Host<->GPU PCIe DMA per wave), else offload metadata to Host RAM.
                        _record_gpu_peak_stats(dev_id, n_dict, 0, cp)
                        is_real_cupy = getattr(type(dict_vals), "__module__", "").startswith("cupy")
                        ht_bytes_cur = (1 << ht_pow) * 8
                        dict_bytes_cur = int(dict_alloc) * 16
                        avail_zc = max(0, int(safe_vram) - ht_bytes_cur - dict_bytes_cur)
                        use_zero_copy = bool(is_real_cupy and avail_zc >= int(n_dict) * 13 + (1200 << 20))
                        try:
                            cp.get_default_memory_pool().free_all_blocks()
                        except Exception:
                            pass
                        if use_zero_copy:
                            pool_gpu, cost_gpu, pool_didx_gpu = _bucketed_sort_dict(
                                cp, dict_vals, None, None, n_dict,
                                bucket_max=8_000_000, zero_copy_meta_gpu=dict_meta,
                            )
                        else:
                            dict_vals_h = cp.asnumpy(dict_vals[:n_dict])
                            dict_meta_h = cp.asnumpy(dict_meta[:n_dict])
                            dict_meta = None
                            try:
                                cp.get_default_memory_pool().free_all_blocks()
                            except Exception:
                                pass
                            pool_gpu, cost_gpu, pool_didx_h = _bucketed_sort_dict(
                                cp, dict_vals, dict_vals_h, dict_meta_h, n_dict, bucket_max=8_000_000,
                            )
                            dict_vals = None
                        n_pool = int(len(pool_gpu))
                        if n_pool == 0:
                            return {}
                        try:
                            cp.get_default_memory_pool().free_all_blocks()
                        except Exception:
                            pass

                        y_arr, yc_arr = _build_y_bank(
                            cp, pool_gpu, cost_gpu, s0_gpu, s1_gpu, eff_max_y, y_shard_offset, sh_u, tag_mask,
                            s0_costs_gpu=s0_costs_g,
                        )
                        del s0_costs_g
                        n_y = int(len(y_arr))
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
                                    f_idx_g = cp.asarray(np.array(fetch, dtype=np.uint32))
                                    f_v = cp.asnumpy(dict_vals[f_idx_g])
                                    f_m = cp.asnumpy(dict_meta[f_idx_g])
                                else:
                                    f_v = dict_vals_h[fetch]
                                    f_m = dict_meta_h[fetch]
                                next_f: set[int] = set()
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
                                if pa < 0 or dv_i in s0_set:
                                    return True
                                if dv_i in seen_l:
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
                                if apply_op(op_s, va_i, vb_i, vl) != dv_i:
                                    return False
                                seen_l.add(dv_i)
                                out_l.append((op_s, va_i, vb_i, dv_i))
                                return True

                            for orig_v, di in val_to_didx.items():
                                if orig_v in s0_set:
                                    memo_val_recs[orig_v] = []
                                else:
                                    st_out: list[tuple[str, int, int, int]] = []
                                    ok_t = _trace_d(di, set(s0_set), set(), st_out)
                                    memo_val_recs[orig_v] = st_out if ok_t else None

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

                        def _run_probe_pass(qv_g, qt_g, qbc_g, nq_c: int, out_best_g, topk_g=0, rem_g=0, coll_rem: int = 0, rad_override: Optional[int] = None):
                            use_rad = max(1, min(63, int(eff_off_rad if rad_override is None else rad_override)))
                            k_dir(((nq_c + blk - 1) // blk,), (blk,), (qv_g, qt_g, qbc_g, np.uint32(nq_c), ht_gpu, ht_mask, np.uint32(shift), out_best_g))
                            nl1 = int(len(s1_gpu))
                            if nl1 > 0:
                                tot_l1 = nq_c * nl1
                                k_l1(((tot_l1 + blk - 1) // blk,), (blk,), (qv_g, qt_g, qbc_g, np.uint32(nq_c), s1_gpu, np.uint32(nl1), np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift), out_best_g))
                            q_chunk = max(1, min(nq_c, 32_000_000 // max(1, n_y)))
                            for q_off in range(0, nq_c, q_chunk):
                                qc = min(q_chunk, nq_c - q_off)
                                tot_xy = qc * n_y
                                grid_xy = ((tot_xy + blk - 1) // blk,)
                                k_yj(grid_xy, (blk,), (qv_g, qt_g, qbc_g, np.uint32(q_off), np.uint32(qc), y_arr, yc_arr, np.uint32(n_y), np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift), out_best_g))
                                k_sq(grid_xy, (blk,), (qv_g, qt_g, qbc_g, np.uint32(q_off), np.uint32(qc), y_arr, yc_arr, np.uint32(n_y), np.uint64(vl), ht_gpu, ht_mask, np.uint32(shift), out_best_g))
                                k_xytr(
                                    grid_xy, (blk,),
                                    (
                                        qv_g, qt_g, qbc_g, np.uint32(q_off), np.uint32(qc),
                                        pool_gpu, cost_gpu, np.uint32(n_pool),
                                        pivots_gpu, np.uint32(n_piv), np.uint32(piv_step),
                                        y_arr, yc_arr, np.uint32(n_y),
                                        np.uint64(vl), np.int32(use_rad),
                                        np.uint32(max_rem_bits), np.uint32(coll_rem),
                                        ht_gpu, ht_mask, np.uint32(shift),
                                        out_best_g, topk_g, rem_g,
                                    ),
                                )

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
                                if pref_st and pref_st[-1][3] not in (tv_out, qv):
                                    pass
                                if bop != 0 and not pref_st and tv_out not in seen_w:
                                    be = _bop_tail_edge(bop, bn, qv, tv_out)
                                    if be is not None and be[3] not in seen_w:
                                        steps_q.append(be)
                                        seen_w.add(be[3])
                                if tv_out in seen_w and len(steps_q) < gate_c:
                                    if all(apply_op(st[0], st[1], st[2], vl) == st[3] for st in steps_q):
                                        decoded_recs.append((tv_out, steps_q))
                            return decoded_recs

                        results: dict[int, tuple[int, list[tuple[str, int, int, int]]]] = {}
                        # Dense Low-Cost Exact Join (`k_mitm_y_join` across ALL cost<=5 nodes up to 524k on raw bop==0 core queries)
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
                                    dq_chunk = max(1, min(nc_q, 32_000_000 // max(1, n_dy)))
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
                            dense_y_g = dense_yc_g = dense_best_g = near_best_g = near_rem_g = None

                        s1_rem_chunks: list[tuple] = []
                        near_s2_items: list[tuple[int, int, int, int, list[tuple[str, int, int, int]], list[tuple[str, int, int, int]], bool]] = []
                        for fq_off in range(0, n_q_all, 60000):
                            fq_sub = flat_q[fq_off : fq_off + 60000]
                            n_q = len(fq_sub)
                            if fq_off > 0:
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
                            _run_probe_pass(q_vals_g, q_tidx_g, q_basec_g, n_q, best_gpu, topk_gpu, rem_slots_gpu, 1 if enable_stage2 else 0)
                            if k_near is not None and n_pool >= 16:
                                try:
                                    near_best_g = cp.asarray(np.full(n_tgt_q * 8, sentinel_fill, dtype=np.uint64))
                                    near_rem_g = cp.asarray(np.full(n_tgt_q * 16, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)) if enable_stage2 else 0
                                    k_near(
                                        ((((n_q * 32) + blk - 1) // blk),), (blk,),
                                        (
                                            q_vals_g, q_tidx_g, q_basec_g, np.uint32(0), np.uint32(n_q),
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
                                    for pk_n in nb_h:
                                        pk_i = int(pk_n)
                                        tc_n = (pk_i >> 58) & 0x3F
                                        if tc_n >= 63 or pk_i == int(sentinel_fill):
                                            continue
                                        qi_n = (pk_i >> 42) & 0xFFFF
                                        pidx_n = (pk_i >> 14) & 0xFFFFFFF
                                        sgn_n = pk_i & 1
                                        if qi_n < n_q and pidx_n < n_pool:
                                            raw_nb.append((qi_n, pidx_n, sgn_n))
                                            near_pis.add(pidx_n)
                                    for rpk_n in nr_h:
                                        rk_i = int(rpk_n)
                                        if rk_i == 0xFFFFFFFFFFFFFFFF:
                                            continue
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
                                    near_best_g = near_rem_g = None
                            del q_vals_g, q_tidx_g, q_basec_g
                            best_host = cp.asnumpy(best_gpu)
                            s1_pk_list = [(int(best_host[ti]), None, c_cap, []) for ti, (_, c_cap, _) in enumerate(target_queries)]
                            for tv_r, st_r in _decode_pk_batch(s1_pk_list, fq_sub):
                                prev_r = results.get(tv_r)
                                if prev_r is None or len(st_r) < prev_r[0]:
                                    results[tv_r] = (len(st_r), st_r)

                            if out_topk is not None:
                                topk_host = cp.asnumpy(topk_gpu)
                                tk_list = []
                                for ti, (tv_k, c_cap, _) in enumerate(target_queries):
                                    gate_t = min(98, c_cap + 4)
                                    base_off = ti * 32
                                    for slot_i in range(32):
                                        tk_list.append((int(topk_host[base_off + slot_i]), tv_k, gate_t, []))
                                for tv_r, st_r in _decode_pk_batch(tk_list, fq_sub):
                                    out_topk.setdefault(tv_r, []).append((len(st_r), st_r))

                            if enable_stage2:
                                s1_rem_chunks.append((cp.asnumpy(rem_slots_gpu), fq_sub))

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
                            sel_yis = [h[2] for h in hub_yis[:128] if h[2] < n_y]
                            if sel_yis:
                                hub_vals_h = [int(v) for v in cp.asnumpy(y_arr[cp.asarray(np.array(sel_yis, dtype=np.int64))])]
                                res_q_parts: list[int] = list(hub_vals_h)
                                res_bridge_cands: list[tuple[int, int, int, int, str]] = []
                                for hv in hub_vals_h[:48]:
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
                                for tv_h, hv, qv, rem_v, op_sgn in res_bridge_cands:
                                    r_h = memo_val_recs.get(hv)
                                    r_q = [] if qv == 1 else memo_val_recs.get(qv)
                                    r_r = [] if rem_v == 0 else memo_val_recs.get(rem_v)
                                    if r_h is None or r_q is None or r_r is None:
                                        continue
                                    prod_h = hv * qv
                                    if prod_h <= 0 or prod_h > vl:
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
                                for rpk in tp_rem_h:
                                    rk = int(rpk)
                                    if rk == 0xFFFFFFFFFFFFFFFF:
                                        continue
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

                        def _extract_shrinking_residuals(rem_host_arr, parents_meta) -> list[tuple[int, int, int, list[tuple[str, int, int, int]], list[tuple[str, int, int, int]], bool]]:
                            # parents_meta[i] = (tv_out, gate_c, cur_v, base_c, pref_edges, tail_suffix, is_tpair, slots_per_parent, q_tuples_slice)
                            raw_r = []
                            need_y_idxs: set[int] = set()
                            for pi, pmeta in enumerate(parents_meta):
                                tv_q, gate_c, _, base_c, pref_e, tail_s, is_tp, n_slots, q_map = pmeta
                                cur_gate = min(gate_c, results[tv_q][0]) if (not is_tp and tv_q in results) else gate_c
                                if cur_gate <= base_c + 1:
                                    continue
                                base_r = pi * n_slots
                                for sl in range(n_slots):
                                    rk = int(rem_host_arr[base_r + sl])
                                    if rk == 0xFFFFFFFFFFFFFFFF:
                                        continue
                                    qi = (rk >> 33) & 0xFFFF
                                    yi = (rk >> 8) & 0x1FFFFFF
                                    off_s = ((rk >> 1) & 0x7F) - 64
                                    sgn = rk & 1
                                    if qi < len(q_map) and yi < n_y:
                                        raw_r.append((pi, qi, yi, off_s, sgn))
                                        need_y_idxs.add(yi)
                            if not raw_r:
                                return []
                            ry_list = sorted(need_y_idxs)
                            ry_v = cp.asnumpy(y_arr[cp.asarray(np.array(ry_list, dtype=np.int64))])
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
                            for rem_h, fq_sub in s1_rem_chunks:
                                s1_pmeta = [
                                    (
                                        tv_q, c_cap, tv_q, 0, [], [], False, 64, fq_sub,
                                    )
                                    for ti, (tv_q, c_cap, _) in enumerate(target_queries)
                                ]
                                s2_items.extend(_extract_shrinking_residuals(rem_h, s1_pmeta))

                        # Iterative Multi-Hop Stage-2 -> Stage-3 -> Stage-4 Residual Cascade on Resident GPU VRAM
                        seen_hop_rems: set[tuple[int, int, int]] = set()
                        cur_hop_items = s2_items
                        s2_rad = min(eff_off_rad, 6)
                        for hop_idx in range(eff_hops):
                            if not cur_hop_items:
                                break
                            tp_hops = [it for it in cur_hop_items if it[6]]
                            std_by_t: dict[int, list] = defaultdict(list)
                            for it in cur_hop_items:
                                if it[6]:
                                    continue
                                if out_topk is None and it[0] in results and results[it[0]][0] <= it[3] + 2:
                                    continue
                                std_by_t[it[0]].append(it)
                            sel_hops: list = []
                            rem_fill: list = []
                            per_t_quota = max(4, min(16, 640 // max(1, len(std_by_t)))) if std_by_t else 0
                            for lst_h in std_by_t.values():
                                lst_h.sort(key=lambda it: (it[3], it[2].bit_length()))
                                sel_hops.extend(lst_h[:per_t_quota])
                                rem_fill.extend(lst_h[per_t_quota : per_t_quota + 8])
                            rem_fill.sort(key=lambda it: (it[3], it[2].bit_length()))
                            tp_hops.sort(key=lambda it: (it[3], it[2].bit_length()))
                            sel_hops.extend(tp_hops[:128])
                            if len(sel_hops) < 768 and rem_fill:
                                sel_hops.extend(rem_fill[: 768 - len(sel_hops)])
                            sel_hops.sort(key=lambda it: (it[3], it[2].bit_length(), 1 if it[6] else 0))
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
                                    _run_probe_pass(ch_qv_g, ch_qt_g, ch_bc_g, n_ch, ch_best_g, 0, ch_rem_g, 1 if (enable_stage2 and need_next_hop) else 0, rad_override=s2_rad)
                                    ch_bh = cp.asnumpy(ch_best_g)
                                    sub_reqs = [
                                        (int(ch_bh[i_s]), it[2], max(it[1] + (0 if it[6] or out_topk is None else 4), it[3] + 2), [])
                                        for i_s, it in enumerate(ch_items)
                                    ]
                                    rem_steps_by_val: dict[int, list[list[tuple[str, int, int, int]]]] = defaultdict(list)
                                    for r_tv, r_st in _decode_pk_batch(sub_reqs, ch_fq):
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
                                            if len(full_st) < gate_c:
                                                prev_r = results.get(tv_out)
                                                if prev_r is None or len(full_st) < prev_r[0]:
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
                                            for nit in _extract_shrinking_residuals(ch_rem_h, ch_pmeta_all):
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

                        best_gpu = topk_gpu = rem_slots_gpu = None
                        try:
                            cp.get_default_memory_pool().free_all_blocks()
                        except Exception:
                            pass

                        # GPU 2-Hop Backward Target-Cone MITM Probe (`k_backward_cone_probe`)
                        if k_back is not None and len(target_queries) > 0:
                            try:
                                prio_q = [cq for cq in target_queries if 0 < cq[0] <= vl and (len(cq[2]) > 1 or int(cq[1]) >= 8)]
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
                                diag_warn("cuda_k_back", f"k_backward_cone_probe failed on GPU {dev_id}", exc_kb)

                        # True GPU Bidirectional Meet-in-the-Middle: 1-hop & 2-hop Backward Target-Cone Hash Table (`H_back` >< `D_fwd`)
                        if k_bd1 is not None and k_bd2 is not None and k_fmb is not None and len(target_queries) > 0 and n_pool >= 16:
                            try:
                                prio_hq = [cq for cq in target_queries if 0 < cq[0] <= vl and (len(cq[2]) > 1 or int(cq[1]) >= 8)]
                                if not prio_hq:
                                    prio_hq = [cq for cq in target_queries if 0 < cq[0] <= vl]
                                prio_hq.sort(key=lambda cq: (-int(cq[1]), -cq[0].bit_length()))
                                n_lanes_max = 1 if vl >= (1 << 61) else (8 if vl >= (1 << 60) else 16)
                                max_hb_tot = (min(64, max(32, len(prio_hq))) if n_lanes_max >= 8 else 8)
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
                                    hb_mults.sort(key=lambda it: (it[1], it[0]))
                                    if hb_mults:
                                        n_hm = len(hb_mults)
                                        b_free_now = int(safe_vram)
                                        if callable(mem_info_fn):
                                            try:
                                                b_free_now = int(mem_info_fn()[0])
                                            except Exception:
                                                pass
                                        if n_pool >= 200_000 and b_free_now >= (1600 << 20):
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
                                                n_m2 = min(n_hm, 960 if max_b >= 8_000_000 else 512)
                                                d1_lim = min(n_d1, 160_000 if max_b >= 8_000_000 else 64_000)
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
                                            if n_b <= 0:
                                                continue
                                            hb_lanes = min(n_lanes_max, n_ht_t)
                                            k_fmb(
                                                ((n_pool + blk - 1) // blk,), (blk,),
                                                (
                                                    pool_gpu, cost_gpu, np.uint32(n_pool),
                                                    ht_bk_g, ht_bs_g, b_mask, b_meta_g, np.uint32(n_b),
                                                    np.uint32(hb_lanes), meet_slice,
                                                ),
                                            )
                                            meet_h = cp.asnumpy(meet_slice)
                                            hit_pks = [int(pk) for pk in meet_h if int(pk) != 0xFFFFFFFFFFFFFFFF]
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

                                            hb_decoded = []
                                            hb_recon: list[int] = []
                                            hit_pis = sorted({(pk >> 24) & 0xFFFFFFF for pk in hit_pks if ((pk >> 24) & 0xFFFFFFF) < n_pool})
                                            pi_val_map = (
                                                dict(zip(hit_pis, [int(x) for x in cp.asnumpy(pool_gpu[cp.asarray(np.array(hit_pis, dtype=np.int64))])]))
                                                if hit_pis else {}
                                            )
                                            for pk in hit_pks:
                                                pi = (pk >> 24) & 0xFFFFFFF
                                                sl = pk & 0xFFFFFF
                                                if pi >= n_pool or sl not in b_slot_map:
                                                    continue
                                                v_fwd = pi_val_map.get(pi, -1)
                                                b_val, b_m = b_slot_map[sl]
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
                                                        hb_decoded.append((Tv, [v_fwd, m_cur], [e1]))
                                                        hb_recon.extend((v_fwd, m_cur))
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
                                                            hb_decoded.append((Tv, [v_fwd, m_cur, m_par], [e1, e2]))
                                                            hb_recon.extend((v_fwd, m_cur, m_par))
                                            if hb_recon:
                                                _reconstruct_batch(hb_recon)
                                                for Tv, need_parts, tail_e in hb_decoded:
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
                                                    for st in tail_e:
                                                        if st[3] not in seen_h:
                                                            seen_h.add(st[3])
                                                            seq_h.append(st)
                                                    avail_h = set(s0_set)
                                                    ok_h = True
                                                    for sop, sa, sb, srv in seq_h:
                                                        if sa not in avail_h or sb not in avail_h or apply_op(sop, sa, sb, vl) != srv:
                                                            ok_h = False
                                                            break
                                                        avail_h.add(srv)
                                                    if ok_h and Tv in avail_h and seq_h:
                                                        g_cap = hb_gates.get(Tv, 60)
                                                        if len(seq_h) < g_cap:
                                                            prev_r = results.get(Tv)
                                                            if prev_r is None or len(seq_h) < prev_r[0]:
                                                                results[Tv] = (len(seq_h), seq_h)
                                                        if out_topk is not None:
                                                            out_topk.setdefault(Tv, []).append((len(seq_h), seq_h))
                                                        if out_tpair_edges is not None:
                                                            out_tpair_edges.extend(seq_h)
                            except Exception as exc_hb:
                                diag_warn("cuda_h_back", f"H_back probe failed on GPU {dev_id}", exc_hb)
                            finally:
                                hb_t_g = hb_mv_g = hb_mc_g = ht_bk_g = ht_bs_g = b_vals_g = b_meta_g = b_cnt_g = meet_best_g = meet_slice = None
                                try:
                                    cp.get_default_memory_pool().free_all_blocks()
                                except Exception:
                                    pass

                        if round2_expand_fn is not None and n_pool >= 16:
                            try:
                                r2_plan = round2_expand_fn(results, out_topk, out_hubs, out_tpair_edges)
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
                                            best2_init = np.array([(min(255, int(cq[1])) << 56) | 0x00FFFFFFFFFFFFFF for cq in r2_rem_q], dtype=np.uint64)
                                            best2_g = cp.asarray(best2_init)
                                            topk2_g = cp.asarray(np.full(n_r2_t * 32, sentinel_fill, dtype=np.uint64)) if out_topk is not None else 0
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
                                                    tk2_list = []
                                                    for ti2, (tv_k2, cap_k2, _) in enumerate(r2_rem_q):
                                                        gate_k2 = min(98, cap_k2 + 4)
                                                        bo2 = ti2 * 32
                                                        for sl2 in range(32):
                                                            tk2_list.append((int(tk2_h[bo2 + sl2]), tv_k2, gate_k2, []))
                                                    for tv_r2, st_r2 in _decode_pk_batch(tk2_list, fq2_sub):
                                                        out_topk.setdefault(tv_r2, []).append((len(st_r2), st_r2))
                                            finally:
                                                del q2_v_g, q2_t_g, q2_b_g, best2_g
                                                if not isinstance(topk2_g, int):
                                                    del topk2_g
                            except Exception as exc_r2:
                                diag_warn("gpu_disc_r2_resident", f"Resident Round-2 pass failed on GPU {dev_id}", exc_r2)

                        _record_gpu_peak_stats(dev_id, n_dict, n_y, cp)
                        return results

                    finally:
                        _nd_cl = locals().get('n_dict', 0)
                        ht_gpu = dict_vals = dict_meta = d_count = s1_gpu = s0_gpu = s0_costs_g = None
                        dict_vals_h = dict_meta_h = pool_gpu = cost_gpu = pool_didx_h = pool_didx_gpu = None
                        y_arr = yc_arr = pivots_gpu = best_gpu = topk_gpu = rem_slots_gpu = None
                        dense_y_g = dense_yc_g = dense_best_g = near_best_g = near_rem_g = None
                        tp_vals_g = tp_mvals_g = tp_mcost_g = tp_best_g = tp_rem_g = None
                        tp_vals_res_g = top_hubs_g = back_t_g = back_mv_g = back_mc_g = back_best_g = None
                        hb_t_g = hb_mv_g = hb_mc_g = ht_bk_g = ht_bs_g = b_vals_g = b_meta_g = b_cnt_g = meet_best_g = None
                        ch_qv_g = ch_qt_g = ch_bc_g = ch_best_g = ch_rem_g = lo_p4 = lo_c4 = None
                        gc.collect()
                        try:
                            cp.get_default_memory_pool().free_all_blocks()
                        except Exception:
                            pass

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
    while cur * 2 <= vl and len(vals) < 10:
        nxt = _add("+", cur, cur)
        if nxt is None:
            cur *= 2
        else:
            cur = nxt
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
            # Bucket 0..14 (every 4 bits); prioritize high fanout + 1 itself + powers
            deg = len(u_map.get(v, ()))
            score = deg * 10 + (5 if v <= 64 else 0)
            by_bucket[v.bit_length() // 4].append((-score, v))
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

    clusters.sort(key=est_saved, reverse=True)
    tried = 0
    for cl in clusters:
        if (time.monotonic() - t0) >= time_budget or tried >= max_hubs:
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

        with Mitm2Context(basis, puzzle.value_limit, max_nodes=max_nodes) as ctx:
            cand_defs = dict(keep_defs)
            pool_c = set(surv_vals)
            ok_all = True
            rem_cl = set(cl)
            while rem_cl:
                if (time.monotonic() - t0) >= time_budget:
                    ok_all = False
                    break
                budget_left = freed - (len(cand_defs) - len(keep_defs)) - 1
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
                    c_prog = remove_dead_ops(puzzle, compile_dag(puzzle, cand_pruned, n_trials=48))
                    if len(c_prog) < len(cur) and verify_program(puzzle, c_prog).valid:
                        cur = c_prog
                        cur_defs = extract_program_defs(puzzle, cur)
                        continue

        # GPU LNS cluster pass (top 2 largest freed hub clusters over strictly surviving basis)
        if has_gpu_mitm() and tried <= 2 and freed >= 5 and (time.monotonic() - t0) < time_budget:
            gpu_basis = _select_diverse_basis(surv_vals, puzzle.seeds, val_users=val_users, cap=128)
            gpu_hits = _gpu_batch_2step_probe(
                gpu_basis, list(cl), puzzle.value_limit, max_s2=48_000_000, max_y=131_072, max_base=128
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
                            cg_prog = remove_dead_ops(puzzle, compile_dag(puzzle, g_pruned, n_trials=48))
                            if len(cg_prog) < len(cur) and verify_program(puzzle, cg_prog).valid:
                                cur = cg_prog
                                cur_defs = extract_program_defs(puzzle, cur)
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
                    if len(p_try) >= len(cur_p) and len(cand_p) <= len(cur_d) - 2:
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

    use_y = 131_072 if max_s2 >= 220_000_000 else (98_304 if max_s2 >= 180_000_000 else (65_536 if max_s2 >= 90_000_000 else 32_768))
    use_rad = 14 if max_s2 >= 180_000_000 else (10 if max_s2 >= 90_000_000 else 8)
    topk_hits: dict[int, list[tuple[int, list[tuple[str, int, int, int]]]]] = {}
    tpair_edges: list[tuple[str, int, int, int]] = []
    res_hubs: list[int] = []

    def _build_r2_plan(cur_hits, cur_topk, cur_hubs):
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
        for tv_h, recs_h in (cur_topk or {}).items():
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
        rem_q2: list[tuple[int, int, list[tuple[int, int, int, int]]]] = []
        for tv, cap_c in cone_targets:
            prev_h = (cur_hits or {}).get(tv)
            if prev_h is None or prev_h[0] > 5:
                eff_cap = cap_c if prev_h is None else min(cap_c, prev_h[0])
                rem_q2.append((tv, eff_cap, _build_target_query_list(tv, basis_r2, small_d2, vl, neighbor_rad=32)))
        if not rem_q2:
            return None
        return r1_new, rem_q2, min(48, use_rad * 2)

    r2_resident_ran = [False]

    def _r2_resident_cb(cur_hits, cur_topk, cur_hubs, _cur_tp):
        r2_resident_ran[0] = True
        return _build_r2_plan(cur_hits, cur_topk, cur_hubs)

    want_r2 = bool(max_s2 >= 160_000_000 and len(targets) >= 2)
    gpu_hits = _gpu_probe_queries(
        basis_sorted, queries, vl, max_s2=max_s2, max_y=use_y, max_base=max_anchors, off_rad=use_rad,
        dev_override=dev_override, out_topk=topk_hits, out_tpair_edges=tpair_edges, out_hubs=res_hubs,
        tpair_targets=targets, enable_stage2=True, residual_hops=3,
        round2_expand_fn=(_r2_resident_cb if want_r2 else None),
    )

    # Round-2 Iterative GPU Hub Deepening fallback ONLY if resident VRAM hook didn't execute
    if want_r2 and not r2_resident_ran[0]:
        r2_fb = _build_r2_plan(gpu_hits, topk_hits, res_hubs)
        if r2_fb is not None:
            r1_new_hubs, rem_q, r2_rad = r2_fb
            basis_r2 = sorted(set(basis_sorted) | set(r1_new_hubs))[: max_anchors + 64]
            topk_r2: dict[int, list[tuple[int, list[tuple[str, int, int, int]]]]] = {}
            tpair_r2: list[tuple[str, int, int, int]] = []
            hits_r2 = _gpu_probe_queries(
                basis_r2, rem_q, vl, max_s2=max_s2, max_y=use_y, max_base=len(basis_r2), off_rad=r2_rad,
                dev_override=dev_override, out_topk=topk_r2, out_tpair_edges=tpair_r2, tpair_targets=targets, enable_stage2=True, residual_hops=4,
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
                            chunk_a = min(a_cnt - ak, max(1, 32_000_000 // max(1, nb_t)))
                            if chunk_a == 1 and nb_t > 32_000_000:
                                ia_one = a_s + ak * a_step
                                for bo in range(b_s, b_e, 32_000_000):
                                    if cur_c >= stop_t:
                                        break
                                    nb_s = min(32_000_000, b_e - bo)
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
                    pool_gpu, cost_gpu, pool_didx_h = _bucketed_sort_dict(
                        cp, dict_vals, dict_vals_h, dict_meta_h, n_dict, bucket_max=12_000_000,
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
    t_req = [t for t in targets if 0 < t <= min(vl, vl_lat) and t not in seeds_set]
    if not t_req:
        return 0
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
                            if out_by_target is not None:
                                out_by_target[tv].append((len(seq_l), seq_l))
                            hits_added += 1
    except Exception as exc_lp:
        diag_warn("gpu_persistent_lattice_probe", f"Persistent GPU lattice probe failed on GPU {dev_id}", exc_lp)
        return hits_added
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
        return best_prog if best_prog is not None else []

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
    ) -> None:
        """Close any cold-start tail targets directly using focused Dual-T4 waves + quotient reduction."""
        reach, _ = _reachable_defs_from_edges(edges_pool)
        rem_t = [t for t in unreached if t not in reach]
        if not rem_t:
            return
        cur_basis = _select_diverse_basis(sorted(reach | hubs_pool), puzzle.seeds, cap=240)
        small_d = [b for b in cur_basis if 2 <= b <= 128][:32]
        qs = [(t, 42, _build_target_query_list(t, cur_basis, small_d, vl, neighbor_rad=16)) for t in rem_t]
        hits_c = _gpu_probe_queries(
            cur_basis, qs, vl, max_s2=min(max_s2, 96_000_000), max_y=98_304, max_base=240, off_rad=16,
            out_hubs=None, tpair_targets=rem_t, enable_stage2=True, residual_hops=3,
            require_nvrtc=require_nvrtc,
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
                cand_anchors = sorted(cand_anchors_all, key=lambda u: abs(cur_v - u))[:32]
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
            if rem_batch:
                r_basis = _select_diverse_basis(sorted(reach | hubs_pool), puzzle.seeds, cap=200)
                r_small = [b for b in r_basis if 2 <= b <= 64][:24]
                r_qs = [
                    (rv_b, 36, _build_target_query_list(rv_b, r_basis, r_small, vl, neighbor_rad=12))
                    for rv_b in sorted(rem_batch.keys())
                ]
                probe_res = _gpu_probe_queries(
                    r_basis, r_qs, vl,
                    max_s2=min(max_s2, 48_000_000), max_y=65_536, max_base=200, off_rad=12,
                    enable_stage2=True, residual_hops=2, require_nvrtc=require_nvrtc,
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
        for sh_m in (16, 20, 24, 28, 32):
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
    try:
        while no_improve < max(1, int(max_no_improve_waves)) and wave < max_waves_lim:
            elapsed_g = time.perf_counter() - t_start
            if wave >= 2 and best_prog is not None and elapsed_g > eff_t_budget * (1.12 if no_improve == 0 else 0.92):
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
            cap_base = min(352, 224 + wave * 64) if (wave >= 1 and f_keep) else min(240, 176 + wave * 24)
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
            base_y_w = 24_576 if vl_bits < 28 else (36_864 if vl_bits < 50 else 65_536)
            eff_y = min(131_072, int(base_y_w * (1.0 + 0.50 * min(wave, 2))))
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
                if wave > 0 and (
                    (cone_c is not None and cone_c <= 7)
                    or (best_prog is not None and tv not in t_worst_set)
                ):
                    # Keep surviving cheap branches pinned cheaply so GPU bandwidth focuses on T_worst
                    queries.append((tv, c_cap, [(tv, 0, 0, 0)]))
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
                        try:
                            sw_ov = remove_dead_ops(
                                puzzle,
                                setwalk_optimize_program(
                                    puzzle,
                                    prog_snap,
                                    time_budget=min(1.4, cpu_bud * 0.65),
                                    enable_pass3=(len(prog_snap) <= 450),
                                    compile_trials=max(32, compile_trials // 2),
                                    n_threads=max(1, int(sa_threads)),
                                ),
                            )
                            if verify_program(puzzle, sw_ov).valid and len(sw_ov) < len(prog_snap):
                                out_ov.append(sw_ov)
                        except Exception:
                            pass
                        rem_ov = cpu_bud - (time.perf_counter() - t_ov0)
                        if len(alt_snaps) >= 2 and rem_ov >= 0.45:
                            try:
                                ov_rec = recombine_variants(
                                    puzzle,
                                    [prog_snap] + alt_snaps[:3],
                                    extra_recipes=edge_snap[:512] or None,
                                    cpsat_workers=max(1, min(4, int(cpsat_workers or sa_threads))),
                                    time_limit=min(1.1, rem_ov),
                                    compile_trials=max(24, compile_trials // 2),
                                )
                                if ov_rec is not None and verify_program(puzzle, ov_rec).valid:
                                    ov_c = remove_dead_ops(puzzle, ov_rec)
                                    if verify_program(puzzle, ov_c).valid and len(ov_c) < len(prog_snap):
                                        out_ov.append(ov_c)
                            except Exception:
                                pass
                        return out_ov

                    ov_bud = min(2.0, max(0.35, float(sa_time) * 0.80))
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
                gpu_hits = _gpu_probe_queries(
                    basis_0, queries, vl,
                    max_s2=eff_s2, max_y=eff_y, max_base=cap_base, off_rad=eff_rad,
                    y_shard_offset=(0 if use_multi_wave else (wave & 1)),
                    multi_gpu=use_multi_wave, alt_base_vals=basis_1, residual_hops=eff_hops,
                    out_topk=topk_w, out_tpair_edges=tpair_w, out_hubs=hubs_w,
                    tpair_targets=targets, enable_stage2=True, require_nvrtc=require_nvrtc,
                    base_costs=basis_cost_map,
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
                _close_unreached_on_gpu(targets, pathway_edges, discovered_hubs | committed_hubs)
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
            min_cpu_slice = min(eff_t_budget * 0.45, 2.6 if wave == 0 else (3.6 if wave == 1 else 3.0))
            rem_wave_s = max(0.0, (t_start + eff_t_budget * (1.20 if wave == 1 else 1.05)) - t_post_gpu)
            w_cpu_end = t_post_gpu + max(min_cpu_slice, min(6.5, rem_wave_s * 0.65))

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
                    full_tr = max(32, compile_trials // 2)
                    cur_min_w = min((len(p) for p in variant_progs), default=10**9)
                    rem_c_w = max(0.30, w_cpu_end - now_c)
                    if fast_screen and cur_min_w < 10**9:
                        sc_tr = min(16, max(8, compile_trials // 4))
                        cand_p = remove_dead_ops(puzzle, compile_dag(puzzle, pruned, n_trials=sc_tr, max_time_s=min(0.32, rem_c_w)))
                        rem_hi_w = w_cpu_end - time.perf_counter()
                        if len(cand_p) <= cur_min_w + 12 and full_tr > sc_tr and rem_hi_w >= 0.35:
                            cand_hi = remove_dead_ops(puzzle, compile_dag(puzzle, pruned, n_trials=full_tr, max_time_s=min(1.5, rem_hi_w * 0.55)))
                            if len(cand_hi) < len(cand_p) and verify_program(puzzle, cand_hi).valid:
                                cand_p = cand_hi
                    else:
                        c_cap_s = min(1.8 if variant_progs else 2.4, max(0.35, rem_c_w * 0.65))
                        cand_p = remove_dead_ops(puzzle, compile_dag(puzzle, pruned, n_trials=full_tr, max_time_s=c_cap_s))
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
                eff_cpsat_w = max(1, int(cpsat_workers)) if cpsat_workers is not None else min(4, max(1, os.cpu_count() or 2))
                rem_w_post = w_cpu_end - time.perf_counter()
                if rem_w_post >= 0.35 or wave >= 1 or (max_waves_lim == 1):
                    try:
                        rec_bud_w = max(0.45, min(max(1.0, float(sa_time) * 1.5), rem_w_post if rem_w_post >= 0.45 else 0.7))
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
            if wave_best is not None and len(wave_best) < best_len:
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
                if wave >= 1 and len(pathway_edges) == prev_edge_count and no_improve >= 1:
                    break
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


def _pick_gpu_rpc_queue(target_gpu: Optional[int] = None) -> tuple[object, int, object]:
    """Select target GPU RPC queue (`len(req_qs) == 1` preserves single-queue test mocks)."""
    slot_id, req_qs, _, n_gpus, busy_arr = _GPU_RPC_CLIENT
    if len(req_qs) == 1:
        gi = 0
    elif target_gpu is not None:
        gi = int(target_gpu) % len(req_qs)
    elif busy_arr is not None:
        try:
            with busy_arr.get_lock():
                gi = min(range(len(req_qs)), key=lambda d: (int(busy_arr[d]), (d - slot_id) % len(req_qs)))
        except Exception:
            gi = slot_id % len(req_qs)
    else:
        gi = slot_id % len(req_qs)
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
) -> tuple[object, dict[int, dict[str, float]]]:
    if _GPU_RPC_CLIENT is None:
        return None, {}
    slot_id, _, reply_qs, _, _ = _GPU_RPC_CLIENT
    q_idx = min(max(0, int(sub_slot)), len(reply_qs) - 1)
    q_dest, gi_picked, busy_ref = _pick_gpu_rpc_queue(target_gpu)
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
) -> dict[int, tuple[int, list[tuple[str, int, int, int]]]]:
    if _GPU_RPC_CLIENT is None:
        return {}
    slot_id, _, reply_qs, n_gpus, _ = _GPU_RPC_CLIENT
    use_multi = (_GPU_MULTI_ACTIVE if multi_gpu is None else bool(multi_gpu)) and dev_override is None and n_gpus >= 2 and len(reply_qs) >= 2 and (len(target_queries) >= 2 or bool(alt_base_vals))

    def _mk_payload(bvals, ys_off: int):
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
        }

    shards = (
        [(0, _mk_payload(base_vals, 0), 0), (1, _mk_payload(alt_base_vals or base_vals, 1), 1)]
        if use_multi else
        [(0, _mk_payload(base_vals, y_shard_offset), dev_override)]
    )
    dispatched_shards: list[int] = []
    for sub_i, pl, tg_gpu in shards:
        q_dest, gi_picked, busy_ref = _pick_gpu_rpc_queue(tg_gpu)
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


def _gpu_server_loop(
    dev_id: int,
    req_q,
    reply_map: dict,
    init_q,
    lat_max_nodes: int,
    build_lat: bool = True,
    busy_arr=None,
) -> None:
    """Persistent GPU Server daemon owning exclusively one CUDA GPU (`dev_id`)."""
    global _GPU_SERVER_LOCAL, _GPU_ALLOW_CUPY_INIT, _HAS_CUPY_GPU
    _GPU_SERVER_LOCAL = True
    _GPU_ALLOW_CUPY_INIT = True
    _HAS_CUPY_GPU = None
    set_gpu_worker_slot(dev_id)
    set_gpu_multi_active(False)

    t_s = time.monotonic()
    warm_n = 0
    lat_rep: dict = {"ready": False}
    try:
        ensure_cuda_path()
        import cupy as cp  # type: ignore
        with cp.cuda.Device(dev_id):
            if _get_cuda_mitm_kernels(cp, dev_id) is not None:
                warm_n = 1
            if build_lat:
                lat_rep = init_persistent_gpu_lattice(max_nodes=lat_max_nodes, dev_override=dev_id)
    except Exception as exc_s:
        lat_rep = {"ready": False, "reason": repr(exc_s)}
    init_q.put({"dev_id": dev_id, "warm": warm_n, "lat": lat_rep, "dt": time.monotonic() - t_s})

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
                    res_d = _gpu_probe_queries(
                        pl["base_vals"], pl["target_queries"], pl["vl"],
                        max_s2=pl["max_s2"], max_y=pl["max_y"], max_base=pl["max_base"],
                        off_rad=pl["off_rad"], dev_override=dev_id,
                        y_shard_offset=pl["y_shard_offset"], multi_gpu=False,
                        out_topk=s_topk, out_tpair_edges=s_tp, out_hubs=s_hubs,
                        tpair_targets=pl["tpair_targets"], enable_stage2=pl["enable_stage2"],
                        residual_hops=pl["residual_hops"], require_nvrtc=pl["require_nvrtc"],
                        base_costs=pl.get("base_costs"),
                    )
                    out_val = (res_d, s_topk, s_tp, s_hubs)
            except Exception as exc_rpc:
                err_rpc_msg = f"GPU{dev_id} {fn_name}: {type(exc_rpc).__name__}: {exc_rpc}"
                diag_warn("gpu_server_rpc", f"GPU{dev_id} {fn_name} failed", exc_rpc)
                exc_rpc.__traceback__ = None
                del exc_rpc
                out_val = ("__RPC_ERROR__", err_rpc_msg)
                try:
                    gc.collect()
                    with cp.cuda.Device(dev_id):
                        cp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass
            finally:
                if busy_arr is not None:
                    try:
                        with busy_arr.get_lock():
                            busy_arr[dev_id] = max(0, int(busy_arr[dev_id]) - 1)
                    except Exception:
                        pass
            st_snap = snapshot_gpu_peak_stats()
            reply_map[int(slot_id)][int(sub_idx)].put((out_val, st_snap))
    finally:
        release_persistent_gpu_lattice()


def start_gpu_servers(
    mp_ctx,
    num_workers: int,
    n_gpus: int,
    *,
    lat_max_nodes: int = 32_000_000,
) -> dict:
    """
    Launch `n_gpus` dedicated persistent GPU Server child processes BEFORE CUDA init in parent
    with per-device RPC queues (`req_qs`), shared busy tracking, and Persistent Lattice pinned on GPU `n_gpus - 1`.
    """
    n_g = max(1, min(2, int(n_gpus)))
    req_qs = [mp_ctx.Queue() for _ in range(n_g)]
    busy_arr = mp_ctx.Array("i", [0] * n_g)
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
            args=(d_id, req_qs[d_id], reply_map, init_q, int(lat_max_nodes), (d_id == n_g - 1), busy_arr),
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
