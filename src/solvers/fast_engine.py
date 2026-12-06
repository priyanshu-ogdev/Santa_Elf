"""
src/solvers/fast_engine.py
V8 High-RAM 4-Thread Sharded 128-bit Universal + Local Dictionary, C99 MITM,
and 64-bit Value-Set Beam Engine.

Key Engineering & Speed Upgrades:
  1. 4-Thread Lock-Free 64-Shard Universal `{1}`-Dictionary (`U`):
     Uses 64 hash shards (`(hash64(v) >> 58) & 63`) so all 4 CPU threads populate
     independent shards + disjoint value slices with zero locks/atomics (~6 M nodes/s).
     On Kaggle (~30-31 GB RAM), builds `240,000,000` packed 16-byte nodes + `2^30`
     4-byte hash slots (`~8.15 GB` Read-Only Copy-on-Write across all 4 workers),
     freeing per-worker RAM & cache bandwidth for `D_local = 24,000,000`.
  2. Zero-Stall `two_pointer` L3 Bitset:
     Retains the `2 MiB` `seen24` (`< 2^24`) bitset so `fe_two_pointer` evaluates
     gap reachability in ~1ns in L3 cache instead of missing DRAM in a multi-GB HT.
  3. High-Yield Divisor Slice (`u->scan_vals`) & `< 2^28` MITM Near-Misses:
     Caches balanced `< 2^20` + `24..34`-bit divisors in `U` for targeted MITM probing.
  4. C99 64-bit 2-Step Value-Set Beam Search (`fe_value_beam64`):
     Explores joint shared intermediates across small/medium targets (`vl <= 25M`).
"""
from __future__ import annotations
import bisect
import ctypes
import os
import shutil
import subprocess
import tempfile
import threading
from typing import Optional
from src.utils import Puzzle, Instruction, diag_warn

_UNIV_INIT_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Host / Kaggle RAM & Process Telemetry
# ---------------------------------------------------------------------------

def detect_host_ram_gb() -> tuple[float, float]:
    """Return (total_ram_gb, avail_ram_gb) cleanly across Linux and Windows."""
    if os.path.exists("/proc/meminfo"):
        try:
            tot_kb = avail_kb = 0
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        tot_kb = int(line.split()[1])
                    elif line.startswith("MemAvailable:"):
                        avail_kb = int(line.split()[1])
            if tot_kb > 0:
                if avail_kb <= 0:
                    avail_kb = int(tot_kb * 0.8)
                return tot_kb / (1024 * 1024), avail_kb / (1024 * 1024)
        except Exception:
            pass

    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return ms.ullTotalPhys / (1024**3), ms.ullAvailPhys / (1024**3)
        except Exception:
            pass

    return 8.0, 4.0


def _read_proc_pss_gb(smaps_path: str = "/proc/self/smaps_rollup") -> float:
    """Read Linux process Proportional Set Size (`Pss:` in GiB) for fork/CoW-accurate memory telemetry."""
    if os.path.exists(smaps_path):
        try:
            with open(smaps_path, encoding="utf-8") as f:
                for line in f:
                    if line.startswith("Pss:"):
                        return int(line.split()[1]) / (1024 * 1024)
        except Exception:
            pass
    return 0.0


def get_ram_telemetry() -> dict[str, float]:
    """Return current host total/used/avail GB, process RSS GB, and CoW-accurate PSS GB."""
    tot_gb, avail_gb = detect_host_ram_gb()
    used_gb = max(0.0, tot_gb - avail_gb)
    rss_gb = 0.0
    if os.path.exists("/proc/self/status"):
        try:
            with open("/proc/self/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss_gb = int(line.split()[1]) / (1024 * 1024)
                        break
        except Exception:
            pass
    return {
        "total_gb": tot_gb,
        "used_gb": used_gb,
        "avail_gb": avail_gb,
        "proc_rss_gb": rss_gb,
        "proc_pss_gb": _read_proc_pss_gb(),
    }


def get_ram_profile(ram_gb: str | float = "auto") -> dict[str, int | float | str]:
    """
    Compute C99 Universal `U`, Per-Worker `D_local`, MILP, and Compiler budgets.
    On Kaggle (~29-31 GB RAM, Linux CoW), defaults to `kaggle_high_ram` (~12-14 GB
    aggregate: ~8.15 GB shared CoW `U` + 4 workers x ~0.8-1.2 GB).
    """
    total_gb, avail_gb = detect_host_ram_gb()
    on_kaggle = os.path.exists("/kaggle")

    if isinstance(ram_gb, (int, float)):
        eff_gb = float(ram_gb)
    elif isinstance(ram_gb, str) and ram_gb != "auto":
        _named_profiles = {
            "kaggle_high_ram": 30.0,
            "kaggle": 30.0,
            "high_ram_16g": 16.0,
            "high": 16.0,
            "medium_ram": 8.0,
            "medium": 8.0,
            "compact_ram": 4.0,
            "low": 4.0,
        }
        key_ram = ram_gb.strip().lower()
        if key_ram in _named_profiles:
            eff_gb = _named_profiles[key_ram]
        else:
            try:
                eff_gb = float(ram_gb)
            except ValueError:
                eff_gb = avail_gb
    else:
        if on_kaggle and total_gb >= 24.0:
            if avail_gb >= 12.0:
                eff_gb = max(avail_gb, 25.0)
            elif avail_gb >= 8.0:
                eff_gb = 16.0
            else:
                eff_gb = avail_gb
        else:
            eff_gb = avail_gb

    if eff_gb >= 22.0:
        # Kaggle (~29-31.35 GB RAM, Linux CoW fork):
        # Target ~85-90% aggregate host RAM (~26-28 GiB / 31.35 GiB):
        # ~20 GiB shared CoW Universal U (740M nodes, ht_pow=31, 12M scan_vals)
        # + 4 workers x (16M D_local + 8M P2 + 8M MITM2) + 2 GPU Servers.
        hi_u = eff_gb >= 27.5
        return {
            "mode": "kaggle_high_ram",
            "eff_gb": eff_gb,
            "univ_cap": 740_000_000 if hi_u else 540_000_000,
            "univ_ht_pow": 31 if hi_u else 30,
            "local_cap": 16_000_000,
            "local_ht_pow": 25,
            "local_scan": 4_000_000,
            "per_bucket": 160_000,
            "mitm_div_scan": 400_000,
            "p2_cap": 8_000_000,
            "bidir_divs": 4_800,
            "smooth_offset_lim": 256,
            "milp_max_edges": 9_500,
            "milp_time": 4.5,
            "compiler_trials": 224,
            "superopt_time": 3.8,
            "mitm2_max_nodes": 8_000_000,
            "mitm2_lns_nodes": 4_500_000,
            "setwalk_time": 3.2,
            "gpu_mitm2_pool": 266_000_000,
        }
    if eff_gb >= 14.0:
        return {
            "mode": "high_ram_16g",
            "eff_gb": eff_gb,
            "univ_cap": 20_000_000,
            "univ_ht_pow": 26,
            "local_cap": 2_000_000,
            "local_ht_pow": 22,
            "local_scan": 1_000_000,
            "per_bucket": 18_000,
            "mitm_div_scan": 175_000,
            "p2_cap": 1_400_000,
            "bidir_divs": 1_800,
            "smooth_offset_lim": 140,
            "milp_max_edges": 5_500,
            "milp_time": 3.2,
            "compiler_trials": 128,
            "superopt_time": 2.8,
            "mitm2_max_nodes": 1_100_000,
            "mitm2_lns_nodes": 700_000,
            "setwalk_time": 2.4,
            "gpu_mitm2_pool": 200_000_000,
        }
    if eff_gb >= 10.5:
        return {
            "mode": "medium_12g",
            "eff_gb": eff_gb,
            "univ_cap": 20_000_000,
            "univ_ht_pow": 26,
            "local_cap": 1_600_000,
            "local_ht_pow": 22,
            "local_scan": 950_000,
            "per_bucket": 18_000,
            "mitm_div_scan": 170_000,
            "p2_cap": 1_350_000,
            "bidir_divs": 1_750,
            "smooth_offset_lim": 132,
            "milp_max_edges": 5_000,
            "milp_time": 2.5,
            "compiler_trials": 112,
            "superopt_time": 2.5,
            "mitm2_max_nodes": 800_000,
            "mitm2_lns_nodes": 550_000,
            "setwalk_time": 1.8,
            "gpu_mitm2_pool": 180_000_000,
        }
    if eff_gb >= 6.5:
        return {
            "mode": "medium_ram",
            "eff_gb": eff_gb,
            "univ_cap": 16_000_000,
            "univ_ht_pow": 26,
            "local_cap": 1_200_000,
            "local_ht_pow": 22,
            "local_scan": 900_000,
            "per_bucket": 17_000,
            "mitm_div_scan": 165_000,
            "p2_cap": 1_250_000,
            "bidir_divs": 1_700,
            "smooth_offset_lim": 120,
            "milp_max_edges": 4_500,
            "milp_time": 2.0,
            "compiler_trials": 72,
            "superopt_time": 2.0,
        }
    return {
        "mode": "compact_ram",
        "eff_gb": eff_gb,
        "univ_cap": 8_000_000,
        "univ_ht_pow": 25,
        "local_cap": 800_000,
        "local_ht_pow": 21,
        "local_scan": 800_000,
        "per_bucket": 16_000,
        "mitm_div_scan": 160_000,
        "p2_cap": 1_200_000,
        "bidir_divs": 1600,
        "smooth_offset_lim": 96,
        "milp_max_edges": 3_500,
        "milp_time": 1.2,
        "compiler_trials": 64,
        "superopt_time": 1.8,
    }


# ---------------------------------------------------------------------------
# C99 Backend (64-Shard Lock-Free Parallel U + L3 Seen24 + High-Yield Divs)
# ---------------------------------------------------------------------------

_C_SOURCE = r'''
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#define EXPORT __declspec(dllexport)
#else
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#define EXPORT
#endif

typedef unsigned __int128 u128;

#define EMPTY_PA 0xFFFFFFFULL
#define N_SHARDS 64
#define OP_ADD 0
#define OP_SUB 1
#define OP_MUL 2
#define OP_DIV 3

static inline uint64_t pack_meta(uint32_t pa, uint32_t pb, uint8_t op, uint8_t cost) {
    return (((uint64_t)pa & 0xFFFFFFFULL) << 36)
         | (((uint64_t)pb & 0xFFFFFFFULL) << 8)
         | (((uint64_t)op & 3ULL) << 6)
         | ((uint64_t)(cost > 63 ? 63 : cost) & 63ULL);
}
static inline uint32_t meta_pa(uint64_t m)   { return (uint32_t)((m >> 36) & 0xFFFFFFFULL); }
static inline uint32_t meta_pb(uint64_t m)   { return (uint32_t)((m >> 8) & 0xFFFFFFFULL); }
static inline uint8_t  meta_op(uint64_t m)   { return (uint8_t)((m >> 6) & 3ULL); }
static inline uint8_t  meta_cost(uint64_t m) { return (uint8_t)(m & 63ULL); }

static inline uint64_t hash64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31; return x;
}
static inline int bl64(uint64_t v) { return v ? (64 - __builtin_clzll(v)) : 0; }

typedef struct {
    uint64_t *vals;
    uint64_t *meta;
    int32_t  *ht;
    uint64_t *seen_bits_arr; /* 2^seen_bits fast L3/RAM duplicate/hit bitset (seen24..seen28) */
    uint32_t  seen_bits;     /* 24..28 scaled by cap (32 MiB = seen28 on >=20M) */
    uint64_t  seen_lim;      /* 1ULL << seen_bits */
    uint32_t  shard_mask;
    uint32_t  shard_shift;
    uint32_t  n;          /* total active logical nodes (may include 0-gaps in parallel build) */
    uint32_t  cap;
    uint64_t  vl;
    int32_t   bucket_cnt[65];
    int32_t   bucket_cap[65];
    uint64_t  alloc_bytes;

    /* Contiguous sorted scan / high-yield divisor slice + 262 KB radix64 LUT */
    uint64_t *scan_vals;
    uint8_t  *scan_costs;
    uint32_t  n_scan;
    uint32_t *scan_lut;

    /* Cost-stratified L2/L3-resident cheap array (cost <= 8) + Bloom + DB pools */
    uint64_t *tier8_vals;
    uint8_t  *tier8_costs;
    uint32_t  n_tier8;
    uint64_t *bloom;
    uint32_t  bloom_mask;
    void     *db_m1;
    void     *db_m2;
    int32_t   db_nm1;
    int32_t   db_nm2;

    /* Phase 2: SoA Forward 2-Factor Table P2 (12B/entry) + monotone 65537 radix64 LUT */
    uint64_t *p2_vals;
    uint16_t *p2_ri;
    uint16_t *p2_rj;
    uint32_t  n_p2;
    uint32_t *p2_lut;
    uint32_t *cheap_div_idx;
    uint8_t  *cheap_div_cost;
    uint32_t  n_cheap_div;

    /* POSIX MAP_SHARED zero-wait fork() Universal arena state */
    int       shm_ready;
    size_t    shm_bytes;
    uint64_t  shm_ht_words;
    uint32_t  shm_scan_cap;
    uint32_t  shm_bloom_words;
} BigDict;

static inline int bd_seen_has(const BigDict *d, uint64_t v) {
    return d && d->seen_bits_arr && v < d->seen_lim
        && ((d->seen_bits_arr[v >> 6] & (1ULL << (v & 63U))) != 0ULL);
}

static inline int bd_bloom_may_have(const BigDict *d, uint64_t k) {
    if (!d || k == 0ULL || k > d->vl) return 0;
    if (d->bloom && d->seen_bits_arr && k < d->seen_lim) {
        return (d->seen_bits_arr[k >> 6] & (1ULL << (k & 63U))) != 0ULL;
    }
    if (d->bloom) {
        uint64_t hv = hash64(k);
        uint64_t bm = (1ULL << (hv & 63U)) | (1ULL << ((hv >> 6) & 63U)) | (1ULL << ((hv >> 12) & 63U));
        return (d->bloom[(uint32_t)(hv >> 20) & d->bloom_mask] & bm) == bm;
    }
    return 1;
}

static inline int bd_may_have_fast(const BigDict *d, uint64_t v) {
    if (!d || v == 0ULL || v > d->vl) return 0;
    if (d->seen_bits_arr && v < d->seen_lim) {
        return (d->seen_bits_arr[v >> 6] & (1ULL << (v & 63U))) != 0ULL;
    }
    if (d->bloom) return bd_bloom_may_have(d, v);
    return (v < (1ULL << 36)) ? 1 : 0;
}

static inline uint32_t radix64_key(uint64_t v) {
    if (v <= 1ULL) return (uint32_t)v;
    int bl = bl64(v);
    return ((uint32_t)(bl - 1) << 10) | (uint32_t)(((v << (64 - bl)) >> 53) & 1023ULL);
}

static uint32_t* build_radix64_lut(const uint64_t *vals, uint32_t n) {
    if (!vals || n == 0U) return NULL;
    uint32_t *lut = (uint32_t *)malloc(65537U * sizeof(uint32_t));
    if (!lut) return NULL;
    uint32_t ci = 0U;
    for (uint32_t b = 0U; b < 65536U; b++) {
        while (ci < n && radix64_key(vals[ci]) < b) ci++;
        lut[b] = ci;
    }
    lut[65536] = n;
    return lut;
}

static inline uint32_t vals_lower_bound(
    const uint64_t *vals, uint32_t n, const uint32_t *lut, uint64_t key
) {
    uint32_t lo = 0U, hi = n;
    if (lut) {
        uint32_t b = radix64_key(key);
        lo = lut[b];
        hi = lut[b + 1U];
    }
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (vals[mid] < key) lo = mid + 1U;
        else hi = mid;
    }
    return lo;
}

static inline int32_t bd_find(const BigDict *d, uint64_t k) {
    if (!d || k == 0 || k > d->vl) return -1;
    if (d->seen_bits_arr && k < d->seen_lim && !(d->seen_bits_arr[k >> 6] & (1ULL << (k & 63U)))) return -1;
    uint64_t hv = hash64(k);
    if (d->bloom) {
        uint64_t bm = (1ULL << (hv & 63U)) | (1ULL << ((hv >> 6) & 63U)) | (1ULL << ((hv >> 12) & 63U));
        if ((d->bloom[(uint32_t)(hv >> 20) & d->bloom_mask] & bm) != bm) return -1;
    }
    uint32_t sh = (uint32_t)(hv >> 58) & (N_SHARDS - 1);
    uint32_t sb = sh << d->shard_shift;
    uint32_t sm = d->shard_mask;
    uint32_t h = (uint32_t)hv & sm;
    for (;;) {
        int32_t idx = d->ht[sb | h];
        if (idx < 0) return -1;
        if (d->vals[idx] == k) return idx;
        h = (h + 1U) & sm;
    }
}

static inline int32_t bd_find_bloom(const BigDict *d, uint64_t k) {
    if (!bd_may_have_fast(d, k)) return -1;
    return bd_find(d, k);
}

static inline int bd_add(
    BigDict *d, uint64_t v, uint32_t pa, uint32_t pb, uint8_t op, uint8_t cost, int use_cap
) {
    if (v == 0 || v > d->vl || d->n >= d->cap) return 0;
    int bl = bl64(v);
    if (use_cap && d->bucket_cap[bl] > 0 && d->bucket_cnt[bl] >= d->bucket_cap[bl]) return 0;
    if (d->seen_bits_arr && v < d->seen_lim && (d->seen_bits_arr[v >> 6] & (1ULL << (v & 63U)))) return 0;

    uint64_t hv = hash64(v);
    uint32_t sh = (uint32_t)(hv >> 58) & (N_SHARDS - 1);
    uint32_t sb = sh << d->shard_shift;
    uint32_t sm = d->shard_mask;
    uint32_t h = (uint32_t)hv & sm;
    for (;;) {
        int32_t idx = d->ht[sb | h];
        if (idx < 0) break;
        if (d->vals[idx] == v) return 0;
        h = (h + 1U) & sm;
    }
    uint32_t idx = d->n++;
    d->vals[idx] = v;
    d->meta[idx] = pack_meta(pa, pb, op, cost);
    d->ht[sb | h] = (int32_t)idx;
    if (d->seen_bits_arr && v < d->seen_lim) d->seen_bits_arr[v >> 6] |= (1ULL << (v & 63U));
    if (d->bloom) {
        uint64_t bm = (1ULL << (hv & 63U)) | (1ULL << ((hv >> 6) & 63U)) | (1ULL << ((hv >> 12) & 63U));
        d->bloom[(uint32_t)(hv >> 20) & d->bloom_mask] |= bm;
    }
    d->bucket_cnt[bl]++;
    return 1;
}

typedef struct { uint64_t v; uint8_t c; } SortPair;
static int cmp_sp(const void *a, const void *b) {
    uint64_t va = ((const SortPair *)a)->v, vb = ((const SortPair *)b)->v;
    return (va < vb) ? -1 : (va > vb) ? 1 : 0;
}

static void radix_sort_sp(SortPair *a, uint32_t n) {
    if (n <= 1U) return;
    if (n <= 2048U) { qsort(a, n, sizeof(SortPair), cmp_sp); return; }
    SortPair *tmp = (SortPair *)malloc((size_t)n * sizeof(SortPair));
    if (!tmp) { qsort(a, n, sizeof(SortPair), cmp_sp); return; }
    SortPair *src = a, *dst = tmp;
    uint32_t cnt[256], off[256];
    for (int shift = 0; shift < 64; shift += 8) {
        memset(cnt, 0, sizeof(cnt));
        for (uint32_t i = 0; i < n; i++) cnt[(src[i].v >> shift) & 255U]++;
        uint32_t fb = (uint32_t)((src[0].v >> shift) & 255U);
        if (cnt[fb] == n) continue;
        uint32_t sum = 0U;
        for (int b = 0; b < 256; b++) { off[b] = sum; sum += cnt[b]; }
        for (uint32_t i = 0; i < n; i++) {
            uint32_t b = (uint32_t)((src[i].v >> shift) & 255U);
            dst[off[b]++] = src[i];
        }
        SortPair *sw = src; src = dst; dst = sw;
    }
    if (src != a) memcpy(a, src, (size_t)n * sizeof(SortPair));
    free(tmp);
}

static inline int bd_is_shm_ptr(const BigDict *d, const void *p) {
    if (!d || d->shm_bytes == 0 || !p) return 0;
    uintptr_t pu = (uintptr_t)p, du = (uintptr_t)d;
    return pu >= du && pu < (du + (uintptr_t)d->shm_bytes);
}

static void free_bigdict(BigDict *d) {
    if (!d) return;
#ifndef _WIN32
    if (d->shm_bytes > 0) {
        void *sv = bd_is_shm_ptr(d, d->scan_vals) ? NULL : d->scan_vals;
        void *sc = bd_is_shm_ptr(d, d->scan_costs) ? NULL : d->scan_costs;
        void *sl = bd_is_shm_ptr(d, d->scan_lut) ? NULL : d->scan_lut;
        void *t8v = bd_is_shm_ptr(d, d->tier8_vals) ? NULL : d->tier8_vals;
        void *t8c = bd_is_shm_ptr(d, d->tier8_costs) ? NULL : d->tier8_costs;
        void *blm = bd_is_shm_ptr(d, d->bloom) ? NULL : d->bloom;
        void *dm1 = bd_is_shm_ptr(d, d->db_m1) ? NULL : d->db_m1;
        void *dm2 = bd_is_shm_ptr(d, d->db_m2) ? NULL : d->db_m2;
        void *p2v = bd_is_shm_ptr(d, d->p2_vals) ? NULL : d->p2_vals;
        void *p2i = bd_is_shm_ptr(d, d->p2_ri) ? NULL : d->p2_ri;
        void *p2j = bd_is_shm_ptr(d, d->p2_rj) ? NULL : d->p2_rj;
        void *p2l = bd_is_shm_ptr(d, d->p2_lut) ? NULL : d->p2_lut;
        void *cdi = bd_is_shm_ptr(d, d->cheap_div_idx) ? NULL : d->cheap_div_idx;
        void *cdc = bd_is_shm_ptr(d, d->cheap_div_cost) ? NULL : d->cheap_div_cost;
        size_t sbytes = d->shm_bytes;
        free(sv); free(sc); free(sl); free(t8v); free(t8c); free(blm);
        free(dm1); free(dm2); free(p2v); free(p2i); free(p2j); free(p2l);
        free(cdi); free(cdc);
        munmap(d, sbytes);
        return;
    }
#endif
    free(d->vals);
    free(d->meta);
    free(d->ht);
    free(d->seen_bits_arr);
    free(d->scan_vals);
    free(d->scan_costs);
    free(d->scan_lut);
    free(d->tier8_vals);
    free(d->tier8_costs);
    free(d->bloom);
    free(d->db_m1);
    free(d->db_m2);
    free(d->p2_vals);
    free(d->p2_ri);
    free(d->p2_rj);
    free(d->p2_lut);
    free(d->cheap_div_idx);
    free(d->cheap_div_cost);
    free(d);
}

#ifndef _WIN32
static void bd_advise_hugepage(void *p, size_t sz) {
#ifdef MADV_HUGEPAGE
    if (!p || sz < (4ULL << 20)) return;
    uintptr_t a = ((uintptr_t)p + 4095ULL) & ~(uintptr_t)4095ULL;
    uintptr_t end = (uintptr_t)p + sz;
    if (end > a + (2ULL << 20)) {
        size_t len = (end - a) & ~(size_t)4095ULL;
        madvise((void *)a, len, MADV_HUGEPAGE);
    }
#else
    (void)p; (void)sz;
#endif
}
#endif

static BigDict* alloc_bigdict_ex(uint32_t cap, uint32_t ht_pow, uint64_t vl, int skip_ht_clear) {
    if (cap > 800000000U) cap = 800000000U;
    if (ht_pow < 12U) ht_pow = 12U;
    while ((1ULL << ht_pow) < (uint64_t)cap * 2ULL && ht_pow < 30U) ht_pow++;
    while ((1ULL << ht_pow) < (uint64_t)cap + ((uint64_t)cap >> 1) && ht_pow < 31U) ht_pow++;
    BigDict *d = (BigDict *)calloc(1, sizeof(BigDict));
    if (!d) return NULL;
    uint64_t ht_size = 1ULL << ht_pow;
    d->shard_shift = ht_pow - 6U;
    d->shard_mask = (1U << d->shard_shift) - 1U;
    d->cap = cap;
    d->vl = vl;

    uint32_t sbits = 24U;
    if (cap >= 200000000U) sbits = 31U;
    else if (cap >= 20000000U) sbits = 28U;
    else if (cap >= 6000000U) sbits = 27U;
    else if (cap >= 1500000U) sbits = 26U;
    size_t seen_words = (size_t)1ULL << (sbits - 6U);
    uint64_t *sb_ptr = (uint64_t *)calloc(seen_words, sizeof(uint64_t));
    while (!sb_ptr && sbits > 24U) {
        sbits = (sbits > 26U) ? 26U : 24U;
        seen_words = (size_t)1ULL << (sbits - 6U);
        sb_ptr = (uint64_t *)calloc(seen_words, sizeof(uint64_t));
    }

    /* Use calloc for vals so any unused parallel gaps remain 0 cleanly */
    size_t sz_v = (size_t)cap * sizeof(uint64_t);
    size_t sz_m = (size_t)cap * sizeof(uint64_t);
    size_t sz_h = (size_t)ht_size * sizeof(int32_t);
    size_t sz_s = seen_words * sizeof(uint64_t);

    d->vals = (uint64_t *)calloc(cap, sizeof(uint64_t));
    d->meta = (uint64_t *)malloc(sz_m);
    d->ht   = (int32_t *)malloc(sz_h);
    d->seen_bits_arr = sb_ptr;
    d->seen_bits = sbits;
    d->seen_lim = 1ULL << sbits;
    if (!d->vals || !d->meta || !d->ht || !d->seen_bits_arr) {
        free_bigdict(d);
        return NULL;
    }
#ifndef _WIN32
    bd_advise_hugepage(d->vals, sz_v);
    bd_advise_hugepage(d->meta, sz_m);
    bd_advise_hugepage(d->ht, sz_h);
    bd_advise_hugepage(d->seen_bits_arr, sz_s);
#endif
    if (!skip_ht_clear) memset(d->ht, 0xFF, sz_h);
    d->alloc_bytes = (uint64_t)(sz_v + sz_m + sz_h + sz_s + sizeof(BigDict));
    return d;
}

static BigDict* alloc_bigdict(uint32_t cap, uint32_t ht_pow, uint64_t vl) {
    return alloc_bigdict_ex(cap, ht_pow, vl, 0);
}

/* Build split-word 3-bit Bloom prefilter and L2/L3-resident cost<=8 sorted slice. */
static void bd_finalize_accel(BigDict *d, int build_tier8) {
    if (!d || d->n == 0U) return;
    if (!d->bloom || d->shm_bloom_words > 0U) {
        uint64_t *blm = d->bloom;
        uint32_t nw = d->shm_bloom_words;
        if (!blm) {
            uint32_t max_words = (d->n > 180000000U) ? (1U << 26)
                               : ((d->n > 20000000U) ? (1U << 24)
                               : ((d->n > 4000000U) ? (1U << 23) : (1U << 21)));
            uint64_t want_bits = (uint64_t)d->n * 14ULL;
            if (want_bits < (1ULL << 18)) want_bits = (1ULL << 18);
            nw = 4096U;
            while ((uint64_t)nw * 64ULL < want_bits && nw < max_words) nw <<= 1U;
            blm = (uint64_t *)calloc(nw, sizeof(uint64_t));
            if (blm) d->alloc_bytes += (uint64_t)nw * sizeof(uint64_t);
        } else if (nw > 0U && d->bloom_mask == (nw - 1U)) {
            /* Shared pre-carved Bloom already populated once */
            blm = NULL;
        }
        if (blm && nw > 0U) {
            uint32_t bm_mask = nw - 1U;
            uint32_t lim = d->cap;
            for (uint32_t idx = 0U; idx < lim; idx++) {
                uint64_t v = d->vals[idx];
                if (v == 0ULL) continue;
                uint64_t hv = hash64(v);
                uint64_t bm = (1ULL << (hv & 63U)) | (1ULL << ((hv >> 6) & 63U)) | (1ULL << ((hv >> 12) & 63U));
                blm[(uint32_t)(hv >> 20) & bm_mask] |= bm;
            }
            d->bloom = blm;
            d->bloom_mask = bm_mask;
        }
    }
    if (build_tier8 && d->scan_vals && d->n_scan > 0U && !d->tier8_vals) {
        uint8_t max_tc = 8U;
        uint32_t n8 = 0U;
        for (uint32_t i = 0U; i < d->n_scan; i++) {
            if (d->scan_costs[i] <= 8U) n8++;
        }
        if (n8 < 2048U) {
            max_tc = 9U;
            n8 = 0U;
            for (uint32_t i = 0U; i < d->n_scan; i++) {
                if (d->scan_costs[i] <= 9U) n8++;
            }
            if (n8 < 1024U) {
                max_tc = 10U;
                n8 = 0U;
                for (uint32_t i = 0U; i < d->n_scan; i++) {
                    if (d->scan_costs[i] <= 10U) n8++;
                }
            }
        }
        if (n8 >= 256U) {
            uint64_t *tv = (uint64_t *)malloc((size_t)n8 * sizeof(uint64_t));
            uint8_t  *tc = (uint8_t *)malloc((size_t)n8 * sizeof(uint8_t));
            if (tv && tc) {
                uint32_t o = 0U;
                for (uint32_t i = 0U; i < d->n_scan; i++) {
                    if (d->scan_costs[i] <= max_tc) {
                        tv[o] = d->scan_vals[i];
                        tc[o] = d->scan_costs[i];
                        o++;
                    }
                }
                d->tier8_vals = tv;
                d->tier8_costs = tc;
                d->n_tier8 = o;
                d->alloc_bytes += (uint64_t)n8 * (sizeof(uint64_t) + sizeof(uint8_t));
            } else {
                free(tv);
                free(tc);
            }
        }
    }
}

/* Parallel worker context for lock-free 64-shard Universal U construction */
typedef struct {
    BigDict *d;
    int tid;
    int n_threads;
    uint32_t base_idx;
    uint32_t max_idx;
    uint32_t local_n;
    uint32_t d5_end;
    uint32_t d6_end;
    uint32_t phase_a_end;
    int32_t bcnt[65];
    int32_t bcap[65];
} UnivWorkerArg;

static inline void univ_prefetch_v(const BigDict *d, uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    if (v == 0 || v > d->vl) return;
    if (d->seen_bits_arr && v < d->seen_lim && (d->seen_bits_arr[v >> 6] & (1ULL << (v & 63U)))) return;
    uint64_t hv = hash64(v);
    uint32_t sh = (uint32_t)(hv >> 58) & (N_SHARDS - 1);
    uint32_t sb = sh << d->shard_shift;
    uint32_t h = (uint32_t)hv & d->shard_mask;
    __builtin_prefetch(&d->ht[sb | h], 0, 1);
#else
    (void)d; (void)v;
#endif
}

static inline void univ_par_add(UnivWorkerArg *w, uint64_t v, uint32_t pa, uint32_t pb, uint8_t op, uint8_t cost) {
    BigDict *d = w->d;
    if (v == 0 || v > d->vl || w->local_n >= w->max_idx) return;
    if (d->seen_bits_arr && v < d->seen_lim && (d->seen_bits_arr[v >> 6] & (1ULL << (v & 63U)))) return;
    int bl = bl64(v);
    if (w->bcap[bl] > 0 && w->bcnt[bl] >= w->bcap[bl]) return;

    uint64_t hv = hash64(v);
    uint32_t sh = (uint32_t)(hv >> 58) & (N_SHARDS - 1);
    uint32_t sb = sh << d->shard_shift;
    uint32_t sm = d->shard_mask;
    uint32_t h = (uint32_t)hv & sm;
    uint32_t slot = w->base_idx + w->local_n;
    int wrote = 0;
    for (uint32_t pr = 0U; pr <= sm; pr++) {
        int32_t idx = __atomic_load_n(&d->ht[sb | h], __ATOMIC_ACQUIRE);
        if (idx < 0) {
            if (!wrote) {
                d->vals[slot] = v;
                d->meta[slot] = pack_meta(pa, pb, op, cost);
                wrote = 1;
            }
            int32_t expected = -1;
            if (__atomic_compare_exchange_n(&d->ht[sb | h], &expected, (int32_t)slot, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                if (d->seen_bits_arr && v < d->seen_lim) {
                    uint64_t sbit = 1ULL << (v & 63U);
                    if ((d->seen_bits_arr[v >> 6] & sbit) == 0ULL) {
                        __atomic_fetch_or(&d->seen_bits_arr[v >> 6], sbit, __ATOMIC_RELAXED);
                    }
                }
                w->local_n++;
                w->bcnt[bl]++;
                return;
            }
            idx = expected;
        }
        if (idx >= 0 && d->vals[idx] == v) return;
        h = (h + 1U) & sm;
    }
}

typedef struct {
    BigDict *d;
    int tid;
    int n_threads;
    uint32_t pa_end;
    uint32_t shard_base;
    uint32_t shard_len;
    size_t ht_start;
    size_t ht_count;
    uint32_t bm_mask;
} UnivAccelArg;

static void univ_ht_clear_body(UnivAccelArg *a) {
    if (a->ht_count > 0U) {
        memset(a->d->ht + a->ht_start, 0xFF, a->ht_count * sizeof(int32_t));
    }
}

static void univ_fin_body(UnivAccelArg *a) {
    BigDict *d = a->d;
    uint64_t *blm = d->bloom;
    uint32_t bm_m = a->bm_mask;
    for (uint32_t i = (uint32_t)a->tid; i < a->pa_end; i += (uint32_t)a->n_threads) {
        uint64_t vv = d->vals[i];
        if (vv == 0ULL) continue;
        if (d->seen_bits_arr && vv < d->seen_lim) {
            uint64_t sb = 1ULL << (vv & 63U);
            if ((d->seen_bits_arr[vv >> 6] & sb) == 0ULL) {
                __atomic_fetch_or(&d->seen_bits_arr[vv >> 6], sb, __ATOMIC_RELAXED);
            }
        }
        if (blm && bm_m > 0U) {
            uint64_t hv = hash64(vv);
            uint32_t bi = (uint32_t)(hv >> 20) & bm_m;
            uint64_t bm = (1ULL << (hv & 63U)) | (1ULL << ((hv >> 6) & 63U)) | (1ULL << ((hv >> 12) & 63U));
            if ((__atomic_load_n(&blm[bi], __ATOMIC_RELAXED) & bm) != bm) {
                __atomic_fetch_or(&blm[bi], bm, __ATOMIC_RELAXED);
            }
        }
    }
    for (uint32_t k = 0U; k < a->shard_len; k++) {
        uint64_t vv = d->vals[a->shard_base + k];
        if (vv == 0ULL) continue;
        if (d->seen_bits_arr && vv < d->seen_lim) {
            uint64_t sb = 1ULL << (vv & 63U);
            if ((d->seen_bits_arr[vv >> 6] & sb) == 0ULL) {
                __atomic_fetch_or(&d->seen_bits_arr[vv >> 6], sb, __ATOMIC_RELAXED);
            }
        }
        if (blm && bm_m > 0U) {
            uint64_t hv = hash64(vv);
            uint32_t bi = (uint32_t)(hv >> 20) & bm_m;
            uint64_t bm = (1ULL << (hv & 63U)) | (1ULL << ((hv >> 6) & 63U)) | (1ULL << ((hv >> 12) & 63U));
            if ((__atomic_load_n(&blm[bi], __ATOMIC_RELAXED) & bm) != bm) {
                __atomic_fetch_or(&blm[bi], bm, __ATOMIC_RELAXED);
            }
        }
    }
}

#ifdef _WIN32
static DWORD WINAPI win_ht_clear_worker(LPVOID arg) { univ_ht_clear_body((UnivAccelArg *)arg); return 0; }
static DWORD WINAPI win_fin_worker(LPVOID arg) { univ_fin_body((UnivAccelArg *)arg); return 0; }
#else
static void* posix_ht_clear_worker(void *arg) { univ_ht_clear_body((UnivAccelArg *)arg); return NULL; }
static void* posix_fin_worker(void *arg) { univ_fin_body((UnivAccelArg *)arg); return NULL; }
#endif

typedef struct {
    uint64_t v;
    uint32_t pa;
    uint32_t pb;
    uint8_t op;
    uint8_t cost;
    uint32_t sb_idx;
} UnivCand;

static inline void univ_flush_batch(UnivWorkerArg *w, UnivCand *buf, int cnt) {
    BigDict *d = w->d;
    int kept = 0;
    for (int k = 0; k < cnt; k++) {
        uint64_t v = buf[k].v;
        if (v == 0ULL || v > d->vl) continue;
        if (d->seen_bits_arr && v < d->seen_lim && (d->seen_bits_arr[v >> 6] & (1ULL << (v & 63U)))) continue;
        int bl = bl64(v);
        if (w->bcap[bl] > 0 && w->bcnt[bl] >= w->bcap[bl]) continue;
        uint64_t hv = hash64(v);
        uint32_t sh = (uint32_t)(hv >> 58) & (N_SHARDS - 1);
        uint32_t sb = sh << d->shard_shift;
        uint32_t h = (uint32_t)hv & d->shard_mask;
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&d->ht[sb | h], 1, 1);
#endif
        buf[kept] = buf[k];
        buf[kept].sb_idx = sb | h;
        kept++;
    }
    uint32_t sm = d->shard_mask;
    for (int k = 0; k < kept && w->local_n < w->max_idx; k++) {
        uint64_t v = buf[k].v;
        int bl = bl64(v);
        if (w->bcap[bl] > 0 && w->bcnt[bl] >= w->bcap[bl]) continue;
        uint32_t sb = buf[k].sb_idx & ~sm;
        uint32_t h = buf[k].sb_idx & sm;
        uint32_t slot = w->base_idx + w->local_n;
        int wrote = 0;
        for (uint32_t pr = 0U; pr <= sm; pr++) {
            int32_t idx = __atomic_load_n(&d->ht[sb | h], __ATOMIC_ACQUIRE);
            if (idx < 0) {
                if (!wrote) {
                    d->vals[slot] = v;
                    d->meta[slot] = pack_meta(buf[k].pa, buf[k].pb, buf[k].op, buf[k].cost);
                    wrote = 1;
                }
                int32_t expected = -1;
                if (__atomic_compare_exchange_n(&d->ht[sb | h], &expected, (int32_t)slot, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    if (d->seen_bits_arr && v < d->seen_lim) {
                        uint64_t sbit = 1ULL << (v & 63U);
                        if ((d->seen_bits_arr[v >> 6] & sbit) == 0ULL) {
                            __atomic_fetch_or(&d->seen_bits_arr[v >> 6], sbit, __ATOMIC_RELAXED);
                        }
                    }
                    w->local_n++;
                    w->bcnt[bl]++;
                    break;
                }
                idx = expected;
            }
            if (idx >= 0 && d->vals[idx] == v) break;
            h = (h + 1U) & sm;
        }
    }
}

static void univ_worker_body(UnivWorkerArg *w) {
    BigDict *d = w->d;
    uint32_t nt = (uint32_t)(w->n_threads > 0 ? w->n_threads : 1);
    uint32_t tid = (uint32_t)(w->tid >= 0 ? w->tid : 0);
    uint32_t d2 = w->d5_end;      /* [0..d2): cost <= 2 (~3,759 exact base items) */
    uint32_t pa_end = w->phase_a_end; /* [d2..pa_end): cost = 3 (~8.08M exact d3 items) */
    uint32_t span_d3 = (pa_end > d2) ? (pa_end - d2) : 0U;
    UnivCand cbuf[24];
    int ccnt = 0;

    /* Stage P4A (Parallel batched depth-4: all d3 x fundamental d0..2 -> crisp cost 4..6) */
    uint32_t j_lim_a = d2 < ((d->cap >= 300000000U) ? 1400U : 720U) ? d2 : ((d->cap >= 300000000U) ? 1400U : 720U);
    uint32_t tgt_i_a = (d->cap >= 300000000U) ? span_d3 : ((d->cap >= 100000000U) ? 2400000U : 900000U);
    uint32_t stride_ia = (tgt_i_a > 0U && span_d3 > tgt_i_a) ? (span_d3 / tgt_i_a) : 1U;
    if (stride_ia < 1U) stride_ia = 1U;
    uint32_t budget_a = (w->max_idx * 45U) / 100U;
    for (uint32_t i = d2 + tid * stride_ia; i < pa_end && w->local_n < budget_a; i += nt * stride_ia) {
        uint64_t a = d->vals[i];
        if (a == 0ULL || bl64(a) > 48) continue;
        for (uint32_t j = 0U; j < j_lim_a && w->local_n < budget_a; j++) {
            uint64_t b = d->vals[j];
            if (j > 0U) {
                u128 p = (u128)a * (u128)b;
                if (p <= (u128)d->vl) cbuf[ccnt++] = (UnivCand){(uint64_t)p, i, j, OP_MUL, 6, 0U};
            }
            u128 s = (u128)a + (u128)b;
            if (s <= (u128)d->vl) cbuf[ccnt++] = (UnivCand){(uint64_t)s, i, j, OP_ADD, 6, 0U};
            if (a != b) {
                uint64_t hi = a > b ? a : b, lo = a > b ? b : a;
                uint32_t phi = a > b ? i : j, plo = a > b ? j : i;
                cbuf[ccnt++] = (UnivCand){hi - lo, phi, plo, OP_SUB, 6, 0U};
            }
            if (ccnt >= 18) { univ_flush_batch(w, cbuf, ccnt); ccnt = 0; }
        }
    }
    if (ccnt > 0) { univ_flush_batch(w, cbuf, ccnt); ccnt = 0; }

    /* Stage P4B (Parallel batched d3 x strided d3 across ALL bit-lengths -> dense cost 7) */
    if (w->local_n < w->max_idx && span_d3 > 16U) {
        uint32_t tgt_i_b = (d->cap >= 400000000U) ? span_d3 : ((d->cap >= 120000000U) ? 2600000U : 700000U);
        uint32_t stride_ib = (span_d3 > tgt_i_b) ? (span_d3 / tgt_i_b) : 1U;
        if (stride_ib < 1U) stride_ib = 1U;
        uint32_t n_jb = (d->cap >= 400000000U) ? 480U : ((d->cap >= 120000000U) ? 320U : 200U);
        uint32_t stride_jb = (span_d3 > n_jb) ? (span_d3 / n_jb) : 1U;
        if (stride_jb < 1U) stride_jb = 1U;
        uint32_t budget_b = (w->max_idx * 88U) / 100U;
        uint64_t miss_b = 0ULL;
        for (uint32_t i = d2 + tid * stride_ib; i < pa_end && w->local_n < budget_b; i += nt * stride_ib) {
            uint64_t a = d->vals[i];
            if (a == 0ULL || bl64(a) > 46) continue;
            uint32_t prev_n = w->local_n;
            uint32_t j_off = (i * 7U + tid) % stride_jb;
            for (uint32_t j = d2 + j_off; j < pa_end && w->local_n < budget_b; j += stride_jb) {
                uint64_t b = d->vals[j];
                if (b <= 1ULL || bl64(b) > 44) continue;
                u128 p = (u128)a * (u128)b;
                if (p <= (u128)d->vl) cbuf[ccnt++] = (UnivCand){(uint64_t)p, i, j, OP_MUL, 7, 0U};
                u128 s = (u128)a + (u128)b;
                if (s <= (u128)d->vl) cbuf[ccnt++] = (UnivCand){(uint64_t)s, i, j, OP_ADD, 7, 0U};
                if (a != b) {
                    uint64_t hi = a > b ? a : b, lo = a > b ? b : a;
                    uint32_t phi = a > b ? i : j, plo = a > b ? j : i;
                    cbuf[ccnt++] = (UnivCand){hi - lo, phi, plo, OP_SUB, 7, 0U};
                }
                if (ccnt >= 18) { univ_flush_batch(w, cbuf, ccnt); ccnt = 0; }
            }
            if (ccnt > 0) { univ_flush_batch(w, cbuf, ccnt); ccnt = 0; }
            if ((w->local_n - prev_n) < 4U) {
                miss_b += n_jb;
                if (miss_b > 280000ULL) break;
            } else {
                miss_b = 0ULL;
            }
        }
    }
    if (ccnt > 0) { univ_flush_batch(w, cbuf, ccnt); ccnt = 0; }

    /* Stage P5 (Parallel thread-local depth-5 top-up: each shard reads ONLY its own d4 values x d0..2) */
    if (w->local_n < w->max_idx) {
        uint32_t cur_loc = w->local_n;
        uint32_t j_lim_c = d2 < 720U ? d2 : 720U;
        uint32_t stride_c = (cur_loc > 1500000U) ? (cur_loc / 1500000U) : 1U;
        if (stride_c < 1U) stride_c = 1U;
        for (uint32_t off = 0U; off < cur_loc && w->local_n < w->max_idx; off += stride_c) {
            uint32_t i = w->base_idx + off;
            uint64_t a = d->vals[i];
            if (a == 0ULL || bl64(a) > 45) continue;
            for (uint32_t j = 1U; j < j_lim_c && w->local_n < w->max_idx; j++) {
                uint64_t b = d->vals[j];
                u128 p = (u128)a * (u128)b;
                if (p <= (u128)d->vl) cbuf[ccnt++] = (UnivCand){(uint64_t)p, i, j, OP_MUL, 8, 0U};
                u128 s = (u128)a + (u128)b;
                if (s <= (u128)d->vl) cbuf[ccnt++] = (UnivCand){(uint64_t)s, i, j, OP_ADD, 8, 0U};
                if (a != b) {
                    uint64_t hi = a > b ? a : b, lo = a > b ? b : a;
                    uint32_t phi = a > b ? i : j, plo = a > b ? j : i;
                    cbuf[ccnt++] = (UnivCand){hi - lo, phi, plo, OP_SUB, 8, 0U};
                }
                if (ccnt >= 18) { univ_flush_batch(w, cbuf, ccnt); ccnt = 0; }
            }
        }
        if (ccnt > 0) { univ_flush_batch(w, cbuf, ccnt); ccnt = 0; }
    }
    /* Secondary wide pass over d4 if bucket limits left slots */
    if (w->local_n < (w->max_idx * 96U) / 100U) {
        uint32_t cur_loc2 = w->local_n;
        uint32_t stride_c2 = (cur_loc2 > 400000U) ? (cur_loc2 / 400000U) : 1U;
        if (stride_c2 < 1U) stride_c2 = 1U;
        uint32_t stride_j2 = (span_d3 > 160U) ? (span_d3 / 160U) : 1U;
        for (uint32_t off = 0U; off < cur_loc2 && w->local_n < w->max_idx; off += stride_c2) {
            uint32_t i = w->base_idx + off;
            uint64_t a = d->vals[i];
            if (a == 0ULL || bl64(a) > 42) continue;
            for (uint32_t j = d2 + (off % stride_j2); j < pa_end && w->local_n < w->max_idx; j += stride_j2) {
                uint64_t b = d->vals[j];
                if (b <= 1ULL || bl64(b) > 40) continue;
                u128 p = (u128)a * (u128)b;
                if (p <= (u128)d->vl) cbuf[ccnt++] = (UnivCand){(uint64_t)p, i, j, OP_MUL, 9, 0U};
                u128 s = (u128)a + (u128)b;
                if (s <= (u128)d->vl) cbuf[ccnt++] = (UnivCand){(uint64_t)s, i, j, OP_ADD, 9, 0U};
                if (a != b) {
                    uint64_t hi = a > b ? a : b, lo = a > b ? b : a;
                    uint32_t phi = a > b ? i : j, plo = a > b ? j : i;
                    cbuf[ccnt++] = (UnivCand){hi - lo, phi, plo, OP_SUB, 9, 0U};
                }
                if (ccnt >= 18) { univ_flush_batch(w, cbuf, ccnt); ccnt = 0; }
            }
        }
        if (ccnt > 0) { univ_flush_batch(w, cbuf, ccnt); ccnt = 0; }
    }
    if (w->local_n < w->max_idx) {
        d->vals[w->base_idx + w->local_n] = 0ULL;
        d->meta[w->base_idx + w->local_n] = 0ULL;
    }
}

#ifdef _WIN32
static DWORD WINAPI win_univ_worker(LPVOID arg) { univ_worker_body((UnivWorkerArg *)arg); return 0; }
#else
static void* posix_univ_worker(void *arg) { univ_worker_body((UnivWorkerArg *)arg); return NULL; }
#endif

static void _populate_univ_bigdict(BigDict *d, int n_threads) {
    uint32_t cap = d->cap;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 16) n_threads = 16;

    /* Defer Bloom filter writes until parallel univ_fin_body so depth 0..3 build has 0 extra DRAM RMWs */
    uint64_t *saved_blm = d->bloom;
    d->bloom = NULL;

    for (int bl = 1; bl <= 64; bl++) {
        if (bl <= 24)      d->bucket_cap[bl] = (int32_t)(cap / 10U);
        else if (bl <= 38) d->bucket_cap[bl] = (int32_t)(cap / 12U);
        else if (bl <= 46) d->bucket_cap[bl] = (int32_t)(cap / 20U);
        else               d->bucket_cap[bl] = (int32_t)(cap / 45U);
    }

    bd_add(d, 1ULL, EMPTY_PA, EMPTY_PA, OP_ADD, 0, 0);
    int32_t i1 = bd_find(d, 1ULL);
    if (i1 >= 0) bd_add(d, 2ULL, (uint32_t)i1, (uint32_t)i1, OP_ADD, 1, 0);
    uint64_t sq = 2ULL;
    while (sq <= d->vl && sq <= d->vl / sq) {
        int32_t isq = bd_find(d, sq);
        if (isq < 0) break;
        uint8_t c_next = meta_cost(d->meta[isq]) + 1;
        sq = sq * sq;
        bd_add(d, sq, (uint32_t)isq, (uint32_t)isq, OP_MUL, c_next, 0);
    }

    /* Depth 1..3 exhaustive (~3,759 d<=2 + ~8.08M d=3 in <0.7s) with software prefetch; depth 4+ runs parallel */
    uint32_t ls = 0, le = d->n, d2_end = d->n;
    for (int depth = 1; depth <= 3 && d->n < cap; depth++) {
        uint8_t c_est = (uint8_t)(depth <= 63 ? depth : 63);
        for (uint32_t i = ls; i < le && d->n < cap; i++) {
            uint64_t a = d->vals[i];
            for (uint32_t j = 0; j < le && d->n < cap; j++) {
                if (j > i && j >= ls) continue;
                if (j + 6U < le && depth >= 3) {
                    uint64_t bn = d->vals[j + 6U];
                    u128 pn = (u128)a * (u128)bn;
                    if (pn <= (u128)d->vl) univ_prefetch_v(d, (uint64_t)pn);
                    u128 sn = (u128)a + (u128)bn;
                    if (sn <= (u128)d->vl) univ_prefetch_v(d, (uint64_t)sn);
                    if (a != bn) univ_prefetch_v(d, a > bn ? (a - bn) : (bn - a));
                }
                uint64_t b = d->vals[j];
                u128 p = (u128)a * (u128)b;
                if (p <= (u128)d->vl) bd_add(d, (uint64_t)p, i, j, OP_MUL, c_est, 0);
                u128 s = (u128)a + (u128)b;
                if (s <= (u128)d->vl) bd_add(d, (uint64_t)s, i, j, OP_ADD, c_est, 0);
                if (a != b) {
                    uint64_t hi = a > b ? a : b, lo = a > b ? b : a;
                    uint32_t phi = a > b ? i : j, plo = a > b ? j : i;
                    bd_add(d, hi - lo, phi, plo, OP_SUB, c_est, 0);
                    if (lo > 1 && hi % lo == 0) bd_add(d, hi / lo, phi, plo, OP_DIV, c_est, 0);
                }
            }
        }
        ls = le; le = d->n;
        if (depth == 2) d2_end = d->n;
    }

    /* Parallel depth 4+ batched lock-free 64-shard expansion across ALL CPU cores */
    uint32_t pa_end = d->n;
    uint32_t total_valid = pa_end;
    uint32_t span_starts[17];
    uint32_t span_lens[17];
    int n_spans = 1;
    span_starts[0] = 1U;
    span_lens[0] = (pa_end > 1U) ? (pa_end - 1U) : 0U;
    d->bloom = saved_blm;
    if (pa_end < cap) {
        UnivWorkerArg wargs[16];
        uint32_t chunk = (cap - pa_end) / (uint32_t)n_threads;
        for (int t = 0; t < n_threads; t++) {
            wargs[t].d = d;
            wargs[t].tid = t;
            wargs[t].n_threads = n_threads;
            wargs[t].base_idx = pa_end + (uint32_t)t * chunk;
            wargs[t].max_idx = chunk;
            wargs[t].local_n = 0;
            wargs[t].d5_end = d2_end;
            wargs[t].d6_end = pa_end;
            wargs[t].phase_a_end = pa_end;
            memset(wargs[t].bcnt, 0, sizeof(wargs[t].bcnt));
            for (int bl = 1; bl <= 64; bl++) {
                int32_t rem_c = d->bucket_cap[bl] - d->bucket_cnt[bl];
                wargs[t].bcap[bl] = (rem_c > 0) ? (rem_c / n_threads + 1) : 1;
            }
        }
#ifdef _WIN32
        HANDLE th[16];
        for (int t = 0; t < n_threads; t++) th[t] = CreateThread(NULL, 0, win_univ_worker, &wargs[t], 0, NULL);
        WaitForMultipleObjects((DWORD)n_threads, th, TRUE, INFINITE);
        for (int t = 0; t < n_threads; t++) CloseHandle(th[t]);
#else
        pthread_t th[16];
        for (int t = 0; t < n_threads; t++) pthread_create(&th[t], NULL, posix_univ_worker, &wargs[t]);
        for (int t = 0; t < n_threads; t++) pthread_join(th[t], NULL);
#endif
        for (int t = 0; t < n_threads; t++) {
            total_valid += wargs[t].local_n;
            span_starts[n_spans] = wargs[t].base_idx;
            span_lens[n_spans] = wargs[t].local_n;
            n_spans++;
        }
        d->n = total_valid;
        uint32_t nw_p = d->shm_bloom_words;
        if (!d->bloom && total_valid > 0U) {
            uint32_t max_w = (total_valid >= 200000000U) ? (1U << 26)
                           : ((total_valid > 40000000U) ? (1U << 24)
                           : ((total_valid > 4000000U) ? (1U << 23) : (1U << 21)));
            uint64_t want_b = (uint64_t)total_valid * 14ULL;
            if (want_b < (1ULL << 18)) want_b = (1ULL << 18);
            nw_p = 4096U;
            while ((uint64_t)nw_p * 64ULL < want_b && nw_p < max_w) nw_p <<= 1U;
            d->bloom = (uint64_t *)calloc(nw_p, sizeof(uint64_t));
            if (d->bloom) d->alloc_bytes += (uint64_t)nw_p * sizeof(uint64_t);
            else nw_p = 0U;
        }
        uint32_t bm_m_p = (d->bloom && nw_p > 0U) ? (nw_p - 1U) : 0U;
        UnivAccelArg fargs[16];
        for (int t = 0; t < n_threads; t++) {
            fargs[t].d = d;
            fargs[t].tid = t;
            fargs[t].n_threads = n_threads;
            fargs[t].pa_end = pa_end;
            fargs[t].shard_base = wargs[t].base_idx;
            fargs[t].shard_len = wargs[t].local_n;
            fargs[t].ht_start = 0U;
            fargs[t].ht_count = 0U;
            fargs[t].bm_mask = bm_m_p;
        }
#ifdef _WIN32
        HANDLE fth[16];
        for (int t = 0; t < n_threads; t++) fth[t] = CreateThread(NULL, 0, win_fin_worker, &fargs[t], 0, NULL);
        WaitForMultipleObjects((DWORD)n_threads, fth, TRUE, INFINITE);
        for (int t = 0; t < n_threads; t++) CloseHandle(fth[t]);
#else
        pthread_t fth[16];
        for (int t = 0; t < n_threads; t++) pthread_create(&fth[t], NULL, posix_fin_worker, &fargs[t]);
        for (int t = 0; t < n_threads; t++) pthread_join(fth[t], NULL);
#endif
        if (d->bloom && bm_m_p > 0U) d->bloom_mask = bm_m_p;
    }

    /* Extract compact high-yield divisor array `scan_vals` (12M on >=500M U, 6M on >=200M U, 1.5M otherwise) */
    uint32_t max_udiv = d->shm_scan_cap > 0U ? d->shm_scan_cap : ((d->cap >= 500000000U) ? 12000000U : ((d->cap >= 200000000U) ? 6000000U : 1500000U));
    if (!d->scan_vals) {
        d->scan_vals = (uint64_t *)malloc(sizeof(uint64_t) * max_udiv);
        d->scan_costs = (uint8_t *)malloc(sizeof(uint8_t) * max_udiv);
        if (d->scan_vals && d->scan_costs) {
            d->alloc_bytes += (uint64_t)(sizeof(uint64_t) + sizeof(uint8_t)) * max_udiv;
        }
    }
    if (d->scan_vals && d->scan_costs) {
        uint32_t lim_lo = max_udiv / 3U;
        uint32_t lim_mid = max_udiv - lim_lo;
        uint32_t cnt_lo = 0, cnt_mid = 0, out_u = 0;
        uint32_t stale_lo = 0U;
        for (int sp_i = 0; sp_i < n_spans && out_u < max_udiv; sp_i++) {
            uint32_t sb = span_starts[sp_i];
            uint32_t sl = span_lens[sp_i];
            for (uint32_t off = 0U; off < sl && out_u < max_udiv; off++) {
                uint64_t v = d->vals[sb + off];
                if (v <= 1ULL) continue;
                int bl = bl64(v);
                if (bl <= 23 && cnt_lo < lim_lo) {
                    d->scan_vals[out_u] = v;
                    d->scan_costs[out_u] = meta_cost(d->meta[sb + off]);
                    cnt_lo++; out_u++;
                    stale_lo = 0U;
                } else if (bl >= 24 && bl <= 34 && cnt_mid < lim_mid) {
                    d->scan_vals[out_u] = v;
                    d->scan_costs[out_u] = meta_cost(d->meta[sb + off]);
                    cnt_mid++; out_u++;
                } else if (cnt_mid >= lim_mid) {
                    stale_lo++;
                    if (stale_lo >= 2000000U) break;
                }
                if (cnt_lo >= lim_lo && cnt_mid >= lim_mid) break;
            }
            if ((cnt_lo >= lim_lo && cnt_mid >= lim_mid) || (cnt_mid >= lim_mid && stale_lo >= 2000000U)) break;
        }
        if (out_u > 1U) {
            SortPair *sp_u = (SortPair *)malloc((size_t)out_u * sizeof(SortPair));
            if (sp_u) {
                for (uint32_t i = 0U; i < out_u; i++) {
                    sp_u[i].v = d->scan_vals[i];
                    sp_u[i].c = d->scan_costs[i];
                }
                radix_sort_sp(sp_u, out_u);
                for (uint32_t i = 0U; i < out_u; i++) {
                    d->scan_vals[i] = sp_u[i].v;
                    d->scan_costs[i] = sp_u[i].c;
                }
                free(sp_u);
            }
        }
        d->n_scan = out_u;
    }
    bd_finalize_accel(d, 0);
}

EXPORT void* fe_univ_alloc_shared(uint32_t cap, uint32_t ht_pow);
EXPORT uint32_t fe_univ_populate_shared(void *p, int n_threads);

/*
 * Global Parent-Shared Read-Only Universal `{1}` Dictionary built across `n_threads`
 * lock-free sharded OS threads (~6 M nodes/sec!).
 */
EXPORT void* fe_univ_create(uint32_t cap, uint32_t ht_pow, int n_threads) {
#ifndef _WIN32
    /* On POSIX, map >=8M Universal U in a single MADV_HUGEPAGE MAP_SHARED arena so
       both hugepages and multi-threaded HT clearing prevent 4KB TLB stalls. */
    if (cap >= 8000000U) {
        void *shm_u = fe_univ_alloc_shared(cap, ht_pow);
        if (shm_u) {
            fe_univ_populate_shared(shm_u, n_threads);
            return shm_u;
        }
    }
#endif
    BigDict *d = alloc_bigdict_ex(cap, ht_pow, (1ULL << 61), 1);
    if (!d) return NULL;
    int nt = n_threads < 1 ? 1 : (n_threads > 16 ? 16 : n_threads);
    size_t ht_words = (size_t)(1ULL << (d->shard_shift + 6U));
    if (nt > 1 && ht_words >= 65536U) {
        UnivAccelArg hargs[16];
        size_t hchunk = ht_words / (size_t)nt;
        for (int t = 0; t < nt; t++) {
            hargs[t].d = d;
            hargs[t].ht_start = (size_t)t * hchunk;
            hargs[t].ht_count = (t == nt - 1) ? (ht_words - (size_t)t * hchunk) : hchunk;
        }
#ifdef _WIN32
        HANDLE hth[16];
        for (int t = 0; t < nt; t++) hth[t] = CreateThread(NULL, 0, win_ht_clear_worker, &hargs[t], 0, NULL);
        WaitForMultipleObjects((DWORD)nt, hth, TRUE, INFINITE);
        for (int t = 0; t < nt; t++) CloseHandle(hth[t]);
#else
        pthread_t hth[16];
        for (int t = 0; t < nt; t++) pthread_create(&hth[t], NULL, posix_ht_clear_worker, &hargs[t]);
        for (int t = 0; t < nt; t++) pthread_join(hth[t], NULL);
#endif
    } else {
        memset(d->ht, 0xFF, ht_words * sizeof(int32_t));
    }
    d->shm_ready = 1;
    _populate_univ_bigdict(d, nt);
    return d;
}

EXPORT void* fe_univ_alloc_shared(uint32_t cap, uint32_t ht_pow) {
#ifdef _WIN32
    (void)cap; (void)ht_pow;
    return NULL;
#else
    if (cap > 800000000U) cap = 800000000U;
    if (ht_pow < 12U) ht_pow = 12U;
    while ((1ULL << ht_pow) < (uint64_t)cap * 2ULL && ht_pow < 30U) ht_pow++;
    while ((1ULL << ht_pow) < (uint64_t)cap + ((uint64_t)cap >> 1) && ht_pow < 31U) ht_pow++;
    uint64_t ht_size = 1ULL << ht_pow;
    uint32_t sbits = 24U;
    if (cap >= 200000000U) sbits = 31U;
    else if (cap >= 20000000U) sbits = 28U;
    else if (cap >= 6000000U) sbits = 27U;
    else if (cap >= 1500000U) sbits = 26U;
    size_t seen_words = (size_t)1ULL << (sbits - 6U);
    uint32_t max_udiv = (cap >= 500000000U) ? 12000000U : ((cap >= 200000000U) ? 6000000U : 1500000U);
    uint32_t blm_words = (cap >= 200000000U) ? (1U << 26)
                       : ((cap > 40000000U) ? (1U << 24)
                       : ((cap > 4000000U) ? (1U << 23) : (1U << 21)));

    size_t sz_hd = (sizeof(BigDict) + 63ULL) & ~63ULL;
    size_t sz_sb = (seen_words * sizeof(uint64_t) + 63ULL) & ~63ULL;
    size_t sz_v  = ((size_t)cap * sizeof(uint64_t) + 63ULL) & ~63ULL;
    size_t sz_m  = ((size_t)cap * sizeof(uint64_t) + 63ULL) & ~63ULL;
    size_t sz_h  = ((size_t)ht_size * sizeof(int32_t) + 63ULL) & ~63ULL;
    size_t sz_sv = ((size_t)max_udiv * sizeof(uint64_t) + 63ULL) & ~63ULL;
    size_t sz_sc = ((size_t)max_udiv * sizeof(uint8_t) + 63ULL) & ~63ULL;
    size_t sz_bl = ((size_t)blm_words * sizeof(uint64_t) + 63ULL) & ~63ULL;
    size_t tot = sz_hd + sz_sb + sz_v + sz_m + sz_h + sz_sv + sz_sc + sz_bl;

    void *mem = mmap(NULL, tot, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return NULL;
#ifdef MADV_HUGEPAGE
    madvise(mem, tot, MADV_HUGEPAGE);
#endif
    uint8_t *ptr = (uint8_t *)mem;
    BigDict *d = (BigDict *)ptr;
    memset(d, 0, sizeof(BigDict));
    size_t off = sz_hd;
    d->seen_bits_arr = (uint64_t *)(ptr + off); off += sz_sb;
    d->vals          = (uint64_t *)(ptr + off); off += sz_v;
    d->meta          = (uint64_t *)(ptr + off); off += sz_m;
    d->ht            = (int32_t  *)(ptr + off); off += sz_h;
    d->scan_vals     = (uint64_t *)(ptr + off); off += sz_sv;
    d->scan_costs    = (uint8_t  *)(ptr + off); off += sz_sc;
    d->bloom         = (uint64_t *)(ptr + off); off += sz_bl;

    d->shard_shift = ht_pow - 6U;
    d->shard_mask = (1U << d->shard_shift) - 1U;
    d->cap = cap;
    d->vl = (1ULL << 61);
    d->seen_bits = sbits;
    d->seen_lim = 1ULL << sbits;
    d->alloc_bytes = (uint64_t)tot;
    d->shm_ready = 0;
    d->shm_bytes = tot;
    d->shm_ht_words = (uint64_t)ht_size;
    d->shm_scan_cap = max_udiv;
    d->shm_bloom_words = blm_words;
    return d;
#endif
}

EXPORT uint32_t fe_univ_populate_shared(void *p, int n_threads) {
    BigDict *d = (BigDict *)p;
    if (!d || d->shm_bytes == 0) return 0U;
    int nt = n_threads < 1 ? 1 : (n_threads > 16 ? 16 : n_threads);
    size_t ht_words = (size_t)(1ULL << (d->shard_shift + 6U));
    if (nt > 1 && ht_words >= 65536U) {
        UnivAccelArg hargs[16];
        size_t hchunk = ht_words / (size_t)nt;
        for (int t = 0; t < nt; t++) {
            hargs[t].d = d;
            hargs[t].ht_start = (size_t)t * hchunk;
            hargs[t].ht_count = (t == nt - 1) ? (ht_words - (size_t)t * hchunk) : hchunk;
        }
#ifdef _WIN32
        HANDLE hth[16];
        for (int t = 0; t < nt; t++) hth[t] = CreateThread(NULL, 0, win_ht_clear_worker, &hargs[t], 0, NULL);
        WaitForMultipleObjects((DWORD)nt, hth, TRUE, INFINITE);
        for (int t = 0; t < nt; t++) CloseHandle(hth[t]);
#else
        pthread_t hth[16];
        for (int t = 0; t < nt; t++) pthread_create(&hth[t], NULL, posix_ht_clear_worker, &hargs[t]);
        for (int t = 0; t < nt; t++) pthread_join(hth[t], NULL);
#endif
    } else {
        memset(d->ht, 0xFF, ht_words * sizeof(int32_t));
    }
    if (d->bloom && d->shm_bloom_words > 0U) {
        memset(d->bloom, 0, (size_t)d->shm_bloom_words * sizeof(uint64_t));
        d->bloom_mask = 0U;
    }
    _populate_univ_bigdict(d, nt);
#ifdef _WIN32
    d->shm_ready = 1;
#else
    __atomic_store_n(&d->shm_ready, 1, __ATOMIC_RELEASE);
#endif
    return d->n;
}

EXPORT int fe_dict_is_ready(void *p) {
    const BigDict *d = (const BigDict *)p;
    if (!d) return 0;
    if (d->shm_bytes == 0) return 1;
#ifdef _WIN32
    return d->shm_ready;
#else
    return __atomic_load_n(&d->shm_ready, __ATOMIC_ACQUIRE) != 0 ? 1 : 0;
#endif
}

EXPORT void fe_dict_free(void *p) { free_bigdict((BigDict *)p); }
EXPORT uint32_t fe_dict_size(void *p) { return p ? ((BigDict *)p)->n : 0U; }
EXPORT uint32_t fe_scan_size(void *p) { return p ? ((BigDict *)p)->n_scan : 0U; }
EXPORT uint64_t fe_dict_bytes(void *p) { return p ? ((BigDict *)p)->alloc_bytes : 0ULL; }

EXPORT int32_t fe_dict_lookup(void *p, uint64_t v) {
    return bd_find((const BigDict *)p, v);
}

EXPORT void fe_dict_get(
    void *p, uint32_t idx, uint64_t *val, uint64_t *va, uint64_t *vb, int *op, int *cost
) {
    const BigDict *d = (const BigDict *)p;
    if (!d || idx >= d->cap || d->vals[idx] == 0ULL) { *op = -1; return; }
    uint64_t m = d->meta[idx];
    uint32_t pa = meta_pa(m), pb = meta_pb(m);
    *val = d->vals[idx];
    *cost = (int)meta_cost(m);
    if (pa == EMPTY_PA) {
        *op = 0; *va = 0; *vb = 0;
    } else {
        *op = (int)meta_op(m) + 1;
        *va = d->vals[pa];
        *vb = d->vals[pb];
    }
}

EXPORT uint32_t fe_dict_copy_scan(void *p, uint64_t *out) {
    const BigDict *d = (const BigDict *)p;
    if (!d || !d->scan_vals || d->n_scan == 0) return 0U;
    for (uint32_t i = 0; i < d->n_scan; i++) out[i] = d->scan_vals[i];
    return d->n_scan;
}

EXPORT uint32_t fe_dict_copy_scan_prefix(void *p, uint64_t *out, uint32_t max_n) {
    const BigDict *d = (const BigDict *)p;
    if (!d || !d->scan_vals || d->n_scan == 0 || max_n == 0) return 0U;
    uint32_t n = d->n_scan;
    if (n <= max_n) {
        for (uint32_t i = 0; i < n; i++) out[i] = d->scan_vals[i];
        return n;
    }
    uint32_t half = max_n / 2U;
    for (uint32_t i = 0; i < half; i++) out[i] = d->scan_vals[i];
    uint64_t rem_slots = max_n - half;
    uint64_t avail = n - half;
    for (uint64_t s = 0; s < rem_slots; s++) {
        out[half + (uint32_t)s] = d->scan_vals[half + (uint32_t)((s * avail) / rem_slots)];
    }
    return max_n;
}

EXPORT uint32_t fe_dict_copy_cheap(
    void *p, uint64_t *out, uint8_t *out_costs, uint32_t max_n, uint8_t max_cost, int min_bl, int max_bl
) {
    const BigDict *d = (const BigDict *)p;
    if (!d || !d->scan_vals || d->n_scan == 0U || max_n == 0U) return 0U;
    uint32_t total = 0U;
    for (uint32_t i = 0U; i < d->n_scan; i++) {
        uint64_t v = d->scan_vals[i];
        int bl = bl64(v);
        if (d->scan_costs[i] <= max_cost && bl >= min_bl && bl <= max_bl) total++;
    }
    if (total == 0U) return 0U;
    uint32_t stride = total > max_n ? (total / max_n) : 1U;
    if (stride < 1U) stride = 1U;
    uint32_t seen = 0U, out_n = 0U;
    for (uint32_t i = 0U; i < d->n_scan && out_n < max_n; i++) {
        uint64_t v = d->scan_vals[i];
        int bl = bl64(v);
        if (d->scan_costs[i] <= max_cost && bl >= min_bl && bl <= max_bl) {
            if ((seen % stride) == 0U) {
                out[out_n] = v;
                if (out_costs) out_costs[out_n] = d->scan_costs[i];
                out_n++;
            }
            seen++;
        }
    }
    return out_n;
}

/*
 * Fast Per-Puzzle Seed Dictionary `D_local` (builds up to 10M nodes cleanly in ~1-2s).
 */
EXPORT void* fe_local_create(
    const uint64_t *seeds, int ns, uint64_t vl, uint32_t cap, uint32_t ht_pow,
    uint32_t per_b, uint32_t scan_cap
) {
    BigDict *d = alloc_bigdict(cap, ht_pow, vl);
    if (!d) return NULL;
    for (int bl = 1; bl <= 64; bl++) {
        uint64_t bc;
        /* P2a Geometric bit-band allocation: avoid saturating <20b while feeding 20..64b hubs */
        if (bl <= 14)      bc = (per_b / 6ULL > 4096ULL) ? (per_b / 6ULL) : 4096ULL;
        else if (bl <= 19) bc = (uint64_t)per_b * 3ULL / 4ULL;
        else if (bl <= 34) bc = (uint64_t)per_b * 5ULL / 4ULL;
        else if (bl <= 49) bc = (uint64_t)per_b * 11ULL / 10ULL;
        else               bc = (uint64_t)per_b * 9ULL / 10ULL;
        uint64_t max_pos = (bl < 31) ? (1ULL << bl) : bc;
        if (bc > max_pos) bc = max_pos;
        d->bucket_cap[bl] = (int32_t)(bc < 512ULL ? 512ULL : bc);
    }

    for (int i = 0; i < ns; i++) bd_add(d, seeds[i], EMPTY_PA, EMPTY_PA, OP_ADD, 0, 0);
    if (bd_find(d, 1ULL) < 0 && ns > 0) {
        int32_t is0 = bd_find(d, seeds[0]);
        if (is0 >= 0) bd_add(d, 1ULL, (uint32_t)is0, (uint32_t)is0, OP_DIV, 1, 0);
    }

    /* Squaring backbone: 2, 4, 16, 256, 65536, 2^32 */
    int32_t i1 = bd_find(d, 1ULL);
    if (2ULL <= vl && bd_find(d, 2ULL) < 0 && i1 >= 0) {
        bd_add(d, 2ULL, (uint32_t)i1, (uint32_t)i1, OP_ADD, meta_cost(d->meta[i1]) + 1, 0);
    }
    uint64_t sq = 2ULL;
    while (sq <= vl && sq <= vl / sq) {
        int32_t idx = bd_find(d, sq);
        if (idx < 0) break;
        uint8_t co = meta_cost(d->meta[idx]);
        sq = sq * sq;
        bd_add(d, sq, (uint32_t)idx, (uint32_t)idx, OP_MUL, co + 1, 0);
    }

    /* Small doubling 1..1024 */
    uint64_t cur = 1ULL;
    while (cur <= 1024ULL && cur <= vl / 2ULL) {
        int32_t idx = bd_find(d, cur);
        if (idx < 0) break;
        bd_add(d, cur * 2ULL, (uint32_t)idx, (uint32_t)idx, OP_ADD, meta_cost(d->meta[idx]) + 1, 0);
        cur *= 2ULL;
    }

    /* Power-of-2 products */
    for (int pass = 0; pass < 3; pass++) {
        uint32_t lim = d->n;
        for (uint32_t i = 0; i < lim && d->n < cap; i++) {
            uint64_t a = d->vals[i]; if ((a & (a - 1)) != 0) continue;
            uint8_t ca = meta_cost(d->meta[i]);
            for (uint32_t j = i; j < lim && d->n < cap; j++) {
                uint64_t b = d->vals[j]; if ((b & (b - 1)) != 0) continue;
                u128 p = (u128)a * (u128)b;
                if (p <= (u128)vl) bd_add(d, (uint64_t)p, i, j, OP_MUL, ca + meta_cost(d->meta[j]) + 1, 0);
            }
        }
    }

    /* Small constants 1..256 */
    for (int it = 0; it < 3; it++) {
        uint32_t lim = d->n;
        for (uint32_t i = 0; i < lim && d->n < cap; i++) {
            uint64_t a = d->vals[i]; if (a > 256ULL) continue;
            uint8_t ca = meta_cost(d->meta[i]);
            for (uint32_t j = i; j < lim && d->n < cap; j++) {
                uint64_t b = d->vals[j]; if (b > 256ULL) continue;
                uint8_t nc = ca + meta_cost(d->meta[j]) + 1;
                if (a + b <= 256ULL) bd_add(d, a + b, i, j, OP_ADD, nc, 0);
                if (a * b <= 256ULL) bd_add(d, a * b, i, j, OP_MUL, nc, 0);
                if (a != b) {
                    uint64_t hi = a > b ? a : b, lo = a > b ? b : a;
                    uint32_t phi = a > b ? i : j, plo = a > b ? j : i;
                    bd_add(d, hi - lo, phi, plo, OP_SUB, nc, 0);
                }
            }
        }
    }

    /* Layer 1: cross seeds, powers & small constants */
    uint32_t base_end = d->n;
    for (uint32_t i = 0; i < base_end && d->n < cap; i++) {
        uint64_t a = d->vals[i]; uint8_t ca = meta_cost(d->meta[i]);
        if (ca > 8) continue;
        for (uint32_t j = i; j < base_end && d->n < cap; j++) {
            uint64_t b = d->vals[j]; uint8_t cb = meta_cost(d->meta[j]);
            if (cb > 8) continue;
            uint8_t nc = ca + cb + 1;
            u128 p = (u128)a * (u128)b;
            if (p <= (u128)vl) bd_add(d, (uint64_t)p, i, j, OP_MUL, nc, 1);
            u128 s = (u128)a + (u128)b;
            if (s <= (u128)vl) bd_add(d, (uint64_t)s, i, j, OP_ADD, nc, 1);
            if (a != b) {
                uint64_t hi = a > b ? a : b, lo = a > b ? b : a;
                uint32_t phi = a > b ? i : j, plo = a > b ? j : i;
                bd_add(d, hi - lo, phi, plo, OP_SUB, nc, 1);
                if (lo > 1 && hi % lo == 0) bd_add(d, hi / lo, phi, plo, OP_DIV, nc, 1);
            }
        }
    }

    /* Layer 2: bounded representative pairs descending by bit-length */
    uint16_t l2_max = (cap >= 16000000U) ? 18U : ((cap >= 8000000U) ? 17U : 16U);
    uint32_t per_bl_rep = (cap >= 16000000U) ? 520U : ((cap >= 8000000U) ? 240U : 200U);
    if (cap >= 36000000U) { l2_max = 19U; per_bl_rep = 680U; }
    int top_rep_bl = bl64(vl);
    int rep_hi_cap = (cap >= 8000000U) ? 60 : 52;
    if (top_rep_bl > rep_hi_cap) top_rep_bl = rep_hi_cap;
    if (top_rep_bl < 40) top_rep_bl = 40;
    uint32_t max_reps = (uint32_t)(top_rep_bl + 4) * per_bl_rep;
    uint32_t *reps = (uint32_t *)malloc(sizeof(uint32_t) * max_reps);
    uint32_t nr = 0;
    if (reps) {
        for (int bl = 1; bl <= top_rep_bl && nr < max_reps; bl++) {
            uint32_t cnt = 0;
            for (int tc = 0; tc <= 12 && cnt < per_bl_rep && nr < max_reps; tc++) {
                for (uint32_t k = 0; k < d->n && cnt < per_bl_rep && nr < max_reps; k++) {
                    if (bl64(d->vals[k]) == bl && meta_cost(d->meta[k]) == tc) {
                        reps[nr++] = k;
                        cnt++;
                    }
                }
            }
        }
        /* Progressive cost-shell admission so clean low-cost anchors fill buckets before deep pairs */
        static const uint16_t shell_hi[3] = {10U, 13U, 64U};
        uint16_t shell_lo = 0U;
        for (int sh_i = 0; sh_i < 3 && d->n < cap; sh_i++) {
            uint16_t s_hi = (sh_i == 2) ? l2_max : shell_hi[sh_i];
            for (int32_t ri = (int32_t)nr - 1; ri >= 0 && d->n < cap; ri--) {
                uint32_t ia = reps[ri];
                uint64_t a = d->vals[ia]; uint8_t ca = meta_cost(d->meta[ia]);
                if ((uint16_t)ca >= s_hi) continue;
                for (int32_t rj = 0; rj <= ri && d->n < cap; rj++) {
                    uint32_t ib = reps[rj];
                    uint64_t b = d->vals[ib]; uint8_t cb = meta_cost(d->meta[ib]);
                    uint16_t raw_nc = (uint16_t)ca + (uint16_t)cb + 1U;
                    if (raw_nc < shell_lo || raw_nc > s_hi) continue;
                    uint8_t nc = (uint8_t)raw_nc;
                    u128 p = (u128)a * (u128)b;
                    if (p <= (u128)vl) bd_add(d, (uint64_t)p, ia, ib, OP_MUL, nc, 1);
                    u128 s = (u128)a + (u128)b;
                    if (s <= (u128)vl) bd_add(d, (uint64_t)s, ia, ib, OP_ADD, nc, 1);
                    if (a != b) {
                        uint64_t hi = a > b ? a : b, lo = a > b ? b : a;
                        uint32_t phi = a > b ? ia : ib, plo = a > b ? ib : ia;
                        bd_add(d, hi - lo, phi, plo, OP_SUB, nc, 1);
                    }
                }
            }
            shell_lo = s_hi + 1U;
        }
        free(reps);
    }

    /* Layer 3a: extend clean <= l2_max frontier against base constants */
    uint32_t cur_n = d->n;
    if (d->n < cap && cur_n > base_end) {
        int l3a_bl = (cap >= 16000000U) ? 54 : ((cap >= 8000000U) ? 50 : 48);
        uint32_t j_lim_cap = (cap >= 16000000U) ? 1400U : 650U;
        uint32_t j_lim = base_end < j_lim_cap ? base_end : j_lim_cap;
        uint32_t max_i_span = (cap >= 16000000U) ? 450000U : ((cap >= 8000000U) ? 220000U : 150000U);
        if (cap >= 36000000U) { l3a_bl = 56; j_lim_cap = 1600U; j_lim = base_end < j_lim_cap ? base_end : j_lim_cap; max_i_span = 680000U; }
        uint32_t i_step = (cur_n - base_end) > max_i_span ? ((cur_n - base_end) / max_i_span) : 1U;
        for (uint32_t i = base_end; i < cur_n && d->n < cap; i += i_step) {
            uint64_t a = d->vals[i];
            if (bl64(a) > l3a_bl) continue;
            uint8_t ca = meta_cost(d->meta[i]);
            if ((uint16_t)ca >= l2_max) continue;
            for (uint32_t j = 0; j < j_lim && d->n < cap; j++) {
                uint64_t b = d->vals[j];
                uint8_t cb = meta_cost(d->meta[j]);
                uint16_t raw_nc = (uint16_t)ca + (uint16_t)cb + 1U;
                if (raw_nc > l2_max) continue;
                uint8_t nc = (uint8_t)raw_nc;
                u128 p = (u128)a * (u128)b;
                if (p <= (u128)vl) bd_add(d, (uint64_t)p, i, j, OP_MUL, nc, 1);
                u128 s = (u128)a + (u128)b;
                if (s <= (u128)vl) bd_add(d, (uint64_t)s, i, j, OP_ADD, nc, 1);
                if (a != b) {
                    uint64_t hi = a > b ? a : b, lo = a > b ? b : a;
                    uint32_t phi = a > b ? i : j, plo = a > b ? j : i;
                    bd_add(d, hi - lo, phi, plo, OP_SUB, nc, 1);
                }
            }
        }
    }

    /* Layer 3b: restore full (l2_max < raw_nc <= 24) hash-table lookups up to 45b */
    if (d->n < cap && cur_n > base_end) {
        uint32_t j_lim = base_end < 600U ? base_end : 600U;
        uint32_t i_step = (cur_n - base_end) > 150000U ? ((cur_n - base_end) / 150000U) : 1U;
        for (uint32_t i = base_end; i < cur_n && d->n < cap; i += i_step) {
            uint64_t a = d->vals[i];
            if (bl64(a) > 45) continue;
            uint8_t ca = meta_cost(d->meta[i]);
            for (uint32_t j = 0; j < j_lim && d->n < cap; j++) {
                uint64_t b = d->vals[j];
                uint8_t cb = meta_cost(d->meta[j]);
                uint16_t raw_nc = (uint16_t)ca + (uint16_t)cb + 1U;
                if (raw_nc <= l2_max || raw_nc > 24U) continue;
                uint8_t nc = (uint8_t)raw_nc;
                u128 p = (u128)a * (u128)b;
                if (p <= (u128)vl) bd_add(d, (uint64_t)p, i, j, OP_MUL, nc, 1);
                u128 s = (u128)a + (u128)b;
                if (s <= (u128)vl) bd_add(d, (uint64_t)s, i, j, OP_ADD, nc, 1);
                if (a != b) {
                    uint64_t hi = a > b ? a : b, lo = a > b ? b : a;
                    uint32_t phi = a > b ? i : j, plo = a > b ? j : i;
                    bd_add(d, hi - lo, phi, plo, OP_SUB, nc, 1);
                }
            }
        }
    }

    /* Build cost-clean stratified sorted scan slice up to scan_cap via LSD Radix Sort */
    uint32_t ns_tot = d->n < scan_cap ? d->n : scan_cap;
    SortPair *sp = (SortPair *)malloc(sizeof(SortPair) * ns_tot);
    d->scan_vals  = (uint64_t *)malloc(sizeof(uint64_t) * ns_tot);
    d->scan_costs = (uint8_t *)malloc(sizeof(uint8_t) * ns_tot);
    if (sp && d->scan_vals && d->scan_costs) {
        uint32_t filled = 0;
        if (d->n <= scan_cap) {
            for (uint32_t i = 0; i < d->n; i++) {
                sp[filled].v = d->vals[i];
                sp[filled].c = meta_cost(d->meta[i]);
                filled++;
            }
        } else {
            uint8_t *used = (uint8_t *)calloc((size_t)((d->n + 7U) >> 3), 1);
            if (used) {
                /* Tier 1: ALL low-cost (cost <= 7) nodes across all bit-lengths */
                for (uint32_t i = 0; i < d->n && filled < ns_tot; i++) {
                    uint8_t cc = meta_cost(d->meta[i]);
                    if (cc <= 7) {
                        sp[filled].v = d->vals[i];
                        sp[filled].c = cc;
                        filled++;
                        used[i >> 3] |= (uint8_t)(1U << (i & 7U));
                    }
                }
                /* Tier 2: Balanced medium-cost (cost <= 10, <= 40b) up to 68% */
                uint32_t p2_cap = (ns_tot * 68U) / 100U;
                if (filled < p2_cap) {
                    for (uint32_t i = 0; i < d->n && filled < p2_cap; i++) {
                        if (used[i >> 3] & (1U << (i & 7U))) continue;
                        uint8_t cc = meta_cost(d->meta[i]);
                        if (cc <= 10 && bl64(d->vals[i]) <= 40) {
                            sp[filled].v = d->vals[i];
                            sp[filled].c = cc;
                            filled++;
                            used[i >> 3] |= (uint8_t)(1U << (i & 7U));
                        }
                    }
                }
                /* Tier 3: Bounded balanced cost <= 13 (<= 42b) up to 82% */
                uint32_t p3_cap = (ns_tot * 82U) / 100U;
                if (filled < p3_cap) {
                    for (uint32_t i = 0; i < d->n && filled < p3_cap; i++) {
                        if (used[i >> 3] & (1U << (i & 7U))) continue;
                        uint8_t cc = meta_cost(d->meta[i]);
                        if (cc <= 13 && bl64(d->vals[i]) <= 42) {
                            sp[filled].v = d->vals[i];
                            sp[filled].c = cc;
                            filled++;
                            used[i >> 3] |= (uint8_t)(1U << (i & 7U));
                        }
                    }
                }
                /* Tier 3b: Quality high-bit quota (43..62b, cost <= 13) up to 94% */
                uint32_t p3b_cap = (ns_tot * 94U) / 100U;
                if (filled < p3b_cap && bl64(vl) >= 43) {
                    uint32_t rem3b = p3b_cap - filled;
                    uint32_t elig3b = 0U;
                    for (uint32_t i = 0; i < d->n; i++) {
                        if ((used[i >> 3] & (1U << (i & 7U))) == 0U && meta_cost(d->meta[i]) <= 13U && bl64(d->vals[i]) >= 43) elig3b++;
                    }
                    uint32_t step3b = (elig3b > rem3b) ? (elig3b / rem3b) : 1U;
                    if (step3b < 1U) step3b = 1U;
                    uint32_t seen3b = 0U;
                    for (uint32_t i = 0; i < d->n && filled < p3b_cap; i++) {
                        if ((used[i >> 3] & (1U << (i & 7U))) || meta_cost(d->meta[i]) > 13U || bl64(d->vals[i]) < 43) continue;
                        if ((seen3b % step3b) == 0U) {
                            sp[filled].v = d->vals[i];
                            sp[filled].c = meta_cost(d->meta[i]);
                            filled++;
                            used[i >> 3] |= (uint8_t)(1U << (i & 7U));
                        }
                        seen3b++;
                    }
                }
                /* Tier 4a: Collect all remaining <= l2_max nodes cleanly (stride only if > rem) */
                if (filled < ns_tot) {
                    uint32_t rem = ns_tot - filled;
                    uint32_t elig = 0U;
                    for (uint32_t idx = 0U; idx < d->n; idx++) {
                        if ((used[idx >> 3] & (1U << (idx & 7U))) == 0U && meta_cost(d->meta[idx]) <= l2_max) elig++;
                    }
                    uint32_t step4 = (elig > rem) ? (elig / rem) : 1U;
                    if (step4 < 1U) step4 = 1U;
                    uint32_t seen4 = 0U;
                    for (uint32_t idx = 0U; idx < d->n && filled < ns_tot; idx++) {
                        if ((used[idx >> 3] & (1U << (idx & 7U))) || meta_cost(d->meta[idx]) > l2_max) continue;
                        if ((seen4 % step4) == 0U) {
                            sp[filled].v = d->vals[idx];
                            sp[filled].c = meta_cost(d->meta[idx]);
                            filled++;
                            used[idx >> 3] |= (uint8_t)(1U << (idx & 7U));
                        }
                        seen4++;
                    }
                }
                /* Tier 4b: If still underfilled, top up from remaining cost <= 20 nodes without waste */
                if (filled < ns_tot) {
                    uint32_t rem = ns_tot - filled;
                    uint32_t elig2 = 0U;
                    for (uint32_t idx = 0U; idx < d->n; idx++) {
                        if ((used[idx >> 3] & (1U << (idx & 7U))) == 0U && meta_cost(d->meta[idx]) <= 20U) elig2++;
                    }
                    uint32_t step4b = (elig2 > rem) ? (elig2 / rem) : 1U;
                    if (step4b < 1U) step4b = 1U;
                    uint32_t seen4b = 0U;
                    for (uint32_t idx = 0; idx < d->n && filled < ns_tot; idx++) {
                        if ((used[idx >> 3] & (1U << (idx & 7U))) || meta_cost(d->meta[idx]) > 20U) continue;
                        if ((seen4b % step4b) == 0U) {
                            sp[filled].v = d->vals[idx];
                            sp[filled].c = meta_cost(d->meta[idx]);
                            filled++;
                            used[idx >> 3] |= (uint8_t)(1U << (idx & 7U));
                        }
                        seen4b++;
                    }
                }
                free(used);
            } else {
                for (uint64_t s = 0; s < ns_tot && filled < ns_tot; s++) {
                    uint32_t idx = (uint32_t)((s * d->n) / ns_tot);
                    sp[filled].v = d->vals[idx];
                    sp[filled].c = meta_cost(d->meta[idx]);
                    filled++;
                }
            }
        }
        radix_sort_sp(sp, filled);
        for (uint32_t i = 0; i < filled; i++) {
            d->scan_vals[i]  = sp[i].v;
            d->scan_costs[i] = sp[i].c;
        }
        d->n_scan = filled;
        d->scan_lut = build_radix64_lut(d->scan_vals, filled);
        d->alloc_bytes += (uint64_t)(sizeof(uint64_t) + sizeof(uint8_t)) * ns_tot
                        + (d->scan_lut ? 65537ULL * sizeof(uint32_t) : 0ULL);
    }
    free(sp);
    bd_finalize_accel(d, 1);
    return d;
}

typedef struct { uint64_t d1, d2, prod, gap; int32_t metric; uint8_t sgn; } Hit;

/*
 * Fast Bounded + Strided O(N/stride) Two-Pointer Scan:
 * When `stride > 1` and L2/L3-resident `tier8_vals` exists, sweeps exact cost<=8
 * values without skipping; preserves top small-gap hits alongside cost-ranked hits.
 */
EXPORT int fe_two_pointer_s(
    void *p_local, void *p_univ, uint64_t tgt, int K, int stride,
    uint64_t *od1, uint64_t *od2, uint64_t *oprod, uint64_t *ogap, int *osgn
) {
    const BigDict *d = (const BigDict *)p_local;
    const BigDict *u = (const BigDict *)p_univ;
    if (!d || !d->scan_vals || d->n_scan == 0 || K <= 0) return 0;
    int use_t8 = (stride > 1 && d->tier8_vals && d->n_tier8 >= 512U) ? 1 : 0;
    const uint64_t *arr = use_t8 ? d->tier8_vals : d->scan_vals;
    const uint8_t  *cst = use_t8 ? d->tier8_costs : d->scan_costs;
    int N = use_t8 ? (int)d->n_tier8 : (int)d->n_scan;
    int eff_stride;
    if (use_t8) {
        int t8s = (d->n_tier8 > 65536U) ? (int)(d->n_tier8 / 32768U) : 1;
        if (t8s < 1) t8s = 1;
        eff_stride = (t8s < stride) ? t8s : stride;
    } else {
        eff_stride = (stride < 1) ? 1 : stride;
    }
    if (K > 64) K = 64;

    Hit hits_gap[32]; int ng = 0, wg = 0;
    Hit hits_sc[32];  int ns = 0, ws = 0;
    int Kg = K / 2; if (Kg < 1) Kg = 1; if (Kg > 32) Kg = 32;
    int Ks = K - Kg; if (Ks > 32) Ks = 32;

    u128 t128 = (u128)tgt;
    u128 vl128 = (u128)d->vl;

    uint64_t a0 = arr[0] > 0ULL ? arr[0] : 1ULL;
    u128 max_b128 = ((t128 * 2ULL) / (u128)a0) + 4096ULL;
    int lo = 0;
    if (!use_t8 && d->scan_lut && max_b128 < (u128)UINT64_MAX) {
        uint64_t key_b = (uint64_t)max_b128 + 1ULL;
        lo = (int)vals_lower_bound(arr, (uint32_t)N, d->scan_lut, key_b);
    } else {
        int hi = N;
        while (lo < hi) {
            int mid = lo + ((hi - lo) >> 1);
            if ((u128)arr[mid] <= max_b128) lo = mid + 1;
            else hi = mid;
        }
    }
    int i = 0, j = (lo > 0) ? (lo - 1) : 0;
    if (!use_t8 && eff_stride == 1 && (j - i) > 950000) {
        eff_stride = ((j - i) / 900000) + 1;
    }

    while (i <= j) {
        uint64_t a = arr[i], b = arr[j];
        u128 prod = (u128)a * (u128)b;
        if (prod <= vl128) {
            uint64_t g = (prod <= t128) ? (uint64_t)(t128 - prod) : (uint64_t)(prod - t128);
            uint8_t sg = (prod <= t128) ? 1 : 0;
            int pair_c = (int)cst[i] + (int)cst[j];
            if (ng < Kg) {
                hits_gap[ng++] = (Hit){a, b, (uint64_t)prod, g, pair_c, sg};
                if (hits_gap[ng - 1].gap > hits_gap[wg].gap ||
                    (hits_gap[ng - 1].gap == hits_gap[wg].gap && hits_gap[ng - 1].metric > hits_gap[wg].metric)) {
                    wg = ng - 1;
                }
            } else if (g < hits_gap[wg].gap || (g == hits_gap[wg].gap && pair_c < hits_gap[wg].metric)) {
                hits_gap[wg] = (Hit){a, b, (uint64_t)prod, g, pair_c, sg};
                wg = 0;
                for (int h = 1; h < ng; h++) {
                    if (hits_gap[h].gap > hits_gap[wg].gap ||
                        (hits_gap[h].gap == hits_gap[wg].gap && hits_gap[h].metric > hits_gap[wg].metric)) wg = h;
                }
            }
            if (Ks > 0) {
                int g_est = 0;
                if (g > 0) {
                    if (bd_may_have_fast(d, g)) g_est = 4;
                    else if (u && g < (1ULL << 46) && bd_may_have_fast(u, g)) g_est = 5;
                    else g_est = bl64(g) / 3 + 2;
                }
                int m2 = pair_c + g_est;
                if (ns < Ks) {
                    hits_sc[ns++] = (Hit){a, b, (uint64_t)prod, g, m2, sg};
                    if (hits_sc[ns - 1].metric > hits_sc[ws].metric) ws = ns - 1;
                } else if (m2 < hits_sc[ws].metric) {
                    hits_sc[ws] = (Hit){a, b, (uint64_t)prod, g, m2, sg};
                    ws = 0;
                    for (int h = 1; h < ns; h++) if (hits_sc[h].metric > hits_sc[ws].metric) ws = h;
                }
            }
        }
        if (prod < t128) i += eff_stride;
        else if (prod > t128) j -= eff_stride;
        else break;
    }

    for (int a_i = 1; a_i < ng; a_i++) {
        Hit kv = hits_gap[a_i];
        int b_i = a_i - 1;
        while (b_i >= 0 && (hits_gap[b_i].gap > kv.gap ||
               (hits_gap[b_i].gap == kv.gap && hits_gap[b_i].metric > kv.metric))) {
            hits_gap[b_i + 1] = hits_gap[b_i];
            b_i--;
        }
        hits_gap[b_i + 1] = kv;
    }
    for (int a_i = 1; a_i < ns; a_i++) {
        Hit kv = hits_sc[a_i];
        int b_i = a_i - 1;
        while (b_i >= 0 && (hits_sc[b_i].metric > kv.metric ||
               (hits_sc[b_i].metric == kv.metric && hits_sc[b_i].gap > kv.gap))) {
            hits_sc[b_i + 1] = hits_sc[b_i];
            b_i--;
        }
        hits_sc[b_i + 1] = kv;
    }

    int out = 0;
    for (int h = 0; h < ng; h++) {
        od1[out] = hits_gap[h].d1; od2[out] = hits_gap[h].d2;
        oprod[out] = hits_gap[h].prod; ogap[out] = hits_gap[h].gap; osgn[out] = hits_gap[h].sgn;
        out++;
    }
    for (int h = 0; h < ns; h++) {
        od1[out] = hits_sc[h].d1; od2[out] = hits_sc[h].d2;
        oprod[out] = hits_sc[h].prod; ogap[out] = hits_sc[h].gap; osgn[out] = hits_sc[h].sgn;
        out++;
    }
    return out;
}

EXPORT int fe_two_pointer(
    void *p_local, void *p_univ, uint64_t tgt, int K,
    uint64_t *od1, uint64_t *od2, uint64_t *oprod, uint64_t *ogap, int *osgn
) {
    return fe_two_pointer_s(p_local, p_univ, tgt, K, 1, od1, od2, oprod, ogap, osgn);
}

/*
 * Single-pass batched multi-target two-pointer sweep over L2/L3 tier8_vals:
 * Loads `arr[i]` once in register while advancing up to 64 target pointers `j_ptrs`.
 */
EXPORT int fe_batch_sweep(
    void *p_local, void *p_univ, const uint64_t *tgts, int n_tgts, int K_per,
    uint64_t *od1, uint64_t *od2, uint64_t *oprod, uint64_t *ogap, int *osgn, int *ohit_cnt
) {
    const BigDict *d = (const BigDict *)p_local;
    const BigDict *u = (const BigDict *)p_univ;
    if (!d || !tgts || n_tgts <= 0 || K_per <= 0) return 0;
    int use_t8 = (d->tier8_vals && d->n_tier8 >= 512U) ? 1 : 0;
    const uint64_t *arr = use_t8 ? d->tier8_vals : d->scan_vals;
    const uint8_t  *cst = use_t8 ? d->tier8_costs : d->scan_costs;
    int N = use_t8 ? (int)d->n_tier8 : (int)d->n_scan;
    if (!arr || N <= 0) return 0;

    int nt = (n_tgts > 64) ? 64 : n_tgts;
    int K = (K_per > 32) ? 32 : K_per;
    int Kg = K / 2; if (Kg < 1) Kg = 1; if (Kg > 16) Kg = 16;
    int Ks = K - Kg; if (Ks > 16) Ks = 16;

    Hit *hits_gap = (Hit *)calloc((size_t)nt * 16U, sizeof(Hit));
    Hit *hits_sc  = (Hit *)calloc((size_t)nt * 16U, sizeof(Hit));
    if (!hits_gap || !hits_sc) {
        free(hits_gap); free(hits_sc);
        return 0;
    }

    int j_ptrs[64], ng[64], wg[64], ns[64], ws[64];
    u128 t128[64];
    memset(ng, 0, sizeof(ng));
    memset(wg, 0, sizeof(wg));
    memset(ns, 0, sizeof(ns));
    memset(ws, 0, sizeof(ws));

    uint64_t a0 = arr[0] > 0ULL ? arr[0] : 1ULL;
    u128 vl128 = (u128)d->vl;
    int max_j = 0;

    for (int ti = 0; ti < nt; ti++) {
        t128[ti] = (u128)tgts[ti];
        u128 max_b128 = ((t128[ti] * 2ULL) / (u128)a0) + 4096ULL;
        int lo = 0;
        if (!use_t8 && d->scan_lut && max_b128 < (u128)UINT64_MAX) {
            uint64_t key_b = (uint64_t)max_b128 + 1ULL;
            lo = (int)vals_lower_bound(arr, (uint32_t)N, d->scan_lut, key_b);
        } else {
            int hi = N;
            while (lo < hi) {
                int mid = lo + ((hi - lo) >> 1);
                if ((u128)arr[mid] <= max_b128) lo = mid + 1;
                else hi = mid;
            }
        }
        j_ptrs[ti] = (lo > 0) ? (lo - 1) : 0;
        if (j_ptrs[ti] > max_j) max_j = j_ptrs[ti];
    }

    #define BS_RECORD(TI, A, B, PROD, PCOST) do { \
        uint64_t _g = ((PROD) <= t128[(TI)]) ? (uint64_t)(t128[(TI)] - (PROD)) : (uint64_t)((PROD) - t128[(TI)]); \
        uint8_t _sg = ((PROD) <= t128[(TI)]) ? 1 : 0; \
        Hit *hg = &hits_gap[(TI) * 16]; \
        if (ng[(TI)] < Kg) { \
            hg[ng[(TI)]++] = (Hit){(A), (B), (uint64_t)(PROD), _g, (PCOST), _sg}; \
            if (hg[ng[(TI)] - 1].gap > hg[wg[(TI)]].gap || \
                (hg[ng[(TI)] - 1].gap == hg[wg[(TI)]].gap && hg[ng[(TI)] - 1].metric > hg[wg[(TI)]].metric)) { \
                wg[(TI)] = ng[(TI)] - 1; \
            } \
        } else if (_g < hg[wg[(TI)]].gap || (_g == hg[wg[(TI)]].gap && (PCOST) < hg[wg[(TI)]].metric)) { \
            hg[wg[(TI)]] = (Hit){(A), (B), (uint64_t)(PROD), _g, (PCOST), _sg}; \
            int _nw = 0; \
            for (int _h = 1; _h < ng[(TI)]; _h++) { \
                if (hg[_h].gap > hg[_nw].gap || (hg[_h].gap == hg[_nw].gap && hg[_h].metric > hg[_nw].metric)) _nw = _h; \
            } \
            wg[(TI)] = _nw; \
        } \
        if (Ks > 0) { \
            int _ge = 0; \
            if (_g > 0ULL) { \
                if (bd_may_have_fast(d, _g)) _ge = 4; \
                else if (u && _g < (1ULL << 46) && bd_may_have_fast(u, _g)) _ge = 5; \
                else _ge = bl64(_g) / 3 + 2; \
            } \
            int _m2 = (PCOST) + _ge; \
            Hit *hs = &hits_sc[(TI) * 16]; \
            if (ns[(TI)] < Ks) { \
                hs[ns[(TI)]++] = (Hit){(A), (B), (uint64_t)(PROD), _g, _m2, _sg}; \
                if (hs[ns[(TI)] - 1].metric > hs[ws[(TI)]].metric) ws[(TI)] = ns[(TI)] - 1; \
            } else if (_m2 < hs[ws[(TI)]].metric) { \
                hs[ws[(TI)]] = (Hit){(A), (B), (uint64_t)(PROD), _g, _m2, _sg}; \
                int _nw = 0; \
                for (int _h = 1; _h < ns[(TI)]; _h++) if (hs[_h].metric > hs[_nw].metric) _nw = _h; \
                ws[(TI)] = _nw; \
            } \
        } \
    } while (0)

    for (int i = 0; i < N && i <= max_j; i++) {
        uint64_t a = arr[i];
        u128 a128 = (u128)a;
        int ca = (int)cst[i];
        int cur_max_j = -1;
        for (int ti = 0; ti < nt; ti++) {
            int j = j_ptrs[ti];
            if (i > j) continue;
            u128 tgt_v = t128[ti];
            while (j >= i) {
                uint64_t b = arr[j];
                u128 prod = a128 * (u128)b;
                if (prod <= vl128) {
                    BS_RECORD(ti, a, b, prod, ca + (int)cst[j]);
                }
                if (prod > tgt_v) {
                    j--;
                } else {
                    break;
                }
            }
            j_ptrs[ti] = j;
            if (j > cur_max_j) cur_max_j = j;
        }
        max_j = cur_max_j;
    }
    #undef BS_RECORD

    for (int ti = 0; ti < nt; ti++) {
        Hit *hg = &hits_gap[ti * 16];
        Hit *hs = &hits_sc[ti * 16];
        for (int a_i = 1; a_i < ng[ti]; a_i++) {
            Hit kv = hg[a_i]; int b_i = a_i - 1;
            while (b_i >= 0 && (hg[b_i].gap > kv.gap || (hg[b_i].gap == kv.gap && hg[b_i].metric > kv.metric))) {
                hg[b_i + 1] = hg[b_i]; b_i--;
            }
            hg[b_i + 1] = kv;
        }
        for (int a_i = 1; a_i < ns[ti]; a_i++) {
            Hit kv = hs[a_i]; int b_i = a_i - 1;
            while (b_i >= 0 && (hs[b_i].metric > kv.metric || (hs[b_i].metric == kv.metric && hs[b_i].gap > kv.gap))) {
                hs[b_i + 1] = hs[b_i]; b_i--;
            }
            hs[b_i + 1] = kv;
        }
        int base = ti * K;
        int out = 0;
        for (int h = 0; h < ng[ti] && out < K; h++) {
            od1[base + out] = hg[h].d1; od2[base + out] = hg[h].d2;
            oprod[base + out] = hg[h].prod; ogap[base + out] = hg[h].gap; osgn[base + out] = hg[h].sgn;
            out++;
        }
        for (int h = 0; h < ns[ti] && out < K; h++) {
            od1[base + out] = hs[h].d1; od2[base + out] = hs[h].d2;
            oprod[base + out] = hs[h].prod; ogap[base + out] = hs[h].gap; osgn[base + out] = hs[h].sgn;
            out++;
        }
        ohit_cnt[ti] = out;
    }

    free(hits_gap);
    free(hits_sc);
    return nt;
}

typedef struct { uint64_t a, qq, prod, gap; int32_t sc; uint8_t sgn; } AncHit;

static inline int anc_gap_cost(const BigDict *d, const BigDict *u, uint64_t g) {
    if (g == 0ULL) return 0;
    if (g < (1ULL << 40) && bd_may_have_fast(d, g)) {
        int32_t id = bd_find(d, g);
        if (id >= 0) return (int)meta_cost(d->meta[id]) + 1;
    }
    if (u && g < (1ULL << 46) && bd_may_have_fast(u, g)) {
        int32_t iu = bd_find(u, g);
        if (iu >= 0) return (int)meta_cost(u->meta[iu]) + 3;
    }
    return bl64(g) / 3 + 4;
}

static inline void anc_push(
    AncHit *arr, int *n, int *w, int K, uint64_t a, uint64_t qq, uint64_t prod, uint64_t gap, int32_t sc, uint8_t sgn
) {
    if (*n < K) {
        arr[*n] = (AncHit){a, qq, prod, gap, sc, sgn};
        if (arr[*n].sc > arr[*w].sc) *w = *n;
        (*n)++;
    } else if (sc < arr[*w].sc) {
        arr[*w] = (AncHit){a, qq, prod, gap, sc, sgn};
        *w = 0;
        for (int h = 1; h < *n; h++) if (arr[h].sc > arr[*w].sc) *w = h;
    }
}

/*
 * Fast C99 Active-Anchor Binary Search over ALL live DAG nodes (not truncated!),
 * scoring proposals cleanly by true dict + gap bitset cost instead of raw magnitude.
 */
EXPORT int fe_anchor_scan(
    void *p_local, void *p_univ, uint64_t tgt, uint64_t vl,
    const uint64_t *act_vals, int n_act, int K,
    uint64_t *oa, uint64_t *oq, uint64_t *oprod, uint64_t *ogap, int *osgn, int *osc
) {
    const BigDict *d = (const BigDict *)p_local;
    const BigDict *u = (const BigDict *)p_univ;
    if (!d || K <= 0) return 0;
    if (K > 32) K = 32;
    AncHit hits[32];
    int nh = 0, wh = 0;
    uint32_t nD = d->n_scan;

    for (int i = 0; i < n_act; i++) {
        uint64_t a = act_vals[i];
        if (a <= 1ULL || a >= tgt || (a & (a - 1ULL)) == 0ULL) continue;
        uint64_t q_int = tgt / a;

        for (int pass = 0; pass < 2; pass++) {
            uint64_t qq = q_int + (uint64_t)pass;
            if (qq < 1ULL || (u128)a * (u128)qq > (u128)vl) continue;
            int cq = -1;
            if (qq == 1ULL) cq = 0;
            else if (qq <= 256ULL) cq = bl64(qq) / 2 + 2;
            else {
                int32_t id = bd_find(d, qq);
                if (id >= 0) cq = (int)meta_cost(d->meta[id]) + 1;
                else if (u) {
                    int32_t iu = bd_find(u, qq);
                    if (iu >= 0) cq = (int)meta_cost(u->meta[iu]) + 3;
                }
            }
            if (cq >= 0) {
                uint64_t prod = a * qq;
                uint64_t gap = (tgt >= prod) ? (tgt - prod) : (prod - tgt);
                uint8_t sgn = (tgt >= prod) ? 1 : 0;
                int32_t sc = cq + anc_gap_cost(d, u, gap) + (gap ? 1 : 0);
                anc_push(hits, &nh, &wh, K, a, qq, prod, gap, sc, sgn);
            }
        }

        if (nD > 0U) {
            uint32_t lo = 0U, hi = nD;
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                if (d->scan_vals[mid] < q_int) lo = mid + 1U;
                else hi = mid;
            }
            for (int off = -1; off <= 1; off++) {
                int64_t p = (int64_t)lo + off;
                if (p >= 0 && p < (int64_t)nD) {
                    uint64_t qq = d->scan_vals[p];
                    if (qq == 0ULL || (u128)a * (u128)qq > (u128)vl) continue;
                    uint64_t prod = a * qq;
                    uint64_t gap = (tgt >= prod) ? (tgt - prod) : (prod - tgt);
                    uint8_t sgn = (tgt >= prod) ? 1 : 0;
                    int32_t sc = (int32_t)d->scan_costs[p] + 1 + anc_gap_cost(d, u, gap) + (gap ? 1 : 0);
                    anc_push(hits, &nh, &wh, K, a, qq, prod, gap, sc, sgn);
                }
            }
        }
    }

    for (int i = 0; i < nh; i++) {
        oa[i] = hits[i].a; oq[i] = hits[i].qq; oprod[i] = hits[i].prod;
        ogap[i] = hits[i].gap; osgn[i] = (int)hits[i].sgn; osc[i] = (int)hits[i].sc;
    }
    return nh;
}

typedef struct { uint64_t a, q, r; int32_t sc; uint8_t sgn; } MitmHit;

static inline void mitm_push(
    MitmHit *arr, int *n, int *w, int K, uint64_t a, uint64_t q, uint64_t r, int32_t sc, uint8_t sgn
) {
    if (*n < K) {
        arr[*n] = (MitmHit){a, q, r, sc, sgn};
        if (arr[*n].sc > arr[*w].sc) *w = *n;
        (*n)++;
    } else if (sc < arr[*w].sc) {
        arr[*w] = (MitmHit){a, q, r, sc, sgn};
        *w = 0;
        for (int h = 1; h < *n; h++) if (arr[h].sc > arr[*w].sc) *w = h;
    }
}

static inline int lookup_cost_both(const BigDict *d, const BigDict *u, uint64_t x) {
    int32_t id = bd_find(d, x);
    if (id >= 0) return (int)meta_cost(d->meta[id]);
    if (u && x < (1ULL << 46)) {
        int32_t iu = bd_find(u, x);
        if (iu >= 0) return (int)meta_cost(u->meta[iu]) + 2;
    }
    return -1;
}

/*
 * Bidirectional C99 MITM probe `T = a * q +- r`:
 * Scans active DAG nodes + D_local insertion buffer + D_local balanced `scan_vals` + `U`.
 */
EXPORT int fe_mitm_probe(
    void *p_local, void *p_univ, uint64_t tgt, uint64_t vl,
    const uint64_t *act_vals, int n_act, uint32_t max_div_scan, int K,
    uint64_t *oa, uint64_t *oq, uint64_t *or_, int *osgn, int *osc
) {
    const BigDict *d = (const BigDict *)p_local;
    const BigDict *u = (const BigDict *)p_univ;
    if (!d || K <= 0 || tgt == 0ULL) return 0;
    if (K > 48) K = 48;
    MitmHit hits[48];
    int nh = 0, wh = 0;

    #define TRY_DIVISOR(A_VAL, CA_VAL) do { \
        uint64_t a_v = (A_VAL); \
        if (a_v > 1ULL && a_v <= tgt) { \
            int ca_v = (CA_VAL); \
            uint64_t q = tgt / a_v; \
            uint64_t r = tgt % a_v; \
            int cq = lookup_cost_both(d, u, q); \
            if (cq >= 0) { \
                if (r == 0ULL) { \
                    mitm_push(hits, &nh, &wh, K, a_v, q, 0ULL, ca_v + cq + 1, 1); \
                } else { \
                    int cr = lookup_cost_both(d, u, r); \
                    if (cr >= 0) { \
                        mitm_push(hits, &nh, &wh, K, a_v, q, r, ca_v + cq + cr + 2, 1); \
                    } else if (r < (1ULL << 28)) { \
                        mitm_push(hits, &nh, &wh, K, a_v, q, r, ca_v + cq + (bl64(r) / 3) + 6, 1); \
                    } \
                } \
            } \
            if (r > 0ULL && (u128)a_v * (u128)(q + 1ULL) <= (u128)vl) { \
                uint64_t r2 = a_v - r; \
                int cq1 = lookup_cost_both(d, u, q + 1ULL); \
                if (cq1 >= 0) { \
                    int cr2 = lookup_cost_both(d, u, r2); \
                    if (cr2 >= 0) { \
                        mitm_push(hits, &nh, &wh, K, a_v, q + 1ULL, r2, ca_v + cq1 + cr2 + 2, 0); \
                    } else if (r2 < (1ULL << 28)) { \
                        mitm_push(hits, &nh, &wh, K, a_v, q + 1ULL, r2, ca_v + cq1 + (bl64(r2) / 3) + 6, 0); \
                    } \
                } \
            } \
        } \
    } while (0)

    for (int i = 0; i < n_act; i++) {
        if (act_vals[i] > tgt) break;
        TRY_DIVISOR(act_vals[i], 0);
    }

    uint32_t raw_cap = (d->n <= 2000000U) ? max_div_scan : 32768U;
    uint32_t d_lim = d->n < raw_cap ? d->n : raw_cap;
    for (uint32_t i = 0; i < d_lim; i++) {
        TRY_DIVISOR(d->vals[i], (int)meta_cost(d->meta[i]));
    }

    if (d->n > 2000000U && d->scan_vals && d->n_scan > 0U && max_div_scan > 0U) {
        uint32_t scan_budget = (max_div_scan > 32768U) ? (max_div_scan - 16384U) : max_div_scan;
        uint64_t lo_v = 1ULL << 10;
        uint64_t hi_v = tgt < (1ULL << 36) ? tgt : (1ULL << 36);
        uint32_t s_lo = vals_lower_bound(d->scan_vals, d->n_scan, d->scan_lut, lo_v);
        uint32_t e_lo = (hi_v < UINT64_MAX)
            ? vals_lower_bound(d->scan_vals, d->n_scan, d->scan_lut, hi_v + 1ULL)
            : d->n_scan;
        if (e_lo > s_lo) {
            uint32_t span = e_lo - s_lo;
            uint32_t step = span > scan_budget ? (span / scan_budget) : 1U;
            if (step < 1U) step = 1U;
            for (uint32_t i = s_lo; i < e_lo; i += step) {
                if (d->scan_vals[i] > tgt) break;
                if (d->scan_costs[i] <= 12) {
                    TRY_DIVISOR(d->scan_vals[i], (int)d->scan_costs[i]);
                }
            }
        }
    }

    if (u && max_div_scan > 0U) {
        uint32_t u_budget = (max_div_scan * 2U) / 3U;
        if (u_budget < 16384U) u_budget = max_div_scan;
        if (u->scan_vals && u->n_scan > 0U) {
            uint32_t u_lim = u->n_scan < u_budget ? u->n_scan : u_budget;
            for (uint32_t i = 0; i < u_lim; i++) {
                if (u->scan_vals[i] > tgt) break;
                TRY_DIVISOR(u->scan_vals[i], (int)u->scan_costs[i] + 2);
            }
        } else {
            uint32_t u_lim = u->n < u_budget ? u->n : u_budget;
            for (uint32_t i = 1; i < u_lim; i++) {
                if (u->vals[i] > 1ULL) TRY_DIVISOR(u->vals[i], (int)meta_cost(u->meta[i]) + 2);
            }
        }
    }

    #undef TRY_DIVISOR

    for (int i = 0; i < nh; i++) {
        oa[i] = hits[i].a; oq[i] = hits[i].q; or_[i] = hits[i].r;
        osgn[i] = (int)hits[i].sgn; osc[i] = (int)hits[i].sc;
    }
    return nh;
}

/* Batch probe active_defs x (D_local U U) in C99 in a single call to eliminate Python ctypes overhead. */
EXPORT int fe_find_active_1ops(
    void *p_local, void *p_univ, uint64_t tgt, uint64_t vl,
    const uint64_t *act_vals, int n_act, int max_hits,
    uint8_t *oop, uint64_t *oa, uint64_t *ob
) {
    const BigDict *d = (const BigDict *)p_local;
    const BigDict *u = (const BigDict *)p_univ;
    if (!d || max_hits <= 0 || tgt == 0ULL || tgt > vl) return 0;
    int nh = 0;
    for (int i = 0; i < n_act && nh < max_hits; i++) {
        uint64_t a = act_vals[i];
        if (a == 0ULL || a > vl) continue;
        if (a < tgt) {
            uint64_t b = tgt - a;
            if (bd_find(d, b) >= 0 || (u && bd_find(u, b) >= 0)) {
                oop[nh] = 1; oa[nh] = a; ob[nh] = b; nh++;
                if (nh >= max_hits) break;
            }
            if (a > 1ULL && tgt % a == 0ULL) {
                uint64_t q = tgt / a;
                if (bd_find(d, q) >= 0 || (u && bd_find(u, q) >= 0)) {
                    oop[nh] = 3; oa[nh] = a; ob[nh] = q; nh++;
                    if (nh >= max_hits) break;
                }
            }
        } else if (a > tgt) {
            uint64_t b = a - tgt;
            if (bd_find(d, b) >= 0 || (u && bd_find(u, b) >= 0)) {
                oop[nh] = 2; oa[nh] = a; ob[nh] = b; nh++;
                if (nh >= max_hits) break;
            }
            if (a % tgt == 0ULL) {
                uint64_t q = a / tgt;
                if (bd_find(d, q) >= 0 || (u && bd_find(u, q) >= 0)) {
                    oop[nh] = 4; oa[nh] = a; ob[nh] = q; nh++;
                    if (nh >= max_hits) break;
                }
            }
        }
        if (a > 1ULL && (u128)tgt * (u128)a <= (u128)vl) {
            uint64_t m = tgt * a;
            if (bd_find(d, m) >= 0 || (u && bd_find(u, m) >= 0)) {
                oop[nh] = 4; oa[nh] = m; ob[nh] = a; nh++;
            }
        }
    }
    return nh;
}

typedef struct {
    uint64_t v;
    uint64_t a;
    uint64_t b;
    uint8_t  op; /* 1='+', 2='-', 3='*' */
} ActPair;

typedef struct {
    ActPair *items;
    uint32_t n;
    uint64_t vl;
} ActPairSet;

static int cmp_ap(const void *x, const void *y) {
    const ActPair *px = (const ActPair *)x, *py = (const ActPair *)y;
    if (px->v != py->v) return (px->v < py->v) ? -1 : 1;
    if (px->op != py->op) return (px->op > py->op) ? -1 : 1;
    return (px->a < py->a) ? -1 : (px->a > py->a) ? 1 : 0;
}

static void radix_sort_ap(ActPair *a, uint32_t n) {
    if (n <= 1U) return;
    if (n <= 1024U) { qsort(a, n, sizeof(ActPair), cmp_ap); return; }
    ActPair *tmp = (ActPair *)malloc((size_t)n * sizeof(ActPair));
    if (!tmp) { qsort(a, n, sizeof(ActPair), cmp_ap); return; }
    ActPair *src = a, *dst = tmp;
    uint32_t cnt[256], off[256];
    for (int shift = 0; shift < 64; shift += 8) {
        memset(cnt, 0, sizeof(cnt));
        for (uint32_t i = 0; i < n; i++) cnt[(src[i].v >> shift) & 255U]++;
        uint32_t fb = (uint32_t)((src[0].v >> shift) & 255U);
        if (cnt[fb] == n) continue;
        uint32_t sum = 0U;
        for (int b = 0; b < 256; b++) { off[b] = sum; sum += cnt[b]; }
        for (uint32_t i = 0; i < n; i++) {
            uint32_t b = (uint32_t)((src[i].v >> shift) & 255U);
            dst[off[b]++] = src[i];
        }
        ActPair *sw = src; src = dst; dst = sw;
    }
    if (src != a) memcpy(a, src, (size_t)n * sizeof(ActPair));
    free(tmp);
}

static inline int act_bsearch_has(const uint64_t *arr, int n, uint64_t val) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = lo + ((hi - lo) >> 1);
        uint64_t mv = arr[mid];
        if (mv == val) return 1;
        if (mv < val) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0;
}

EXPORT void fe_act_pairs_free(void *p) {
    ActPairSet *ap = (ActPairSet *)p;
    if (!ap) return;
    free(ap->items);
    free(ap);
}

static int ap_cmp_u64(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a, vb = *(const uint64_t *)b;
    return (va < vb) ? -1 : (va > vb) ? 1 : 0;
}

EXPORT void* fe_act_pairs_create(const uint64_t *act_in, int na, uint64_t vl) {
    if (!act_in || na < 2 || vl < 2ULL) return NULL;
    if (na > 220) na = 220;
    uint64_t act[220];
    memcpy(act, act_in, (size_t)na * sizeof(uint64_t));
    qsort(act, (size_t)na, sizeof(uint64_t), ap_cmp_u64);
    int n_u = 0;
    for (int i = 0; i < na; i++) {
        if (act[i] > 0ULL && act[i] <= vl && (n_u == 0 || act[i] != act[n_u - 1])) {
            act[n_u++] = act[i];
        }
    }
    na = n_u;
    if (na < 2) return NULL;
    uint32_t cap = (uint32_t)na * (uint32_t)na * 2U + 64U;
    ActPair *raw = (ActPair *)malloc((size_t)cap * sizeof(ActPair));
    if (!raw) return NULL;
    uint32_t cnt = 0U;
    u128 vl128 = (u128)vl;

    for (int i = 0; i < na; i++) {
        uint64_t a = act[i];
        if (a == 0ULL || a > vl) continue;
        if (a <= vl - a && (cnt + 1U) < cap) {
            uint64_t s2 = a + a;
            if (s2 >= 2ULL) raw[cnt++] = (ActPair){s2, a, a, 1};
        }
        if (a > 1ULL && (u128)a * (u128)a <= vl128 && (cnt + 1U) < cap) {
            uint64_t m2 = a * a;
            raw[cnt++] = (ActPair){m2, a, a, 3};
        }
        for (int j = i + 1; j < na; j++) {
            uint64_t b = act[j];
            if (b <= a || b > vl) continue;
            if (a <= vl - b && (cnt + 1U) < cap) {
                uint64_t s = a + b;
                if (s >= 2ULL) raw[cnt++] = (ActPair){s, a, b, 1};
            }
            if ((b - a) >= 2ULL && (cnt + 1U) < cap) {
                raw[cnt++] = (ActPair){b - a, b, a, 2};
            }
            if (a > 1ULL && (u128)a * (u128)b <= vl128 && (cnt + 1U) < cap) {
                raw[cnt++] = (ActPair){a * b, a, b, 3};
            }
        }
    }

    if (cnt == 0U) { free(raw); return NULL; }
    radix_sort_ap(raw, cnt);

    uint32_t out = 0U;
    for (uint32_t i = 0U; i < cnt; i++) {
        uint64_t v = raw[i].v;
        if (v < 2ULL) continue;
        if (out > 0U && raw[out - 1U].v == v) continue;
        if (act_bsearch_has(act, na, v)) continue;
        raw[out++] = raw[i];
    }
    if (out == 0U) { free(raw); return NULL; }

    ActPair *shrunk = (ActPair *)realloc(raw, (size_t)out * sizeof(ActPair));
    ActPairSet *ap = (ActPairSet *)malloc(sizeof(ActPairSet));
    if (!ap) { free(shrunk ? shrunk : raw); return NULL; }
    ap->items = shrunk ? shrunk : raw;
    ap->n = out;
    ap->vl = vl;
    return (void *)ap;
}

typedef struct {
    uint64_t a, b, comb, d, prod, gap;
    int32_t  sc;
    uint8_t  opab, sgn;
} ActHit;

static inline void act_push(
    ActHit *arr, int *n, int *w, int K, uint8_t by_gap,
    uint8_t opab, uint64_t a, uint64_t b, uint64_t comb,
    uint64_t d, uint64_t prod, uint64_t gap, uint8_t sgn, int32_t sc
) {
    for (int h = 0; h < *n; h++) {
        if (arr[h].prod == prod && arr[h].comb == comb) {
            if (sc < arr[h].sc) {
                arr[h] = (ActHit){a, b, comb, d, prod, gap, sc, opab, sgn};
                *w = 0;
                for (int k = 1; k < *n; k++) {
                    if (by_gap ? (arr[k].gap > arr[*w].gap || (arr[k].gap == arr[*w].gap && arr[k].sc > arr[*w].sc))
                               : (arr[k].sc > arr[*w].sc || (arr[k].sc == arr[*w].sc && arr[k].gap > arr[*w].gap))) *w = k;
                }
            }
            return;
        }
    }
    if (*n < K) {
        arr[*n] = (ActHit){a, b, comb, d, prod, gap, sc, opab, sgn};
        int idx = *n;
        (*n)++;
        if (*n == 1) *w = 0;
        else if (by_gap ? (arr[idx].gap > arr[*w].gap || (arr[idx].gap == arr[*w].gap && arr[idx].sc > arr[*w].sc))
                        : (arr[idx].sc > arr[*w].sc || (arr[idx].sc == arr[*w].sc && arr[idx].gap > arr[*w].gap))) *w = idx;
    } else {
        int repl = by_gap ? (gap < arr[*w].gap || (gap == arr[*w].gap && sc < arr[*w].sc))
                          : (sc < arr[*w].sc || (sc == arr[*w].sc && gap < arr[*w].gap));
        if (repl) {
            arr[*w] = (ActHit){a, b, comb, d, prod, gap, sc, opab, sgn};
            *w = 0;
            for (int k = 1; k < *n; k++) {
                if (by_gap ? (arr[k].gap > arr[*w].gap || (arr[k].gap == arr[*w].gap && arr[k].sc > arr[*w].sc))
                           : (arr[k].sc > arr[*w].sc || (arr[k].sc == arr[*w].sc && arr[k].gap > arr[*w].gap))) *w = k;
            }
        }
    }
}

EXPORT int fe_act_probe(
    void *p_act, void *p_local, void *p_univ,
    const uint64_t *act_vals, int n_act,
    uint64_t tgt, uint64_t vl, int K, int p2_stride,
    uint8_t *o_opab, uint64_t *oa, uint64_t *ob, uint64_t *ocomb,
    uint64_t *od, uint64_t *oprod, uint64_t *ogap, int *osgn, int *osc
) {
    const ActPairSet *ap = (const ActPairSet *)p_act;
    const BigDict *d = (const BigDict *)p_local;
    const BigDict *u = (const BigDict *)p_univ;
    if (!ap || !d || ap->n == 0U || tgt == 0ULL || K <= 0) return 0;
    if (K > 32) K = 32;

    ActHit hits_sc[16];  int ns = 0, ws = 0;
    ActHit hits_gap[16]; int ng = 0, wg = 0;
    int Ks = (K + 1) / 2; if (Ks > 16) Ks = 16; if (Ks < 1) Ks = 1;
    int Kg = K - Ks; if (Kg > 16) Kg = 16;

    uint32_t np = ap->n;
    u128 t128 = (u128)tgt;
    u128 vl128 = (u128)vl;

    /* Probe 1: Direct E +- gap around tgt */
    uint32_t lo = 0U, hi = np;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (ap->items[mid].v < tgt) lo = mid + 1U;
        else hi = mid;
    }
    int64_t p_lo = (int64_t)lo - 16;
    if (p_lo < 0) p_lo = 0;
    int64_t p_hi = (int64_t)lo + 16;
    if (p_hi > (int64_t)np) p_hi = (int64_t)np;
    for (int64_t idx = p_lo; idx < p_hi; idx++) {
        ActPair e = ap->items[idx];
        uint64_t gap = (e.v <= tgt) ? (tgt - e.v) : (e.v - tgt);
        uint8_t sgn = (e.v <= tgt) ? 1 : 0;
        int32_t gcost;
        if (gap == 0ULL) gcost = 0;
        else if (act_vals && n_act > 0 && act_bsearch_has(act_vals, n_act, gap)) gcost = 1;
        else gcost = anc_gap_cost(d, u, gap);
        int32_t sc = 1 + (gap == 0ULL ? 0 : gcost);
        act_push(hits_sc, &ns, &ws, Ks, 0, e.op, e.a, e.b, e.v, 1ULL, e.v, gap, sgn, sc);
        if (Kg > 0 && gap < (1ULL << 28)) {
            act_push(hits_gap, &ng, &wg, Kg, 1, e.op, e.a, e.b, e.v, 1ULL, e.v, gap, sgn, sc);
        }
    }

    /* Probe 2: Quotient T ~ E * q +- gap where q in (D_local U U) */
    uint64_t half_t = tgt >> 1;
    uint32_t step2 = (p2_stride > 1) ? (uint32_t)p2_stride : 1U;
    for (uint32_t i = 0U; i < np; i += (i < 512U ? 1U : step2)) {
        ActPair e = ap->items[i];
        uint64_t ev = e.v;
        if (ev > half_t) break;
        uint64_t q = tgt / ev;
        uint64_t r = tgt % ev;
        if (q >= 2ULL) {
            int cq = -1;
            if ((q < (1ULL << 40) && bd_may_have_fast(d, q)) || (u && q < (1ULL << 46) && bd_may_have_fast(u, q))) {
                cq = lookup_cost_both(d, u, q);
            }
            if (cq >= 0) {
                int32_t gcost;
                if (r == 0ULL) gcost = 0;
                else if (act_vals && n_act > 0 && act_bsearch_has(act_vals, n_act, r)) gcost = 1;
                else gcost = anc_gap_cost(d, u, r);
                int32_t sc = 2 + cq + (r == 0ULL ? 0 : gcost);
                act_push(hits_sc, &ns, &ws, Ks, 0, e.op, e.a, e.b, ev, q, ev * q, r, 1, sc);
                if (Kg > 0 && r < (1ULL << 28)) {
                    act_push(hits_gap, &ng, &wg, Kg, 1, e.op, e.a, e.b, ev, q, ev * q, r, 1, sc);
                }
            }
        }
        if (r > 0ULL && (u128)ev * (u128)(q + 1ULL) <= vl128) {
            uint64_t q1 = q + 1ULL;
            uint64_t r2 = ev - r;
            int cq1 = -1;
            if ((q1 < (1ULL << 40) && bd_may_have_fast(d, q1)) || (u && q1 < (1ULL << 46) && bd_may_have_fast(u, q1))) {
                cq1 = lookup_cost_both(d, u, q1);
            }
            if (cq1 >= 0) {
                int32_t gcost;
                if (act_vals && n_act > 0 && act_bsearch_has(act_vals, n_act, r2)) gcost = 1;
                else gcost = anc_gap_cost(d, u, r2);
                int32_t sc = 2 + cq1 + gcost;
                act_push(hits_sc, &ns, &ws, Ks, 0, e.op, e.a, e.b, ev, q1, ev * q1, r2, 0, sc);
                if (Kg > 0 && r2 < (1ULL << 28)) {
                    act_push(hits_gap, &ng, &wg, Kg, 1, e.op, e.a, e.b, ev, q1, ev * q1, r2, 0, sc);
                }
            }
        }
    }

    /* Probe 3: Two-Pointer E * d_local +- gap over sorted ActPairSet x d->scan_vals */
    if (d->scan_vals && d->n_scan > 0U && tgt > 100ULL) {
        int nd = (int)d->n_scan;
        uint64_t e0 = ap->items[0].v > 0ULL ? ap->items[0].v : 1ULL;
        u128 max_d128 = ((t128 * 2ULL) / (u128)e0) + 4096ULL;
        int d_lo = 0;
        if (d->scan_lut && max_d128 < (u128)UINT64_MAX) {
            d_lo = (int)vals_lower_bound(d->scan_vals, d->n_scan, d->scan_lut, (uint64_t)max_d128 + 1ULL);
        } else {
            int d_hi = nd;
            while (d_lo < d_hi) {
                int mid = d_lo + ((d_hi - d_lo) >> 1);
                if ((u128)d->scan_vals[mid] <= max_d128) d_lo = mid + 1;
                else d_hi = mid;
            }
        }
        int j = (d_lo > 0) ? (d_lo - 1) : 0;
        int stride = (d_lo > 180000) ? (d_lo / 180000) : 1;
        if (p2_stride > 1) stride *= p2_stride;
        uint32_t i = 0U;
        while (i < np && j >= 0) {
            uint64_t dv = d->scan_vals[j];
            if (dv <= 1ULL) break;
            ActPair e = ap->items[i];
            u128 prod = (u128)e.v * (u128)dv;
            if (prod <= vl128) {
                uint64_t g = (prod <= t128) ? (uint64_t)(t128 - prod) : (uint64_t)(prod - t128);
                uint8_t sg = (prod <= t128) ? 1 : 0;
                if (Kg > 0 && g < (1ULL << 28)) {
                    int32_t g_est = (g == 0ULL) ? 0 : (bl64(g) / 3 + 4);
                    int32_t sc_g = 2 + (int32_t)d->scan_costs[j] + g_est;
                    act_push(hits_gap, &ng, &wg, Kg, 1, e.op, e.a, e.b, e.v, dv, (uint64_t)prod, g, sg, sc_g);
                }
                int32_t g_est = 0;
                if (g > 0ULL) {
                    if (bd_may_have_fast(d, g) || (u && g < (1ULL << 46) && bd_may_have_fast(u, g))) g_est = 4;
                    else g_est = bl64(g) / 3 + 4;
                }
                int32_t sc = 2 + (int32_t)d->scan_costs[j] + g_est;
                act_push(hits_sc, &ns, &ws, Ks, 0, e.op, e.a, e.b, e.v, dv, (uint64_t)prod, g, sg, sc);
            }
            if (prod < t128) i++;
            else if (prod > t128) j -= stride;
            else break;
        }
    }

    ActHit combined[32];
    int out = 0;
    for (int h = 0; h < ns; h++) combined[out++] = hits_sc[h];
    for (int h = 0; h < ng; h++) {
        int dup = 0;
        for (int k = 0; k < out; k++) {
            if (combined[k].prod == hits_gap[h].prod && combined[k].comb == hits_gap[h].comb) {
                dup = 1; break;
            }
        }
        if (!dup && out < 32) combined[out++] = hits_gap[h];
    }
    for (int a_i = 1; a_i < out; a_i++) {
        ActHit kv = combined[a_i];
        int b_i = a_i - 1;
        while (b_i >= 0 && (combined[b_i].sc > kv.sc ||
               (combined[b_i].sc == kv.sc && combined[b_i].gap > kv.gap))) {
            combined[b_i + 1] = combined[b_i];
            b_i--;
        }
        combined[b_i + 1] = kv;
    }
    if (out > K) out = K;
    for (int h = 0; h < out; h++) {
        o_opab[h] = combined[h].opab;
        oa[h] = combined[h].a;
        ob[h] = combined[h].b;
        ocomb[h] = combined[h].comb;
        od[h] = combined[h].d;
        oprod[h] = combined[h].prod;
        ogap[h] = combined[h].gap;
        osgn[h] = (int)combined[h].sgn;
        osc[h] = (int)combined[h].sc;
    }
    return out;
}

EXPORT void fe_screen_smooth(
    uint64_t tgt, uint64_t vl, const int32_t *ks, int nk,
    const uint32_t *primes, int np, int32_t *out_sc
) {
    for (int i = 0; i < nk; i++) {
        int64_t k = (int64_t)ks[i];
        uint64_t cand;
        if (k >= 0) {
            if (tgt > vl - (uint64_t)k) { out_sc[i] = 9999; continue; }
            cand = tgt + (uint64_t)k;
        } else {
            uint64_t ak = (uint64_t)(-k);
            if (tgt <= ak) { out_sc[i] = 9999; continue; }
            cand = tgt - ak;
        }
        uint64_t n = cand;
        int facs = 0;
        for (int pi = 0; pi < np; pi++) {
            uint32_t p = primes[pi];
            if ((u128)p * (u128)p > (u128)n) break;
            while (n % p == 0) { n /= p; facs++; }
        }
        int rb = (n <= 1ULL) ? 0 : bl64(n);
        out_sc[i] = facs + (rb > 0 ? (rb / 3 + 2) : 0) + (k == 0 ? 0 : 1);
    }
}

#define VB_MAX_POOL 128
#define VB_K_CHILD  32
#define VB_SEEN_HT  65536U
#define VB_SET_HT   65536U

typedef struct {
    int32_t parent;
    uint8_t op;
    uint64_t a, b, r;
} VBHist;

typedef struct {
    uint64_t vals[VB_MAX_POOL];
    uint64_t rem_mask;
    int32_t nv;
    int32_t hist_id;
} VBState;

typedef struct {
    uint64_t need;
    uint8_t ti;
    uint8_t is_range;
} VBReq;

typedef struct {
    uint64_t x, a, b;
    uint8_t op;
    int32_t quick_sc;
    uint64_t dmask;
    uint64_t umask;
} VBChild;

typedef struct {
    uint64_t x, a, b;
    uint8_t op;
    int32_t p_idx;
    uint64_t new_rem;
    double score;
} VBCandNext;

static int vb_cmp_u64(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a, vb = *(const uint64_t *)b;
    return (va < vb) ? -1 : (va > vb) ? 1 : 0;
}

static int vb_cmp_req(const void *a, const void *b) {
    const VBReq *ra = (const VBReq *)a, *rb = (const VBReq *)b;
    if (ra->need < rb->need) return -1;
    if (ra->need > rb->need) return 1;
    return (int)ra->ti - (int)rb->ti;
}

static int vb_cmp_next(const void *a, const void *b) {
    const VBCandNext *ca = (const VBCandNext *)a, *cb = (const VBCandNext *)b;
    if (ca->score < cb->score) return -1;
    if (ca->score > cb->score) return 1;
    return (ca->x < cb->x) ? -1 : (ca->x > cb->x) ? 1 : 0;
}

static inline uint64_t vb_isqrt64(uint64_t n) {
    if (n <= 1ULL) return n;
    int s = bl64(n);
    uint64_t x = 1ULL << ((s + 1) >> 1);
    for (;;) {
        uint64_t y = (x + n / x) >> 1;
        if (y >= x) return x;
        x = y;
    }
}

static inline int vb_lb_u64(const uint64_t *arr, int n, uint64_t key) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static inline int vb_lb_req(const VBReq *arr, int n, uint64_t key) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (arr[mid].need < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static inline uint64_t vb_nearest_diff_u64(const uint64_t *sv, int nv, uint64_t key) {
    int pos = vb_lb_u64(sv, nv, key);
    uint64_t best = UINT64_MAX;
    if (pos < nv) {
        uint64_t d = sv[pos] - key;
        if (d < best) best = d;
    }
    if (pos > 0) {
        uint64_t d = key - sv[pos - 1];
        if (d < best) best = d;
    }
    return best;
}

static inline uint64_t vb_eval_gap_sv(uint64_t t, uint64_t x, const uint64_t *sv, int nv, uint64_t vl) {
    uint64_t best = (t > x) ? (t - x) : (x - t);
    uint64_t d;
    if (t > x) {
        d = vb_nearest_diff_u64(sv, nv, t - x);
        if (d < best) best = d;
    } else if (x > t) {
        d = vb_nearest_diff_u64(sv, nv, x - t);
        if (d < best) best = d;
    }
    if (x <= vl - t) {
        d = vb_nearest_diff_u64(sv, nv, t + x);
        if (d < best) best = d;
    }
    if (x > 0ULL) {
        uint64_t q = t / x;
        int pos = vb_lb_u64(sv, nv, q);
        for (int off = -1; off <= 1; off++) {
            int p = pos + off;
            if (p >= 0 && p < nv) {
                u128 prod = (u128)x * (u128)sv[p];
                if (prod <= (u128)vl) {
                    uint64_t pv = (uint64_t)prod;
                    d = (t > pv) ? (t - pv) : (pv - t);
                    if (d < best) best = d;
                }
            }
        }
    }
    if (t > 0ULL && x > t) {
        uint64_t q = x / t;
        int pos = vb_lb_u64(sv, nv, q);
        for (int off = -1; off <= 1; off++) {
            int p = pos + off;
            if (p >= 0 && p < nv && sv[p] > 1ULL) {
                uint64_t qv = x / sv[p];
                d = (t > qv) ? (t - qv) : (qv - t);
                if (d < best) best = d;
            }
        }
    }
    if (x + x <= vl) {
        uint64_t x2 = x + x;
        d = (t > x2) ? (t - x2) : (x2 - t);
        if (d < best) best = d;
    }
    if (x > 1ULL && (u128)x * (u128)x <= (u128)vl) {
        uint64_t xx = x * x;
        d = (t > xx) ? (t - xx) : (xx - t);
        if (d < best) best = d;
    }
    return best ? best : 1ULL;
}

static inline uint64_t vb_hash_arr(const uint64_t *arr, int n) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n;
    for (int i = 0; i < n; i++) {
        h ^= hash64(arr[i] + 0x517cc1b727220a95ULL * (uint64_t)(i + 1));
        h = (h << 13) | (h >> 51);
        h *= 0xbf58476d1ce4e5b9ULL;
    }
    return h ? h : 1ULL;
}

static inline double vb_dict_cost(const BigDict *d, const BigDict *u, uint64_t x) {
    if (x == 0ULL) return 1e9;
    if (d) {
        int32_t id = bd_find_bloom(d, x);
        if (id >= 0) return 1.5 + 1.0 * (double)meta_cost(d->meta[id]);
    }
    if (u && x < (1ULL << 46)) {
        int32_t iu = bd_find_bloom(u, x);
        if (iu >= 0) return 2.5 + 1.0 * (double)meta_cost(u->meta[iu]);
    }
    return 1e9;
}

static inline double vb_dict_pair_ctg(const BigDict *d, const BigDict *u, uint64_t t, uint64_t x, uint64_t vl) {
    if (!d && !u) return 1e9;
    double best = 1e9, c;
    if (t > x) { c = vb_dict_cost(d, u, t - x); if (c < best) best = c; }
    else if (x > t) { c = vb_dict_cost(d, u, x - t); if (c < best) best = c; }
    if (x <= vl - t) { c = vb_dict_cost(d, u, t + x); if (c < best) best = c; }
    if (x > 1ULL && (t % x == 0ULL)) { c = vb_dict_cost(d, u, t / x); if (c < best) best = c; }
    if ((u128)t * (u128)x <= (u128)vl) { c = vb_dict_cost(d, u, t * x); if (c < best) best = c; }
    if (x > 16ULL && t > x) {
        uint64_t q = t / x, r = t % x;
        if (q < (1ULL << 36)) {
            double cq = vb_dict_cost(d, u, q);
            if (cq < 1e8) {
                double cr = (r == 0ULL) ? 0.0 : vb_dict_cost(d, u, r);
                if (cr < 1e8 && (1.0 + cq + cr < best)) best = 1.0 + cq + cr;
            }
        }
        if (r > 0ULL && (u128)x * (u128)(q + 1ULL) <= (u128)vl && (q + 1ULL) < (1ULL << 36)) {
            uint64_t r2 = x - r;
            double cq1 = vb_dict_cost(d, u, q + 1ULL);
            if (cq1 < 1e8) {
                double cr2 = vb_dict_cost(d, u, r2);
                if (cr2 < 1e8 && (1.0 + cq1 + cr2 < best)) best = 1.0 + cq1 + cr2;
            }
        }
    }
    return best;
}

/*
 * C99 64-bit Range-Pruned Bidirectional Value-Set Tree Search (up to 63 targets, 2^62 limits):
 * Discovers non-trivial shared intermediate registers via 2-step backward range cones & Steiner amortization.
 * Returns number of emitted instructions (>0 on success, 0 if unsolved).
 */
EXPORT int fe_value_beam64(
    const uint64_t *seeds, int n_seeds,
    const uint64_t *targets, int n_targets,
    uint64_t vl, int beam_w, int max_steps,
    void *p_local, void *p_univ,
    uint8_t *out_op, uint64_t *out_a, uint64_t *out_b, uint64_t *out_r
) {
    const BigDict *d = (const BigDict *)p_local;
    const BigDict *u = (const BigDict *)p_univ;
    if (n_seeds <= 0 || n_targets <= 0 || n_targets > 63) return 0;
    if (n_seeds >= VB_MAX_POOL - 1 || beam_w <= 0 || max_steps <= 0) return 0;
    if (n_seeds + max_steps > VB_MAX_POOL) max_steps = VB_MAX_POOL - n_seeds;
    if (beam_w > 2048) beam_w = 2048;

    int ret = 0;
    int max_hist = beam_w * (max_steps + 1) + 64;
    int max_cand_next = beam_w * VB_K_CHILD + 64;
    int req_cap = n_targets * (6 * VB_MAX_POOL + 64);

    VBState *cur = (VBState *)calloc((size_t)beam_w, sizeof(VBState));
    VBState *nxt = (VBState *)calloc((size_t)beam_w, sizeof(VBState));
    VBHist *hist = (VBHist *)malloc((size_t)max_hist * sizeof(VBHist));
    VBCandNext *cand_next = (VBCandNext *)malloc((size_t)max_cand_next * sizeof(VBCandNext));
    VBReq *reqs = (VBReq *)malloc((size_t)req_cap * sizeof(VBReq));
    uint64_t *seen_k = (uint64_t *)calloc(VB_SEEN_HT, sizeof(uint64_t));
    uint32_t *seen_g = (uint32_t *)calloc(VB_SEEN_HT, sizeof(uint32_t));
    int32_t *g_ht = (int32_t *)malloc(VB_SET_HT * sizeof(int32_t));
    uint64_t *nxt_sorted = (uint64_t *)malloc((size_t)beam_w * VB_MAX_POOL * sizeof(uint64_t));
    if (!cur || !nxt || !hist || !cand_next || !reqs || !seen_k || !seen_g || !g_ht || !nxt_sorted) {
        goto cleanup;
    }

    uint64_t init_rem = (n_targets == 63) ? ((1ULL << 63) - 1ULL) : ((1ULL << n_targets) - 1ULL);
    cur[0].nv = n_seeds;
    cur[0].hist_id = -1;
    for (int i = 0; i < n_seeds; i++) cur[0].vals[i] = seeds[i];
    for (int ti = 0; ti < n_targets; ti++) {
        for (int i = 0; i < n_seeds; i++) {
            if (seeds[i] == targets[ti]) init_rem &= ~(1ULL << ti);
        }
    }
    if (init_rem == 0ULL) { ret = 0; goto cleanup; }
    cur[0].rem_mask = init_rem;

    int n_cur = 1;
    int n_hist = 0;
    uint32_t gen = 1U;

    for (int step = 0; step < max_steps; step++) {
        int n_cnext = 0;
        for (int si = 0; si < n_cur; si++) {
            const VBState *st = &cur[si];
            int nv = st->nv;
            if (nv >= VB_MAX_POOL) continue;

            uint64_t sv[VB_MAX_POOL];
            memcpy(sv, st->vals, (size_t)nv * sizeof(uint64_t));
            qsort(sv, (size_t)nv, sizeof(uint64_t), vb_cmp_u64);

            uint64_t rem_t[64];
            uint8_t rem_ti[64];
            int nr = 0;
            for (int ti = 0; ti < n_targets; ti++) {
                if (st->rem_mask & (1ULL << ti)) {
                    rem_t[nr] = targets[ti];
                    rem_ti[nr] = (uint8_t)ti;
                    nr++;
                }
            }
            if (nr == 0) continue;

            gen++;
            for (int i = 0; i < nv; i++) {
                uint32_t h = (uint32_t)hash64(sv[i]) & (VB_SEEN_HT - 1U);
                while (seen_g[h] == gen) h = (h + 1U) & (VB_SEEN_HT - 1U);
                seen_g[h] = gen;
                seen_k[h] = sv[i];
            }

            int n_req = 0;
            uint64_t base_can1_mask = 0ULL;
            double base_d[64];
            for (int k = 0; k < nr; k++) {
                uint64_t t = rem_t[k];
                uint8_t ti = rem_ti[k];
                uint64_t mg = t;
                int c1 = 0;
                if (n_req < req_cap) reqs[n_req++] = (VBReq){t, ti, 0};

                #define PUSH_REQ(VAL, RKIND) do { \
                    uint64_t _nv = (VAL); \
                    if (_nv > 0ULL && _nv <= vl && _nv != t) { \
                        if (n_req < req_cap) reqs[n_req++] = (VBReq){_nv, ti, (uint8_t)(RKIND)}; \
                        if ((RKIND) == 0) { \
                            uint64_t _df = vb_nearest_diff_u64(sv, nv, _nv); \
                            if (_df == 0ULL) c1 = 1; \
                            else if (_df < mg) mg = _df; \
                        } \
                    } \
                } while (0)

                for (int i = 0; i < nv; i++) {
                    uint64_t u_v = sv[i];
                    if (t > u_v) PUSH_REQ(t - u_v, 0);
                    if (u_v <= vl - t) PUSH_REQ(t + u_v, 0);
                    if (u_v > t) PUSH_REQ(u_v - t, 0);
                    if (u_v > 1ULL && (t % u_v == 0ULL)) PUSH_REQ(t / u_v, 0);
                    if ((u128)t * (u128)u_v <= (u128)vl) PUSH_REQ(t * u_v, 0);
                }
                if (vl > (1ULL << 28)) {
                    for (int k2 = k + 1; k2 < nr && k2 < k + 12; k2++) {
                        uint64_t t2 = rem_t[k2];
                        uint64_t diff_t = (t2 > t) ? (t2 - t) : (t - t2);
                        if (diff_t > 0ULL && diff_t <= vl) {
                            if (n_req < req_cap) reqs[n_req++] = (VBReq){diff_t, ti, 1};
                            if (n_req < req_cap) reqs[n_req++] = (VBReq){diff_t, rem_ti[k2], 1};
                        }
                    }
                }
                uint64_t sq = vb_isqrt64(t);
                if (sq > 1ULL && sq * sq == t) PUSH_REQ(sq, 0);
                if ((t & 1ULL) == 0ULL) PUSH_REQ(t >> 1, 0);
                #undef PUSH_REQ

                if (c1) {
                    base_can1_mask |= (1ULL << ti);
                    base_d[ti] = 1.0;
                } else {
                    double b_gap = 2.0 + 0.25 * (double)bl64(mg);
                    if (d || u) {
                        double dt = vb_dict_cost(d, u, t);
                        if (dt < b_gap) b_gap = dt;
                        for (int i = 0; i < nv; i++) {
                            double dc = vb_dict_pair_ctg(d, u, t, sv[i], vl);
                            if (dc < b_gap) b_gap = dc;
                        }
                    }
                    base_d[ti] = b_gap;
                }
            }
            qsort(reqs, (size_t)n_req, sizeof(VBReq), vb_cmp_req);

            VBChild top_c[VB_K_CHILD];
            int nt_c = 0, wt_c = 0;

            #define TEST_CAND(XV, OPV, AV, BV) do { \
                uint64_t _x = (XV); \
                if (_x > 0ULL && _x <= vl) { \
                    uint32_t _h = (uint32_t)hash64(_x) & (VB_SEEN_HT - 1U); \
                    int _dup = 0; \
                    for (uint32_t _pr = 0; _pr < 64U; _pr++) { \
                        if (seen_g[_h] != gen) break; \
                        if (seen_k[_h] == _x) { _dup = 1; break; } \
                        _h = (_h + 1U) & (VB_SEEN_HT - 1U); \
                    } \
                    if (!_dup && seen_g[_h] != gen) { \
                        seen_g[_h] = gen; \
                        seen_k[_h] = _x; \
                        uint64_t _dm = 0ULL; \
                        for (int _k = 0; _k < nr; _k++) { \
                            if (_x == rem_t[_k]) _dm |= (1ULL << rem_ti[_k]); \
                        } \
                        if ((st->rem_mask & ~_dm) == 0ULL) { \
                            out_op[step] = (uint8_t)(OPV); \
                            out_a[step] = (AV); \
                            out_b[step] = (BV); \
                            out_r[step] = _x; \
                            int32_t _hid = st->hist_id; \
                            for (int _kk = step - 1; _kk >= 0 && _hid >= 0; _kk--) { \
                                out_op[_kk] = hist[_hid].op; \
                                out_a[_kk] = hist[_hid].a; \
                                out_b[_kk] = hist[_hid].b; \
                                out_r[_kk] = hist[_hid].r; \
                                _hid = hist[_hid].parent; \
                            } \
                            ret = step + 1; \
                            goto cleanup; \
                        } \
                        int _pos = vb_lb_req(reqs, n_req, _x); \
                        uint64_t _um = 0ULL, _rm = 0ULL; \
                        uint64_t _bg = UINT64_MAX; \
                        if (_pos < n_req) { \
                            uint64_t _d = reqs[_pos].need - _x; \
                            if (_d < _bg) _bg = _d; \
                            int _p = _pos; \
                            while (_p < n_req && reqs[_p].need == _x) { \
                                if (reqs[_p].is_range == 0) _um |= (1ULL << reqs[_p].ti); \
                                else _rm |= (1ULL << reqs[_p].ti); \
                                _p++; \
                            } \
                        } \
                        if (_pos > 0) { \
                            uint64_t _d = _x - reqs[_pos - 1].need; \
                            if (_d < _bg) _bg = _d; \
                        } \
                        uint64_t _new_u = _um & ~base_can1_mask; \
                        int _nu_cnt = __builtin_popcountll(_new_u); \
                        int _rm_cnt = __builtin_popcountll(_rm); \
                        int _dm_cnt = __builtin_popcountll(_dm); \
                        int32_t _qsc = (_dm_cnt ? 1000000 : 0) \
                                     + 50000 * _nu_cnt \
                                     + (vl > (1ULL << 28) ? (15000 * _rm_cnt + (_rm_cnt >= 2 ? 20000 : 0)) : 0) \
                                     - 64 * bl64(_bg + 1ULL) \
                                     - bl64(_x); \
                        if (nt_c < VB_K_CHILD) { \
                            top_c[nt_c] = (VBChild){_x, (AV), (BV), (uint8_t)(OPV), _qsc, _dm, _um}; \
                            if (top_c[nt_c].quick_sc < top_c[wt_c].quick_sc) wt_c = nt_c; \
                            nt_c++; \
                        } else if (_qsc > top_c[wt_c].quick_sc) { \
                            top_c[wt_c] = (VBChild){_x, (AV), (BV), (uint8_t)(OPV), _qsc, _dm, _um}; \
                            wt_c = 0; \
                            for (int _hi = 1; _hi < nt_c; _hi++) { \
                                if (top_c[_hi].quick_sc < top_c[wt_c].quick_sc) wt_c = _hi; \
                            } \
                        } \
                    } \
                } \
            } while (0)

            for (int i = 0; i < nv; i++) {
                uint64_t a = sv[i];
                for (int j = i; j < nv; j++) {
                    uint64_t b = sv[j];
                    if (b <= vl - a) TEST_CAND(a + b, 1, a, b);
                    if (a != b) TEST_CAND(b - a, 2, b, a);
                    if (a > 1ULL && b > 1ULL && (u128)a * (u128)b <= (u128)vl) {
                        TEST_CAND(a * b, 3, a, b);
                    }
                    if (i == j && a > 1ULL) {
                        TEST_CAND(1ULL, 4, a, a);
                    } else if (a > 1ULL && (b % a == 0ULL)) {
                        TEST_CAND(b / a, 4, b, a);
                    }
                }
            }
            #undef TEST_CAND

            for (int ci = 0; ci < nt_c; ci++) {
                const VBChild *c = &top_c[ci];
                uint64_t nrem = st->rem_mask & ~c->dmask;
                double sc = 0.0;
                int shared_help = 0;
                for (int k = 0; k < nr; k++) {
                    uint8_t ti = rem_ti[k];
                    if ((nrem & (1ULL << ti)) == 0ULL) continue;
                    uint64_t t = rem_t[k];
                    if ((base_can1_mask & (1ULL << ti)) || (c->umask & (1ULL << ti))
                        || (c->x + c->x == t) || ((u128)c->x * (u128)c->x == (u128)t)) {
                        sc += 1.0;
                        if (c->umask & (1ULL << ti)) shared_help++;
                    } else {
                        uint64_t mg = vb_eval_gap_sv(t, c->x, sv, nv, vl);
                        double dx = 2.0 + 0.25 * (double)bl64(mg);
                        if (d || u) {
                            double dc = vb_dict_pair_ctg(d, u, t, c->x, vl);
                            if (dc < dx) dx = dc;
                        }
                        if (dx + 0.5 < base_d[ti]) {
                            shared_help++;
                            sc += dx;
                        } else {
                            sc += (base_d[ti] < dx) ? base_d[ti] : dx;
                        }
                    }
                }
                if (vl > (1ULL << 28) && shared_help >= 2) sc -= 0.35 * (double)(shared_help - 1);
                sc += 0.002 * (double)bl64(c->x);
                if (n_cnext < max_cand_next) {
                    cand_next[n_cnext++] = (VBCandNext){c->x, c->a, c->b, c->op, si, nrem, sc};
                }
            }
        }

        if (n_cnext == 0) break;
        qsort(cand_next, (size_t)n_cnext, sizeof(VBCandNext), vb_cmp_next);

        memset(g_ht, 0xFF, VB_SET_HT * sizeof(int32_t));
        int n_nxt = 0;
        for (int ci = 0; ci < n_cnext && n_nxt < beam_w; ci++) {
            const VBCandNext *cn = &cand_next[ci];
            const VBState *pst = &cur[cn->p_idx];
            int nv = pst->nv;
            uint64_t sorted_tmp[VB_MAX_POOL];
            memcpy(sorted_tmp, pst->vals, (size_t)nv * sizeof(uint64_t));
            sorted_tmp[nv] = cn->x;
            qsort(sorted_tmp, (size_t)(nv + 1), sizeof(uint64_t), vb_cmp_u64);

            uint64_t hv = vb_hash_arr(sorted_tmp, nv + 1);
            uint32_t h = (uint32_t)hv & (VB_SET_HT - 1U);
            int dup = 0;
            while (g_ht[h] >= 0) {
                int32_t idx = g_ht[h];
                if (memcmp(&nxt_sorted[(size_t)idx * VB_MAX_POOL], sorted_tmp, (size_t)(nv + 1) * sizeof(uint64_t)) == 0) {
                    dup = 1;
                    break;
                }
                h = (h + 1U) & (VB_SET_HT - 1U);
            }
            if (dup) continue;
            if (n_hist >= max_hist) break;

            memcpy(&nxt_sorted[(size_t)n_nxt * VB_MAX_POOL], sorted_tmp, (size_t)(nv + 1) * sizeof(uint64_t));
            g_ht[h] = (int32_t)n_nxt;

            memcpy(nxt[n_nxt].vals, pst->vals, (size_t)nv * sizeof(uint64_t));
            nxt[n_nxt].vals[nv] = cn->x;
            nxt[n_nxt].nv = nv + 1;
            nxt[n_nxt].rem_mask = cn->new_rem;

            int32_t hid = n_hist++;
            hist[hid] = (VBHist){pst->hist_id, cn->op, cn->a, cn->b, cn->x};
            nxt[n_nxt].hist_id = hid;
            n_nxt++;
        }

        if (n_nxt == 0) break;
        VBState *tmp_ptr = cur; cur = nxt; nxt = tmp_ptr;
        n_cur = n_nxt;
    }

cleanup:
    free(cur); free(nxt); free(hist); free(cand_next); free(reqs);
    free(seen_k); free(seen_g); free(g_ht); free(nxt_sorted);
    return ret;
}

/* ---------------------------------------------------------------------------
 * Phase 2: SoA Forward 2-Factor Table P2 + Monotone Radix64 LUT + Bidir/Hubs
 * --------------------------------------------------------------------------- */

static void shell_sort_p2_soa(uint64_t *vals, uint32_t *pairs, uint32_t n) {
    for (uint32_t gap = n >> 1; gap > 0U; gap >>= 1) {
        for (uint32_t i = gap; i < n; i++) {
            uint64_t kv = vals[i];
            uint32_t kp = pairs[i];
            uint32_t j = i;
            while (j >= gap && vals[j - gap] > kv) {
                vals[j] = vals[j - gap];
                pairs[j] = pairs[j - gap];
                j -= gap;
            }
            vals[j] = kv;
            pairs[j] = kp;
        }
    }
}

static void radix_sort_p2_soa(uint64_t *vals, uint32_t *pairs, uint32_t n) {
    if (n <= 1U) return;
    if (n <= 4096U) { shell_sort_p2_soa(vals, pairs, n); return; }
    uint64_t *tv = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    uint32_t *tp = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!tv || !tp) {
        free(tv); free(tp);
        shell_sort_p2_soa(vals, pairs, n);
        return;
    }
    uint64_t *sv = vals, *dv = tv;
    uint32_t *sp = pairs, *dp = tp;
    uint32_t cnt[256], off[256];
    for (int shift = 0; shift < 64; shift += 8) {
        memset(cnt, 0, sizeof(cnt));
        for (uint32_t i = 0; i < n; i++) cnt[(sv[i] >> shift) & 255U]++;
        uint32_t fb = (uint32_t)((sv[0] >> shift) & 255U);
        if (cnt[fb] == n) continue;
        uint32_t sum = 0U;
        for (int b = 0; b < 256; b++) { off[b] = sum; sum += cnt[b]; }
        for (uint32_t i = 0; i < n; i++) {
            uint32_t b = (uint32_t)((sv[i] >> shift) & 255U);
            uint32_t p = off[b]++;
            dv[p] = sv[i];
            dp[p] = sp[i];
        }
        uint64_t *wv = sv; sv = dv; dv = wv;
        uint32_t *wp = sp; sp = dp; dp = wp;
    }
    if (sv != vals) {
        memcpy(vals, sv, (size_t)n * sizeof(uint64_t));
        memcpy(pairs, sp, (size_t)n * sizeof(uint32_t));
    }
    free(tv);
    free(tp);
}

EXPORT uint32_t fe_build_p2(void *p_local, uint32_t p2_cap) {
    BigDict *d = (BigDict *)p_local;
    if (!d || !d->scan_vals || d->n_scan == 0U || p2_cap == 0U || d->vl < (1ULL << 20)) return 0U;
    if (d->p2_vals) { free(d->p2_vals); d->p2_vals = NULL; }
    if (d->p2_ri) { free(d->p2_ri); d->p2_ri = NULL; }
    if (d->p2_rj) { free(d->p2_rj); d->p2_rj = NULL; }
    d->n_p2 = 0U;
    if (d->p2_lut) { free(d->p2_lut); d->p2_lut = NULL; }
    if (d->cheap_div_idx) { free(d->cheap_div_idx); d->cheap_div_idx = NULL; }
    if (d->cheap_div_cost) { free(d->cheap_div_cost); d->cheap_div_cost = NULL; }
    d->n_cheap_div = 0U;
    if (d->db_m1) { free(d->db_m1); d->db_m1 = NULL; d->db_nm1 = 0; }
    if (d->db_m2) { free(d->db_m2); d->db_m2 = NULL; d->db_nm2 = 0; }

    /* Bucket lowest-cost balanced factors in bl=[8..30] from scan_vals */
    enum { MAX_BL = 31, PER_BL = 1536 };
    uint8_t max_fac_c = (d->cap >= 2000000U) ? 12U : 11U;
    uint8_t max_p2_c  = (d->cap >= 2000000U) ? 20U : 19U;
    uint32_t *bl_idx = (uint32_t *)malloc((size_t)MAX_BL * PER_BL * sizeof(uint32_t));
    uint32_t bl_cnt[MAX_BL];
    memset(bl_cnt, 0, sizeof(bl_cnt));
    if (!bl_idx) return 0U;

    for (uint8_t tc = 1U; tc <= max_fac_c; tc++) {
        for (uint32_t i = 0U; i < d->n_scan; i++) {
            if (d->scan_costs[i] != tc) continue;
            uint64_t v = d->scan_vals[i];
            int bl = bl64(v);
            if (bl >= 8 && bl < MAX_BL) {
                uint32_t c = bl_cnt[bl];
                if (c < PER_BL) {
                    bl_idx[(size_t)bl * PER_BL + c] = i;
                    bl_cnt[bl] = c + 1U;
                }
            }
        }
    }

    uint32_t tot_cheap = 0U;
    for (int bl = 8; bl < MAX_BL; bl++) tot_cheap += bl_cnt[bl];
    if (tot_cheap == 0U) { free(bl_idx); return 0U; }
    if (tot_cheap > 65535U) tot_cheap = 65535U;

    /* Interleave round-robin by bit-length so smaller slices span 18..58b cleanly */
    uint32_t *divs = (uint32_t *)malloc((size_t)tot_cheap * sizeof(uint32_t));
    uint8_t  *div_costs = (uint8_t *)malloc((size_t)tot_cheap * sizeof(uint8_t));
    if (!divs || !div_costs) { free(divs); free(div_costs); free(bl_idx); return 0U; }
    uint32_t nd = 0U;
    for (uint32_t row = 0U; row < PER_BL && nd < tot_cheap; row++) {
        for (int bl = 10; bl < MAX_BL && nd < tot_cheap; bl++) {
            if (row < bl_cnt[bl]) {
                uint32_t sidx = bl_idx[(size_t)bl * PER_BL + row];
                divs[nd] = sidx;
                div_costs[nd] = d->scan_costs[sidx];
                nd++;
            }
        }
        for (int bl = 8; bl < 10 && nd < tot_cheap; bl++) {
            if (row < bl_cnt[bl]) {
                uint32_t sidx = bl_idx[(size_t)bl * PER_BL + row];
                divs[nd] = sidx;
                div_costs[nd] = d->scan_costs[sidx];
                nd++;
            }
        }
    }
    free(bl_idx);
    d->cheap_div_idx = divs;
    d->cheap_div_cost = div_costs;
    d->n_cheap_div = nd;

    uint32_t eff_cap = (d->vl < (1ULL << 38)) ? (p2_cap < 1500000U ? p2_cap : 1500000U) : p2_cap;
    if (eff_cap > 64000000U) eff_cap = 64000000U;

    uint64_t *tv = (uint64_t *)malloc((size_t)eff_cap * sizeof(uint64_t));
    uint32_t *tp = (uint32_t *)malloc((size_t)eff_cap * sizeof(uint32_t));
    if ((!tv || !tp) && eff_cap > 2000000U) {
        free(tv); free(tp);
        eff_cap /= 2U;
        tv = (uint64_t *)malloc((size_t)eff_cap * sizeof(uint64_t));
        tp = (uint32_t *)malloc((size_t)eff_cap * sizeof(uint32_t));
    }
    if (!tv || !tp) { free(tv); free(tp); return 0U; }

    /* Determine balanced factor pool size F such that F*(F+1)/2 covers eff_cap */
    uint32_t F = 64U;
    while ((uint64_t)F * (uint64_t)(F + 1U) / 2ULL < (uint64_t)eff_cap * 2ULL && F < nd) {
        F += 64U;
    }
    if (F > nd) F = nd;

    uint32_t cnt = 0U;
    u128 vl128 = (u128)d->vl;

    for (uint32_t ri = 0U; ri < F && cnt < eff_cap; ri++) {
        uint64_t a = d->scan_vals[divs[ri]];
        uint8_t ca = div_costs[ri];
        if (a <= 1ULL || ca > max_fac_c) continue;
        for (uint32_t rj = ri; rj < F && cnt < eff_cap; rj++) {
            uint8_t cb = div_costs[rj];
            uint8_t c_tot = (uint8_t)(ca + cb + 1U);
            if (c_tot > max_p2_c) continue;
            u128 prod = (u128)a * (u128)d->scan_vals[divs[rj]];
            if (prod < (u128)(1ULL << 18) || prod > vl128) continue;
            uint64_t pv = (uint64_t)prod;
            if (bd_seen_has(d, pv)) continue;
            tv[cnt] = pv;
            tp[cnt] = (ri << 16) | rj;
            cnt++;
        }
    }

    if (cnt == 0U) {
        free(tv); free(tp);
        return 0U;
    }

    radix_sort_p2_soa(tv, tp, cnt);

    /* Deduplicate sorted values, keeping minimum-cost factor pair */
    uint32_t unq = 0U;
    for (uint32_t i = 0U; i < cnt; i++) {
        uint64_t pv = tv[i];
        uint32_t pp = tp[i];
        if (unq == 0U || pv != tv[unq - 1U]) {
            tv[unq] = pv;
            tp[unq] = pp;
            unq++;
        } else {
            uint32_t ria = pp >> 16, rja = pp & 0xFFFFU;
            uint32_t prev = tp[unq - 1U];
            uint32_t rib = prev >> 16, rjb = prev & 0xFFFFU;
            if ((uint16_t)div_costs[ria] + (uint16_t)div_costs[rja]
              < (uint16_t)div_costs[rib] + (uint16_t)div_costs[rjb]) {
                tp[unq - 1U] = pp;
            }
        }
    }

    uint64_t *shrunk_v = (uint64_t *)realloc(tv, (size_t)unq * sizeof(uint64_t));
    if (shrunk_v) tv = shrunk_v;
    uint16_t *p_ri = (uint16_t *)malloc((size_t)unq * sizeof(uint16_t));
    uint16_t *p_rj = (uint16_t *)malloc((size_t)unq * sizeof(uint16_t));
    if (!p_ri || !p_rj) {
        free(p_ri); free(p_rj); free(tv); free(tp);
        return 0U;
    }
    for (uint32_t i = 0U; i < unq; i++) {
        uint32_t pp = tp[i];
        p_ri[i] = (uint16_t)(pp >> 16);
        p_rj[i] = (uint16_t)(pp & 0xFFFFU);
    }
    free(tp);

    d->p2_vals = tv;
    d->p2_ri = p_ri;
    d->p2_rj = p_rj;
    d->n_p2 = unq;

    uint32_t *lut = build_radix64_lut(tv, unq);
    if (lut) {
        d->p2_lut = lut;
        d->alloc_bytes += 65537ULL * sizeof(uint32_t);
    }
    d->alloc_bytes += (uint64_t)unq * (sizeof(uint64_t) + 2ULL * sizeof(uint16_t))
                    + (uint64_t)nd * (sizeof(uint32_t) + sizeof(uint8_t));
    return unq;
}

EXPORT uint32_t fe_p2_size(void *p) { return p ? ((const BigDict *)p)->n_p2 : 0U; }

static inline uint32_t p2_lower_bound(const BigDict *d, uint64_t key) {
    return vals_lower_bound(d->p2_vals, d->n_p2, d->p2_lut, key);
}

static inline int bidir_gap_cost(
    const BigDict *d, const BigDict *u, const uint64_t *act_vals, int n_act, uint64_t g
) {
    if (g == 0ULL) return 0;
    if (act_vals && n_act > 0 && act_bsearch_has(act_vals, n_act, g)) return 1;
    if (g < (1ULL << 40) && bd_may_have_fast(d, g)) {
        int32_t id = bd_find(d, g);
        if (id >= 0) return (int)meta_cost(d->meta[id]) + 1;
    }
    if (u && g < (1ULL << 46) && bd_may_have_fast(u, g)) {
        int32_t iu = bd_find(u, g);
        if (iu >= 0) return (int)meta_cost(u->meta[iu]) + 3;
    }
    return bl64(g) / 3 + 6;
}

typedef struct {
    uint64_t d1, d2, pv, gq, d3, r, sh;
    int32_t sc;
    uint8_t sgn_q, sgn_r, sgn_sh;
} BidirHit;

static inline void bidir_push(
    BidirHit *arr, int *n, int *w, int K, const BidirHit *h
) {
    for (int k = 0; k < *n; k++) {
        if (arr[k].pv == h->pv && arr[k].d3 == h->d3 && arr[k].sh == h->sh && arr[k].sgn_sh == h->sgn_sh) {
            if (h->sc < arr[k].sc) {
                arr[k] = *h;
                *w = 0;
                for (int j = 1; j < *n; j++) if (arr[j].sc > arr[*w].sc) *w = j;
            }
            return;
        }
    }
    if (*n < K) {
        arr[*n] = *h;
        if (arr[*n].sc > arr[*w].sc) *w = *n;
        (*n)++;
    } else if (h->sc < arr[*w].sc) {
        arr[*w] = *h;
        *w = 0;
        for (int j = 1; j < *n; j++) if (arr[j].sc > arr[*w].sc) *w = j;
    }
}

/*
 * Simultaneous C99 Forward-P2 x Backward-Shift/Divisor Probe:
 * Searches both:
 *   (1) Shifted 2-factor: T +- sh ≈ (d1 * d2) +- gq
 *   (2) 3-factor / Shifted 3-factor: T +- sh ≈ (d1 * d2 +- gq) * d3 +- r
 */
EXPORT int fe_bidir_probe(
    void *p_local, void *p_univ, uint64_t tgt, uint64_t vl,
    const uint64_t *act_vals, int n_act,
    const uint64_t *shifts, const int *shift_costs, int n_sh,
    int max_divs_try, int K,
    uint64_t *od1, uint64_t *od2, uint64_t *opv, uint64_t *ogq, int *osgn_q,
    uint64_t *od3, uint64_t *or_, int *osgn_r, uint64_t *osh, int *osgn_sh, int *osc
) {
    const BigDict *d = (const BigDict *)p_local;
    const BigDict *u = (const BigDict *)p_univ;
    if (!d || !d->p2_vals || d->n_p2 == 0U || K <= 0 || tgt < (1ULL << 20)) return 0;
    if (K > 32) K = 32;
    BidirHit hits[32];
    int nh = 0, wh = 0;

    /* Channel 1: T' = T +- sh probed directly against sorted P2 (2-factor + shift) */
    for (int si = 0; si < n_sh; si++) {
        uint64_t shv = shifts[si];
        int csh = shift_costs[si];
        for (int pass = 0; pass < 2; pass++) {
            if (shv == 0ULL && pass > 0) break;
            uint64_t t2;
            uint8_t ssh;
            if (shv == 0ULL) {
                t2 = tgt; ssh = 2;
            } else if (pass == 0) {
                if (tgt <= shv + (1ULL << 18)) continue;
                t2 = tgt - shv; ssh = 1; /* t2 + shv = tgt */
            } else {
                if (shv > vl - tgt) continue;
                t2 = tgt + shv; ssh = 0; /* t2 - shv = tgt */
            }
            uint32_t pos = p2_lower_bound(d, t2);
            for (int off = -2; off <= 1; off++) {
                int64_t idx = (int64_t)pos + off;
                if (idx < 0 || idx >= (int64_t)d->n_p2) continue;
                uint64_t pv = d->p2_vals[idx];
                uint16_t ri = d->p2_ri[idx], rj = d->p2_rj[idx];
                uint64_t gq = (t2 >= pv) ? (t2 - pv) : (pv - t2);
                if (gq >= (1ULL << 25)) {
                    int has_gq = (gq < (1ULL << 38) && bd_find_bloom(d, gq) >= 0)
                              || (u && gq < (1ULL << 44) && bd_find_bloom(u, gq) >= 0);
                    if (!has_gq) continue;
                }
                uint8_t sgq = (t2 >= pv) ? 1 : 0;
                int gcost = bidir_gap_cost(d, u, act_vals, n_act, gq);
                int p2c = (int)d->cheap_div_cost[ri] + (int)d->cheap_div_cost[rj] + 1;
                int sc = p2c + csh + (shv ? 1 : 0) + (gq ? (gcost + 1) : 0);
                BidirHit h = {
                    d->scan_vals[d->cheap_div_idx[ri]], d->scan_vals[d->cheap_div_idx[rj]],
                    pv, gq, 1ULL, 0ULL, shv, sc, sgq, 1, ssh
                };
                bidir_push(hits, &nh, &wh, K, &h);
            }
        }
    }

    /* Channel 2: 3-Factor (d1*d2 +- gq) * d3 +- r on T (and small active/seed shifts if >= 42b) */
    uint32_t n_divs = d->n_cheap_div < (uint32_t)max_divs_try ? d->n_cheap_div : (uint32_t)max_divs_try;
    int max_sh_3f = (bl64(tgt) >= 42) ? (n_sh < 5 ? n_sh : 5) : 1;

    for (int si = 0; si < max_sh_3f; si++) {
        uint64_t shv = shifts[si];
        int csh = shift_costs[si];
        uint32_t lim_divs = (si == 0) ? n_divs : (n_divs < 450U ? n_divs : 450U);
        int max_act_divs = (si == 0) ? n_act : 0;

        for (int pass = 0; pass < 2; pass++) {
            if (shv == 0ULL && pass > 0) break;
            uint64_t t2;
            uint8_t ssh;
            if (shv == 0ULL) {
                t2 = tgt; ssh = 2;
            } else if (pass == 0) {
                if (tgt <= shv + (1ULL << 26)) continue;
                t2 = tgt - shv; ssh = 1;
            } else {
                if (shv > vl - tgt) continue;
                t2 = tgt + shv; ssh = 0;
            }

            for (int di = 0; di < (int)lim_divs + max_act_divs; di++) {
                uint64_t d3;
                int cd3;
                if (di < max_act_divs) {
                    d3 = act_vals[di];
                    cd3 = 0;
                } else {
                    uint32_t sidx = d->cheap_div_idx[di - max_act_divs];
                    d3 = d->scan_vals[sidx];
                    cd3 = (int)d->scan_costs[sidx];
                }
                if (d3 < 16ULL || d3 >= t2) continue;

                uint64_t q0 = t2 / d3;
                uint64_t r0 = t2 % d3;
                for (int rp = 0; rp < 2; rp++) {
                    uint64_t q, r;
                    uint8_t sgr;
                    if (rp == 0) {
                        q = q0; r = r0; sgr = 1;
                    } else {
                        if (r0 == 0ULL || (u128)d3 * (u128)(q0 + 1ULL) > (u128)vl) continue;
                        q = q0 + 1ULL; r = d3 - r0; sgr = 0;
                    }
                    if (q < (1ULL << 18)) continue;
                    if (r >= (1ULL << 22)) {
                        int has_r = (act_vals && n_act > 0 && act_bsearch_has(act_vals, n_act, r))
                                 || (r < (1ULL << 38) && bd_find_bloom(d, r) >= 0)
                                 || (u && r < (1ULL << 44) && bd_find_bloom(u, r) >= 0);
                        if (!has_r) continue;
                    }
                    int rc = bidir_gap_cost(d, u, act_vals, n_act, r);
                    uint32_t pos = p2_lower_bound(d, q);
                    for (int off = -1; off <= 0; off++) {
                        int64_t idx = (int64_t)pos + off;
                        if (idx < 0 || idx >= (int64_t)d->n_p2) continue;
                        uint64_t pv = d->p2_vals[idx];
                        uint16_t ri = d->p2_ri[idx], rj = d->p2_rj[idx];
                        uint64_t gq = (q >= pv) ? (q - pv) : (pv - q);
                        if (gq >= (1ULL << 22)) {
                            int has_gq = (act_vals && n_act > 0 && act_bsearch_has(act_vals, n_act, gq))
                                      || (gq < (1ULL << 38) && bd_find_bloom(d, gq) >= 0)
                                      || (u && gq < (1ULL << 44) && bd_find_bloom(u, gq) >= 0);
                            if (!has_gq) continue;
                        }
                        uint8_t sgq = (q >= pv) ? 1 : 0;
                        int gcq = bidir_gap_cost(d, u, act_vals, n_act, gq);
                        int p2c = (int)d->cheap_div_cost[ri] + (int)d->cheap_div_cost[rj] + 1;
                        int sc = p2c + cd3 + csh + (shv ? 1 : 0) + 1
                               + (gq ? (gcq + 1) : 0) + (r ? (rc + 1) : 0);
                        BidirHit h = {
                            d->scan_vals[d->cheap_div_idx[ri]], d->scan_vals[d->cheap_div_idx[rj]],
                            pv, gq, d3, r, shv, sc, sgq, sgr, ssh
                        };
                        bidir_push(hits, &nh, &wh, K, &h);
                    }
                }
            }
        }
    }

    for (int i = 1; i < nh; i++) {
        BidirHit kv = hits[i];
        int j = i - 1;
        while (j >= 0 && hits[j].sc > kv.sc) {
            hits[j + 1] = hits[j];
            j--;
        }
        hits[j + 1] = kv;
    }
    for (int i = 0; i < nh; i++) {
        od1[i] = hits[i].d1; od2[i] = hits[i].d2; opv[i] = hits[i].pv;
        ogq[i] = hits[i].gq; osgn_q[i] = (int)hits[i].sgn_q;
        od3[i] = hits[i].d3; or_[i] = hits[i].r; osgn_r[i] = (int)hits[i].sgn_r;
        osh[i] = hits[i].sh; osgn_sh[i] = (int)hits[i].sgn_sh;
        osc[i] = hits[i].sc;
    }
    return nh;
}

typedef struct { uint64_t q; uint16_t tid; uint8_t rbl; } HubCand;
static int cmp_hub_cand(const void *a, const void *b) {
    const HubCand *pa = (const HubCand *)a, *pb = (const HubCand *)b;
    if (pa->q != pb->q) return (pa->q < pb->q) ? -1 : 1;
    return (pa->tid < pb->tid) ? -1 : (pa->tid > pb->tid) ? 1 : 0;
}
typedef struct { uint64_t q; int32_t score; } HubOut;
static int cmp_hub_out(const void *a, const void *b) {
    const HubOut *pa = (const HubOut *)a, *pb = (const HubOut *)b;
    return (pa->score > pb->score) ? -1 : (pa->score < pb->score) ? 1 : 0;
}

/* Discover shared multi-target backward quotient hubs q appearing across >= 2 targets. */
EXPORT int fe_bidir_hubs(
    void *p_local, const uint64_t *targets, int n_tgts, int max_divs, int K, uint64_t *out_hubs
) {
    const BigDict *d = (const BigDict *)p_local;
    if (!d || !d->cheap_div_idx || d->n_cheap_div == 0U || n_tgts < 2 || K <= 0) return 0;
    if (K > 16) K = 16;
    uint32_t nd = d->n_cheap_div < (uint32_t)max_divs ? d->n_cheap_div : (uint32_t)max_divs;
    uint32_t cap = 65536U;
    HubCand *cands = (HubCand *)malloc((size_t)cap * sizeof(HubCand));
    if (!cands) return 0;

    uint32_t nc = 0U;
    u128 vl128 = (u128)d->vl;
    for (uint32_t di = 0U; di < nd && nc < cap; di++) {
        uint64_t dv = d->scan_vals[d->cheap_div_idx[di]];
        if (dv < 8ULL) continue;
        for (int ti = 0; ti < n_tgts && nc < cap; ti++) {
            uint64_t tv = targets[ti];
            if (tv < (1ULL << 24) || dv >= tv) continue;
            uint64_t q = (tv + (dv >> 1)) / dv;
            if (q < (1ULL << 16) || (u128)q * (u128)dv > vl128) continue;
            uint64_t prod = q * dv;
            uint64_t r = (tv >= prod) ? (tv - prod) : (prod - tv);
            int rbl = bl64(r);
            if (rbl <= 22 || (r < (1ULL << 34) && bd_find(d, r) >= 0)) {
                cands[nc++] = (HubCand){q, (uint16_t)ti, (uint8_t)rbl};
            }
        }
    }
    if (nc < 2U) { free(cands); return 0; }
    qsort(cands, nc, sizeof(HubCand), cmp_hub_cand);

    HubOut *outs = (HubOut *)malloc((size_t)nc * sizeof(HubOut));
    if (!outs) { free(cands); return 0; }
    uint32_t no = 0U;
    uint32_t i = 0U;
    while (i < nc) {
        uint64_t qv = cands[i].q;
        uint32_t j = i + 1U;
        while (j < nc && cands[j].q == qv) j++;
        if (j - i >= 2U) {
            int n_uniq = 0;
            int sum_rbl = 0;
            uint16_t prev_tid = 0xFFFFU;
            for (uint32_t k = i; k < j; k++) {
                if (cands[k].tid != prev_tid) {
                    n_uniq++;
                    sum_rbl += (int)cands[k].rbl;
                    prev_tid = cands[k].tid;
                }
            }
            if (n_uniq >= 2) {
                int qbl = bl64(qv);
                int near_p2 = 0;
                if (d->p2_vals && d->n_p2 > 0U) {
                    uint32_t pos = p2_lower_bound(d, qv);
                    if (pos < d->n_p2 && (d->p2_vals[pos] - qv) < (1ULL << 18)) near_p2 = 1;
                    else if (pos > 0U && (qv - d->p2_vals[pos - 1U]) < (1ULL << 18)) near_p2 = 1;
                }
                int sc = n_uniq * qbl - (sum_rbl / 2) + (near_p2 ? 16 : 0) + (bd_find(d, qv) >= 0 ? 12 : 0);
                outs[no++] = (HubOut){qv, sc};
            }
        }
        i = j;
    }
    free(cands);
    if (no == 0U) { free(outs); return 0; }
    qsort(outs, no, sizeof(HubOut), cmp_hub_out);
    int out_n = (int)(no < (uint32_t)K ? no : (uint32_t)K);
    for (int k = 0; k < out_n; k++) out_hubs[k] = outs[k].q;
    free(outs);
    return out_n;
}

/* ---------------------------------------------------------------------------
 * Phase 5: C99 Multi-Layer Pruned Bidirectional BFS Tree & Steiner Forest
 * --------------------------------------------------------------------------- */

#define DB_KIND_MUL_REM 1
#define DB_KIND_SQ_REM  2
#define DB_KIND_SHIFT   3
#define DB_MAX_DEPTH    5
#define DB_STEP_STRIDE  7

typedef struct {
    int32_t parent_idx;
    uint64_t val;
    uint64_t mul_d;
    uint64_t rem_r;
    uint8_t  op_kind;
    uint8_t  sgn;
    uint8_t  g_ops;
    uint8_t  depth;
} DBNode;

typedef struct {
    int32_t node_idx;
    uint64_t leaf_val;
    uint64_t p2_d1, p2_d2, p2_gq;
    uint8_t  p2_sgn;
    int32_t  sc;
    uint8_t  nsteps;
    uint8_t  extra_sq; /* 0=none, 1=isqrt_rem, 2=act_mul_rem */
    uint64_t sq_sv, sq_dr;
    uint8_t  sq_sgn;
} DBHit;

typedef struct {
    int32_t  parent_idx;
    uint64_t val;
    uint64_t mul_d;
    uint64_t rem_r;
    uint8_t  op_kind;
    uint8_t  sgn;
    uint8_t  g_ops;
    int32_t  rank_sc;
} DBCand;

static int cmp_db_cand(const void *a, const void *b) {
    const DBCand *ca = (const DBCand *)a, *cb = (const DBCand *)b;
    if (ca->rank_sc != cb->rank_sc) return (ca->rank_sc < cb->rank_sc) ? -1 : 1;
    if (ca->g_ops != cb->g_ops) return (ca->g_ops < cb->g_ops) ? -1 : 1;
    return (ca->val < cb->val) ? -1 : (ca->val > cb->val) ? 1 : 0;
}

typedef struct { uint64_t v; uint8_t c; } DBMul;
static int cmp_db_mul(const void *a, const void *b) {
    const DBMul *ma = (const DBMul *)a, *mb = (const DBMul *)b;
    if (ma->c != mb->c) return (ma->c < mb->c) ? -1 : 1;
    return (ma->v < mb->v) ? -1 : (ma->v > mb->v) ? 1 : 0;
}

static inline void db_push_hit(DBHit *hits, int *nh, int *wh, int K, const DBHit *h) {
    for (int i = 0; i < *nh; i++) {
        if (hits[i].leaf_val == h->leaf_val && hits[i].node_idx == h->node_idx &&
            hits[i].p2_d1 == h->p2_d1 && hits[i].extra_sq == h->extra_sq &&
            hits[i].sq_sv == h->sq_sv) {
            if (h->sc < hits[i].sc) {
                hits[i] = *h;
                *wh = 0;
                for (int j = 1; j < *nh; j++) if (hits[j].sc > hits[*wh].sc) *wh = j;
            }
            return;
        }
    }
    if (*nh < K) {
        hits[*nh] = *h;
        if (hits[*nh].sc > hits[*wh].sc) *wh = *nh;
        (*nh)++;
    } else if (h->sc < hits[*wh].sc) {
        hits[*wh] = *h;
        *wh = 0;
        for (int j = 1; j < *nh; j++) if (hits[j].sc > hits[*wh].sc) *wh = j;
    }
}

static inline int db_marg_cost(uint64_t x, int tree_c) {
    if (x <= 1ULL) return 0;
    int est = (x <= 64ULL) ? 2 : (bl64(x) / 3 + 2);
    return (tree_c < est) ? tree_c : est;
}

static inline int db_rem_cost_fast(
    const BigDict *d, const BigDict *u, const uint64_t *act, int n_act, uint64_t r, int max_c
) {
    if (r == 0ULL) return 0;
    if (act && n_act > 0 && r >= act[0] && r <= act[n_act - 1] && act_bsearch_has(act, n_act, r)) return 0;
    if (r < (1ULL << 36) && bd_bloom_may_have(d, r)) {
        int32_t id = bd_find(d, r);
        if (id >= 0) {
            int c = db_marg_cost(r, (int)meta_cost(d->meta[id]));
            return (c <= max_c) ? c : -1;
        }
    }
    if (u && r < (1ULL << 42) && bd_bloom_may_have(u, r)) {
        int32_t iu = bd_find(u, r);
        if (iu >= 0) {
            int c = db_marg_cost(r, (int)meta_cost(u->meta[iu]) + 2);
            return (c <= max_c) ? c : -1;
        }
    }
    if (r <= 1024ULL && max_c >= 6) return bl64(r) / 2 + 2;
    return -1;
}

static void db_ensure_pools(BigDict *d) {
    if (!d || (d->db_m1 && d->db_m2)) return;
    if (!d->db_m1) {
        /* Collect lowest-cost multipliers <= 4096 prioritizing cheapest cost tiers first */
        DBMul *m1 = (DBMul *)malloc(512U * sizeof(DBMul));
        if (m1) {
            int nm1 = 0;
            if (d->scan_vals && d->n_scan > 0U) {
                for (int tier = 0; tier <= 11 && nm1 < 512; tier++) {
                    for (uint32_t i = 0U; i < d->n_scan && d->scan_vals[i] <= 4096ULL && nm1 < 512; i++) {
                        uint64_t v = d->scan_vals[i];
                        int raw_c = (int)d->scan_costs[i];
                        int keep_tier = (tier == 0) ? (raw_c <= 5) : (tier <= 11 && raw_c == tier);
                        if (keep_tier && v >= 2ULL && (raw_c <= 11 || v <= 64ULL)) {
                            if (tier > 0 || raw_c <= 5) {
                                int mc = db_marg_cost(v, raw_c);
                                int dup = 0;
                                for (int k = 0; k < nm1; k++) { if (m1[k].v == v) { dup = 1; break; } }
                                if (!dup) m1[nm1++] = (DBMul){v, (uint8_t)mc};
                            }
                        }
                    }
                    if (tier == 0) tier = 5;
                }
            }
            if (nm1 > 1) qsort(m1, (size_t)nm1, sizeof(DBMul), cmp_db_mul);
            if (nm1 > 440) nm1 = 440;
            d->db_m1 = m1;
            d->db_nm1 = nm1;
        }
    }
    if (!d->db_m2) {
        DBMul *m2 = (DBMul *)malloc(2400U * sizeof(DBMul));
        if (m2) {
            int nm2 = 0;
            if (d->scan_vals && d->n_scan > 0U) {
                const uint64_t ranges[4][2] = {
                    {4097ULL, 1ULL << 16},
                    {1ULL << 16, 1ULL << 20},
                    {1ULL << 20, 1ULL << 23},
                    {1ULL << 23, 1ULL << 27},
                };
                const int quotas[4] = {500, 650, 600, 420};
                for (int ri = 0; ri < 4 && nm2 < 2180; ri++) {
                    uint64_t rlo = ranges[ri][0], rhi = ranges[ri][1];
                    uint32_t lo2 = 0U, hi2 = d->n_scan;
                    while (lo2 < hi2) {
                        uint32_t mid = lo2 + ((hi2 - lo2) >> 1);
                        if (d->scan_vals[mid] < rlo) lo2 = mid + 1U;
                        else hi2 = mid;
                    }
                    uint32_t e2 = lo2, hi3 = d->n_scan;
                    while (e2 < hi3) {
                        uint32_t mid = e2 + ((hi3 - e2) >> 1);
                        if (d->scan_vals[mid] < rhi) e2 = mid + 1U;
                        else hi3 = mid;
                    }
                    if (e2 <= lo2) continue;
                    uint32_t span = e2 - lo2;
                    int q_got = 0, q_cap = quotas[ri];
                    /* Pass 1: ALWAYS capture ultra-cheap multipliers (cost <= 7) across the full band */
                    for (uint32_t i = lo2; i < e2 && q_got < q_cap && nm2 < 2180; i++) {
                        int rc = (int)d->scan_costs[i];
                        if (rc <= 7) {
                            m2[nm2++] = (DBMul){d->scan_vals[i], (uint8_t)db_marg_cost(d->scan_vals[i], rc)};
                            q_got++;
                        }
                    }
                    /* Pass 2: Strided sampling across cost 8..9 so coverage spans the whole bit range */
                    if (q_got < q_cap && nm2 < 2180) {
                        uint32_t step = (span > 2400U) ? (span / 2400U) : 1U;
                        for (uint32_t i = lo2; i < e2 && q_got < q_cap && nm2 < 2180; i += step) {
                            int rc = (int)d->scan_costs[i];
                            if (rc > 7 && rc <= 9) {
                                m2[nm2++] = (DBMul){d->scan_vals[i], (uint8_t)db_marg_cost(d->scan_vals[i], rc)};
                                q_got++;
                            }
                        }
                    }
                    /* Pass 3: Backfill cost 10..12 if band underfilled */
                    if (q_got < q_cap && nm2 < 2180) {
                        uint32_t step = (span > 2000U) ? (span / 2000U) : 1U;
                        for (uint32_t i = lo2; i < e2 && q_got < q_cap && nm2 < 2180; i += step) {
                            int rc = (int)d->scan_costs[i];
                            if (rc > 9 && rc <= 12) {
                                m2[nm2++] = (DBMul){d->scan_vals[i], (uint8_t)db_marg_cost(d->scan_vals[i], rc)};
                                q_got++;
                            }
                        }
                    }
                }
            }
            if (d->cheap_div_idx && d->n_cheap_div > 0U) {
                for (uint32_t i = 0U; i < d->n_cheap_div && nm2 < 2400; i++) {
                    uint32_t si = d->cheap_div_idx[i];
                    uint64_t v = d->scan_vals[si];
                    if (v >= (1ULL << 27) && d->scan_costs[si] <= 11U) {
                        m2[nm2++] = (DBMul){v, (uint8_t)db_marg_cost(v, (int)d->scan_costs[si])};
                    }
                }
            }
            if (nm2 > 1) qsort(m2, (size_t)nm2, sizeof(DBMul), cmp_db_mul);
            d->db_m2 = m2;
            d->db_nm2 = nm2;
        }
    }
}

static void db_try_terminate(
    const BigDict *d, const BigDict *u, const uint64_t *act, int n_act, uint64_t vl,
    int32_t node_idx, uint64_t val, uint8_t g, uint8_t depth,
    DBHit *hits, int *nh, int *wh, int K, int *best_sc
) {
    if (act && n_act > 0 && act_bsearch_has(act, n_act, val)) {
        int sc = (int)g;
        if (sc < *best_sc) *best_sc = sc;
        DBHit h = {node_idx, val, 0ULL, 0ULL, 0ULL, 1, sc, depth, 0, 0ULL, 0ULL, 1};
        db_push_hit(hits, nh, wh, K, &h);
        return;
    }
    int dc_raw = lookup_cost_both(d, u, val);
    if (dc_raw >= 0) {
        int dc = db_marg_cost(val, dc_raw);
        int sc = (int)g + dc;
        if (sc < *best_sc) *best_sc = sc;
        DBHit h = {node_idx, val, 0ULL, 0ULL, 0ULL, 1, sc, depth, 0, 0ULL, 0ULL, 1};
        db_push_hit(hits, nh, wh, K, &h);
    }
    if (d->p2_vals && d->n_p2 > 0U && val >= (1ULL << 18)) {
        uint32_t pos = p2_lower_bound(d, val);
        for (int off = -4; off <= 3; off++) {
            int64_t idx = (int64_t)pos + off;
            if (idx < 0 || idx >= (int64_t)d->n_p2) continue;
            uint64_t pv = d->p2_vals[idx];
            uint16_t ri = d->p2_ri[idx], rj = d->p2_rj[idx];
            uint64_t gq = (val >= pv) ? (val - pv) : (pv - val);
            uint8_t sgq = (val >= pv) ? 1 : 0;
            int gc = -1;
            if (gq == 0ULL) gc = 0;
            else if (act && n_act > 0 && act_bsearch_has(act, n_act, gq)) gc = 1;
            else {
                int lc = lookup_cost_both(d, u, gq);
                if (lc >= 0) gc = db_marg_cost(gq, lc) + 1;
                else if (gq <= 256ULL) gc = bl64(gq) / 2 + 3;
            }
            if (gc >= 0) {
                int p2c = (int)d->cheap_div_cost[ri] + (int)d->cheap_div_cost[rj] + 1;
                int p2m = db_marg_cost(pv, p2c);
                int sc = (int)g + p2m + (gq ? gc : 0);
                if (sc < *best_sc) *best_sc = sc;
                DBHit h = {
                    node_idx, val,
                    d->scan_vals[d->cheap_div_idx[ri]], d->scan_vals[d->cheap_div_idx[rj]], gq, sgq,
                    sc, depth, 0, 0ULL, 0ULL, 1
                };
                db_push_hit(hits, nh, wh, K, &h);
            }
        }
    }
    /* ActP2 Meet-in-the-Middle: val = act[ai] * q +- rem where q in active / D / U */
    if (act && n_act > 0 && val >= 200ULL && (depth <= 2 || *best_sc == 9999 || (int)g + 3 < *best_sc)) {
        int lim_sc = (*best_sc < 9999) ? (*best_sc + 1) : 9999;
        uint64_t act_lo = act[0], act_hi = act[n_act - 1];
        if ((int)g + 1 < lim_sc && (depth <= 3 || (int)g + 2 <= lim_sc)) {
            for (int ai = 0; ai < n_act; ai++) {
                uint64_t a = act[ai];
                if (a <= 2ULL || a >= val || (a & (a - 1ULL)) == 0ULL) continue;
                uint64_t q = val / a, r = val % a;
                uint64_t half_a = a >> 1;
                uint64_t r_lim = (half_a < 64ULL) ? half_a : 64ULL;
                if (q >= 2ULL && (r <= r_lim ||
                    bd_bloom_may_have(d, r) ||
                    (u && r < (1ULL << 42) && bd_bloom_may_have(u, r)) ||
                    (r >= act_lo && r <= act_hi && act_bsearch_has(act, n_act, r)))) {
                    int qc = (q >= act_lo && q <= act_hi && act_bsearch_has(act, n_act, q)) ? 0 : lookup_cost_both(d, u, q);
                    if (qc >= 0) {
                        int rc0 = db_rem_cost_fast(d, u, act, n_act, r, 6);
                        if (rc0 >= 0) {
                            int sc = (int)g + db_marg_cost(q, qc) + 1 + (r ? (rc0 + 1) : 0);
                            if (sc < *best_sc) *best_sc = sc;
                            DBHit h = {
                                node_idx, q, 0ULL, 0ULL, 0ULL, 1,
                                sc, (uint8_t)(depth + 1U), 2, a, r, 1
                            };
                            db_push_hit(hits, nh, wh, K, &h);
                        }
                    }
                }
                if (r > 0ULL && (u128)a * (u128)(q + 1ULL) <= (u128)vl) {
                    uint64_t r2 = a - r, qp = q + 1ULL;
                    if (r2 <= r_lim ||
                        bd_bloom_may_have(d, r2) ||
                        (u && r2 < (1ULL << 42) && bd_bloom_may_have(u, r2)) ||
                        (r2 >= act_lo && r2 <= act_hi && act_bsearch_has(act, n_act, r2))) {
                        int qc = (qp >= act_lo && qp <= act_hi && act_bsearch_has(act, n_act, qp)) ? 0 : lookup_cost_both(d, u, qp);
                        if (qc >= 0) {
                            int rc1 = db_rem_cost_fast(d, u, act, n_act, r2, 6);
                            if (rc1 >= 0) {
                                int sc = (int)g + db_marg_cost(qp, qc) + 1 + rc1 + 1;
                                if (sc < *best_sc) *best_sc = sc;
                                DBHit h = {
                                    node_idx, qp, 0ULL, 0ULL, 0ULL, 1,
                                    sc, (uint8_t)(depth + 1U), 2, a, r2, 0
                                };
                                db_push_hit(hits, nh, wh, K, &h);
                            }
                        }
                    }
                }
            }
        }
    }
    if (val >= 16ULL) {
        uint64_t s0 = vb_isqrt64(val);
        for (uint64_t sv = s0; sv <= s0 + 1ULL; sv++) {
            if (sv < 2ULL || (u128)sv * (u128)sv > (u128)vl) continue;
            uint64_t sq = sv * sv;
            uint64_t dr = (val >= sq) ? (val - sq) : (sq - val);
            int drc = db_rem_cost_fast(d, u, act, n_act, dr, 8);
            if (drc < 0) continue;
            int cs = (act && n_act > 0 && act_bsearch_has(act, n_act, sv)) ? 0 : lookup_cost_both(d, u, sv);
            if (cs >= 0) {
                int sc = (int)g + 1 + (dr ? (drc + 1) : 0) + db_marg_cost(sv, cs);
                if (sc < *best_sc) *best_sc = sc;
                DBHit h = {
                    node_idx, sv, 0ULL, 0ULL, 0ULL, 1,
                    sc, (uint8_t)(depth + 1U), 1, sv, dr, (uint8_t)(val >= sq ? 1 : 0)
                };
                db_push_hit(hits, nh, wh, K, &h);
            }
        }
    }
}

/*
 * Deep Multi-Layer Pruned Bidirectional BFS Tree v2 (depth 0..max_depth <= 5):
 * Uses prebuilt M1/M2 pools, ActP2 meet-in-the-middle, Bloom-backed lookups,
 * and 60/40 score + min-bitlength diversity beam selection.
 */
EXPORT int fe_deep_bidir(
    void *p_local, void *p_univ, uint64_t tgt, uint64_t vl,
    const uint64_t *act_vals, int n_act,
    int beam_w, int max_depth, int K,
    uint64_t *out_leaf, int32_t *out_sc, int32_t *out_nsteps,
    uint8_t *out_kind, uint8_t *out_sgn,
    uint64_t *out_mul, uint64_t *out_rem, uint64_t *out_parent,
    uint64_t *out_p2_d1, uint64_t *out_p2_d2, uint64_t *out_p2_gq, int *out_p2_sgn
) {
    BigDict *d = (BigDict *)p_local;
    const BigDict *u = (const BigDict *)p_univ;
    if (!d || tgt <= 100ULL || tgt > vl || K <= 0) return 0;
    if (beam_w <= 0) beam_w = 72;
    if (beam_w > 96) beam_w = 96;
    if (max_depth <= 0) max_depth = 5;
    if (max_depth > DB_MAX_DEPTH) max_depth = DB_MAX_DEPTH;
    if (K > 16) K = 16;

    db_ensure_pools(d);
    const DBMul *m1 = (const DBMul *)d->db_m1;
    const DBMul *m2 = (const DBMul *)d->db_m2;
    int nm1 = d->db_nm1;
    int nm2 = d->db_nm2;

    enum { ARENA_CAP = 4096, HT_SZ = 16384, CAND_CAP = 12288, CS_SZ = 16384 };
    DBNode *arena = (DBNode *)malloc((size_t)ARENA_CAP * sizeof(DBNode));
    int32_t *ht_idx = (int32_t *)malloc((size_t)HT_SZ * sizeof(int32_t));
    DBCand *cands = (DBCand *)malloc((size_t)CAND_CAP * sizeof(DBCand));
    uint64_t *cs_vals = (uint64_t *)malloc((size_t)CS_SZ * sizeof(uint64_t));
    int32_t *cs_cidx = (int32_t *)malloc((size_t)CS_SZ * sizeof(int32_t));
    if (!arena || !ht_idx || !cands || !cs_vals || !cs_cidx) {
        free(arena); free(ht_idx); free(cands); free(cs_vals); free(cs_cidx);
        return 0;
    }
    memset(ht_idx, 0xFF, (size_t)HT_SZ * sizeof(int32_t));

    int32_t cur_beam[96], nxt_beam[96];
    int n_cur = 1, n_arena = 1;
    arena[0] = (DBNode){-1, tgt, 0ULL, 0ULL, 0, 1, 0, 0};
    cur_beam[0] = 0;
    uint32_t h0 = (uint32_t)hash64(tgt) & (HT_SZ - 1U);
    ht_idx[h0] = 0;

    DBHit hits[16];
    int nh = 0, wh = 0;
    int best_sc = 9999;

    db_try_terminate(d, u, act_vals, n_act, vl, 0, tgt, 0, 0, hits, &nh, &wh, K, &best_sc);

    for (int depth = 0; depth < max_depth && n_cur > 0; depth++) {
        int nc = 0;
        int cutoff = (best_sc < 9999) ? (best_sc + 1) : 9999;
        memset(cs_vals, 0, (size_t)CS_SZ * sizeof(uint64_t));

        #define ADD_CAND(PAR, NV, OPK, SGN, MULV, REMV, NG) do { \
            uint64_t _nv = (NV); \
            uint8_t _ng = (uint8_t)(NG); \
            if (_nv >= 2ULL && _nv < val && (int)_ng < cutoff) { \
                uint32_t _h = (uint32_t)hash64(_nv) & (HT_SZ - 1U); \
                int32_t _prev_best = 9999; \
                for (uint32_t _pr = 0U; _pr < HT_SZ; _pr++) { \
                    int32_t _ei = ht_idx[_h]; \
                    if (_ei < 0) break; \
                    if (arena[_ei].val == _nv) { _prev_best = (int32_t)arena[_ei].g_ops; break; } \
                    _h = (_h + 1U) & (HT_SZ - 1U); \
                } \
                if ((int32_t)_ng < _prev_best) { \
                    uint32_t _ch = (uint32_t)hash64(_nv) & (CS_SZ - 1U); \
                    int32_t _upd_ci = -1; \
                    int _skip_cur = 0; \
                    for (uint32_t _pr = 0U; _pr < 64U; _pr++) { \
                        uint64_t _cv = cs_vals[_ch]; \
                        if (_cv == 0ULL) { \
                            if (nc < CAND_CAP) { \
                                cs_vals[_ch] = _nv; \
                                cs_cidx[_ch] = nc; \
                                _upd_ci = nc++; \
                            } else { _skip_cur = 1; } \
                            break; \
                        } \
                        if (_cv == _nv) { \
                            int32_t _eci = cs_cidx[_ch]; \
                            if (_ng < cands[_eci].g_ops) { _upd_ci = _eci; } \
                            else { _skip_cur = 1; } \
                            break; \
                        } \
                        _ch = (_ch + 1U) & (CS_SZ - 1U); \
                    } \
                    if (!_skip_cur && (_upd_ci >= 0 || nc < CAND_CAP)) { \
                        int32_t _wci = (_upd_ci >= 0) ? _upd_ci : nc++; \
                        int32_t _est = (int32_t)_ng + ((bl64(_nv) * 3) >> 3); \
                        if (act_vals && n_act > 0 && act_bsearch_has(act_vals, n_act, _nv)) _est = (int32_t)_ng; \
                        cands[_wci] = (DBCand){(PAR), _nv, (MULV), (REMV), (uint8_t)(OPK), (uint8_t)(SGN), _ng, _est}; \
                    } \
                } \
            } \
        } while (0)

        for (int bi = 0; bi < n_cur; bi++) {
            int32_t ni = cur_beam[bi];
            uint64_t val = arena[ni].val;
            uint8_t g = arena[ni].g_ops;
            if ((int)g + 2 >= cutoff) continue;

            /* A. Active node divisors & bit-reducing active shifts (act_vals is sorted ascending) */
            for (int ai = 0; ai < n_act; ai++) {
                uint64_t a = act_vals[ai];
                if (a >= val) break;
                if (a <= 1ULL) continue;
                uint64_t q = val / a, r = val % a;
                if (q >= 2ULL) {
                    int rc0 = db_rem_cost_fast(d, u, act_vals, n_act, r, 7);
                    if (rc0 >= 0) ADD_CAND(ni, q, DB_KIND_MUL_REM, 1, a, r, g + 1 + (r ? (rc0 + 1) : 0));
                }
                if (r > 0ULL && (u128)a * (u128)(q + 1ULL) <= (u128)vl) {
                    uint64_t r2 = a - r;
                    int rc1 = db_rem_cost_fast(d, u, act_vals, n_act, r2, 7);
                    if (rc1 >= 0) ADD_CAND(ni, q + 1ULL, DB_KIND_MUL_REM, 0, a, r2, g + 1 + rc1 + 1);
                }
                if (bl64(val) >= 24 && a > (val >> 3)) {
                    uint64_t df = val - a;
                    if (bl64(df) <= bl64(val) - 2) {
                        ADD_CAND(ni, df, DB_KIND_SHIFT, 1, a, 0ULL, g + 1);
                    }
                }
            }

            /* B. Cheap small multipliers <= 4096 */
            if (m1 && nm1 > 0) {
                int nm1_lim = (depth <= 1 || bi < 32 || nm1 <= 256) ? nm1 : 256;
                for (int mi = 0; mi < nm1_lim; mi++) {
                    uint64_t m = m1[mi].v;
                    uint8_t cm = m1[mi].c;
                    if (m >= val || (int)g + (int)cm + 2 >= cutoff) continue;
                    uint64_t q = val / m, r = val % m;
                    if (q >= 2ULL) {
                        int rc0 = db_rem_cost_fast(d, u, act_vals, n_act, r, 6);
                        if (rc0 >= 0) ADD_CAND(ni, q, DB_KIND_MUL_REM, 1, m, r, g + cm + 1 + (r ? (rc0 + 1) : 0));
                    }
                    if (r > 0ULL && (u128)m * (u128)(q + 1ULL) <= (u128)vl) {
                        uint64_t r2 = m - r;
                        int rc1 = db_rem_cost_fast(d, u, act_vals, n_act, r2, 6);
                        if (rc1 >= 0) ADD_CAND(ni, q + 1ULL, DB_KIND_MUL_REM, 0, m, r2, g + cm + 1 + rc1 + 1);
                    }
                }
            }

            /* C. Balanced 13..30b cheap divisors filtered by active / <=512 / Bloom(D, U) */
            if (m2 && nm2 > 0 && val > (1ULL << 15) && (depth <= 1 || bi < 36)) {
                int m2_step = (depth == 0) ? 1 : ((depth == 1) ? 2 : 3);
                int nm2_lim = (depth == 0) ? nm2 : ((bi < 24) ? (nm2 < 1200 ? nm2 : 1200) : (nm2 < 650 ? nm2 : 650));
                uint64_t act_lo_c = (act_vals && n_act > 0) ? act_vals[0] : UINT64_MAX;
                uint64_t act_hi_c = (act_vals && n_act > 0) ? act_vals[n_act - 1] : 0ULL;
                for (int mi = 0; mi < nm2_lim; mi += m2_step) {
                    uint64_t m = m2[mi].v;
                    uint8_t cm = m2[mi].c;
                    if (m >= val || (int)g + (int)cm + 2 >= cutoff) continue;
                    uint64_t q = val / m, r = val % m;
                    if (q >= 2ULL && (r == 0ULL || r <= 512ULL ||
                        bd_bloom_may_have(d, r) ||
                        (u && r < (1ULL << 42) && bd_bloom_may_have(u, r)) ||
                        (act_vals && n_act > 0 && r >= act_lo_c && r <= act_hi_c && act_bsearch_has(act_vals, n_act, r)))) {
                        int rc0 = db_rem_cost_fast(d, u, act_vals, n_act, r, 7);
                        if (rc0 >= 0) ADD_CAND(ni, q, DB_KIND_MUL_REM, 1, m, r, g + cm + 1 + (r ? (rc0 + 1) : 0));
                    }
                    if (r > 0ULL && (u128)m * (u128)(q + 1ULL) <= (u128)vl) {
                        uint64_t r2 = m - r;
                        if (r2 <= 512ULL ||
                            bd_bloom_may_have(d, r2) ||
                            (u && r2 < (1ULL << 42) && bd_bloom_may_have(u, r2)) ||
                            (act_vals && n_act > 0 && r2 >= act_lo_c && r2 <= act_hi_c && act_bsearch_has(act_vals, n_act, r2))) {
                            int rc1 = db_rem_cost_fast(d, u, act_vals, n_act, r2, 7);
                            if (rc1 >= 0) ADD_CAND(ni, q + 1ULL, DB_KIND_MUL_REM, 0, m, r2, g + cm + 1 + rc1 + 1);
                        }
                    }
                }
            }

            /* D. Quadratic isqrt peel */
            if (val >= 256ULL) {
                uint64_t s0 = vb_isqrt64(val);
                for (uint64_t sv = s0; sv <= s0 + 1ULL; sv++) {
                    if (sv < 4ULL || (u128)sv * (u128)sv > (u128)vl) continue;
                    uint64_t sq = sv * sv;
                    uint64_t dr = (val >= sq) ? (val - sq) : (sq - val);
                    int drc = db_rem_cost_fast(d, u, act_vals, n_act, dr, 7);
                    if (drc >= 0) {
                        ADD_CAND(ni, sv, DB_KIND_SQ_REM, (val >= sq ? 1 : 0), sv, dr, g + 1 + (dr ? (drc + 1) : 0));
                    }
                }
            }
        }
        #undef ADD_CAND

        if (nc == 0) break;
        qsort(cands, (size_t)nc, sizeof(DBCand), cmp_db_cand);

        int n_nxt = 0;
        int n_score = (beam_w * 3) / 5;
        if (n_score < 1) n_score = beam_w;

        for (int ci = 0; ci < nc && n_nxt < n_score && n_arena < ARENA_CAP; ci++) {
            uint64_t v = cands[ci].val;
            uint32_t h = (uint32_t)hash64(v) & (HT_SZ - 1U);
            int dup_better = 0;
            for (uint32_t pr = 0U; pr < HT_SZ; pr++) {
                int32_t ei = ht_idx[h];
                if (ei < 0) break;
                if (arena[ei].val == v) {
                    if (cands[ci].g_ops >= arena[ei].g_ops) dup_better = 1;
                    break;
                }
                h = (h + 1U) & (HT_SZ - 1U);
            }
            cands[ci].op_kind |= 0x80U;
            if (dup_better) continue;

            int32_t new_i = n_arena++;
            arena[new_i] = (DBNode){
                cands[ci].parent_idx, v, cands[ci].mul_d, cands[ci].rem_r,
                (uint8_t)(cands[ci].op_kind & 0x7FU), cands[ci].sgn, cands[ci].g_ops, (uint8_t)(depth + 1)
            };
            if (ht_idx[h] < 0 || arena[ht_idx[h]].val == v) {
                ht_idx[h] = new_i;
            }
            nxt_beam[n_nxt++] = new_i;
            db_try_terminate(
                d, u, act_vals, n_act, vl, new_i, v, cands[ci].g_ops, (uint8_t)(depth + 1),
                hits, &nh, &wh, K, &best_sc
            );
        }

        if (n_nxt < beam_w && n_arena < ARENA_CAP) {
            int rem_c = 0;
            for (int ci = 0; ci < nc; ci++) {
                if ((cands[ci].op_kind & 0x80U) == 0U) {
                    cands[ci].rank_sc = (bl64(cands[ci].val) << 4) + ((int32_t)cands[ci].g_ops * 12);
                    cands[rem_c++] = cands[ci];
                }
            }
            if (rem_c > 0) {
                qsort(cands, (size_t)rem_c, sizeof(DBCand), cmp_db_cand);
                for (int ci = 0; ci < rem_c && n_nxt < beam_w && n_arena < ARENA_CAP; ci++) {
                    uint64_t v = cands[ci].val;
                    uint32_t h = (uint32_t)hash64(v) & (HT_SZ - 1U);
                    int dup_better = 0;
                    for (uint32_t pr = 0U; pr < HT_SZ; pr++) {
                        int32_t ei = ht_idx[h];
                        if (ei < 0) break;
                        if (arena[ei].val == v) {
                            if (cands[ci].g_ops >= arena[ei].g_ops) dup_better = 1;
                            break;
                        }
                        h = (h + 1U) & (HT_SZ - 1U);
                    }
                    if (dup_better) continue;

                    int32_t new_i = n_arena++;
                    arena[new_i] = (DBNode){
                        cands[ci].parent_idx, v, cands[ci].mul_d, cands[ci].rem_r,
                        (uint8_t)(cands[ci].op_kind & 0x7FU), cands[ci].sgn, cands[ci].g_ops, (uint8_t)(depth + 1)
                    };
                    if (ht_idx[h] < 0 || arena[ht_idx[h]].val == v) {
                        ht_idx[h] = new_i;
                    }
                    nxt_beam[n_nxt++] = new_i;
                    db_try_terminate(
                        d, u, act_vals, n_act, vl, new_i, v, cands[ci].g_ops, (uint8_t)(depth + 1),
                        hits, &nh, &wh, K, &best_sc
                    );
                }
            }
        }

        if (n_nxt == 0) break;
        memcpy(cur_beam, nxt_beam, (size_t)n_nxt * sizeof(int32_t));
        n_cur = n_nxt;
    }
    free(cs_vals); free(cs_cidx);

    /* Sort hits ascending by score */
    for (int i = 1; i < nh; i++) {
        DBHit kv = hits[i];
        int j = i - 1;
        while (j >= 0 && hits[j].sc > kv.sc) {
            hits[j + 1] = hits[j];
            j--;
        }
        hits[j + 1] = kv;
    }

    int out_k = 0;
    for (int hi = 0; hi < nh; hi++) {
        DBNode path_rev[DB_MAX_DEPTH + 1];
        int np = 0;
        int32_t cur_i = hits[hi].node_idx;
        while (cur_i > 0 && np < DB_MAX_DEPTH) {
            path_rev[np++] = arena[cur_i];
            cur_i = arena[cur_i].parent_idx;
        }
        int tot_st = np + (hits[hi].extra_sq ? 1 : 0);
        if (tot_st > DB_STEP_STRIDE) continue;

        out_leaf[out_k] = hits[hi].leaf_val;
        out_sc[out_k] = hits[hi].sc;
        out_nsteps[out_k] = tot_st;
        out_p2_d1[out_k] = hits[hi].p2_d1;
        out_p2_d2[out_k] = hits[hi].p2_d2;
        out_p2_gq[out_k] = hits[hi].p2_gq;
        out_p2_sgn[out_k] = (int)hits[hi].p2_sgn;

        int base = out_k * DB_STEP_STRIDE;
        int si = 0;
        if (hits[hi].extra_sq == 1) {
            uint64_t par_v = (hits[hi].node_idx >= 0) ? arena[hits[hi].node_idx].val : tgt;
            out_kind[base + si] = DB_KIND_SQ_REM;
            out_sgn[base + si] = hits[hi].sq_sgn;
            out_mul[base + si] = hits[hi].sq_sv;
            out_rem[base + si] = hits[hi].sq_dr;
            out_parent[base + si] = par_v;
            si++;
        } else if (hits[hi].extra_sq == 2) {
            uint64_t par_v = (hits[hi].node_idx >= 0) ? arena[hits[hi].node_idx].val : tgt;
            out_kind[base + si] = DB_KIND_MUL_REM;
            out_sgn[base + si] = hits[hi].sq_sgn;
            out_mul[base + si] = hits[hi].sq_sv;
            out_rem[base + si] = hits[hi].sq_dr;
            out_parent[base + si] = par_v;
            si++;
        }
        for (int p_i = 0; p_i < np; p_i++) {
            const DBNode *nd = &path_rev[p_i];
            uint64_t par_v = (nd->parent_idx >= 0) ? arena[nd->parent_idx].val : tgt;
            out_kind[base + si] = nd->op_kind;
            out_sgn[base + si] = nd->sgn;
            out_mul[base + si] = nd->mul_d;
            out_rem[base + si] = nd->rem_r;
            out_parent[base + si] = par_v;
            si++;
        }
        out_k++;
        if (out_k >= K) break;
    }

    free(arena); free(ht_idx); free(cands);
    return out_k;
}

typedef struct {
    uint64_t q;
    uint64_t d;
    uint64_t r;
    uint16_t tid;
    uint8_t  sgn;
    uint8_t  cost;
} StCand;

static int cmp_st_cand(const void *a, const void *b) {
    const StCand *pa = (const StCand *)a, *pb = (const StCand *)b;
    if (pa->q != pb->q) return (pa->q < pb->q) ? -1 : 1;
    if (pa->tid != pb->tid) return (pa->tid < pb->tid) ? -1 : 1;
    return (pa->cost < pb->cost) ? -1 : (pa->cost > pb->cost) ? 1 : 0;
}

typedef struct {
    uint64_t q1, d1, r1, q2, d2, r2;
    uint16_t t1, t2;
    uint8_t  s1, s2;
    int32_t  saving;
} StHit;

/*
 * Fast Multi-Target Backward-Forest Near-Bridge Discovery (`|q1 - q2| <= max_diff`):
 * Finds shared high-bit backward hubs & near-bridges across ALL target pairs cleanly in C99.
 */
EXPORT int fe_steiner_bridges(
    void *p_local, const uint64_t *targets, int n_tgts,
    int max_divs, uint64_t max_diff, int K,
    int *ot1, int *ot2,
    uint64_t *oq1, uint64_t *od1, uint64_t *or1, int *os1,
    uint64_t *oq2, uint64_t *od2, uint64_t *or2, int *os2,
    int32_t *osaving
) {
    const BigDict *d = (const BigDict *)p_local;
    if (!d || n_tgts < 2 || K <= 0) return 0;
    if (K > 32) K = 32;

    uint64_t *divs = (uint64_t *)malloc(1200U * sizeof(uint64_t));
    uint8_t *dcosts = (uint8_t *)malloc(1200U * sizeof(uint8_t));
    uint32_t cap = 131072U;
    StCand *cands = (StCand *)malloc((size_t)cap * sizeof(StCand));
    if (!divs || !dcosts || !cands) {
        free(divs); free(dcosts); free(cands);
        return 0;
    }

    int nd = 0;
    if (d->scan_vals && d->n_scan > 0U) {
        for (uint32_t i = 0U; i < d->n_scan && d->scan_vals[i] <= 4096ULL && nd < 600; i++) {
            uint64_t dv = d->scan_vals[i];
            int rc = (int)d->scan_costs[i];
            if (dv >= 2ULL && (rc <= 10 || dv <= 64ULL)) {
                divs[nd] = dv; dcosts[nd] = (uint8_t)db_marg_cost(dv, rc); nd++;
            }
        }
    }
    if (d->cheap_div_idx && d->n_cheap_div > 0U) {
        int lim = max_divs < 600 ? max_divs : 600;
        for (uint32_t i = 0U; i < d->n_cheap_div && nd < 600 + lim; i++) {
            uint32_t si = d->cheap_div_idx[i];
            uint64_t dv = d->scan_vals[si];
            if (dv > 4096ULL && dv <= 65536ULL && d->scan_costs[si] <= 11U) {
                divs[nd] = dv; dcosts[nd] = (uint8_t)db_marg_cost(dv, (int)d->scan_costs[si]); nd++;
            }
        }
    }
    if (nd == 0) { free(divs); free(dcosts); free(cands); return 0; }

    uint32_t nc = 0U;
    u128 vl128 = (u128)d->vl;
    for (int ti = 0; ti < n_tgts && nc < cap; ti++) {
        uint64_t tv = targets[ti];
        if (tv < (1ULL << 24)) continue;
        for (int di = 0; di < nd && nc < cap; di++) {
            uint64_t dv = divs[di];
            if (dv >= tv) continue;
            uint64_t q0 = tv / dv;
            uint64_t r0 = tv % dv;
            if (q0 >= (1ULL << 20)) {
                int cr0 = db_rem_cost_fast(d, NULL, NULL, 0, r0, 7);
                if (cr0 >= 0 && nc < cap) {
                    int tc = (int)dcosts[di] + (r0 ? (cr0 + 1) : 0) + 1;
                    cands[nc++] = (StCand){q0, dv, r0, (uint16_t)ti, 1, (uint8_t)(tc > 255 ? 255 : tc)};
                }
            }
            if (r0 > 0ULL && (u128)dv * (u128)(q0 + 1ULL) <= vl128 && nc < cap) {
                uint64_t q1 = q0 + 1ULL;
                uint64_t r1 = dv - r0;
                if (q1 >= (1ULL << 20)) {
                    int cr1 = db_rem_cost_fast(d, NULL, NULL, 0, r1, 7);
                    if (cr1 >= 0) {
                        int tc = (int)dcosts[di] + cr1 + 2;
                        cands[nc++] = (StCand){q1, dv, r1, (uint16_t)ti, 0, (uint8_t)(tc > 255 ? 255 : tc)};
                    }
                }
            }
        }
    }
    free(divs); free(dcosts);
    if (nc < 2U) { free(cands); return 0; }
    qsort(cands, nc, sizeof(StCand), cmp_st_cand);

    StHit best_hits[32];
    int nh = 0, wh = 0;
    for (uint32_t i = 0U; i < nc; i++) {
        uint64_t q1 = cands[i].q;
        int qbl = bl64(q1);
        for (uint32_t j = i + 1U; j < nc && (cands[j].q - q1) <= max_diff; j++) {
            if (cands[j].tid == cands[i].tid) continue;
            uint64_t df = cands[j].q - q1;
            int df_c = 0;
            if (df > 0ULL) {
                int lc = bd_may_have_fast(d, df) ? lookup_cost_both(d, NULL, df) : -1;
                if (lc >= 0) df_c = db_marg_cost(df, lc) + 1;
                else if (df <= 256ULL) df_c = bl64(df) / 2 + 3;
                else continue;
            }
            /* Unbridged builds Q1 + Q2 (~2*(qbl/3+5)); bridged builds Q1 once + net branch diffs */
            int32_t sav = (qbl / 3 + 7) - (int32_t)cands[i].cost - (int32_t)cands[j].cost - df_c + 2;
            if (sav <= 0) continue;

            uint16_t u_t = (cands[i].tid < cands[j].tid) ? cands[i].tid : cands[j].tid;
            uint16_t v_t = (cands[i].tid < cands[j].tid) ? cands[j].tid : cands[i].tid;
            StHit h = {
                cands[i].q, cands[i].d, cands[i].r,
                cands[j].q, cands[j].d, cands[j].r,
                u_t, v_t, cands[i].sgn, cands[j].sgn, sav
            };
            /* Keep u_t->i, v_t->j aligned cleanly */
            if (cands[i].tid != u_t) {
                h.q1 = cands[j].q; h.d1 = cands[j].d; h.r1 = cands[j].r; h.s1 = cands[j].sgn;
                h.q2 = cands[i].q; h.d2 = cands[i].d; h.r2 = cands[i].r; h.s2 = cands[i].sgn;
            }
            int found_p = -1;
            for (int k = 0; k < nh; k++) {
                if (best_hits[k].t1 == h.t1 && best_hits[k].t2 == h.t2) { found_p = k; break; }
            }
            if (found_p >= 0) {
                if (h.saving > best_hits[found_p].saving) {
                    best_hits[found_p] = h;
                    wh = 0;
                    for (int k = 1; k < nh; k++) if (best_hits[k].saving < best_hits[wh].saving) wh = k;
                }
            } else if (nh < K) {
                best_hits[nh] = h;
                if (best_hits[nh].saving < best_hits[wh].saving) wh = nh;
                nh++;
            } else if (h.saving > best_hits[wh].saving) {
                best_hits[wh] = h;
                wh = 0;
                for (int k = 1; k < nh; k++) if (best_hits[k].saving < best_hits[wh].saving) wh = k;
            }
        }
    }
    free(cands);

    for (int i = 1; i < nh; i++) {
        StHit kv = best_hits[i];
        int j = i - 1;
        while (j >= 0 && best_hits[j].saving < kv.saving) {
            best_hits[j + 1] = best_hits[j];
            j--;
        }
        best_hits[j + 1] = kv;
    }
    for (int i = 0; i < nh; i++) {
        ot1[i] = (int)best_hits[i].t1; ot2[i] = (int)best_hits[i].t2;
        oq1[i] = best_hits[i].q1; od1[i] = best_hits[i].d1; or1[i] = best_hits[i].r1; os1[i] = (int)best_hits[i].s1;
        oq2[i] = best_hits[i].q2; od2[i] = best_hits[i].d2; or2[i] = best_hits[i].r2; os2[i] = (int)best_hits[i].s2;
        osaving[i] = best_hits[i].saving;
    }
    return nh;
}

typedef struct { uint64_t m; uint16_t tid; int16_t cost_est; uint8_t m_cost; } SharedMulHit;
static int cmp_sm_hit(const void *a, const void *b) {
    const SharedMulHit *pa = (const SharedMulHit *)a, *pb = (const SharedMulHit *)b;
    if (pa->m != pb->m) return (pa->m < pb->m) ? -1 : 1;
    if (pa->tid != pb->tid) return (pa->tid < pb->tid) ? -1 : 1;
    return (pa->cost_est < pb->cost_est) ? -1 : (pa->cost_est > pb->cost_est) ? 1 : 0;
}
typedef struct { uint64_t m; int32_t score; int16_t hits; } SharedMulOut;
static int cmp_sm_out(const void *a, const void *b) {
    const SharedMulOut *pa = (const SharedMulOut *)a, *pb = (const SharedMulOut *)b;
    if (pa->score != pb->score) return (pa->score > pb->score) ? -1 : 1;
    return (pa->hits > pb->hits) ? -1 : (pa->hits < pb->hits) ? 1 : 0;
}

/*
 * Stage F (M_shared): Discover 16..38b shared composite multipliers M in D_local
 * factoring >= 3 distinct targets `T_i = M * q_i +- r_i` with cheap (q_i, r_i).
 */
EXPORT int fe_find_shared_muls(
    void *p_local, const uint64_t *targets, int n_tgts, int K,
    uint64_t *out_muls, int32_t *out_hits, int32_t *out_scores
) {
    const BigDict *d = (const BigDict *)p_local;
    if (!d || !d->scan_vals || d->n_scan < 16U || n_tgts < 3 || K <= 0 || d->vl < (1ULL << 18)) return 0;
    if (K > 32) K = 32;

    uint32_t cap = 65536U;
    SharedMulHit *hits = (SharedMulHit *)malloc((size_t)cap * sizeof(SharedMulHit));
    if (!hits) return 0;
    uint32_t nh = 0U;
    u128 vl128 = (u128)d->vl;

    uint64_t tgts[64];
    int nt = 0;
    for (int i = 0; i < n_tgts && nt < 64; i++) {
        if (targets[i] >= (1ULL << 16)) tgts[nt++] = targets[i];
    }
    if (nt < 3) { free(hits); return 0; }
    for (int i = 1; i < nt; i++) {
        uint64_t kv = tgts[i];
        int j = i - 1;
        while (j >= 0 && tgts[j] < kv) { tgts[j + 1] = tgts[j]; j--; }
        tgts[j + 1] = kv;
    }

    int min_mbl = (bl64(d->vl) >= 42) ? 18 : 16;
    uint64_t lo_m_val = 1ULL << (min_mbl - 1);
    uint32_t lo_m = vals_lower_bound(d->scan_vals, d->n_scan, d->scan_lut, lo_m_val);
    uint64_t hi_m_lim = (d->vl < (1ULL << 50)) ? d->vl : (1ULL << 50);
    uint32_t hi_m = (hi_m_lim < UINT64_MAX)
        ? vals_lower_bound(d->scan_vals, d->n_scan, d->scan_lut, hi_m_lim + 1ULL)
        : d->n_scan;

    /* Channel A: exact neighborhood lookup M ~ T_i / q for cheap <=22b q via scan_lut */
    uint32_t hi_q = vals_lower_bound(d->scan_vals, d->n_scan, d->scan_lut, (1ULL << 22) + 1ULL);
    uint32_t q_idxs[2400];
    int nq = 0;
    for (uint8_t tc = 0U; tc <= 8U && nq < 2400; tc++) {
        for (uint32_t i = 0U; i < hi_q && nq < 2400; i++) {
            if (d->scan_costs[i] == tc && d->scan_vals[i] >= 2ULL) {
                q_idxs[nq++] = i;
            }
        }
    }
    for (int qi = 0; qi < nq && nh < cap; qi++) {
        uint32_t q_sidx = q_idxs[qi];
        uint64_t qv = d->scan_vals[q_sidx];
        int qc = (int)d->scan_costs[q_sidx];
        for (int ti = 0; ti < nt && nh < cap; ti++) {
            uint64_t tv = tgts[ti];
            if (qv >= (tv >> (min_mbl - 1))) continue;
            uint64_t m_est = (tv + (qv >> 1)) / qv;
            if (m_est < lo_m_val || m_est > hi_m_lim) continue;
            uint32_t pos = vals_lower_bound(d->scan_vals, d->n_scan, d->scan_lut, m_est);
            for (int off = -4; off <= 3 && nh < cap; off++) {
                int64_t si = (int64_t)pos + off;
                if (si < (int64_t)lo_m || si >= (int64_t)hi_m) continue;
                uint64_t mv = d->scan_vals[si];
                uint8_t mc = d->scan_costs[si];
                if (mc > 12U) continue;
                u128 prod = (u128)mv * (u128)qv;
                if (prod > vl128) continue;
                uint64_t pv = (uint64_t)prod;
                uint64_t r = (tv >= pv) ? (tv - pv) : (pv - tv);
                if (r == 0ULL || r <= 64ULL || (bd_may_have_fast(d, r) && r <= (mv >> 4))) {
                    int rc = (r == 0ULL) ? 0 : bidir_gap_cost(d, NULL, NULL, 0, r);
                    if (r == 0ULL || rc <= 6) {
                        hits[nh++] = (SharedMulHit){mv, (uint16_t)ti, (int16_t)(qc + rc), mc};
                    }
                }
            }
        }
    }

    /* Channel B: cheap_div_idx (16..30b) + bit-band-stratified 31..50b M divided into targets */
    if (hi_m > lo_m && nh < cap) {
        int nt_b = nt < 32 ? nt : 32;
        uint32_t m_pool[4800];
        int nm = 0;
        if (d->cheap_div_idx && d->n_cheap_div > 0U) {
            uint32_t cd_lim = d->n_cheap_div < 1800U ? d->n_cheap_div : 1800U;
            for (uint32_t di = 0U; di < cd_lim && nm < 1600; di++) {
                uint32_t si = d->cheap_div_idx[di];
                if (d->scan_vals[si] >= lo_m_val && d->scan_costs[si] <= 9U) {
                    m_pool[nm++] = si;
                }
            }
        }
        for (int bl = min_mbl; bl <= 50 && nm < 4800; bl += 2) {
            uint64_t blo = 1ULL << (bl - 1);
            uint64_t bhi = (bl + 1 < 63) ? (1ULL << (bl + 1)) : d->vl;
            if (blo > hi_m_lim) break;
            if (bhi > hi_m_lim) bhi = hi_m_lim;
            uint32_t s_a = vals_lower_bound(d->scan_vals, d->n_scan, d->scan_lut, blo);
            uint32_t s_b = vals_lower_bound(d->scan_vals, d->n_scan, d->scan_lut, bhi);
            if (s_b <= s_a) continue;
            uint32_t step = (s_b - s_a) > 600U ? ((s_b - s_a) / 600U) : 1U;
            int got_band = 0;
            for (uint32_t si = s_a; si < s_b && got_band < 200 && nm < 4800; si += step) {
                if (d->scan_costs[si] <= 12U) {
                    m_pool[nm++] = si;
                    got_band++;
                }
            }
        }
        for (int mi = 0; mi < nm && nh < cap; mi++) {
            uint32_t si = m_pool[mi];
            uint64_t mv = d->scan_vals[si];
            uint8_t mc = d->scan_costs[si];
            for (int ti = 0; ti < nt_b && nh < cap; ti++) {
                uint64_t tv = tgts[ti];
                if (mv >= (tv >> 1)) continue;
                uint64_t q = (tv + (mv >> 1)) / mv;
                if (q < 2ULL || (u128)mv * (u128)q > vl128) continue;
                int qc = -1;
                if (q < (1ULL << 42) && bd_may_have_fast(d, q)) {
                    int32_t iq = bd_find(d, q);
                    if (iq >= 0) qc = (int)meta_cost(d->meta[iq]);
                }
                if (qc < 0 && q <= 256ULL) qc = bl64(q) / 2 + 2;
                if (qc < 0) continue;
                uint64_t pv = mv * q;
                uint64_t r = (tv >= pv) ? (tv - pv) : (pv - tv);
                if (r == 0ULL || r <= 64ULL || (bd_may_have_fast(d, r) && r <= (mv >> 4))) {
                    int rc = (r == 0ULL) ? 0 : bidir_gap_cost(d, NULL, NULL, 0, r);
                    if (r == 0ULL || rc <= 6) {
                        hits[nh++] = (SharedMulHit){mv, (uint16_t)ti, (int16_t)(qc + rc), mc};
                    }
                }
            }
        }
    }

    if (nh < 3U) { free(hits); return 0; }
    qsort(hits, nh, sizeof(SharedMulHit), cmp_sm_hit);

    SharedMulOut *outs = (SharedMulOut *)malloc((size_t)nh * sizeof(SharedMulOut));
    if (!outs) { free(hits); return 0; }
    uint32_t no = 0U;
    uint32_t i = 0U;
    while (i < nh) {
        uint64_t mv = hits[i].m;
        uint8_t mc = hits[i].m_cost;
        uint32_t j = i + 1U;
        while (j < nh && hits[j].m == mv) j++;

        int n_uniq = 0;
        int sum_ce = 0;
        uint16_t cur_tid = 0xFFFFU;
        int16_t best_ce = 0;
        for (uint32_t k = i; k < j; k++) {
            if (hits[k].tid != cur_tid) {
                if (cur_tid != 0xFFFFU) sum_ce += (int)best_ce;
                cur_tid = hits[k].tid;
                best_ce = hits[k].cost_est;
                n_uniq++;
            } else if (hits[k].cost_est < best_ce) {
                best_ce = hits[k].cost_est;
            }
        }
        if (cur_tid != 0xFFFFU) sum_ce += (int)best_ce;

        if (n_uniq >= 3 || (n_uniq == 2 && bl64(mv) >= 22 && mc <= 10U && (sum_ce / 2) <= 10)) {
            int mbl = bl64(mv);
            int avg_ce = sum_ce / n_uniq;
            int32_t score = (n_uniq - 1) * (2 * (int)mc + (mbl >> 1)) - 4 * avg_ce;
            if (score > 0) {
                outs[no++] = (SharedMulOut){mv, score, (int16_t)n_uniq};
            }
        }
        i = j;
    }
    free(hits);
    if (no == 0U) { free(outs); return 0; }
    qsort(outs, no, sizeof(SharedMulOut), cmp_sm_out);

    int out_n = (int)(no < (uint32_t)K ? no : (uint32_t)K);
    for (int k = 0; k < out_n; k++) {
        out_muls[k] = outs[k].m;
        if (out_hits) out_hits[k] = (int32_t)outs[k].hits;
        if (out_scores) out_scores[k] = outs[k].score;
    }
    free(outs);
    return out_n;
}
'''

_CLIB_LOCK = threading.Lock()
_CLIB_CACHE = None
_CLIB_FAILED = False
_OP_MAP = {1: "+", 2: "-", 3: "*", 4: "/"}

_UNIV_CTX: Optional[int] = None
_UNIV_CAP: int = 0
_UNIV_SIZE: int = 0
_UNIV_BYTES: int = 0


def get_clib() -> Optional[ctypes.CDLL]:
    """Lazily compile and load the V6 4-thread sharded C99 shared library."""
    global _CLIB_CACHE, _CLIB_FAILED
    if _CLIB_CACHE is not None:
        return _CLIB_CACHE
    if _CLIB_FAILED:
        return None
    with _CLIB_LOCK:
        if _CLIB_CACHE is not None:
            return _CLIB_CACHE
        if _CLIB_FAILED:
            return None
        if shutil.which("gcc") is None:
            _CLIB_FAILED = True
            return None

        try:
            import zlib
            c_tag = f"v10_{zlib.crc32(_C_SOURCE.encode('utf-8')):08x}"
            ext = ".dll" if os.name == "nt" else ".so"
            tdir = tempfile.gettempdir()
            so_path = os.path.join(tdir, f"santa2026_fast_engine_{c_tag}{ext}")
            if not os.path.exists(so_path):
                pid = os.getpid()
                c_path = os.path.join(tdir, f"santa2026_fast_engine_{c_tag}_{pid}.c")
                tmp_so = os.path.join(tdir, f"santa2026_fast_engine_{c_tag}_{pid}{ext}")
                with open(c_path, "w", encoding="utf-8") as f:
                    f.write(_C_SOURCE)
                flags = ["gcc", "-O3", "-shared", "-fPIC"] + (["-static-libgcc"] if os.name == "nt" else ["-march=native", "-pthread"])
                r_cc = subprocess.run(
                    flags + [c_path, "-o", tmp_so],
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                if r_cc.returncode != 0:
                    raise RuntimeError(f"gcc failed (rc={r_cc.returncode}): {(r_cc.stderr or '').strip()[:500]}")
                try:
                    os.replace(tmp_so, so_path)
                except OSError:
                    if not os.path.exists(so_path):
                        so_path = tmp_so
                try:
                    os.remove(c_path)
                except OSError:
                    pass

            if os.name == "nt" and hasattr(os, "add_dll_directory"):
                gcc_exe = shutil.which("gcc")
                if gcc_exe:
                    try:
                        os.add_dll_directory(os.path.dirname(os.path.abspath(gcc_exe)))
                    except OSError:
                        pass

            lib = ctypes.CDLL(so_path)
            lib.fe_univ_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]
            lib.fe_univ_create.restype = ctypes.c_void_p
            lib.fe_univ_alloc_shared.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
            lib.fe_univ_alloc_shared.restype = ctypes.c_void_p
            lib.fe_univ_populate_shared.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.fe_univ_populate_shared.restype = ctypes.c_uint32
            lib.fe_dict_is_ready.argtypes = [ctypes.c_void_p]
            lib.fe_dict_is_ready.restype = ctypes.c_int

            lib.fe_local_create.argtypes = [
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_uint64,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ]
            lib.fe_local_create.restype = ctypes.c_void_p

            lib.fe_dict_free.argtypes = [ctypes.c_void_p]
            lib.fe_dict_size.argtypes = [ctypes.c_void_p]
            lib.fe_dict_size.restype = ctypes.c_uint32
            lib.fe_scan_size.argtypes = [ctypes.c_void_p]
            lib.fe_scan_size.restype = ctypes.c_uint32
            lib.fe_dict_bytes.argtypes = [ctypes.c_void_p]
            lib.fe_dict_bytes.restype = ctypes.c_uint64
            lib.fe_dict_lookup.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            lib.fe_dict_lookup.restype = ctypes.c_int32
            lib.fe_dict_get.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.fe_dict_copy_scan.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
            lib.fe_dict_copy_scan.restype = ctypes.c_uint32
            lib.fe_dict_copy_scan_prefix.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32
            ]
            lib.fe_dict_copy_scan_prefix.restype = ctypes.c_uint32
            lib.fe_dict_copy_cheap.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_uint32, ctypes.c_uint8, ctypes.c_int, ctypes.c_int,
            ]
            lib.fe_dict_copy_cheap.restype = ctypes.c_uint32

            lib.fe_two_pointer.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.fe_two_pointer.restype = ctypes.c_int

            lib.fe_two_pointer_s.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.fe_two_pointer_s.restype = ctypes.c_int

            lib.fe_batch_sweep.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ]
            lib.fe_batch_sweep.restype = ctypes.c_int

            lib.fe_anchor_scan.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ]
            lib.fe_anchor_scan.restype = ctypes.c_int

            lib.fe_mitm_probe.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_uint32, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.fe_mitm_probe.restype = ctypes.c_int

            lib.fe_find_active_1ops.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.fe_find_active_1ops.restype = ctypes.c_int

            lib.fe_act_pairs_create.argtypes = [
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_uint64,
            ]
            lib.fe_act_pairs_create.restype = ctypes.c_void_p

            lib.fe_act_pairs_free.argtypes = [ctypes.c_void_p]
            lib.fe_act_pairs_free.restype = None

            lib.fe_act_probe.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.fe_act_probe.restype = ctypes.c_int

            lib.fe_screen_smooth.argtypes = [
                ctypes.c_uint64, ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
            ]

            lib.fe_value_beam64.argtypes = [
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
                ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.fe_value_beam64.restype = ctypes.c_int

            lib.fe_build_p2.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            lib.fe_build_p2.restype = ctypes.c_uint32
            lib.fe_p2_size.argtypes = [ctypes.c_void_p]
            lib.fe_p2_size.restype = ctypes.c_uint32
            lib.fe_bidir_probe.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ]
            lib.fe_bidir_probe.restype = ctypes.c_int
            lib.fe_bidir_hubs.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.fe_bidir_hubs.restype = ctypes.c_int
            lib.fe_deep_bidir.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.fe_deep_bidir.restype = ctypes.c_int
            lib.fe_steiner_bridges.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
                ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int32),
            ]
            lib.fe_steiner_bridges.restype = ctypes.c_int
            lib.fe_find_shared_muls.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            lib.fe_find_shared_muls.restype = ctypes.c_int

            _CLIB_CACHE = lib
            return lib
        except Exception as exc:
            _CLIB_FAILED = True
            diag_warn("fast_engine_build", "Failed to compile/load C99 fast_engine library", exc, fatal_in_strict=True)
            return None


def init_universal_dict(
    ram_gb: str | float = "auto",
    *,
    force_python: bool = False,
    n_threads: Optional[int] = None,
    max_cap: Optional[int] = None,
) -> dict[str, int | float | str]:
    """
    Build the global parent-shared read-only `{1}` Universal Dictionary `U` once across
    `n_threads` OS threads. Shared 1x Copy-on-Write across Linux `fork()` workers.
    """
    global _UNIV_CTX, _UNIV_CAP, _UNIV_SIZE, _UNIV_BYTES
    prof = dict(get_ram_profile(ram_gb))
    if force_python:
        return {**prof, "univ_size": 0, "univ_gb": 0.0, "c99": 0}

    with _UNIV_INIT_LOCK:
        lib = get_clib()
        if lib is None:
            return {**prof, "univ_size": 0, "univ_gb": 0.0, "c99": 0}

        target_cap = int(prof["univ_cap"])
        target_pow = int(prof["univ_ht_pow"])
        if max_cap is not None and int(max_cap) < target_cap:
            target_cap = max(2_000_000, int(max_cap))
            while target_pow > 23 and (1 << (target_pow - 1)) >= target_cap * 2:
                target_pow -= 1
        if _UNIV_CTX is not None and _UNIV_CAP >= target_cap and is_univ_ready():
            return {**prof, "univ_size": _UNIV_SIZE, "univ_gb": _UNIV_BYTES / 1e9, "c99": 1}

        if _UNIV_CTX is not None:
            old_ctx = _UNIV_CTX
            _UNIV_CTX = None
            _UNIV_CAP = 0
            _UNIV_SIZE = 0
            _UNIV_BYTES = 0
            lib.fe_dict_free(old_ctx)

        nt = n_threads if n_threads is not None else min(16, max(1, os.cpu_count() or 1))
        cap = target_cap
        htp = target_pow
        while cap >= 2_000_000:
            ctx = lib.fe_univ_create(ctypes.c_uint32(cap), ctypes.c_uint32(htp), ctypes.c_int(nt))
            if ctx:
                _UNIV_CAP = cap
                _UNIV_SIZE = int(lib.fe_dict_size(ctx))
                _UNIV_BYTES = int(lib.fe_dict_bytes(ctx))
                _UNIV_CTX = ctx
                return {
                    **prof,
                    "univ_cap": cap,
                    "univ_ht_pow": htp,
                    "univ_size": _UNIV_SIZE,
                    "univ_gb": _UNIV_BYTES / 1e9,
                    "c99": 1,
                }
            cap = (cap * 2) // 3
            if htp > 23 and (1 << (htp - 1)) >= cap * 2 and ((1 << htp) >= cap + (cap >> 1) or htp < 31):
                htp -= 1

    return {**prof, "univ_size": 0, "univ_gb": 0.0, "c99": 0}


def release_universal_dict() -> None:
    """Free the global Universal Dictionary cleanly."""
    global _UNIV_CTX, _UNIV_CAP, _UNIV_SIZE, _UNIV_BYTES
    with _UNIV_INIT_LOCK:
        if _UNIV_CTX is not None and _CLIB_CACHE is not None:
            _CLIB_CACHE.fe_dict_free(_UNIV_CTX)
        _UNIV_CTX = None
        _UNIV_CAP = 0
        _UNIV_SIZE = 0
        _UNIV_BYTES = 0


def is_univ_ready() -> bool:
    """Return True if the global Universal Dictionary is allocated and ready for reads."""
    if _UNIV_CTX is None:
        return False
    if _CLIB_CACHE is None:
        return not isinstance(_UNIV_CTX, int)
    try:
        return bool(_CLIB_CACHE.fe_dict_is_ready(_UNIV_CTX))
    except Exception:
        return True


def get_live_univ_ctx() -> Optional[int]:
    """Return global Universal Dictionary handle once populated (safe for MAP_SHARED fork())."""
    return _UNIV_CTX if is_univ_ready() else None


def prepare_shared_univ_arena(
    ram_gb: str | float = "auto",
    *,
    max_cap: Optional[int] = None,
) -> dict[str, int | float | str]:
    """
    Pre-map a POSIX MAP_SHARED anonymous arena BEFORE `fork()` without faulting bulk pages,
    so parent can populate `Universal U` after `fork()` and all workers read 1x shared RAM live.
    """
    global _UNIV_CTX, _UNIV_CAP, _UNIV_SIZE, _UNIV_BYTES
    prof = dict(get_ram_profile(ram_gb))
    if os.name == "nt":
        return {**prof, "shared": 0}
    with _UNIV_INIT_LOCK:
        lib = get_clib()
        if lib is None:
            return {**prof, "shared": 0}
        target_cap = int(prof["univ_cap"])
        target_pow = int(prof["univ_ht_pow"])
        if max_cap is not None and int(max_cap) < target_cap:
            target_cap = max(2_000_000, int(max_cap))
            while target_pow > 23 and (1 << (target_pow - 1)) >= target_cap * 2:
                target_pow -= 1
        if _UNIV_CTX is not None:
            old_ctx = _UNIV_CTX
            _UNIV_CTX = None
            _UNIV_CAP = 0
            _UNIV_SIZE = 0
            _UNIV_BYTES = 0
            lib.fe_dict_free(old_ctx)
        cap = target_cap
        htp = target_pow
        while cap >= 2_000_000:
            ctx = lib.fe_univ_alloc_shared(ctypes.c_uint32(cap), ctypes.c_uint32(htp))
            if ctx:
                _UNIV_CAP = cap
                _UNIV_SIZE = 0
                _UNIV_BYTES = int(lib.fe_dict_bytes(ctx))
                _UNIV_CTX = ctx
                return {
                    **prof,
                    "univ_cap": cap,
                    "univ_ht_pow": htp,
                    "univ_gb": _UNIV_BYTES / 1e9,
                    "shared": 1,
                }
            cap = (cap * 2) // 3
            if htp > 23 and (1 << (htp - 1)) >= cap * 2 and ((1 << htp) >= cap + (cap >> 1) or htp < 31):
                htp -= 1
    return {**prof, "shared": 0}


def populate_shared_univ_arena(n_threads: Optional[int] = None) -> dict[str, int | float]:
    """Populate a previously pre-mapped MAP_SHARED Universal U arena across `n_threads`."""
    global _UNIV_SIZE, _UNIV_BYTES
    with _UNIV_INIT_LOCK:
        ctx_snap = _UNIV_CTX
        if ctx_snap is None:
            return {"c99": 0, "univ_size": 0, "univ_gb": 0.0}
        lib = get_clib()
        if lib is None:
            return {"c99": 0, "univ_size": 0, "univ_gb": 0.0}
        nt = n_threads if n_threads is not None else min(4, max(1, (os.cpu_count() or 2) // 2))
        n_out = int(lib.fe_univ_populate_shared(ctx_snap, ctypes.c_int(nt)))
        _UNIV_SIZE = n_out
        _UNIV_BYTES = int(lib.fe_dict_bytes(ctx_snap))
        return {"c99": 1 if n_out > 0 else 0, "univ_size": _UNIV_SIZE, "univ_gb": _UNIV_BYTES / 1e9}


# ---------------------------------------------------------------------------
# Pure-Python Fallback Backend
# ---------------------------------------------------------------------------

class _PyDictBackend:
    """Pure-Python fallback dictionary engine with identical interface to C backend."""

    def __init__(self, seeds: list[int], vl: int, max_nodes: int = 24000, per_bucket: int = 320):
        self.vl = vl
        self.defs: dict[int, tuple[str, int, int]] = {}
        self.cost: dict[int, int] = {}
        self.buckets: list[list[int]] = [[] for _ in range(65)]

        def add_node(v: int, op: str, a: int, b: int, c: int, cap: int = 0) -> None:
            if v <= 0 or v > vl or v in self.cost or len(self.cost) >= max_nodes:
                return
            bl = v.bit_length()
            if cap > 0 and len(self.buckets[bl]) >= cap:
                return
            self.defs[v] = (op, a, b)
            self.cost[v] = c
            self.buckets[bl].append(v)

        for s in seeds:
            if 0 < s <= vl and s not in self.cost:
                self.cost[s] = 0
                self.buckets[s.bit_length()].append(s)

        if 1 not in self.cost and seeds:
            add_node(1, "/", seeds[0], seeds[0], 1)

        if 2 <= vl and 2 not in self.cost and 1 in self.cost:
            add_node(2, "+", 1, 1, self.cost[1] + 1)
        sq = 2
        while sq <= vl and sq * sq <= vl:
            add_node(sq * sq, "*", sq, sq, self.cost.get(sq, 1) + 1)
            sq *= sq
        cur = 1
        while cur <= 1024 and cur * 2 <= vl:
            add_node(cur * 2, "+", cur, cur, self.cost.get(cur, 1) + 1)
            cur *= 2
        for _ in range(3):
            pwrs = sorted(v for v in self.cost if (v & (v - 1)) == 0)
            for i, a in enumerate(pwrs):
                for b in pwrs[i:]:
                    if a * b <= vl:
                        add_node(a * b, "*", a, b, self.cost[a] + self.cost[b] + 1)

        for _ in range(3):
            smalls = sorted(v for v in self.cost if v <= 128)
            for i, a in enumerate(smalls):
                for b in smalls[i:]:
                    nc = self.cost[a] + self.cost[b] + 1
                    if a + b <= 128:
                        add_node(a + b, "+", a, b, nc)
                    if a * b <= 128:
                        add_node(a * b, "*", a, b, nc)
                    if a != b:
                        hi, lo = (a, b) if a > b else (b, a)
                        add_node(hi - lo, "-", hi, lo, nc)

        base = sorted(v for v, c in self.cost.items() if c <= 9)
        for i, a in enumerate(base):
            ca = self.cost[a]
            for b in base[i:]:
                nc = ca + self.cost[b] + 1
                if a * b <= vl:
                    add_node(a * b, "*", a, b, nc, per_bucket)
                if a + b <= vl:
                    add_node(a + b, "+", a, b, nc, per_bucket)
                if a != b:
                    hi, lo = (a, b) if a > b else (b, a)
                    add_node(hi - lo, "-", hi, lo, nc, per_bucket)
                    if hi % lo == 0:
                        add_node(hi // lo, "/", hi, lo, nc, per_bucket)

        reps = []
        for bl in range(1, 41):
            if self.buckets[bl]:
                bs = sorted(self.buckets[bl], key=lambda x: (self.cost[x], x))
                reps.extend(bs[:35])
        for ri in range(len(reps) - 1, -1, -1):
            if len(self.cost) >= max_nodes:
                break
            a = reps[ri]
            ca = self.cost[a]
            for rj in range(ri + 1):
                if len(self.cost) >= max_nodes:
                    break
                b = reps[rj]
                nc = ca + self.cost[b] + 1
                if nc > 16:
                    continue
                if a * b <= vl:
                    add_node(a * b, "*", a, b, nc, per_bucket)
                if a + b <= vl:
                    add_node(a + b, "+", a, b, nc, per_bucket)
                if a != b:
                    hi, lo = (a, b) if a > b else (b, a)
                    add_node(hi - lo, "-", hi, lo, nc, per_bucket)

        self.D_sorted = sorted(self.cost.keys())

    def two_pointer(self, tgt: int, K: int = 12, *, fast: bool = False) -> list[tuple[int, int, int, int, int]]:
        D = self.D_sorted
        n = len(D)
        if n == 0 or tgt <= 0:
            return []
        kg = max(1, K // 2)
        ks = K - kg
        hits_gap: list[tuple[int, int, int, int, int, int]] = []
        hits_sc: list[tuple[int, int, int, int, int, int]] = []
        wg_idx = -1
        ws_idx = -1
        seen_gap: set[int] = set()
        seen_sc: set[int] = set()
        d0 = D[0] if D[0] > 0 else 1
        vl = self.vl
        max_b = min(vl, (2 * tgt) // d0 + 4096)
        j = min(n - 1, bisect.bisect_right(D, max_b) - 1)
        if j < 0:
            return []
        stride = max(2, (j + 1) // 1200) if (fast and j > 1200) else 1
        cost_map = self.cost
        i = 0
        while i <= j:
            a, b = D[i], D[j]
            prod = a * b
            if prod <= vl:
                if prod <= tgt:
                    g, sg = tgt - prod, 1
                else:
                    g, sg = prod - tgt, 0
                if prod not in seen_gap:
                    if len(hits_gap) < kg:
                        hits_gap.append((g, prod, a, b, g, sg))
                        seen_gap.add(prod)
                        if wg_idx < 0 or (g, prod) > (hits_gap[wg_idx][0], hits_gap[wg_idx][1]):
                            wg_idx = len(hits_gap) - 1
                    elif (g, prod) < (hits_gap[wg_idx][0], hits_gap[wg_idx][1]):
                        seen_gap.discard(hits_gap[wg_idx][1])
                        hits_gap[wg_idx] = (g, prod, a, b, g, sg)
                        seen_gap.add(prod)
                        wg_idx = max(range(kg), key=lambda k: (hits_gap[k][0], hits_gap[k][1]))
                if ks > 0 and prod not in seen_sc:
                    g_est = 0 if g == 0 else (1 if g in cost_map else g.bit_length() // 3 + 2)
                    m2 = cost_map[a] + cost_map[b] + g_est
                    if len(hits_sc) < ks:
                        hits_sc.append((m2, prod, a, b, g, sg))
                        seen_sc.add(prod)
                        if ws_idx < 0 or (m2, prod) > (hits_sc[ws_idx][0], hits_sc[ws_idx][1]):
                            ws_idx = len(hits_sc) - 1
                    elif (m2, prod) < (hits_sc[ws_idx][0], hits_sc[ws_idx][1]):
                        seen_sc.discard(hits_sc[ws_idx][1])
                        hits_sc[ws_idx] = (m2, prod, a, b, g, sg)
                        seen_sc.add(prod)
                        ws_idx = max(range(ks), key=lambda k: (hits_sc[k][0], hits_sc[k][1]))
            if prod < tgt:
                i += 1
            elif prod > tgt:
                j -= stride
            else:
                break
        hits_gap.sort(key=lambda x: (x[0], x[1]))
        hits_sc.sort(key=lambda x: (x[0], x[1]))
        return [(a, b, pr_v, g, sg) for (_, pr_v, a, b, g, sg) in hits_gap] + [
            (a, b, pr_v, g, sg) for (_, pr_v, a, b, g, sg) in hits_sc
        ]


# ---------------------------------------------------------------------------
# Unified High-RAM DictEngine Interface
# ---------------------------------------------------------------------------

class DictEngine:
    """
    Unified interface to the V6 C99 Universal+Local (or pure-Python fallback)
    dictionary & Meet-in-the-Middle engine. Always use via `with DictEngine(puzzle) as de:`.
    """

    def __init__(
        self,
        puzzle: Puzzle,
        *,
        force_python: bool = False,
        max_nodes: Optional[int] = None,
        per_bucket: Optional[int] = None,
        ram_gb: str | float = "auto",
    ):
        self.puzzle = puzzle
        self.vl = puzzle.value_limit
        self.seeds = list(puzzle.seeds)
        self.seeds_set = set(self.seeds)
        self.profile = get_ram_profile(ram_gb)

        cap = int(max_nodes if max_nodes is not None else self.profile["local_cap"])
        scan_cap = min(cap, int(self.profile["local_scan"]))
        p2_eff_cap = int(self.profile.get("p2_cap", 1_200_000))
        pb = int(per_bucket if per_bucket is not None else self.profile["per_bucket"])
        is_auto_ram = isinstance(ram_gb, str) and ram_gb.strip().lower() == "auto"
        if max_nodes is None and self.profile.get("mode") == "kaggle_high_ram":
            avail_local_gb = detect_host_ram_gb()[1]
            if avail_local_gb < 4.5:
                cap = min(cap, 1_200_000)
                scan_cap = min(scan_cap, 700_000)
                p2_eff_cap = min(p2_eff_cap, 900_000)
            elif avail_local_gb < 7.5:
                cap = min(cap, 1_800_000)
                scan_cap = min(scan_cap, 900_000)
                p2_eff_cap = min(p2_eff_cap, 1_200_000)
            elif is_auto_ram and avail_local_gb >= 12.5:
                cap = max(cap, 16_000_000)
                scan_cap = max(scan_cap, 4_000_000)
                p2_eff_cap = max(p2_eff_cap, 8_000_000)
                if per_bucket is None:
                    pb = max(pb, 160_000)
            elif is_auto_ram and avail_local_gb >= 8.0:
                cap = max(cap, 12_000_000)
                scan_cap = max(scan_cap, 3_000_000)
                p2_eff_cap = max(p2_eff_cap, 6_000_000)
                if per_bucket is None:
                    pb = max(pb, 120_000)
        ht_pow = int(self.profile["local_ht_pow"])
        while (1 << ht_pow) < cap * 2 and ht_pow < 27:
            ht_pow += 1

        self._caches: dict[bool, tuple[dict[int, Optional[tuple[str, int, int]]], dict[int, bool], dict[int, int]]] = {
            True: ({}, {}, {}),
            False: ({}, {}, {}),
        }
        self._node_cache, self._has_cache, self._cost_cache = self._caches[True]
        self._tp_cache: dict[tuple[int, bool, bool], list[tuple[int, int, int, int, int]]] = {}
        self._mitm_cache: dict[tuple[int, bool], list[tuple[int, int, int, int, int]]] = {}
        self._horner_cache: dict[tuple[int, bool, bool], list[list[tuple[str, int, int, int]]]] = {}
        self._act_buf = (ctypes.c_uint64 * 512)()
        self._oneop_op = (ctypes.c_uint8 * 64)()
        self._oneop_a = (ctypes.c_uint64 * 64)()
        self._oneop_b = (ctypes.c_uint64 * 64)()
        self._act_ptr = None
        self._act_key: Optional[tuple[tuple[int, ...], int]] = None
        self._act_probe_cache: dict[tuple[int, bool, tuple[int, ...]], list[tuple[str, int, int, int, int, int, int, int, int]]] = {}
        self._act_ap_buf = (ctypes.c_uint64 * 220)()
        self._ap_op = (ctypes.c_uint8 * 32)()
        self._ap_a = (ctypes.c_uint64 * 32)()
        self._ap_b = (ctypes.c_uint64 * 32)()
        self._ap_comb = (ctypes.c_uint64 * 32)()
        self._ap_d = (ctypes.c_uint64 * 32)()
        self._ap_prod = (ctypes.c_uint64 * 32)()
        self._ap_gap = (ctypes.c_uint64 * 32)()
        self._ap_sgn = (ctypes.c_int * 32)()
        self._ap_sc = (ctypes.c_int * 32)()
        self._bidir_cache: dict[tuple[int, bool, tuple[int, ...]], list[tuple[int, int, int, int, int, int, int, int, int, int, int]]] = {}
        self._deep_bidir_cache: dict[tuple[int, bool, tuple[int, ...]], list[dict]] = {}
        self.p2_size: int = 0
        self.ctx = None
        self.univ_ctx = None
        self.c_scan_size = 0
        self.py_backend: Optional[_PyDictBackend] = None

        self.clib = None if force_python else get_clib()
        if self.clib is not None and self.vl < (1 << 63) and self.seeds:
            arr = (ctypes.c_uint64 * len(self.seeds))(*self.seeds)
            c_try, h_try = cap, ht_pow
            while c_try >= 200_000:
                self.ctx = self.clib.fe_local_create(
                    arr, len(self.seeds), ctypes.c_uint64(self.vl),
                    ctypes.c_uint32(c_try), ctypes.c_uint32(h_try),
                    ctypes.c_uint32(pb), ctypes.c_uint32(scan_cap),
                )
                if self.ctx:
                    break
                c_try //= 2
                if h_try > 19:
                    h_try -= 1

            if self.ctx:
                self.univ_ctx = get_live_univ_ctx()
                self._node_cache, self._has_cache, self._cost_cache = self._caches[self.univ_ctx is not None]
                self.c_scan_size = int(self.clib.fe_scan_size(self.ctx))
                py_ns = min(self.c_scan_size, 200_000)
                c_arr = (ctypes.c_uint64 * py_ns)()
                got = int(self.clib.fe_dict_copy_scan_prefix(self.ctx, c_arr, ctypes.c_uint32(py_ns)))
                self.D_sorted = list(c_arr[:got])
                # Build Forward P2 2-factor table + 16-bit prefix LUT + cheap balanced divisors
                p2_cap = p2_eff_cap
                self.p2_size = int(self.clib.fe_build_p2(self.ctx, ctypes.c_uint32(p2_cap))) if p2_cap > 0 else 0
                # Dedicated clean cheap divisor pool (cost <= 8, 1..32b) unaffected by low-value saturation
                cheap_n = 16_384
                ch_arr = (ctypes.c_uint64 * cheap_n)()
                ch_costs = (ctypes.c_uint8 * cheap_n)()
                ch_got = int(self.clib.fe_dict_copy_cheap(
                    self.ctx, ch_arr, ch_costs, ctypes.c_uint32(cheap_n),
                    ctypes.c_uint8(8), ctypes.c_int(14), ctypes.c_int(29),
                ))
                self.cheap_muls = [(int(ch_arr[i]), int(ch_costs[i])) for i in range(ch_got)]
            else:
                self.clib = None

        if self.ctx is None:
            self.py_backend = _PyDictBackend(self.seeds, self.vl)
            self.D_sorted = self.py_backend.D_sorted
            self.p2_size = 0
            self.cheap_muls = [
                (v, self.py_backend.cost[v])
                for v in self.D_sorted
                if 14 <= v.bit_length() <= 29 and self.py_backend.cost.get(v, 99) <= 8
            ]

        self.D_scan_set = set(self.D_sorted)
        self.powers: set[int] = set()
        pw = 1
        while pw <= self.vl:
            if self.has(pw):
                self.powers.add(pw)
            pw *= 2
        if self.cheap_muls:
            # Select up to 16 lowest-cost balanced 14..28b multipliers across distinct bit lengths
            by_cost = sorted(self.cheap_muls, key=lambda vc: (vc[1], -vc[0].bit_length(), vc[0]))
            self.split_muls = [v for v, _ in by_cost[:16]]
        else:
            cand_hi = [v for v in self.D_sorted if 18 <= v.bit_length() <= 24]
            if cand_hi:
                step = max(1, len(cand_hi) // 24)
                sampled = cand_hi[::step][:24]
                sampled.sort(key=lambda v: (self.lookup_cost(v), -v.bit_length(), v))
                self.split_muls = sampled[:8]
            else:
                self.split_muls = [v for v in self.D_sorted if 16 <= v.bit_length() <= 24][:8]

    def __enter__(self) -> "DictEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        if getattr(self, "_act_ptr", None) is not None and getattr(self, "clib", None) is not None:
            self.clib.fe_act_pairs_free(self._act_ptr)
            self._act_ptr = None
            self._act_key = None
        for attr in ("_act_probe_cache", "_bidir_cache", "_deep_bidir_cache", "_tp_cache", "_mitm_cache", "_horner_cache", "D_scan_set", "powers"):
            obj = getattr(self, attr, None)
            if obj is not None:
                obj.clear()
        caches = getattr(self, "_caches", None)
        if caches:
            for d1, d2, d3 in caches.values():
                d1.clear()
                d2.clear()
                d3.clear()
        if getattr(self, "ctx", None) is not None and getattr(self, "clib", None) is not None:
            self.clib.fe_dict_free(self.ctx)
            self.ctx = None
        self.p2_size = 0

    def set_allow_univ(self, allow: bool) -> None:
        """Toggle visibility of shared `{1}` Universal `U` with zero rebuild or cache-wipe cost."""
        new_u = get_live_univ_ctx() if (allow and self.ctx is not None) else None
        if new_u == self.univ_ctx:
            return
        self.univ_ctx = new_u
        self._node_cache, self._has_cache, self._cost_cache = self._caches[new_u is not None]
        self.powers.clear()
        pw = 1
        while pw <= self.vl:
            if self.has(pw):
                self.powers.add(pw)
            pw *= 2

    def has(self, v: int) -> bool:
        if v <= 0 or v > self.vl:
            return False
        if v in self.D_scan_set:
            return True
        cached = self._has_cache.get(v)
        if cached is not None:
            return cached
        if self.py_backend is not None:
            res = v in self.py_backend.cost
            self._has_cache[v] = res
            return res
        if self.clib.fe_dict_lookup(self.ctx, ctypes.c_uint64(v)) >= 0:
            self._has_cache[v] = True
            return True
        if self.univ_ctx is not None and self.clib.fe_dict_lookup(self.univ_ctx, ctypes.c_uint64(v)) >= 0:
            self._has_cache[v] = True
            return True
        self._has_cache[v] = False
        return False

    def lookup_cost(self, v: int) -> int:
        """Return estimated DAG op cost of `v` in `D_local` / `U` (or 99 if absent)."""
        if v in self.seeds_set:
            return 0
        if v <= 0 or v > self.vl:
            return 99
        c_hit = self._cost_cache.get(v)
        if c_hit is not None:
            return c_hit
        if self.py_backend is not None:
            c = self.py_backend.cost.get(v, 99)
            self._cost_cache[v] = c
            return c
        idx = self.clib.fe_dict_lookup(self.ctx, ctypes.c_uint64(v))
        src_ctx = self.ctx
        penalty = 0
        if idx < 0 and self.univ_ctx is not None:
            idx = self.clib.fe_dict_lookup(self.univ_ctx, ctypes.c_uint64(v))
            src_ctx = self.univ_ctx
            penalty = 3  # Penalize `{1}`-rooted `U` depth slightly vs `D_local` seed reuse
        if idx < 0:
            self._cost_cache[v] = 99
            return 99
        vp = ctypes.c_uint64()
        ap = ctypes.c_uint64()
        bp = ctypes.c_uint64()
        op = ctypes.c_int()
        cp = ctypes.c_int()
        self.clib.fe_dict_get(
            src_ctx, ctypes.c_uint32(idx), ctypes.byref(vp), ctypes.byref(ap),
            ctypes.byref(bp), ctypes.byref(op), ctypes.byref(cp)
        )
        res_c = max(1, cp.value + penalty) if op.value >= 0 else 99
        self._cost_cache[v] = res_c
        return res_c

    def get_dict_def(self, v: int) -> Optional[tuple[str, int, int]]:
        if v in self._node_cache:
            return self._node_cache[v]
        if v in self.seeds_set or v <= 0 or v > self.vl:
            self._node_cache[v] = None
            return None
        if self.py_backend is not None:
            res = self.py_backend.defs.get(v)
            self._node_cache[v] = res
            return res

        idx = self.clib.fe_dict_lookup(self.ctx, ctypes.c_uint64(v))
        src_ctx = self.ctx
        if idx < 0 and self.univ_ctx is not None:
            idx = self.clib.fe_dict_lookup(self.univ_ctx, ctypes.c_uint64(v))
            src_ctx = self.univ_ctx
        if idx < 0:
            self._node_cache[v] = None
            return None

        vp = ctypes.c_uint64()
        ap = ctypes.c_uint64()
        bp = ctypes.c_uint64()
        op = ctypes.c_int()
        cp = ctypes.c_int()
        self.clib.fe_dict_get(
            src_ctx, ctypes.c_uint32(idx), ctypes.byref(vp), ctypes.byref(ap),
            ctypes.byref(bp), ctypes.byref(op), ctypes.byref(cp)
        )
        if op.value <= 0:
            self._node_cache[v] = None
            return None
        if src_ctx == self.univ_ctx and (ap.value <= 0 or ap.value > self.vl or bp.value <= 0 or bp.value > self.vl):
            self._node_cache[v] = None
            return None
        res = (_OP_MAP[op.value], ap.value, bp.value)
        self._node_cache[v] = res
        return res

    def find_active_1ops(
        self, tgt: int, active_vals: list[int], max_hits: int = 48
    ) -> list[tuple[str, int, int, int]]:
        """Batch-probe active_vals x (D_local U U) in one C99 call without Python loops."""
        if not active_vals or tgt <= 0 or tgt > self.vl:
            return []
        if self.py_backend is not None or self.ctx is None:
            out: list[tuple[str, int, int, int]] = []
            vl = self.vl
            for a in active_vals:
                if a < tgt:
                    b = tgt - a
                    if self.has(b):
                        out.append(("+", a, b, tgt))
                    if a > 1 and tgt % a == 0 and self.has(tgt // a):
                        out.append(("*", a, tgt // a, tgt))
                elif a > tgt:
                    b = a - tgt
                    if self.has(b):
                        out.append(("-", a, b, tgt))
                    if a % tgt == 0 and self.has(a // tgt):
                        out.append(("/", a, a // tgt, tgt))
                if a > 1 and tgt * a <= vl and self.has(tgt * a):
                    out.append(("/", tgt * a, a, tgt))
                if len(out) >= max_hits:
                    break
            return out[:max_hits]

        out = []
        n = len(active_vals)
        cap = min(max_hits, 64)
        for off in range(0, n, 512):
            chunk = active_vals[off : off + 512]
            na = len(chunk)
            self._act_buf[:na] = chunk
            nh = self.clib.fe_find_active_1ops(
                self.ctx, self.univ_ctx, ctypes.c_uint64(tgt), ctypes.c_uint64(self.vl),
                self._act_buf, na, cap - len(out),
                self._oneop_op, self._oneop_a, self._oneop_b,
            )
            for i in range(nh):
                out.append((_OP_MAP[self._oneop_op[i]], self._oneop_a[i], self._oneop_b[i], tgt))
            if len(out) >= cap:
                break
        return out

    def two_pointer(
        self, tgt: int, K: int = 16, *, fast: bool = False
    ) -> list[tuple[int, int, int, int, int]]:
        t_key = (tgt, self.univ_ctx is not None, fast)
        cached = self._tp_cache.get(t_key)
        if cached is not None and (len(cached) >= K or K <= 16):
            return cached[:K]
        if self.py_backend is not None:
            K_q = max(K, 16)
            res = self.py_backend.two_pointer(tgt, K=K_q, fast=fast)
            self._tp_cache[t_key] = res
            return res[:K]
        K_q = max(K, 16)
        stride = max(2, self.c_scan_size // 500_000) if fast else 1
        od1 = (ctypes.c_uint64 * K_q)()
        od2 = (ctypes.c_uint64 * K_q)()
        oprod = (ctypes.c_uint64 * K_q)()
        ogap = (ctypes.c_uint64 * K_q)()
        osgn = (ctypes.c_int * K_q)()
        nh = self.clib.fe_two_pointer_s(
            self.ctx, self.univ_ctx, ctypes.c_uint64(tgt), K_q, stride,
            od1, od2, oprod, ogap, osgn
        )
        res = [(od1[i], od2[i], oprod[i], ogap[i], osgn[i]) for i in range(nh)]
        self._tp_cache[t_key] = res
        return res[:K]

    def batch_two_pointer(self, targets: list[int], K: int = 16) -> None:
        """
        Single-pass C99 L2/L3-resident `tier8_vals` multi-target sweep that
        pre-populates `self._tp_cache[(t, has_u, True)]` for up to 64 targets at once.
        """
        if self.py_backend is not None or self.clib is None or self.ctx is None:
            return
        has_u = self.univ_ctx is not None
        todo = [
            int(t) for t in targets
            if int(t) > 100 and int(t) <= self.vl and (int(t), has_u, True) not in self._tp_cache
        ]
        if not todo:
            return
        K_q = min(32, max(K, 16))
        for off in range(0, len(todo), 64):
            chunk = todo[off : off + 64]
            nt = len(chunk)
            t_arr = (ctypes.c_uint64 * nt)(*chunk)
            tot = nt * K_q
            od1 = (ctypes.c_uint64 * tot)()
            od2 = (ctypes.c_uint64 * tot)()
            oprod = (ctypes.c_uint64 * tot)()
            ogap = (ctypes.c_uint64 * tot)()
            osgn = (ctypes.c_int * tot)()
            ohits = (ctypes.c_int * nt)()
            done_n = int(
                self.clib.fe_batch_sweep(
                    self.ctx, self.univ_ctx, t_arr, nt, K_q,
                    od1, od2, oprod, ogap, osgn, ohits,
                )
            )
            for ti in range(min(nt, done_n)):
                nh = int(ohits[ti])
                base = ti * K_q
                self._tp_cache[(chunk[ti], has_u, True)] = [
                    (od1[base + i], od2[base + i], oprod[base + i], ogap[base + i], osgn[base + i])
                    for i in range(nh)
                ]

    def anchor_scan(
        self, tgt: int, active_vals: list[int], K: int = 16
    ) -> list[tuple[int, int, int, int, int, int]]:
        """
        C99 binary search across ALL active DAG intermediates `a` against full `D_local` scan,
        returning `(est_sc, gap, a, qq, prod, sgn)` sorted by lowest estimated cost.
        """
        if not active_vals or tgt <= 1:
            return []
        if self.py_backend is not None or self.ctx is None:
            import bisect
            D_s = self.D_sorted
            nD = len(D_s)
            hits: list[tuple[int, int, int, int, int, int]] = []
            for a in active_vals:
                if a <= 1 or a >= tgt or (a & (a - 1)) == 0:
                    continue
                qi = tgt // a
                for qq in (qi, qi + 1):
                    if qq >= 1 and a * qq <= self.vl and (qq <= 256 or self.has(qq)):
                        prod = a * qq
                        gap = abs(tgt - prod)
                        sc = (0 if qq == 1 else self.lookup_cost(qq) + 1) + (
                            0 if gap == 0 else (gap.bit_length() // 3 + 4)
                        )
                        hits.append((sc, gap, a, qq, prod, 1 if tgt >= prod else 0))
                pos = bisect.bisect_left(D_s, qi)
                for off in (-1, 0, 1):
                    if 0 <= pos + off < nD:
                        qq = D_s[pos + off]
                        prod = a * qq
                        if 0 < prod <= self.vl:
                            gap = abs(tgt - prod)
                            sc = 5 + (0 if gap == 0 else (gap.bit_length() // 3 + 4))
                            hits.append((sc, gap, a, qq, prod, 1 if tgt >= prod else 0))
            hits.sort(key=lambda x: (x[0], x[1]))
            return hits[:K]

        na = min(len(active_vals), 512)
        self._act_buf[:na] = active_vals[-na:]
        oa = (ctypes.c_uint64 * K)()
        oq = (ctypes.c_uint64 * K)()
        oprod = (ctypes.c_uint64 * K)()
        ogap = (ctypes.c_uint64 * K)()
        osgn = (ctypes.c_int * K)()
        osc = (ctypes.c_int * K)()
        nh = self.clib.fe_anchor_scan(
            self.ctx, self.univ_ctx, ctypes.c_uint64(tgt), ctypes.c_uint64(self.vl),
            self._act_buf, na, K, oa, oq, oprod, ogap, osgn, osc
        )
        res = [(osc[i], ogap[i], oa[i], oq[i], oprod[i], osgn[i]) for i in range(nh)]
        res.sort(key=lambda x: (x[0], x[1]))
        return res

    def mitm_probe(
        self, tgt: int, active_vals: list[int], K: int = 20, *, fast: bool = False
    ) -> list[tuple[int, int, int, int, int]]:
        """
        Bidirectional C99 MITM quotient-remainder probe `T = a * q +- r`:
          - Caches the static `D_local U U` divisor scan ONCE per `tgt`.
          - Always probes current `active_vals` (marginal cost = 0) dynamically.
        """
        if self.py_backend is not None or self.ctx is None or tgt <= 100:
            return []
        max_div = int(self.profile["mitm_div_scan"])
        u_key = (tgt, self.univ_ctx is not None)

        static_hits = self._mitm_cache.get(u_key)
        if static_hits is None and fast:
            static_hits = self._mitm_cache.get((tgt, self.univ_ctx is not None, True))
        if static_hits is None:
            eff_div = max(8_000, max_div // 4) if fast else max_div
            empty_act = (ctypes.c_uint64 * 1)(0)
            oa = (ctypes.c_uint64 * K)()
            oq = (ctypes.c_uint64 * K)()
            or_ = (ctypes.c_uint64 * K)()
            osgn = (ctypes.c_int * K)()
            osc = (ctypes.c_int * K)()
            nh = self.clib.fe_mitm_probe(
                self.ctx, self.univ_ctx, ctypes.c_uint64(tgt), ctypes.c_uint64(self.vl),
                empty_act, 0, ctypes.c_uint32(eff_div), K, oa, oq, or_, osgn, osc
            )
            static_hits = [(oa[i], oq[i], or_[i], osgn[i], osc[i]) for i in range(nh)]
            c_store_key = (tgt, self.univ_ctx is not None, True) if fast else u_key
            self._mitm_cache[c_store_key] = static_hits

        na = min(len(active_vals), 512)
        if na > 0:
            self._act_buf[:na] = active_vals[:na] if len(active_vals) <= 512 else active_vals[-na:]
            Ka = min(8, K)
            oa = (ctypes.c_uint64 * Ka)()
            oq = (ctypes.c_uint64 * Ka)()
            or_ = (ctypes.c_uint64 * Ka)()
            osgn = (ctypes.c_int * Ka)()
            osc = (ctypes.c_int * Ka)()
            nh_a = self.clib.fe_mitm_probe(
                self.ctx, self.univ_ctx, ctypes.c_uint64(tgt), ctypes.c_uint64(self.vl),
                self._act_buf, na, ctypes.c_uint32(0), Ka, oa, oq, or_, osgn, osc
            )
            act_hits = [(oa[i], oq[i], or_[i], osgn[i], osc[i]) for i in range(nh_a)]
            combined = act_hits + static_hits
        else:
            combined = list(static_hits)

        combined.sort(key=lambda x: x[4])
        return combined[:K]

    def screen_smooth_offsets(
        self, tgt: int, k_cands: list[int], primes: list[int], top_m: int = 24
    ) -> list[int]:
        """Rank offset candidates `T + k` by C99 trial-factor smoothness in <1ms."""
        if not k_cands:
            return []
        if self.clib is None:
            return k_cands[:top_m]
        nk = len(k_cands)
        np = len(primes)
        k_arr = (ctypes.c_int32 * nk)(*k_cands)
        p_arr = (ctypes.c_uint32 * np)(*primes)
        out_arr = (ctypes.c_int32 * nk)()
        self.clib.fe_screen_smooth(
            ctypes.c_uint64(tgt), ctypes.c_uint64(self.vl),
            k_arr, nk, p_arr, np, out_arr
        )
        ranked = sorted(zip(out_arr, k_cands), key=lambda x: x[0])
        return [k for sc, k in ranked[:top_m] if sc < 9999]

    def act_probe(
        self, tgt: int, active_sorted: list[int], K: int = 12, *, fast: bool = False
    ) -> list[tuple[str, int, int, int, int, int, int, int, int]]:
        """
        C99 Dynamic Active-Pair Virtual Dictionary Probe:
        Builds sorted 1-op virtual hubs `E = a1 <op> a2` (+, -, *) over active nodes
        and probes `E +- gap`, `E * q +- gap` (q in D_local U U), and two-pointer
        `E * d_local +- gap`. Caches the compiled `ActPairSet` across identical active sets.
        """
        if len(active_sorted) < 2 or tgt <= 0 or tgt > self.vl:
            return []
        max_act_ap = 72 if fast else 128
        if len(active_sorted) <= max_act_ap:
            act_sub = active_sorted
        else:
            pw_cap = max_act_ap // 3
            small_pw = [a for a in active_sorted if a <= 262144 or a in self.powers][:pw_cap]
            sp_set = set(small_pw)
            rem_pool = [a for a in active_sorted if a not in sp_set]
            rem_k = max_act_ap - len(small_pw)
            mid_k = rem_k // 3
            tail_k = rem_k - mid_k
            tail_hi = rem_pool[-tail_k:] if tail_k > 0 else []
            front = rem_pool[: len(rem_pool) - tail_k] if tail_k > 0 else rem_pool
            step_m = max(1, len(front) // max(1, mid_k))
            mid_part = front[::step_m][:mid_k] if (front and mid_k > 0) else []
            act_sub = sorted(small_pw + mid_part + tail_hi)
        if len(act_sub) < 2:
            return []

        act_full = active_sorted[-512:] if len(active_sorted) > 512 else active_sorted
        c_key = (tgt, self.univ_ctx is not None, tuple(act_full))
        cached = self._act_probe_cache.get(c_key)
        if cached is not None:
            return cached[:K]
        if fast:
            c_key_f = (tgt, self.univ_ctx is not None, True, tuple(act_full))
            cached_f = self._act_probe_cache.get(c_key_f)
            if cached_f is not None:
                return cached_f[:K]

        if self.clib is None or self.ctx is None:
            return []

        key = (tuple(act_sub), self.vl)
        if self._act_key != key:
            if self._act_ptr is not None:
                self.clib.fe_act_pairs_free(self._act_ptr)
                self._act_ptr = None
            na = len(act_sub)
            self._act_ap_buf[:na] = act_sub
            self._act_ptr = self.clib.fe_act_pairs_create(
                self._act_ap_buf, na, ctypes.c_uint64(self.vl)
            )
            self._act_key = key

        if not self._act_ptr:
            return []

        nf = len(act_full)
        self._act_buf[:nf] = act_full
        Kq = min(32, max(K, 12))
        p2_stride = 6 if fast else 1
        nh = int(
            self.clib.fe_act_probe(
                self._act_ptr,
                self.ctx,
                self.univ_ctx,
                self._act_buf,
                nf,
                ctypes.c_uint64(tgt),
                ctypes.c_uint64(self.vl),
                Kq,
                p2_stride,
                self._ap_op,
                self._ap_a,
                self._ap_b,
                self._ap_comb,
                self._ap_d,
                self._ap_prod,
                self._ap_gap,
                self._ap_sgn,
                self._ap_sc,
            )
        )
        res = [
            (
                _OP_MAP[int(self._ap_op[i])],
                int(self._ap_a[i]),
                int(self._ap_b[i]),
                int(self._ap_comb[i]),
                int(self._ap_d[i]),
                int(self._ap_prod[i]),
                int(self._ap_gap[i]),
                int(self._ap_sgn[i]),
                int(self._ap_sc[i]),
            )
            for i in range(nh)
        ]
        if len(self._act_probe_cache) >= 2048:
            self._act_probe_cache.clear()
        store_key = (tgt, self.univ_ctx is not None, True, tuple(act_full)) if fast else c_key
        self._act_probe_cache[store_key] = res
        return res[:K]

    def bidir_probe(
        self, tgt: int, active_sorted: list[int], K: int = 12, *, fast: bool = False
    ) -> list[tuple[int, int, int, int, int, int, int, int, int, int, int]]:
        """
        Simultaneous C99 Forward-P2 x Backward-Shift/Divisor Probe:
        Returns tuples `(d1, d2, pv, gq, sgn_q, d3, r, sgn_r, sh, sgn_sh, est_sc)`.
        """
        if self.clib is None or self.ctx is None or self.p2_size == 0 or tgt < (1 << 20):
            return []
        act_full = active_sorted[-512:] if len(active_sorted) > 512 else active_sorted
        c_key = (tgt, self.univ_ctx is not None, tuple(act_full))
        cached = self._bidir_cache.get(c_key)
        if cached is not None:
            return cached[:K]
        if fast:
            cached_f = self._bidir_cache.get((tgt, self.univ_ctx is not None, True, tuple(act_full)))
            if cached_f is not None:
                return cached_f[:K]

        # Shift candidates: {0}, active hubs/non-powers, powers of 2 (<= 2^44), seeds, tiny smalls
        sh_vals: list[int] = [0]
        sh_costs: list[int] = [0]
        seen_sh = {0}
        act_set = set(active_sorted)
        for a in reversed(act_full):
            if 1 <= a < tgt and a not in seen_sh:
                seen_sh.add(a)
                sh_vals.append(a)
                sh_costs.append(0)
                if len(sh_vals) >= 40:
                    break
        for sv in sorted(self.seeds_set):
            if 1 <= sv < tgt and sv not in seen_sh:
                seen_sh.add(sv)
                sh_vals.append(sv)
                sh_costs.append(0)
        for c_small in (1, 2, 3, 4, 5, 6, 8, 12, 16, 32, 64):
            if c_small < tgt and c_small not in seen_sh and self.has(c_small):
                seen_sh.add(c_small)
                sh_vals.append(c_small)
                sh_costs.append(0 if c_small in act_set else self.lookup_cost(c_small))
        for pw in sorted(self.powers):
            if 64 < pw <= (1 << 44) and pw < tgt and pw not in seen_sh:
                seen_sh.add(pw)
                sh_vals.append(pw)
                sh_costs.append(0 if pw in act_set else self.lookup_cost(pw))
            if len(sh_vals) >= 96:
                break

        na = min(len(act_full), 512)
        self._act_buf[:na] = act_full[:na]
        nsh = len(sh_vals)
        sh_arr = (ctypes.c_uint64 * nsh)(*sh_vals)
        shc_arr = (ctypes.c_int * nsh)(*sh_costs)
        Kq = min(32, max(K, 12))
        od1 = (ctypes.c_uint64 * Kq)()
        od2 = (ctypes.c_uint64 * Kq)()
        opv = (ctypes.c_uint64 * Kq)()
        ogq = (ctypes.c_uint64 * Kq)()
        osgq = (ctypes.c_int * Kq)()
        od3 = (ctypes.c_uint64 * Kq)()
        or_ = (ctypes.c_uint64 * Kq)()
        osgr = (ctypes.c_int * Kq)()
        osh = (ctypes.c_uint64 * Kq)()
        osgsh = (ctypes.c_int * Kq)()
        osc = (ctypes.c_int * Kq)()
        max_divs = int(self.profile.get("bidir_divs", 2000))
        if fast:
            max_divs = max(400, max_divs // 2)
        nh = int(
            self.clib.fe_bidir_probe(
                self.ctx, self.univ_ctx, ctypes.c_uint64(tgt), ctypes.c_uint64(self.vl),
                self._act_buf, na, sh_arr, shc_arr, nsh, max_divs, Kq,
                od1, od2, opv, ogq, osgq, od3, or_, osgr, osh, osgsh, osc,
            )
        )
        res = [
            (
                int(od1[i]), int(od2[i]), int(opv[i]), int(ogq[i]), int(osgq[i]),
                int(od3[i]), int(or_[i]), int(osgr[i]), int(osh[i]), int(osgsh[i]),
                int(osc[i]),
            )
            for i in range(nh)
        ]
        if len(self._bidir_cache) >= 4096:
            self._bidir_cache.clear()
        store_b_key = (tgt, self.univ_ctx is not None, True, tuple(act_full)) if fast else c_key
        self._bidir_cache[store_b_key] = res
        return res[:K]

    def discover_bidir_hubs(self, targets: list[int], K: int = 6) -> list[int]:
        """Find shared high-bit quotient hubs across >= 2 targets via C99 backward sweep."""
        if self.clib is None or self.ctx is None or len(targets) < 2 or self.vl < (1 << 24):
            return []
        nt = min(len(targets), 256)
        t_arr = (ctypes.c_uint64 * nt)(*targets[:nt])
        out_arr = (ctypes.c_uint64 * K)()
        max_divs = min(2000, int(self.profile.get("bidir_divs", 1600)))
        nh = int(self.clib.fe_bidir_hubs(self.ctx, t_arr, nt, max_divs, K, out_arr))
        return [int(out_arr[i]) for i in range(nh)]

    def deep_bidir_probe(
        self, tgt: int, active_sorted: list[int], beam_w: int = 72, max_depth: int = 5, K: int = 8, *, fast: bool = False
    ) -> list[dict]:
        """
        C99 5-layer Pruned Bidirectional BFS Tree v2 returning verified step chains:
        each entry has {'leaf', 'sc', 'p2', 'steps': [(kind, sgn, mul, rem, parent), ...]}.
        """
        if self.clib is None or self.ctx is None or tgt <= 100 or tgt > self.vl:
            return []
        act_full = active_sorted[-512:] if len(active_sorted) > 512 else active_sorted
        c_key = (tgt, self.univ_ctx is not None, tuple(act_full))
        cached = self._deep_bidir_cache.get(c_key)
        if cached is not None:
            return cached[:K]
        if fast:
            c_key_f = (tgt, self.univ_ctx is not None, True, tuple(act_full))
            cached_f = self._deep_bidir_cache.get(c_key_f)
            if cached_f is not None:
                return cached_f[:K]
            beam_w = min(beam_w, 36)
            max_depth = min(max_depth, 4)

        na = min(len(act_full), 512)
        self._act_buf[:na] = act_full[:na]
        Kq = min(16, max(K, 8))
        stride = 7
        out_leaf = (ctypes.c_uint64 * Kq)()
        out_sc = (ctypes.c_int32 * Kq)()
        out_nsteps = (ctypes.c_int32 * Kq)()
        out_kind = (ctypes.c_uint8 * (Kq * stride))()
        out_sgn = (ctypes.c_uint8 * (Kq * stride))()
        out_mul = (ctypes.c_uint64 * (Kq * stride))()
        out_rem = (ctypes.c_uint64 * (Kq * stride))()
        out_parent = (ctypes.c_uint64 * (Kq * stride))()
        out_p2_d1 = (ctypes.c_uint64 * Kq)()
        out_p2_d2 = (ctypes.c_uint64 * Kq)()
        out_p2_gq = (ctypes.c_uint64 * Kq)()
        out_p2_sgn = (ctypes.c_int * Kq)()

        nh = int(
            self.clib.fe_deep_bidir(
                self.ctx, self.univ_ctx, ctypes.c_uint64(tgt), ctypes.c_uint64(self.vl),
                self._act_buf, na, int(beam_w), int(max_depth), Kq,
                out_leaf, out_sc, out_nsteps,
                out_kind, out_sgn, out_mul, out_rem, out_parent,
                out_p2_d1, out_p2_d2, out_p2_gq, out_p2_sgn,
            )
        )
        res: list[dict] = []
        for hi in range(nh):
            nst = int(out_nsteps[hi])
            base = hi * stride
            steps = [
                (
                    int(out_kind[base + s]),
                    int(out_sgn[base + s]),
                    int(out_mul[base + s]),
                    int(out_rem[base + s]),
                    int(out_parent[base + s]),
                )
                for s in range(nst)
            ]
            d1 = int(out_p2_d1[hi])
            p2 = (d1, int(out_p2_d2[hi]), int(out_p2_gq[hi]), int(out_p2_sgn[hi])) if d1 > 0 else None
            res.append({"leaf": int(out_leaf[hi]), "sc": int(out_sc[hi]), "p2": p2, "steps": steps})

        if len(self._deep_bidir_cache) >= 2048:
            self._deep_bidir_cache.clear()
        store_db_k = (tgt, self.univ_ctx is not None, True, tuple(act_full)) if fast else c_key
        self._deep_bidir_cache[store_db_k] = res
        return res[:K]

    def discover_steiner_bridges(
        self, targets: list[int], max_diff: int = 65536, K: int = 24
    ) -> list[dict]:
        """Discover cross-target backward quotient near-bridges `|q1 - q2| <= max_diff` in C99."""
        if self.clib is None or self.ctx is None or len(targets) < 2 or self.vl < (1 << 24):
            return []
        nt = min(len(targets), 256)
        t_arr = (ctypes.c_uint64 * nt)(*targets[:nt])
        Kq = min(32, max(K, 1))
        ot1 = (ctypes.c_int * Kq)()
        ot2 = (ctypes.c_int * Kq)()
        oq1 = (ctypes.c_uint64 * Kq)()
        od1 = (ctypes.c_uint64 * Kq)()
        or1 = (ctypes.c_uint64 * Kq)()
        os1 = (ctypes.c_int * Kq)()
        oq2 = (ctypes.c_uint64 * Kq)()
        od2 = (ctypes.c_uint64 * Kq)()
        or2 = (ctypes.c_uint64 * Kq)()
        os2 = (ctypes.c_int * Kq)()
        osav = (ctypes.c_int32 * Kq)()
        nh = int(
            self.clib.fe_steiner_bridges(
                self.ctx, t_arr, nt, 700, ctypes.c_uint64(max_diff), Kq,
                ot1, ot2, oq1, od1, or1, os1, oq2, od2, or2, os2, osav,
            )
        )
        return [
            {
                "t1": targets[int(ot1[i])],
                "t2": targets[int(ot2[i])],
                "q1": int(oq1[i]),
                "d1": int(od1[i]),
                "r1": int(or1[i]),
                "s1": "+" if int(os1[i]) == 1 else "-",
                "q2": int(oq2[i]),
                "d2": int(od2[i]),
                "r2": int(or2[i]),
                "s2": "+" if int(os2[i]) == 1 else "-",
                "saving": int(osav[i]),
            }
            for i in range(nh)
        ]

    def discover_shared_muls(self, targets: list[int], K: int = 12) -> list[int]:
        """Discover 14..50b shared composite multipliers factoring multiple targets."""
        hi_tgts = sorted({t for t in targets if t >= (1 << 16)}, reverse=True)
        if len(hi_tgts) < 3 or self.vl < (1 << 18):
            return []
        Kq = min(32, max(1, int(K)))
        if self.clib is not None and self.ctx is not None:
            nt = min(len(hi_tgts), 64)
            t_arr = (ctypes.c_uint64 * nt)(*hi_tgts[:nt])
            om = (ctypes.c_uint64 * Kq)()
            oh = (ctypes.c_int32 * Kq)()
            os_ = (ctypes.c_int32 * Kq)()
            nh = int(self.clib.fe_find_shared_muls(self.ctx, t_arr, nt, Kq, om, oh, os_))
            return [int(om[i]) for i in range(nh)]

        # Pure-Python fallback
        cands = [v for v in self.D_sorted if 16 <= v.bit_length() <= 34]
        if not cands:
            return []
        stride = max(1, len(cands) // 256)
        scored: list[tuple[int, int]] = []
        for mv in cands[::stride][:256]:
            hits = 0
            sum_rc = 0
            for tv in hi_tgts[:24]:
                if mv >= (tv >> 1):
                    continue
                q = (tv + (mv >> 1)) // mv
                if q >= 2 and (q <= 4096 or self.has(q)):
                    r = abs(tv - mv * q)
                    if r == 0 or r <= 64 or (r <= (mv >> 4) and self.has(r)):
                        hits += 1
                        sum_rc += r.bit_length() // 3
            if hits >= 3:
                scored.append(((hits - 1) * mv.bit_length() - sum_rc, mv))
        scored.sort(reverse=True)
        return [mv for _, mv in scored[:Kq]]


def solve_value_beam_defs(
    seeds_in: list[int],
    targets_in: list[int],
    value_limit: int,
    *,
    beam_w: int = 256,
    max_steps: int = 64,
    local_ctx: Optional[int] = None,
    use_univ: bool = True,
) -> Optional[dict[int, tuple[str, int, int]]]:
    """Run C99 Range-Pruned Value-Set Tree Search and return raw DAG defs (no compiler overhead)."""
    seeds = sorted(set(seeds_in))
    targets = sorted(set(targets_in) - set(seeds))
    if not targets:
        return {}
    if (
        value_limit >= (1 << 63)
        or not seeds
        or len(seeds) >= 120
        or len(targets) > 63
        or any(t <= 0 or t > value_limit for t in targets)
    ):
        return None

    clib = get_clib()
    if clib is None:
        return None

    s_arr = (ctypes.c_uint64 * len(seeds))(*seeds)
    t_arr = (ctypes.c_uint64 * len(targets))(*targets)
    out_op = (ctypes.c_uint8 * max_steps)()
    out_a = (ctypes.c_uint64 * max_steps)()
    out_b = (ctypes.c_uint64 * max_steps)()
    out_r = (ctypes.c_uint64 * max_steps)()

    univ_p = get_live_univ_ctx() if use_univ else None
    k = int(
        clib.fe_value_beam64(
            s_arr, len(seeds),
            t_arr, len(targets),
            ctypes.c_uint64(value_limit),
            int(beam_w), int(max_steps),
            local_ctx, univ_p,
            out_op, out_a, out_b, out_r,
        )
    )
    if k <= 0:
        return None

    defs: dict[int, tuple[str, int, int]] = {}
    for i in range(k):
        op_code = int(out_op[i])
        if op_code not in _OP_MAP:
            return None
        defs[int(out_r[i])] = (_OP_MAP[op_code], int(out_a[i]), int(out_b[i]))
    return defs


def solve_value_beam(
    puzzle: Puzzle,
    *,
    beam_w: int = 160,
    max_steps: int = 44,
    local_ctx: Optional[int] = None,
    use_univ: bool = True,
) -> Optional[list[Instruction]]:
    """
    Run C99 64-bit Range-Pruned Value-Set Tree Search and compile its acyclic DAG into `Instruction`s.
    """
    defs = solve_value_beam_defs(
        puzzle.seeds,
        puzzle.targets,
        puzzle.value_limit,
        beam_w=beam_w,
        max_steps=max_steps,
        local_ctx=local_ctx,
        use_univ=use_univ,
    )
    if defs is None:
        return None
    if not defs:
        return []

    from src.dag_compiler import compile_dag
    from src.postpass import remove_dead_ops

    return remove_dead_ops(puzzle, compile_dag(puzzle, defs, n_trials=24))
