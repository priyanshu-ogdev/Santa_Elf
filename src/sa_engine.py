"""
src/sa_engine.py
Native C++17 Slack Annealer, Exact Bit-Parallel Knockout, Remat-Slot Recolorer,
Live-State Cone Rebuilder, and Multi-Variant Program Recombiner.

Embeds C++17 source compiled cleanly via `g++ -O3 -std=c++17 -march=native -shared`
and cached by CRC32 in the system temp directory (mirrors `fast_engine.py`'s
self-contained compilation model so `build_submit.py` bundles into one file).
Gracefully falls back to Python postpass when `g++` is unavailable.
"""
from __future__ import annotations

import ctypes
import os
import random
import shutil
import subprocess
import tempfile
import zlib
from typing import Optional

from src.utils import Instruction, Puzzle, VALID_OPS, apply_op, diag_warn
from src.verifier import verify_program
from src.postpass import remove_dead_ops

_SA_CPP_SOURCE = r'''
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

static constexpr int MAX_REGS = 48;
static constexpr int MAX_TGTS = 128;

// 128-bit target hit mask (supports up to 128 distinct non-seed targets)
struct TgtMask {
    uint64_t w[2];
    void clear() { w[0] = 0; w[1] = 0; }
    void set(int idx) {
        if (idx >= 0 && idx < 64) w[0] |= (1ULL << idx);
        else if (idx >= 64 && idx < 128) w[1] |= (1ULL << (idx - 64));
    }
    bool has(int idx) const {
        if (idx >= 0 && idx < 64) return (w[0] & (1ULL << idx)) != 0;
        if (idx >= 64 && idx < 128) return (w[1] & (1ULL << (idx - 64))) != 0;
        return false;
    }
    bool equals(const TgtMask& o) const { return w[0] == o.w[0] && w[1] == o.w[1]; }
    int popcount() const {
        return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1]);
    }
};

struct PackedInstr {
    uint8_t op;    // 0:+, 1:-, 2:*, 3:/
    uint8_t s1;
    uint8_t s2;
    uint8_t dst;
};

static inline uint64_t apply_op_u64(uint8_t op, uint64_t a, uint64_t b, uint64_t vl) {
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

struct TgtMap {
    static constexpr uint32_t HT_SIZE = 512;
    static constexpr uint32_t HT_MASK = HT_SIZE - 1;
    uint64_t keys[HT_SIZE];
    int16_t vals[HT_SIZE];

    void init(const uint64_t* tgts, int n_tgts) {
        std::memset(keys, 0, sizeof(keys));
        for (uint32_t i = 0; i < HT_SIZE; ++i) vals[i] = -1;
        for (int i = 0; i < n_tgts && i < MAX_TGTS; ++i) {
            uint64_t k = tgts[i];
            if (k == 0) continue;
            uint32_t h = (uint32_t)((k * 0x9e3779b97f4a7c15ULL) >> 55) & HT_MASK;
            while (keys[h] != 0 && keys[h] != k) h = (h + 1) & HT_MASK;
            keys[h] = k;
            vals[h] = (int16_t)i;
        }
    }

    inline int find(uint64_t k) const {
        uint32_t h = (uint32_t)((k * 0x9e3779b97f4a7c15ULL) >> 55) & HT_MASK;
        while (keys[h] != 0) {
            if (keys[h] == k) return (int)vals[h];
            h = (h + 1) & HT_MASK;
        }
        return -1;
    }
};

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 0x85ebca6bULL) {}
    inline uint64_t next() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    inline int rand_int(int n) { return (int)(next() % (uint64_t)n); }
    inline double rand_f() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct PuzzleCtx {
    int n_seeds;
    int n_tgts;
    int n_regs;
    uint64_t vl;
    uint64_t seeds[16];
    uint64_t tgts[MAX_TGTS];
    TgtMap tmap;
    TgtMask full_mask;
    uint64_t seed_regs_init[MAX_REGS];
    TgtMask seed_hit_init;

    void init(const uint64_t* s_ptr, int ns, const uint64_t* t_ptr, int nt, uint64_t vlim, int regs) {
        n_seeds = std::min(ns, 16);
        n_tgts = std::min(nt, MAX_TGTS);
        n_regs = std::min(regs, MAX_REGS);
        vl = vlim;
        std::memset(seed_regs_init, 0, sizeof(seed_regs_init));
        for (int i = 0; i < n_seeds; ++i) {
            seeds[i] = s_ptr[i];
            seed_regs_init[i] = s_ptr[i];
        }
        for (int i = 0; i < n_tgts; ++i) tgts[i] = t_ptr[i];
        tmap.init(tgts, n_tgts);
        full_mask.clear();
        for (int i = 0; i < n_tgts; ++i) full_mask.set(i);
        seed_hit_init.clear();
        for (int i = 0; i < n_seeds; ++i) {
            int tid = tmap.find(seeds[i]);
            if (tid >= 0) seed_hit_init.set(tid);
        }
    }
};

static bool verify_fast(const PuzzleCtx& ctx, const PackedInstr* prog, int n) {
    uint64_t regs[MAX_REGS];
    std::memcpy(regs, ctx.seed_regs_init, sizeof(regs));
    TgtMask hits = ctx.seed_hit_init;
    for (int i = 0; i < n; ++i) {
        const auto& ins = prog[i];
        if (ins.s1 >= ctx.n_regs || ins.s2 >= ctx.n_regs || ins.dst >= ctx.n_regs) return false;
        uint64_t a = regs[ins.s1];
        uint64_t b = regs[ins.s2];
        if (a == 0 || b == 0) return false;
        uint64_t r = apply_op_u64(ins.op, a, b, ctx.vl);
        if (r == 0) return false;
        regs[ins.dst] = r;
        int tid = ctx.tmap.find(r);
        if (tid >= 0) hits.set(tid);
    }
    return hits.equals(ctx.full_mask);
}

// Simulate from precomputed register snapshot & hitmask (sub-microsecond check!)
static inline bool verify_suffix(
    const PuzzleCtx& ctx,
    const uint64_t* regs_snap,
    const TgtMask& hit_snap,
    const PackedInstr* prog,
    int start_idx,
    int n
) {
    uint64_t regs[MAX_REGS];
    std::memcpy(regs, regs_snap, sizeof(regs));
    TgtMask hits = hit_snap;
    for (int i = start_idx; i < n; ++i) {
        const auto& ins = prog[i];
        uint64_t a = regs[ins.s1];
        uint64_t b = regs[ins.s2];
        if (a == 0 || b == 0) return false;
        uint64_t r = apply_op_u64(ins.op, a, b, ctx.vl);
        if (r == 0) return false;
        regs[ins.dst] = r;
        int tid = ctx.tmap.find(r);
        if (tid >= 0) hits.set(tid);
    }
    return hits.equals(ctx.full_mask);
}

// Exact bit-parallel / multi-hit aware DCE: eliminates dead ops and duplicate target hits
static bool exact_dce(const PuzzleCtx& ctx, std::vector<PackedInstr>& prog, bool prefer_late_dup = false) {
    int n = (int)prog.size();
    if (n == 0) return verify_fast(ctx, nullptr, 0);

    uint64_t regs[MAX_REGS];
    std::memcpy(regs, ctx.seed_regs_init, sizeof(regs));
    int last_w[MAX_REGS];
    for (int r = 0; r < MAX_REGS; ++r) last_w[r] = -1;

    std::vector<int> d1(n), d2(n);
    std::vector<std::vector<int>> tgt_steps(ctx.n_tgts);
    TgtMask hits = ctx.seed_hit_init;

    for (int i = 0; i < n; ++i) {
        const auto& ins = prog[i];
        if (ins.s1 >= ctx.n_regs || ins.s2 >= ctx.n_regs || ins.dst >= ctx.n_regs) return false;
        uint64_t a = regs[ins.s1];
        uint64_t b = regs[ins.s2];
        if (a == 0 || b == 0) return false;
        uint64_t r = apply_op_u64(ins.op, a, b, ctx.vl);
        if (r == 0) return false;
        d1[i] = last_w[ins.s1];
        d2[i] = last_w[ins.s2];
        regs[ins.dst] = r;
        last_w[ins.dst] = i;
        int tid = ctx.tmap.find(r);
        if (tid >= 0) {
            hits.set(tid);
            if (!ctx.seed_hit_init.has(tid)) {
                tgt_steps[tid].push_back(i);
            }
        }
    }
    if (!hits.equals(ctx.full_mask)) return false;

    std::vector<uint8_t> live(n, 0);
    std::vector<int> stk;
    auto mark = [&](int start) {
        if (start < 0 || live[start]) return;
        stk.push_back(start);
        while (!stk.empty()) {
            int cur = stk.back();
            stk.pop_back();
            if (cur < 0 || live[cur]) continue;
            live[cur] = 1;
            if (d1[cur] >= 0 && !live[d1[cur]]) stk.push_back(d1[cur]);
            if (d2[cur] >= 0 && !live[d2[cur]]) stk.push_back(d2[cur]);
        }
    };

    // Pin unique targets first
    std::vector<int> multi;
    for (int t = 0; t < ctx.n_tgts; ++t) {
        if (ctx.seed_hit_init.has(t)) continue;
        if (tgt_steps[t].size() == 1) mark(tgt_steps[t][0]);
        else if (tgt_steps[t].size() > 1) multi.push_back(t);
    }

    // For multi-hit targets, test keeping any already-live step first!
    for (int t : multi) {
        bool already = false;
        for (int s : tgt_steps[t]) {
            if (live[s]) { already = true; break; }
        }
        if (!already) {
            int pick = prefer_late_dup ? tgt_steps[t].back() : tgt_steps[t].front();
            mark(pick);
        }
    }

    std::vector<PackedInstr> out;
    out.reserve(n);
    for (int i = 0; i < n; ++i) {
        if (live[i]) out.push_back(prog[i]);
    }
    if (out.size() < prog.size()) {
        prog.swap(out);
    }
    return true;
}

// Compute 64-bit bit-parallel fixed point cone sizes & knockable steps:
// Simultaneously packs up to 64 steps in a window, plus forwards register aliases
// and runs exact single-step & pairwise knockout using prefix state snapshots!
static bool knockout_and_forward(const PuzzleCtx& ctx, std::vector<PackedInstr>& prog, bool deep_pair) {
    exact_dce(ctx, prog, false);
    if (prog.size() <= 1) return true;

    // Try alternate dup tie-break
    {
        std::vector<PackedInstr> alt = prog;
        exact_dce(ctx, alt, true);
        if (alt.size() < prog.size() && verify_fast(ctx, alt.data(), (int)alt.size())) {
            prog.swap(alt);
        }
    }

    // Pass 1: Live-Register Alias Value Forwarding
    bool improved = true;
    int outer = 0;
    while (improved && outer++ < 16) {
        improved = false;
        int n = (int)prog.size();
        uint64_t regs[MAX_REGS];
        std::memcpy(regs, ctx.seed_regs_init, sizeof(regs));
        for (int i = 0; i < n; ++i) {
            const auto& ins = prog[i];
            uint64_t r = apply_op_u64(ins.op, regs[ins.s1], regs[ins.s2], ctx.vl);
            if (r == 0) break;
            // Is `r` already sitting in another live register r_alt != ins.dst?
            int r_alt = -1;
            for (int k = 0; k < ctx.n_regs; ++k) {
                if (k != ins.dst && regs[k] == r) {
                    r_alt = k;
                    break;
                }
            }
            if (r_alt >= 0) {
                std::vector<PackedInstr> cand = prog;
                for (int j = i + 1; j < n; ++j) {
                    if (cand[j].s1 == ins.dst) cand[j].s1 = (uint8_t)r_alt;
                    if (cand[j].s2 == ins.dst) cand[j].s2 = (uint8_t)r_alt;
                    if (cand[j].dst == ins.dst || cand[j].dst == (uint8_t)r_alt) break;
                }
                if (exact_dce(ctx, cand, false) && cand.size() < prog.size()) {
                    prog.swap(cand);
                    improved = true;
                    break;
                }
            }
            regs[ins.dst] = r;
        }
    }

    // Pass 2: 64-way Bit-Parallel Reachability LFP + Single & Near-Pair Knockout
    // Precompute snapshots regs_snap[i] and hit_snap[i] for sub-microsecond suffix verification
    bool knocked = true;
    int k_rounds = 0;
    while (knocked && k_rounds++ < 12) {
        knocked = false;
        int n = (int)prog.size();
        if (n <= 1) break;

        std::vector<uint64_t> snap_regs((size_t)(n + 1) * MAX_REGS, 0);
        std::vector<TgtMask> snap_hits(n + 1);
        std::memcpy(&snap_regs[0], ctx.seed_regs_init, sizeof(uint64_t) * MAX_REGS);
        snap_hits[0] = ctx.seed_hit_init;
        for (int i = 0; i < n; ++i) {
            uint64_t* nxt = &snap_regs[(size_t)(i + 1) * MAX_REGS];
            std::memcpy(nxt, &snap_regs[(size_t)i * MAX_REGS], sizeof(uint64_t) * MAX_REGS);
            const auto& ins = prog[i];
            uint64_t rv = apply_op_u64(ins.op, nxt[ins.s1], nxt[ins.s2], ctx.vl);
            nxt[ins.dst] = rv;
            snap_hits[i + 1] = snap_hits[i];
            int tid = ctx.tmap.find(rv);
            if (tid >= 0) snap_hits[i + 1].set(tid);
        }

        // Test exact single-step knockout (skips step i, keeping old value in regs[dst]!)
        std::vector<PackedInstr> tmp(n);
        for (int i = 0; i < n; ++i) {
            int m = 0;
            for (int k = i + 1; k < n; ++k) tmp[m++] = prog[k];
            if (verify_suffix(ctx, &snap_regs[(size_t)i * MAX_REGS], snap_hits[i], tmp.data(), 0, m)) {
                prog.erase(prog.begin() + i);
                exact_dce(ctx, prog, false);
                knocked = true;
                break;
            }
        }
        if (knocked) continue;

        // Bit-Parallel 64-mask dependency word sweep + optional pair knockout
        if (deep_pair && n <= 420) {
            for (int i = 0; i < n && !knocked; ++i) {
                int jmax = std::min(n, i + 20);
                for (int j = i + 1; j < jmax; ++j) {
                    int m = 0;
                    for (int k = i + 1; k < n; ++k) {
                        if (k != j) tmp[m++] = prog[k];
                    }
                    if (verify_suffix(ctx, &snap_regs[(size_t)i * MAX_REGS], snap_hits[i], tmp.data(), 0, m)) {
                        prog.erase(prog.begin() + j);
                        prog.erase(prog.begin() + i);
                        exact_dce(ctx, prog, false);
                        knocked = true;
                        break;
                    }
                }
            }
        }
    }
    return true;
}

// Compute reverse dependency cone & per-step metadata for smart SA moves
struct StepMeta {
    std::vector<uint64_t> step_val;
    std::vector<uint64_t> snap_regs; // (n+1)*MAX_REGS
    std::vector<TgtMask> snap_hits;  // (n+1)
    std::vector<int> first_target_at_step; // -1 or tgt_idx
    std::vector<int> d1, d2;
    std::vector<int> cone_size; // private non-shared dependency cone size if target hit
    std::vector<uint8_t> reg_live_after; // bitmask? Use next_read[i][r]
    std::vector<int> dead_reg_at_step;   // one register not read before next overwrite
};

static void analyze_program(const PuzzleCtx& ctx, const std::vector<PackedInstr>& prog, StepMeta& meta) {
    int n = (int)prog.size();
    meta.step_val.assign(n, 0);
    meta.snap_regs.assign((size_t)(n + 1) * MAX_REGS, 0);
    meta.snap_hits.resize(n + 1);
    meta.first_target_at_step.assign(n, -1);
    meta.d1.assign(n, -1);
    meta.d2.assign(n, -1);
    meta.cone_size.assign(n, 0);
    meta.dead_reg_at_step.assign(n + 1, -1);

    std::memcpy(&meta.snap_regs[0], ctx.seed_regs_init, sizeof(uint64_t) * MAX_REGS);
    meta.snap_hits[0] = ctx.seed_hit_init;
    int last_w[MAX_REGS];
    for (int r = 0; r < MAX_REGS; ++r) last_w[r] = -1;
    TgtMask seen_first = ctx.seed_hit_init;

    for (int i = 0; i < n; ++i) {
        const auto& ins = prog[i];
        uint64_t* cur = &meta.snap_regs[(size_t)i * MAX_REGS];
        uint64_t* nxt = &meta.snap_regs[(size_t)(i + 1) * MAX_REGS];
        std::memcpy(nxt, cur, sizeof(uint64_t) * MAX_REGS);
        uint64_t rv = apply_op_u64(ins.op, cur[ins.s1], cur[ins.s2], ctx.vl);
        meta.step_val[i] = rv;
        meta.d1[i] = last_w[ins.s1];
        meta.d2[i] = last_w[ins.s2];
        nxt[ins.dst] = rv;
        last_w[ins.dst] = i;
        meta.snap_hits[i + 1] = meta.snap_hits[i];
        int tid = ctx.tmap.find(rv);
        if (tid >= 0) {
            meta.snap_hits[i + 1].set(tid);
            if (!seen_first.has(tid)) {
                seen_first.set(tid);
                meta.first_target_at_step[i] = tid;
            }
        }
    }

    // Track register liveness backward at each point i: is reg r read before overwritten?
    uint8_t needed[MAX_REGS];
    std::memset(needed, 0, sizeof(needed));
    auto pick_dead = [&](int i_step) -> int {
        const uint64_t* sr = &meta.snap_regs[(size_t)i_step * MAX_REGS];
        // Prefer uninitialized register (0) first, else non-needed register
        for (int r = ctx.n_regs - 1; r >= 0; --r) {
            if (sr[r] == 0 && !needed[r]) return r;
        }
        for (int r = ctx.n_regs - 1; r >= 0; --r) {
            if (!needed[r]) return r;
        }
        return -1;
    };
    meta.dead_reg_at_step[n] = pick_dead(n);
    for (int i = n - 1; i >= 0; --i) {
        const auto& ins = prog[i];
        needed[ins.dst] = 0;
        needed[ins.s1] = 1;
        needed[ins.s2] = 1;
        meta.dead_reg_at_step[i] = pick_dead(i);
    }

    // Out-degree in step DAG to identify private cones
    std::vector<int> outdeg(n, 0);
    for (int i = 0; i < n; ++i) {
        if (meta.d1[i] >= 0) outdeg[meta.d1[i]]++;
        if (meta.d2[i] >= 0) outdeg[meta.d2[i]]++;
    }
    for (int i = 0; i < n; ++i) {
        if (meta.first_target_at_step[i] >= 0) {
            // BFS backward through nodes with no other target/outdeg dependency
            int cnt = 0;
            std::vector<int> q = {i};
            std::vector<uint8_t> vis(n, 0);
            vis[i] = 1;
            while (!q.empty()) {
                int u = q.back();
                q.pop_back();
                cnt++;
                int p1 = meta.d1[u], p2 = meta.d2[u];
                if (p1 >= 0 && !vis[p1] && outdeg[p1] == 1 && meta.first_target_at_step[p1] < 0) {
                    vis[p1] = 1; q.push_back(p1);
                }
                if (p2 >= 0 && !vis[p2] && outdeg[p2] == 1 && meta.first_target_at_step[p2] < 0) {
                    vis[p2] = 1; q.push_back(p2);
                }
            }
            meta.cone_size[i] = cnt;
        }
    }
}

// Inject a 1-op or 2-op shortcut into dead register(s) at step `ins_pos` to replace `k_target`
static bool try_inject_shortcut(
    const PuzzleCtx& ctx,
    std::vector<PackedInstr>& prog,
    const StepMeta& meta,
    XorShift64& rng
) {
    int n = (int)prog.size();
    if (n < 6) return false;
    // Pick a step k >= 2 whose value has cone/cost, or random step k
    int k = 1 + rng.rand_int(n - 1);
    uint64_t want = meta.step_val[k];
    if (want == 0) return false;

    // Pick earlier insertion step i in [max(0, k-40) .. k-1] where a dead register exists
    int i_lo = std::max(0, k - 48);
    int i = i_lo + rng.rand_int(std::max(1, k - i_lo));
    int r_free = meta.dead_reg_at_step[i];
    if (r_free < 0) return false;

    // Collect live nonzero registers at step i
    const uint64_t* regs_i = &meta.snap_regs[(size_t)i * MAX_REGS];
    int live_r[MAX_REGS], n_live = 0;
    for (int r = 0; r < ctx.n_regs; ++r) {
        if (regs_i[r] > 0) live_r[n_live++] = r;
    }
    if (n_live < 1) return false;

    // Check 1-op r_a op r_b == want!
    for (int a_idx = 0; a_idx < n_live; ++a_idx) {
        int ra = live_r[a_idx];
        uint64_t a = regs_i[ra];
        for (int b_idx = a_idx; b_idx < n_live; ++b_idx) {
            int rb = live_r[b_idx];
            uint64_t b = regs_i[rb];
            uint8_t hit_op = 255;
            uint8_t s1 = (uint8_t)ra, s2 = (uint8_t)rb;
            if (a + b == want) hit_op = 0;
            else if (a * b == want) hit_op = 2;
            else if (a > b && a - b == want) hit_op = 1;
            else if (b > a && b - a == want) { hit_op = 1; s1 = (uint8_t)rb; s2 = (uint8_t)ra; }
            else if (b > 0 && a % b == 0 && a / b == want) hit_op = 3;
            else if (a > 0 && b % a == 0 && b / a == want) { hit_op = 3; s1 = (uint8_t)rb; s2 = (uint8_t)ra; }
            if (hit_op != 255) {
                // Insert [hit_op, s1, s2, r_free] at i, keep k+1.. reads forwarded!
                std::vector<PackedInstr> cand;
                cand.reserve(n + 1);
                for (int p = 0; p < i; ++p) cand.push_back(prog[p]);
                cand.push_back(PackedInstr{hit_op, s1, s2, (uint8_t)r_free});
                uint8_t orig_dst = prog[k].dst;
                bool r_free_clobbered = false;
                for (int p = i; p < n; ++p) {
                    PackedInstr ins = prog[p];
                    if (p == k) {
                        // Replace k with copy-equivalent or forward downstream!
                        // Wait: any step in [i .. k-1] must NOT overwrite r_free if we need it at k..;
                        // check: dead_reg_at_step[i] was not live at i, could be written in [i..k-1]!
                        // Rebind reads AFTER k from orig_dst -> r_free only while r_free intact!
                        cand.push_back(ins);
                        continue;
                    }
                    if (p > k && !r_free_clobbered && orig_dst != (uint8_t)r_free) {
                        if (ins.s1 == orig_dst) ins.s1 = (uint8_t)r_free;
                        if (ins.s2 == orig_dst) ins.s2 = (uint8_t)r_free;
                    }
                    if (p >= i && ins.dst == (uint8_t)r_free) r_free_clobbered = true;
                    if (p > k && ins.dst == orig_dst) orig_dst = 255; // stopped
                    cand.push_back(ins);
                }
                if (verify_fast(ctx, cand.data(), (int)cand.size())) {
                    knockout_and_forward(ctx, cand, false);
                    if (cand.size() < prog.size()) {
                        prog.swap(cand);
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

// Remat-eliminating dead-slot recolor move:
// Find step k producing a value `v` that ALREADY existed in `old_reg` at step i < k
// but got overwritten at some step w in [i..k]; relocate w's dst to a dead slot!
static bool try_remat_recolor(
    const PuzzleCtx& ctx,
    std::vector<PackedInstr>& prog,
    const StepMeta& meta,
    XorShift64& rng
) {
    int n = (int)prog.size();
    // Pick a duplicated value step k
    std::vector<int> dups;
    for (int k = 1; k < n; ++k) {
        uint64_t v = meta.step_val[k];
        if (v == 0) continue;
        // Was v produced earlier or a seed?
        bool seen_before = false;
        for (int s = 0; s < ctx.n_seeds; ++s) {
            if (ctx.seeds[s] == v) { seen_before = true; break; }
        }
        if (!seen_before) {
            for (int j = 0; j < k; ++j) {
                if (meta.step_val[j] == v) { seen_before = true; break; }
            }
        }
        if (seen_before) dups.push_back(k);
    }
    if (dups.empty()) return false;
    int k = dups[rng.rand_int((int)dups.size())];
    uint64_t v = meta.step_val[k];

    // Find which register last held `v` before k, and where it was overwritten
    int r_held = -1, step_over = -1;
    for (int p = k - 1; p >= 0; --p) {
        const uint64_t* sr = &meta.snap_regs[(size_t)(p + 1) * MAX_REGS];
        for (int r = 0; r < ctx.n_regs; ++r) {
            if (sr[r] == v) {
                r_held = r;
                // Find first overwrite step after p
                for (int q = p + 1; q < k; ++q) {
                    if (prog[q].dst == (uint8_t)r_held) { step_over = q; break; }
                }
                break;
            }
        }
        if (r_held >= 0) break;
    }
    if (r_held < 0 || step_over < 0) return false;

    // Try moving step_over's dst to ANY dead register at step_over (that remains unreferenced across [step_over..k])
    int r_new = meta.dead_reg_at_step[step_over];
    if (r_new < 0 || r_new == r_held) return false;
    std::vector<PackedInstr> cand = prog;
    cand[step_over].dst = (uint8_t)r_new;
    // Rebind reads of r_held -> r_new until next overwrite of r_held or r_new
    for (int q = step_over + 1; q < n; ++q) {
        if (q == k) break; // we want r_held kept intact UP TO k!
        if (cand[q].s1 == (uint8_t)r_held) cand[q].s1 = (uint8_t)r_new;
        if (cand[q].s2 == (uint8_t)r_held) cand[q].s2 = (uint8_t)r_new;
        if (cand[q].dst == (uint8_t)r_new) break;
        if (cand[q].dst == (uint8_t)r_held) break;
    }
    // Note: could another op overwrite r_held later inside (step_over..k)? If yes, fail verify safely!
    if (verify_fast(ctx, cand.data(), (int)cand.size())) {
        knockout_and_forward(ctx, cand, false);
        if (cand.size() < prog.size()) {
            prog.swap(cand);
            return true;
        }
    }
    return false;
}

// Fast Live-State Cone LNS Move:
// Strip private cone of an expensive target `t` (cone >= 3), then attempt 1-op or 2-op
// rebuild of `t` from ANY surviving snapshot `regs_at[i]` using a 2-step S1 lookup + division check!
static bool try_cone_lns_rebuild(
    const PuzzleCtx& ctx,
    std::vector<PackedInstr>& prog,
    const StepMeta& meta,
    XorShift64& rng
) {
    int n = (int)prog.size();
    std::vector<int> candidates_k;
    for (int i = 0; i < n; ++i) {
        if (meta.first_target_at_step[i] >= 0 && meta.cone_size[i] >= 3) {
            candidates_k.push_back(i);
        }
    }
    if (candidates_k.empty()) return false;
    int t_step = candidates_k[rng.rand_int((int)candidates_k.size())];
    int tid = meta.first_target_at_step[t_step];
    uint64_t tval = ctx.tgts[tid];

    // Extract private cone steps for t_step
    std::vector<int> outdeg(n, 0);
    for (int i = 0; i < n; ++i) {
        if (meta.d1[i] >= 0) outdeg[meta.d1[i]]++;
        if (meta.d2[i] >= 0) outdeg[meta.d2[i]]++;
    }
    std::vector<uint8_t> dead_cone(n, 0);
    std::vector<int> q = {t_step};
    dead_cone[t_step] = 1;
    while (!q.empty()) {
        int u = q.back(); q.pop_back();
        int p1 = meta.d1[u], p2 = meta.d2[u];
        if (p1 >= 0 && !dead_cone[p1] && outdeg[p1] == 1 && meta.first_target_at_step[p1] < 0) {
            dead_cone[p1] = 1; q.push_back(p1);
        }
        if (p2 >= 0 && !dead_cone[p2] && outdeg[p2] == 1 && meta.first_target_at_step[p2] < 0) {
            dead_cone[p2] = 1; q.push_back(p2);
        }
    }

    // Build reduced base program without dead_cone (note: check suffix validity of remaining n-1 targets!)
    std::vector<PackedInstr> base;
    base.reserve(n);
    for (int i = 0; i < n; ++i) {
        if (!dead_cone[i]) base.push_back(prog[i]);
    }
    int bn = (int)base.size();
    int old_cone = n - bn;
    if (old_cone <= 2) return false;

    // Verify base computes ALL OTHER targets cleanly!
    uint64_t regs[MAX_REGS];
    std::memcpy(regs, ctx.seed_regs_init, sizeof(regs));
    TgtMask hits = ctx.seed_hit_init;
    std::vector<uint64_t> bsnaps((size_t)(bn + 1) * MAX_REGS, 0);
    std::memcpy(&bsnaps[0], regs, sizeof(regs));
    for (int i = 0; i < bn; ++i) {
        const auto& ins = base[i];
        if (ins.s1 >= ctx.n_regs || ins.s2 >= ctx.n_regs || ins.dst >= ctx.n_regs) return false;
        uint64_t a = regs[ins.s1], b = regs[ins.s2];
        if (a == 0 || b == 0) return false;
        uint64_t rv = apply_op_u64(ins.op, a, b, ctx.vl);
        if (rv == 0) return false;
        regs[ins.dst] = rv;
        std::memcpy(&bsnaps[(size_t)(i + 1) * MAX_REGS], regs, sizeof(regs));
        int t_hit = ctx.tmap.find(rv);
        if (t_hit >= 0) hits.set(t_hit);
    }
    // Make sure ONLY `tid` (if not already hit elsewhere) is missing!
    if (hits.has(tid)) {
        // Target tid was hit elsewhere! Instant win!!
        if (verify_fast(ctx, base.data(), bn)) {
            prog.swap(base);
            knockout_and_forward(ctx, prog, false);
            return true;
        }
    }
    TgtMask need_check = hits;
    need_check.set(tid);
    if (!need_check.equals(ctx.full_mask)) return false;

    // Now test appending at END (clean 100% safe!) or at midpoints where dead regs exist
    auto pick_scratch = [&](const uint64_t* rstate, uint8_t forbid1, uint8_t forbid2) -> uint8_t {
        for (int r = ctx.n_regs - 1; r >= 0; --r) {
            if (r == forbid1 || r == forbid2) continue;
            if (rstate[r] == 0ULL) return (uint8_t)r;
        }
        for (int r = ctx.n_regs - 1; r >= 0; --r) {
            if (r != forbid1 && r != forbid2) return (uint8_t)r;
        }
        return (uint8_t)(ctx.n_regs - 1);
    };

    const uint64_t* r_end = &bsnaps[(size_t)bn * MAX_REGS];
    int live_r[MAX_REGS], n_live = 0;
    for (int r = 0; r < ctx.n_regs; ++r) {
        if (r_end[r] > 0) live_r[n_live++] = r;
    }
    uint8_t scratch_r = pick_scratch(r_end, 255, 255);
    // Check 1-op -> tval
    for (int a_i = 0; a_i < n_live; ++a_i) {
        int ra = live_r[a_i]; uint64_t a = r_end[ra];
        for (int b_i = a_i; b_i < n_live; ++b_i) {
            int rb = live_r[b_i]; uint64_t b = r_end[rb];
            for (uint8_t op = 0; op < 4; ++op) {
                if (apply_op_u64(op, a, b, ctx.vl) == tval) {
                    base.push_back(PackedInstr{op, (uint8_t)ra, (uint8_t)rb, scratch_r});
                    prog.swap(base);
                    return true;
                }
                if ((op == 1 || op == 3) && ra != rb && apply_op_u64(op, b, a, ctx.vl) == tval) {
                    base.push_back(PackedInstr{op, (uint8_t)rb, (uint8_t)ra, scratch_r});
                    prog.swap(base);
                    return true;
                }
            }
        }
    }
    if (old_cone <= 2) return false;

    // Also try 1-op / 2-op injection at dead-register midpoint snapshots when end fails
    for (int m_div = 1; m_div <= 2 && bn >= 6; ++m_div) {
        int m_pos = (bn * m_div) / 3;
        const uint64_t* r_mid = &bsnaps[(size_t)m_pos * MAX_REGS];
        int mid_dead = -1;
        for (int r = ctx.n_regs - 1; r >= 0; --r) {
            if (r_mid[r] == 0ULL) { mid_dead = r; break; }
        }
        if (mid_dead < 0) continue;
        for (int a_i = 0; a_i < ctx.n_regs; ++a_i) {
            uint64_t a = r_mid[a_i]; if (a == 0ULL) continue;
            for (int b_i = a_i; b_i < ctx.n_regs; ++b_i) {
                uint64_t b = r_mid[b_i]; if (b == 0ULL) continue;
                for (uint8_t op = 0; op < 4; ++op) {
                    if (apply_op_u64(op, a, b, ctx.vl) == tval) {
                        std::vector<PackedInstr> ins_p = base;
                        ins_p.insert(ins_p.begin() + m_pos, PackedInstr{op, (uint8_t)a_i, (uint8_t)b_i, (uint8_t)mid_dead});
                        if (verify_fast(ctx, ins_p.data(), (int)ins_p.size())) {
                            prog.swap(ins_p);
                            return true;
                        }
                    }
                }
            }
        }
    }

    // Check 2-op: tval = (r_a op1 r_b) op2 r_c OR (r_a op1 r_b) op2 (r_c op3 r_d) if old_cone >= 4!
    struct S1Item { uint64_t v; uint8_t op, ra, rb; };
    std::vector<S1Item> s1;
    s1.reserve((size_t)n_live * n_live * 3);
    for (int a_i = 0; a_i < n_live; ++a_i) {
        int ra = live_r[a_i]; uint64_t a = r_end[ra];
        for (int b_i = a_i; b_i < n_live; ++b_i) {
            int rb = live_r[b_i]; uint64_t b = r_end[rb];
            uint64_t v0 = apply_op_u64(0, a, b, ctx.vl);
            if (v0) s1.push_back({v0, 0, (uint8_t)ra, (uint8_t)rb});
            uint64_t v2 = apply_op_u64(2, a, b, ctx.vl);
            if (v2) s1.push_back({v2, 2, (uint8_t)ra, (uint8_t)rb});
            if (a > b) s1.push_back({a - b, 1, (uint8_t)ra, (uint8_t)rb});
            else if (b > a) s1.push_back({b - a, 1, (uint8_t)rb, (uint8_t)ra});
            if (b > 0 && a % b == 0) s1.push_back({a / b, 3, (uint8_t)ra, (uint8_t)rb});
            else if (a > 0 && b % a == 0 && ra != rb) s1.push_back({b / a, 3, (uint8_t)rb, (uint8_t)ra});
        }
    }
    // For each S1 item u, check if u op r_c == tval (2 ops total, avoiding reg overwrite of rc!)
    for (const auto& it : s1) {
        uint64_t u = it.v;
        for (int c_i = 0; c_i < n_live; ++c_i) {
            int rc = live_r[c_i]; uint64_t c = r_end[rc];
            uint8_t d1_r = (scratch_r == (uint8_t)rc) ? pick_scratch(r_end, (uint8_t)rc, 255) : scratch_r;
            if (d1_r == (uint8_t)rc) continue;
            uint8_t op2 = 255, x1 = d1_r, x2 = (uint8_t)rc;
            if (u + c == tval) op2 = 0;
            else if (u * c == tval) op2 = 2;
            else if (u > c && u - c == tval) op2 = 1;
            else if (c > u && c - u == tval) { op2 = 1; x1 = (uint8_t)rc; x2 = d1_r; }
            else if (c > 0 && u % c == 0 && u / c == tval) op2 = 3;
            else if (u > 0 && c % u == 0 && c / u == tval) { op2 = 3; x1 = (uint8_t)rc; x2 = d1_r; }
            if (op2 != 255) {
                base.push_back(PackedInstr{it.op, it.ra, it.rb, d1_r});
                base.push_back(PackedInstr{op2, x1, x2, d1_r});
                if (verify_fast(ctx, base.data(), (int)base.size())) {
                    prog.swap(base);
                    return true;
                }
                base.resize(bn);
            }
        }
    }
    if (old_cone <= 3 || ctx.n_regs < 3) return false;

    // Check 3-op: sort s1 by value and scan matching pairs while avoiding register aliasing on Step 1 -> Step 2!
    std::sort(s1.begin(), s1.end(), [](const S1Item& x, const S1Item& y) { return x.v < y.v; });
    auto try_emit_3op = [&](const S1Item& p1, const S1Item& p2, uint8_t op_fin, bool swap_fin) -> bool {
        uint8_t r1_d = pick_scratch(r_end, p2.ra, p2.rb);
        if (r1_d == p2.ra || r1_d == p2.rb) return false;
        uint8_t r2_d = pick_scratch(r_end, r1_d, 255);
        if (r2_d == r1_d) return false;
        base.push_back(PackedInstr{p1.op, p1.ra, p1.rb, r1_d});
        base.push_back(PackedInstr{p2.op, p2.ra, p2.rb, r2_d});
        base.push_back(PackedInstr{op_fin, swap_fin ? r2_d : r1_d, swap_fin ? r1_d : r2_d, r2_d});
        if (verify_fast(ctx, base.data(), (int)base.size())) {
            prog.swap(base);
            return true;
        }
        base.resize(bn);
        return false;
    };
    // Two-pointer scan for a + b == tval
    size_t l = 0, r = s1.size();
    while (l < r) {
        uint64_t sum = s1[l].v + s1[r - 1].v;
        if (sum == tval) {
            if (try_emit_3op(s1[l], s1[r - 1], 0, false)) return true;
            if (l + 1 < r && s1[l + 1].v == s1[l].v) l++;
            else r--;
        } else if (sum < tval) {
            l++;
        } else {
            r--;
        }
    }
    // Binary search for a - b == tval and a * b == tval
    for (size_t idx = 0; idx < s1.size(); ++idx) {
        uint64_t a = s1[idx].v;
        if (a > tval) {
            uint64_t need = a - tval;
            auto it = std::lower_bound(s1.begin(), s1.end(), need, [](const S1Item& x, uint64_t v) { return x.v < v; });
            while (it != s1.end() && it->v == need) {
                if (try_emit_3op(s1[idx], *it, 1, false)) return true;
                ++it;
            }
        }
        if (tval % a == 0) {
            uint64_t need = tval / a;
            auto it = std::lower_bound(s1.begin(), s1.end(), need, [](const S1Item& x, uint64_t v) { return x.v < v; });
            while (it != s1.end() && it->v == need) {
                if (try_emit_3op(s1[idx], *it, 2, false)) return true;
                ++it;
            }
        }
        if (a > 1 && (__uint128_t)a * (__uint128_t)tval <= (__uint128_t)ctx.vl) {
            uint64_t need_hi = a * tval;
            auto it = std::lower_bound(s1.begin(), s1.end(), need_hi, [](const S1Item& x, uint64_t v) { return x.v < v; });
            while (it != s1.end() && it->v == need_hi) {
                if (try_emit_3op(*it, s1[idx], 3, false)) return true;
                ++it;
            }
        }
    }

    // Check 4-op bidirectional cone rebuild (`((r_a op1 r_b) op2 r_d) op3 r_e == tval`, saves >= 1 op whenever old_cone >= 4)
    for (int e_i = 0; e_i < n_live; ++e_i) {
        int re = live_r[e_i]; uint64_t ve = r_end[re];
        struct Back1 { uint64_t v; uint8_t op; bool sw; };
        Back1 b1s[6]; int nb1 = 0;
        if (tval > ve) b1s[nb1++] = {tval - ve, 0, false};
        if (ve > tval) b1s[nb1++] = {ve - tval, 1, true};
        if (tval + ve <= ctx.vl) b1s[nb1++] = {tval + ve, 1, false};
        if (ve > 1 && (tval % ve) == 0) b1s[nb1++] = {tval / ve, 2, false};
        if (ve > 1 && (__uint128_t)tval * (__uint128_t)ve <= (__uint128_t)ctx.vl) b1s[nb1++] = {tval * ve, 3, false};
        if (tval > 0 && ve > tval && (ve % tval) == 0) b1s[nb1++] = {ve / tval, 3, true};

        for (int b1i = 0; b1i < nb1; ++b1i) {
            uint64_t u1 = b1s[b1i].v;
            if (u1 == 0) continue;
            for (int d_i = 0; d_i < n_live; ++d_i) {
                int rd = live_r[d_i]; uint64_t vd = r_end[rd];
                uint8_t r_acc = pick_scratch(r_end, (uint8_t)rd, (uint8_t)re);
                if (r_acc == (uint8_t)rd || r_acc == (uint8_t)re) continue;
                Back1 b2s[6]; int nb2 = 0;
                if (u1 > vd) b2s[nb2++] = {u1 - vd, 0, false};
                if (vd > u1) b2s[nb2++] = {vd - u1, 1, true};
                if (u1 + vd <= ctx.vl) b2s[nb2++] = {u1 + vd, 1, false};
                if (vd > 1 && (u1 % vd) == 0) b2s[nb2++] = {u1 / vd, 2, false};
                if (vd > 1 && (__uint128_t)u1 * (__uint128_t)vd <= (__uint128_t)ctx.vl) b2s[nb2++] = {u1 * vd, 3, false};
                if (u1 > 0 && vd > u1 && (vd % u1) == 0) b2s[nb2++] = {vd / u1, 3, true};

                for (int b2i = 0; b2i < nb2; ++b2i) {
                    uint64_t u2 = b2s[b2i].v;
                    if (u2 == 0) continue;
                    auto it = std::lower_bound(s1.begin(), s1.end(), u2, [](const S1Item& x, uint64_t v) { return x.v < v; });
                    if (it != s1.end() && it->v == u2) {
                        base.push_back(PackedInstr{it->op, it->ra, it->rb, r_acc});
                        base.push_back(PackedInstr{b2s[b2i].op, b2s[b2i].sw ? (uint8_t)rd : r_acc, b2s[b2i].sw ? r_acc : (uint8_t)rd, r_acc});
                        base.push_back(PackedInstr{b1s[b1i].op, b1s[b1i].sw ? (uint8_t)re : r_acc, b1s[b1i].sw ? r_acc : (uint8_t)re, r_acc});
                        if (verify_fast(ctx, base.data(), (int)base.size())) {
                            prog.swap(base);
                            return true;
                        }
                        base.resize(bn);
                    }
                }
            }
        }
    }
    return false;
}

// Slack speculative insertion move (+1 instruction allowed up to best+slack):
// Inserts an unhit target's helper (T_rem // r_live, |T_rem - r_live|, or r_a * r_b near target gap)
// or useful factor at step i so subsequent steps/knockout can capitalize!
static bool try_slack_move(
    const PuzzleCtx& ctx,
    std::vector<PackedInstr>& cur,
    int best_len,
    int max_slack,
    double temp,
    XorShift64& rng
) {
    int n = (int)cur.size();
    if (n >= best_len + max_slack || n < 2) return false;
    StepMeta meta;
    analyze_program(ctx, cur, meta);

    int r_kind = rng.rand_int(100);
    if (r_kind < 18) {
        // Safe instruction swap of two adjacent steps (changes liveness / forwarding opportunities!)
        int i = rng.rand_int(n - 1);
        const auto& A = cur[i];
        const auto& B = cur[i + 1];
        if (A.dst == B.s1 || A.dst == B.s2 || B.dst == A.s1 || B.dst == A.s2 || A.dst == B.dst) return false;
        std::vector<PackedInstr> cand = cur;
        std::swap(cand[i], cand[i + 1]);
        if (verify_suffix(ctx, &meta.snap_regs[(size_t)i * MAX_REGS], meta.snap_hits[i], cand.data(), i, n)) {
            knockout_and_forward(ctx, cand, false);
            cur.swap(cand);
            return true;
        }
        return false;
    } else if (r_kind < 40) {
        // Dependency-safe long-range instruction slide (shrinks live range / enables distant CSE)
        int i = rng.rand_int(n);
        const PackedInstr ins = cur[i];
        int lo = i;
        while (lo > 0) {
            const auto& K = cur[lo - 1];
            if (K.dst == ins.s1 || K.dst == ins.s2 || K.dst == ins.dst || K.s1 == ins.dst || K.s2 == ins.dst) break;
            lo--;
        }
        int hi = i;
        while (hi + 1 < n) {
            const auto& K = cur[hi + 1];
            if (K.dst == ins.s1 || K.dst == ins.s2 || K.dst == ins.dst || K.s1 == ins.dst || K.s2 == ins.dst) break;
            hi++;
        }
        if (hi <= lo) return false;
        int target = (hi > i && rng.rand_int(2) == 0) ? hi : (lo < i ? lo : (lo + rng.rand_int(hi - lo + 1)));
        if (target == i) target = (lo < i) ? lo : hi;
        if (target == i) return false;
        std::vector<PackedInstr> cand = cur;
        cand.erase(cand.begin() + i);
        cand.insert(cand.begin() + target, ins);
        int check_from = std::min(i, target);
        if (verify_suffix(ctx, &meta.snap_regs[(size_t)check_from * MAX_REGS], meta.snap_hits[check_from], cand.data(), check_from, n)) {
            knockout_and_forward(ctx, cand, false);
            cur.swap(cand);
            return true;
        }
        return false;
    } else if (r_kind < 72) {
        // Safe overwrite relocation: move step i's dst to another dead register at i, updating reads cleanly
        int i = rng.rand_int(n);
        int r_dead = meta.dead_reg_at_step[i];
        if (r_dead < 0 || r_dead == cur[i].dst) return false;
        std::vector<PackedInstr> cand = cur;
        uint8_t old_d = cand[i].dst;
        cand[i].dst = (uint8_t)r_dead;
        for (int j = i + 1; j < n; ++j) {
            if (cand[j].s1 == old_d) cand[j].s1 = (uint8_t)r_dead;
            if (cand[j].s2 == old_d) cand[j].s2 = (uint8_t)r_dead;
            if (cand[j].dst == old_d || cand[j].dst == (uint8_t)r_dead) break;
        }
        if (verify_suffix(ctx, &meta.snap_regs[(size_t)i * MAX_REGS], meta.snap_hits[i], cand.data(), i, n)) {
            cur.swap(cand);
            return true;
        }
        return false;
    } else {
        // Speculative slack insert (+1 instruction computing a random valid non-live combination at step i)
        int i = rng.rand_int(n + 1);
        int r_dead = meta.dead_reg_at_step[i];
        if (r_dead < 0) return false;
        const uint64_t* rs = &meta.snap_regs[(size_t)i * MAX_REGS];
        int live_r[MAX_REGS], nl = 0;
        for (int r = 0; r < ctx.n_regs; ++r) if (rs[r] > 0) live_r[nl++] = r;
        if (nl < 2) return false;
        int ra = live_r[rng.rand_int(nl)];
        int rb = live_r[rng.rand_int(nl)];
        uint8_t op = (uint8_t)rng.rand_int(4);
        uint64_t rv = apply_op_u64(op, rs[ra], rs[rb], ctx.vl);
        if (rv == 0) return false;
        // Accept +1 slack probabilistically under temp
        double p_acc = (temp > 1e-4) ? std::exp(-1.0 / temp) : 0.0;
        if (rng.rand_f() >= p_acc) return false;
        std::vector<PackedInstr> cand = cur;
        cand.insert(cand.begin() + i, PackedInstr{op, (uint8_t)ra, (uint8_t)rb, (uint8_t)r_dead});
        if (verify_suffix(ctx, &meta.snap_regs[(size_t)i * MAX_REGS], meta.snap_hits[i], cand.data(), i, (int)cand.size())) {
            cur.swap(cand);
            return true;
        }
        return false;
    }
}

} // namespace

extern "C" {

int sa_knockout_optimize(
    const uint64_t* seeds, int n_seeds,
    const uint64_t* tgts, int n_tgts,
    uint64_t vl, int n_regs,
    const uint8_t* in_ops, const uint8_t* in_s1, const uint8_t* in_s2, const uint8_t* in_dst, int in_len,
    uint8_t* out_ops, uint8_t* out_s1, uint8_t* out_s2, uint8_t* out_dst, int max_out,
    int deep_pair
) {
    PuzzleCtx ctx;
    ctx.init(seeds, n_seeds, tgts, n_tgts, vl, n_regs);
    std::vector<PackedInstr> prog(in_len);
    for (int i = 0; i < in_len; ++i) {
        prog[i] = PackedInstr{in_ops[i], in_s1[i], in_s2[i], in_dst[i]};
    }
    if (!verify_fast(ctx, prog.data(), (int)prog.size())) return -1;
    knockout_and_forward(ctx, prog, deep_pair != 0);
    if (!verify_fast(ctx, prog.data(), (int)prog.size())) return -1;
    int m = std::min((int)prog.size(), max_out);
    for (int i = 0; i < m; ++i) {
        out_ops[i] = prog[i].op;
        out_s1[i] = prog[i].s1;
        out_s2[i] = prog[i].s2;
        out_dst[i] = prog[i].dst;
    }
    return m;
}

int sa_slack_anneal(
    const uint64_t* seeds, int n_seeds,
    const uint64_t* tgts, int n_tgts,
    uint64_t vl, int n_regs,
    const uint8_t* in_ops, const uint8_t* in_s1, const uint8_t* in_s2, const uint8_t* in_dst, int in_len,
    uint8_t* out_ops, uint8_t* out_s1, uint8_t* out_s2, uint8_t* out_dst, int max_out,
    double time_budget_s, int max_slack, uint64_t rng_seed
) {
    PuzzleCtx ctx;
    ctx.init(seeds, n_seeds, tgts, n_tgts, vl, n_regs);
    std::vector<PackedInstr> best(in_len);
    for (int i = 0; i < in_len; ++i) {
        best[i] = PackedInstr{in_ops[i], in_s1[i], in_s2[i], in_dst[i]};
    }
    if (!verify_fast(ctx, best.data(), (int)best.size())) return -1;

    knockout_and_forward(ctx, best, true);
    std::vector<PackedInstr> cur = best;
    XorShift64 rng(rng_seed);

    const auto t_start = std::chrono::steady_clock::now();
    const double wall_lim = std::max(0.01, time_budget_s);
    StepMeta meta;
    int it = 0;
    double elapsed_s = 0.0;
    while (true) {
        if ((it & 31) == 0) {
            elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (elapsed_s >= wall_lim) break;
        }
        it++;
        double frac = std::min(1.0, elapsed_s / wall_lim);
        double temp = 1.6 * std::pow(0.02 / 1.6, frac);

        analyze_program(ctx, cur, meta);
        bool changed = false;
        int roll = rng.rand_int(100);
        if (roll < 35) {
            changed = try_cone_lns_rebuild(ctx, cur, meta, rng);
        } else if (roll < 62) {
            changed = try_inject_shortcut(ctx, cur, meta, rng);
        } else if (roll < 78) {
            changed = try_remat_recolor(ctx, cur, meta, rng);
        } else {
            changed = try_slack_move(ctx, cur, (int)best.size(), max_slack, temp, rng);
        }

        if (changed) {
            if (cur.size() < best.size()) {
                knockout_and_forward(ctx, cur, true);
                if (verify_fast(ctx, cur.data(), (int)cur.size()) && cur.size() < best.size()) {
                    best = cur;
                }
            }
        }
        // Periodic restart from best to avoid stalling at higher slack
        if ((it & 255) == 0 && cur.size() > best.size()) {
            cur = best;
        }
    }

    knockout_and_forward(ctx, best, true);
    if (!verify_fast(ctx, best.data(), (int)best.size())) return -1;
    int m = std::min((int)best.size(), max_out);
    for (int i = 0; i < m; ++i) {
        out_ops[i] = best[i].op;
        out_s1[i] = best[i].s1;
        out_s2[i] = best[i].s2;
        out_dst[i] = best[i].dst;
    }
    return m;
}

int sa_slack_anneal_omp(
    const uint64_t* seeds, int n_seeds,
    const uint64_t* tgts, int n_tgts,
    uint64_t vl, int n_regs,
    const uint8_t* in_ops, const uint8_t* in_s1, const uint8_t* in_s2, const uint8_t* in_dst, int in_len,
    uint8_t* out_ops, uint8_t* out_s1, uint8_t* out_s2, uint8_t* out_dst, int max_out,
    double time_budget_s, int max_slack, uint64_t rng_seed, int n_threads
) {
    int nt = n_threads < 1 ? 1 : (n_threads > 16 ? 16 : n_threads);
    if (nt <= 1) {
        return sa_slack_anneal(
            seeds, n_seeds, tgts, n_tgts, vl, n_regs,
            in_ops, in_s1, in_s2, in_dst, in_len,
            out_ops, out_s1, out_s2, out_dst, max_out,
            time_budget_s, max_slack, rng_seed
        );
    }
    std::vector<std::vector<uint8_t>> t_ops(nt), t_s1(nt), t_s2(nt), t_dst(nt);
    std::vector<int> t_len(nt, -1);
    #ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
    {
        int tid = omp_get_thread_num();
    #else
    for (int tid = 0; tid < nt; ++tid) {
    #endif
        t_ops[tid].resize(max_out);
        t_s1[tid].resize(max_out);
        t_s2[tid].resize(max_out);
        t_dst[tid].resize(max_out);
        uint64_t tseed = rng_seed ^ ((uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL);
        t_len[tid] = sa_slack_anneal(
            seeds, n_seeds, tgts, n_tgts, vl, n_regs,
            in_ops, in_s1, in_s2, in_dst, in_len,
            t_ops[tid].data(), t_s1[tid].data(), t_s2[tid].data(), t_dst[tid].data(), max_out,
            time_budget_s, max_slack, tseed
        );
    }
    int best_tid = -1, best_m = in_len + max_out + 1;
    for (int tid = 0; tid < nt; ++tid) {
        if (t_len[tid] >= 0 && t_len[tid] < best_m) {
            best_m = t_len[tid];
            best_tid = tid;
        }
    }
    if (best_tid < 0) return -1;
    for (int i = 0; i < best_m; ++i) {
        out_ops[i] = t_ops[best_tid][i];
        out_s1[i] = t_s1[best_tid][i];
        out_s2[i] = t_s2[best_tid][i];
        out_dst[i] = t_dst[best_tid][i];
    }
    return best_m;
}

// ---------- Zero-Alloc Exact Register Allocator + Topological Schedule SA ----------
struct TopoDAGComp {
    int N, S, n_regs;
    std::vector<uint8_t> op;
    std::vector<int> pa, pb, sa_idx, sb_idx;
    std::vector<uint64_t> seed_mask;
    std::vector<int> ch_off, ch_flat, use_cnt;
};

struct TopoAllocScratch {
    std::vector<int> last_use, seed_last_use, seed_last_needed;
    std::vector<int> use_off, use_cnt, use_flat, use_ptr, val_reg, seed_pin, vis_tag;
    int cur_tag = 0;
    void init(int N, int S, int total_uses) {
        last_use.resize(N);
        seed_last_use.resize(S);
        seed_last_needed.resize(S);
        use_off.resize(N + 1);
        use_cnt.resize(N);
        use_flat.resize(total_uses + 2);
        use_ptr.resize(N);
        val_reg.resize(N + S);
        seed_pin.resize(S);
        vis_tag.assign(N, 0);
        cur_tag = 0;
    }
};

static int eval_or_emit_alloc(
    const TopoDAGComp& G,
    const int* sched,
    double rem_weight,
    bool free_dead_seeds,
    TopoAllocScratch& W,
    std::vector<PackedInstr>* out_prog
) {
    const int N = G.N, S = G.S, R = G.n_regs;
    if (R > MAX_REGS || S > 64 || S > R) return 999999;

    std::fill(W.last_use.begin(), W.last_use.end(), -1);
    std::fill(W.use_cnt.begin(), W.use_cnt.end(), 0);
    std::fill(W.seed_last_use.begin(), W.seed_last_use.end(), -1);
    std::fill(W.seed_last_needed.begin(), W.seed_last_needed.end(), -1);

    int off = 0;
    for (int u = 0; u < N; ++u) {
        W.use_off[u] = off;
        off += G.use_cnt[u];
    }
    W.use_off[N] = off;

    for (int i = 0; i < N; ++i) {
        int u = sched[i];
        if (G.pa[u] >= 0) {
            int p = G.pa[u];
            W.last_use[p] = i;
            W.use_flat[W.use_off[p] + (W.use_cnt[p]++)] = i;
        } else if (G.sa_idx[u] >= 0) {
            int s = G.sa_idx[u];
            if (i > W.seed_last_use[s]) W.seed_last_use[s] = i;
        }
        if (G.pb[u] >= 0 && G.pb[u] != G.pa[u]) {
            int p = G.pb[u];
            W.last_use[p] = i;
            W.use_flat[W.use_off[p] + (W.use_cnt[p]++)] = i;
        } else if (G.sb_idx[u] >= 0 && G.sb_idx[u] != G.sa_idx[u]) {
            int s = G.sb_idx[u];
            if (i > W.seed_last_use[s]) W.seed_last_use[s] = i;
        }
        uint64_t sm = G.seed_mask[u];
        while (sm) {
            int s = __builtin_ctzll(sm);
            sm &= (sm - 1ULL);
            if (i > W.seed_last_needed[s]) W.seed_last_needed[s] = i;
        }
    }

    int reg_val[MAX_REGS];
    int free_stack[MAX_REGS];
    int free_top = 0;
    std::fill(W.val_reg.begin(), W.val_reg.end(), -1);
    for (int r = R - 1; r >= S; --r) {
        reg_val[r] = -1;
        free_stack[free_top++] = r;
    }
    uint64_t live_seeds_mask = 0ULL;
    for (int s = 0; s < S; ++s) {
        reg_val[s] = N + s;
        W.val_reg[N + s] = s;
        live_seeds_mask |= (1ULL << s);
        W.seed_pin[s] = free_dead_seeds ? W.seed_last_use[s] : W.seed_last_needed[s];
    }
    std::fill(W.use_ptr.begin(), W.use_ptr.end(), 0);
    int emitted = 0;
    if (out_prog) out_prog->clear();

    auto free_dead_regs = [&](int step_idx, int prot1, int prot2) {
        for (int r = 0; r < R; ++r) {
            int v = reg_val[r];
            if (v >= 0 && v != prot1 && v != prot2) {
                bool dl = (v >= N) ? (W.seed_pin[v - N] < step_idx) : (W.last_use[v] < step_idx);
                if (dl) {
                    if (v >= N) live_seeds_mask &= ~(1ULL << (v - N));
                    W.val_reg[v] = -1;
                    reg_val[r] = -1;
                    free_stack[free_top++] = r;
                }
            }
        }
    };

    auto alloc_reg = [&](int step_idx, const int* prot_arr, int n_prot) -> int {
        auto is_p = [&](int v) {
            for (int k = 0; k < n_prot; ++k) if (prot_arr[k] == v) return true;
            return false;
        };
        for (int r = 0; r < R; ++r) {
            int v = reg_val[r];
            if (v >= 0 && !is_p(v)) {
                bool dl = (v >= N) ? (W.seed_pin[v - N] < step_idx) : (W.last_use[v] < step_idx);
                if (dl) {
                    if (v >= N) live_seeds_mask &= ~(1ULL << (v - N));
                    W.val_reg[v] = -1;
                    reg_val[r] = -1;
                    free_stack[free_top++] = r;
                }
            }
        }
        if (free_top > 0) return free_stack[--free_top];

        struct Cand { double upper; int nxt; double rfac; int lv; };
        Cand cands[MAX_REGS];
        int nc = 0;
        for (int r = 0; r < R; ++r) {
            int lv = reg_val[r];
            if (lv < 0 || lv >= N || is_p(lv)) continue;
            // Ensure all seeds needed to reconstruct lv are still live when free_dead_seeds=true
            if (free_dead_seeds && (G.seed_mask[lv] & ~live_seeds_mask) != 0ULL) continue;
            int u0 = W.use_off[lv], ulen = W.use_cnt[lv];
            int p0 = W.use_ptr[lv];
            while (p0 < ulen && W.use_flat[u0 + p0] <= step_idx) p0++;
            W.use_ptr[lv] = p0;
            int rem_uses = (p0 < ulen) ? (ulen - p0) : 1;
            int nxt = (p0 < ulen) ? W.use_flat[u0 + p0] : 1000000000;
            double rfac = (rem_weight >= 0.999) ? (double)rem_uses : (1.0 + rem_weight * (double)(rem_uses - 1));
            double up_sc = (double)(nxt - step_idx) / rfac;
            cands[nc++] = {up_sc, nxt, rfac, lv};
        }
        std::sort(cands, cands + nc, [](const Cand& x, const Cand& y){ return x.upper > y.upper; });

        int best_lv = -1;
        double best_sc = -1.0;
        int stk[256];
        for (int ci = 0; ci < nc; ++ci) {
            if (cands[ci].upper <= best_sc) break;
            int lv = cands[ci].lv;
            int max_rc = (best_sc > 0.0) ? (int)(cands[ci].upper / best_sc + 1e-6) : 1000000;
            if (max_rc < 1) break;

            int tag = ++W.cur_tag;
            W.vis_tag[lv] = tag;
            int rc = 1;
            double dpen = 0.0;
            bool ok = true;
            int sp = 0;
            if (G.pa[lv] >= 0) stk[sp++] = G.pa[lv];
            else if (G.sa_idx[lv] >= 0 && W.val_reg[N + G.sa_idx[lv]] < 0) ok = false;
            if (ok && G.pb[lv] >= 0 && G.pb[lv] != G.pa[lv]) stk[sp++] = G.pb[lv];
            else if (ok && G.sb_idx[lv] >= 0 && W.val_reg[N + G.sb_idx[lv]] < 0) ok = false;

            while (sp > 0 && ok) {
                int u = stk[--sp];
                if (W.val_reg[u] >= 0) {
                    if (W.last_use[u] < cands[ci].nxt) dpen += 0.65;
                    continue;
                }
                if (W.vis_tag[u] == tag) continue;
                W.vis_tag[u] = tag;
                rc++;
                if (rc > max_rc) { ok = false; break; }
                if (G.pa[u] >= 0) {
                    if (sp < 254) stk[sp++] = G.pa[u];
                } else if (G.sa_idx[u] >= 0 && W.val_reg[N + G.sa_idx[u]] < 0) { ok = false; break; }
                if (G.pb[u] >= 0 && G.pb[u] != G.pa[u]) {
                    if (sp < 254) stk[sp++] = G.pb[u];
                } else if (G.sb_idx[u] >= 0 && W.val_reg[N + G.sb_idx[u]] < 0) { ok = false; break; }
            }
            if (!ok) continue;
            double denom = std::max(1.0, ((double)rc + dpen) * cands[ci].rfac);
            double sc = (double)(cands[ci].nxt - step_idx) / denom;
            if (sc > best_sc) {
                best_sc = sc;
                best_lv = lv;
            }
        }
        if (best_lv < 0) return -1;
        if (free_dead_seeds) {
            uint64_t sm = G.seed_mask[best_lv];
            int lv_death = W.last_use[best_lv];
            while (sm) {
                int s = __builtin_ctzll(sm);
                sm &= (sm - 1ULL);
                if (lv_death > W.seed_pin[s]) W.seed_pin[s] = lv_death;
            }
        }
        int r = W.val_reg[best_lv];
        W.val_reg[best_lv] = -1;
        reg_val[r] = -1;
        return r;
    };

    auto ensure_live = [&](auto& self, int v_node, int step_idx, const int* prot_arr, int n_prot, int depth) -> int {
        if (v_node < 0) return -99;
        if (W.val_reg[v_node] >= 0) return W.val_reg[v_node];
        if (depth > 40) return -1;
        int pa = G.pa[v_node], pb = G.pb[v_node];
        int pa_id = (pa >= 0) ? pa : (G.sa_idx[v_node] >= 0 ? N + G.sa_idx[v_node] : -1);
        int pb_id = (pb >= 0) ? pb : (G.sb_idx[v_node] >= 0 ? N + G.sb_idx[v_node] : -1);
        if (pa < 0 && G.sa_idx[v_node] >= 0 && W.val_reg[N + G.sa_idx[v_node]] < 0) return -1;
        if (pb < 0 && G.sb_idx[v_node] >= 0 && W.val_reg[N + G.sb_idx[v_node]] < 0) return -1;

        int np1 = 0, p1_arr[32];
        for (int k = 0; k < n_prot && np1 < 30; ++k) p1_arr[np1++] = prot_arr[k];
        if (pb_id >= 0) p1_arr[np1++] = pb_id;
        if (pa >= 0 && self(self, pa, step_idx, p1_arr, np1, depth + 1) < 0) return -1;

        int np2 = 0, p2_arr[32];
        for (int k = 0; k < n_prot && np2 < 30; ++k) p2_arr[np2++] = prot_arr[k];
        if (pa_id >= 0) p2_arr[np2++] = pa_id;
        if (pb >= 0 && self(self, pb, step_idx, p2_arr, np2, depth + 1) < 0) return -1;

        int ra = (pa >= 0) ? W.val_reg[pa] : W.val_reg[N + G.sa_idx[v_node]];
        int rb = (pb >= 0) ? W.val_reg[pb] : W.val_reg[N + G.sb_idx[v_node]];
        if (ra < 0 || rb < 0) return -1;

        int dst = -1;
        bool a_dead = (pa_id >= 0) && (pa_id != pb_id);
        if (a_dead) {
            for (int k = 0; k < n_prot; ++k) if (prot_arr[k] == pa_id) { a_dead = false; break; }
            if (a_dead) a_dead = (pa_id >= N) ? (W.seed_pin[pa_id - N] < step_idx) : (W.last_use[pa_id] < step_idx);
        }
        if (a_dead && pa_id != v_node) {
            dst = ra;
            if (pa_id >= N) live_seeds_mask &= ~(1ULL << (pa_id - N));
            W.val_reg[pa_id] = -1;
            reg_val[ra] = -1;
        } else {
            bool b_dead = (pb_id >= 0) && (pb_id != pa_id);
            if (b_dead) {
                for (int k = 0; k < n_prot; ++k) if (prot_arr[k] == pb_id) { b_dead = false; break; }
                if (b_dead) b_dead = (pb_id >= N) ? (W.seed_pin[pb_id - N] < step_idx) : (W.last_use[pb_id] < step_idx);
            }
            if (b_dead && pb_id != v_node) {
                dst = rb;
                if (pb_id >= N) live_seeds_mask &= ~(1ULL << (pb_id - N));
                W.val_reg[pb_id] = -1;
                reg_val[rb] = -1;
            } else {
                int pr3[32], np3 = 0;
                for (int k = 0; k < n_prot && np3 < 29; ++k) pr3[np3++] = prot_arr[k];
                if (pa_id >= 0) pr3[np3++] = pa_id;
                if (pb_id >= 0) pr3[np3++] = pb_id;
                dst = alloc_reg(step_idx, pr3, np3);
                if (dst < 0) return -1;
            }
        }
        emitted++;
        if (out_prog) out_prog->push_back(PackedInstr{G.op[v_node], (uint8_t)ra, (uint8_t)rb, (uint8_t)dst});
        if (reg_val[dst] >= 0) {
            int ov = reg_val[dst];
            if (ov >= N) live_seeds_mask &= ~(1ULL << (ov - N));
            W.val_reg[ov] = -1;
        }
        W.val_reg[v_node] = dst;
        reg_val[dst] = v_node;
        return dst;
    };

    for (int idx = 0; idx < N; ++idx) {
        int v = sched[idx];
        int pa = G.pa[v], pb = G.pb[v];
        int pa_id = (pa >= 0) ? pa : (G.sa_idx[v] >= 0 ? N + G.sa_idx[v] : -1);
        int pb_id = (pb >= 0) ? pb : (G.sb_idx[v] >= 0 ? N + G.sb_idx[v] : -1);
        free_dead_regs(idx, pa_id, pb_id);

        if (pa >= 0) {
            int p_arr[1] = {pb_id};
            if (ensure_live(ensure_live, pa, idx, pb_id >= 0 ? p_arr : nullptr, pb_id >= 0 ? 1 : 0, 0) < 0) return 999999;
        } else if (G.sa_idx[v] >= 0 && W.val_reg[N + G.sa_idx[v]] < 0) return 999999;

        if (pb >= 0) {
            int p_arr[1] = {pa_id};
            if (ensure_live(ensure_live, pb, idx, pa_id >= 0 ? p_arr : nullptr, pa_id >= 0 ? 1 : 0, 0) < 0) return 999999;
        } else if (G.sb_idx[v] >= 0 && W.val_reg[N + G.sb_idx[v]] < 0) return 999999;

        int ra = (pa >= 0) ? W.val_reg[pa] : W.val_reg[N + G.sa_idx[v]];
        int rb = (pb >= 0) ? W.val_reg[pb] : W.val_reg[N + G.sb_idx[v]];
        if (ra < 0 || rb < 0) return 999999;

        int dst = -1;
        bool a_end = (pa_id >= 0 && pa_id != v) && ((pa_id >= N) ? (W.seed_pin[pa_id - N] <= idx) : (W.last_use[pa_id] <= idx));
        bool b_end = (pb_id >= 0 && pb_id != v) && ((pb_id >= N) ? (W.seed_pin[pb_id - N] <= idx) : (W.last_use[pb_id] <= idx));
        if (a_end) {
            dst = ra;
            if (pa_id >= N) live_seeds_mask &= ~(1ULL << (pa_id - N));
            W.val_reg[pa_id] = -1;
            reg_val[dst] = -1;
        } else if (b_end) {
            dst = rb;
            if (pb_id >= N) live_seeds_mask &= ~(1ULL << (pb_id - N));
            W.val_reg[pb_id] = -1;
            reg_val[dst] = -1;
        } else {
            int p2[2], np = 0;
            if (pa_id >= 0) p2[np++] = pa_id;
            if (pb_id >= 0) p2[np++] = pb_id;
            dst = alloc_reg(idx, p2, np);
            if (dst < 0) return 999999;
        }
        emitted++;
        if (out_prog) out_prog->push_back(PackedInstr{G.op[v], (uint8_t)ra, (uint8_t)rb, (uint8_t)dst});
        if (reg_val[dst] >= 0) {
            int ov = reg_val[dst];
            if (ov >= N) live_seeds_mask &= ~(1ULL << (ov - N));
            W.val_reg[ov] = -1;
        }
        W.val_reg[v] = dst;
        reg_val[dst] = v;
    }
    return emitted;
}

static int sa_optimize_topo_schedule_impl(
    int N, int S, int n_regs,
    const uint8_t* node_op,
    const int* pa, const int* pb, const int* sa_idx, const int* sb_idx,
    const uint64_t* seed_mask,
    const int* init_scheds, int n_inits,
    uint8_t* out_ops, uint8_t* out_s1, uint8_t* out_s2, uint8_t* out_dst, int max_out,
    double time_budget_s, int max_iters, uint64_t rng_seed, int n_threads
) {
    if (N <= 0 || n_inits <= 0 || n_regs > MAX_REGS || S > 64 || S > n_regs) return -1;
    TopoDAGComp G;
    G.N = N; G.S = S; G.n_regs = n_regs;
    G.op.assign(node_op, node_op + N);
    G.pa.assign(pa, pa + N);
    G.pb.assign(pb, pb + N);
    G.sa_idx.assign(sa_idx, sa_idx + N);
    G.sb_idx.assign(sb_idx, sb_idx + N);
    G.seed_mask.assign(seed_mask, seed_mask + N);
    G.use_cnt.assign(N, 0);
    std::vector<std::vector<int>> ch(N);
    int total_uses = 0;
    for (int u = 0; u < N; ++u) {
        if (G.pa[u] >= 0) { ch[G.pa[u]].push_back(u); G.use_cnt[G.pa[u]]++; total_uses++; }
        if (G.pb[u] >= 0 && G.pb[u] != G.pa[u]) { ch[G.pb[u]].push_back(u); G.use_cnt[G.pb[u]]++; total_uses++; }
    }
    G.ch_off.resize(N + 1);
    int coff = 0;
    for (int u = 0; u < N; ++u) { G.ch_off[u] = coff; coff += (int)ch[u].size(); }
    G.ch_off[N] = coff;
    G.ch_flat.resize(coff);
    for (int u = 0; u < N; ++u) std::copy(ch[u].begin(), ch[u].end(), G.ch_flat.begin() + G.ch_off[u]);

    TopoAllocScratch W0;
    W0.init(N, S, total_uses);

    const double rws[4] = {0.15, 0.35, 0.65, 1.0};
    std::vector<int> best_s(N);
    int best_len = 999999;
    double best_rw = 0.15;
    int best_fd = 0;
    std::vector<int> init_best_len(n_inits, 999999);
    std::vector<double> init_best_rw(n_inits, 0.15);
    std::vector<int> init_best_fd(n_inits, 0);
    for (int ii = 0; ii < n_inits; ++ii) {
        const int* sc0 = init_scheds + ii * N;
        for (int f = 0; f < 2; ++f) {
            for (double rw : rws) {
                int el = eval_or_emit_alloc(G, sc0, rw, f != 0, W0, nullptr);
                if (el < init_best_len[ii]) {
                    init_best_len[ii] = el;
                    init_best_rw[ii] = rw;
                    init_best_fd[ii] = f;
                }
                if (el < best_len) {
                    best_len = el;
                    std::copy(sc0, sc0 + N, best_s.begin());
                    best_rw = rw; best_fd = f;
                }
            }
        }
    }
    if (best_len >= 999999) return -1;

    int nt = n_threads < 1 ? 1 : (n_threads > 16 ? 16 : n_threads);
    if (best_len > N && max_iters > 0 && time_budget_s > 0.005) {
        const auto t_start = std::chrono::steady_clock::now();
        std::atomic<int> g_best_len{best_len};
        std::vector<std::vector<int>> th_best_s(nt, best_s);
        std::vector<int> th_best_len(nt, best_len);
        std::vector<double> th_best_rw(nt, best_rw);
        std::vector<int> th_best_fd(nt, best_fd);

        #ifdef _OPENMP
        #pragma omp parallel num_threads(nt) if(nt > 1)
        {
            int tid = omp_get_thread_num();
        #else
        for (int tid = 0; tid < nt; ++tid) {
        #endif
            TopoAllocScratch Wt;
            Wt.init(N, S, total_uses);
            std::vector<int> t_best_s = best_s;
            int t_best_len = best_len;
            double t_best_rw = best_rw;
            int t_best_fd = best_fd;
            if (tid > 0 && n_inits > 1) {
                int pick_ii = tid % n_inits;
                if (init_best_len[pick_ii] < 999999) {
                    const int* sc_p = init_scheds + pick_ii * N;
                    t_best_s.assign(sc_p, sc_p + N);
                    t_best_len = init_best_len[pick_ii];
                    t_best_rw = init_best_rw[pick_ii];
                    t_best_fd = init_best_fd[pick_ii];
                }
            }
            std::vector<int> cur_s = t_best_s;
            std::vector<int> cand(N), pos(N), blk_tag(N, 0);
            int btag = 0;
            int cur_len = t_best_len;
            XorShift64 rng(rng_seed ^ ((uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL));
            for (int i = 0; i < N; ++i) pos[cur_s[i]] = i;

            for (int it = 0; it < max_iters; ++it) {
                if ((it & 63) == 0 && it > 0) {
                    double elap = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                    if (elap >= time_budget_s) break;
                }
                if (g_best_len.load(std::memory_order_relaxed) <= N) break;

                int move_type = (it + tid) % 5;
                if (move_type < 3) {
                    int u = rng.rand_int(N);
                    int lo = 0, hi = N - 1;
                    if (G.pa[u] >= 0) lo = std::max(lo, pos[G.pa[u]] + 1);
                    if (G.pb[u] >= 0) lo = std::max(lo, pos[G.pb[u]] + 1);
                    for (int k = G.ch_off[u]; k < G.ch_off[u + 1]; ++k) hi = std::min(hi, pos[G.ch_flat[k]] - 1);
                    if (hi <= lo) continue;
                    int cur_i = pos[u];
                    int new_i = (move_type == 0) ? hi : ((move_type == 1) ? lo : (lo + rng.rand_int(hi - lo + 1)));
                    if (new_i == cur_i) continue;
                    cand = cur_s;
                    cand.erase(cand.begin() + cur_i);
                    cand.insert(cand.begin() + new_i, u);
                } else if (move_type == 3) {
                    int u = rng.rand_int(N);
                    int hi = N - 1;
                    for (int k = G.ch_off[u]; k < G.ch_off[u + 1]; ++k) hi = std::min(hi, pos[G.ch_flat[k]] - 1);
                    if (hi <= pos[u]) continue;
                    int target_hi = hi;
                    ++btag;
                    int q[32], qh = 0, qt = 0;
                    q[qt++] = u; blk_tag[u] = btag;
                    while (qh < qt && qt < 12) {
                        int x = q[qh++];
                        for (int p : {G.pa[x], G.pb[x]}) {
                            if (p >= 0 && blk_tag[p] != btag && qt < 12) {
                                bool ok_p = true;
                                for (int k = G.ch_off[p]; k < G.ch_off[p + 1]; ++k) {
                                    int c = G.ch_flat[k];
                                    if (blk_tag[c] != btag && pos[c] <= target_hi) { ok_p = false; break; }
                                }
                                if (ok_p) { blk_tag[p] = btag; q[qt++] = p; }
                            }
                        }
                    }
                    if (qt <= 1) continue;
                    int oi = 0;
                    for (int i = 0; i <= target_hi; ++i) if (blk_tag[cur_s[i]] != btag) cand[oi++] = cur_s[i];
                    for (int i = 0; i <= target_hi; ++i) if (blk_tag[cur_s[i]] == btag) cand[oi++] = cur_s[i];
                    for (int i = target_hi + 1; i < N; ++i) cand[oi++] = cur_s[i];
                } else {
                    int u = rng.rand_int(N);
                    int cur_i = pos[u];
                    if (cur_i <= 1) continue;
                    int lo_p = 0;
                    if (G.pa[u] >= 0) lo_p = std::max(lo_p, pos[G.pa[u]]);
                    if (G.pb[u] >= 0) lo_p = std::max(lo_p, pos[G.pb[u]]);
                    if (cur_i <= lo_p + 1) continue;
                    cand = cur_s;
                    cand.erase(cand.begin() + cur_i);
                    cand.insert(cand.begin() + (lo_p + 1), u);
                }

                // Fast eval at active (t_best_rw, t_best_fd); sweep all 8 variants only on improvement / tie
                int min_c = eval_or_emit_alloc(G, cand.data(), t_best_rw, t_best_fd != 0, Wt, nullptr);
                double win_rw = t_best_rw;
                int win_fd = t_best_fd;
                if (min_c <= cur_len) {
                    for (int f = 0; f < 2; ++f) {
                        for (double rw : rws) {
                            int ec = eval_or_emit_alloc(G, cand.data(), rw, f != 0, Wt, nullptr);
                            if (ec < min_c) { min_c = ec; win_rw = rw; win_fd = f; }
                        }
                    }
                }
                if (min_c < t_best_len) {
                    t_best_len = min_c;
                    t_best_s = cand;
                    t_best_rw = win_rw;
                    t_best_fd = win_fd;
                    int prev_g = g_best_len.load(std::memory_order_relaxed);
                    while (min_c < prev_g && !g_best_len.compare_exchange_weak(prev_g, min_c, std::memory_order_relaxed)) {}
                }
                if (min_c <= cur_len || (min_c <= cur_len + 1 && rng.rand_f() < 0.05)) {
                    cur_s.swap(cand);
                    cur_len = min_c;
                    for (int i = 0; i < N; ++i) pos[cur_s[i]] = i;
                }
                if ((it & 255) == 255 && cur_len > t_best_len) {
                    cur_s = t_best_s;
                    cur_len = t_best_len;
                    for (int i = 0; i < N; ++i) pos[cur_s[i]] = i;
                }
            }
            th_best_s[tid] = std::move(t_best_s);
            th_best_len[tid] = t_best_len;
            th_best_rw[tid] = t_best_rw;
            th_best_fd[tid] = t_best_fd;
        }
        for (int tid = 0; tid < nt; ++tid) {
            if (th_best_len[tid] < best_len) {
                best_len = th_best_len[tid];
                best_s = std::move(th_best_s[tid]);
                best_rw = th_best_rw[tid];
                best_fd = th_best_fd[tid];
            }
        }
    }

    std::vector<PackedInstr> emitted_prog;
    int fl = eval_or_emit_alloc(G, best_s.data(), best_rw, best_fd != 0, W0, &emitted_prog);
    if (fl >= 999999 || (int)emitted_prog.size() > max_out) return -1;
    int m = (int)emitted_prog.size();
    for (int i = 0; i < m; ++i) {
        out_ops[i] = emitted_prog[i].op;
        out_s1[i] = emitted_prog[i].s1;
        out_s2[i] = emitted_prog[i].s2;
        out_dst[i] = emitted_prog[i].dst;
    }
    return m;
}

int sa_optimize_topo_schedule(
    int N, int S, int n_regs,
    const uint8_t* node_op,
    const int* pa, const int* pb, const int* sa_idx, const int* sb_idx,
    const uint64_t* seed_mask,
    const int* init_scheds, int n_inits,
    uint8_t* out_ops, uint8_t* out_s1, uint8_t* out_s2, uint8_t* out_dst, int max_out,
    double time_budget_s, int max_iters, uint64_t rng_seed
) {
    return sa_optimize_topo_schedule_impl(
        N, S, n_regs, node_op, pa, pb, sa_idx, sb_idx, seed_mask,
        init_scheds, n_inits, out_ops, out_s1, out_s2, out_dst, max_out,
        time_budget_s, max_iters, rng_seed, 1
    );
}

int sa_optimize_topo_schedule_omp(
    int N, int S, int n_regs,
    const uint8_t* node_op,
    const int* pa, const int* pb, const int* sa_idx, const int* sb_idx,
    const uint64_t* seed_mask,
    const int* init_scheds, int n_inits,
    uint8_t* out_ops, uint8_t* out_s1, uint8_t* out_s2, uint8_t* out_dst, int max_out,
    double time_budget_s, int max_iters, uint64_t rng_seed, int n_threads
) {
    return sa_optimize_topo_schedule_impl(
        N, S, n_regs, node_op, pa, pb, sa_idx, sb_idx, seed_mask,
        init_scheds, n_inits, out_ops, out_s1, out_s2, out_dst, max_out,
        time_budget_s, max_iters, rng_seed, n_threads
    );
}

struct WinHT {
    uint32_t cap = 0, mask = 0;
    std::vector<uint64_t> k;
    std::vector<int32_t> v;
    void init(uint32_t need) {
        uint32_t c = 1024;
        while (c < need * 2u) c <<= 1;
        cap = c; mask = c - 1u;
        k.assign(c, 0ULL);
        v.assign(c, -1);
    }
    static inline uint32_t h64(uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
        return (uint32_t)(x ^ (x >> 33));
    }
    inline int32_t find(uint64_t x) const {
        if (x == 0 || cap == 0) return -1;
        uint32_t h = h64(x) & mask;
        while (k[h] != 0ULL) {
            if (k[h] == x) return v[h];
            h = (h + 1u) & mask;
        }
        return -1;
    }
    inline void put(uint64_t x, int32_t idx) {
        if (x == 0 || cap == 0) return;
        uint32_t h = h64(x) & mask;
        while (k[h] != 0ULL) {
            if (k[h] == x) return;
            h = (h + 1u) & mask;
        }
        k[h] = x; v[h] = idx;
    }
};

struct WinNode {
    uint64_t val;
    int32_t pa, pb;
    uint8_t op, cost;
};

int sa_exact_window_mitm(
    const uint64_t* in_vals, int n_in,
    const uint64_t* req_vals, int n_req,
    uint64_t vl, int max_steps,
    uint8_t* out_ops, uint64_t* out_a, uint64_t* out_b, uint64_t* out_res, int max_out
) {
    if (n_in <= 0 || n_req <= 0 || max_steps <= 0 || vl == 0) return -1;
    std::vector<uint64_t> base_v;
    base_v.reserve((size_t)n_in + (size_t)max_steps + 4);
    for (int i = 0; i < n_in; ++i) {
        if (in_vals[i] > 0 && in_vals[i] <= vl) base_v.push_back(in_vals[i]);
    }
    if (base_v.empty()) return -1;

    std::vector<uint64_t> todo;
    for (int i = 0; i < n_req; ++i) {
        uint64_t tv = req_vals[i];
        if (tv == 0 || tv > vl) return -1;
        bool in_b = false;
        for (uint64_t bv : base_v) if (bv == tv) { in_b = true; break; }
        if (!in_b) todo.push_back(tv);
    }
    if (todo.empty()) return 0;

    struct EmitStep { uint8_t op; uint64_t a, b, res; };
    std::vector<EmitStep> committed;
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<WinNode> nodes;
    WinHT ht;
    auto build_layers = [&](int budget_rem) {
        nodes.clear();
        nodes.reserve(100000);
        ht.init(131072);
        for (uint64_t bv : base_v) {
            if (ht.find(bv) == -1) {
                ht.put(bv, (int32_t)nodes.size());
                nodes.push_back(WinNode{bv, -1, -1, 0, 0});
            }
        }
        int f0_end = (int)nodes.size();
        auto add_node = [&](uint64_t rv, int32_t ia, int32_t ib, uint8_t op, uint8_t cst, int cap_n) {
            if (rv == 0 || (int)nodes.size() >= cap_n) return;
            if (ht.find(rv) != -1) return;
            ht.put(rv, (int32_t)nodes.size());
            nodes.push_back(WinNode{rv, ia, ib, op, cst});
        };
        for (int i = 0; i < f0_end; ++i) {
            uint64_t a = nodes[i].val;
            for (int j = i; j < f0_end; ++j) {
                uint64_t b = nodes[j].val;
                add_node(apply_op_u64(0, a, b, vl), i, j, 0, 1, 96000);
                add_node(apply_op_u64(2, a, b, vl), i, j, 2, 1, 96000);
                if (a > b) add_node(a - b, i, j, 1, 1, 96000);
                else if (b > a) add_node(b - a, j, i, 1, 1, 96000);
                if (b > 0 && (a % b) == 0) add_node(a / b, i, j, 3, 1, 96000);
                else if (a > 0 && (b % a) == 0 && a != b) add_node(b / a, j, i, 3, 1, 96000);
            }
        }
        int f1_end = (int)nodes.size();
        if (budget_rem >= 2) {
            int f1_lim = std::min(f1_end, f0_end + 1400);
            for (int i = f0_end; i < f1_lim && (int)nodes.size() < 96000; ++i) {
                uint64_t a = nodes[i].val;
                for (int j = 0; j < f0_end && (int)nodes.size() < 96000; ++j) {
                    uint64_t b = nodes[j].val;
                    add_node(apply_op_u64(0, a, b, vl), i, j, 0, 2, 96000);
                    add_node(apply_op_u64(2, a, b, vl), i, j, 2, 2, 96000);
                    if (a > b) add_node(a - b, i, j, 1, 2, 96000);
                    else if (b > a) add_node(b - a, j, i, 1, 2, 96000);
                    if (b > 0 && (a % b) == 0) add_node(a / b, i, j, 3, 2, 96000);
                    else if (a > 0 && (b % a) == 0 && a != b) add_node(b / a, j, i, 3, 2, 96000);
                }
            }
        }
        return std::pair<int, int>(f0_end, f1_end);
    };

    auto unwind_to_steps = [&](int root_idx, std::vector<EmitStep>& seq_out) {
        std::vector<uint8_t> vis(nodes.size(), 0);
        std::vector<std::pair<int, int>> stk;
        stk.push_back({root_idx, 0});
        while (!stk.empty()) {
            int u = stk.back().first;
            int ph = stk.back().second;
            stk.pop_back();
            if (nodes[u].cost == 0 || vis[u]) continue;
            if (ph == 0) {
                stk.push_back({u, 1});
                if (nodes[u].pa >= 0 && nodes[nodes[u].pa].cost > 0) stk.push_back({nodes[u].pa, 0});
                if (nodes[u].pb >= 0 && nodes[u].pb != nodes[u].pa && nodes[nodes[u].pb].cost > 0) stk.push_back({nodes[u].pb, 0});
            } else {
                if (!vis[u]) {
                    vis[u] = 1;
                    seq_out.push_back(EmitStep{nodes[u].op, nodes[nodes[u].pa].val, nodes[nodes[u].pb].val, nodes[u].val});
                }
            }
        }
    };

    while (!todo.empty()) {
        int rem_bud = max_steps - (int)committed.size();
        if (rem_bud <= 0) return -1;
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el > 0.035) return -1;

        auto bounds = build_layers(rem_bud);
        int f0_end = bounds.first, f1_end = bounds.second;

        int best_ti = -1;
        std::vector<EmitStep> best_seq;
        int best_cnt = rem_bud + 1;

        for (int ti = 0; ti < (int)todo.size(); ++ti) {
            uint64_t tv = todo[ti];
            int idx = ht.find(tv);
            if (idx >= 0) {
                std::vector<EmitStep> seq;
                unwind_to_steps(idx, seq);
                if ((int)seq.size() < best_cnt) {
                    best_cnt = (int)seq.size();
                    best_ti = ti;
                    best_seq = std::move(seq);
                    if (best_cnt <= 1) break;
                }
                continue;
            }
            if (rem_bud >= 2) {
                // Backward 1-op meet against F_0 (rem>=2), F_1 (rem>=3), or F_2 (rem>=4 -> depth-4..5 exact MitM)
                int probe_lim = (rem_bud >= 4)
                    ? std::min((int)nodes.size(), f1_end + 8000)
                    : ((rem_bud >= 3) ? std::min(f1_end, f0_end + 1400) : f0_end);
                for (int pi = 0; pi < probe_lim; ++pi) {
                    uint64_t v = nodes[pi].val;
                    if ((int)nodes[pi].cost + 1 >= best_cnt) continue;
                    auto try_meet = [&](uint64_t need, uint8_t op_fin, bool sw) {
                        if (need == 0 || need > vl) return;
                        int ui = ht.find(need);
                        if (ui < 0) return;
                        int ub_c = (int)nodes[ui].cost + (int)nodes[pi].cost + 1;
                        if (ub_c > rem_bud || ub_c >= best_cnt) return;
                        std::vector<EmitStep> seq;
                        std::vector<uint8_t> vis(nodes.size(), 0);
                        auto collect_rec = [&](int r_i) {
                            std::vector<std::pair<int, int>> stk = {{r_i, 0}};
                            while (!stk.empty()) {
                                int u = stk.back().first, ph = stk.back().second; stk.pop_back();
                                if (nodes[u].cost == 0 || vis[u]) continue;
                                if (ph == 0) {
                                    stk.push_back({u, 1});
                                    if (nodes[u].pa >= 0 && nodes[nodes[u].pa].cost > 0 && !vis[nodes[u].pa]) stk.push_back({nodes[u].pa, 0});
                                    if (nodes[u].pb >= 0 && nodes[u].pb != nodes[u].pa && nodes[nodes[u].pb].cost > 0 && !vis[nodes[u].pb]) stk.push_back({nodes[u].pb, 0});
                                } else if (!vis[u]) {
                                    vis[u] = 1;
                                    seq.push_back(EmitStep{nodes[u].op, nodes[nodes[u].pa].val, nodes[nodes[u].pb].val, nodes[u].val});
                                }
                            }
                        };
                        collect_rec(ui);
                        collect_rec(pi);
                        uint64_t la = sw ? v : need;
                        uint64_t lb = sw ? need : v;
                        seq.push_back(EmitStep{op_fin, la, lb, tv});
                        if ((int)seq.size() < best_cnt) {
                            best_cnt = (int)seq.size();
                            best_ti = ti;
                            best_seq = std::move(seq);
                        }
                    };
                    if (tv > v) try_meet(tv - v, 0, false);
                    if (v > tv) try_meet(v - tv, 1, true);
                    if (tv + v <= vl) try_meet(tv + v, 1, false);
                    if (v > 1 && (tv % v) == 0) try_meet(tv / v, 2, false);
                    if (v > 1 && (__uint128_t)tv * (__uint128_t)v <= (__uint128_t)vl) try_meet(tv * v, 3, false);
                    if (tv > 0 && v > tv && (v % tv) == 0) try_meet(v / tv, 3, true);
                    if (best_cnt <= 2) break;
                }
            }
        }
        if (best_ti < 0 || best_cnt > rem_bud) return -1;
        for (const auto& es : best_seq) {
            committed.push_back(es);
            bool seen_bv = false;
            for (uint64_t bv : base_v) if (bv == es.res) { seen_bv = true; break; }
            if (!seen_bv) base_v.push_back(es.res);
        }
        todo.erase(todo.begin() + best_ti);
        for (int ti = (int)todo.size() - 1; ti >= 0; --ti) {
            for (uint64_t bv : base_v) {
                if (bv == todo[ti]) { todo.erase(todo.begin() + ti); break; }
            }
        }
    }

    int m = (int)committed.size();
    if (m > max_steps || m > max_out) return -1;
    for (int i = 0; i < m; ++i) {
        out_ops[i] = committed[i].op;
        out_a[i] = committed[i].a;
        out_b[i] = committed[i].b;
        out_res[i] = committed[i].res;
    }
    return m;
}

} // extern "C"
'''

_SA_LIB_CACHE: Optional[ctypes.CDLL] = None
_SA_LIB_FAILED: bool = False
_OP_TO_INT = {"+": 0, "-": 1, "*": 2, "/": 3}
_INT_TO_OP = ("+", "-", "*", "/")


def get_sa_clib() -> Optional[ctypes.CDLL]:
    """Lazily compile and load the C++17 Slack Annealer shared library."""
    global _SA_LIB_CACHE, _SA_LIB_FAILED
    if _SA_LIB_CACHE is not None:
        return _SA_LIB_CACHE
    if _SA_LIB_FAILED:
        return None
    gxx = shutil.which("g++")
    if gxx is None:
        _SA_LIB_FAILED = True
        diag_warn("sa_build", "g++ compiler not found in PATH", fatal_in_strict=True)
        return None

    try:
        tag = f"sa1_{zlib.crc32(_SA_CPP_SOURCE.encode('utf-8')):08x}"
        ext = ".dll" if os.name == "nt" else ".so"
        tdir = tempfile.gettempdir()
        so_path = os.path.join(tdir, f"santa2026_sa_engine_{tag}{ext}")
        if not os.path.exists(so_path):
            pid = os.getpid()
            cpp_path = os.path.join(tdir, f"santa2026_sa_engine_{tag}_{pid}.cpp")
            tmp_so = os.path.join(tdir, f"santa2026_sa_engine_{tag}_{pid}{ext}")
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(_SA_CPP_SOURCE)
            flags = [gxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-fopenmp"]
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
            if r_gxx.returncode != 0 and "-fopenmp" in flags:
                flags_no_omp = [fl for fl in flags if fl != "-fopenmp"]
                r_gxx = subprocess.run(
                    flags_no_omp + [cpp_path, "-o", tmp_so],
                    capture_output=True,
                    text=True,
                    timeout=45,
                )
            if r_gxx.returncode != 0:
                raise RuntimeError(f"g++ sa_engine failed (rc={r_gxx.returncode}): {(r_gxx.stderr or '').strip()[:500]}")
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
        lib.sa_knockout_optimize.argtypes = [
            u64_p, ctypes.c_int, u64_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
            u8_p, u8_p, u8_p, u8_p, ctypes.c_int,
            u8_p, u8_p, u8_p, u8_p, ctypes.c_int, ctypes.c_int,
        ]
        lib.sa_knockout_optimize.restype = ctypes.c_int
        lib.sa_slack_anneal.argtypes = [
            u64_p, ctypes.c_int, u64_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
            u8_p, u8_p, u8_p, u8_p, ctypes.c_int,
            u8_p, u8_p, u8_p, u8_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_int, ctypes.c_uint64,
        ]
        lib.sa_slack_anneal.restype = ctypes.c_int
        lib.sa_slack_anneal_omp.argtypes = [
            u64_p, ctypes.c_int, u64_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
            u8_p, u8_p, u8_p, u8_p, ctypes.c_int,
            u8_p, u8_p, u8_p, u8_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ]
        lib.sa_slack_anneal_omp.restype = ctypes.c_int
        lib.sa_optimize_topo_schedule.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            u8_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            u64_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            u8_p, u8_p, u8_p, u8_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_int, ctypes.c_uint64,
        ]
        lib.sa_optimize_topo_schedule.restype = ctypes.c_int
        lib.sa_optimize_topo_schedule_omp.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            u8_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            u64_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            u8_p, u8_p, u8_p, u8_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ]
        lib.sa_optimize_topo_schedule_omp.restype = ctypes.c_int
        lib.sa_exact_window_mitm.argtypes = [
            u64_p, ctypes.c_int, u64_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
            u8_p, u64_p, u64_p, u64_p, ctypes.c_int,
        ]
        lib.sa_exact_window_mitm.restype = ctypes.c_int
        _SA_LIB_CACHE = lib
        return lib
    except Exception as exc:
        _SA_LIB_FAILED = True
        diag_warn("sa_build", "Failed to compile/load C++17 sa_engine library", exc, fatal_in_strict=True)
        return None


def _pack_program(program: list[Instruction]):
    n = len(program)
    ops = (ctypes.c_uint8 * max(1, n))()
    s1 = (ctypes.c_uint8 * max(1, n))()
    s2 = (ctypes.c_uint8 * max(1, n))()
    dst = (ctypes.c_uint8 * max(1, n))()
    for i, inst in enumerate(program):
        ops[i] = _OP_TO_INT[inst.op]
        s1[i] = inst.src1
        s2[i] = inst.src2
        dst[i] = inst.dst
    return ops, s1, s2, dst


def _unpack_program(ops, s1, s2, dst, count: int) -> list[Instruction]:
    return [Instruction(_INT_TO_OP[ops[i]], int(s1[i]), int(s2[i]), int(dst[i])) for i in range(count)]


def knockout_program(puzzle: Puzzle, program: list[Instruction], *, deep_pair: bool = True) -> list[Instruction]:
    """
    Apply exact duplicate-target-safe DCE, live-register value forwarding, and
    single/pair knockout directly in register space. Monotonic & verified.
    """
    if not program:
        return program
    need_tgts = sorted(set(puzzle.targets) - set(puzzle.seeds))
    if not need_tgts or len(need_tgts) > 128 or puzzle.registers > 48:
        cleaned = remove_dead_ops(puzzle, program)
        return cleaned if (len(cleaned) <= len(program) and verify_program(puzzle, cleaned).valid) else program

    lib = get_sa_clib()
    if lib is None:
        cleaned = remove_dead_ops(puzzle, program)
        return cleaned if (len(cleaned) <= len(program) and verify_program(puzzle, cleaned).valid) else program

    n = len(program)
    max_out = max(n + 32, 64)
    s_arr = (ctypes.c_uint64 * len(puzzle.seeds))(*puzzle.seeds)
    t_arr = (ctypes.c_uint64 * len(need_tgts))(*need_tgts)
    i_op, i_s1, i_s2, i_dst = _pack_program(program)
    o_op = (ctypes.c_uint8 * max_out)()
    o_s1 = (ctypes.c_uint8 * max_out)()
    o_s2 = (ctypes.c_uint8 * max_out)()
    o_dst = (ctypes.c_uint8 * max_out)()

    out_len = lib.sa_knockout_optimize(
        s_arr, len(puzzle.seeds), t_arr, len(need_tgts),
        ctypes.c_uint64(puzzle.value_limit), puzzle.registers,
        i_op, i_s1, i_s2, i_dst, n,
        o_op, o_s1, o_s2, o_dst, max_out, 1 if deep_pair else 0,
    )
    if 0 <= out_len < n:
        cand = _unpack_program(o_op, o_s1, o_s2, o_dst, out_len)
        if verify_program(puzzle, cand).valid:
            return cand
    cleaned = remove_dead_ops(puzzle, program)
    return cleaned if (len(cleaned) < len(program) and verify_program(puzzle, cleaned).valid) else program


def slack_anneal_program(
    puzzle: Puzzle,
    program: list[Instruction],
    *,
    time_budget: float = 0.6,
    max_slack: int = 8,
    seed: int = 42,
    n_threads: int = 1,
) -> list[Instruction]:
    """
    Run native C++17 Slack Simulated Annealing + Cone LNS + Shortcut Injection +
    Remat-Slot Recoloring + Exact Knockout in 48-register space. Uses OpenMP restarts
    when `n_threads > 1`. Strictly monotonic.
    """
    if len(program) <= 2 or time_budget <= 0.0:
        return knockout_program(puzzle, program)

    need_tgts = sorted(set(puzzle.targets) - set(puzzle.seeds))
    if not need_tgts or len(need_tgts) > 128 or puzzle.registers > 48:
        return knockout_program(puzzle, program)

    lib = get_sa_clib()
    if lib is None:
        return knockout_program(puzzle, program)

    n = len(program)
    max_out = max(n + max_slack + 32, 128)
    s_arr = (ctypes.c_uint64 * len(puzzle.seeds))(*puzzle.seeds)
    t_arr = (ctypes.c_uint64 * len(need_tgts))(*need_tgts)
    i_op, i_s1, i_s2, i_dst = _pack_program(program)
    o_op = (ctypes.c_uint8 * max_out)()
    o_s1 = (ctypes.c_uint8 * max_out)()
    o_s2 = (ctypes.c_uint8 * max_out)()
    o_dst = (ctypes.c_uint8 * max_out)()

    nt = max(1, int(n_threads))
    if nt > 1 and hasattr(lib, "sa_slack_anneal_omp"):
        out_len = lib.sa_slack_anneal_omp(
            s_arr, len(puzzle.seeds), t_arr, len(need_tgts),
            ctypes.c_uint64(puzzle.value_limit), puzzle.registers,
            i_op, i_s1, i_s2, i_dst, n,
            o_op, o_s1, o_s2, o_dst, max_out,
            ctypes.c_double(time_budget), int(max_slack), ctypes.c_uint64(seed), nt,
        )
    else:
        out_len = lib.sa_slack_anneal(
            s_arr, len(puzzle.seeds), t_arr, len(need_tgts),
            ctypes.c_uint64(puzzle.value_limit), puzzle.registers,
            i_op, i_s1, i_s2, i_dst, n,
            o_op, o_s1, o_s2, o_dst, max_out,
            ctypes.c_double(time_budget), int(max_slack), ctypes.c_uint64(seed),
        )
    if 0 <= out_len < n:
        cand = _unpack_program(o_op, o_s1, o_s2, o_dst, out_len)
        if verify_program(puzzle, cand).valid:
            return cand
    return knockout_program(puzzle, program)


def sa_optimize_topo_schedule(
    puzzle: Puzzle,
    defs: dict[int, tuple[str, int, int]],
    needed: set[int],
    init_scheds: list[list[int]],
    *,
    time_budget: float = 0.6,
    max_iters: int = 4500,
    seed: int = 1234567,
    n_threads: int = 1,
) -> Optional[list[Instruction]]:
    """
    Zero-allocation C++17 exact register-allocator evaluation & topological schedule SA.
    Sweeps remat weightings {0.15, 0.35, 0.65, 1.0} and safe seed_pin free_dead_seeds={0,1},
    applying single-node JIT/eager slides and ancestor-cluster block moves, returning a
    verified register-machine Instruction list or None if unavailable/invalid.
    """
    if not needed or not init_scheds or puzzle.registers > 64:
        return None
    seeds = list(dict.fromkeys(puzzle.seeds))
    S = len(seeds)
    if S > 64 or S > puzzle.registers:
        return None
    lib = get_sa_clib()
    if lib is None:
        return None

    nodes = sorted(needed)
    N = len(nodes)
    idx_of = {v: i for i, v in enumerate(nodes)}
    seed_of = {s: i for i, s in enumerate(seeds)}

    valid_inits = [sc for sc in init_scheds if len(sc) == N]
    if not valid_inits:
        return None

    node_op = (ctypes.c_uint8 * N)()
    pa = (ctypes.c_int * N)()
    pb = (ctypes.c_int * N)()
    sai = (ctypes.c_int * N)()
    sbi = (ctypes.c_int * N)()
    smask = (ctypes.c_uint64 * N)()

    memo_sm: dict[int, int] = {}

    def _seed_mask(u: int) -> int:
        if u in seed_of:
            return 1 << seed_of[u]
        if u in memo_sm:
            return memo_sm[u]
        st: list[tuple[int, int]] = [(u, 0)]
        while st:
            x, ph = st.pop()
            if x in seed_of or x in memo_sm:
                continue
            _, xa, xb = defs[x]
            if ph == 0:
                st.append((x, 1))
                if xa not in seed_of and xa not in memo_sm:
                    st.append((xa, 0))
                if xb != xa and xb not in seed_of and xb not in memo_sm:
                    st.append((xb, 0))
            else:
                ma = (1 << seed_of[xa]) if xa in seed_of else memo_sm[xa]
                mb = (1 << seed_of[xb]) if xb in seed_of else memo_sm[xb]
                memo_sm[x] = ma | mb
        return memo_sm[u]

    for i, v in enumerate(nodes):
        op, a, b = defs[v]
        node_op[i] = _OP_TO_INT[op]
        ia = idx_of.get(a, -1)
        ib = idx_of.get(b, -1)
        pa[i] = ia
        pb[i] = ib
        sai[i] = seed_of.get(a, -1) if ia < 0 else -1
        sbi[i] = seed_of.get(b, -1) if ib < 0 else -1
        smask[i] = _seed_mask(v)

    n_inits = len(valid_inits)
    flat_inits = (ctypes.c_int * (N * n_inits))(*[idx_of[v] for sc in valid_inits for v in sc])
    max_out = N + 512
    o_op = (ctypes.c_uint8 * max_out)()
    o_s1 = (ctypes.c_uint8 * max_out)()
    o_s2 = (ctypes.c_uint8 * max_out)()
    o_dst = (ctypes.c_uint8 * max_out)()

    nt = max(1, min(16, int(n_threads)))
    if nt > 1 and hasattr(lib, "sa_optimize_topo_schedule_omp"):
        m = lib.sa_optimize_topo_schedule_omp(
            N, S, puzzle.registers,
            node_op, pa, pb, sai, sbi, smask,
            flat_inits, n_inits,
            o_op, o_s1, o_s2, o_dst, max_out,
            ctypes.c_double(time_budget), int(max_iters), ctypes.c_uint64(seed), nt,
        )
    else:
        m = lib.sa_optimize_topo_schedule(
            N, S, puzzle.registers,
            node_op, pa, pb, sai, sbi, smask,
            flat_inits, n_inits,
            o_op, o_s1, o_s2, o_dst, max_out,
            ctypes.c_double(time_budget), int(max_iters), ctypes.c_uint64(seed),
        )
    if m <= 0 or m > max_out:
        return None
    cand = _unpack_program(o_op, o_s1, o_s2, o_dst, m)
    if verify_program(puzzle, cand).valid:
        return cand
    return None


def extract_program_defs(puzzle: Puzzle, program: list[Instruction]) -> dict[int, tuple[str, int, int]]:
    """
    Extract value-level recipe mapping `{value: (op, a, b)}` from any valid
    register-machine program for downstream DAG recombination / CP-SAT pooling.
    """
    defs: dict[int, tuple[str, int, int]] = {}
    regs: list[Optional[int]] = [None] * puzzle.registers
    for i, s in enumerate(puzzle.seeds):
        regs[i] = s
    seen = set(puzzle.seeds)
    for inst in program:
        a = regs[inst.src1]
        b = regs[inst.src2]
        if a is None or b is None:
            return {}
        rv = apply_op(inst.op, a, b, puzzle.value_limit)
        if rv is None:
            return {}
        regs[inst.dst] = rv
        if rv not in seen and rv not in defs:
            defs[rv] = (inst.op, a, b)
            seen.add(rv)
    return defs


def extract_all_program_recipes(puzzle: Puzzle, program: list[Instruction]) -> list[tuple[str, int, int, int]]:
    """Extract all unique valid ValueOp edges `(op, a, b, res)` executed in `program`."""
    edges: list[tuple[str, int, int, int]] = []
    seen_e: set[tuple[str, int, int, int]] = set()
    regs: list[Optional[int]] = [None] * puzzle.registers
    for i, s in enumerate(puzzle.seeds):
        regs[i] = s
    for inst in program:
        a = regs[inst.src1]
        b = regs[inst.src2]
        if a is None or b is None:
            break
        rv = apply_op(inst.op, a, b, puzzle.value_limit)
        if rv is None:
            break
        regs[inst.dst] = rv
        if rv not in puzzle.seed_set:
            if inst.op in ("+", "*") and a > b:
                key = (inst.op, b, a, rv)
            else:
                key = (inst.op, a, b, rv)
            if key not in seen_e:
                seen_e.add(key)
                edges.append(key)
    return edges


def exact_window_superopt_steps(
    in_vals: list[int],
    req_vals: list[int],
    vl: int,
    *,
    max_steps: int,
) -> Optional[list[tuple[str, int, int, int]]]:
    """
    Run C++17 exact 1..4-step bidirectional MITM over `in_vals` to synthesize all
    `req_vals` in at most `max_steps` instructions (<2 ms).
    """
    if not in_vals or not req_vals or max_steps <= 0:
        return None
    lib = get_sa_clib()
    if lib is None or not hasattr(lib, "sa_exact_window_mitm"):
        return None
    n_in = len(in_vals)
    n_req = len(req_vals)
    in_arr = (ctypes.c_uint64 * n_in)(*in_vals)
    req_arr = (ctypes.c_uint64 * n_req)(*req_vals)
    max_out = max(1, int(max_steps)) + 4
    o_op = (ctypes.c_uint8 * max_out)()
    o_a = (ctypes.c_uint64 * max_out)()
    o_b = (ctypes.c_uint64 * max_out)()
    o_r = (ctypes.c_uint64 * max_out)()
    m = lib.sa_exact_window_mitm(
        in_arr, n_in, req_arr, n_req, ctypes.c_uint64(vl), int(max_steps),
        o_op, o_a, o_b, o_r, max_out,
    )
    if m < 0 or m > max_steps:
        return None
    steps = [
        (_INT_TO_OP[o_op[i]], int(o_a[i]), int(o_b[i]), int(o_r[i]))
        for i in range(m)
    ]
    avail = set(in_vals)
    for op, a, b, r in steps:
        if a not in avail or b not in avail or apply_op(op, a, b, vl) != r:
            return None
        avail.add(r)
    if not all(rv in avail for rv in req_vals):
        return None
    return steps
