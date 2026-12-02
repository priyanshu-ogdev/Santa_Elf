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

    // Now test appending at END (clean 100% safe!) or at `bn` dead slot:
    // From final `regs` (bn) — and up to 4 midpoints where dead regs exist — search 1-op or 2-op (<=3 ops < old_cone)!
    const uint64_t* r_end = &bsnaps[(size_t)bn * MAX_REGS];
    int live_r[MAX_REGS], n_live = 0;
    uint8_t scratch_r = 47;
    for (int r = 0; r < ctx.n_regs; ++r) {
        if (r_end[r] > 0) live_r[n_live++] = r;
        else scratch_r = (uint8_t)r;
    }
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
    // For each S1 item u, check if u op r_c == tval (2 ops total!)
    for (const auto& it : s1) {
        uint64_t u = it.v;
        for (int c_i = 0; c_i < n_live; ++c_i) {
            int rc = live_r[c_i]; uint64_t c = r_end[rc];
            uint8_t op2 = 255, x1 = scratch_r, x2 = (uint8_t)rc;
            if (u + c == tval) op2 = 0;
            else if (u * c == tval) op2 = 2;
            else if (u > c && u - c == tval) op2 = 1;
            else if (c > u && c - u == tval) { op2 = 1; x1 = (uint8_t)rc; x2 = scratch_r; }
            else if (c > 0 && u % c == 0 && u / c == tval) op2 = 3;
            else if (u > 0 && c % u == 0 && c / u == tval) { op2 = 3; x1 = (uint8_t)rc; x2 = scratch_r; }
            if (op2 != 255) {
                base.push_back(PackedInstr{it.op, it.ra, it.rb, scratch_r});
                base.push_back(PackedInstr{op2, x1, x2, scratch_r});
                if (verify_fast(ctx, base.data(), (int)base.size())) {
                    prog.swap(base);
                    return true;
                }
                base.resize(bn);
            }
        }
    }
    if (old_cone <= 3) return false;

    // Check 3-op: sort s1 by value and two-pointer / hash check s1 + s1, s1 - s1, s1 * s1 == tval!
    std::sort(s1.begin(), s1.end(), [](const S1Item& x, const S1Item& y) { return x.v < y.v; });
    uint8_t scr2 = (scratch_r == 47) ? 46 : 47;
    if (scr2 == scratch_r) return false;
    // Two-pointer scan for a + b == tval
    size_t l = 0, r = s1.size();
    while (l < r) {
        uint64_t sum = s1[l].v + s1[r - 1].v;
        if (sum == tval) {
            base.push_back(PackedInstr{s1[l].op, s1[l].ra, s1[l].rb, scratch_r});
            base.push_back(PackedInstr{s1[r - 1].op, s1[r - 1].ra, s1[r - 1].rb, scr2});
            base.push_back(PackedInstr{0, scratch_r, scr2, scr2});
            if (verify_fast(ctx, base.data(), (int)base.size())) { prog.swap(base); return true; }
            base.resize(bn);
            break;
        }
        if (sum < tval) l++;
        else r--;
    }
    // Binary search for a - b == tval and a * b == tval
    for (size_t idx = 0; idx < s1.size(); ++idx) {
        uint64_t a = s1[idx].v;
        if (a > tval) {
            uint64_t need = a - tval;
            auto it = std::lower_bound(s1.begin(), s1.end(), need, [](const S1Item& x, uint64_t v) { return x.v < v; });
            if (it != s1.end() && it->v == need) {
                base.push_back(PackedInstr{s1[idx].op, s1[idx].ra, s1[idx].rb, scratch_r});
                base.push_back(PackedInstr{it->op, it->ra, it->rb, scr2});
                base.push_back(PackedInstr{1, scratch_r, scr2, scr2});
                if (verify_fast(ctx, base.data(), (int)base.size())) { prog.swap(base); return true; }
                base.resize(bn);
            }
        }
        if (tval % a == 0) {
            uint64_t need = tval / a;
            auto it = std::lower_bound(s1.begin(), s1.end(), need, [](const S1Item& x, uint64_t v) { return x.v < v; });
            if (it != s1.end() && it->v == need) {
                base.push_back(PackedInstr{s1[idx].op, s1[idx].ra, s1[idx].rb, scratch_r});
                base.push_back(PackedInstr{it->op, it->ra, it->rb, scr2});
                base.push_back(PackedInstr{2, scratch_r, scr2, scr2});
                if (verify_fast(ctx, base.data(), (int)base.size())) { prog.swap(base); return true; }
                base.resize(bn);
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
    if (r_kind < 35) {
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
    } else if (r_kind < 70) {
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
    int nt = n_threads < 1 ? 1 : (n_threads > 8 ? 8 : n_threads);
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
