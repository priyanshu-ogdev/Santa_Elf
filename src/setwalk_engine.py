"""
src/setwalk_engine.py
Native C++17 Full-DAG Value-Set Walk Engine (`SetWalk` / `Triwalk`).

Unlike 48-register peepholes (limited to live registers) or fixed-basis static
dictionaries, `setwalk_engine` operates directly on the full value-expression
DAG `V` (`~100..350` computed values simultaneously) with exact topological &
span checks:
  Pass 1: Exhaustive R1(V) 1-op DAG shortcuts (replaces multi-step cones).
  Pass 2: Exhaustive R1(V) op V 2-op inverse DAG shortcuts.
  Pass 3: Sorted R1(V) 3-op/4-op MITM shortcuts (`r1 * r2`, `r1 +- r2`,
          `(r1 * c) +- rem` with `rem in V U R1`) attacking `cone >= 4` nodes.
  Pass 4: Triwalk Slack Node-Deletion / Re-wiring Perturbations with fast
          incremental repair and Pass 1-3 cascade cleanup.
  Pass 5: Exact Rational / Division Bridges `(b * u +- r) / a` across `V`.

Outputs BOTH an improved compiled `48`-register program (monotonically verified)
AND the reduced value-DAG definitions `{val: (op, a, b)}` for global CP-SAT/HiGHS
recipe recombination (`recombiner.py`).
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import tempfile
import zlib
from typing import Optional

from src.utils import Instruction, Puzzle, apply_op, diag_warn
from src.verifier import verify_program
from src.dag_compiler import compile_dag
from src.postpass import remove_dead_ops
from src.sa_engine import extract_program_defs

_SETWALK_CPP_SOURCE = r'''
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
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

struct U64HT {
    uint32_t cap = 0, mask = 0;
    std::vector<uint64_t> k;
    std::vector<int32_t> v;

    void init(uint32_t n_expected) {
        uint32_t c = 512;
        while (c < n_expected * 2u) c <<= 1;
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

    inline void put(uint64_t x, int32_t val) {
        if (x == 0) return;
        uint32_t h = h64(x) & mask;
        while (k[h] != 0ULL) {
            if (k[h] == x) { v[h] = val; return; }
            h = (h + 1u) & mask;
        }
        k[h] = x; v[h] = val;
    }
};

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next() {
        uint64_t x = s; x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        s = x; return x;
    }
    inline int rand_int(int n) { return (int)(next() % (uint64_t)n); }
    inline double rand_f() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct DAGState {
    uint64_t vl = 0;
    std::vector<uint64_t> seeds;
    std::vector<uint64_t> targets;
    struct Entry {
        uint64_t val, a_val, b_val;
        uint8_t op;
    };
    std::vector<Entry> ops;
    U64HT pos_map; // val -> ops idx (>=0) or -2 for seed

    void rebuild_map() {
        pos_map.init((uint32_t)(ops.size() + seeds.size() + 32));
        for (uint64_t s : seeds) pos_map.put(s, -2);
        for (int i = 0; i < (int)ops.size(); ++i) pos_map.put(ops[i].val, i);
    }

    bool prune_and_topo() {
        rebuild_map();
        std::vector<uint8_t> live(ops.size(), 0);
        std::vector<int> stk;
        for (uint64_t t : targets) {
            int idx = pos_map.find(t);
            if (idx == -1) return false;
            if (idx >= 0 && !live[idx]) stk.push_back(idx);
        }
        while (!stk.empty()) {
            int u = stk.back(); stk.pop_back();
            if (live[u]) continue;
            live[u] = 1;
            int ia = pos_map.find(ops[u].a_val);
            int ib = pos_map.find(ops[u].b_val);
            if (ia == -1 || ib == -1) return false;
            if (ia >= 0 && !live[ia]) stk.push_back(ia);
            if (ib >= 0 && !live[ib]) stk.push_back(ib);
        }

        // Preserve order where already valid; fall back to Kahn if rewired
        std::vector<Entry> kept;
        kept.reserve(ops.size());
        U64HT ready;
        ready.init((uint32_t)(ops.size() + seeds.size() + 32));
        for (uint64_t s : seeds) ready.put(s, 1);
        bool need_kahn = false;
        for (size_t i = 0; i < ops.size(); ++i) {
            if (!live[i]) continue;
            const auto& e = ops[i];
            if (ready.find(e.a_val) == -1 || ready.find(e.b_val) == -1) {
                need_kahn = true;
                break;
            }
            kept.push_back(e);
            ready.put(e.val, 1);
        }
        if (!need_kahn) {
            ops.swap(kept);
            rebuild_map();
            return true;
        }

        std::vector<Entry> live_ops;
        for (size_t i = 0; i < ops.size(); ++i) if (live[i]) live_ops.push_back(ops[i]);
        int M = (int)live_ops.size();
        std::vector<Entry> sorted_ops;
        sorted_ops.reserve(M);
        std::vector<uint8_t> done(M, 0);
        ready.init((uint32_t)(M + seeds.size() + 32));
        for (uint64_t s : seeds) ready.put(s, 1);
        while ((int)sorted_ops.size() < M) {
            bool prog = false;
            for (int k = 0; k < M; ++k) {
                if (!done[k] && ready.find(live_ops[k].a_val) != -1 && ready.find(live_ops[k].b_val) != -1) {
                    done[k] = 1;
                    sorted_ops.push_back(live_ops[k]);
                    ready.put(live_ops[k].val, 1);
                    prog = true;
                }
            }
            if (!prog) return false;
        }
        ops.swap(sorted_ops);
        rebuild_map();
        return true;
    }

    int cone_size_at(int idx, const std::vector<int>& outdeg, const U64HT& tgt_set) const {
        int cnt = 0;
        std::vector<int> q = {idx};
        std::vector<uint8_t> vis(ops.size(), 0);
        vis[idx] = 1;
        while (!q.empty()) {
            int u = q.back(); q.pop_back();
            cnt++;
            int ia = pos_map.find(ops[u].a_val);
            int ib = pos_map.find(ops[u].b_val);
            if (ia >= 0 && !vis[ia] && outdeg[ia] == 1 && tgt_set.find(ops[ia].val) == -1) {
                vis[ia] = 1; q.push_back(ia);
            }
            if (ib >= 0 && !vis[ib] && outdeg[ib] == 1 && tgt_set.find(ops[ib].val) == -1) {
                vis[ib] = 1; q.push_back(ib);
            }
        }
        return cnt;
    }
};

struct R1Item {
    uint64_t rv, oa, ob;
    uint8_t op;
    int rank;
};

static void build_r1_table(
    const DAGState& st,
    const std::vector<std::pair<uint64_t, int>>& avail,
    U64HT& r1_ht,
    std::vector<R1Item>& r1_list,
    size_t max_r1
) {
    r1_list.clear();
    r1_list.reserve(std::min<size_t>(avail.size() * avail.size(), max_r1));
    r1_ht.init((uint32_t)std::min<size_t>(max_r1 * 2 + 1024, 1u << 21));
    auto add_r1 = [&](uint8_t op, uint64_t oa, uint64_t ob, uint64_t rv, int rnk) {
        if (rv == 0 || st.pos_map.find(rv) != -1) return;
        int ex = r1_ht.find(rv);
        if (ex >= 0) {
            if (rnk < r1_list[ex].rank) r1_list[ex] = R1Item{rv, oa, ob, op, rnk};
            return;
        }
        if (r1_list.size() < max_r1) {
            r1_ht.put(rv, (int32_t)r1_list.size());
            r1_list.push_back(R1Item{rv, oa, ob, op, rnk});
        }
    };
    for (size_t i = 0; i < avail.size(); ++i) {
        uint64_t a = avail[i].first; int ra = avail[i].second;
        for (size_t j = i; j < avail.size(); ++j) {
            uint64_t b = avail[j].first; int rb = avail[j].second;
            int rmax = std::max(ra, rb);
            add_r1(0, a, b, apply_u64(0, a, b, st.vl), rmax);
            add_r1(2, a, b, apply_u64(2, a, b, st.vl), rmax);
            if (a > b) add_r1(1, a, b, a - b, rmax);
            else if (b > a) add_r1(1, b, a, b - a, rmax);
            if (b > 0 && a % b == 0) add_r1(3, a, b, a / b, rmax);
            else if (a > 0 && b % a == 0 && a != b) add_r1(3, b, a, b / a, rmax);
        }
    }
}

// Pass 1 + Pass 2 deterministic R1/R2 DAG minimization loop
static inline double sw_elapsed_s(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

static bool run_r1_r2_passes(DAGState& st, std::chrono::steady_clock::time_point t0, double lim) {
    bool any_gain = false;
    bool improved = true;
    while (improved && sw_elapsed_s(t0) < lim) {
        improved = false;
        int M = (int)st.ops.size();
        std::vector<std::pair<uint64_t, int>> avail;
        avail.reserve(st.seeds.size() + M);
        for (uint64_t s : st.seeds) avail.push_back({s, -1});
        for (int i = 0; i < M; ++i) avail.push_back({st.ops[i].val, i});

        // Pass 1: 1-op full-DAG shortcut
        for (size_t i = 0; i < avail.size() && !improved; ++i) {
            uint64_t a = avail[i].first; int ra = avail[i].second;
            for (size_t j = i; j < avail.size() && !improved; ++j) {
                uint64_t b = avail[j].first; int rb = avail[j].second;
                int rmax = std::max(ra, rb);
                auto test1 = [&](uint8_t op, uint64_t oa, uint64_t ob, uint64_t rv) {
                    if (rv == 0) return;
                    int idx = st.pos_map.find(rv);
                    if (idx > rmax) {
                        DAGState cand = st;
                        cand.ops[idx] = DAGState::Entry{rv, oa, ob, op};
                        if (cand.prune_and_topo() && cand.ops.size() < st.ops.size()) {
                            st = std::move(cand);
                            improved = true; any_gain = true;
                        }
                    }
                };
                test1(0, a, b, apply_u64(0, a, b, st.vl));
                if (!improved) test1(2, a, b, apply_u64(2, a, b, st.vl));
                if (!improved && a > b) test1(1, a, b, a - b);
                if (!improved && b > a) test1(1, b, a, b - a);
                if (!improved && b > 0 && a % b == 0) test1(3, a, b, a / b);
                if (!improved && a > 0 && b % a == 0 && a != b) test1(3, b, a, b / a);
            }
        }
        if (improved) continue;

        // Pass 2: 2-op full-DAG shortcut via R1 hash
        U64HT r1_ht;
        std::vector<R1Item> r1_list;
        build_r1_table(st, avail, r1_ht, r1_list, 750000);

        std::vector<int> outdeg(M, 0);
        for (int i = 0; i < M; ++i) {
            int ia = st.pos_map.find(st.ops[i].a_val);
            int ib = st.pos_map.find(st.ops[i].b_val);
            if (ia >= 0) outdeg[ia]++;
            if (ib >= 0) outdeg[ib]++;
        }
        for (int idx = 0; idx < M && !improved; ++idx) {
            if (sw_elapsed_s(t0) >= lim) break;
            int ia = st.pos_map.find(st.ops[idx].a_val);
            int ib = st.pos_map.find(st.ops[idx].b_val);
            if ((ia < 0 || outdeg[ia] > 1) && (ib < 0 || outdeg[ib] > 1)) continue;
            auto has_priv_parent = [&](int node_i) -> bool {
                if (node_i < 0) return false;
                int p1 = st.pos_map.find(st.ops[node_i].a_val);
                int p2 = st.pos_map.find(st.ops[node_i].b_val);
                return (p1 >= 0 && outdeg[p1] == 1) || (p2 >= 0 && outdeg[p2] == 1);
            };
            bool both_priv = (ia >= 0 && outdeg[ia] == 1 && ib >= 0 && outdeg[ib] == 1 && ia != ib);
            if (!both_priv && !has_priv_parent(ia) && !has_priv_parent(ib)) continue;
            uint64_t T = st.ops[idx].val;
            for (size_t ci = 0; ci < avail.size() && avail[ci].second < idx; ++ci) {
                uint64_t c = avail[ci].first;
                int rc = avail[ci].second;
                auto check_u = [&](uint64_t u, uint8_t op2, uint64_t l2, uint64_t r2) {
                    if (u == 0 || u > st.vl) return;
                    int r1_idx = r1_ht.find(u);
                    if (r1_idx >= 0 && r1_list[r1_idx].rank < idx && rc < idx) {
                        const auto& it = r1_list[r1_idx];
                        DAGState cand = st;
                        cand.ops[idx] = DAGState::Entry{T, l2, r2, op2};
                        cand.ops.insert(cand.ops.begin() + idx, DAGState::Entry{it.rv, it.oa, it.ob, it.op});
                        if (cand.prune_and_topo() && cand.ops.size() < st.ops.size()) {
                            st = std::move(cand);
                            improved = true; any_gain = true;
                        }
                    }
                };
                if (T > c) check_u(T - c, 0, T - c, c);
                if (improved) break;
                if (T + c <= st.vl) check_u(T + c, 1, T + c, c);
                if (improved) break;
                if (c > T) check_u(c - T, 1, c, c - T);
                if (improved) break;
                if (c > 1 && T % c == 0) check_u(T / c, 2, T / c, c);
                if (improved) break;
                if (c > 1 && (__uint128_t)T * c <= (__uint128_t)st.vl) check_u(T * c, 3, T * c, c);
                if (improved) break;
                if (c > 0 && T > 0 && c % T == 0 && c > T) check_u(c / T, 3, c, c / T);
                if (improved) break;
            }
        }
    }
    return any_gain;
}

// Pass 3: Deep R1*R1, R1+-R1, and (R1*c)+-rem MITM on cone >= 4 nodes!
static bool run_pass3_mitm_dag(DAGState& st, std::chrono::steady_clock::time_point t0, double lim) {
    bool any_gain = false;
    bool improved = true;
    int pass_cnt = 0;
    while (improved && pass_cnt++ < 4 && sw_elapsed_s(t0) < lim) {
        improved = false;
        int M = (int)st.ops.size();
        U64HT tgt_set; tgt_set.init((uint32_t)(st.targets.size() * 2 + 16));
        for (uint64_t tv : st.targets) tgt_set.put(tv, 1);

        std::vector<int> outdeg(M, 0);
        for (int i = 0; i < M; ++i) {
            int ia = st.pos_map.find(st.ops[i].a_val);
            int ib = st.pos_map.find(st.ops[i].b_val);
            if (ia >= 0) outdeg[ia]++;
            if (ib >= 0) outdeg[ib]++;
        }
        std::vector<std::pair<int, int>> big_nodes; // (cone, idx)
        for (int i = 0; i < M; ++i) {
            int csz = st.cone_size_at(i, outdeg, tgt_set);
            if (csz >= 4) big_nodes.push_back({csz, i});
        }
        if (big_nodes.empty()) break;
        std::sort(big_nodes.rbegin(), big_nodes.rend());

        std::vector<std::pair<uint64_t, int>> avail;
        for (uint64_t s : st.seeds) avail.push_back({s, -1});
        for (int i = 0; i < M; ++i) avail.push_back({st.ops[i].val, i});

        U64HT r1_ht;
        std::vector<R1Item> r1_list;
        build_r1_table(st, avail, r1_ht, r1_list, 650000);
        // Sorted indices into r1_list by rv for fast binary searches!
        std::vector<uint32_t> r1_sidx(r1_list.size());
        for (size_t i = 0; i < r1_list.size(); ++i) r1_sidx[i] = (uint32_t)i;
        std::sort(r1_sidx.begin(), r1_sidx.end(), [&](uint32_t x, uint32_t y) {
            return r1_list[x].rv < r1_list[y].rv;
        });
        std::vector<uint64_t> r1_svals(r1_list.size());
        for (size_t i = 0; i < r1_list.size(); ++i) r1_svals[i] = r1_list[r1_sidx[i]].rv;

        for (const auto& bn : big_nodes) {
            if (sw_elapsed_s(t0) >= lim || improved) break;
            int cone = bn.first, idx = bn.second;
            uint64_t T = st.ops[idx].val;

            // 3a: T = r1_a * r1_b or r1_a +- r1_b (3 ops -> beats cone >= 4!)
            for (size_t p = 0; p < r1_sidx.size() && !improved; ++p) {
                const auto& ra = r1_list[r1_sidx[p]];
                if (ra.rank >= idx) continue;
                uint64_t av = ra.rv;
                auto try_3op = [&](uint64_t need, uint8_t op2, uint64_t lhs, uint64_t rhs) {
                    if (need == 0 || need > st.vl) return;
                    int hb = r1_ht.find(need);
                    if (hb >= 0 && r1_list[hb].rank < idx) {
                        const auto& rb = r1_list[hb];
                        DAGState cand = st;
                        cand.ops[idx] = DAGState::Entry{T, lhs, rhs, op2};
                        cand.ops.insert(cand.ops.begin() + idx, DAGState::Entry{rb.rv, rb.oa, rb.ob, rb.op});
                        if (rb.rv != ra.rv) {
                            cand.ops.insert(cand.ops.begin() + idx, DAGState::Entry{ra.rv, ra.oa, ra.ob, ra.op});
                        }
                        if (cand.prune_and_topo() && cand.ops.size() < st.ops.size()) {
                            st = std::move(cand);
                            improved = true; any_gain = true;
                        }
                    }
                };
                if (av > 1 && T % av == 0) try_3op(T / av, 2, av, T / av);
                if (!improved && T > av) try_3op(T - av, 0, av, T - av);
                if (!improved && av > T) try_3op(av - T, 1, av, av - T);
                if (!improved && T + av <= st.vl) try_3op(T + av, 1, T + av, av);
            }
            if (improved || cone < 5) continue;

            // 3b: T = (r1 * c1) +- rem where c1 in avail[<idx], rem in V[<idx] (3 ops) or rem in R1[<idx] (4 ops)!
            for (size_t ci = 0; ci < avail.size() && avail[ci].second < idx && !improved; ++ci) {
                uint64_t c = avail[ci].first;
                if (c <= 1) continue;
                uint64_t q0 = T / c;
                auto it = std::lower_bound(r1_svals.begin(), r1_svals.end(), q0);
                size_t pos = (size_t)(it - r1_svals.begin());
                size_t lo = (pos >= 2) ? pos - 2 : 0;
                size_t hi = std::min(r1_svals.size(), pos + 3);
                for (size_t k = lo; k < hi && !improved; ++k) {
                    const auto& ra = r1_list[r1_sidx[k]];
                    if (ra.rank >= idx) continue;
                    __uint128_t prod128 = (__uint128_t)ra.rv * (__uint128_t)c;
                    if (prod128 == 0 || prod128 > (__uint128_t)st.vl) continue;
                    uint64_t prod = (uint64_t)prod128;
                    uint64_t rem = (T >= prod) ? (T - prod) : (prod - T);
                    if (rem == 0) continue;
                    int hv = st.pos_map.find(rem);
                    int hp = st.pos_map.find(prod);
                    if (hp >= idx) continue;
                    if (hv < idx && hv != -1) {
                        DAGState cand = st;
                        cand.ops[idx] = (T > prod)
                            ? DAGState::Entry{T, prod, rem, 0}
                            : DAGState::Entry{T, prod, rem, 1};
                        if (hp == -1) {
                            cand.ops.insert(cand.ops.begin() + idx, DAGState::Entry{prod, ra.rv, c, 2});
                            cand.ops.insert(cand.ops.begin() + idx, DAGState::Entry{ra.rv, ra.oa, ra.ob, ra.op});
                        }
                        if (cand.prune_and_topo() && cand.ops.size() < st.ops.size()) {
                            st = std::move(cand);
                            improved = true; any_gain = true;
                        }
                    } else if (cone >= 6 && hp == -1) {
                        int hr = r1_ht.find(rem);
                        if (hr >= 0 && r1_list[hr].rank < idx) {
                            const auto& rr = r1_list[hr];
                            DAGState cand = st;
                            cand.ops[idx] = (T > prod)
                                ? DAGState::Entry{T, prod, rem, 0}
                                : DAGState::Entry{T, prod, rem, 1};
                            cand.ops.insert(cand.ops.begin() + idx, DAGState::Entry{prod, ra.rv, c, 2});
                            cand.ops.insert(cand.ops.begin() + idx, DAGState::Entry{rr.rv, rr.oa, rr.ob, rr.op});
                            if (rr.rv != ra.rv) {
                                cand.ops.insert(cand.ops.begin() + idx, DAGState::Entry{ra.rv, ra.oa, ra.ob, ra.op});
                            }
                            if (cand.prune_and_topo() && cand.ops.size() < st.ops.size()) {
                                st = std::move(cand);
                                improved = true; any_gain = true;
                            }
                        }
                    }
                }
            }
            if (improved || cone < 4) continue;

            // 3c: Scaled division shortcut T = (ra / c) +- rem with ra in R1[<idx], rem in avail[<idx]
            for (size_t ci = 0; ci < avail.size() && avail[ci].second < idx && !improved; ++ci) {
                uint64_t c = avail[ci].first;
                if (c <= 1 || c > 512ULL) continue;
                for (size_t ri = 0; ri < avail.size() && avail[ri].second < idx && !improved; ++ri) {
                    uint64_t rem = avail[ri].first;
                    for (int sgn = 0; sgn < 2 && !improved; ++sgn) {
                        uint64_t quot = (sgn == 0) ? (T > rem ? (T - rem) : 0ULL) : (T + rem <= st.vl ? (T + rem) : 0ULL);
                        if (quot == 0ULL) continue;
                        __uint128_t target_ra = (__uint128_t)quot * (__uint128_t)c;
                        if (target_ra > (__uint128_t)st.vl) continue;
                        int hr = r1_ht.find((uint64_t)target_ra);
                        if (hr >= 0 && r1_list[hr].rank < idx) {
                            const auto& ra = r1_list[hr];
                            uint64_t qv = quot;
                            DAGState cand = st;
                            cand.ops[idx] = (sgn == 0)
                                ? DAGState::Entry{T, qv, rem, 0}
                                : DAGState::Entry{T, qv, rem, 1};
                            cand.ops.insert(cand.ops.begin() + idx, DAGState::Entry{qv, ra.rv, c, 3});
                            cand.ops.insert(cand.ops.begin() + idx, DAGState::Entry{ra.rv, ra.oa, ra.ob, ra.op});
                            if (cand.prune_and_topo() && cand.ops.size() < st.ops.size()) {
                                st = std::move(cand);
                                improved = true; any_gain = true;
                            }
                        }
                    }
                }
            }
        }
    }
    return any_gain;
}

// Pass 3-Pair: Joint Two-Cone New Shared Hub Discovery (breaks single-node monotonic barrier)
static bool run_pass3_pair_hubs(DAGState& st, std::chrono::steady_clock::time_point t0, double lim) {
    if (st.ops.size() < 8 || sw_elapsed_s(t0) >= lim) return false;
    bool any_gain = false;
    bool improved = true;
    int rounds = 0;
    while (improved && rounds++ < 3 && sw_elapsed_s(t0) < lim) {
        improved = false;
        int M = (int)st.ops.size();
        U64HT tgt_set; tgt_set.init((uint32_t)(st.targets.size() * 2 + 16));
        for (uint64_t tv : st.targets) tgt_set.put(tv, 1);

        std::vector<int> outdeg(M, 0);
        for (int i = 0; i < M; ++i) {
            int ia = st.pos_map.find(st.ops[i].a_val);
            int ib = st.pos_map.find(st.ops[i].b_val);
            if (ia >= 0) outdeg[ia]++;
            if (ib >= 0) outdeg[ib]++;
        }
        std::vector<std::pair<int, int>> big_nodes;
        for (int i = 0; i < M; ++i) {
            int csz = st.cone_size_at(i, outdeg, tgt_set);
            if (csz >= 3) big_nodes.push_back({csz, i});
        }
        if (big_nodes.size() < 2) break;
        std::sort(big_nodes.rbegin(), big_nodes.rend());
        if (big_nodes.size() > 26) big_nodes.resize(26);

        std::vector<std::pair<uint64_t, int>> avail;
        avail.reserve(st.seeds.size() + M);
        for (uint64_t s : st.seeds) avail.push_back({s, -1});
        for (int i = 0; i < M; ++i) avail.push_back({st.ops[i].val, i});

        U64HT r1_ht;
        std::vector<R1Item> r1_list;
        build_r1_table(st, avail, r1_ht, r1_list, 500000);

        auto gcd_u64 = [](uint64_t a, uint64_t b) -> uint64_t {
            while (b != 0ULL) { uint64_t t = a % b; a = b; b = t; }
            return a;
        };

        struct ExprStep { uint8_t op; uint64_t a, b, rv; };
        auto try_reach_from_h = [&](uint64_t T, uint64_t H, int max_rank, std::vector<ExprStep>& out_steps) -> bool {
            out_steps.clear();
            if (T == H) return true;
            // 1-op from H and avail[<max_rank]
            if (T > H && st.pos_map.find(T - H) != -1 && st.pos_map.find(T - H) < max_rank) {
                out_steps.push_back({0, H, T - H, T}); return true;
            }
            if (H > T && st.pos_map.find(H - T) != -1 && st.pos_map.find(H - T) < max_rank) {
                out_steps.push_back({1, H, H - T, T}); return true;
            }
            if (T + H <= st.vl && st.pos_map.find(T + H) != -1 && st.pos_map.find(T + H) < max_rank) {
                out_steps.push_back({1, T + H, H, T}); return true;
            }
            if (H > 1 && (T % H) == 0ULL) {
                int pq = st.pos_map.find(T / H);
                if (pq == -2 || (pq >= 0 && pq < max_rank)) { out_steps.push_back({2, H, T / H, T}); return true; }
            }
            if (T > 0 && (H % T) == 0ULL && H > T) {
                int pq = st.pos_map.find(H / T);
                if (pq == -2 || (pq >= 0 && pq < max_rank)) { out_steps.push_back({3, H, H / T, T}); return true; }
            }
            // 2-op: T = H * q +- r with q, r in avail[<max_rank]
            if (H > 1 && T > H) {
                uint64_t q0 = T / H;
                const uint64_t q_cands[2] = {q0, q0 + (uint64_t)1};
                for (int qi = 0; qi < 2; ++qi) {
                    uint64_t q = q_cands[qi];
                    if (q <= 1ULL || (__uint128_t)q * (__uint128_t)H > (__uint128_t)st.vl) continue;
                    int pq = st.pos_map.find(q);
                    if (pq != -2 && !(pq >= 0 && pq < max_rank)) continue;
                    uint64_t pr = q * H;
                    uint64_t rem = (T >= pr) ? (T - pr) : (pr - T);
                    if (rem == 0ULL || pr == H) continue;
                    int p_pr = st.pos_map.find(pr);
                    int p_rem = st.pos_map.find(rem);
                    if (p_rem == -2 || (p_rem >= 0 && p_rem < max_rank)) {
                        if (p_pr == -2 || (p_pr >= 0 && p_pr < max_rank)) {
                            out_steps.push_back({(uint8_t)(T >= pr ? 0 : 1), pr, rem, T});
                            return true;
                        }
                        if (p_pr == -1) {
                            out_steps.push_back({2, H, q, pr});
                            out_steps.push_back({(uint8_t)(T >= pr ? 0 : 1), pr, rem, T});
                            return true;
                        }
                    }
                }
            }
            return false;
        };

        std::vector<ExprStep> st_a, st_b;
        for (size_t p1 = 0; p1 < big_nodes.size() && !improved; ++p1) {
            for (size_t p2 = p1 + 1; p2 < big_nodes.size() && !improved; ++p2) {
                if (sw_elapsed_s(t0) >= lim) break;
                int ia = big_nodes[p1].second;
                int ib = big_nodes[p2].second;
                int lo_idx = (ia < ib) ? ia : ib;
                int hi_idx = (ia < ib) ? ib : ia;
                uint64_t Ta = st.ops[lo_idx].val;
                uint64_t Tb = st.ops[hi_idx].val;
                if (Ta == Tb) continue;

                uint64_t cand_h[7];
                int nh = 0;
                cand_h[nh++] = gcd_u64(Ta, Tb);
                cand_h[nh++] = gcd_u64(Ta + 1ULL, Tb);
                if (Ta > 1ULL) cand_h[nh++] = gcd_u64(Ta - 1ULL, Tb);
                cand_h[nh++] = gcd_u64(Ta, Tb + 1ULL);
                if (Tb > 1ULL) cand_h[nh++] = gcd_u64(Ta, Tb - 1ULL);
                cand_h[nh++] = (Tb > Ta) ? (Tb - Ta) : (Ta - Tb);
                cand_h[nh++] = (Ta > Tb ? Ta : Tb) >> 16;

                for (int hi_k = 0; hi_k < nh && !improved; ++hi_k) {
                    uint64_t H = cand_h[hi_k];
                    if (H <= 1ULL || H > st.vl || st.pos_map.find(H) != -1) continue;
                    int hr = r1_ht.find(H);
                    if (hr < 0 || r1_list[hr].rank >= lo_idx) continue;
                    if (!try_reach_from_h(Ta, H, lo_idx, st_a)) continue;
                    if (!try_reach_from_h(Tb, H, lo_idx, st_b)) continue;

                    const auto& h_def = r1_list[hr];
                    DAGState cand = st;
                    cand.ops[hi_idx] = DAGState::Entry{Tb, st_b.back().a, st_b.back().b, st_b.back().op};
                    if (st_b.size() == 2) {
                        cand.ops.insert(cand.ops.begin() + hi_idx, DAGState::Entry{st_b[0].rv, st_b[0].a, st_b[0].b, st_b[0].op});
                    }
                    cand.ops[lo_idx] = DAGState::Entry{Ta, st_a.back().a, st_a.back().b, st_a.back().op};
                    if (st_a.size() == 2) {
                        cand.ops.insert(cand.ops.begin() + lo_idx, DAGState::Entry{st_a[0].rv, st_a[0].a, st_a[0].b, st_a[0].op});
                    }
                    cand.ops.insert(cand.ops.begin() + lo_idx, DAGState::Entry{H, h_def.oa, h_def.ob, h_def.op});
                    if (cand.prune_and_topo() && cand.ops.size() < st.ops.size()) {
                        st = std::move(cand);
                        improved = true;
                        any_gain = true;
                    }
                }
            }
        }
    }
    return any_gain;
}

} // namespace

extern "C" {

int setwalk_optimize_dag(
    const uint64_t* seeds, int ns,
    const uint64_t* targets, int nt,
    uint64_t vl,
    const uint8_t* in_ops, const uint64_t* in_a, const uint64_t* in_b, const uint64_t* in_res, int n_ops,
    uint8_t* out_ops, uint64_t* out_a, uint64_t* out_b, uint64_t* out_res, int max_out,
    double time_budget_s, int enable_pass3, uint64_t rng_seed, int n_threads
) {
    DAGState st;
    st.vl = vl;
    st.seeds.assign(seeds, seeds + ns);
    st.targets.assign(targets, targets + nt);
    for (int i = 0; i < n_ops; ++i) {
        st.ops.push_back(DAGState::Entry{in_res[i], in_a[i], in_b[i], in_ops[i]});
    }
    if (!st.prune_and_topo()) return -1;

    std::vector<DAGState::Entry> best_ops = st.ops;
    const auto t0 = std::chrono::steady_clock::now();
    const double lim = std::max(0.05, time_budget_s);

    run_r1_r2_passes(st, t0, lim);
    if (st.ops.size() < best_ops.size()) best_ops = st.ops;

    if (enable_pass3 && sw_elapsed_s(t0) < lim) {
        if (run_pass3_mitm_dag(st, t0, lim)) {
            run_r1_r2_passes(st, t0, lim);
            if (st.ops.size() < best_ops.size()) best_ops = st.ops;
        }
        if (run_pass3_pair_hubs(st, t0, lim)) {
            run_r1_r2_passes(st, t0, lim);
            if (st.ops.size() < best_ops.size()) best_ops = st.ops;
        }
    }

    // Pass 4: Algebraic Reassociation / Distributivity Cascade across V + R1/R2
    // When x = a op1 b (outdeg==1) feeds w = x op2 c, try rewriting x' = a op2 c (or b op2 c)
    // and check if x' either ALREADY exists in V (-1 op immediately!) or unlocks R1/R2 reductions!
    bool alg_gain = true;
    int alg_rounds = 0;
    while (alg_gain && alg_rounds++ < 6 && sw_elapsed_s(t0) < lim) {
        alg_gain = false;
        int M = (int)st.ops.size();
        std::vector<int> outdeg(M, 0);
        for (int i = 0; i < M; ++i) {
            int ia = st.pos_map.find(st.ops[i].a_val);
            int ib = st.pos_map.find(st.ops[i].b_val);
            if (ia >= 0) outdeg[ia]++;
            if (ib >= 0) outdeg[ib]++;
        }
        U64HT tgt_set; tgt_set.init((uint32_t)(st.targets.size() * 2 + 16));
        for (uint64_t tv : st.targets) tgt_set.put(tv, 1);

        for (int wi = 1; wi < M && !alg_gain; ++wi) {
            if (sw_elapsed_s(t0) >= lim) break;
            const auto& W = st.ops[wi];
            int ia = st.pos_map.find(W.a_val);
            int ib = st.pos_map.find(W.b_val);
            // Try expanding either a_val (if step ia, outdeg==1, not target) or b_val
            for (int side = 0; side < 2 && !alg_gain; ++side) {
                int xi = (side == 0) ? ia : ib;
                uint64_t cv = (side == 0) ? W.b_val : W.a_val;
                if (xi < 0 || outdeg[xi] != 1 || tgt_set.find(st.ops[xi].val) != -1) continue;
                const auto& X = st.ops[xi];
                // Candidate algebraic rewrites producing W.val from (X.a_val, X.b_val, cv):
                struct Alt2 { uint64_t u; uint8_t op1; uint64_t l1, r1; uint8_t op2; uint64_t l2, r2; };
                std::vector<Alt2> alts;
                uint64_t a = X.a_val, b = X.b_val, c = cv;
                // (a + b) + c -> (a+c)+b, (b+c)+a
                if (X.op == 0 && W.op == 0) {
                    uint64_t u1 = apply_u64(0, a, c, vl); if (u1) alts.push_back({u1, 0, a, c, 0, u1, b});
                    uint64_t u2 = apply_u64(0, b, c, vl); if (u2) alts.push_back({u2, 0, b, c, 0, u2, a});
                }
                // (a + b) - c -> (a-c)+b, (b-c)+a
                if (X.op == 0 && W.op == 1 && side == 0) {
                    if (a > c) alts.push_back({a - c, 1, a, c, 0, a - c, b});
                    if (b > c) alts.push_back({b - c, 1, b, c, 0, b - c, a});
                }
                // c - (a + b) -> (c - a) - b, (c - b) - a
                if (X.op == 0 && W.op == 1 && side == 1) {
                    if (c > a && (c - a) > b) alts.push_back({c - a, 1, c, a, 1, c - a, b});
                    if (c > b && (c - b) > a) alts.push_back({c - b, 1, c, b, 1, c - b, a});
                }
                // (a - b) + c -> (a+c)-b, a-(b-c), (c-b)+a
                if (X.op == 1 && W.op == 0) {
                    uint64_t u1 = apply_u64(0, a, c, vl); if (u1 && u1 > b) alts.push_back({u1, 0, a, c, 1, u1, b});
                    if (b > c && a > b - c) alts.push_back({b - c, 1, b, c, 1, a, b - c});
                    if (c > b) alts.push_back({c - b, 1, c, b, 0, c - b, a});
                }
                // (a - b) - c -> (a - c) - b
                if (X.op == 1 && W.op == 1 && side == 0 && a > c) {
                    uint64_t u1 = a - c; if (u1 > b) alts.push_back({u1, 1, a, c, 1, u1, b});
                }
                // c - (a - b) -> (c + b) - a, (c - a) + b
                if (X.op == 1 && W.op == 1 && side == 1) {
                    uint64_t u1 = apply_u64(0, c, b, vl); if (u1 && u1 > a) alts.push_back({u1, 0, c, b, 1, u1, a});
                    if (c > a && apply_u64(0, c - a, b, vl) == W.val) alts.push_back({c - a, 1, c, a, 0, c - a, b});
                }
                // (a * b) * c -> (a*c)*b, (b*c)*a
                if (X.op == 2 && W.op == 2) {
                    uint64_t u1 = apply_u64(2, a, c, vl); if (u1) alts.push_back({u1, 2, a, c, 2, u1, b});
                    uint64_t u2 = apply_u64(2, b, c, vl); if (u2) alts.push_back({u2, 2, b, c, 2, u2, a});
                }
                // (a * b) / c -> (a/c)*b or (b/c)*a
                if (X.op == 2 && W.op == 3 && side == 0 && c > 0) {
                    if (a % c == 0) alts.push_back({a / c, 3, a, c, 2, a / c, b});
                    if (b % c == 0) alts.push_back({b / c, 3, b, c, 2, b / c, a});
                }
                // (a / b) * c -> (a * c) / b
                if (X.op == 3 && W.op == 2 && b > 1ULL) {
                    uint64_t u1 = apply_u64(2, a, c, vl);
                    if (u1 && (u1 % b) == 0ULL && (u1 / b) == W.val) alts.push_back({u1, 2, a, c, 3, u1, b});
                }
                // (a / b) / c -> a / (b * c)
                if (X.op == 3 && W.op == 3 && side == 0 && c > 1ULL) {
                    uint64_t u1 = apply_u64(2, b, c, vl);
                    if (u1 > 1ULL && (a % u1) == 0ULL && (a / u1) == W.val) alts.push_back({u1, 2, b, c, 3, a, u1});
                }
                // (a * b) +- a -> a * (b +- 1) when 1 exists
                if (X.op == 2 && (W.op == 0 || (W.op == 1 && side == 0)) && st.pos_map.find(1ULL) != -1) {
                    if (c == a) {
                        uint64_t u1 = (W.op == 0) ? apply_u64(0, b, 1ULL, vl) : (b > 2ULL ? b - 1ULL : 0ULL);
                        if (u1 > 1ULL && apply_u64(2, a, u1, vl) == W.val) {
                            alts.push_back({u1, W.op, b, 1ULL, 2, a, u1});
                        }
                    } else if (c == b) {
                        uint64_t u1 = (W.op == 0) ? apply_u64(0, a, 1ULL, vl) : (a > 2ULL ? a - 1ULL : 0ULL);
                        if (u1 > 1ULL && apply_u64(2, b, u1, vl) == W.val) {
                            alts.push_back({u1, W.op, a, 1ULL, 2, b, u1});
                        }
                    }
                }
                for (const auto& al : alts) {
                    int rc = st.pos_map.find(cv);
                    int rx1 = st.pos_map.find(al.l1);
                    int rx2 = st.pos_map.find(al.r1);
                    if (rc >= wi || rx1 >= wi || rx2 >= wi) continue;
                    int hu = st.pos_map.find(al.u);
                    if (hu != -1 && hu != wi && hu != xi) {
                        // Immediate -1 op because `u` already exists in DAG!
                        DAGState cand = st;
                        cand.ops[wi] = DAGState::Entry{W.val, al.l2, al.r2, al.op2};
                        if (cand.prune_and_topo() && cand.ops.size() < st.ops.size()) {
                            st = std::move(cand); alg_gain = true; break;
                        }
                    } else if (hu == -1) {
                        // Try substituting `al.u` in place of X and running R1/R2 cascade
                        DAGState cand = st;
                        cand.ops[xi] = DAGState::Entry{al.u, al.l1, al.r1, al.op1};
                        cand.ops[wi] = DAGState::Entry{W.val, al.l2, al.r2, al.op2};
                        if (cand.prune_and_topo()) {
                            // Check if `al.u` directly forms a 1-op pair with ANY node before `oi` to hit `cand.ops[oi].val`!
                            bool used_more = false;
                            auto exists_before = [&](uint64_t val_q, int before_oi) -> bool {
                                int32_t f = cand.pos_map.find(val_q);
                                return (f == -2) || (f >= 0 && f < before_oi);
                            };
                            for (int oi = xi + 1; oi < (int)cand.ops.size() && !used_more; ++oi) {
                                uint64_t ov = cand.ops[oi].val;
                                if (ov == al.u || ov == W.val) continue;
                                if (ov > al.u && exists_before(ov - al.u, oi)) used_more = true;
                                else if (ov + al.u <= vl && exists_before(ov + al.u, oi)) used_more = true;
                                else if (al.u > ov && exists_before(al.u - ov, oi)) used_more = true;
                                else if (al.u > 1 && ov % al.u == 0 && exists_before(ov / al.u, oi)) used_more = true;
                            }
                            if (used_more && run_r1_r2_passes(cand, t0, lim) && cand.ops.size() < st.ops.size()) {
                                st = std::move(cand); alg_gain = true; break;
                            }
                        }
                    }
                }
            }
            // Distributive sibling factoring: (k * ox) +- (k * oy) -> k * (ox +- oy)
            if (!alg_gain && (W.op == 0 || W.op == 1) && ia >= 0 && ib >= 0) {
                const auto& XA = st.ops[ia];
                const auto& XB = st.ops[ib];
                if (XA.op == 2 && XB.op == 2) {
                    const uint64_t pa_k[2] = {XA.a_val, XA.b_val};
                    const uint64_t pa_o[2] = {XA.b_val, XA.a_val};
                    const uint64_t pb_k[2] = {XB.a_val, XB.b_val};
                    const uint64_t pb_o[2] = {XB.b_val, XB.a_val};
                    for (int si = 0; si < 2 && !alg_gain; ++si) {
                        for (int sj = 0; sj < 2 && !alg_gain; ++sj) {
                            if (pa_k[si] != pb_k[sj]) continue;
                            uint64_t k_sh = pa_k[si];
                            uint64_t ox = pa_o[si], oy = pb_o[sj];
                            uint64_t kc = (W.op == 0) ? apply_u64(0, ox, oy, vl) : ((ox > oy) ? (ox - oy) : 0ULL);
                            if (kc == 0ULL || apply_u64(2, k_sh, kc, vl) != W.val) continue;
                            int rkc = st.pos_map.find(kc);
                            if ((rkc == -2) || (rkc >= 0 && rkc < wi)) {
                                DAGState cand = st;
                                cand.ops[wi] = DAGState::Entry{W.val, k_sh, kc, 2};
                                if (cand.prune_and_topo() && cand.ops.size() < st.ops.size()) {
                                    st = std::move(cand); alg_gain = true;
                                }
                            } else if (rkc == -1 && outdeg[ia] == 1 && outdeg[ib] == 1 &&
                                       tgt_set.find(XA.val) == -1 && tgt_set.find(XB.val) == -1) {
                                int ro1 = st.pos_map.find(ox), ro2 = st.pos_map.find(oy), rk_p = st.pos_map.find(k_sh);
                                int rep_i = (ia > ib) ? ia : ib;
                                if (ro1 < rep_i && ro2 < rep_i && rk_p < wi) {
                                    DAGState cand = st;
                                    cand.ops[rep_i] = DAGState::Entry{kc, ox, oy, W.op};
                                    cand.ops[wi] = DAGState::Entry{W.val, k_sh, kc, 2};
                                    if (cand.prune_and_topo() && cand.ops.size() < st.ops.size()) {
                                        st = std::move(cand); alg_gain = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Negative-trunk bypass audit: try deleting shared 2..3-consumer cones via independent 1-op rewires
        if (!alg_gain && sw_elapsed_s(t0) < lim) {
            for (int hi = 0; hi < M && !alg_gain; ++hi) {
                if (outdeg[hi] < 2 || outdeg[hi] > 3 || tgt_set.find(st.ops[hi].val) != -1) continue;
                int csz = st.cone_size_at(hi, outdeg, tgt_set);
                if (csz < outdeg[hi] || (outdeg[hi] == 3 && csz < 4)) continue;
                uint64_t hv = st.ops[hi].val;
                int cu[3] = {-1, -1, -1}, cn = 0;
                for (int ci = hi + 1; ci < M; ++ci) {
                    if (st.ops[ci].a_val == hv || st.ops[ci].b_val == hv) {
                        if (cn < 3) cu[cn] = ci;
                        cn++;
                    }
                }
                if (cn != outdeg[hi]) continue;
                // Mark hi's private cone + hi as excluded from bypass lookups
                std::vector<uint8_t> excl(M, 0);
                std::vector<int> q_ex = {hi};
                excl[hi] = 1;
                while (!q_ex.empty()) {
                    int u = q_ex.back(); q_ex.pop_back();
                    int pa_i = st.pos_map.find(st.ops[u].a_val);
                    int pb_i = st.pos_map.find(st.ops[u].b_val);
                    if (pa_i >= 0 && !excl[pa_i] && outdeg[pa_i] == 1 && tgt_set.find(st.ops[pa_i].val) == -1) {
                        excl[pa_i] = 1; q_ex.push_back(pa_i);
                    }
                    if (pb_i >= 0 && !excl[pb_i] && outdeg[pb_i] == 1 && tgt_set.find(st.ops[pb_i].val) == -1) {
                        excl[pb_i] = 1; q_ex.push_back(pb_i);
                    }
                }
                DAGState::Entry alt_e[3];
                bool ok2 = true;
                for (int ui = 0; ui < cn; ++ui) {
                    int ci = cu[ui];
                    uint64_t tv = st.ops[ci].val;
                    bool found_u = false;
                    auto is_ok_b = [&](uint64_t need, int max_idx) -> bool {
                        if (need == 0 || need == hv || need == tv) return false;
                        int p = st.pos_map.find(need);
                        return (p == -2) || (p >= 0 && p < max_idx && !excl[p]);
                    };
                    for (int ai = -((int)st.seeds.size()); ai < ci && !found_u; ++ai) {
                        if (ai >= 0 && excl[ai]) continue;
                        uint64_t av = (ai < 0) ? st.seeds[(size_t)(-1 - ai)] : st.ops[ai].val;
                        if (av == 0 || av == hv || av == tv) continue;
                        if (tv > av && is_ok_b(tv - av, ci)) {
                            alt_e[ui] = {tv, av, tv - av, 0}; found_u = true;
                        } else if (av > tv && is_ok_b(av - tv, ci)) {
                            alt_e[ui] = {tv, av, av - tv, 1}; found_u = true;
                        } else if (tv + av <= vl && is_ok_b(tv + av, ci)) {
                            alt_e[ui] = {tv, tv + av, av, 1}; found_u = true;
                        } else if (av > 1 && (tv % av) == 0 && is_ok_b(tv / av, ci)) {
                            alt_e[ui] = {tv, av, tv / av, 2}; found_u = true;
                        } else if (tv <= vl / av && av > 1 && is_ok_b(tv * av, ci)) {
                            alt_e[ui] = {tv, tv * av, av, 3}; found_u = true;
                        } else if (av > tv && tv > 0ULL && (av % tv) == 0ULL && is_ok_b(av / tv, ci)) {
                            alt_e[ui] = {tv, av, av / tv, 3}; found_u = true;
                        }
                    }
                    if (!found_u) { ok2 = false; break; }
                }
                if (ok2) {
                    DAGState cand = st;
                    for (int ui = 0; ui < cn; ++ui) cand.ops[cu[ui]] = alt_e[ui];
                    if (cand.prune_and_topo() && cand.ops.size() < st.ops.size()) {
                        st = std::move(cand); alg_gain = true;
                    }
                }
            }
        }
        if (st.ops.size() < best_ops.size()) best_ops = st.ops;
    }

    // Pass 5: OpenMP Parallel Multi-Start SA TriWalk (locality-biased R1 injection + neutral/+1 annealing)
    auto total_span = [&](const DAGState& d) -> int64_t {
        int64_t sp = 0;
        for (int i = 0; i < (int)d.ops.size(); ++i) {
            int ia = d.pos_map.find(d.ops[i].a_val);
            int ib = d.pos_map.find(d.ops[i].b_val);
            if (ia >= 0) sp += (i - ia);
            if (ib >= 0 && ib != ia) sp += (i - ib);
        }
        return sp;
    };

    const int use_t = (n_threads > 1 && best_ops.size() >= 14) ? std::min(n_threads, 16) : 1;
    const DAGState base_st = st;
    std::atomic<size_t> g_best_sz{best_ops.size()};
    std::atomic<int64_t> g_best_span{total_span(base_st)};
    if (best_ops.size() >= 12 && sw_elapsed_s(t0) < lim) {
        #ifdef _OPENMP
        #pragma omp parallel num_threads(use_t)
        #endif
        {
            #ifdef _OPENMP
            int tid = omp_get_thread_num();
            #else
            int tid = 0;
            #endif
            XorShift64 rng(rng_seed + (uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL);
            DAGState sa_cur = base_st;
            int64_t cur_span = total_span(sa_cur);
            int loc_win = (tid % 3 == 0) ? 42 : ((tid % 3 == 1) ? 68 : 28);
            double loc_prob = (tid % 2 == 0) ? 0.70 : 0.55;
            double acc_temp = (tid % 2 == 0) ? 0.14 : 0.22;
            int p3_period = (tid % 3 == 2) ? 7 : 12;

            int tri_tries = 0;
            int since_pass3 = tid * 3;
            while (sw_elapsed_s(t0) < lim && tri_tries++ < 360) {
                DAGState cur = sa_cur;
                int M = (int)cur.ops.size();
                if (M < 8) break;
                int idx = 1 + rng.rand_int(M - 1);
                int lo_w = (rng.rand_f() < loc_prob && idx > loc_win) ? (idx - loc_win) : 0;
                int span_w = std::max(1, idx - lo_w);
                int ia = lo_w + rng.rand_int(span_w);
                int ib = (rng.rand_f() < 0.35 && idx > 16) ? rng.rand_int(idx) : (lo_w + rng.rand_int(span_w));
                uint64_t a = cur.ops[ia].val, b = cur.ops[ib].val;
                uint8_t rop = (uint8_t)rng.rand_int(4);
                uint64_t nv = apply_u64(rop, a, b, vl);
                if (nv == 0 || cur.pos_map.find(nv) != -1) continue;
                cur.ops.insert(cur.ops.begin() + idx, DAGState::Entry{nv, a, b, rop});
                cur.rebuild_map();

                bool changed = run_r1_r2_passes(cur, t0, lim);
                if (!changed && enable_pass3 && since_pass3++ >= p3_period && sw_elapsed_s(t0) < lim * 0.85) {
                    since_pass3 = 0;
                    if (run_pass3_mitm_dag(cur, t0, lim)) {
                        run_r1_r2_passes(cur, t0, lim);
                        changed = true;
                    }
                }
                size_t cur_gb = g_best_sz.load(std::memory_order_relaxed);
                int64_t nsp_cur = total_span(cur);
                int64_t cur_gsp = g_best_span.load(std::memory_order_relaxed);
                if (cur.ops.size() < cur_gb || (cur.ops.size() == cur_gb && nsp_cur < cur_gsp)) {
                    #ifdef _OPENMP
                    #pragma omp critical
                    #endif
                    {
                        if (cur.ops.size() < best_ops.size() ||
                            (cur.ops.size() == best_ops.size() && nsp_cur < g_best_span.load(std::memory_order_relaxed))) {
                            best_ops = cur.ops;
                            g_best_sz.store(best_ops.size(), std::memory_order_relaxed);
                            g_best_span.store(nsp_cur, std::memory_order_relaxed);
                        }
                    }
                    sa_cur = std::move(cur);
                    cur_span = nsp_cur;
                    continue;
                }
                if (cur.ops.size() <= sa_cur.ops.size()) {
                    if (cur.ops.size() < sa_cur.ops.size() || nsp_cur < cur_span) {
                        sa_cur = std::move(cur);
                        cur_span = nsp_cur;
                    }
                } else if (cur.ops.size() <= cur_gb + 1) {
                    double frac = sw_elapsed_s(t0) / lim;
                    if (rng.rand_f() < acc_temp * (1.0 - frac)) {
                        sa_cur = std::move(cur);
                        cur_span = total_span(sa_cur);
                    }
                }
            }
        }
    }

    int out_n = std::min((int)best_ops.size(), max_out);
    for (int i = 0; i < out_n; ++i) {
        out_ops[i] = best_ops[i].op;
        out_a[i] = best_ops[i].a_val;
        out_b[i] = best_ops[i].b_val;
        out_res[i] = best_ops[i].val;
    }
    return out_n;
}

} // extern "C"
'''

_SW_LIB_CACHE: Optional[ctypes.CDLL] = None
_SW_LIB_FAILED: bool = False
_SW_OP2I = {"+": 0, "-": 1, "*": 2, "/": 3}
_SW_I2OP = ("+", "-", "*", "/")


def get_setwalk_clib() -> Optional[ctypes.CDLL]:
    """Lazily compile and load the C++17 SetWalk shared library."""
    global _SW_LIB_CACHE, _SW_LIB_FAILED
    if _SW_LIB_CACHE is not None:
        return _SW_LIB_CACHE
    if _SW_LIB_FAILED:
        return None
    gxx = shutil.which("g++")
    if gxx is None:
        _SW_LIB_FAILED = True
        diag_warn("setwalk_build", "g++ compiler not found in PATH", fatal_in_strict=True)
        return None

    try:
        tag = f"sw1_{zlib.crc32(_SETWALK_CPP_SOURCE.encode('utf-8')):08x}"
        ext = ".dll" if os.name == "nt" else ".so"
        tdir = tempfile.gettempdir()
        so_path = os.path.join(tdir, f"santa2026_setwalk_{tag}{ext}")
        if not os.path.exists(so_path):
            pid = os.getpid()
            cpp_path = os.path.join(tdir, f"santa2026_setwalk_{tag}_{pid}.cpp")
            tmp_so = os.path.join(tdir, f"santa2026_setwalk_{tag}_{pid}{ext}")
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(_SETWALK_CPP_SOURCE)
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
                raise RuntimeError(f"g++ setwalk failed (rc={r_gxx.returncode}): {(r_gxx.stderr or '').strip()[:500]}")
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
        lib.setwalk_optimize_dag.argtypes = [
            u64_p, ctypes.c_int, u64_p, ctypes.c_int, ctypes.c_uint64,
            u8_p, u64_p, u64_p, u64_p, ctypes.c_int,
            u8_p, u64_p, u64_p, u64_p, ctypes.c_int,
            ctypes.c_double, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ]
        lib.setwalk_optimize_dag.restype = ctypes.c_int
        _SW_LIB_CACHE = lib
        return lib
    except Exception as exc:
        _SW_LIB_FAILED = True
        diag_warn("setwalk_build", "Failed to compile/load C++17 SetWalk library", exc, fatal_in_strict=True)
        return None


def setwalk_optimize_defs(
    puzzle: Puzzle,
    defs: dict[int, tuple[str, int, int]],
    *,
    time_budget: float = 0.8,
    enable_pass3: bool = True,
    seed: int = 101,
    n_threads: int = 1,
    allow_equal_span: bool = False,
) -> dict[int, tuple[str, int, int]]:
    """
    Run C++17 SetWalk full-DAG R1/R2/R3/Triwalk optimization on an acyclic DAG `defs`.
    Returns updated valid `{val: (op, a, b)}` strictly `<= len(defs)` (guaranteed topological).
    """
    if not defs or puzzle.value_limit < 20:
        return defs
    lib = get_setwalk_clib()
    if lib is None:
        return defs

    seeds_set = set(puzzle.seeds)
    # Build clean topological order of `defs`
    topo: list[tuple[int, str, int, int]] = []
    ready = set(seeds_set)
    rem = dict(defs)
    while rem:
        progressed = False
        for v in list(rem.keys()):
            op, a, b = rem[v]
            if a in ready and b in ready:
                topo.append((v, op, a, b))
                ready.add(v)
                del rem[v]
                progressed = True
        if not progressed:
            return defs

    if not topo:
        return defs
    n = len(topo)
    s_arr = (ctypes.c_uint64 * len(puzzle.seeds))(*puzzle.seeds)
    t_arr = (ctypes.c_uint64 * len(puzzle.targets))(*puzzle.targets)
    in_op = (ctypes.c_uint8 * n)(*[_SW_OP2I[it[1]] for it in topo])
    in_a = (ctypes.c_uint64 * n)(*[it[2] for it in topo])
    in_b = (ctypes.c_uint64 * n)(*[it[3] for it in topo])
    in_r = (ctypes.c_uint64 * n)(*[it[0] for it in topo])
    mo = n + 64
    o_op = (ctypes.c_uint8 * mo)()
    o_a = (ctypes.c_uint64 * mo)()
    o_b = (ctypes.c_uint64 * mo)()
    o_r = (ctypes.c_uint64 * mo)()

    m = lib.setwalk_optimize_dag(
        s_arr, len(puzzle.seeds), t_arr, len(puzzle.targets), ctypes.c_uint64(puzzle.value_limit),
        in_op, in_a, in_b, in_r, n,
        o_op, o_a, o_b, o_r, mo,
        ctypes.c_double(time_budget), 1 if enable_pass3 else 0, ctypes.c_uint64(seed),
        ctypes.c_int(max(1, int(n_threads))),
    )
    if m <= 0 or m > n:
        return defs

    new_defs: dict[int, tuple[str, int, int]] = {}
    check_ready = set(seeds_set)
    for i in range(m):
        op = _SW_I2OP[o_op[i]]
        a, b, r = int(o_a[i]), int(o_b[i]), int(o_r[i])
        if a not in check_ready or b not in check_ready or apply_op(op, a, b, puzzle.value_limit) != r:
            return defs
        new_defs[r] = (op, a, b)
        check_ready.add(r)
    if not all(t in check_ready for t in puzzle.targets):
        return defs
    if len(new_defs) < len(defs):
        return new_defs
    if allow_equal_span and len(new_defs) == len(defs) and new_defs != defs:
        return new_defs
    return defs


def setwalk_optimize_program(
    puzzle: Puzzle,
    program: list[Instruction],
    *,
    time_budget: float = 0.8,
    enable_pass3: bool = True,
    compile_trials: int = 96,
    seed: int = 101,
    n_threads: int = 1,
) -> list[Instruction]:
    """
    Extract value DAG from `program`, optimize via C++17 SetWalk (R1/R2/R3/Triwalk),
    compile back to 48 registers cleanly, and return strictly valid & non-regressing program.
    """
    if len(program) <= 3:
        return program
    defs = extract_program_defs(puzzle, program)
    if not defs or any(t not in defs and t not in puzzle.seed_set for t in puzzle.targets):
        return program

    has_spills = len(program) > len(defs)
    sw_bud = max(0.20, float(time_budget) * 0.72) if has_spills or len(defs) >= 80 else float(time_budget)
    new_defs = setwalk_optimize_defs(
        puzzle, defs, time_budget=sw_bud, enable_pass3=enable_pass3,
        seed=seed, n_threads=n_threads, allow_equal_span=has_spills,
    )
    if len(new_defs) > len(defs) or (len(new_defs) == len(defs) and (not has_spills or new_defs == defs)):
        return program

    comp_bud = min(2.4, max(0.45, float(time_budget) - sw_bud if float(time_budget) > sw_bud + 0.35 else float(time_budget) * 0.55))
    c_prog = remove_dead_ops(puzzle, compile_dag(puzzle, new_defs, n_trials=compile_trials, max_time_s=comp_bud, n_threads=n_threads))
    if len(c_prog) >= len(program) and len(new_defs) < len(defs):
        try:
            from src.sa_engine import slack_anneal_program
            sa_sw = remove_dead_ops(puzzle, slack_anneal_program(puzzle, c_prog, time_budget=0.25, n_threads=max(1, int(n_threads))))
            if verify_program(puzzle, sa_sw).valid and len(sa_sw) < len(c_prog):
                c_prog = sa_sw
        except Exception:
            pass
    if verify_program(puzzle, c_prog).valid and len(c_prog) < len(program):
        return c_prog
    return program
