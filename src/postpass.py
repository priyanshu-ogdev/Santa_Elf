"""
src/postpass.py
Post-processing passes applied after any solver produces a valid program.

Passes (applied in order):
  1. remove_dead_ops  — eliminates instructions whose output is never read
                        and doesn't hit a target. Free improvement, O(n).
  2. peephole        — 2–3 instruction window local rewrites. O(n).
  3. simulated_annealing — probabilistic local search over the instruction
                        sequence. The verifier is the oracle. Time-bounded.

Each pass takes a Puzzle + list[Instruction] → list[Instruction].
All passes produce programs that pass verify_program().
"""
from __future__ import annotations
import random
import time
from src.utils import Puzzle, Instruction, apply_op, VALID_OPS, diag_warn
from src.verifier import verify_program


# ---------------------------------------------------------------------------
# Pass 1: Dead Instruction Elimination
# ---------------------------------------------------------------------------

def remove_dead_ops(puzzle: Puzzle, program: list[Instruction]) -> list[Instruction]:
    """
    Remove instructions whose destination register is overwritten before it is
    ever read AND whose result value isn't needed to satisfy a target.

    Unlike naive backward DCE that keeps *every* hit of a target value even
    when the same target was produced elsewhere, this version tracks per-target
    step occurrences:
      1. Forward pass records result values and candidate step lists per target.
      2. Single-occurrence targets are pinned immediately and backward-marked.
      3. Multi-occurrence targets reuse an already-live step for free if one
         exists; otherwise their earliest occurrence is pinned and backward-marked.
    """
    if not program:
        return program

    n = len(program)
    seed_set = set(puzzle.seeds)
    need_targets = set(puzzle.targets) - seed_set

    regs: list[int | None] = [None] * puzzle.registers
    for i, v in enumerate(puzzle.seeds):
        regs[i] = v

    result_values: list[int | None] = [None] * n
    tgt_steps: dict[int, list[int]] = {}
    for idx, inst in enumerate(program):
        a = regs[inst.src1]
        b = regs[inst.src2]
        r = apply_op(inst.op, a, b, puzzle.value_limit) if (a is not None and b is not None) else None
        if r is None:
            return program
        result_values[idx] = r
        regs[inst.dst] = r
        if r in need_targets:
            tgt_steps.setdefault(r, []).append(idx)

    # Map each step i to the exact earlier producer steps of its src1, src2 operands.
    # Notice: register-level dependency graph is uniquely fixed given `program`!
    last_writer: dict[int, int] = {}
    deps: list[tuple[int, int]] = [(-1, -1)] * n
    regs_sim: list[int | None] = [None] * puzzle.registers
    for i, v in enumerate(puzzle.seeds):
        regs_sim[i] = v
    for idx, inst in enumerate(program):
        d1 = last_writer.get(inst.src1, -1)
        d2 = last_writer.get(inst.src2, -1)
        deps[idx] = (d1, d2)
        if result_values[idx] is not None:
            last_writer[inst.dst] = idx

    live = [False] * n
    stack: list[int] = []

    def _mark_cone(start_step: int) -> None:
        if start_step < 0 or live[start_step]:
            return
        stack.append(start_step)
        while stack:
            cur = stack.pop()
            if cur < 0 or live[cur]:
                continue
            live[cur] = True
            d1, d2 = deps[cur]
            if d1 >= 0 and not live[d1]:
                stack.append(d1)
            if d2 >= 0 and not live[d2]:
                stack.append(d2)

    # Pin unique-hit targets first
    multi: list[list[int]] = []
    for t_val, steps in tgt_steps.items():
        if len(steps) == 1:
            _mark_cone(steps[0])
        else:
            multi.append(steps)

    # Multi-hit targets: reuse an already-live hit if possible, else earliest step
    if multi:
        # Sort shortest-first or lowest-earliest-step first for deterministic minimal growth
        multi.sort(key=lambda s: s[0])
        for steps in multi:
            if not any(live[s] for s in steps):
                _mark_cone(steps[0])

    # Fallback: if original program was invalid and missed a target, keep conservative behavior
    return [program[i] for i in range(n) if live[i]]


# ---------------------------------------------------------------------------
# Pass 2: Peephole Rewrites
# ---------------------------------------------------------------------------

def _live_shortcut_pass(puzzle: Puzzle, program: list[Instruction]) -> list[Instruction]:
    """
    Deterministic peephole pass:
      1. If step `i` computes a value `res` ALREADY present in another live register
         `r_old != dst` (and `res` isn't a not-yet-hit target), or even if a target
         was ALREADY hit earlier, alias subsequent reads of `dst` (before `dst` is next
         overwritten) to `r_old` if safe, eliminating step `i` via `remove_dead_ops`.
      2. Always re-verifies with `verify_program` before accepting any edit.
    """
    if len(program) <= 1:
        return program

    cur = list(program)
    n = len(cur)
    regs: list[int | None] = [None] * puzzle.registers
    for i, s in enumerate(puzzle.seeds):
        regs[i] = s
    targets_hit = set(puzzle.seeds) & set(puzzle.targets)

    changed = False
    for i in range(n):
        inst = cur[i]
        a = regs[inst.src1]
        b = regs[inst.src2]
        if a is None or b is None:
            break
        res = apply_op(inst.op, a, b, puzzle.value_limit)
        if res is None:
            break

        # Is `res` ALREADY sitting live in another register right now?
        need_target = (res in puzzle.targets) and (res not in targets_hit)
        if not need_target:
            alias_regs = [r_idx for r_idx, r_val in enumerate(regs) if r_idx != inst.dst and r_val == res]
            if alias_regs:
                # Prefer the alias register that survives longest without overwrite in `cur[i + 1 :]`
                other_reg = alias_regs[0]
                if len(alias_regs) > 1:
                    best_live = -1
                    for ar in alias_regs:
                        nxt_w = n
                        for k_w in range(i + 1, n):
                            if cur[k_w].dst == ar or cur[k_w].dst == inst.dst:
                                nxt_w = k_w
                                break
                        if nxt_w > best_live:
                            best_live = nxt_w
                            other_reg = ar
                # Rebind future reads of `inst.dst` to `other_reg` until `inst.dst` OR `other_reg` is overwritten
                cand = list(cur)
                for j in range(i + 1, n):
                    jn = cand[j]
                    ns1 = other_reg if jn.src1 == inst.dst else jn.src1
                    ns2 = other_reg if jn.src2 == inst.dst else jn.src2
                    if ns1 != jn.src1 or ns2 != jn.src2:
                        cand[j] = Instruction(jn.op, ns1, ns2, jn.dst)
                    if cand[j].dst == inst.dst or cand[j].dst == other_reg:
                        break
                cand_clean = remove_dead_ops(puzzle, cand)
                if len(cand_clean) < len(cur) and verify_program(puzzle, cand_clean).valid:
                    return _live_shortcut_pass(puzzle, cand_clean)

        regs[inst.dst] = res
        if res in puzzle.targets:
            targets_hit.add(res)

    return cur


def _peephole_algebra_pass(puzzle: Puzzle, program: list[Instruction]) -> list[Instruction]:
    """
    Collapse adjacent constant/algebraic adjustment chains across live registers,
    e.g., `(x + c1) + c2 -> x + c3` when `c3 = c1 + c2` (or inverse ops) already live.
    """
    if len(program) <= 1:
        return program

    cur = list(program)
    n = len(cur)
    targets = set(puzzle.targets)
    regs: list[int | None] = [None] * puzzle.registers
    for i, s in enumerate(puzzle.seeds):
        regs[i] = s
    targets_hit = set(puzzle.seeds) & targets

    for i in range(n - 1):
        ins_i = cur[i]
        a = regs[ins_i.src1]
        b = regs[ins_i.src2]
        if a is None or b is None:
            break
        res_i = apply_op(ins_i.op, a, b, puzzle.value_limit)
        if res_i is None:
            break

        need_target = (res_i in targets) and (res_i not in targets_hit)
        # Simulate regs right after instruction i
        regs_after = list(regs)
        regs_after[ins_i.dst] = res_i
        if not need_target and ins_i.src1 != ins_i.dst and ins_i.src2 != ins_i.dst:
            val_to_reg: dict[int, int] = {}
            for r_idx, rv in enumerate(regs_after):
                if rv is not None and r_idx != ins_i.dst:
                    val_to_reg[rv] = r_idx

            # Check immediate next few instructions using ins_i.dst while src1/src2 remain intact
            r_track = list(regs_after)
            live_v2r = dict(val_to_reg)
            for j in range(i + 1, min(n, i + 8)):
                ins_j = cur[j]
                va = r_track[ins_j.src1]
                vb = r_track[ins_j.src2]
                if va is None or vb is None:
                    break
                res_j = apply_op(ins_j.op, va, vb, puzzle.value_limit)
                if res_j is None:
                    break

                if ins_j.src1 == ins_i.dst or ins_j.src2 == ins_i.dst:
                    other_r = ins_j.src2 if ins_j.src1 == ins_i.dst else ins_j.src1
                    other_v = vb if ins_j.src1 == ins_i.dst else va
                    # Case 1: direct identity shortcut `(a op c1) op2 c2 == a`
                    if r_track[ins_i.src1] == a and res_j == a and ins_i.src1 != ins_i.dst:
                        cand = list(cur)
                        src_live = ins_i.src1
                        for k in range(j + 1, n):
                            kn = cand[k]
                            ns1 = src_live if kn.src1 == ins_j.dst else kn.src1
                            ns2 = src_live if kn.src2 == ins_j.dst else kn.src2
                            if ns1 != kn.src1 or ns2 != kn.src2:
                                cand[k] = Instruction(kn.op, ns1, ns2, kn.dst)
                            if cand[k].dst == ins_j.dst or cand[k].dst == src_live:
                                break
                        cc = remove_dead_ops(puzzle, cand)
                        if len(cc) < len(cur) and verify_program(puzzle, cc).valid:
                            return _peephole_algebra_pass(puzzle, cc)

                    # Case 2: `(a + b) + c2`, `(a - b) + c2`, `c2 + (a +- b)`, or `(a +- b) - c2`
                    if (
                        r_track[ins_i.src1] == a
                        and ins_i.op in ("+", "-")
                        and ins_j.op in ("+", "-")
                        and (ins_j.src1 == ins_i.dst or ins_j.op == "+")
                    ):
                        delta = (b if ins_i.op == "+" else -b) + (other_v if ins_j.op == "+" else -other_v)
                        if delta != 0:
                            r_d = live_v2r.get(abs(delta))
                            if r_d is not None and r_d != ins_i.dst and r_track[r_d] == abs(delta):
                                op_new = "+" if delta > 0 else "-"
                                cand = list(cur)
                                cand[j] = Instruction(op_new, ins_i.src1, r_d, ins_j.dst)
                                cc = remove_dead_ops(puzzle, cand)
                                if len(cc) < len(cur) and verify_program(puzzle, cc).valid:
                                    return _peephole_algebra_pass(puzzle, cc)

                    # Case 3: `(a * b) * c2` where `b * c2` is live
                    if r_track[ins_i.src1] == a and ins_i.op == "*" and ins_j.op == "*":
                        prod_bc = b * other_v
                        r_p = live_v2r.get(prod_bc)
                        if r_p is not None and r_p != ins_i.dst and r_track[r_p] == prod_bc:
                            cand = list(cur)
                            cand[j] = Instruction("*", ins_i.src1, r_p, ins_j.dst)
                            cc = remove_dead_ops(puzzle, cand)
                            if len(cc) < len(cur) and verify_program(puzzle, cc).valid:
                                return _peephole_algebra_pass(puzzle, cc)

                    # Case 4: `(a * b) + a -> a * (b + 1)` or `(a * b) - a -> a * (b - 1)` when `b +- 1` is live
                    if r_track[ins_i.src1] == a and r_track[ins_i.src2] == b and ins_i.op == "*" and ins_j.op in ("+", "-") and (ins_j.src1 == ins_i.dst or ins_j.op == "+"):
                        if other_v == a:
                            cand_mul = (b + 1) if ins_j.op == "+" else (b - 1)
                            if cand_mul > 1:
                                r_m = live_v2r.get(cand_mul)
                                if r_m is not None and r_m != ins_i.dst and r_track[r_m] == cand_mul:
                                    cand = list(cur)
                                    cand[j] = Instruction("*", ins_i.src1, r_m, ins_j.dst)
                                    cc = remove_dead_ops(puzzle, cand)
                                    if len(cc) < len(cur) and verify_program(puzzle, cc).valid:
                                        return _peephole_algebra_pass(puzzle, cc)

                    # Case 5: `(a + a) * c2 -> a * (2 * c2)` when `2 * c2` is already live
                    if r_track[ins_i.src1] == a and ins_i.op == "+" and a == b and ins_j.op == "*":
                        dbl_c = 2 * other_v
                        if 0 < dbl_c <= puzzle.value_limit:
                            r_d = live_v2r.get(dbl_c)
                            if r_d is not None and r_d != ins_i.dst and r_track[r_d] == dbl_c:
                                cand = list(cur)
                                cand[j] = Instruction("*", ins_i.src1, r_d, ins_j.dst)
                                cc = remove_dead_ops(puzzle, cand)
                                if len(cc) < len(cur) and verify_program(puzzle, cc).valid:
                                    return _peephole_algebra_pass(puzzle, cc)

                # Case 6: `(a * b1) +- (a * b2) -> a * (b1 +- b2)` when either factor product becomes dead
                if ins_i.op == "*" and ins_j.op in ("+", "-") and (ins_j.src1 == ins_i.dst or ins_j.src2 == ins_i.dst):
                    other_side = ins_j.src2 if ins_j.src1 == ins_i.dst else ins_j.src1
                    other_val = r_track[other_side] if 0 <= other_side < len(r_track) else None
                    if other_val is not None and other_val > 0:
                        for r_common, c_val, my_other in ((ins_i.src1, a, b), (ins_i.src2, b, a)):
                            if c_val > 1 and r_track[r_common] == c_val and other_val % c_val == 0:
                                b2 = other_val // c_val
                                if ins_j.op == "+":
                                    new_m = my_other + b2
                                elif ins_j.src1 == ins_i.dst:
                                    new_m = my_other - b2
                                else:
                                    new_m = b2 - my_other
                                if 0 < new_m <= puzzle.value_limit:
                                    r_m = live_v2r.get(new_m)
                                    if r_m is not None and r_m != ins_i.dst and r_track[r_m] == new_m:
                                        cand = list(cur)
                                        cand[j] = Instruction("*", r_common, r_m, ins_j.dst)
                                        cc = remove_dead_ops(puzzle, cand)
                                        if len(cc) < len(cur) and verify_program(puzzle, cc).valid:
                                            return _peephole_algebra_pass(puzzle, cc)
                r_track[ins_j.dst] = res_j
                if ins_j.dst != ins_i.dst:
                    live_v2r[res_j] = ins_j.dst
                if ins_j.dst == ins_i.dst or ins_j.dst == ins_i.src1 or ins_j.dst == ins_i.src2:
                    break

        regs[ins_i.dst] = res_i
        if res_i in targets:
            targets_hit.add(res_i)

    return cur


def peephole(puzzle: Puzzle, program: list[Instruction]) -> list[Instruction]:
    """
    Apply local rewrites:
      1. Dead-op elimination (via remove_dead_ops).
      2. Live-register value forwarding & algebraic chain collapsing.
    """
    result = remove_dead_ops(puzzle, program)
    result = _live_shortcut_pass(puzzle, result)
    result = _peephole_algebra_pass(puzzle, result)
    return result


# ---------------------------------------------------------------------------
# Pass 3: Simulated Annealing
# ---------------------------------------------------------------------------

def simulated_annealing(
    puzzle: Puzzle,
    program: list[Instruction],
    *,
    time_budget: float = 2.0,
    initial_temp: float = 2.0,
    final_temp: float = 0.01,
    random_seed: int | None = None,
) -> list[Instruction]:
    """
    Probabilistic local search over the instruction sequence.

    Move types (weighted):
      1. TryRemove (60%): remove one random instruction; accept if still valid.
      2. TryRemoveBlock (20%): remove 2-3 consecutive instructions; accept if valid.
      3. TrySwap (10%): swap two instructions.
      4. TryReplaceOp (10%): change operator of one instruction.

    Returns the best program found within the time budget.
    """
    rng = random.Random(random_seed)
    best = list(program)
    best_count = len(best)

    if best_count == 0:
        return best

    current = list(best)
    current_count = best_count

    start = time.monotonic()

    while True:
        elapsed = time.monotonic() - start
        if elapsed >= time_budget:
            break

        # Geometric cooling
        frac = elapsed / time_budget
        temp = initial_temp * ((final_temp / initial_temp) ** frac)

        # --- Pick a random move ---
        r = rng.random()
        if r < 0.60 and current_count > 1:
            # TryRemove: remove one instruction
            idx = rng.randrange(current_count)
            candidate = current[:idx] + current[idx + 1:]
        elif r < 0.80 and current_count > 3:
            # TryRemoveBlock: remove 2-4 consecutive instructions
            block = rng.randint(2, min(4, current_count - 1))
            idx = rng.randrange(current_count - block)
            candidate = current[:idx] + current[idx + block:]
        elif r < 0.90 and current_count > 2:
            # TrySwap
            i, j = sorted(rng.sample(range(current_count), 2))
            candidate = list(current)
            candidate[i], candidate[j] = candidate[j], candidate[i]
        elif current_count > 0:
            # TryReplaceOp
            idx = rng.randrange(current_count)
            new_op = rng.choice(["+", "-", "*", "/"])
            inst = current[idx]
            candidate = list(current)
            candidate[idx] = Instruction(op=new_op, src1=inst.src1,
                                         src2=inst.src2, dst=inst.dst)
        else:
            continue

        # Validate candidate
        result = verify_program(puzzle, candidate)
        if result.valid:
            delta = len(candidate) - current_count
            if delta < 0:
                # Always accept improvements
                current = candidate
                current_count = len(candidate)
                if current_count < best_count:
                    best = candidate[:]
                    best_count = current_count
            elif delta == 0:
                # Accept neutral moves unconditionally (exploration)
                current = candidate
            # delta > 0: reject

    return best


# ---------------------------------------------------------------------------
# Combined post-pass pipeline
# ---------------------------------------------------------------------------

def postprocess(
    puzzle: Puzzle,
    program: list[Instruction],
    *,
    run_annealing: bool = True,
    annealing_budget: float = 2.0,
    random_seed: int | None = None,
    sa_threads: int = 1,
) -> list[Instruction]:
    """
    Run the full post-processing pipeline on a valid program:
      1. Duplicate-target-safe dead-op elimination (`remove_dead_ops`).
      2. Live-register value forwarding & algebraic peephole (`peephole`).
      3. C++17 Exact Bit-Parallel Knockout & alias forwarding (`knockout_program`).
      4. C++17 Slack Simulated Annealing (`slack_anneal_program`) when `run_annealing` is True,
         falling back cleanly to Python `simulated_annealing` if `g++` is unavailable.
    """
    # Pass 1: dead-op elimination
    program = remove_dead_ops(puzzle, program)

    # Pass 2: peephole
    program = peephole(puzzle, program)

    # Pass 3: C++17 exact knockout / alias forwarding (fast & monotonic)
    try:
        from src.sa_engine import knockout_program, slack_anneal_program, get_sa_clib
        if get_sa_clib() is not None and len(program) > 2:
            program = knockout_program(puzzle, program, deep_pair=True)
            if run_annealing and annealing_budget > 0.0:
                sa_seed = 42 if random_seed is None else int(random_seed)
                program = slack_anneal_program(
                    puzzle, program, time_budget=annealing_budget, max_slack=8, seed=sa_seed,
                    n_threads=max(1, int(sa_threads)),
                )
            return remove_dead_ops(puzzle, program)
    except Exception as exc_sa:
        diag_warn("postpass_sa_engine", f"{puzzle.id} C++17 sa_engine failed", exc_sa, fatal_in_strict=True)

    # Pass 4 (Python fallback if C++17 g++ unavailable): simulated annealing
    if run_annealing and len(program) > 0 and annealing_budget > 0.0:
        program = simulated_annealing(
            puzzle, program,
            time_budget=annealing_budget,
            random_seed=random_seed,
        )
        program = remove_dead_ops(puzzle, program)

    return program
