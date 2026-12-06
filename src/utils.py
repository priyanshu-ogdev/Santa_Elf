"""
src/utils.py
Core data structures, types, puzzle loading, and arithmetic helpers.
Shared by all solver modules and the verifier.
"""
from __future__ import annotations
import csv
import glob
import importlib.util
import json
import os
import shutil
import site
import subprocess
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from typing import NamedTuple, Optional

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class Instruction(NamedTuple):
    """One register-machine instruction: result = reg[src1] OP reg[src2] → reg[dst]"""
    op: str    # one of '+', '-', '*', '/'
    src1: int  # register index [0, 47]
    src2: int  # register index [0, 47]
    dst: int   # register index [0, 47]

    def to_list(self) -> list:
        return [self.op, self.src1, self.src2, self.dst]


class ValueOp(NamedTuple):
    """Value-level operation (register-index-free), used internally during search."""
    op: str
    a: int   # operand value (must be in pool at time of execution)
    b: int   # operand value (must be in pool at time of execution)
    result: int  # = apply_op(op, a, b)


@dataclass
class Puzzle:
    id: str
    seeds: list[int]
    targets: list[int]
    value_limit: int
    registers: int = 48
    # practice-only metadata
    family: Optional[str] = None
    design_tier: Optional[str] = None
    lower_bound: Optional[int] = None

    @property
    def seed_set(self) -> frozenset[int]:
        return frozenset(self.seeds)

    @property
    def target_set(self) -> frozenset[int]:
        return frozenset(self.targets)


# ---------------------------------------------------------------------------
# Puzzle loading
# ---------------------------------------------------------------------------

def load_puzzles(path: str) -> list[Puzzle]:
    """Load puzzles.csv → list[Puzzle]."""
    puzzles = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            puzzles.append(Puzzle(
                id=row["id"],
                seeds=json.loads(row["starting_values"]),
                targets=json.loads(row["targets"]),
                value_limit=int(row["value_limit"]),
                registers=int(row.get("registers", 48)),
            ))
    return puzzles


def load_practice_puzzles(path: str) -> list[Puzzle]:
    """Load practice_puzzles.csv → list[Puzzle] with family/tier/lb metadata."""
    puzzles = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lb = row.get("lower_bound", "")
            puzzles.append(Puzzle(
                id=row["id"],
                seeds=json.loads(row["starting_values"]),
                targets=json.loads(row["targets"]),
                value_limit=int(row["value_limit"]),
                registers=int(row.get("registers", 48)),
                family=row.get("family"),
                design_tier=row.get("design_tier"),
                lower_bound=int(lb) if lb else None,
            ))
    return puzzles


# ---------------------------------------------------------------------------
# Arithmetic helpers
# ---------------------------------------------------------------------------

VALID_OPS = ("+", "-", "*", "/")


def apply_op(op: str, a: int, b: int, value_limit: int = 10**19) -> Optional[int]:
    """
    Apply op to (a, b). Returns the integer result if valid under competition
    rules, else None.
    Rules:
      - Result must be a positive integer (> 0).
      - Subtraction: a > b required (strict).
      - Division: exact (a % b == 0), b != 0.
      - Result <= value_limit.
    """
    if op == "+":
        r = a + b
    elif op == "-":
        if a <= b:
            return None
        r = a - b
    elif op == "*":
        r = a * b
    elif op == "/":
        if b == 0 or a % b != 0:
            return None
        r = a // b
    else:
        return None

    if r <= 0 or r > value_limit:
        return None
    return r


def iround_div(num: int, den: int) -> int:
    """Return exact nearest-integer quotient for arbitrarily large 64b+ ints without float64 loss."""
    if den <= 0:
        raise ValueError(f"iround_div requires positive denominator, got {den}")
    if num >= 0:
        return (num * 2 + den) // (2 * den)
    return -(((-num) * 2 + den) // (2 * den))


def build_one_op_map(pool_vals: set[int], value_limit: int) -> dict[int, ValueOp]:
    """
    Enumerate all values reachable in exactly one operation from pool × pool.
    Returns {result_value: ValueOp} (first path found per result value).
    Does NOT include values already in pool_vals.
    """
    F: dict[int, ValueOp] = {}
    pool_list = sorted(pool_vals)
    for a in pool_list:
        for b in pool_list:
            for op in VALID_OPS:
                r = apply_op(op, a, b, value_limit)
                if r is not None and r not in pool_vals and r not in F:
                    F[r] = ValueOp(op=op, a=a, b=b, result=r)
    return F


# ---------------------------------------------------------------------------
# Program serialisation helpers
# ---------------------------------------------------------------------------

def program_to_json(program: list[Instruction]) -> str:
    """Convert list[Instruction] to the competition's JSON string format."""
    return json.dumps([inst.to_list() for inst in program])


def program_from_json(s: str) -> list[Instruction]:
    """Parse a JSON program string back to list[Instruction]."""
    return [Instruction(op=row[0], src1=row[1], src2=row[2], dst=row[3])
            for row in json.loads(s)]


# ---------------------------------------------------------------------------
# Structured Diagnostics, Debugging & Strict Environment Verification
# ---------------------------------------------------------------------------

DEBUG_MODE: bool = os.environ.get("SANTA_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")
STRICT_DEPS: bool = os.environ.get("SANTA_STRICT_DEPS", "").strip().lower() in ("1", "true", "yes", "on")

_DIAG_WARNINGS: list[str] = []
_DIAG_STAGE_TIMES: dict[str, float] = defaultdict(float)
_DIAG_STAGE_COUNTS: dict[str, int] = defaultdict(int)


def set_debug_mode(enabled: bool = True) -> None:
    """Enable/disable live structured debug logging across solver and GPU engines."""
    global DEBUG_MODE
    DEBUG_MODE = bool(enabled)
    os.environ["SANTA_DEBUG"] = "1" if enabled else "0"


def set_strict_deps(enabled: bool = True) -> None:
    """Enable/disable strict dependency mode (fail fast instead of degrading silently)."""
    global STRICT_DEPS
    STRICT_DEPS = bool(enabled)
    os.environ["SANTA_STRICT_DEPS"] = "1" if enabled else "0"


def diag_info(stage: str, msg: str) -> None:
    """Emit structured debug info when `DEBUG_MODE` / `SANTA_DEBUG` is enabled."""
    if DEBUG_MODE:
        print(f"[DEBUG][{stage}] {msg}", file=sys.stderr, flush=True)


def diag_warn(
    stage: str,
    msg: str,
    exc: Optional[BaseException] = None,
    *,
    fatal_in_strict: bool = False,
) -> None:
    """Record a diagnostic warning (with optional traceback) and optionally raise in strict mode."""
    detail = f"[{stage}] {msg}"
    if exc is not None:
        detail += f": {exc!r}"
    _DIAG_WARNINGS.append(detail)
    if len(_DIAG_WARNINGS) > 256:
        del _DIAG_WARNINGS[:64]
    if DEBUG_MODE or fatal_in_strict:
        print(f"[WARN]{detail}", file=sys.stderr, flush=True)
        if exc is not None and DEBUG_MODE:
            traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
    if fatal_in_strict and STRICT_DEPS:
        if exc is not None:
            raise RuntimeError(detail) from exc
        raise RuntimeError(detail)


def record_stage_time(stage: str, elapsed_s: float) -> None:
    """Accumulate wall seconds and call count per pipeline stage."""
    _DIAG_STAGE_TIMES[stage] += float(elapsed_s)
    _DIAG_STAGE_COUNTS[stage] += 1


def reset_diag() -> None:
    """Reset per-run accumulated warnings and stage timings."""
    _DIAG_WARNINGS.clear()
    _DIAG_STAGE_TIMES.clear()
    _DIAG_STAGE_COUNTS.clear()


def get_diag_report() -> dict:
    """Snapshot current warnings and per-stage timing breakdown."""
    return {
        "warnings": list(_DIAG_WARNINGS),
        "stage_times": dict(_DIAG_STAGE_TIMES),
        "stage_counts": dict(_DIAG_STAGE_COUNTS),
    }


def ensure_cuda_path(cp_mod=None) -> Optional[str]:
    """
    Auto-detect and export `CUDA_PATH` / `CUDA_HOME` before CuPy NVRTC compiles kernels.
    Prevents container / multi-thread `assemble_cupy_compiler_options` root-detection errors.
    """
    for env_k in ("CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"):
        val = os.environ.get(env_k)
        if val and os.path.isdir(val):
            os.environ.setdefault("CUDA_PATH", val)
            os.environ.setdefault("CUDA_HOME", val)
            return val

    cands: list[str] = []
    nvcc_p = shutil.which("nvcc")
    if nvcc_p:
        cands.append(os.path.dirname(os.path.dirname(os.path.realpath(nvcc_p))))
    if cp_mod is not None:
        try:
            g_fn = getattr(getattr(cp_mod, "cuda", None), "get_cuda_path", None)
            if callable(g_fn):
                cp_root = g_fn()
                if cp_root:
                    cands.append(str(cp_root))
        except Exception:
            pass
    cands.append("/usr/local/cuda")
    cands.extend(sorted(glob.glob("/usr/local/cuda-*"), reverse=True))
    cands.extend(["/usr/lib/cuda", "/opt/cuda"])

    sp_roots: list[str] = []
    try:
        sp_roots.extend(site.getsitepackages())
    except Exception:
        pass
    for sp in list(dict.fromkeys(sp_roots + list(sys.path))):
        if not sp or not os.path.isdir(sp):
            continue
        for sub in ("nvidia/cuda_runtime", "nvidia/cuda_nvrtc", "nvidia/cuda_cccl", "nvidia/cu13"):
            p_sub = os.path.join(sp, sub)
            if os.path.isdir(p_sub):
                cands.append(p_sub)
    if os.path.isfile("/usr/include/cuda_runtime.h") or os.path.isfile("/usr/include/cuda.h"):
        cands.append("/usr")

    # Prefer directories with an `include/` tree, falling back to any valid dir
    chosen: Optional[str] = None
    fallback: Optional[str] = None
    seen_c: set[str] = set()
    for c in cands:
        if not c or c in seen_c:
            continue
        seen_c.add(c)
        if os.path.isdir(c):
            if fallback is None:
                fallback = c
            if os.path.isdir(os.path.join(c, "include")):
                chosen = c
                break
    if chosen is None:
        chosen = fallback

    if chosen:
        os.environ["CUDA_PATH"] = chosen
        os.environ["CUDA_HOME"] = chosen
        bin_d = os.path.join(chosen, "bin")
        cur_path = os.environ.get("PATH", "")
        if os.path.isdir(bin_d) and bin_d not in cur_path.split(os.pathsep):
            os.environ["PATH"] = f"{cur_path}{os.pathsep}{bin_d}" if cur_path else bin_d
    return chosen


def check_environment(*, strict: bool = False, require_gpu: bool = False) -> dict:
    """
    Verify compilers (`gcc`, `g++`, OpenMP `-fopenmp`), Python core/modern solver
    packages (`numpy`, `scipy`, `ortools`, `egglog`, `pysat`), and CUDA CuPy NVRTC.
    Raises `RuntimeError` with exact install commands when `strict=True` and required
    components fail.
    """
    report: dict = {
        "compilers": {},
        "packages": {},
        "cuda": {"available": False, "devices": [], "nvrtc_ok": False, "error": None},
        "missing_required": [],
    }
    for tool in ("gcc", "g++"):
        path = shutil.which(tool)
        report["compilers"][tool] = path

    # Test g++ OpenMP compilation cleanly in a temp dir
    omp_ok = False
    gxx = report["compilers"].get("g++")
    if gxx:
        tdir = tempfile.mkdtemp(prefix="santa_omp_")
        try:
            cpp_f = os.path.join(tdir, "omp_chk.cpp")
            ext = ".dll" if os.name == "nt" else ".so"
            out_f = os.path.join(tdir, f"omp_chk{ext}")
            with open(cpp_f, "w", encoding="utf-8") as f:
                f.write('#include <omp.h>\nextern "C" int chk(){return omp_get_max_threads();}\n')
            flags = [gxx, "-O2", "-shared", "-fPIC", "-fopenmp", cpp_f, "-o", out_f]
            r = subprocess.run(flags, capture_output=True, text=True, timeout=20)
            omp_ok = (r.returncode == 0)
            if not omp_ok:
                report["compilers"]["openmp_error"] = (r.stderr or "").strip()[:300]
        except Exception as e:
            report["compilers"]["openmp_error"] = repr(e)
        finally:
            shutil.rmtree(tdir, ignore_errors=True)
    report["compilers"]["openmp"] = omp_ok

    required_pkgs = {
        "numpy": "numpy",
        "scipy": "scipy",
        "ortools": "ortools",
        "egglog": "egglog",
        "pysat": "python-sat",
    }
    optional_pkgs = {"z3": "z3-solver", "gmpy2": "gmpy2", "cupy": "cupy-cuda12x"}
    functional_checks = {
        "ortools": "ortools.sat.python.cp_model",
        "egglog": "egglog",
        "pysat": "pysat.solvers",
    }
    for mod_name, pip_name in {**required_pkgs, **optional_pkgs}.items():
        found = importlib.util.find_spec(mod_name) is not None
        if found and mod_name in functional_checks:
            try:
                importlib.import_module(functional_checks[mod_name])
            except Exception as exc_imp:
                found = False
                report[f"{mod_name}_import_error"] = repr(exc_imp)
        report["packages"][mod_name] = found
        if not found and mod_name in required_pkgs:
            report["missing_required"].append(pip_name)

    if not report["compilers"].get("gcc"):
        report["missing_required"].append("gcc (build-essential)")
    if not report["compilers"].get("g++"):
        report["missing_required"].append("g++ (build-essential)")

    # Probe CuPy + CUDA + live NVRTC compile on EVERY GPU in an isolated child process so the
    # parent process never initializes CUDA before Linux multiprocessing.fork().
    if report["packages"].get("cupy"):
        try:
            ensure_cuda_path()
            import json as _json
            import sys as _sys
            _cuda_probe = (
                "import glob, json, os, shutil, cupy as cp\n"
                "if not os.environ.get('CUDA_PATH'):\n"
                "    for _p in ['/usr/local/cuda'] + sorted(glob.glob('/usr/local/cuda-*'), reverse=True):\n"
                "        if os.path.isdir(_p):\n"
                "            os.environ['CUDA_PATH'] = _p; os.environ['CUDA_HOME'] = _p; break\n"
                "out = {'available': False, 'devices': [], 'nvrtc_ok': False, 'error': None}\n"
                "try:\n"
                "    nd = int(cp.cuda.runtime.getDeviceCount())\n"
                "    out['available'] = nd > 0\n"
                "    for d_idx in range(nd):\n"
                "        with cp.cuda.Device(d_idx):\n"
                "            free_b, total_b = cp.cuda.runtime.memGetInfo()\n"
                "            props = cp.cuda.runtime.getDeviceProperties(d_idx)\n"
                "            nm = props['name'].decode('utf-8', errors='replace') if isinstance(props['name'], bytes) else str(props['name'])\n"
                "            out['devices'].append({'id': d_idx, 'name': nm, 'free_mb': int(free_b // (1024 * 1024)), 'total_mb': int(total_b // (1024 * 1024))})\n"
                "            rk = cp.RawKernel('extern \"C\" __global__ void k_noop(unsigned long long *x){ if(threadIdx.x==0) x[0]+=1ULL; }', 'k_noop')\n"
                "            rk((1,), (1,), (cp.zeros(1, dtype=cp.uint64),))\n"
                "            cp.cuda.Stream.null.synchronize()\n"
                "    if nd > 0:\n"
                "        out['nvrtc_ok'] = True\n"
                "except Exception as exc:\n"
                "    out['error'] = repr(exc)\n"
                "print(json.dumps(out))\n"
            )
            pr = subprocess.run([_sys.executable, "-c", _cuda_probe], capture_output=True, text=True, timeout=45)
            lines = [ln.strip() for ln in (pr.stdout or "").splitlines() if ln.strip().startswith("{")]
            if lines:
                report["cuda"] = _json.loads(lines[-1])
            elif pr.returncode != 0:
                report["cuda"]["error"] = ((pr.stderr or pr.stdout or "").strip() or f"exit {pr.returncode}")[:300]
            if (require_gpu or report["cuda"].get("available")) and not report["cuda"].get("nvrtc_ok"):
                err_txt = report["cuda"].get("error") or "NVRTC kernel failed"
                diag_warn("env_cuda", f"CUDA GPU present or required but NVRTC check failed: {err_txt}")
                if require_gpu:
                    report["missing_required"].append("cupy-cuda12x / CUDA runtime")
        except Exception as e:
            report["cuda"]["error"] = f"{e!r}"
            if require_gpu:
                report["missing_required"].append("cupy-cuda12x / CUDA runtime")
    elif require_gpu:
        report["missing_required"].append("cupy-cuda12x")

    if strict and report["missing_required"]:
        pip_only = [p for p in report["missing_required"] if "build-essential" not in p]
        hint = f"pip install {' '.join(pip_only)}" if pip_only else "install gcc g++"
        raise RuntimeError(
            f"Strict environment check failed. Missing/broken: {report['missing_required']}. "
            f"Install via: {hint} (CUDA error: {report['cuda']['error']})"
        )
    return report


def write_submission(results: dict[str, list[Instruction]], out_path: str) -> None:
    """Write a results dict {puzzle_id: program} to a valid submission CSV."""
    import csv as _csv
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = _csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(results.keys()):
            w.writerow([pid, program_to_json(results[pid])])
