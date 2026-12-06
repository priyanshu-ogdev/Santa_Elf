"""
build_kaggle_script.py
Compiles the entire SANTA-100K solver architecture from src/ into ONE completely
self-contained, comment-free, dead-code-pruned standalone Kaggle script:
    submissions/kaggle_santa100k.py

Usage:
    python build_kaggle_script.py
"""
from __future__ import annotations

import ast
import io
import os
import re
import sys
import tokenize

import build_submit


KAGGLE_HEADER = """\
from __future__ import annotations
import argparse
import bisect
import contextlib
import csv
import ctypes
import glob
import heapq
import importlib
import importlib.metadata
import importlib.util
import json
import math
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zlib
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple, Optional
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
if not os.environ.get("CUDA_PATH"):
    for _cp_dir in ["/usr/local/cuda"] + sorted(glob.glob("/usr/local/cuda-*"), reverse=True):
        if os.path.isdir(_cp_dir):
            os.environ["CUDA_PATH"] = _cp_dir
            os.environ["CUDA_HOME"] = _cp_dir
            break
"""

KAGGLE_BOOTSTRAP_AND_FOOTER = """\
def _kaggle_bootstrap_env() -> None:
    if os.environ.get("_SANTA_BOOTSTRAPPED") == "1":
        return
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return
    os.environ["_SANTA_BOOTSTRAPPED"] = "1"
    on_kag = os.path.exists("/kaggle/input") or os.path.exists("/kaggle/working")
    if os.name != "nt" and not shutil.which("g++"):
        subprocess.run(["bash", "-c", "apt-get update -qq && apt-get install -y -qq build-essential"], check=True)
    def _ver_lt(dist_name: str, min_t: tuple[int, ...]) -> bool:
        try:
            raw = importlib.metadata.version(dist_name)
            nums = [int(t) for t in re.split(r"[.\\-+_a-zA-Z]+", raw) if t.isdigit()][:len(min_t)]
            return tuple(nums) < min_t
        except Exception:
            return False
    wheels_dir = "/kaggle/input/santa2026-wheels"
    specs = [
        ("numpy", "numpy", "numpy>=1.26.0", (1, 26)),
        ("scipy", "scipy", "scipy>=1.12.0", (1, 12)),
        ("ortools", "ortools", "ortools>=9.11.0", (9, 11)),
        ("egglog", "egglog", "egglog>=14.0.0", (14, 0)),
        ("pysat", "python-sat", "python-sat>=1.8.dev13", None),
    ]
    if shutil.which("nvidia-smi") or os.path.exists("/dev/nvidia0"):
        specs.append(("cupy", "cupy-cuda12x", "cupy-cuda12x>=13.0.0", None))
    missing = [
        pip_spec for mod_n, dist_n, pip_spec, min_t in specs
        if importlib.util.find_spec(mod_n) is None or (min_t is not None and _ver_lt(dist_n, min_t))
    ]
    if missing:
        if os.path.isdir(wheels_dir):
            cmd = [sys.executable, "-m", "pip", "install", "--no-index", "--find-links", wheels_dir] + missing
        elif on_kag:
            cmd = [sys.executable, "-m", "pip", "install", "-q", "--prefer-binary"] + missing
        else:
            cmd = []
        if cmd:
            subprocess.run(cmd, check=True)
    if on_kag and not os.path.isdir(wheels_dir):
        opt = [s for m, s in (("z3", "z3-solver>=4.13.0"), ("gmpy2", "gmpy2>=2.2.0")) if importlib.util.find_spec(m) is None]
        if opt:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--prefer-binary"] + opt, check=False)

if __name__ == "__main__":
    _kaggle_bootstrap_env()
    _cli()
"""


def _strip_c_comments(c_src: str) -> str:
    pat = re.compile(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|/\*[\s\S]*?\*/|//[^\r\n]*')
    out = pat.sub(lambda m: m.group(1) if m.group(1) is not None else "", c_src)
    cleaned_lines = [ln.rstrip() for ln in out.splitlines() if ln.strip()]
    return "\n".join(cleaned_lines) + ("\n" if cleaned_lines and c_src.endswith("\n") else "")


def _line_byte_starts(src_b: bytes) -> list[int]:
    starts = [0]
    for ln in src_b.splitlines(keepends=True):
        starts.append(starts[-1] + len(ln))
    return starts


def _clean_c_sources_in_ast(src: str) -> str:
    src_b = src.encode("utf-8")
    tree = ast.parse(src_b)
    line_starts = _line_byte_starts(src_b)

    def _to_off(row: int, col: int) -> int:
        return line_starts[row - 1] + col

    edits: list[tuple[int, int, bytes]] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            val = n.value.value
            if len(val) >= 400 and ("__global__" in val or "#include" in val or 'extern "C"' in val):
                vn = n.value
                a0 = _to_off(vn.lineno, vn.col_offset)
                a1 = _to_off(vn.end_lineno, vn.end_col_offset)
                raw_lit = src_b[a0:a1].decode("utf-8")
                for prefix, q in (('r"""', '"""'), ('"""', '"""'), ("r'''", "'''"), ("'''", "'''")):
                    if raw_lit.startswith(prefix) and raw_lit.endswith(q):
                        inner = raw_lit[len(prefix):-len(q)]
                        stripped_inner = _strip_c_comments(inner)
                        if q not in stripped_inner and len(stripped_inner) >= 100:
                            new_lit = prefix + stripped_inner + q
                            try:
                                if isinstance(ast.literal_eval(new_lit), str):
                                    edits.append((a0, a1, new_lit.encode("utf-8")))
                            except Exception:
                                pass
                        break
    if not edits:
        return src
    out_parts: list[bytes] = []
    cur = 0
    for a0, a1, rep in sorted(edits):
        if a0 < cur:
            continue
        out_parts.append(src_b[cur:a0])
        out_parts.append(rep)
        cur = a1
    out_parts.append(src_b[cur:])
    return b"".join(out_parts).decode("utf-8")


def _prune_dead_top_defs(src: str) -> tuple[str, list[str]]:
    tree = ast.parse(src)
    top_nodes: dict[str, ast.AST] = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_nodes[n.name] = n

    def _refs(node: ast.AST) -> set[str]:
        r: set[str] = set()
        for ch in ast.walk(node):
            if isinstance(ch, ast.Name) and isinstance(ch.ctx, ast.Load):
                r.add(ch.id)
            elif isinstance(ch, ast.Attribute):
                r.add(ch.attr)
        return r

    top_exec_refs: set[str] = set()
    for n in tree.body:
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top_exec_refs |= _refs(n)

    live = {
        "_cli", "run", "solve_puzzle", "_worker", "_pass2_worker",
        "_init_fork_worker", "_init_univ_worker", "_gpu_server_loop",
        "verify_program", "replay_submission", "check_environment",
        "_kaggle_bootstrap_env", "binary_shared_solve",
        "solve_shared_bilinear_trunks", "solve_multiplicative_rational_trunks",
        "solve_mixed_peeling_hybrid", "rb_smitm_rolling_absorb",
        "gpu_cone_lns_polish", "mid40b_peel_gpu",
    } | top_exec_refs

    changed = True
    while changed:
        changed = False
        for nm in list(live):
            if nm in top_nodes:
                for ref in _refs(top_nodes[nm]):
                    if ref in top_nodes and ref not in live:
                        live.add(ref)
                        changed = True

    dead_nodes = [top_nodes[k] for k in top_nodes if k not in live]
    if not dead_nodes:
        return src, []

    drop_ranges = sorted((n.lineno, n.end_lineno) for n in dead_nodes if hasattr(n, "end_lineno"))
    lines = src.splitlines(keepends=True)
    keep_lines: list[str] = []
    ri = 0
    n_drop = len(drop_ranges)
    for idx_1, ln in enumerate(lines, start=1):
        while ri < n_drop and idx_1 > drop_ranges[ri][1]:
            ri += 1
        if ri < n_drop and drop_ranges[ri][0] <= idx_1 <= drop_ranges[ri][1]:
            continue
        keep_lines.append(ln)
    return "".join(keep_lines), sorted(n.name for n in dead_nodes)


def _strip_docstrings(src: str) -> str:
    src_b = src.encode("utf-8")
    tree = ast.parse(src_b)
    line_starts = _line_byte_starts(src_b)

    def _to_off(row: int, col: int) -> int:
        return line_starts[row - 1] + col

    edits: list[tuple[int, int, bytes]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Module):
            for s in node.body:
                if (
                    isinstance(s, ast.Expr)
                    and isinstance(s.value, ast.Constant)
                    and isinstance(s.value.value, str)
                ):
                    a0 = _to_off(s.lineno, s.col_offset)
                    a1 = _to_off(s.end_lineno, s.end_col_offset)
                    line_head = line_starts[s.lineno - 1]
                    if src_b[line_head:a0].strip() == b"":
                        a0 = line_head
                        if a1 < len(src_b) and src_b[a1:a1 + 1] == b"\r":
                            a1 += 1
                        if a1 < len(src_b) and src_b[a1:a1 + 1] == b"\n":
                            a1 += 1
                    edits.append((a0, a1, b""))
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                s = node.body[0]
                a0 = _to_off(s.lineno, s.col_offset)
                a1 = _to_off(s.end_lineno, s.end_col_offset)
                if len(node.body) == 1:
                    edits.append((a0, a1, b"pass"))
                else:
                    line_head = line_starts[s.lineno - 1]
                    if src_b[line_head:a0].strip() == b"":
                        a0 = line_head
                        if a1 < len(src_b) and src_b[a1:a1 + 1] == b"\r":
                            a1 += 1
                        if a1 < len(src_b) and src_b[a1:a1 + 1] == b"\n":
                            a1 += 1
                    edits.append((a0, a1, b""))

    if not edits:
        return src
    edits.sort()
    out_parts: list[bytes] = []
    cur = 0
    for a0, a1, rep in edits:
        if a0 < cur:
            continue
        out_parts.append(src_b[cur:a0])
        out_parts.append(rep)
        cur = a1
    out_parts.append(src_b[cur:])
    return b"".join(out_parts).decode("utf-8")


def _strip_comments_and_blanks(src: str) -> str:
    lines = src.splitlines(keepends=True)
    line_starts = [0]
    for ln in lines:
        line_starts.append(line_starts[-1] + len(ln))

    def _to_off(row: int, col: int) -> int:
        return line_starts[row - 1] + col

    edits: list[tuple[int, int]] = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            edits.append((_to_off(*tok.start), _to_off(*tok.end)))

    if edits:
        parts = []
        cur = 0
        for a0, a1 in sorted(edits):
            parts.append(src[cur:a0])
            cur = a1
        parts.append(src[cur:])
        src = "".join(parts)

    # Collapse blank lines and strip trailing whitespace without altering multiline string contents
    ast.parse(src)
    tokens = list(tokenize.generate_tokens(io.StringIO(src).readline))
    str_spans: set[int] = set()
    for t in tokens:
        if t.type == tokenize.STRING:
            for r in range(t.start[0], t.end[0] + 1):
                str_spans.add(r)

    out_lines: list[str] = []
    for lineno, ln in enumerate(src.splitlines(keepends=True), start=1):
        if lineno in str_spans:
            out_lines.append(ln)
            continue
        s = ln.rstrip()
        if not s:
            continue
        out_lines.append(s + "\n")
    return "".join(out_lines)


def _patch_kaggle_cli_defaults(src: str) -> str:
    t0_p = '    parser = argparse.ArgumentParser(description="Santa 2026 Elf Calculator Solver")'
    r0_p = '    _on_kaggle = (os.name != "nt") and (os.path.exists("/kaggle/input") or os.path.exists("/kaggle/working"))\n' + t0_p
    assert t0_p in src, "Could not locate ArgumentParser line"
    src = src.replace(t0_p, r0_p, 1)

    target = (
        '    parser.add_argument("--require-gpu", action="store_true", default=False, help="Require CuPy/NVRTC CUDA GPU and discard CPU-only solver paths")\n'
        '    parser.add_argument("--check-env", action="store_true", default=False, help="Inspect compilers, modern solvers, and GPU NVRTC, then exit")'
    )
    replacement = (
        '    parser.add_argument("--require-gpu", action="store_true", default=_on_kaggle, help="Require CuPy/NVRTC CUDA GPU and discard CPU-only solver paths")\n'
        '    parser.add_argument("--cpu-only", action="store_true", default=False, help="Disable GPU override when running directly on Kaggle")\n'
        '    parser.add_argument("--check-env", action="store_true", default=False, help="Inspect compilers, modern solvers, and GPU NVRTC, then exit")'
    )
    if target not in src:
        raise RuntimeError("Could not locate --require-gpu block to apply Kaggle defaults")
    src = src.replace(target, replacement, 1)

    t2 = '    parser.add_argument("--sa-time",  type=float, default=0.4, help="C++17 Slack-SA + MITM-LNS budget per puzzle (s)")'
    r2 = '    parser.add_argument("--sa-time",  type=float, default=(0.8 if _on_kaggle else 0.4), help="C++17 Slack-SA + MITM-LNS budget per puzzle (s)")'
    assert t2 in src
    src = src.replace(t2, r2, 1)

    t3 = '    parser.add_argument("--n-starts", type=int, default=2, help="M-i-M random restarts per small puzzle")'
    r3 = '    parser.add_argument("--n-starts", type=int, default=(3 if _on_kaggle else 2), help="M-i-M random restarts per small puzzle")'
    assert t3 in src
    src = src.replace(t3, r3, 1)

    t4 = '    parser.add_argument("--total-budget-min", type=float, default=0.0, help="Total anytime session budget in minutes (e.g. 520 for Kaggle 9h Pass 1 + Pass 2)")'
    r4 = '    parser.add_argument("--total-budget-min", type=float, default=(520.0 if _on_kaggle else 0.0), help="Total anytime session budget in minutes (e.g. 520 for Kaggle 9h Pass 1 + Pass 2)")'
    assert t4 in src
    src = src.replace(t4, r4, 1)

    t5 = '    parser.add_argument("--profile-stages", action="store_true", default=False, help="Print stage timing summary after solving")\n    parser.add_argument("--strict-deps", action="store_true", default=False, help="Fail fast if required solvers/compilers are missing")'
    r5 = '    parser.add_argument("--profile-stages", action="store_true", default=_on_kaggle, help="Print stage timing summary after solving")\n    parser.add_argument("--strict-deps", action="store_true", default=_on_kaggle, help="Fail fast if required solvers/compilers are missing")'
    assert t5 in src
    src = src.replace(t5, r5, 1)

    t6 = '    eff_cores = max(1, int(args.cores))'
    r6 = '    if args.cpu_only:\n        args.require_gpu = False\n    eff_cores = max(1, int(args.cores))'
    assert t6 in src
    src = src.replace(t6, r6, 1)
    return src


def build_single_kaggle_script() -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(base_dir, "submissions", "kaggle_santa100k.py")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    sections = []
    for solver_prefix, rel_path in build_submit.SOURCE_FILES:
        full_path = os.path.join(base_dir, rel_path.replace("/", os.sep))
        with open(full_path, encoding="utf-8") as f:
            raw_lines = f.readlines()
        processed = build_submit.process_file(raw_lines, solver_prefix=solver_prefix)
        sections.append("".join(processed))
        if solver_prefix == "binary_shared":
            sections.append(build_submit.SHIM_BLOCK)
        elif solver_prefix == "dag_synthesizer":
            sections.append(build_submit.DAG_SHIM_BLOCK)

    assembled = KAGGLE_HEADER + "".join(sections) + KAGGLE_BOOTSTRAP_AND_FOOTER
    build_submit._validate_bundle(base_dir, assembled)
    assembled = _patch_kaggle_cli_defaults(assembled)
    pruned, dead_names = _prune_dead_top_defs(assembled)
    no_docs = _strip_docstrings(pruned)
    clean_c = _clean_c_sources_in_ast(no_docs)
    final_src = _strip_comments_and_blanks(clean_c)

    # Verify 0 Python comment tokens remain
    rem_comments = sum(
        1 for t in tokenize.generate_tokens(io.StringIO(final_src).readline)
        if t.type == tokenize.COMMENT
    )
    assert rem_comments == 0, f"Remaining comments found: {rem_comments}"
    ast.parse(final_src, filename=out_path)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(final_src)

    raw_bytes = len(assembled.encode("utf-8"))
    final_bytes = os.path.getsize(out_path)
    print(
        f"Built {out_path} ({final_bytes:,} bytes, {final_src.count(chr(10)):,} lines | "
        f"stripped {raw_bytes - final_bytes:,} bytes comments/docstrings/dead code | "
        f"pruned {len(dead_names)} dead defs)"
    )
    return out_path


if __name__ == "__main__":
    build_single_kaggle_script()
