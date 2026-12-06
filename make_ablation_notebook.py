"""
make_ablation_notebook.py
Build a self-contained, Kaggle-safe (<1 MB) Jupyter notebook:
    submissions/kaggle_ablation_benchmark.ipynb

Bundles BOTH `submit.py` and `ablation_suite.py` via LZMA+Base64 with SHA-256 verification,
specifically designed for Kaggle's Dual Tesla T4 GPUs (~30 GB Host RAM, 4 vCPUs):
  - Tests ALL solver families and tuned alternatives cleanly against high-difficulty puzzles
    from ALL 5 families (`independent`, `mixed`, `shared`, `multiplicative`, `tiny`).
  - Streams live progress logs, internal DAG/recombiner subphase timings, Dual-T4 GPU VRAM /
    wave / saddle-cut telemetry, RAM usage, register spill & structural attribution gaps.
  - Compares end-to-end 4x-CoW + Dual-T4 Server pipeline presets in separate fork-safe processes.
"""
from __future__ import annotations

import base64
import hashlib
import json
import lzma
import os
from typing import Any


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUBMIT_PATH = os.path.join(BASE_DIR, "submit.py")
SUITE_PATH = os.path.join(BASE_DIR, "ablation_suite.py")
OUT_IPYNB_PATH = os.path.join(BASE_DIR, "submissions", "kaggle_ablation_benchmark.ipynb")
OUT_CELL_PATH = os.path.join(BASE_DIR, "submissions", "kaggle_ablation_cell.py")


def _encode_payload(path: str) -> tuple[str, str, int]:
    data = open(path, "rb").read()
    sha = hashlib.sha256(data).hexdigest()
    comp = lzma.compress(data, preset=9)
    b64 = base64.b64encode(comp).decode("ascii")
    return b64, sha, len(data)


def _format_b64_tuple(b64: str, width: int = 1000) -> str:
    chunks = [b64[i : i + width] for i in range(0, len(b64), width)]
    return "(\n" + "".join(f'    "{c}"\n' for c in chunks) + ")"


def _cell_code(src: str) -> dict[str, Any]:
    lines = src.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def _cell_md(src: str) -> dict[str, Any]:
    lines = src.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def build_ablation_notebook() -> str:
    """Build single-cell Kaggle ablation runner (`kaggle_ablation_cell.py` & `kaggle_ablation_benchmark.ipynb`) <1 MB."""
    submit_b64, submit_sha, submit_sz = _encode_payload(SUBMIT_PATH)
    suite_b64, suite_sha, suite_sz = _encode_payload(SUITE_PATH)
    submit_b64_lit = _format_b64_tuple(submit_b64)
    suite_b64_lit = _format_b64_tuple(suite_b64)

    md_intro = """# Santa 2026 — Single-Cell Dual-T4 GPU Workflow Audit, Algorithm Gaps & 100k Benchmark

Run the **single code cell** below (`Run All`) on Kaggle **Dual Tesla T4 (2x15.36 GB)** + **4 vCPUs** + **~31 GB RAM** (`Internet ON` or offline `/kaggle/input/santa2026-wheels`). It runs Steps 1–6 end-to-end inside isolated fork-safe subprocesses:
1. Unpacks `submit.py` and `ablation_suite.py` (LZMA + SHA-256 verified)
2. Verifies/bootstraps `g++`/OpenMP, solvers, `CUDA_PATH`, and Dual-T4 NVRTC (`--check-env --require-gpu`)
3. Runs **Phase 0 (`--phase select`)** hard-stratified suite across all 5 families + mid-tier strata
4. Runs **Phase A (`--phase algorithms`)** across 4x CoW workers + 500M Shared `U` + Dual-T4 RPC + 44 profiled subphases
5. Runs **Phase B (`--phase pipeline`)** presets (`P1_PROD_DEFAULT`, `P4_MAX_HW_SADDLE`) in clean fork-safe subprocesses
6. Runs **Phase C (`--phase analyze`)**, displays generated diagnostic plots inline, and saves full CSV/JSON reports."""

    single_cell_script = f'''"""Santa 2026 Dual-T4 Single-Cell Complete Test & Benchmark Runner (Kaggle <1 MB)."""
import base64, glob, hashlib, importlib.metadata, importlib.util, json, lzma, os, pathlib, re, shutil, subprocess, sys, time

# === Tunable Configuration ==================================================
# "fast_audit" ->  9 puzzles across all 5 families + mid-tier (+10p pipeline) [~6-8 min, recommended]
# "quick"      -> 10 hard puzzles [~12-16 min] | "standard" -> 15p [~25-40 min] | "deep" -> 23p [~45-75 min]
MODE = "final_test"
PUZZLES_FILTER = ""  # Optional: e.g. "scored_0255,scored_0934,scored_0433" for <2.5m Dual-T4 smoke gate
U_CAP = 0  # 0 -> 500M shared CoW nodes on 31 GB Kaggle host
PRESETS_TO_RUN = [
    "P5_SANTA100K_PASS1",
    "P6_SANTA100K_PASS2_10M",
    # "P4_MAX_HW_SADDLE",
    # "P1_PROD_DEFAULT",
    # "P2_FAST_PACED_065",
    # "P3_HIGH_BUDGET_175",
]
RESUME_ALGORITHMS = False
SA_THREADS = max(1, os.cpu_count() or 4)
WHEELS_DIR = "/kaggle/input/santa2026-wheels"
WORK_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else os.getcwd()
# ============================================================================

os.makedirs(WORK_DIR, exist_ok=True)
os.chdir(WORK_DIR)
_T_RUN_START = time.monotonic()

_SUBMIT_B64 = {submit_b64_lit}
_SUITE_B64 = {suite_b64_lit}


def _stream_run(cmd, env=None, check=True):
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    merged_env["PYTHONUNBUFFERED"] = "1"
    merged_env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    merged_env.setdefault("OMP_NUM_THREADS", "1")
    merged_env.setdefault("OPENBLAS_NUM_THREADS", "1")
    merged_env.setdefault("MKL_NUM_THREADS", "1")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=merged_env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command {{cmd}} failed with exit code {{rc}}")
    return rc


def _unpack(filename, b64_payload, expected_sha, expected_size):
    raw = lzma.decompress(base64.b64decode(b64_payload))
    actual_sha = hashlib.sha256(raw).hexdigest()
    assert len(raw) == expected_size, f"{{filename}} size mismatch: {{len(raw)}} vs {{expected_size}}"
    assert actual_sha == expected_sha, f"{{filename}} SHA mismatch: {{actual_sha}} vs {{expected_sha}}"
    out_p = pathlib.Path(WORK_DIR) / filename
    out_p.write_bytes(raw)
    print(f"Extracted {{out_p}} ({{len(raw):,}} bytes, sha256={{actual_sha[:12]}}...) OK", flush=True)


def _ver_lt(dist_name, min_t):
    try:
        raw = importlib.metadata.version(dist_name)
        nums = [int(t) for t in re.split(r"[^0-9]+", raw) if t][:len(min_t)]
        return tuple(nums) < min_t
    except Exception:
        return False


def _run_kaggle_test_pipeline():
    print("=" * 92, flush=True)
    print(f"[Step 1/6] Unpacking submit.py & ablation_suite.py into {{WORK_DIR}}...", flush=True)
    print("=" * 92, flush=True)
    _unpack("submit.py", _SUBMIT_B64, "{submit_sha}", {submit_sz})
    _unpack("ablation_suite.py", _SUITE_B64, "{suite_sha}", {suite_sz})

    print("\\n" + "=" * 92, flush=True)
    print("[Step 2/6] Verifying compilers, solvers & Dual-T4 GPU environment...", flush=True)
    print("=" * 92, flush=True)
    if not shutil.which("g++"):
        _stream_run(["bash", "-c", "apt-get update -qq && apt-get install -y -qq build-essential"], check=True)

    reqs = [
        ("numpy", "numpy", "numpy>=1.26.0", (1, 26)),
        ("scipy", "scipy", "scipy>=1.12.0", (1, 12)),
        ("ortools", "ortools", "ortools>=9.11.0", (9, 11)),
        ("egglog", "egglog", "egglog>=14.0.0", (14, 0)),
        ("pysat", "python-sat", "python-sat>=1.8.dev13", None),
    ]
    if shutil.which("nvidia-smi") or os.path.exists("/dev/nvidia0"):
        reqs.append(("cupy", "cupy-cuda12x", "cupy-cuda12x>=13.0.0", None))

    to_install = [
        pip_spec for mod, dist_n, pip_spec, min_t in reqs
        if importlib.util.find_spec(mod) is None or (min_t is not None and _ver_lt(dist_n, min_t))
    ]
    if to_install:
        print(f"Installing/upgrading packages: {{to_install}}", flush=True)
        if os.path.isdir(WHEELS_DIR):
            _stream_run([sys.executable, "-m", "pip", "install", "--no-index", "--find-links", WHEELS_DIR, *to_install])
        else:
            _stream_run([sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", *to_install])
    else:
        print("All required Python solver packages already present.", flush=True)

    if not os.environ.get("CUDA_PATH"):
        for c_dir in ["/usr/local/cuda"] + sorted(glob.glob("/usr/local/cuda-*"), reverse=True):
            if os.path.isdir(c_dir):
                os.environ["CUDA_PATH"] = c_dir
                os.environ["CUDA_HOME"] = c_dir
                break

    print(f"CPUs={{os.cpu_count()}} | CUDA_PATH={{os.environ.get('CUDA_PATH')}}", flush=True)
    if shutil.which("nvidia-smi"):
        _stream_run(["nvidia-smi"], check=False)
    _stream_run([sys.executable, "-u", os.path.join(WORK_DIR, "submit.py"), "--check-env", "--require-gpu"])

    print("\\n" + "=" * 92, flush=True)
    print(f"[Step 3/6] Phase 0: Selecting stratified benchmark suite (mode={{MODE}})...", flush=True)
    print("=" * 92, flush=True)
    cfg = {{
        "mode": MODE,
        "puzzles_filter": PUZZLES_FILTER or None,
        "u_cap": U_CAP,
        "include_canonical": True,
        "presets": list(PRESETS_TO_RUN),
        "resume_algorithms": bool(RESUME_ALGORITHMS),
        "sa_threads": int(SA_THREADS),
    }}
    with open(os.path.join(WORK_DIR, "ablation_cfg.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    sel_cmd = [sys.executable, "-u", os.path.join(WORK_DIR, "ablation_suite.py"), "--phase", "select", "--workdir", WORK_DIR]
    if PUZZLES_FILTER:
        sel_cmd += ["--puzzles-filter", PUZZLES_FILTER]
    _stream_run(sel_cmd)

    print("\\n" + "=" * 92, flush=True)
    print("[Step 4/6] Phase A: Running per-algorithm ablations & GPU/DAG profiler...", flush=True)
    print("=" * 92, flush=True)
    _stream_run([sys.executable, "-u", os.path.join(WORK_DIR, "ablation_suite.py"), "--phase", "algorithms", "--workdir", WORK_DIR])

    print("\\n" + "=" * 92, flush=True)
    print("[Step 5/6] Phase B: Running end-to-end CoW + Dual-T4 pipeline presets...", flush=True)
    print("=" * 92, flush=True)
    pipe_csv = os.path.join(WORK_DIR, "ablation_pipelines.csv")
    if os.path.exists(pipe_csv):
        os.remove(pipe_csv)
    for preset_name in PRESETS_TO_RUN:
        print("\\n" + "#" * 92, flush=True)
        print(f"LAUNCHING PIPELINE PRESET SUBPROCESS: {{preset_name}}", flush=True)
        print("#" * 92, flush=True)
        _stream_run([
            sys.executable, "-u", os.path.join(WORK_DIR, "ablation_suite.py"),
            "--phase", "pipeline", "--preset", preset_name, "--workdir", WORK_DIR,
        ])

    print("\\n" + "=" * 92, flush=True)
    print("[Step 6/6] Phase C: Analyzing results, bottlenecks & generating charts...", flush=True)
    print("=" * 92, flush=True)
    _stream_run([sys.executable, "-u", os.path.join(WORK_DIR, "ablation_suite.py"), "--phase", "analyze", "--workdir", WORK_DIR])

    try:
        from IPython.display import Image, display
        for pf in sorted(glob.glob(os.path.join(WORK_DIR, "plots", "*.png"))):
            print(f"\\n>>> Chart: {{os.path.basename(pf)}}", flush=True)
            display(Image(filename=pf))
    except Exception as exc_disp:
        print(f"Note: inline image display skipped ({{exc_disp!r}})", flush=True)

    print("\\nGenerated benchmark artifacts in", WORK_DIR, ":", flush=True)
    for fn in sorted(os.listdir(WORK_DIR)):
        if fn.startswith(("ablation_", "bench_", "pipe_", "gpu_audit")):
            fp = os.path.join(WORK_DIR, fn)
            print(f"  - {{fn:<32}} ({{os.path.getsize(fp):>10,}} bytes)")
    print(f"\\nComplete single-cell Kaggle test run finished in {{time.monotonic() - _T_RUN_START:.1f}}s.", flush=True)


if __name__ == "__main__":
    _run_kaggle_test_pipeline()
'''

    os.makedirs(os.path.dirname(OUT_IPYNB_PATH), exist_ok=True)
    with open(OUT_CELL_PATH, "w", encoding="utf-8") as f:
        f.write(single_cell_script.strip("\n") + "\n")

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "cells": [
            _cell_md(md_intro),
            _cell_code(single_cell_script),
        ],
    }

    payload_str = json.dumps(nb, indent=1)
    with open(OUT_IPYNB_PATH, "w", encoding="utf-8") as f:
        f.write(payload_str)

    sz_nb = os.path.getsize(OUT_IPYNB_PATH)
    sz_cell = os.path.getsize(OUT_CELL_PATH)
    assert sz_cell < 1_000_000, f"Single cell script {OUT_CELL_PATH} exceeds Kaggle 1 MB limit: {sz_cell:,} bytes!"
    assert sz_nb < 1_000_000, f"Notebook {OUT_IPYNB_PATH} exceeds Kaggle 1 MB limit: {sz_nb:,} bytes!"
    print(f"Built {OUT_CELL_PATH}: {sz_cell:,} bytes ({sz_cell / 1024:.1f} KB, Kaggle <1 MB OK)")
    print(f"Built {OUT_IPYNB_PATH}: {sz_nb:,} bytes ({sz_nb / 1024:.1f} KB, 1 code cell, Kaggle <1 MB OK)")
    print(f"  submit.py       : {submit_sz:,} bytes (sha256={submit_sha[:16]}...)")
    print(f"  ablation_suite.py: {suite_sz:,} bytes (sha256={suite_sha[:16]}...)")
    return OUT_IPYNB_PATH


if __name__ == "__main__":
    build_ablation_notebook()
