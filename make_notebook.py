"""
make_notebook.py
Builds submissions/kaggle_notebook.ipynb from the current submit.py cleanly under
Kaggle's strict < 1 MB kernel source limit using stdlib LZMA + base64 extraction
with SHA-256 integrity verification.

The notebook contains:
  Cell 0: Markdown header
  Cell 1: Self-extracting writer for submit.py (lzma+b64 -> ~340 KB total .ipynb)
  Cell 2: Dependency & compiler bootstrap (Internet ON or /kaggle/input/santa2026-wheels)
  Cell 3: Environment probe (submit.py --check-env in isolated subprocess)
  Cell 4: Auto-detecting solver run -> /kaggle/working/submission.csv
  Cell 5: Preview submission CSV

Run:  python make_notebook.py
Output: submissions/kaggle_notebook.ipynb  (< 1 MB for Kaggle Commit)
"""
import base64
import hashlib
import json
import lzma
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
SUBMIT_PY = os.path.join(ROOT, "submit.py")
OUT_NB    = os.path.join(ROOT, "submissions", "kaggle_notebook.ipynb")

with open(SUBMIT_PY, "rb") as f:
    solver_bytes = f.read()
solver_lines_count = solver_bytes.count(b"\n")
solver_sha256 = hashlib.sha256(solver_bytes).hexdigest()
compressed_b64 = base64.b64encode(lzma.compress(solver_bytes, preset=9)).decode("ascii")
b64_chunks = [compressed_b64[i : i + 120] for i in range(0, len(compressed_b64), 120)]


def code_cell(source_lines):
    """Create a Kaggle-compatible code cell from a list of source lines."""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source_lines,
    }


def md_cell(text):
    return {
        "cell_type": "markdown",
        "id": "md",
        "metadata": {},
        "source": [text],
    }


# ---------------------------------------------------------------------------
# Cell 1 — Stdlib LZMA+base64 self-extractor (keeps .ipynb ~350 KB < 1 MB Kaggle limit)
# ---------------------------------------------------------------------------
writefile_cell_lines = (
    [
        "# Extracts exact submit.py verbatim (SHA-256 verified) while keeping kernel < 1 MB for Kaggle\n",
        "import base64, hashlib, lzma\n",
        "\n",
        f"_EXPECTED_SHA256 = {solver_sha256!r}\n",
        "_PAYLOAD_B64 = (\n",
    ]
    + [f'    "{chunk}"\n' for chunk in b64_chunks]
    + [
        ")\n",
        "_raw = lzma.decompress(base64.b64decode(_PAYLOAD_B64))\n",
        "_actual = hashlib.sha256(_raw).hexdigest()\n",
        "assert _actual == _EXPECTED_SHA256, f'submit.py payload corruption: {_actual} != {_EXPECTED_SHA256}'\n",
        "with open('submit.py', 'wb') as _f:\n",
        "    _f.write(_raw)\n",
        "print(f'Extracted submit.py ({len(_raw):,} bytes, sha256={_actual[:12]}...)')\n",
    ]
)

# ---------------------------------------------------------------------------
# Cell 2 — Kaggle Dependency Bootstrap (supports BOTH Internet ON & Offline Dataset)
# ---------------------------------------------------------------------------
_STREAM_HELPER = [
    "def _stream_run(cmd, check=True):\n",
    "    _env = dict(os.environ, PYTHONUNBUFFERED='1', CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')\n",
    "    _p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=_env)\n",
    "    if _p.stdout is not None:\n",
    "        for _ln in _p.stdout:\n",
    "            sys.stdout.write(_ln)\n",
    "        sys.stdout.flush()\n",
    "    _rc = _p.wait()\n",
    "    if check and _rc != 0:\n",
    "        raise subprocess.CalledProcessError(_rc, cmd)\n",
    "    return _rc\n",
]

deps_cell = code_cell([
    "import importlib.metadata, importlib.util, os, re, shutil, subprocess, sys\n",
    "\n",
    *_STREAM_HELPER,
    "\n",
    "if not shutil.which('g++'):\n",
    "    _stream_run(['bash', '-c', 'apt-get update -qq && apt-get install -y -qq build-essential'], check=True)\n",
    "\n",
    "def _ver_lt(dist_name, min_t):\n",
    "    try:\n",
    "        raw = importlib.metadata.version(dist_name)\n",
    "        nums = [int(t) for t in re.split(r'[.\\-+_a-zA-Z]+', raw) if t.isdigit()][:len(min_t)]\n",
    "        return tuple(nums) < min_t\n",
    "    except Exception:\n",
    "        return False\n",
    "\n",
    "WHEELS_DIR = '/kaggle/input/santa2026-wheels'  # Optional offline wheelhouse dataset for Internet-OFF submit\n",
    "REQ_SPECS = [\n",
    "    ('numpy',   'numpy',      'numpy>=1.26.0',          (1, 26)),\n",
    "    ('scipy',   'scipy',      'scipy>=1.12.0',          (1, 12)),\n",
    "    ('ortools', 'ortools',    'ortools>=9.11.0',        (9, 11)),\n",
    "    ('egglog',  'egglog',     'egglog>=14.0.0',         (14, 0)),\n",
    "    ('pysat',   'python-sat', 'python-sat>=1.8.dev13',  None),\n",
    "]\n",
    "if shutil.which('nvidia-smi') or os.path.exists('/dev/nvidia0'):\n",
    "    REQ_SPECS.append(('cupy', 'cupy-cuda12x', 'cupy-cuda12x>=13.0.0', None))\n",
    "\n",
    "missing = []\n",
    "for mod_n, dist_n, pip_spec, min_t in REQ_SPECS:\n",
    "    if importlib.util.find_spec(mod_n) is None or (min_t is not None and _ver_lt(dist_n, min_t)):\n",
    "        missing.append(pip_spec)\n",
    "\n",
    "print('Required packages to install/upgrade:', missing)\n",
    "if missing:\n",
    "    if os.path.isdir(WHEELS_DIR):\n",
    "        cmd = [sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', WHEELS_DIR] + missing\n",
    "    else:\n",
    "        cmd = [sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary'] + missing\n",
    "    print('Running:', ' '.join(cmd))\n",
    "    _stream_run(cmd, check=True)\n",
    "\n",
    "if not os.path.isdir(WHEELS_DIR):\n",
    "    opt_missing = [s for m, s in (('z3', 'z3-solver>=4.13.0'), ('gmpy2', 'gmpy2>=2.2.0')) if importlib.util.find_spec(m) is None]\n",
    "    if opt_missing:\n",
    "        _stream_run([sys.executable, '-m', 'pip', 'install', '-q', '--prefer-binary'] + opt_missing, check=False)\n",
    "print('Dependency bootstrap complete.')\n",
])

# ---------------------------------------------------------------------------
# Cell 3 — env & GPU probe (runs nvidia-smi + submit.py --check-env --require-gpu)
# ---------------------------------------------------------------------------
env_probe = code_cell([
    "import glob, os, shutil, subprocess, sys\n",
    *_STREAM_HELPER,
    "if not os.environ.get('CUDA_PATH'):\n",
    "    for _cp_dir in ['/usr/local/cuda'] + sorted(glob.glob('/usr/local/cuda-*'), reverse=True):\n",
    "        if os.path.isdir(_cp_dir):\n",
    "            os.environ['CUDA_PATH'] = _cp_dir; os.environ['CUDA_HOME'] = _cp_dir; break\n",
    "print('CPUs available:', os.cpu_count(), '| CUDA_PATH:', os.environ.get('CUDA_PATH'))\n",
    "if os.path.exists('/kaggle/input'):\n",
    "    print('Input dirs:', os.listdir('/kaggle/input'))\n",
    "if shutil.which('nvidia-smi'):\n",
    "    _stream_run(['nvidia-smi'], check=False)\n",
    "assert os.path.exists('submit.py'), 'Run Cell 1 first to extract submit.py'\n",
    "_stream_run([sys.executable, '-u', 'submit.py', '--check-env', '--require-gpu'], check=True)\n",
])

# ---------------------------------------------------------------------------
# Cell 4 — run solver
# On Linux/Kaggle, 4 CPU workers (`--cores`) share 1x CoW Host RAM (`MAP_SHARED`
# Universal U + Tree-GBM pre-audits) while feeding 2 dedicated GPU Server daemons
# (GPU 0 & GPU 1), keeping all CPU cores and both T4 GPUs continuously active.
# Set ARCHIVE if continuing iteratively from a prior best submission CSV.
# Set DEBUG=True to print live tracebacks, NVRTC compile logs, and stage timings.
# ---------------------------------------------------------------------------
run_cell_src = [
    "import glob, os, subprocess, sys, time\n",
    "\n",
    *_STREAM_HELPER,
    "if not os.environ.get('CUDA_PATH'):\n",
    "    for _cp_dir in ['/usr/local/cuda'] + sorted(glob.glob('/usr/local/cuda-*'), reverse=True):\n",
    "        if os.path.isdir(_cp_dir):\n",
    "            os.environ['CUDA_PATH'] = _cp_dir; os.environ['CUDA_HOME'] = _cp_dir; break\n",
    "_t0 = time.monotonic()\n",
    "PUZZLE_CANDIDATES = [\n",
    "    '/kaggle/input/santa-2026/puzzles.csv',\n",
    "    '/kaggle/input/santa-2026-the-elf-calculator/puzzles.csv',\n",
    "    '/content/puzzles.csv',\n",
    "    '/content/data/puzzles.csv',\n",
    "    'data/puzzles.csv',\n",
    "    'puzzles.csv',\n",
    "] + glob.glob('/kaggle/input/**/puzzles.csv', recursive=True)\n",
    "PUZZLES  = next((p for p in PUZZLE_CANDIDATES if os.path.exists(p)), None)\n",
    "assert PUZZLES is not None, f'puzzles.csv not found in {PUZZLE_CANDIDATES}'\n",
    "OUT      = '/kaggle/working/submission.csv' if os.path.isdir('/kaggle/working') else ('/content/submission.csv' if os.path.isdir('/content') else 'submission.csv')\n",
    "ARCHIVE  = None   # Optional path to prior submission.csv for monotonic --archive multi-pass polish\n",
    "RESUME_FROM = None  # Optional path to completed 1,000p submission.csv to skip Pass 1 into Pass 2\n",
    "TOTAL_BUDGET_MIN = 520  # 520 min (~8.7h) leaves ~20m margin inside Kaggle 9h (540m) for Final Replay Gate\n",
    "PASS2A_FRAC = 0.53  # Fraction of Pass-2 time on RB-SMitM v2 (Pass 2A) vs GPU-CONE-LNS (Pass 2B)\n",
    "CORES    = (os.cpu_count() or 4) if os.name != 'nt' else 1  # All host CPUs (4x CoW workers) + Dual-T4 GPU Server Pool\n",
    "SA_TIME  = 0.8    # Pass-1 Stage 1D <=2.5s cap; Pass-2 deep polishing budget per window\n",
    "N_STARTS = 3      # MiM random restarts for tiny puzzles\n",
    "DEBUG    = False  # Flip to True for structured per-stage tracebacks and CUDA NVRTC telemetry\n",
    "\n",
    "os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)\n",
    "print(f'Puzzles: {PUZZLES} | Out: {OUT} | Cores: {CORES} | SA budget: {SA_TIME}s/puzzle | debug={DEBUG}')\n",
    "\n",
    "cmd = [\n",
    "    sys.executable, '-u', 'submit.py',\n",
    "    '--puzzles',  PUZZLES,\n",
    "    '--out',      OUT,\n",
    "    '--cores',    str(CORES),\n",
    "    '--ram-gb',   'auto',\n",
    "    '--sa-time',  str(SA_TIME),\n",
    "    '--n-starts', str(N_STARTS),\n",
    "    '--total-budget-min', str(TOTAL_BUDGET_MIN),\n",
    "    '--pass2a-frac', str(PASS2A_FRAC),\n",
    "    '--strict-deps',\n",
    "    '--require-gpu',\n",
    "    '--profile-stages',\n",
    "    '--verify',\n",
    "]\n",
    "if DEBUG:\n",
    "    cmd += ['--debug']\n",
    "if ARCHIVE and os.path.exists(ARCHIVE):\n",
    "    cmd += ['--archive', ARCHIVE]\n",
    "if RESUME_FROM and os.path.exists(RESUME_FROM):\n",
    "    cmd += ['--resume-from', RESUME_FROM]\n",
    "rc = _stream_run(cmd, check=False)\n",
    "\n",
    "print(f'Wall time: {time.monotonic() - _t0:.1f}s | Return code: {rc}')\n",
    "if rc != 0:\n",
    "    raise RuntimeError(f'Solver failed with exit code {rc}')\n",
]
run_cell = code_cell(run_cell_src)

# ---------------------------------------------------------------------------
# Cell 5 — sanity preview
# ---------------------------------------------------------------------------
preview_cell = code_cell([
    "import json, os, pandas as pd\n",
    "_out = '/kaggle/working/submission.csv' if os.path.exists('/kaggle/working/submission.csv') else ('/content/submission.csv' if os.path.exists('/content/submission.csv') else 'submission.csv')\n",
    "sub = pd.read_csv(_out)\n",
    "print('Submission:', _out, '| Rows:', len(sub), '| Columns:', list(sub.columns))\n",
    "print(sub.head(3))\n",
    "total = sub['program'].apply(lambda x: len(json.loads(x))).sum()\n",
    "print(f'Total instructions: {total:,}')\n",
])

# ---------------------------------------------------------------------------
# Assemble notebook
# ---------------------------------------------------------------------------
nb = {
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
    "cells": [
        md_cell(
            "# Santa 2026 — The Elf Calculator\n\n"
            "**Architecture:** 4-Core CoW CPU Pool + Dual Dedicated Persistent T4 GPU Servers (`GPU 0 + GPU 1`) running Dense Low-Cost Joins + Bidirectional 1/2-Hop Target-Cone Hash Table (`H_back >< D_fwd`) + Saddle-MST Pruning (`F_keep -> T_worst`) + `MAP_SHARED` Host-RAM Universal Dictionary + Rust `egglog` E-Graph Saturation + `OR-Tools` CP-SAT + C++17 `SetWalk` & `Slack-SA` (`--require-gpu`).\n\n"
            "**How to use:**\n"
            "1. Run **Cell 1** (writes `submit.py` verbatim, SHA-256 verified)\n"
            "2. Run **Cell 2** (installs `ortools`, `egglog`, `python-sat`, `cupy-cuda12x` online or via `/kaggle/input/santa2026-wheels` offline)\n"
            "3. Run **Cell 3** (environment check: `nvidia-smi` + `submit.py --check-env --require-gpu` verifying GPUs, NVRTC kernels, OpenMP `g++`, and solvers)\n"
            "4. Run **Cell 4** (solves all 1,000 puzzles cleanly on Dual T4s + logs GPU/RAM telemetry -> `submission.csv`)\n"
            "5. Run **Cell 5** (sanity preview)\n"
        ),
        code_cell(writefile_cell_lines),
        deps_cell,
        env_probe,
        run_cell,
        preview_cell,
    ],
}

os.makedirs(os.path.dirname(OUT_NB), exist_ok=True)
with open(OUT_NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

nb_size_bytes = os.path.getsize(OUT_NB)
nb_size_kb = nb_size_bytes / 1024
print(f"Written: {OUT_NB}  ({nb_size_kb:.1f} KB, {nb_size_bytes:,} bytes)")
print(f"  Solver source lines compressed: {solver_lines_count} -> {len(compressed_b64):,} b64 chars")
print(f"  Total notebook cells: {len(nb['cells'])}")
assert nb_size_bytes < 1_000_000, f"Notebook exceeds Kaggle 1 MB source limit: {nb_size_bytes:,} bytes"
