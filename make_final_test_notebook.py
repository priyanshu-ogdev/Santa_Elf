"""Build the clean multi-cell Final Testing & Submission Kaggle notebook (< 1 MB)."""

from __future__ import annotations

import base64
import hashlib
import json
import lzma
import os
import textwrap

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUBMIT_PATH = os.path.join(BASE_DIR, "submit.py")
SUITE_PATH = os.path.join(BASE_DIR, "ablation_suite.py")
OUT_NB_PATH = os.path.join(BASE_DIR, "submissions", "kaggle_final_test.ipynb")


def _encode_lzma_b64(path: str) -> tuple[str, str, int]:
    """Read UTF-8 source, compute SHA-256 + byte length, and return LZMA+base64 payload."""
    with open(path, "rb") as f:
        raw = f.read()
    comp = lzma.compress(raw, preset=9)
    b64 = base64.b64encode(comp).decode("ascii")
    sha = hashlib.sha256(raw).hexdigest()
    return b64, sha, len(raw)


def _md_cell(text: str) -> dict:
    lines = text.splitlines(keepends=True)
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def _code_cell(code: str) -> dict:
    lines = code.splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build() -> str:
    """Assemble and validate submissions/kaggle_final_test.ipynb (< 1 MB Kaggle limit)."""
    if not os.path.exists(SUBMIT_PATH):
        raise FileNotFoundError(f"Missing {SUBMIT_PATH}; run build_submit.py first")
    if not os.path.exists(SUITE_PATH):
        raise FileNotFoundError(f"Missing {SUITE_PATH}")

    sub_b64, sub_sha, sub_len = _encode_lzma_b64(SUBMIT_PATH)
    ste_b64, ste_sha, ste_len = _encode_lzma_b64(SUITE_PATH)

    sub_chunks = textwrap.wrap(sub_b64, 120)
    ste_chunks = textwrap.wrap(ste_b64, 120)

    c_intro = _md_cell(
        "# Santa 2026 — Final Testing, All-Family Benchmark & Submission Notebook (`SANTA-100K`)\n\n"
        "This notebook tests the full `SANTA-100K` solver stack across **all 5 puzzle families** "
        "(`independent`, `mixed`, `shared`, `multiplicative`, `tiny`), **all 4 structural classes** "
        "(`TINY`, `SMOOTH`, `CLUSTERED`, `GENERIC`), **all 5 bit-width tiers** "
        "(`<=12b`, `13..32b`, `33..45b`, `46..53b`, `54..64b`), and **1 / 2 / 3+ seed regimes**, "
        "verifies every generated program with strict `verify_program` + `replay_submission` gates, "
        "and supports full 1,000-puzzle `submission.csv` generation and verification.\n\n"
        "### Workflow\n"
        "1. **Cell 1** — Unpack `submit.py` + `ablation_suite.py` (LZMA + SHA-256 verified)\n"
        "2. **Cell 2** — Install / verify solver dependencies (`ortools`, `egglog`, `python-sat`, `cupy-cuda12x`)\n"
        "3. **Cell 3** — Hardware, Dual-T4 GPU NVRTC & OpenMP C++17 preflight check\n"
        "4. **Cell 4** — Stratified selection (`--phase select --mode final_test`) & coverage gate\n"
        "5. **Cell 5** — Run benchmark phases (`algorithms`, `pipeline` on `P5_SANTA100K_PASS1` + `P6_SANTA100K_PASS2_10M`, `analyze`) + strict solution audit\n"
        "6. **Cell 6** — Display Per-Family / Per-Tier / Per-Class solution matrix & diagnostic plots\n"
        "7. **Cell 7** — Optional Full 1,000-puzzle `/kaggle/working/submission.csv` solve & full solution verification (`RUN_FULL_SUBMISSION = True`)\n"
    )

    c_unpack = _code_cell(
        "import base64, hashlib, lzma, os\n"
        "\n"
        "_WORKDIR = '/kaggle/working' if os.path.isdir('/kaggle/working') else ('/content' if os.path.isdir('/content') else os.getcwd())\n"
        "os.chdir(_WORKDIR)\n"
        "\n"
        "_SUB_B64 = (\n"
        + "".join(f"    {line!r}\n" for line in sub_chunks)
        + ")\n"
        "_STE_B64 = (\n"
        + "".join(f"    {line!r}\n" for line in ste_chunks)
        + ")\n"
        "\n"
        f"_EXPECTED = {{\n"
        f"    'submit.py': (_SUB_B64, {sub_sha!r}, {sub_len}),\n"
        f"    'ablation_suite.py': (_STE_B64, {ste_sha!r}, {ste_len}),\n"
        f"}}\n"
        "\n"
        "for fname, (b64_data, exp_sha, exp_len) in _EXPECTED.items():\n"
        "    raw = lzma.decompress(base64.b64decode(b64_data))\n"
        "    got_sha = hashlib.sha256(raw).hexdigest()\n"
        "    assert len(raw) == exp_len and got_sha == exp_sha, f'Checksum mismatch for {fname}: {len(raw)} vs {exp_len}, {got_sha} vs {exp_sha}'\n"
        "    with open(fname, 'wb') as f:\n"
        "        f.write(raw)\n"
        "    print(f'Unpacked {fname}: {len(raw):,} bytes (sha256={got_sha[:12]}...) OK')\n"
    )

    c_deps = _code_cell(
        "import glob, importlib.util, os, subprocess, sys\n"
        "\n"
        "WHEEL_DIRS = ['/kaggle/input/santa2026-wheels'] + glob.glob('/kaggle/input/*wheels*')\n"
        "PKGS = [\n"
        "    ('ortools', 'ortools'),\n"
        "    ('egglog', 'egglog'),\n"
        "    ('pysat', 'python-sat'),\n"
        "    ('cupy', 'cupy-cuda12x'),\n"
        "]\n"
        "missing = [pip_name for mod_name, pip_name in PKGS if importlib.util.find_spec(mod_name) is None]\n"
        "if missing:\n"
        "    wheel_dir = next((d for d in WHEEL_DIRS if os.path.isdir(d)), None)\n"
        "    cmd = [sys.executable, '-m', 'pip', 'install', '-q']\n"
        "    if wheel_dir:\n"
        "        cmd += ['--no-index', '--find-links', wheel_dir]\n"
        "    cmd += missing\n"
        "    print('Installing missing packages:', missing, 'from', wheel_dir or 'PyPI')\n"
        "    subprocess.run(cmd, check=True)\n"
        "for mod_name, pip_name in PKGS:\n"
        "    assert importlib.util.find_spec(mod_name) is not None, f'Missing required package: {pip_name}'\n"
        "print('All required packages available:', [p for _, p in PKGS])\n"
    )

    c_env = _code_cell(
        "import glob, os, shutil, subprocess, sys\n"
        "\n"
        "os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'\n"
        "os.environ['OMP_NUM_THREADS'] = '1'\n"
        "os.environ['OPENBLAS_NUM_THREADS'] = '1'\n"
        "os.environ['MKL_NUM_THREADS'] = '1'\n"
        "os.environ['PYTHONUNBUFFERED'] = '1'\n"
        "if not os.environ.get('CUDA_PATH'):\n"
        "    for cp_dir in ['/usr/local/cuda'] + sorted(glob.glob('/usr/local/cuda-*'), reverse=True):\n"
        "        if os.path.isdir(cp_dir):\n"
        "            os.environ['CUDA_PATH'] = cp_dir\n"
        "            os.environ['CUDA_HOME'] = cp_dir\n"
        "            break\n"
        "\n"
        "if shutil.which('nvidia-smi'):\n"
        "    subprocess.run(['nvidia-smi'], check=False)\n"
        "subprocess.run([sys.executable, '-u', 'submit.py', '--check-env', '--require-gpu'], check=True)\n"
        "subprocess.run([sys.executable, '-u', 'ablation_suite.py', '--check-env', '--require-gpu'], check=True)\n"
    )

    c_select = _code_cell(
        "import glob, json, os, subprocess, sys\n"
        "\n"
        "TEST_MODE = 'final_test'  # 'final_test' (16p all-families/types) | 'fast_audit' (10p) | 'deep' (24p)\n"
        "PUZZLES_FILTER = ''       # Optional comma-separated filter, e.g. 'scored_0255,scored_0934,scored_0433' for <2.5m smoke gate\n"
        "PRESETS_TO_RUN = ['P5_SANTA100K_PASS1', 'P6_SANTA100K_PASS2_10M']\n"
        "PASS2_BENCH_MIN = 5.0     # Pass-2 GPU closer duration (minutes) on benchmark suite for P6\n"
        "RUN_PHASE_A_ABLATION = True  # Set False to skip Phase A per-algo matrix and run P5+P6 end-to-end check (~6-9m)\n"
        "U_CAP = 0                 # 0 -> balanced auto Host RAM Universal U\n"
        "\n"
        "PUZZLE_CANDIDATES = [\n"
        "    '/kaggle/input/santa-2026/puzzles.csv',\n"
        "    '/kaggle/input/santa-2026-the-elf-calculator/puzzles.csv',\n"
        "    '/content/puzzles.csv',\n"
        "    '/content/data/puzzles.csv',\n"
        "    'data/puzzles.csv',\n"
        "    'puzzles.csv',\n"
        "] + sorted(glob.glob('/kaggle/input/**/puzzles.csv', recursive=True))\n"
        "PUZZLES_PATH = next((p for p in PUZZLE_CANDIDATES if os.path.exists(p)), None)\n"
        "assert PUZZLES_PATH is not None, f'puzzles.csv not found in {PUZZLE_CANDIDATES}'\n"
        "\n"
        "BENCH_DIR = os.path.abspath('final_test_run')\n"
        "os.makedirs(BENCH_DIR, exist_ok=True)\n"
        "cfg = {\n"
        "    'mode': TEST_MODE,\n"
        "    'puzzles_filter': PUZZLES_FILTER or None,\n"
        "    'u_cap': U_CAP,\n"
        "    'puzzles_path': PUZZLES_PATH,\n"
        "    'pass2_budget_min': PASS2_BENCH_MIN,\n"
        "    'run_phase_a_ablation': RUN_PHASE_A_ABLATION,\n"
        "    'presets': PRESETS_TO_RUN,\n"
        "}\n"
        "with open(os.path.join(BENCH_DIR, 'ablation_cfg.json'), 'w', encoding='utf-8') as f:\n"
        "    json.dump(cfg, f, indent=2)\n"
        "\n"
        "_sel_cmd = [sys.executable, '-u', 'ablation_suite.py', '--phase', 'select', '--mode', TEST_MODE, '--puzzles', PUZZLES_PATH, '--workdir', BENCH_DIR]\n"
        "if PUZZLES_FILTER:\n"
        "    _sel_cmd += ['--puzzles-filter', PUZZLES_FILTER]\n"
        "subprocess.run(_sel_cmd, check=True)\n"
        "meta = json.load(open(os.path.join(BENCH_DIR, 'bench_meta.json'), encoding='utf-8'))\n"
        "cov = meta['coverage_check']\n"
        "print('\\nVerified Coverage Matrix:', json.dumps(cov, indent=2))\n"
        "if not PUZZLES_FILTER:\n"
        "    assert cov['all_families_covered'], f\"Missing families: {cov}\"\n"
        "    assert cov['all_cls_covered'], f\"Missing classes: {cov}\"\n"
        "    assert cov['all_fine_tiers_covered'], f\"Missing bit tiers: {cov}\"\n"
    )

    c_run = _code_cell(
        "import glob, json, os, shutil, subprocess, sys, time\n"
        "\n"
        "os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')\n"
        "os.environ.setdefault('OMP_NUM_THREADS', '1')\n"
        "os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')\n"
        "os.environ.setdefault('MKL_NUM_THREADS', '1')\n"
        "os.environ.setdefault('PYTHONUNBUFFERED', '1')\n"
        "BENCH_DIR = globals().get('BENCH_DIR', os.path.abspath('final_test_run'))\n"
        "_cfg_p = os.path.join(BENCH_DIR, 'ablation_cfg.json')\n"
        "_cfg_disk = json.load(open(_cfg_p, encoding='utf-8')) if os.path.exists(_cfg_p) else {}\n"
        "PRESETS_TO_RUN = globals().get('PRESETS_TO_RUN', _cfg_disk.get('presets', ['P5_SANTA100K_PASS1', 'P6_SANTA100K_PASS2_10M']))\n"
        "PASS2_BENCH_MIN = globals().get('PASS2_BENCH_MIN', _cfg_disk.get('pass2_budget_min', 5.0))\n"
        "RUN_PHASE_A_ABLATION = globals().get('RUN_PHASE_A_ABLATION', _cfg_disk.get('run_phase_a_ablation', True))\n"
        "\n"
        "t0 = time.monotonic()\n"
        "\n"
        "def _run_stream(cmd):\n"
        "    print('>>>', ' '.join(cmd), flush=True)\n"
        "    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "    assert proc.stdout is not None\n"
        "    for line in proc.stdout:\n"
        "        print(line, end='', flush=True)\n"
        "    rc = proc.wait()\n"
        "    if rc != 0:\n"
        "        raise RuntimeError(f'Command failed ({rc}): {cmd}')\n"
        "\n"
        "if RUN_PHASE_A_ABLATION:\n"
        "    _run_stream([sys.executable, '-u', 'ablation_suite.py', '--phase', 'algorithms', '--workdir', BENCH_DIR])\n"
        "\n"
        "for preset in PRESETS_TO_RUN:\n"
        "    cmd_p = [sys.executable, '-u', 'ablation_suite.py', '--phase', 'pipeline', '--preset', preset, '--workdir', BENCH_DIR]\n"
        "    if preset == 'P6_SANTA100K_PASS2_10M':\n"
        "        cmd_p += ['--pass2-min', str(PASS2_BENCH_MIN)]\n"
        "    _run_stream(cmd_p)\n"
        "\n"
        "_run_stream([sys.executable, '-u', 'ablation_suite.py', '--phase', 'analyze', '--workdir', BENCH_DIR])\n"
        "\n"
        "# Keep verified best benchmark submission ready for inspection\n"
        "best_sub_src = None\n"
        "best_ops = 10**12\n"
        "for preset in PRESETS_TO_RUN:\n"
        "    vjson = os.path.join(BENCH_DIR, f'verify_{preset}_summary.json')\n"
        "    assert os.path.exists(vjson), f'Missing verification summary {vjson}'\n"
        "    vd = json.load(open(vjson, encoding='utf-8'))\n"
        "    assert vd['all_passed'], f'Verification failed for {preset}: {vd}'\n"
        "    if vd['total_ops'] < best_ops:\n"
        "        best_ops = vd['total_ops']\n"
        "        best_sub_src = os.path.join(BENCH_DIR, f'pipe_{preset}_sub.csv')\n"
        "if best_sub_src and os.path.exists(best_sub_src):\n"
        "    shutil.copy2(best_sub_src, os.path.join(BENCH_DIR, 'submission_benchmark_verified.csv'))\n"
        "print(f'\\nAll benchmark phases & solution checks PASSED in {(time.monotonic() - t0) / 60.0:.1f} min | Best ops={best_ops:,}', flush=True)\n"
    )

    c_display = _code_cell(
        "import glob, json, os\n"
        "import pandas as pd\n"
        "\n"
        "BENCH_DIR = globals().get('BENCH_DIR', os.path.abspath('final_test_run'))\n"
        "_cfg_p = os.path.join(BENCH_DIR, 'ablation_cfg.json')\n"
        "_cfg_disk = json.load(open(_cfg_p, encoding='utf-8')) if os.path.exists(_cfg_p) else {}\n"
        "PRESETS_TO_RUN = globals().get('PRESETS_TO_RUN', _cfg_disk.get('presets', ['P5_SANTA100K_PASS1', 'P6_SANTA100K_PASS2_10M']))\n"
        "\n"
        "for preset in PRESETS_TO_RUN:\n"
        "    vj = os.path.join(BENCH_DIR, f'verify_{preset}_summary.json')\n"
        "    vr = os.path.join(BENCH_DIR, f'verify_{preset}_report.csv')\n"
        "    vd = json.load(open(vj, encoding='utf-8'))\n"
        "    print('=' * 90)\n"
        "    print(f\"SOLUTION AUDIT [{preset}] | Valid={vd['valid_count']}/{vd['n_puzzles']} | TotalOps={vd['total_ops']:,} | Replay={vd['replay_ops']:,} | vsBin={vd['vs_bin_pct']}% | Spills={vd['total_spills']} | PASS={vd['all_passed']}\")\n"
        "    print('By Family:', pd.DataFrame(vd['by_family']).T[['n', 'valid', 'ops', 'bin_ops', 'vs_bin_pct', 'spills', 'pass']].to_string())\n"
        "    print('\\nBy Fine Bit-Tier:', pd.DataFrame(vd['by_fine_tier']).T[['n', 'valid', 'ops', 'bin_ops', 'vs_bin_pct', 'spills', 'pass']].to_string())\n"
        "    print('\\nBy Classify Type:', pd.DataFrame(vd['by_cls']).T[['n', 'valid', 'ops', 'bin_ops', 'vs_bin_pct', 'spills', 'pass']].to_string())\n"
        "    print('\\nPer-Puzzle Solution Verification Table:')\n"
        "    df_r = pd.read_csv(vr)\n"
        "    print(df_r[['id', 'family', 'cls_label', 'fine_tier', 'n_seeds', 'max_bits', 'vl_ratio', 'valid', 'ops', 'spills', 'bin_len', 'pct_vs_bin', 'winner']].to_string(index=False))\n"
        "\n"
        "try:\n"
        "    from IPython.display import Image, display\n"
        "    for png_p in sorted(glob.glob(os.path.join(BENCH_DIR, 'plots', '*.png'))):\n"
        "        print('Plot:', png_p)\n"
        "        display(Image(filename=png_p))\n"
        "except Exception as exc_disp:\n"
        "    print('Plot display skipped:', exc_disp)\n"
    )

    c_submit = _code_cell(
        "import glob, json, os, subprocess, sys\n"
        "\n"
        "BENCH_DIR = globals().get('BENCH_DIR', os.path.abspath('final_test_run'))\n"
        "_cfg_p = os.path.join(BENCH_DIR, 'ablation_cfg.json')\n"
        "_cfg_disk = json.load(open(_cfg_p, encoding='utf-8')) if os.path.exists(_cfg_p) else {}\n"
        "PUZZLES_PATH = globals().get('PUZZLES_PATH', _cfg_disk.get('puzzles_path'))\n"
        "if not PUZZLES_PATH:\n"
        "    _cands = ['/kaggle/input/santa-2026/puzzles.csv', '/kaggle/input/santa-2026-the-elf-calculator/puzzles.csv', 'data/puzzles.csv', 'puzzles.csv'] + sorted(glob.glob('/kaggle/input/**/puzzles.csv', recursive=True))\n"
        "    PUZZLES_PATH = next((p for p in _cands if os.path.exists(p)), None)\n"
        "assert PUZZLES_PATH, 'puzzles.csv not found'\n"
        "\n"
        "RUN_FULL_SUBMISSION = False  # Set True to solve all 1,000 puzzles -> /kaggle/working/submission.csv + verify all 1,000 rows\n"
        "OUT_SUB_CSV = '/kaggle/working/submission.csv' if os.path.isdir('/kaggle/working') else 'submission.csv'\n"
        "TOTAL_BUDGET_MIN = 520\n"
        "PASS2A_FRAC = 0.53\n"
        "ARCHIVE = None       # Optional prior submission CSV\n"
        "RESUME_FROM = None   # Optional completed 1,000p submission CSV to jump straight to Pass 2\n"
        "\n"
        "if RUN_FULL_SUBMISSION:\n"
        "    cores = (os.cpu_count() or 4) if os.name != 'nt' else 1\n"
        "    cmd_full = [\n"
        "        sys.executable, '-u', 'submit.py',\n"
        "        '--puzzles', PUZZLES_PATH,\n"
        "        '--out', OUT_SUB_CSV,\n"
        "        '--cores', str(cores),\n"
        "        '--ram-gb', 'auto',\n"
        "        '--sa-time', '0.8',\n"
        "        '--n-starts', '3',\n"
        "        '--total-budget-min', str(TOTAL_BUDGET_MIN),\n"
        "        '--pass2a-frac', str(PASS2A_FRAC),\n"
        "        '--strict-deps',\n"
        "        '--require-gpu',\n"
        "        '--profile-stages',\n"
        "        '--verify',\n"
        "    ]\n"
        "    if ARCHIVE and os.path.exists(ARCHIVE):\n"
        "        cmd_full += ['--archive', ARCHIVE]\n"
        "    if RESUME_FROM and os.path.exists(RESUME_FROM):\n"
        "        cmd_full += ['--resume-from', RESUME_FROM]\n"
        "    proc = subprocess.Popen(cmd_full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "    assert proc.stdout is not None\n"
        "    for line in proc.stdout:\n"
        "        print(line, end='', flush=True)\n"
        "    rc = proc.wait()\n"
        "    assert rc == 0, f'Full submission solve failed with exit code {rc}'\n"
        "\n"
        "if os.path.exists(OUT_SUB_CSV):\n"
        "    print('\\nRunning full solution verification gate across all 1,000 puzzles on', OUT_SUB_CSV)\n"
        "    subprocess.run(\n"
        "        [sys.executable, '-u', 'ablation_suite.py', '--phase', 'verify', '--puzzles', PUZZLES_PATH, '--sub-csv', OUT_SUB_CSV, '--workdir', BENCH_DIR],\n"
        "        check=True,\n"
        "    )\n"
        "    vs = json.load(open(os.path.join(BENCH_DIR, 'verify_custom_summary.json'), encoding='utf-8'))\n"
        "    assert vs['all_passed'], f'Full submission verification FAILED: {vs}'\n"
        "    print(f\"FULL SUBMISSION VERIFIED: {vs['valid_count']}/{vs['n_puzzles']} PASS | ops={vs['total_ops']:,} | spills={vs['total_spills']}\")\n"
        "else:\n"
        "    print('Full 1,000-puzzle solve skipped (RUN_FULL_SUBMISSION=False). Verified benchmark submission is at:', os.path.join(BENCH_DIR, 'submission_benchmark_verified.csv'))\n"
    )

    nb = {
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": [c_intro, c_unpack, c_deps, c_env, c_select, c_run, c_display, c_submit],
    }

    os.makedirs(os.path.dirname(OUT_NB_PATH), exist_ok=True)
    with open(OUT_NB_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    nb_bytes = os.path.getsize(OUT_NB_PATH)
    print(f"Built {OUT_NB_PATH}: {nb_bytes / 1024:.1f} KB ({nb_bytes:,} bytes), {len(nb['cells'])} cells")
    assert nb_bytes < 1_000_000, f"Notebook exceeds 1 MB Kaggle limit: {nb_bytes:,} bytes"
    return OUT_NB_PATH


if __name__ == "__main__":
    build()
