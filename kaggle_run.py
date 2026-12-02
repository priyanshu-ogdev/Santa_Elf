"""
Santa 2026 — Kaggle submission notebook (run as script on Kaggle)

Upload this file + submit.py to a Kaggle notebook.
OR: paste submit.py into a single notebook cell and run it.

Kaggle data paths:
  /kaggle/input/santa-2026/puzzles.csv
  /kaggle/input/santa-2026/practice_puzzles.csv
  /kaggle/input/santa-2026/sample_submission.csv

Output:
  /kaggle/working/submission.csv

Usage on Kaggle:
  !python -u submit.py --puzzles /kaggle/input/santa-2026/puzzles.csv \
                       --out /kaggle/working/submission.csv \
                       --cores 4 --ram-gb auto --sa-time 0.0 --verify
"""
import os
import subprocess
import sys

PUZZLES = "/kaggle/input/santa-2026/puzzles.csv"
OUT = "/kaggle/working/submission.csv"
ARCHIVE = os.environ.get("SANTA_ARCHIVE", "")
CORES = max(1, os.cpu_count() or 4)
SA_TIME = 0.6    # C++17 Slack-SA + Bit-Parallel Knockout + Hub-Cluster MITM2-LNS budget/puzzle (s)
N_STARTS = 3

os.makedirs(os.path.dirname(OUT), exist_ok=True)
cmd = [
    sys.executable, "-u", "submit.py",
    "--puzzles", PUZZLES,
    "--out", OUT,
    "--cores", str(CORES),
    "--ram-gb", "auto",
    "--sa-time", str(SA_TIME),
    "--n-starts", str(N_STARTS),
    "--strict-deps",
    "--profile-stages",
    "--verify",
]
if ARCHIVE and os.path.exists(ARCHIVE):
    cmd += ["--archive", ARCHIVE]

print("Running:", " ".join(cmd))
result = subprocess.run(cmd, check=True)
print(f"\nDone. Submission at: {OUT}")
print(f"File size: {os.path.getsize(OUT) / 1024:.1f} KB")
