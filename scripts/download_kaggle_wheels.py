"""
scripts/download_kaggle_wheels.py
Download Linux x86_64 wheels for offline Kaggle submissions (Internet OFF).

Usage:
    python scripts/download_kaggle_wheels.py --out kaggle_wheels --py 3.11
Then upload `kaggle_wheels/` as a Kaggle dataset (e.g. `santa2026-wheels`) and
run Cell 2 of `submissions/kaggle_notebook.ipynb`.
"""
import argparse
import os
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Download offline Kaggle wheels")
    parser.add_argument("--out", default="kaggle_wheels", help="Output directory for .whl files")
    parser.add_argument("--py", default="3.11", help="Target Kaggle Python version (e.g. 3.10, 3.11, 3.12)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    pkgs = [
        "numpy>=1.26.0",
        "scipy>=1.12.0",
        "ortools>=9.11.0",
        "egglog>=14.0.0",
        "python-sat>=1.8.dev13",
        "cupy-cuda12x>=13.0.0",
    ]
    cmd = [
        sys.executable, "-m", "pip", "download",
        "--dest", args.out,
        "--platform", "manylinux2014_x86_64",
        "--platform", "manylinux_2_17_x86_64",
        "--platform", "manylinux_2_28_x86_64",
        "--python-version", args.py,
        "--only-binary=:all:",
    ] + pkgs
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Downloaded Kaggle wheels to: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
