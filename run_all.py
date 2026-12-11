#!/usr/bin/env python3
"""Reproduce the whole analysis end to end, in order.

Runs every step of the project pipeline against the source .h5ad file,
so a fresh checkout can rebuild all results with one command. Each step
is a script in scripts/, run with the same Python interpreter as this
driver. The run stops at the first step that fails.

Steps:
  1. inspect_dataset.py — step 1: what the file holds (shape, labels,
     doses, replicates, raw counts vs normalized)
  2. analyze_h5ad.py — exploratory summary: annotation counts, most
     prevalent and most variable genes, cells per condition, thin
     conditions, plus the master drug list
  3. qc_cells.py — per-cell quality numbers for all cells, with
     mitochondrial thresholds derived from the untreated vehicle cells
     per cell line, compared along drugged vs vehicle and line vs line
  4. normalize_cells.py — normalize the kept cells only (total-count
     scaling to 10,000 plus log1p) and save the intermediate table;
     averaging across conditions is a later step, not done here
  5. average_conditions.py — average the normalized cells within each
     condition (cell line x drug x dose) into one profile per condition,
     and subtract the same-line vehicle mean to give the log fold change
     response table

Usage:
    .venv/bin/python run_all.py
    .venv/bin/python run_all.py --data data/sciplex3.h5ad
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    (
        "Inspect the dataset",
        "scripts/pipeline/inspect_dataset.py",
        ["{data}"],
    ),
    (
        "Exploratory summary and master drug list",
        "scripts/pipeline/analyze_h5ad.py",
        ["{data}"],
    ),
    (
        "Cell quality control",
        "scripts/pipeline/qc_cells.py",
        ["{data}"],
    ),
    (
        "Normalize kept cells",
        "scripts/pipeline/normalize_cells.py",
        ["{data}"],
    ),
    (
        "Average conditions and remove vehicle baseline",
        "scripts/pipeline/average_conditions.py",
        ["results/normalized/normalized.h5ad"],
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "sciplex3.h5ad",
        help="Path to the source .h5ad file (default: %(default)s)",
    )
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"Data file does not exist: {args.data}")

    started = time.time()
    for i, (title, script, argv) in enumerate(STEPS, start=1):
        script_path = ROOT / script
        if not script_path.is_file():
            print(f"Step {i} ({title}): missing script {script_path}", file=sys.stderr)
            sys.exit(1)
        cmd = [sys.executable, str(script_path)] + [
            a.format(data=str(args.data)) for a in argv
        ]
        print(f"\n=== Step {i}/{len(STEPS)}: {title} ===", flush=True)
        print(f"$ {' '.join(cmd)}", flush=True)
        step_started = time.time()
        result = subprocess.run(cmd, cwd=ROOT)
        print(f"--- step {i} took {time.time() - step_started:.1f}s ---", flush=True)
        if result.returncode != 0:
            print(
                f"Step {i} ({title}) failed with exit code {result.returncode}; stopping.",
                file=sys.stderr,
            )
            sys.exit(result.returncode)

    print(f"\nAll {len(STEPS)} steps finished in {time.time() - started:.1f}s.")


if __name__ == "__main__":
    main()
