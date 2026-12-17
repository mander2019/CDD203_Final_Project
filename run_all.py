#!/usr/bin/env python3
"""Reproduce the whole project end to end, in order.

Runs the data-preparation pipeline and then every analysis step, so a
fresh checkout can rebuild all results with one command. Each step is a
script under scripts/, run with the same Python interpreter as this
driver. The run stops at the first step that fails.

Inputs in data/ (not committed to the repo):
  sciplex3.h5ad      sci-Plex 3 source file, 6.2 GB. Download it first;
                     see README, "Getting the data".
  drug_smiles.csv    PubChem SMILES per drug, for structure
                     fingerprints. Fetched from PubChem if missing,
                     once the master drug list exists (step 2).
  hallmark.gmt       MSigDB Hallmark gene sets (2024.1.Hs symbols).
                     Downloaded if missing.
  kegg_apoptosis.txt KEGG apoptosis pathway gene list (hsa04210).
                     Downloaded if missing.

Preparation (scripts/pipeline/):
  1. inspect_dataset.py — what the file holds (shape, labels, doses,
     replicates, raw counts vs normalized)
  2. analyze_h5ad.py — exploratory summary: annotation counts, most
     prevalent and most variable genes, cells per condition, thin
     conditions, plus the master drug list
  3. qc_cells.py — per-cell quality numbers for all cells, with
     mitochondrial thresholds derived from the untreated vehicle cells
     per cell line
  4. toxicity.py — dying fraction and cell yield by drug and dose,
     from the QC table alone; onset dose and TC50 per drug and line
  5. normalize_cells.py — normalize the kept cells only (total-count
     scaling to 10,000 plus log1p)
  6. average_conditions.py — average the normalized cells within each
     condition (cell line x drug x dose) and subtract the same-line
     vehicle mean to give the log fold change response table

Analysis (scripts/analysis/ and scripts/figures/):
  7. mechanism_classifier.py — predict pathway and target from the
     expression response and drug structure; also selects the 200 genes
     every later step uses
  8. cluster_conditions.py — cluster condition profiles; how response
     relates to cell line, pathway, target, and dose
  9. nn_all_doses.py — nearest-neighbour composition across all doses
 10. fig_pca_vehicle.py — PCA of mean expression, coloured by cell line
 11. explore_single_cell.py — Dacinostat in MCF7 at single-cell level;
     writes the per-cell response scores
 12. dose_response.py — Dacinostat response score across doses
 13. four_genes.py — four genes across the Dacinostat dose response
 14. kept_cells.py — kept cells across the Dacinostat dose response
 15. cluster_single_cells.py — single cells in toxic conditions; writes
     the cell assignments the dying-cell steps read
 16. dying_cell_de.py — differential expression, dying cells vs vehicle
 17. de_dying_by_drug.py — dying-cell profiles compared by drug
 18. de_gene_classes.py — dying-cell changes summarised by gene class
 19. mechanism_figures.py — mechanism slide figures, written into
     results/mechanism/

Usage:
    .venv/bin/python run_all.py
    .venv/bin/python run_all.py --data data/sciplex3.h5ad
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
USER_AGENT = "cdd203-final-project run_all.py"

# Small inputs downloaded verbatim if missing.
DOWNLOADS = {
    "hallmark.gmt": (
        "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/"
        "2024.1.Hs/h.all.v2024.1.Hs.symbols.gmt"
    ),
    "kegg_apoptosis.txt": "https://rest.kegg.jp/get/hsa04210",
}

# Salt and form suffixes stripped from drug names before querying
# PubChem, so the lookup finds the parent compound. Longest first.
SALT_SUFFIXES = [
    "sodium trihydrate",
    "sodium salt",
    "free base",
    "ditosylate",
    "mesylate",
    "tosylate",
    "citrate",
    "phosphate",
    "hydrochloride",
    "hydrobromide",
    "sulfate",
    "maleate",
    "fumarate",
    "tartrate",
    "besylate",
    "2hcl",
    "hcl",
    "hbr",
]

# (title, script, argv, cwd relative to ROOT or None for ROOT)
# "{data}" in argv is replaced with the --data path.
STEPS = [
    # Preparation
    (
        "Inspect the dataset",
        "scripts/pipeline/inspect_dataset.py",
        ["{data}"],
        None,
    ),
    (
        "Exploratory summary and master drug list",
        "scripts/pipeline/analyze_h5ad.py",
        ["{data}"],
        None,
    ),
    (
        "Cell quality control",
        "scripts/pipeline/qc_cells.py",
        ["{data}"],
        None,
    ),
    (
        "Toxicity by dose (dying fraction and cell yield)",
        "scripts/analysis/toxicity.py",
        [],
        None,
    ),
    (
        "Normalize kept cells",
        "scripts/pipeline/normalize_cells.py",
        ["{data}"],
        None,
    ),
    (
        "Average conditions and remove vehicle baseline",
        "scripts/pipeline/average_conditions.py",
        ["results/normalized/normalized.h5ad"],
        None,
    ),
    # Analysis
    (
        "Mechanism classifier",
        "scripts/analysis/mechanism_classifier.py",
        ["results/averaged/averaged.h5ad"],
        None,
    ),
    (
        "Cluster conditions",
        "scripts/analysis/cluster_conditions.py",
        [],
        None,
    ),
    (
        "Nearest neighbours across all doses",
        "scripts/analysis/nn_all_doses.py",
        [],
        None,
    ),
    (
        "PCA figure, mean expression by cell line",
        "scripts/figures/fig_pca_vehicle.py",
        [],
        None,
    ),
    (
        "Dacinostat single-cell exploration",
        "scripts/analysis/dacinostat/explore_single_cell.py",
        [],
        None,
    ),
    (
        "Dacinostat dose-response figure",
        "scripts/analysis/dacinostat/dose_response.py",
        [],
        None,
    ),
    (
        "Dacinostat four-genes figure",
        "scripts/analysis/dacinostat/four_genes.py",
        [],
        None,
    ),
    (
        "Dacinostat kept-cells figure",
        "scripts/analysis/dacinostat/kept_cells.py",
        [],
        None,
    ),
    (
        "Cluster single cells in toxic conditions",
        "scripts/analysis/cluster_single_cells.py",
        ["--raw", "{data}"],
        None,
    ),
    (
        "Dying-cell differential expression",
        "scripts/analysis/dying_cell_de.py",
        ["--raw", "{data}"],
        None,
    ),
    (
        "Dying-cell differential expression by drug",
        "scripts/analysis/de_dying_by_drug.py",
        ["--raw", "{data}"],
        None,
    ),
    (
        "Dying-cell gene classes",
        "scripts/analysis/de_gene_classes.py",
        [],
        None,
    ),
    (
        "Mechanism figures",
        "scripts/figures/mechanism_figures.py",
        [],
        "results/mechanism",
    ),
]

# Fetch drug SMILES after this step number, once the master drug list
# from step 2 exists to take drug names from.
FETCH_SMILES_AFTER_STEP = 2


def download(url: str, dest: Path) -> None:
    print(f"Downloading {dest.name} from {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(request, timeout=120) as response:
        tmp.write_bytes(response.read())
    tmp.replace(dest)


def ensure_downloads() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in DOWNLOADS.items():
        dest = DATA_DIR / name
        if not dest.is_file():
            download(url, dest)


def clean_drug_name(name: str) -> str:
    """Turn a sci-Plex product name into a PubChem query.

    Drops parenthetical aliases and salt/form suffixes so the lookup
    finds the parent compound. Stereochemistry marks like (+) are
    kept, since they are part of the name PubChem knows.
    """
    name = re.sub(r"\([^)]*[A-Za-z0-9][^)]*\)", " ", name)
    name = name.replace("?", " ")
    name = re.sub(r"\s+", " ", name).strip()
    changed = True
    while changed:
        changed = False
        lowered = name.lower()
        for salt in SALT_SUFFIXES:
            if lowered.endswith(" " + salt):
                name = name[: -(len(salt) + 1)].strip()
                changed = True
                break
    return name


def pubchem_lookup(query: str) -> tuple[int, str] | None:
    """Return (CID, isomeric SMILES) for a compound name, or None."""
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        + urllib.parse.quote(query, safe="")
        + "/property/IsomericSMILES/JSON"
    )
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = json.load(response)
            props = data["PropertyTable"]["Properties"][0]
            smiles = props.get("SMILES") or props.get("IsomericSMILES")
            return props["CID"], smiles
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if error.code in (429, 503) and attempt < 3:
                time.sleep(2**attempt)
                continue
            raise
    return None


def ensure_smiles() -> None:
    """Fetch data/drug_smiles.csv from PubChem if it is missing."""
    dest = DATA_DIR / "drug_smiles.csv"
    if dest.is_file():
        return
    master = ROOT / "results" / "h5ad_summary" / "drug_master_list.csv"
    with master.open(newline="") as handle:
        drugs = [
            row["product_name"]
            for row in csv.DictReader(handle)
            if row["product_name"] != "Vehicle"
        ]
    print(
        f"\nFetching SMILES for {len(drugs)} drugs from PubChem "
        f"into {dest.relative_to(ROOT)} ...",
        flush=True,
    )
    rows = []
    failures = []
    for drug in drugs:
        query = clean_drug_name(drug)
        found = pubchem_lookup(query)
        if found is None:
            failures.append((drug, query))
            print(f"  no PubChem match: {drug!r} (query {query!r})", flush=True)
        else:
            cid, smiles = found
            rows.append(
                {
                    "product_name": drug,
                    "query_used": query,
                    "cid": cid,
                    "smiles": smiles,
                    "status": "ok",
                }
            )
        time.sleep(0.21)  # PubChem asks for at most 5 requests/second.
    if failures:
        print(
            f"Could not fetch SMILES for {len(failures)} drugs; "
            "fix the names or supply data/drug_smiles.csv manually.",
            file=sys.stderr,
        )
        sys.exit(1)
    tmp = dest.with_suffix(".csv.part")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["product_name", "query_used", "cid", "smiles", "status"],
        )
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest)
    print(f"Wrote {len(rows)} SMILES to {dest.relative_to(ROOT)}.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR / "sciplex3.h5ad",
        help="Path to the source .h5ad file (default: %(default)s)",
    )
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(
            f"Data file does not exist: {args.data} "
            "(see README, \"Getting the data\")"
        )
    ensure_downloads()

    started = time.time()
    for i, (title, script, argv, cwd) in enumerate(STEPS, start=1):
        script_path = ROOT / script
        if not script_path.is_file():
            print(f"Step {i} ({title}): missing script {script_path}", file=sys.stderr)
            sys.exit(1)
        step_cwd = ROOT / cwd if cwd else ROOT
        step_cwd.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(script_path)] + [
            a.format(data=str(args.data)) for a in argv
        ]
        print(f"\n=== Step {i}/{len(STEPS)}: {title} ===", flush=True)
        print(f"$ {' '.join(cmd)}", flush=True)
        step_started = time.time()
        result = subprocess.run(cmd, cwd=step_cwd)
        print(f"--- step {i} took {time.time() - step_started:.1f}s ---", flush=True)
        if result.returncode != 0:
            print(
                f"Step {i} ({title}) failed with exit code {result.returncode}; stopping.",
                file=sys.stderr,
            )
            sys.exit(result.returncode)
        if i == FETCH_SMILES_AFTER_STEP:
            ensure_smiles()

    print(f"\nAll {len(STEPS)} steps finished in {time.time() - started:.1f}s.")


if __name__ == "__main__":
    main()
