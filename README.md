# [Project Title]

> [One-sentence description of the drug discovery/development problem and what this project does.]

**CDD203 Final Project** · [Fall 2026]

## Team

- Matthew Anderson

## Project Overview

### The gap

[Describe the unmet need, scientific or technical gap, and why it matters for drug discovery or drug development. Identify who would benefit from addressing it.]

### Objective

[State the specific question your project answers or the tool your project provides.]

### Key contributions

- [Contribution 1]
- [Contribution 2]
- [Contribution 3]

## Technical Approach

[Provide a concise, high-level explanation of the approach. Explain why the selected AI/ML method is appropriate for this problem.]

One group of cells were excluded from analysis:

- Cells above the mitochondrial threshold for their cell type. Having a high proportion of mitochondrial genes in the cell often signals cell death. This was 10,247 cells, 1.8% of all cells in the data. The cutoffs were computed using the distribution of mitochondrial proportion in the healthy cells, stratified by cell type. They were 45% for A549, 29% for K562, and 42% for MCF7.


## Data

| Dataset/source | Description | Access or citation | License/notes |
|---|---|---|---|
| sci-Plex (Srivatsan et al., Science 2020) | Single-cell drug screen: 3 human cancer cell lines (A549, K562, MCF7), 188 compounds, 4 doses each, ~650,000 cells | https://exampledata.scverse.org/pertpy/sciplex3.h5ad | Single .h5ad file, 6.2 GB; not committed to this repo, see Getting the data below |

### Getting the data

Anyone recreating this work needs one file: `sciplex3.h5ad` (AnnData / HDF5 format, not a CSV), 6.2 GB. Download it into a `data/` folder.

```bash
mkdir -p data
curl -L -C - -o data/sciplex3.h5ad https://exampledata.scverse.org/pertpy/sciplex3.h5ad
```

Describe:

- What data was used and why it is relevant.
- Inclusion/exclusion criteria and any train/validation/test split.
- Preprocessing, cleaning, normalization, augmentation, or labeling.
- Potential sources of bias, leakage, or limitations.

## Method and Implementation

### System or model design

[Describe the model architecture, algorithms, prompts, agents, retrieval system, tools, or other technical components in enough detail for someone to understand the implementation.]

### Training and inference

[Describe training objectives, hyperparameters, optimization, hardware, inference settings, and/or agent orchestration. Include important configuration values and explain how to reproduce them.]

### Evaluation

[Describe the baselines, metrics, benchmark or test set, experimental protocol, and why these measures are appropriate.]

| Experiment/baseline | Metric | Result | Notes |
|---|---:|---:|---|
| [Baseline] | [Metric] | [Result] | [Notes] |
| [This project] | [Metric] | [Result] | [Notes] |

### Results

[Summarize the main findings. Include figures, tables, example predictions, qualitative outputs, or screenshots as appropriate.]

![Results figure](path/to/results-figure.png)

## Installation

### Requirements

- Python [version]
- [GPU or other hardware requirements, if any]
- [API keys or external services, if any]

### Setup

```bash
git clone [PUBLIC_REPOSITORY_URL]
cd [REPOSITORY_DIRECTORY]

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If environment variables are required, create a `.env` file based on `.env.example`:

```bash
cp .env.example .env
# Add required values to .env; do not commit secrets.
```

## Usage

### Run the project

```bash
# Create the environment once, then summarize the single-cell experiment.
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/analyze_h5ad.py data/sciplex3.h5ad
```

This writes `results/h5ad_summary/report.md`, overall prevalent-gene counts,
and CSV count tables for metadata columns such as cell line, drug, and dose.
Use `--cell-type-column COLUMN` or `--group-by COLUMN` when automatic column
selection does not match the annotations in the file.

For a notebook:

```bash
jupyter lab
# Open [path/to/notebook.ipynb] and run the cells in order.
```

For an application or tool, explain how to start it and provide an example request:

```bash
[command to start the tool]
[example command or URL]
```

### Reproduce the results

1. [Download or prepare the data.]
2. [Run preprocessing.]
3. [Train or configure the model.]
4. [Run evaluation and generate figures.]

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── [src/ or scripts/]
├── [notebooks/]
├── [data/ or data instructions]
├── [tests/]
└── [results/]
```

## Limitations and Future Work

[Discuss technical, scientific, data, safety, and generalization limitations. Describe the most valuable next steps. Do not present computational predictions as validated clinical or biological claims without appropriate validation.]

## Presentation / Demo

- Presentation format: [slides, live demo, recorded demo, etc.]
- Demo instructions: [link or steps]
- Slides or supporting materials: [link]

## Citation and Acknowledgments

[Cite datasets, software, papers, models, APIs, and other resources used by this project.]

```bibtex
<!-- Add citations here. -->
```

## License

[State the repository license, or explain any restrictions from third-party data or software.]
