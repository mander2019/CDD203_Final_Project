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

```mermaid
flowchart LR
    A[Input data] --> B[Preprocessing]
    B --> C[Feature representation]
    C --> D[Model or AI system]
    D --> E[Evaluation]
    E --> F[Output or drug discovery insight]
```

Replace the diagram above with a project-specific visual if needed. The visual should show the main data, modeling, and output steps.

## Data

| Dataset/source | Description | Access or citation | License/notes |
|---|---|---|---|
| sci-Plex (Srivatsan et al., Science 2020) | Single-cell drug screen: 3 human cancer cell lines (A549, K562, MCF7), 188 compounds, 4 doses each, ~650,000 cells | https://exampledata.scverse.org/pertpy/sciplex3.h5ad | Single .h5ad file, 6.2 GB; not committed to this repo, see Getting the data below |

### Getting the data

Anyone recreating this work needs one file: `sciplex3.h5ad` (AnnData / HDF5 format, not a CSV), 6.2 GB. Download it into a `data/` folder at the top of the repo. Do not commit it — `data/` is in `.gitignore`. The file is too large for git and for GitHub large-file storage, so the repo stores a download step instead of the data itself.

```bash
mkdir -p data
curl -L -C - -o data/sciplex3.h5ad https://exampledata.scverse.org/pertpy/sciplex3.h5ad
```

The `-C -` flag lets the download resume if your connection drops. Expect it to take a while — the file is 6.2 GB.

Check it downloaded fully: it should be exactly 6,173,002,140 bytes (`ls -lh data/sciplex3.h5ad`). If not, run the command again and it will resume.

A smaller alternative of the same experiment is available from the scPerturb collection on Zenodo (2.5 GB): https://zenodo.org/records/7041849/files/SrivatsanTrapnell2020_sciplex3.h5ad?download=1

Then open it with Python and `scanpy` (`pip install scanpy`):

```python
import scanpy as sc
adata = sc.read_h5ad("data/sciplex3.h5ad")
print(adata)
```

You should see about 580,000 cells with drug, dose, and cell-line labels. From here, the analysis builds an averaged per-condition table and trains on that — not on the raw 6.2 GB file directly.

On a Mac, do not download into `~/Downloads` if that folder is synced to iCloud; a 6.2 GB file will try to sync. Use the repo `data/` folder, or another local folder outside iCloud.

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
# Replace with the actual command(s)
python [path/to/main.py] [arguments]
```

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
