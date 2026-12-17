# An Exploration of Drug-Dependent Effects on Single Cell Gene Expression - Matthew Anderson

## Project Overview

### The Gap

This project explores the use of single-cell gene expression data in the application of drug repurposing. The fundamental question is 'what drugs regulate unexpected targets?' If those drugs can be identified and investigated, perhaps novel pathways or targets may be identified and have significant biological activity and impact. This dataset, sci-Plex 3 (Srivatsan et al., Science 2020), includes gene expression data for three lines of cancer cells treated with 188 drugs at a variety of doses. This puts this data in a prime position to explore dose-dependent expression patterns. Drug repurposing allows for drugs with extant approvals to see expanded usage for additional conditions and patients and is the primary aim of this project.

## Technical Approach

### Summary

This exploration in drug repurposing looks backward in the gene expression data to map gene expression to the drug(s) which cause said expression. This is done by training a ML model on gene expression data and identifying irregularities in the outputs. A drug which is known to affect pathway A may also affect B and C. This may reveal drugs with activity above and beyond its approved scope.

### Data Preparation

To analyze this data several processing steps were followed.

First, the data was inspected and explored. Here we have 3 cell lines, each treated with either a drug dose (one of 188 drugs, at one of 4 concentrations) or a vehicle, measured in two replicates. This means 188 drugs x 4 concentration x 3 cell lines = 2256 cell-dose experiments were performed, with 3 additional vehicle experiments.

Following this, reference data for gene expression and drug analysis were fetched from resources (see reproducibility below for more information)

As a measure to prevent analysis of dead cells in downstream analysis, cells with a disproportionate share of mitochondrial RNA were omitted. Having a high proportion of mitochondrial genes in the cell often signals cell death. This was 10,247 cells, 1.8% of all cells in the data. The cutoffs were computed using the distribution of mitochondrial proportion in the healthy cells, stratified by cell type. They were 45% for A549, 29% for K562, and 42% for MCF7.

Remaining cells had their gene expression normalized and log-scaled. Then expression was averaged and vehicle expression was subtracted from drug-dosed expression to leave only the change in gene expression.

![Data Preparation](assets/data_preparation.png)

### Model Training

The goal of the ML approach undertaken here was to establish that gene expression could predict the targeted pathway of the drug a cell was dosed with. The model was fed either the gene expression observed in the 200 most variable genes (limited arbitrarily to 200 to limit the number of available features and focus on high-information data) or the Morgan fingerprint of the drug administered or both. Only the highest dose of drug was analyzed here.

Three different models were tested, logistic regression, random forest, and MLP. Of the three, logistic regression performed best. 5-fold cross validation was then used. Folds were grouped by drug to prevent the model from learning in one cell line with a drug and being tested in another with the same drug.

16 pathways were used as labels for the drugs and after quality control checks there were 480 data points across 184 drugs represented.

![Machine Learning Architecture](assets/ml_architecture.png)

### Model Evaluation

The model performance metrics are shown below. Entries with `_comb` included both drug structure and gene expression data, while the other entries use only gene expression data.

Because of class imbalance, accuracy has limited utility here as a metric. Balanced accuracy is the average of recall across all classes and gives a better view of model performance. On the whole, logistic regression outperformed random forest and MLP. Even so, the model was limited in its ability to map gene expression or drug structure back to drug target pathway.

Also provided below is a row labeled 'majority', which gives the metrics for the trivial model which predicts the most common class. Its accuracy is the effective baseline against which the other models may be measured.

| model | accuracy | balanced accuracy | macro F1 |
|---|---|---|---|
| logreg | 0.398 | 0.209 | 0.214 |
| rf | 0.381 | 0.145 | 0.133 |
| mlp | 0.342 | 0.153 | 0.143 |
| logreg_comb | 0.475 | 0.311 | 0.319 |
| rf_comb | 0.460 | 0.210 | 0.231 |
| mlp_comb | 0.342 | 0.189 | 0.224 |
| majority | 0.242 | 0.062 | 0.024 |

### Drugs with Repurposing Potential

Just 5 drugs will be noted here:

| Drug | Known target | Labeled pathway | Predicted pathway | Cell lines | Confidence |
|---|---|---|---|---|---:|
| Obatoclax Mesylate (GX15-070) | Bcl-2 | Apoptotic regulation | Tyrosine kinase signaling | MCF7 | 0.965 |
| IOX2 | HIF (prolyl hydroxylases) | HIF signaling | Epigenetic regulation | MCF7, A549, K562 | 0.884-0.893 |
| BMS-754807 | c-Met, IGF-1R, Trk | Tyrosine kinase signaling | JAK/STAT signaling | K562, MCF7, A549 | 0.814-0.865 |
| Momelotinib (CYT387) | JAK | JAK/STAT signaling | Cell cycle regulation | MCF7, A549, K562 | 0.782-0.821 |
| Enzastaurin (LY317615) | PKC | PKC signaling | Epigenetic regulation | MCF7, A549, K562 | 0.751-0.810 |

One caution is that some pathways are interrelated, and there can be significant interactions between seemingly unlinked genes and proteins. For instance, BMS-754807 is implicated in tyrosine kinase signaling, which has taxonomic overlap with JAK/STAT. This needs to be considered and evaluated in determining whether repurposing may have some significance or is instead a product of known biology and pathways.

## Reproducibility

The entire data processing and analysis pipeline can be performed by following the instructions below. It includes analyses outside and beyond what was described here. 

### Getting the data

The sci-Plex 3 source file is too large for git (6.2 GB), so it is not in this repo. Download it and place it at `data/sciplex3.h5ad`:

```bash
mkdir -p data
curl -L -o data/sciplex3.h5ad https://exampledata.scverse.org/pertpy/sciplex3.h5ad
```

The three small inputs are fetched automatically by `run_all.py` if missing: drug SMILES from PubChem, MSigDB Hallmark gene sets, and the KEGG apoptosis gene list.

### Running everything

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py
```

`run_all.py` runs all 19 steps in dependency order. On an M1 Pro 16GB MacBook Pro it took ~2 hours.

