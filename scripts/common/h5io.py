"""Shared h5py readers for the sci-Plex 3 .h5ad files.

The normalized and averaged files are read with h5py only, pulling just
the rows and columns an analysis needs. Never load the full matrix with
anndata on the Mac; it dies under load. Import these helpers instead of
copying them into each script:

    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from common.h5io import decode_str_array, read_cat_col, read_csr_rows

The number of ".." depends on the script's depth under scripts/:
scripts/analysis/*.py uses one "..", scripts/analysis/dacinostat/*.py
uses two.
"""

import numpy as np


def decode_str_array(arr):
    """Decode an h5py string array (bytes or str) to an object array."""
    out = []
    for v in arr:
        if isinstance(v, bytes):
            out.append(v.decode("utf-8"))
        else:
            out.append(str(v))
    return np.array(out, dtype=object)


def read_cat_col(f, name):
    """An obs categorical column as an array of strings."""
    grp = f["obs"][name]
    cats = decode_str_array(grp["categories"][:])
    codes = grp["codes"][:]
    return cats[codes]


def read_csr_rows(f, row_idx, gene_cols, group="X"):
    """Dense (n_rows x len(gene_cols)) matrix for the given sorted rows.

    Reads only the CSR spans for runs of consecutive rows, so the pull
    is proportional to the rows asked for, not the file.
    gene_cols must be sorted. group is the CSR group to read (default
    "X"; use a layer name such as "response" for the averaged file's
    response layer).
    """
    out = np.zeros((len(row_idx), len(gene_cols)), dtype=np.float64)
    if len(row_idx) == 0:
        return out
    indptr = f[group]["indptr"][:]
    indices = f[group]["indices"]
    data = f[group]["data"]
    runs = []
    start = 0
    for i in range(1, len(row_idx) + 1):
        if i == len(row_idx) or row_idx[i] != row_idx[i - 1] + 1:
            runs.append((start, i))
            start = i
    for a, b in runs:
        r0 = int(row_idx[a])
        r1 = int(row_idx[b - 1]) + 1
        s = int(indptr[r0])
        e = int(indptr[r1])
        if e <= s:
            continue
        cols = indices[s:e]
        vals = data[s:e]
        counts = np.diff(indptr[r0:r1 + 1])
        row_ids = np.repeat(np.arange(r0, r1), counts)
        keep = np.isin(cols, gene_cols)
        cols = cols[keep]
        vals = vals[keep]
        row_ids = row_ids[keep]
        pos = np.searchsorted(gene_cols, cols)
        out[row_ids - r0 + a, pos] = vals
    return out
