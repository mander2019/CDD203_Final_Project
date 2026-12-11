import h5py
import numpy as np


def decode_str_array(arr):
    out = []
    for v in arr:
        out.append(v.decode("utf-8") if isinstance(v, bytes) else str(v))
    return np.array(out, dtype=object)


# Normalized file: obs index (barcodes) and obs columns.
f = h5py.File("results/normalized/normalized.h5ad", "r")
print("NORM obs keys:", list(f["obs"].keys()))
idx = f["obs"]["index"]
print("obs/_index:", type(idx).__name__,
      list(idx.keys()) if isinstance(idx, h5py.Group) else idx.shape)
if isinstance(idx, h5py.Group):
    vals = decode_str_array(idx["values"][:])
else:
    vals = decode_str_array(idx[:])
print("n barcodes:", len(vals))
print("first 5:", vals[:5])
print("last 3:", vals[-3:])
for col in ["cell_id", "mt_frac", "total_counts", "excluded"]:
    if col in f["obs"]:
        o = f["obs"][col]
        print("obs/", col, type(o).__name__,
              list(o.keys()) if isinstance(o, h5py.Group)
              else (o.shape, o.dtype), sep="")
    else:
        print("obs/", col, "MISSING", sep="")
f.close()

# Raw file: X layout, var index, shape.
g = h5py.File("data/sciplex3.h5ad", "r")
print("RAW root:", list(g.keys()))
x = g["X"]
print("X:", type(x).__name__,
      list(x.keys()) if isinstance(x, h5py.Group) else (x.shape, x.dtype))
if isinstance(x, h5py.Group):
    for kk in x.keys():
        d = x[kk]
        print("  X/", kk, getattr(d, "shape", ""), getattr(d, "dtype", ""),
              sep="")
    print("X attrs:", dict(x.attrs))
v = g["var"]
print("VAR:", type(v).__name__,
      getattr(v, "shape", ""), getattr(v, "dtype", ""))
if isinstance(v, h5py.Dataset):
    print("var dtype fields:", v.dtype.fields)
    sample = v[:5]
    print("first 5 var rows:", sample)
    # Try to find a gene-name field.
    if v.dtype.fields:
        for fname in v.dtype.fields:
            col = v[fname][:5]
            print("  field", fname, "->", col)
else:
    print("VAR keys:", list(v.keys()))
    vi = v["index"]
    print("var/index:", type(vi).__name__,
          list(vi.keys()) if isinstance(vi, h5py.Group) else vi.shape)
    if isinstance(vi, h5py.Group):
        gv = decode_str_array(vi["values"][:])
    else:
        gv = decode_str_array(vi[:])
    print("n genes:", len(gv), "first 5:", gv[:5])
print("obs:", type(g["obs"]).__name__,
      list(g["obs"].keys()) if isinstance(g["obs"], h5py.Group)
      else (g["obs"].shape, g["obs"].dtype))
g.close()
