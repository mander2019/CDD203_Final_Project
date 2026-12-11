"""Tiny layout probe for the normalized file (metadata only, no big reads)."""
import h5py

f = h5py.File("results/normalized/normalized.h5ad", "r")
print("ROOT:", list(f.keys()))
print("X keys:", list(f["X"].keys()), dict(f["X"].attrs))
for k in ["data", "indices", "indptr"]:
    d = f["X"][k]
    print(f"X/{k}: shape={d.shape} dtype={d.dtype}")
print("OBS keys:", list(f["obs"].keys()))
for col in ["cell_type", "product_name", "dose", "vehicle", "is_vehicle",
            "replicate", "g1s_score", "g2m_score"]:
    if col not in f["obs"]:
        print(f"obs/{col}: MISSING")
        continue
    o = f["obs"][col]
    if isinstance(o, h5py.Group):
        print(f"obs/{col}: GROUP keys={list(o.keys())}")
        for kk in o.keys():
            print(f"   {kk}: shape={o[kk].shape} dtype={o[kk].dtype}")
    else:
        print(f"obs/{col}: DATASET shape={o.shape} dtype={o.dtype} "
              f"attrs={dict(o.attrs)}")
print("VAR keys:", list(f["var"].keys()))
if "_index" in f["var"]:
    idx = f["var"]["_index"]
    print(f"var/_index: shape={idx.shape} dtype={idx.dtype} sample={idx[:3]}")
f.close()
