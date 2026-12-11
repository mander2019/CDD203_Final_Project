import pandas as pd

qc = pd.read_csv("results/qc/cell_qc.csv",
                 usecols=["cell_type", "product_name", "dose",
                          "excluded", "mt_frac"])
print("rows:", len(qc), "excluded:", int(qc["excluded"].sum()))
g = qc.groupby(["cell_type", "product_name", "dose"]).agg(
    n=("excluded", "size"), n_excl=("excluded", "sum"),
    mt_med=("mt_frac", "median"))
g["flag_rate"] = g["n_excl"] / g["n"]
top = g.sort_values("flag_rate", ascending=False).head(30)
print(top.to_string())
print()
print("conditions with flag_rate > 0.2:",
      int((g["flag_rate"] > 0.2).sum()))
print("conditions with flag_rate > 0.1:",
      int((g["flag_rate"] > 0.1).sum()))
print("total cells in flag_rate>0.2 conditions:",
      int(g[g["flag_rate"] > 0.2]["n"].sum()))
print("total cells in flag_rate>0.1 conditions:",
      int(g[g["flag_rate"] > 0.1]["n"].sum()))
print("total excluded cells in flag_rate>0.2 conditions:",
      int(g[g["flag_rate"] > 0.2]["n_excl"].sum()))
print("total excluded cells in flag_rate>0.1 conditions:",
      int(g[g["flag_rate"] > 0.1]["n_excl"].sum()))
