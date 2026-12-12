"""Block 5: synthetic difference-in-differences estimate of Table 7, column 1 (or 3).

PAPER lines 496 to 528 (objective on PDF page 19), standard errors "bootstrapped (1,000 replications)"
(Table 7 note, PAPER lines 1310 to 1311). Units are firm-quartiles (PAPER line 510), quarters 2019Q1 to 2024Q2,
post from 2022Q4. Writes the estimate, its standard error and the unit weights (read by 06_poisson.py).

Usage: python3 05_sdid.py --panel ../out/panel.csv --out-prefix ../out/sdid [--reps 1000] [--seed 1]
       [--boot-unit unit|firm]   resample firm-quartile units (default) or firms with all their units
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd


def read_table(path, **kw):
    """Read a CSV; a first line starting with '#' (the MADE UP header of test files) is skipped."""
    with open(path) as f:
        first = f.readline()
    return pd.read_csv(path, skiprows=1 if first.startswith("#") else 0, **kw)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sdid import bootstrap_se, sdid_estimate  # noqa: E402


def panel_matrix(panel):
    w = panel.pivot(index="unit", columns="t", values="y").sort_index(axis=1)
    tr = panel.groupby("unit")["treated"].first().reindex(w.index)
    order = list(w.index[tr == 0]) + list(w.index[tr == 1])
    w = w.loc[order]
    if w.isna().any().any():
        sys.exit("panel is not balanced: run 04_panel.py with --zero-fill yes")
    post = panel.groupby("t")["post"].first().sort_index()
    T0 = int((post == 0).sum())
    if not (post.values[:T0] == 0).all():
        sys.exit("post periods must follow the pre periods")
    firms = panel.groupby("unit")["firm_id"].first().reindex(w.index)
    return w.values, int((tr == 0).sum()), T0, list(w.index), firms.values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--boot-unit", choices=["unit", "firm"], default="unit")
    a = ap.parse_args()
    panel = read_table(a.panel, dtype={"firm_id": str})
    Y, N0, T0, units, firms = panel_matrix(panel)
    tau, om, lam = sdid_estimate(Y, N0, T0)
    se, _ = bootstrap_se(Y, N0, T0, om, a.reps, a.seed, clusters=firms if a.boot_unit == "firm" else None, lam=lam)
    pd.DataFrame({"unit": units[:N0], "omega": om}).to_csv(a.out_prefix + "_omega.csv", index=False)
    pd.DataFrame({"t": np.arange(T0), "lambda": lam}).to_csv(a.out_prefix + "_lambda.csv", index=False)
    with open(a.out_prefix + "_estimate.tsv", "w") as f:
        f.write(f"tau\t{tau}\nse\t{se}\nreps\t{a.reps}\nobservations\t{Y.size}\nunits\t{Y.shape[0]}\n"
                f"control_units\t{N0}\npre_periods\t{T0}\n")
    print(open(a.out_prefix + "_estimate.tsv").read(), end="")


if __name__ == "__main__":
    sys.exit(main())
