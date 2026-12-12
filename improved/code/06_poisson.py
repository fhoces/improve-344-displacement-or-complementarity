"""Block 6: the Poisson estimate of Table 7, column 2 (or 4): the main output.

PAPER lines 529 to 545 (model on PDF page 20): E(Y_it) = exp(tau Post Treatment_it x Treated_i + a_i + b_t),
"we weight control units using synthetic weights obtained from SDID"; standard errors "clustered at the firm level"
(Table 7 note). The paper does not say what weight treated units get or whether the time weights enter.

Switches:
  --treated-weight mean|one   mean (default): each treated unit 1/N1, each control unit omega_i (both groups sum
                              to one, as in the regression form of SDID); one: treated units 1, controls omega_i x N0
  --time-weights no|yes       yes: multiply by the SDID time weights (lambda_t pre, 1/T1 post) as in the weighted
                              two-way form of SDID; this needs observation weights, not unit weights (default no)
  --zero-units drop           units with zero postings in every quarter are dropped (the only option; Table 7
                              column 2 has 88 = 4 x 22 fewer observations than column 1)
Usage: python3 06_poisson.py --panel ../out/panel.csv --omega ../out/sdid_omega.csv --out ../out/poisson.tsv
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
import ppml  # noqa: E402


def unit_weights(panel, omega, treated_weight="mean"):
    tr = panel.groupby("unit")["treated"].first()
    N1, N0 = int((tr == 1).sum()), int((tr == 0).sum())
    om = omega.set_index("unit")["omega"]
    w = pd.Series(np.where(tr == 1, 1.0 / N1, 0.0), index=tr.index)
    w.loc[om.index] = om.values
    if treated_weight == "one":
        w = w * N1  # treated 1, controls omega x N1 (same ratio as 'mean'); scale does not change tau
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--omega", required=True)
    ap.add_argument("--lambda-file", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--treated-weight", choices=["mean", "one"], default="mean")
    ap.add_argument("--time-weights", choices=["no", "yes"], default="no")
    a = ap.parse_args()
    panel = read_table(a.panel, dtype={"firm_id": str})
    w = unit_weights(panel, read_table(a.omega), a.treated_weight)
    if a.time_weights == "yes":
        sys.exit("time weights need observation-level weights; not implemented in ppml.fit (switch kept for the "
                 "record, see out/choices.tsv)")
    units = np.unique(panel["unit"].values)
    res = ppml.fit(panel["y"], panel["treated"] * panel["post"], panel["unit"], panel["t"],
                   w_unit=w.reindex(units).values, cluster=panel["firm_id"].values)
    with open(a.out, "w") as f:
        for k in ["tau", "se", "nobs", "units_dropped_all_zero", "clusters", "iterations"]:
            f.write(f"{k}\t{res[k]}\n")
        f.write(f"percent_change_exp_tau_minus_1\t{100 * (np.exp(res['tau']) - 1)}\n")
    print(open(a.out).read(), end="")


if __name__ == "__main__":
    sys.exit(main())
