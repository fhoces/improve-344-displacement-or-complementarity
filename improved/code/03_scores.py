"""Block 3: occupation automation and augmentation scores, and their quartiles.

Automation score (PAPER lines 352 to 355): importance-weighted mean of task weights, E1 = 1, E2 = 0.5,
E0 = 0, E3 = 0. Augmentation score (PAPER lines 367 to 372, equation read on PDF page 14):
1 - (share of AI-exposed tasks^2 + share of non-exposed tasks^2), exposed = E1, E2, E3, shares weighted by
importance. Quartiles (PAPER line 426): across occupations, quartile 1 = top scores.

Usage: python3 03_scores.py --tasks ../out/tasks.csv --labels ../out/labels.csv --out ../out/scores.csv
       [--quartile-weights none|tasks]   none: each occupation counts once (default)
       [--weights E0=0,E1=1,E2=0.5,E3=0]
"""
import argparse
import sys

import numpy as np
import pandas as pd


def read_table(path, **kw):
    """Read a CSV; a first line starting with '#' (the MADE UP header of test files) is skipped."""
    with open(path) as f:
        first = f.readline()
    return pd.read_csv(path, skiprows=1 if first.startswith("#") else 0, **kw)


def scores(tasks, labels, weights=None):
    w = weights or {"E0": 0.0, "E1": 1.0, "E2": 0.5, "E3": 0.0}
    d = tasks.merge(labels[["soc", "task_id", "label"]], on=["soc", "task_id"], how="inner")
    d = d[d["label"].isin(list(w))].copy()
    d["w"] = d["label"].map(w)
    d["exposed"] = (d["label"] != "E0").astype(float)
    g = d.groupby("soc")
    imp = g["importance"].sum()
    auto = (d["importance"] * d["w"]).groupby(d["soc"]).sum() / imp
    s_exp = (d["importance"] * d["exposed"]).groupby(d["soc"]).sum() / imp
    aug = 1.0 - (s_exp ** 2 + (1.0 - s_exp) ** 2)
    out = pd.DataFrame({"automation": auto, "augmentation": aug, "share_exposed": s_exp,
                        "n_tasks": g.size()}).reset_index()
    return out


def quartile(x, counts=None):
    """1 = top quarter, 4 = bottom quarter. Ties broken by order of appearance (rank 'first')."""
    if counts is None:
        r = x.rank(method="first", ascending=False)
        return np.ceil(4 * r / len(x)).astype(int).clip(1, 4)
    # weighted by task counts: cut-offs on the cumulative share of tasks
    order = x.sort_values(ascending=False).index
    cum = counts.loc[order].cumsum() / counts.sum()
    q = np.ceil(4 * cum).astype(int).clip(1, 4)
    return q.reindex(x.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quartile-weights", choices=["none", "tasks"], default="none")
    ap.add_argument("--weights", default="E0=0,E1=1,E2=0.5,E3=0")
    a = ap.parse_args()
    w = {k: float(v) for k, v in (p.split("=") for p in a.weights.split(","))}
    s = scores(read_table(a.tasks), read_table(a.labels), w)
    cnt = s.set_index("soc")["n_tasks"] if a.quartile_weights == "tasks" else None
    s = s.set_index("soc")
    s["q_automation"] = quartile(s["automation"], cnt)
    s["q_augmentation"] = quartile(s["augmentation"], cnt)
    s.reset_index().to_csv(a.out, index=False)
    print(f"occupations\t{len(s)}")


if __name__ == "__main__":
    sys.exit(main())
