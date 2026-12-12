"""Block 1: the O*NET task list with importance weights.

Reads O*NET 25.1 Task Statements and Task Ratings (public) and writes one line per task:
O*NET-SOC code, task id, task text, task type, importance (IM scale, 1 to 5).
The paper: "O*Net v 25.1" (PAPER line 313), "923 occupations" (line 317), "19,265 tasks" (line 319),
"Each task is further weighted by its importance score in O*NET" (line 355).

Usage: python3 01_onet.py --onet-dir ../inputs/onet25_1 --out ../out/tasks.csv
       [--missing-im drop|mean]   tasks with no IM rating: drop them, or give them the occupation's mean IM
       [--check-against ../inputs/eloundou_full_labelset.tsv]   compare the task set (cross-check only)
"""
import argparse
import os
import sys

import pandas as pd


def load_tasks(onet_dir, missing_im="mean"):
    st = pd.read_csv(os.path.join(onet_dir, "Task Statements.txt"), sep="\t", dtype=str)
    st["Task ID"] = st["Task ID"].astype(int)
    rt = pd.read_csv(os.path.join(onet_dir, "Task Ratings.txt"), sep="\t", dtype=str)
    im = rt[rt["Scale ID"] == "IM"].copy()
    im["Task ID"] = im["Task ID"].astype(int)
    im["importance"] = im["Data Value"].astype(float)
    im = im[["O*NET-SOC Code", "Task ID", "importance"]].drop_duplicates(["O*NET-SOC Code", "Task ID"])
    t = st.merge(im, on=["O*NET-SOC Code", "Task ID"], how="left")
    n_missing = int(t["importance"].isna().sum())
    if missing_im == "drop":
        t = t[t["importance"].notna()].copy()
    else:
        occ_mean = t.groupby("O*NET-SOC Code")["importance"].transform("mean")
        t["importance"] = t["importance"].fillna(occ_mean)
        # an occupation with no IM rating at all: equal weights
        t["importance"] = t["importance"].fillna(1.0)
    t = t.rename(columns={"O*NET-SOC Code": "soc", "Task ID": "task_id", "Task": "task", "Task Type": "task_type"})
    return t[["soc", "task_id", "task", "task_type", "importance"]], n_missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onet-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--missing-im", choices=["drop", "mean"], default="mean")
    ap.add_argument("--check-against", default=None)
    a = ap.parse_args()
    t, n_missing = load_tasks(a.onet_dir, a.missing_im)
    t.to_csv(a.out, index=False)
    print(f"tasks\t{len(t)}")
    print(f"occupations\t{t['soc'].nunique()}")
    print(f"tasks_without_IM_rating\t{n_missing}")
    if a.check_against:
        e = pd.read_csv(a.check_against, sep="\t", index_col=0)
        ek = set(zip(e["O*NET-SOC Code"], e["Task ID"].astype(int)))
        ok = set(zip(t["soc"], t["task_id"]))
        print(f"eloundou_tasks\t{len(ek)}")
        print(f"eloundou_occupations\t{e['O*NET-SOC Code'].nunique()}")
        print(f"common_tasks\t{len(ek & ok)}")
        print(f"only_onet\t{len(ok - ek)}")
        print(f"only_eloundou\t{len(ek - ok)}")


if __name__ == "__main__":
    sys.exit(main())
