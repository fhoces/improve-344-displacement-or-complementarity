"""Runs the chain from O*NET tasks to Table 7 column 2 (automation) or column 4 (augmentation).

Needs two inputs this build does not have: the task labels (CSV soc, task_id, label; the authors' GPT-4o labels,
or new ones made with 02_labels.py --client openai, paid) and the Lightcast postings (CSV posting_id, firm_id,
date, occ). See README.md.

Usage: python3 run_all.py --labels LABELS.csv --postings POSTINGS.csv --work ../out/run
       [--onet-dir ../inputs/onet27_2] [--score automation|augmentation] [--occ-match onet|soc6]
       [--units any|all3] [--reps 1000] [--boot-unit unit|firm] [--treated-weight mean|one]
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def step(script, *args):
    cmd = [sys.executable, "-I", os.path.join(HERE, script)] + [str(x) for x in args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--postings", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--onet-dir", default=os.path.join(HERE, "..", "inputs", "onet27_2"))
    ap.add_argument("--score", default="automation")
    ap.add_argument("--occ-match", default="onet")
    ap.add_argument("--units", default="any")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--boot-unit", default="unit")
    ap.add_argument("--treated-weight", default="mean")
    a = ap.parse_args()
    w = a.work
    os.makedirs(w, exist_ok=True)
    step("01_onet.py", "--onet-dir", a.onet_dir, "--out", f"{w}/tasks.csv")
    step("02_labels.py", "--tasks", f"{w}/tasks.csv", "--labels-file", a.labels, "--out", f"{w}/labels.csv")
    step("03_scores.py", "--tasks", f"{w}/tasks.csv", "--labels", f"{w}/labels.csv", "--out", f"{w}/scores.csv")
    step("04_panel.py", "--postings", a.postings, "--scores", f"{w}/scores.csv", "--out", f"{w}/panel.csv",
         "--score", a.score, "--occ-match", a.occ_match, "--units", a.units)
    step("05_sdid.py", "--panel", f"{w}/panel.csv", "--out-prefix", f"{w}/sdid", "--reps", a.reps,
         "--boot-unit", a.boot_unit)
    step("06_poisson.py", "--panel", f"{w}/panel.csv", "--omega", f"{w}/sdid_omega.csv", "--out",
         f"{w}/poisson.tsv", "--treated-weight", a.treated_weight)


if __name__ == "__main__":
    main()
