"""Writes tiny MADE UP files (first line '# MADE UP, FOR EXECUTION ONLY') for the execution tests, with a planted
effect. No number from these files may appear in any log, README, table or message: run_tests.py reports only
'passed' or 'failed'. Usage: python3 make_test_data.py OUTDIR [seed]"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import importlib.util as iu  # noqa: E402

spec = iu.spec_from_file_location("scores03", os.path.join(HERE, "..", "code", "03_scores.py"))
scores03 = iu.module_from_spec(spec)
spec.loader.exec_module(scores03)

HDR = "# MADE UP, FOR EXECUTION ONLY\n"
PLANTED_TAU = -0.2


def write(df, path):
    with open(path, "w") as f:
        f.write(HDR)
        df.to_csv(f, index=False)


def main(out, seed=7):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    # 40 occupations, 4 to 7 tasks each
    rows, labs = [], []
    tid = 1
    for k in range(40):
        soc = f"99-{1000 + k:04d}.00"
        for j in range(rng.integers(4, 8)):
            rows.append((soc, tid, f"made up task {tid}", "Core", float(rng.integers(20, 50)) / 10))
            labs.append((soc, tid, rng.choice(["E0", "E1", "E2", "E3"], p=[0.5, 0.25, 0.2, 0.05])))
            tid += 1
    tasks = pd.DataFrame(rows, columns=["soc", "task_id", "task", "task_type", "importance"])
    labels = pd.DataFrame(labs, columns=["soc", "task_id", "label"])
    write(tasks, os.path.join(out, "tasks.csv"))
    write(labels, os.path.join(out, "labels.csv"))
    sc = scores03.scores(tasks, labels).set_index("soc")
    q = scores03.quartile(sc["automation"])
    occs = list(sc.index)
    quarters = pd.period_range("2019Q1", "2024Q2", freq="Q")
    b_t = np.cumsum(rng.normal(0.01, 0.03, len(quarters)))
    c_o = {o: rng.normal(0, 0.3) for o in occs}
    post_rows, truth = [], []
    pid = 1
    for f in range(150):
        a_f = rng.normal(0.3, 0.5)
        my_occs = rng.choice(occs, size=rng.integers(6, 14), replace=False)
        for o in my_occs:
            for ti, qt in enumerate(quarters):
                D = int(q[o] == 1 and qt >= pd.Period("2022Q4", freq="Q"))
                mu0 = np.exp(a_f + c_o[o] + b_t[ti])
                mu = mu0 * np.exp(PLANTED_TAU * D)
                if D:
                    truth.append((f, ti, mu - mu0))
                n = rng.poisson(mu)
                day = qt.start_time + pd.Timedelta(days=10)
                for _ in range(n):
                    post_rows.append((pid, f"F{f:03d}", day.strftime("%Y-%m-%d"), o))
                    pid += 1
    write(pd.DataFrame(post_rows, columns=["posting_id", "firm_id", "date", "occ"]), os.path.join(out, "postings.csv"))
    # true ATT in levels per treated firm-quartile and post quarter (for the SDID check only, never printed)
    tr = pd.DataFrame(truth, columns=["firm", "t", "d"]).groupby(["firm", "t"])["d"].sum()
    with open(os.path.join(out, "truth.tsv"), "w") as f:
        f.write(HDR)
        f.write(f"att_level\t{tr.mean()}\ntau_log\t{PLANTED_TAU}\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 7)
