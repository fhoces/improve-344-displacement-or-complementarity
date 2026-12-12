"""Execution tests. Writes only 'passed' or 'failed' per check to test/RESULT.txt (and the prop99 pair, real public
data, to out/checks_prop99.tsv through test_sdid_prop99.py). Made-up files live in test/tmp and are deleted at the
end. Usage: python3 run_tests.py [--reps 200] [--keep]"""
import argparse
import importlib.util as iu
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "code")
TMP = os.path.join(HERE, "tmp")
PY = sys.executable
results = []


def rec(name, ok):
    results.append((name, "passed" if ok else "failed"))


def run(args):
    p = subprocess.run([PY, "-I"] + args, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr)
    return p.returncode == 0


def load(name):
    spec = iu.spec_from_file_location(name.replace(".py", "").replace("0", "m0", 1), os.path.join(CODE, name))
    m = iu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def kv(path):
    return dict(l.rstrip("\n").split("\t") for l in open(path) if not l.startswith("#"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    os.makedirs(TMP, exist_ok=True)
    sys.path.insert(0, CODE)

    # 1. scores on a hand example: tasks E1 (imp 4), E2 (imp 2), E0 (imp 2) -> automation 0.625, augmentation 0.375
    s03 = load("03_scores.py")
    t = pd.DataFrame({"soc": ["A"] * 3, "task_id": [1, 2, 3], "importance": [4.0, 2.0, 2.0]})
    l = pd.DataFrame({"soc": ["A"] * 3, "task_id": [1, 2, 3], "label": ["E1", "E2", "E0"]})
    r = s03.scores(t, l).iloc[0]
    rec("scores_hand_example", abs(r.automation - 0.625) < 1e-12 and abs(r.augmentation - 0.375) < 1e-12)
    l3 = l.assign(label=["E3", "E3", "E0"])
    r3 = s03.scores(t, l3).iloc[0]
    rec("scores_E3_weight_zero_but_exposed", abs(r3.automation) < 1e-12 and abs(r3.augmentation - 0.375) < 1e-12)

    # 2. labels: prompt holds the whole rubric; stub client parses
    m02 = load("02_labels.py")
    p = m02.build_prompt("Occupation", "Task text")
    rec("labels_prompt_has_E0_to_E3", all(f"## E{k}" in p for k in range(4)) and "Task text" in p)
    tl = m02.label_tasks(pd.DataFrame({"soc": ["A", "A"], "task_id": [1, 2], "task": ["x", "y"]}),
                         m02.StubClient(lambda pr: "E2"))
    rec("labels_stub_client_parse", list(tl.label) == ["E2", "E2"])

    # 3. whole chain on made-up files
    ok = run([os.path.join(HERE, "make_test_data.py"), TMP])
    ok = ok and run([os.path.join(CODE, "03_scores.py"), "--tasks", f"{TMP}/tasks.csv", "--labels",
                     f"{TMP}/labels.csv", "--out", f"{TMP}/scores.csv"])
    ok = ok and run([os.path.join(CODE, "04_panel.py"), "--postings", f"{TMP}/postings.csv", "--scores",
                     f"{TMP}/scores.csv", "--out", f"{TMP}/panel.csv"])
    rec("chain_01_scores_and_panel_run", ok)
    panel = pd.read_csv(f"{TMP}/panel.csv", dtype={"firm_id": str})
    nu = panel["unit"].nunique()
    rec("panel_balanced_22_quarters", len(panel) == nu * 22 and panel.groupby("unit").size().eq(22).all())
    rec("panel_quartile_2_dropped", set(panel["quartile"]) <= {1, 3, 4})
    ok = run([os.path.join(CODE, "05_sdid.py"), "--panel", f"{TMP}/panel.csv", "--out-prefix", f"{TMP}/sdid",
              "--reps", str(a.reps)])
    rec("chain_05_sdid_runs", ok)
    ok = run([os.path.join(CODE, "06_poisson.py"), "--panel", f"{TMP}/panel.csv", "--omega", f"{TMP}/sdid_omega.csv",
              "--out", f"{TMP}/poisson.tsv"])
    rec("chain_06_poisson_runs", ok)
    truth = kv(f"{TMP}/truth.tsv")
    sd = kv(f"{TMP}/sdid_estimate.tsv")
    po = kv(f"{TMP}/poisson.tsv")
    att, tau_log = float(truth["att_level"]), float(truth["tau_log"])
    rec("sdid_planted_effect_in_95_interval",
        abs(float(sd["tau"]) - att) <= 1.96 * float(sd["se"]))
    rec("poisson_planted_effect_in_95_interval", abs(float(po["tau"]) - tau_log) <= 1.96 * float(po["se"]))

    # 4. numpy SDID against R synthdid on the made-up matrix (estimate exact, bootstrap se within 25 percent)
    m05 = load("05_sdid.py")
    Y, N0, T0, units, firms = m05.panel_matrix(panel)
    np.savetxt(f"{TMP}/Y.csv", Y, delimiter=",")
    subprocess.run(["Rscript", os.path.join(HERE, "synthdid_boot_oracle.R"), f"{TMP}/Y.csv", str(N0), str(T0),
                    str(a.reps), f"{TMP}/r_sdid.tsv"], capture_output=True)
    rs = kv(f"{TMP}/r_sdid.tsv")
    rec("sdid_vs_R_estimate_1e-6", abs(float(sd["tau"]) - float(rs["tau"])) <= 1e-6 * max(1, abs(float(rs["tau"]))))
    rec("sdid_bootstrap_se_vs_R_within_25pct", abs(float(sd["se"]) / float(rs["se"]) - 1) < 0.25)

    # 5. Poisson routine against statsmodels (unit dummies) and fixest, with one all-zero unit added
    import ppml
    import statsmodels.api as sm
    om = pd.read_csv(f"{TMP}/sdid_omega.csv")
    m06 = load("06_poisson.py")
    w = m06.unit_weights(panel, om, "mean")
    pz = panel.copy()
    z = pz[pz["unit"] == pz["unit"].iloc[0]].copy()
    z["unit"], z["y"], z["firm_id"] = "ZERO_q3", 0.0, "FZERO"
    z["treated"] = 0
    pz = pd.concat([pz, z], ignore_index=True)
    w.loc["ZERO_q3"] = 0.01
    pz["D"] = pz["treated"] * pz["post"]
    pz["w"] = pz["unit"].map(w)
    units_sorted = np.unique(pz["unit"].values)
    res = ppml.fit(pz["y"], pz["D"], pz["unit"], pz["t"], w_unit=w.reindex(units_sorted).values,
                   cluster=pz["firm_id"].values)
    rec("ppml_drops_all_zero_unit", res["units_dropped_all_zero"] == 1 and res["nobs"] == len(panel))
    pk = pz[pz["w"] > 0]
    pk = pk[pk.groupby("unit")["y"].transform("sum") > 0]
    X = pd.get_dummies(pk[["unit", "t"]].astype(str), drop_first=False, dtype=float)
    X = X.drop(columns=[c for c in X.columns if c.startswith("t_")][:1])
    X.insert(0, "D", pk["D"].values)
    g = sm.GLM(pk["y"].values, X.values, family=sm.families.Poisson(), var_weights=pk["w"].values).fit(tol=1e-12)
    rec("ppml_vs_statsmodels_dummies_1e-6", abs(g.params[0] - res["tau"]) < 1e-6)
    pk[["y", "D", "unit", "t", "w", "firm_id"]].to_csv(f"{TMP}/pz.csv", index=False)
    res2 = ppml.fit(pk["y"], pk["D"], pk["unit"], pk["t"],
                    w_unit=pk.groupby("unit")["w"].first().reindex(np.unique(pk["unit"])).values,
                    cluster=pk["firm_id"].values)
    subprocess.run(["Rscript", os.path.join(HERE, "fixest_oracle.R"), f"{TMP}/pz.csv", f"{TMP}/fx.tsv"],
                   capture_output=True)
    fx = kv(f"{TMP}/fx.tsv")
    rec("ppml_vs_fixest_estimate_1e-6", abs(float(fx["tau"]) - res2["tau"]) < 1e-6)
    rec("ppml_vs_fixest_clustered_se_1e-4_relative", abs(float(fx["se"]) / res2["se"] - 1) < 1e-4)

    # 7. run_all.py end to end on the real O*NET 27.2 task list with MADE UP labels and postings (runs or not)
    rng = np.random.default_rng(3)
    tk = pd.read_csv(os.path.join(HERE, "..", "out", "tasks.csv"))
    lab = tk[["soc", "task_id"]].assign(label=rng.choice(["E0", "E1", "E2", "E3"], size=len(tk), p=[.55, .28, .16, .01]))
    with open(f"{TMP}/ra_labels.csv", "w") as f:
        f.write("# MADE UP, FOR EXECUTION ONLY\n")
        lab.to_csv(f, index=False)
    socs = tk["soc"].unique()
    rows = []
    for fi in range(30):
        for o in rng.choice(socs, 25, replace=False):
            for d in pd.date_range("2019-01-15", "2024-06-15", freq="MS")[::2]:
                for _ in range(rng.poisson(1.5)):
                    rows.append((len(rows), f"F{fi}", (d + pd.Timedelta(days=14)).strftime("%Y-%m-%d"), o))
    with open(f"{TMP}/ra_postings.csv", "w") as f:
        f.write("# MADE UP, FOR EXECUTION ONLY\n")
        pd.DataFrame(rows, columns=["posting_id", "firm_id", "date", "occ"]).to_csv(f, index=False)
    ok = run([os.path.join(CODE, "run_all.py"), "--labels", f"{TMP}/ra_labels.csv", "--postings",
              f"{TMP}/ra_postings.csv", "--work", f"{TMP}/ra", "--reps", "5"])
    rec("run_all_end_to_end_on_onet27_2_tasks", ok and os.path.exists(f"{TMP}/ra/poisson.tsv"))

    # 6. SDID on real public data (prop99) against R
    p = subprocess.run([PY, "-I", os.path.join(HERE, "test_sdid_prop99.py")], capture_output=True, text=True)
    for line in p.stdout.splitlines():
        k, v = line.split("\t")
        results.append((k, v))

    with open(os.path.join(HERE, "RESULT.txt"), "w") as f:
        f.write("Execution tests of the code of row 344 (made-up files: verdicts only; prop99 is real public data)\n")
        for k, v in results:
            f.write(f"{k}\t{v}\n")
    if not a.keep:
        shutil.rmtree(TMP)
    print(open(os.path.join(HERE, "RESULT.txt")).read(), end="")


if __name__ == "__main__":
    main()
