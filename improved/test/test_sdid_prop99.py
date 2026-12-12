"""Test: the numpy SDID (code/sdid.py) against R synthdid 0.0.9 on california_prop99 (real public data bundled
with the R package; test oracle only). Writes passed or failed lines to stdout; run_tests.sh collects them."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from sdid import sdid_estimate  # noqa: E402

o = os.path.join(HERE, "oracle")
Y = pd.read_csv(os.path.join(o, "prop99_Y.csv"), index_col=0).values
r = dict(l.strip().split("\t") for l in open(os.path.join(o, "prop99_r.tsv")))
tau_r, N0, T0 = float(r["tau"]), int(r["N0"]), int(r["T0"])
om_r = pd.read_csv(os.path.join(o, "prop99_omega.csv"))["omega"].values
lam_r = pd.read_csv(os.path.join(o, "prop99_lambda.csv"))["lambda"].values
tau, om, lam = sdid_estimate(Y, N0, T0)
ok_tau = abs(tau - tau_r) <= 1e-6 * abs(tau_r)
ok_w = np.max(np.abs(om - om_r)) < 1e-6 and np.max(np.abs(lam - lam_r)) < 1e-6
ok_pub = round(tau, 1) == -15.6
print(f"sdid_prop99_tau_vs_R\t{'passed' if ok_tau else 'failed'}")
print(f"sdid_prop99_weights_vs_R\t{'passed' if ok_w else 'failed'}")
print(f"sdid_prop99_vs_published_-15.6\t{'passed' if ok_pub else 'failed'}")
# real public data: the pair of numbers may be written to out/checks.txt
with open(os.path.join(HERE, "..", "out", "checks_prop99.tsv"), "w") as f:
    f.write(f"python_tau\t{tau:.9f}\nR_synthdid_tau\t{tau_r:.9f}\nmax_abs_diff_omega\t{np.max(np.abs(om - om_r)):.2e}\n"
            f"max_abs_diff_lambda\t{np.max(np.abs(lam - lam_r)):.2e}\n")
