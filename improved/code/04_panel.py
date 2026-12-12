"""Block 4: the firm by quartile by quarter panel of job postings.

PAPER lines 424 to 429: postings are counted "by firm and quarter, beginning in 2019", "for each quartile within
each firm". Lines 476 to 477: treated = top quartile, controls = quartiles 3 and 4, quartile 2 dropped.
Lines 527 to 528: pre period 2019Q1 to 2022Q3, post period 2022Q4 to 2024Q2 (22 quarters in all).

Input layout (postings, CSV): posting_id, firm_id, date (YYYY-MM-DD), occ (an O*NET-SOC code like 15-1252.00,
or a six-digit SOC code like 15-1252, see --occ-match).
Input (scores): the output of 03_scores.py.

Switches:
  --score automation|augmentation   which quartile defines treatment (default automation, Table 7 columns 1-2)
  --occ-match onet|soc6             onet: the posting carries an O*NET-SOC code (default; as far as we know
                                    Lightcast postings carry one, not checked). soc6: the posting carries a
                                    six-digit SOC; it takes the quartile of the mean score of the O*NET-SOC
                                    codes that share those six digits.
  --units any|all3                  any: a firm-quartile enters if it has at least one posting in the window
                                    (default); all3: only firms with postings in quartiles 1, 3 and 4.
  --zero-fill yes|no                fill firm-quartile-quarters with no posting by 0 (default yes: balanced panel)
Usage: python3 04_panel.py --postings P.csv --scores ../out/scores.csv --out ../out/panel.csv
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

FIRST, LAST, POST = "2019Q1", "2024Q2", "2022Q4"


def quartiles_for_postings(post, scores, score="automation", occ_match="onet"):
    q = f"q_{score}"
    if occ_match == "onet":
        m = scores[["soc", q]].rename(columns={"soc": "occ", q: "quartile"})
    else:
        s = scores.copy()
        s["occ"] = s["soc"].str[:7]
        g = s.groupby("occ")[score].mean()
        # quartile of the six-digit mean, cut with the same rule as 03_scores.quartile (rank 'first', top = 1)
        r = g.rank(method="first", ascending=False)
        m = pd.DataFrame({"occ": g.index, "quartile": np.ceil(4 * r / len(g)).astype(int).clip(1, 4).values})
    return post.merge(m, on="occ", how="left")


def build_panel(post, scores, score="automation", occ_match="onet", units="any", zero_fill=True):
    p = quartiles_for_postings(post, scores, score, occ_match)
    n_unmatched = int(p["quartile"].isna().sum())
    p = p[p["quartile"].isin([1, 3, 4])].copy()
    p["quarter"] = pd.PeriodIndex(pd.to_datetime(p["date"]), freq="Q").astype(str)
    p = p[(p["quarter"] >= FIRST) & (p["quarter"] <= LAST)]
    c = p.groupby(["firm_id", "quartile", "quarter"]).size().rename("y").reset_index()
    if units == "all3":
        k = c.groupby("firm_id")["quartile"].nunique()
        c = c[c["firm_id"].isin(k[k == 3].index)]
    quarters = [str(x) for x in pd.period_range(FIRST, LAST, freq="Q")]
    if zero_fill:
        u = c[["firm_id", "quartile"]].drop_duplicates()
        full = u.merge(pd.DataFrame({"quarter": quarters}), how="cross")
        c = full.merge(c, on=["firm_id", "quartile", "quarter"], how="left").fillna({"y": 0})
    c["y"] = c["y"].astype(float)
    c["t"] = c["quarter"].map({q: i for i, q in enumerate(quarters)})
    c["treated"] = (c["quartile"] == 1).astype(int)
    c["post"] = (c["quarter"] >= POST).astype(int)
    c["unit"] = c["firm_id"].astype(str) + "_q" + c["quartile"].astype(str)
    return c.sort_values(["treated", "unit", "t"]).reset_index(drop=True), n_unmatched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--postings", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--score", choices=["automation", "augmentation"], default="automation")
    ap.add_argument("--occ-match", choices=["onet", "soc6"], default="onet")
    ap.add_argument("--units", choices=["any", "all3"], default="any")
    ap.add_argument("--zero-fill", choices=["yes", "no"], default="yes")
    a = ap.parse_args()
    post = read_table(a.postings, dtype={"firm_id": str, "occ": str})
    panel, nu = build_panel(post, read_table(a.scores), a.score, a.occ_match, a.units, a.zero_fill == "yes")
    panel.to_csv(a.out, index=False)
    nunits = panel["unit"].nunique()
    print(f"postings_unmatched\t{nu}\nunits\t{nunits}\ntreated_units\t{panel.loc[panel.treated == 1, 'unit'].nunique()}")
    print(f"observations\t{len(panel)}\nbalanced\t{len(panel) == nunits * 22}")


if __name__ == "__main__":
    sys.exit(main())
