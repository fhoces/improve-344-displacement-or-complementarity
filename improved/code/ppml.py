"""Weighted Poisson regression with unit and period fixed effects, unit effects concentrated out.

Model: E(y_it) = exp(tau * D_it + a_i + b_t), D_it = treated_i x post_t. With the unit effects concentrated out,
the weighted log-likelihood is sum_i w_i [sum_t y_it eta_it - Y_i log sum_t exp(eta_it)], eta_it = x_it'theta,
theta = (tau, b_2..b_T), Y_i = sum_t y_it. Units with Y_i = 0 carry no information and are dropped (as R fixest
fepois and Stata ppmlhdfe do). Newton steps on the concentrated likelihood. Standard errors clustered by a group
variable (firm in the paper): V = H^-1 (sum_g S_g S_g') H^-1 x G/(G-1), with unit scores, the unit effects nested
in the clusters. Checked against statsmodels GLM with unit dummies and R fixest::fepois (test/).
"""
import numpy as np


def fit(y, D, unit, period, w_unit=None, cluster=None, tol=1e-12, max_iter=100):
    y = np.asarray(y, float)
    D = np.asarray(D, float)
    units, ui = np.unique(np.asarray(unit), return_inverse=True)
    periods, ti = np.unique(np.asarray(period), return_inverse=True)
    N, T = len(units), len(periods)
    w = np.ones(N) if w_unit is None else np.asarray(w_unit, float)
    Ytot = np.bincount(ui, weights=y, minlength=N)
    keep_u = Ytot > 0
    keep = keep_u[ui]
    y, D, ui, ti = y[keep], D[keep], ui[keep], ti[keep]
    # re-index kept units
    kept = np.flatnonzero(keep_u)
    remap = -np.ones(N, int)
    remap[kept] = np.arange(len(kept))
    ui = remap[ui]
    Nk = len(kept)
    w = w[kept]
    Ytot = Ytot[kept]
    # design: D and period dummies 2..T
    K = 1 + T - 1
    X = np.zeros((len(y), K))
    X[:, 0] = D
    m = ti > 0
    X[np.flatnonzero(m), ti[m]] = 1.0
    theta = np.zeros(K)
    for it in range(max_iter):
        eta = X @ theta
        # p_it = exp(eta_it) / sum_s exp(eta_is) within unit (stable)
        mx = np.full(Nk, -np.inf)
        np.maximum.at(mx, ui, eta)
        e = np.exp(eta - mx[ui])
        den = np.bincount(ui, weights=e, minlength=Nk)
        p = e / den[ui]
        r = y - Ytot[ui] * p
        wi = w[ui]
        grad = X.T @ (wi * r)
        # Hessian: sum_i w_i Y_i [sum_t p x x' - (sum_t p x)(sum_t p x)']
        px = np.zeros((Nk, K))
        for k in range(K):
            px[:, k] = np.bincount(ui, weights=p * X[:, k], minlength=Nk)
        Hm = (X * (wi * Ytot[ui] * p)[:, None]).T @ X - (px * (w * Ytot)[:, None]).T @ px
        step = np.linalg.solve(Hm, grad)
        theta = theta + step
        if np.max(np.abs(step)) < tol:
            break
    # scores per unit at the solution
    eta = X @ theta
    mx = np.full(Nk, -np.inf)
    np.maximum.at(mx, ui, eta)
    e = np.exp(eta - mx[ui])
    den = np.bincount(ui, weights=e, minlength=Nk)
    p = e / den[ui]
    r = y - Ytot[ui] * p
    wi = w[ui]
    px = np.zeros((Nk, K))
    for k in range(K):
        px[:, k] = np.bincount(ui, weights=p * X[:, k], minlength=Nk)
    Hm = (X * (wi * Ytot[ui] * p)[:, None]).T @ X - (px * (w * Ytot)[:, None]).T @ px
    S_unit = np.zeros((Nk, K))
    for k in range(K):
        S_unit[:, k] = np.bincount(ui, weights=wi * r * X[:, k], minlength=Nk)
    if cluster is None:
        g_of_unit = np.arange(Nk)
    else:
        cl = np.asarray(cluster)
        # cluster of each unit (first observation of the unit)
        cl_unit = {}
        for u_, c_ in zip(np.asarray(unit)[keep], cl[keep]):
            cl_unit.setdefault(u_, c_)
        labs = np.array([cl_unit[u_] for u_ in units[kept]])
        _, g_of_unit = np.unique(labs, return_inverse=True)
    G = int(g_of_unit.max()) + 1
    S = np.zeros((G, K))
    np.add.at(S, g_of_unit, S_unit)
    Hinv = np.linalg.inv(Hm)
    V = Hinv @ (S.T @ S) @ Hinv * G / (G - 1)
    return {"tau": float(theta[0]), "se": float(np.sqrt(V[0, 0])), "theta": theta, "nobs": int(len(y)),
            "units_dropped_all_zero": int(N - Nk), "clusters": G, "iterations": it + 1}
