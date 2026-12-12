"""Synthetic difference-in-differences (Arkhangelsky, Athey, Hirshberg, Imbens and Wager 2021) in numpy.

Written to follow the defaults of the R package synthdid (function synthdid_estimate): Frank-Wolfe solver for the
unit weights (omega, with intercept, regularization zeta_omega = (N1*T1)^(1/4) * noise level) and the time weights
(lambda, with intercept, zeta_lambda = 1e-6 * noise level), a first pass of 100 iterations, then sparsify (weights
at or below a quarter of the largest set to zero), then up to 10,000 iterations; noise level = standard deviation
of the first differences of the control units' pre-period outcomes. Checked against R synthdid on
california_prop99 (test/test_sdid_prop99.py).
"""
import numpy as np


def _fw_step(A, x, b, eta):
    Ax = A @ x
    half_grad = (Ax - b) @ A + eta * x
    i = int(np.argmin(half_grad))
    d_x = -x.copy()
    d_x[i] = 1 - x[i]
    if np.all(d_x == 0):
        return x
    d_err = A[:, i] - Ax
    step = -(half_grad @ d_x) / (d_err @ d_err + eta * (d_x @ d_x))
    return x + min(1.0, max(0.0, step)) * d_x


def sc_weight_fw(Y, zeta, intercept=True, lam=None, min_decrease=1e-3, max_iter=1000):
    """Y: rows are observations, the last column is the target. Returns weights over the other columns."""
    N0, T0 = Y.shape[0], Y.shape[1] - 1
    lam = np.full(T0, 1.0 / T0) if lam is None else lam.astype(float).copy()
    if intercept:
        Y = Y - Y.mean(axis=0)
    A, b = Y[:, :T0], Y[:, T0]
    eta = N0 * zeta ** 2
    vals = []
    t = 0
    while t < max_iter and (t < 2 or vals[t - 2] - vals[t - 1] > min_decrease ** 2):
        t += 1
        lam = _fw_step(A, lam, b, eta)
        err = A @ lam - b
        vals.append(zeta ** 2 * (lam @ lam) + (err @ err) / N0)
    return lam


def _sparsify(v):
    v = v.copy()
    v[v <= v.max() / 4] = 0
    return v / v.sum()


def collapsed_form(Y, N0, T0):
    N, T = Y.shape
    top = np.column_stack([Y[:N0, :T0], Y[:N0, T0:].mean(axis=1)])
    bot = np.append(Y[N0:, :T0].mean(axis=0), Y[N0:, T0:].mean())
    return np.vstack([top, bot])


def sdid_estimate(Y, N0, T0, omega=None, lam=None, eta_lambda=1e-6, max_iter=10000, max_iter_pre_sparsify=100,
                  sparsify=True):
    """Y: N x T matrix, control units first (N0 rows), pre periods first (T0 columns).
    Returns (tau, omega, lambda)."""
    Y = np.asarray(Y, dtype=float)
    N, T = Y.shape
    N1, T1 = N - N0, T - T0
    noise = np.std(np.diff(Y[:N0, :T0], axis=1), ddof=1)
    eta_omega = (N1 * T1) ** 0.25
    zeta_omega, zeta_lambda = eta_omega * noise, eta_lambda * noise
    min_decrease = 1e-5 * noise
    Yc = collapsed_form(Y, N0, T0)
    lam0 = lam
    lam = sc_weight_fw(Yc[:N0, :], zeta_lambda, True, lam0, min_decrease, max_iter_pre_sparsify)
    if sparsify:
        lam = sc_weight_fw(Yc[:N0, :], zeta_lambda, True, _sparsify(lam), min_decrease, max_iter)
    om0 = omega
    om = sc_weight_fw(Yc[:, :T0].T, zeta_omega, True, om0, min_decrease, max_iter_pre_sparsify)
    if sparsify:
        om = sc_weight_fw(Yc[:, :T0].T, zeta_omega, True, _sparsify(om), min_decrease, max_iter)
    u = np.concatenate([-om, np.full(N1, 1.0 / N1)])
    v = np.concatenate([-lam, np.full(T1, 1.0 / T1)])
    tau = float(u @ Y @ v)
    return tau, om, lam


def bootstrap_se(Y, N0, T0, omega, reps=1000, seed=1, clusters=None, lam=None):
    """Bootstrap standard error as in synthdid's vcov(method='bootstrap'): resample units (or clusters of units)
    with replacement, keep draws with both treated and control units, start from the full-sample weights
    restricted to the drawn controls, re-estimate; se = sqrt((r-1)/r) * sd of the estimates."""
    rng = np.random.default_rng(seed)
    N = Y.shape[0]
    groups = np.arange(N) if clusters is None else np.asarray(clusters)
    ug = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ug}
    est = []
    while len(est) < reps:
        draw = rng.choice(ug, size=len(ug), replace=True)
        ind = np.sort(np.concatenate([members[g] for g in draw]))
        n0 = int((ind < N0).sum())
        if n0 == 0 or n0 == len(ind):
            continue
        om = omega[ind[ind < N0]]
        om = om / om.sum() if om.sum() > 0 else np.full(len(om), 1.0 / len(om))
        est.append(sdid_estimate(Y[ind], n0, T0, omega=om, lam=lam)[0])
    est = np.array(est)
    r = len(est)
    return float(np.sqrt((r - 1) / r) * np.std(est, ddof=1)), est
