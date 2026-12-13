"""
baselines.py -- AR, ROAR and G-DiRRAc recourse baselines for a linear
deployed classifier, plus the bootstrap classifier ensemble used by G-DiRRAc.
Imported by real_split_plausibility.py, model_family_shift.py, runtime.py,
pareto_real_split.py, synthetic_ring.py and semisynthetic_gmc.py.
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

_EPS = 1e-6   # strict-feasibility buffer, in score units


def _feasible_init(x0, con, direction):
    d = direction / (direction @ direction)
    t_hi, step = 0.0, max(1.0, float(np.abs(x0 @ direction)) + 1.0)
    for _ in range(200):
        if np.min(np.atleast_1d(con(x0 + t_hi * d))) >= 0.0:
            break
        t_hi += step
        step *= 1.5
    else:
        return x0 + t_hi * d
    t_lo = max(0.0, t_hi - step / 1.5)
    for _ in range(60):
        t_mid = 0.5 * (t_lo + t_hi)
        if np.min(np.atleast_1d(con(x0 + t_mid * d))) >= 0.0:
            t_hi = t_mid
        else:
            t_lo = t_mid
    return x0 + t_hi * d


def _project(x0, con, z_init):
    if np.min(np.atleast_1d(con(x0))) >= 0.0:
        return x0.copy()
    res = minimize(lambda z: float(np.sum((z - x0) ** 2)), z_init, method="SLSQP",
                   constraints=[{"type": "ineq", "fun": con}],
                   options={"maxiter": 300, "ftol": 1e-10})
    z = res.x
    if (not np.isfinite(z).all()) or np.min(np.atleast_1d(con(z))) < -1e-7:
        return z_init
    return z


def recourse_ar(x0, w, b):
    w = np.asarray(w, np.float64); x0 = np.asarray(x0, np.float64); b = float(b)
    score = float(w @ x0 + b)
    if score >= _EPS:
        return x0.copy()
    return x0 + ((_EPS - score) / float(w @ w)) * w


def recourse_roar(x0, w, b, delta_frac=0.20, delta_b=0.0):
    w = np.asarray(w, np.float64); x0 = np.asarray(x0, np.float64); b = float(b)
    nw = float(np.linalg.norm(w))
    dw = delta_frac * nw
    if dw >= nw:
        raise ValueError("delta_w >= ||w||: uncertainty set can flip the classifier")
    con = lambda z: float(w @ z + b - dw * np.linalg.norm(z) - delta_b - _EPS)
    return _project(x0, con, _feasible_init(x0, con, w))


def _bootstrap_classifiers(X_train, y_train, B=50, frac=0.7, seed=0):
    rng = np.random.default_rng(seed)
    n = len(X_train)
    out = []
    for _ in range(B):
        idx = rng.choice(n, size=int(frac * n), replace=True)
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        clf.fit(X_train[idx], y_train[idx])
        out.append((clf.coef_.ravel().astype(np.float64), float(clf.intercept_[0])))
    return out


def recourse_gdirrac(x0, ensemble, delta_dro=0.05, rho=0.0):
    x0 = np.asarray(x0, np.float64)
    Theta = np.array([np.append(np.asarray(w, np.float64), float(b))
                      for (w, b) in ensemble])
    mu = Theta.mean(axis=0)
    Sigma = np.cov(Theta, rowvar=False)
    kappa = float(norm.ppf(1.0 - delta_dro))

    def con(z):
        zt = np.append(z, 1.0)
        var = float(zt @ Sigma @ zt)
        return float(mu @ zt - kappa * np.sqrt(max(var, 0.0))
                     - rho * float(np.linalg.norm(zt)) - _EPS)

    return _project(x0, con, _feasible_init(x0, con, mu[:-1]))


