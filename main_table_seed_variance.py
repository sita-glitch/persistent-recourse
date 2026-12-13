"""
main_table_seed_variance.py -- seed-averaged version of Table 2, covering
all reported methods and metrics (M_2, TopoPlaus, LOF, cost).

Runs real_split_plausibility.py's pipeline across independent seeds,
varying the present/train-test draw, the S_eps subsample draw, and the
M_2 bootstrap ensemble; the PRESENT/FUTURE partition itself (a fixed
quantile cutoff) stays fixed. Reimplements build_s_eps() and the
recourse methods locally rather than importing phcr_core.py/baselines.py,
since averaging the exact method Table 2 reports requires matching its
logic exactly. 
Run:
    python main_table_seed_variance.py --dataset adult --n-seeds 10 --isolate-seeds
    python main_table_seed_variance.py --dataset heloc --n-seeds 10
    python main_table_seed_variance.py --dataset gmc --n-seeds 10 --isolate-seeds

Output (per dataset):
    main_table_seeds_{dataset}.csv          (one row per seed per method)
    main_table_seeds_summary_{dataset}.csv  (mean+/-std across seeds, per method per metric)
"""

import argparse
import json
import subprocess
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors, kneighbors_graph
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import dijkstra
from scipy.stats import norm
from gudhi.dtm_rips_complex import DTMRipsComplex

warnings.filterwarnings("ignore")

_EPS = 1e-6
N_BOOTSTRAP = 100
BOOT_FRAC = 0.20
MASS = 0.10
N_SUB = 300
PCA_DIM = 10
MIN_PERS_FRAC = 0.05
DELTA_FRAC_ROAR = 0.20
DELTA_DRO_GDIRRAC = 0.05
DEPTH_FRAC = 0.50

SPLIT_FEATURE = {"adult": "age", "heloc": "x10", "gmc": "age"}
PRESENT_FRAC_BY_DATASET = {"adult": 0.80, "heloc": 0.50, "gmc": 0.80}



def build_s_eps(X_fav, seed=0):
    rng = np.random.default_rng(seed)
    n_sub = min(N_SUB, len(X_fav))
    sub = rng.choice(len(X_fav), n_sub, replace=False)
    X = X_fav[sub]
    pca = PCA(n_components=min(PCA_DIM, X.shape[1], n_sub - 1),
              random_state=seed).fit(X)
    X_lat = pca.transform(X).astype(np.float64)
    k = max(1, int(np.ceil(MASS * n_sub)))
    D = squareform(pdist(X_lat))
    dtm = np.sqrt((np.sort(D ** 2, axis=1)[:, 0:k + 1]).mean(axis=1))
    st = DTMRipsComplex(points=X_lat, k=k).create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    diag = st.persistence()
    by_dim = defaultdict(list)
    for dim, (b, d) in diag:
        by_dim[dim].append((b, d))
    cutoffs = {}
    for dim, items in by_dim.items():
        finite_p = [d - b for b, d in items if d != float("inf")]
        cutoffs[dim] = MIN_PERS_FRAC * max(finite_p) if finite_p else 0.0
    pairs = st.persistence_pairs()
    pair_vertices = set()
    for sb, sd in pairs:
        if len(sb) == 0:
            continue
        bv = st.filtration(sb)
        dv = st.filtration(sd) if len(sd) > 0 else float("inf")
        pers = (dv - bv) if dv != float("inf") else float("inf")
        dim = len(sb) - 1
        if pers == float("inf"):
            if dim != 0:
                continue
        else:
            if pers < cutoffs.get(dim, 0.0) - 1e-9:
                continue
        for v in sb:
            pair_vertices.add(int(v))
        if len(sd) > 0:
            for v in sd:
                pair_vertices.add(int(v))
    V = sorted(pair_vertices)
    return X[V], dtm[V]


def naive(x, X_fav, w, b):
    valid = (X_fav @ w + b) >= 0
    pool = X_fav[valid] if valid.any() else X_fav
    return pool[int(np.argmin(np.linalg.norm(pool - x, axis=1)))]


def face_setup(X_fav, w, b, k=10):
    A = kneighbors_graph(X_fav, k, mode="distance", include_self=False)
    A = A.maximum(A.T)
    valid = (X_fav @ w + b) >= 0
    if valid.any():
        _, _, sources = dijkstra(A, directed=False, indices=np.where(valid)[0],
                                  return_predecessors=True, min_only=True)
    else:
        sources = np.full(len(X_fav), -1, dtype=np.int64)
    return valid, sources


def face(x, X_fav, valid, sources):
    d = np.linalg.norm(X_fav - x, axis=1)
    start = int(np.argmin(d))
    end = int(sources[start]) if sources[start] != -9999 else -1
    if end < 0 or not valid[end]:
        if valid.any():
            c = X_fav[valid]
            return c[int(np.argmin(np.linalg.norm(c - x, axis=1)))]
        return X_fav[start]
    return X_fav[end]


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
    Theta = np.array([np.append(np.asarray(w, np.float64), float(b)) for (w, b) in ensemble])
    mu = Theta.mean(axis=0)
    Sigma = np.cov(Theta, rowvar=False)
    kappa = float(norm.ppf(1.0 - delta_dro))

    def con(z):
        zt = np.append(z, 1.0)
        var = float(zt @ Sigma @ zt)
        return float(mu @ zt - kappa * np.sqrt(max(var, 0.0)) - rho * float(np.linalg.norm(zt)) - _EPS)

    return _project(x0, con, _feasible_init(x0, con, mu[:-1]))


def phcr(x, S_X, w, b):
    valid = (S_X @ w + b) >= 0
    pool = S_X[valid] if valid.any() else S_X
    return pool[int(np.argmin(np.linalg.norm(pool - x, axis=1)))]


def rphcr(x, S_X, S_dtm, thr, w, b):
    """Algorithm 1 (RPHCR): nearest accepted support vertex with DTM <= thr.
    If no deep vertex is accepted, fall back to all accepted vertices (PHCR)."""
    acc = (S_X @ w + b) >= 0
    pool = S_X[(S_dtm <= thr) & acc]
    if len(pool) == 0:
        pool = S_X[acc] if acc.any() else S_X
    return pool[int(np.argmin(np.linalg.norm(pool - x, axis=1)))]



def run_once(dataset, seed=0):
    P = np.load(f"processed_{dataset}.npz", allow_pickle=True)
    X, y = P["X"], P["y"]
    feature_names = list(P["feature_names"])

    feat_name = SPLIT_FEATURE[dataset]
    if feat_name not in feature_names:
        feat_name = feature_names[0]
    feat_idx = feature_names.index(feat_name)
    values = X[:, feat_idx]
    present_frac = PRESENT_FRAC_BY_DATASET[dataset]
    cutoff = float(np.quantile(values, 1.0 - present_frac))
    present_mask = values >= cutoff
    present_idx = np.where(present_mask)[0]
    future_idx = np.where(~present_mask)[0]

    X_pres, y_pres = X[present_idx], y[present_idx]
    X_fut, y_fut = X[future_idx], y[future_idx]

    
    rng2 = np.random.default_rng(seed + 1)
    perm_p = rng2.permutation(len(X_pres))
    n_pt = int(0.80 * len(X_pres))
    pt_idx = perm_p[:n_pt]; ts_idx = perm_p[n_pt:]
    X_tr, y_tr = X_pres[pt_idx], y_pres[pt_idx]
    X_te, y_te = X_pres[ts_idx], y_pres[ts_idx]

    X_fav_pres = X_tr[y_tr == 1]
    X_fav_fut = X_fut[y_fut == 1]
    if len(X_fav_pres) < 5 or len(X_fav_fut) < 5:
        return None

    clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs",
                              class_weight="balanced").fit(X_tr, y_tr)
    w_p = clf.coef_.ravel().astype(np.float64)
    b_p = float(clf.intercept_[0])

    
    Spres_X, Spres_dtm = build_s_eps(X_fav_pres, seed=seed)
    Sfut_X, Sfut_dtm = build_s_eps(X_fav_fut, seed=seed)
    if len(Spres_X) == 0 or len(Sfut_X) < 2:
        return None

    
    W_boot = np.empty((N_BOOTSTRAP, X.shape[1]), dtype=np.float64)
    b_boot = np.empty(N_BOOTSTRAP, dtype=np.float64)
    rng_b = np.random.default_rng(seed + 2)
    for j in range(N_BOOTSTRAP):
        idx = rng_b.choice(len(X_fut), size=max(2, int(BOOT_FRAC * len(X_fut))), replace=False)
        if y_fut[idx].sum() == 0 or y_fut[idx].sum() == len(idx):
            idx = rng_b.choice(len(X_fut), size=len(idx), replace=True)
        clf_b = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs",
                                    class_weight="balanced").fit(X_fut[idx], y_fut[idx])
        W_boot[j] = clf_b.coef_.ravel()
        b_boot[j] = float(clf_b.intercept_[0])

    face_valid, face_sources = face_setup(X_fav_pres, w_p, b_p)

    rejected = X_te[(X_te @ w_p + b_p) < 0.0]
    if len(rejected) == 0:
        return None

    thr_present = float(np.quantile(Spres_dtm, DEPTH_FRAC))
    ensemble = _bootstrap_classifiers(X_tr, y_tr, B=50, seed=seed + 3)  # G-DiRRAc, seed-dependent

    try:
        methods = {
            "AR":       lambda x: recourse_ar(x, w_p, b_p),
            "ROAR":     lambda x: recourse_roar(x, w_p, b_p, delta_frac=DELTA_FRAC_ROAR),
            "G-DiRRAc": lambda x: recourse_gdirrac(x, ensemble, delta_dro=DELTA_DRO_GDIRRAC),
            "naive":    lambda x: naive(x, X_fav_pres, w_p, b_p),
            "FACE":     lambda x: face(x, X_fav_pres, face_valid, face_sources),
            "PHCR":     lambda x: phcr(x, Spres_X, w_p, b_p),
            "RPHCR":    lambda x: rphcr(x, Spres_X, Spres_dtm, thr_present, w_p, b_p),
        }
        Z = {m: np.array([fn(x) for x in rejected]) for m, fn in methods.items()}
    except ValueError:
        return None

    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_fav_fut)
    iso = IsolationForest(n_estimators=100, random_state=seed).fit(X_fav_fut)
    knn_fut = NearestNeighbors(n_neighbors=5).fit(X_fav_fut)   # kNN column, matches Table 2
    knn_topo = NearestNeighbors(n_neighbors=1).fit(Sfut_X)     # TopoPlaus only
    topo_scale = float(np.median(pdist(Sfut_X))) if len(Sfut_X) > 1 else 1.0

    out = {}
    for m, Zm in Z.items():
        m1_arr = ((Zm @ w_p + b_p) >= 0).astype(float)
        scores_b = Zm @ W_boot.T + b_boot
        m2_arr = (scores_b >= 0).mean(axis=1)
        dists_topo = knn_topo.kneighbors(Zm, n_neighbors=1)[0].ravel()
        topo_arr = (dists_topo <= topo_scale).astype(float)
        knn_arr = knn_fut.kneighbors(Zm, return_distance=True)[0].mean(axis=1)
        lof_arr = -lof.score_samples(Zm)
        iso_arr = -iso.score_samples(Zm)
        cost_arr = np.linalg.norm(Zm - rejected, axis=1)
        out[f"{m}_M1"] = float(m1_arr.mean())
        out[f"{m}_M2"] = float(m2_arr.mean())
        out[f"{m}_topo"] = float(topo_arr.mean())
        out[f"{m}_knn"] = float(knn_arr.mean())
        out[f"{m}_lof"] = float(lof_arr.mean())
        out[f"{m}_iso"] = float(iso_arr.mean())
        out[f"{m}_cost"] = float(cost_arr.mean())
    out["n_rejected"] = len(rejected)
    return out


METHODS_ORDER = ["AR", "ROAR", "G-DiRRAc", "naive", "FACE", "PHCR", "RPHCR"]
METRICS_ORDER = ["M1", "M2", "topo", "knn", "lof", "iso", "cost"]



def _run_seed_isolated(dataset, seed, timeout=900):
    cmd = [sys.executable, __file__, "--dataset", dataset, "--_single-seed", str(seed)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"  seed={seed}: timed out after {timeout}s, skipped")
        return None
    if proc.returncode != 0:
        print(f"  seed={seed}: worker exited with code {proc.returncode} "
              f"(likely native crash), skipped")
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("SEED_RESULT:"):
            payload = line[len("SEED_RESULT:"):]
            return None if payload == "null" else json.loads(payload)
    return None


def main(dataset, n_seeds, isolate=False, max_extra=10):
    print(f"[Table 2 seed variance] {dataset}: {n_seeds} seeds "
          f"(train/test draw + S_eps subsample + M_2 bootstrap all vary)"
          + (" [isolated]" if isolate else ""))
    rows = []
    seed = 0
    attempts = 0
    max_attempts = n_seeds + max_extra
    while len(rows) < n_seeds and attempts < max_attempts:
        attempts += 1
        t0 = time.time()
        r = _run_seed_isolated(dataset, seed) if isolate else run_once(dataset, seed=seed)
        if r is not None:
            r["seed"] = seed
            rows.append(r)
            print(f"  seed={seed:2d}  n_rejected={r['n_rejected']:5d}  "
                  f"PHCR_M2={r['PHCR_M2']:.3f}  RPHCR_M2={r['RPHCR_M2']:.3f}  "
                  f"({time.time()-t0:.1f}s)")
        else:
            print(f"  seed={seed}: degenerate/crashed, skipped")
        seed += 1
    if len(rows) < n_seeds:
        print(f"  WARNING: only {len(rows)}/{n_seeds} valid seeds collected.")

    df = pd.DataFrame(rows)
    df.to_csv(f"main_table_seeds_{dataset}.csv", index=False)

    summary_rows = []
    print(f"\nSummary (mean +/- std across {len(df)} seeds):")
    for m in METHODS_ORDER:
        for metric in METRICS_ORDER:
            col = f"{m}_{metric}"
            if col not in df.columns:
                continue
            mu, sd = df[col].mean(), df[col].std()
            summary_rows.append({"method": m, "metric": metric, "mean": mu, "std": sd})
            print(f"  {col:16s}: {mu:.4f} +/- {sd:.4f}")
    pd.DataFrame(summary_rows).to_csv(f"main_table_seeds_summary_{dataset}.csv", index=False)
    print(f"\nSaved main_table_seeds_{dataset}.csv and main_table_seeds_summary_{dataset}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "heloc", "gmc"])
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--isolate-seeds", action="store_true",
                     help="run each seed in its own subprocess so a native "
                          "crash on one seed doesn't lose the whole batch "
                          "(recommended for GMC)")
    ap.add_argument("--_single-seed", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a._single_seed is not None:
        r = run_once(a.dataset, seed=a._single_seed)
        print("SEED_RESULT:" + (json.dumps(r) if r is not None else "null"))
        sys.exit(0)

    main(a.dataset, a.n_seeds, isolate=a.isolate_seeds)
