"""
real_split_plausibility.py -- single-seed reference run of the Table 2 pipeline.

For each dataset (adult, heloc, gmc) we:
  1. Split into PRESENT (80%) and FUTURE (20%) -- a real data partition.
  2. Train the deployed classifier f_present on PRESENT.
  3. Build S_eps^present from favourable subset of PRESENT.
  4. Build S_eps^future from favourable subset of FUTURE.
  5. Bootstrap 100 classifiers on FUTURE (M_2 evaluation).
  6. For each rejected individual under f_present, compute recourse with
     naive / FACE / PHCR / RPHCR ).
  7. Evaluate:
       - M_1     : f_present(z) >= tau                          (validity now)
       - M_2     : fraction of 100 bootstrap classifiers that accept z
       - TopoPlaus(z) := 1 iff dist(z, V(S_eps^future)) <= scale
                       (1 = topologically plausible under shift)
       - kNN     : average distance to k nearest favourable-future neighbours
       - LOF     : Local Outlier Factor on favourable-future cloud
       - IsoFor  : IsolationForest anomaly score on favourable-future cloud

Run:
    python real_split_plausibility.py --dataset adult

Output:
    real_split_plausibility_{dataset}.csv
"""

import argparse
import numpy as np
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.stats import norm
from scipy.optimize import minimize
from collections import defaultdict
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import (NearestNeighbors, LocalOutlierFactor,
                                kneighbors_graph)
from sklearn.ensemble import IsolationForest
from scipy.sparse.csgraph import dijkstra
from gudhi.dtm_rips_complex import DTMRipsComplex
_EPS_MARGIN = 1e-3   # numerical safety to avoid float32 boundary jitter
_EPS = 1e-6   # strict-feasibility buffer, in score units
SEED = 0
N_BOOTSTRAP  = 100      # bootstrap classifiers for M_2
BOOT_FRAC    = 0.20     # each bootstrap uses 20% of FUTURE
MASS = 0.10
N_SUB = 300
PCA_DIM = 10
MIN_PERS_FRAC = 0.05

# Feature-based stratification: real covariate shift between PRESENT and FUTURE.
# PRESENT = rows in top (PRESENT_FRAC) quantile of the split feature;
# FUTURE  = rows in bottom (1 - PRESENT_FRAC) quantile.
# PRESENT_FRAC is dataset-specific: more aggressive (0.80) on Adult/GMC where
# the split feature is moderately predictive of the target; gentler (0.50) on
# HELOC where the credit-quality features are very target-predictive and a
# steep cutoff produces a future classifier that is barely related to f_present.
SPLIT_FEATURE = {
    "adult": "age",       # cohort shift: older workforce -> younger
    "heloc": "x10",       # mid-tier credit-history feature, less target-pred
    "gmc":   "age",       # age-demographic shift: older -> younger
}
PRESENT_FRAC_BY_DATASET = {
    "adult": 0.80,
    "heloc": 0.50,        # median split: less aggressive shift on HELOC
    "gmc":   0.80,
}

# --------------------------------------------------------------------------
# Build S_epsilon (active subcomplex, paper Definition 8) from a point cloud
# --------------------------------------------------------------------------
def build_s_eps(X_fav):
    rng = np.random.default_rng(0)
    n_sub = min(N_SUB, len(X_fav))
    sub = rng.choice(len(X_fav), n_sub, replace=False)
    X = X_fav[sub]
    pca = PCA(n_components=min(PCA_DIM, X.shape[1], n_sub - 1),
              random_state=0).fit(X)
    X_lat = pca.transform(X).astype(np.float64)
    k = max(1, int(np.ceil(MASS * n_sub)))
    D = squareform(pdist(X_lat))
    dtm = np.sqrt((np.sort(D ** 2, axis=1)[:, 0:k+1]).mean(axis=1))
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
        if len(sb) == 0: continue
        bv = st.filtration(sb)
        dv = st.filtration(sd) if len(sd) > 0 else float("inf")
        pers = (dv - bv) if dv != float("inf") else float("inf")
        dim = len(sb) - 1
        if pers == float("inf"):
            # essential class: keep only for H0 (no death simplex to add)
            if dim != 0:
                continue
        else:
            if pers < cutoffs.get(dim, 0.0) - 1e-9:
                continue
        for v in sb: pair_vertices.add(int(v))
        if len(sd) > 0:
            for v in sd: pair_vertices.add(int(v))
    V = sorted(pair_vertices)
    return X[V], dtm[V]

# --------------------------------------------------------------------------
# Recourse methods
# --------------------------------------------------------------------------
def naive(x, X_fav, w, b):
    valid = (X_fav @ w + b) >= 0
    pool = X_fav[valid] if valid.any() else X_fav
    return pool[int(np.argmin(np.linalg.norm(pool - x, axis=1)))]

def face_setup(X_fav, w, b, k=10):
    A = kneighbors_graph(X_fav, k, mode="distance", include_self=False)
    A = A.maximum(A.T)
    valid = (X_fav @ w + b) >= 0
    if valid.any():
        _, _, sources = dijkstra(A, directed=False,
                                 indices=np.where(valid)[0],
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
    """Walk along `direction` until con(z) >= 0, then bisect for a tight point."""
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
    """min ||z-x0||^2 s.t. con(z) >= 0.  Convex -> SLSQP; z_init must be feasible."""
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
    """Wachter/AR: nearest z with w^T z + b >= 0.

    Projects past the decision boundary by a strict margin (_EPS) rather
    than exactly onto it, so the returned point is genuinely feasible;
    M_1 is therefore 1.000 by construction.
    """
    w = np.asarray(w, np.float64); x0 = np.asarray(x0, np.float64); b = float(b)
    score = float(w @ x0 + b)
    if score >= _EPS:
        return x0.copy()
    return x0 + ((_EPS - score) / float(w @ w)) * w


def recourse_roar(x0, w, b, delta_frac=0.20, delta_b=0.0):
    """ROAR (Upadhyay et al. 2021), L2 weight-ball uncertainty.

        min_z ||z-x0||^2  s.t.  min_{||w'-w||<=dw, |b'-b|<=db} (w'^T z + b') >= 0

    The inner min has closed form  w^T z + b - dw*||z||_2 - db, so the min-max
    reduces to the convex program below. The ||z||_2 term is what makes this
    genuinely robust rather than a constant-margin shift of AR: without it,
    the constraint would just translate AR's hyperplane along w by a fixed
    offset, independent of z.
    """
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


def _bayesian_bootstrap_classifiers(X_train, y_train, B=50, seed=0):
    rng = np.random.default_rng(seed)
    n = len(X_train)
    out = []
    for _ in range(B):
        w_dir = rng.dirichlet(np.ones(n))          # posterior weights
        idx   = rng.choice(n, size=n, replace=True, p=w_dir)
        clf = LogisticRegression(
            max_iter=2000, C=1.0, solver="lbfgs",
            class_weight="balanced").fit(X_train[idx], y_train[idx])
        out.append((clf.coef_.ravel().astype(np.float32),
                    float(clf.intercept_[0])))
    return out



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

def main(dataset):
    P = np.load(f"processed_{dataset}.npz", allow_pickle=True)
    X, y = P["X"], P["y"]
    feature_names = list(P["feature_names"])

    # Feature-based stratification (real shift)
    feat_name = SPLIT_FEATURE[dataset]
    if feat_name not in feature_names:
        # fallback: use first numeric feature
        feat_name = feature_names[0]
        print(f"  WARNING: '{SPLIT_FEATURE[dataset]}' not in feature_names; "
              f"using '{feat_name}' for split")
    feat_idx = feature_names.index(feat_name)
    values = X[:, feat_idx]
    present_frac = PRESENT_FRAC_BY_DATASET[dataset]
    cutoff = float(np.quantile(values, 1.0 - present_frac))
    present_mask = values >= cutoff
    present_idx = np.where(present_mask)[0]
    future_idx  = np.where(~present_mask)[0]
    print(f"  shift: split on '{feat_name}'  PRESENT_FRAC={present_frac}  "
          f"(z-score cutoff={cutoff:+.3f})")
    print(f"    PRESENT mean {feat_name} = {values[present_idx].mean():+.3f}")
    print(f"    FUTURE  mean {feat_name} = {values[future_idx].mean():+.3f}")

    X_pres, y_pres = X[present_idx], y[present_idx]
    X_fut,  y_fut  = X[future_idx],  y[future_idx]

    # Further split present into train (80%) / test (20%)
    rng2 = np.random.default_rng(SEED + 1)
    perm_p = rng2.permutation(len(X_pres))
    n_pt = int(0.80 * len(X_pres))
    pt_idx = perm_p[:n_pt]; ts_idx = perm_p[n_pt:]
    X_tr, y_tr = X_pres[pt_idx], y_pres[pt_idx]
    X_te, y_te = X_pres[ts_idx], y_pres[ts_idx]

    X_fav_pres = X_tr[y_tr == 1]
    X_fav_fut  = X_fut[y_fut == 1]
    print(f"{dataset}:")
    print(f"  PRESENT train={len(X_tr)} test={len(X_te)} (favourable {y_tr.mean():.3f})")
    print(f"  FUTURE  {len(X_fut)} rows (favourable {y_fut.mean():.3f})")
    print(f"  favourable subsets: present={len(X_fav_pres)} future={len(X_fav_fut)}")

    # Train present classifier
    clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs",
                             class_weight="balanced").fit(X_tr, y_tr)
    w_p = clf.coef_.ravel().astype(np.float64)
    b_p = float(clf.intercept_[0])

    # Build S_eps^present and S_eps^future
    print("  Building S_eps^present ...")
    Spres_X, Spres_dtm = build_s_eps(X_fav_pres)
    print(f"    |S_eps^present| = {len(Spres_X)}")
    print("  Building S_eps^future ...")
    Sfut_X, Sfut_dtm = build_s_eps(X_fav_fut)
    print(f"    |S_eps^future|  = {len(Sfut_X)}")

    # Bootstrap 100 classifiers on FUTURE (for M_2)
    print(f"  Training {N_BOOTSTRAP} bootstrap classifiers on FUTURE ...")
    W_boot = np.empty((N_BOOTSTRAP, X.shape[1]), dtype=np.float64)
    b_boot = np.empty(N_BOOTSTRAP, dtype=np.float64)
    rng_b = np.random.default_rng(SEED + 2)
    for j in range(N_BOOTSTRAP):
        idx = rng_b.choice(len(X_fut),
                           size=max(2, int(BOOT_FRAC * len(X_fut))),
                           replace=False)
        if y_fut[idx].sum() == 0 or y_fut[idx].sum() == len(idx):
            # degenerate -- resample
            idx = rng_b.choice(len(X_fut), size=len(idx), replace=True)
        clf_b = LogisticRegression(
            C=1.0, max_iter=2000, solver="lbfgs",
            class_weight="balanced").fit(X_fut[idx], y_fut[idx])
        W_boot[j] = clf_b.coef_.ravel()
        b_boot[j] = float(clf_b.intercept_[0])

    # FACE precomputation (uses present favourable)
    face_valid, face_sources = face_setup(X_fav_pres, w_p, b_p)

    # Identify rejected individuals
    rejected = X_te[(X_te @ w_p + b_p) < 0.0]
    print(f"  rejected by f_present: {len(rejected)} / {len(X_te)}")

    # Compute recourses for each method
    thr_present = float(np.quantile(Spres_dtm, 0.5))
    ensemble          = _bootstrap_classifiers(X_tr, y_tr, B=50)          # for G-DiRRAc
    posterior_ensemble = _bayesian_bootstrap_classifiers(X_tr, y_tr, B=50) # for BKDRRA

    methods = {
        "AR":       lambda x: recourse_ar(x, w_p, b_p),
        "ROAR":     lambda x: recourse_roar(x, w_p, b_p, delta_frac=0.20),
        "G-DiRRAc": lambda x: recourse_gdirrac(x, ensemble, delta_dro=0.05),
        "naive":    lambda x: naive(x, X_fav_pres, w_p, b_p),
        "FACE":     lambda x: face(x, X_fav_pres, face_valid, face_sources),
        "PHCR":     lambda x: phcr(x, Spres_X, w_p, b_p),
        "RPHCR":    lambda x: rphcr(x, Spres_X, Spres_dtm, thr_present, w_p, b_p),
    }
    Z = {m: np.array([fn(x) for x in rejected]) for m, fn in methods.items()}

    # Plausibility setup
    knn_fut = NearestNeighbors(n_neighbors=5).fit(X_fav_fut)   # kNN column (§7.3) -- LEAVE ALONE
    knn_topo = NearestNeighbors(n_neighbors=1).fit(Sfut_X)     # <-- ADD: TopoPlaus only, eq (10)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_fav_fut)
    iso = IsolationForest(n_estimators=100, random_state=0).fit(X_fav_fut)
    # TopoPlaus scale: median pairwise distance among S_eps^future vertices,
    # bounded by Sfut_dtm median for stability
    if len(Sfut_X) > 1:
        d_pair = pdist(Sfut_X)
        topo_scale = float(np.median(d_pair))
    else:
        topo_scale = 1.0

    def ms(arr):
        """mean +/- std of an array of per-individual scores."""
        a = np.asarray(arr, dtype=np.float64)
        return float(a.mean()), float(a.std())

    rows = []
    print(f"\n  {'method':<7s}  "
          f"{'M_1':>13s}  {'M_2':>13s}  {'TopoPlaus':>13s}  "
          f"{'kNN':>13s}  {'LOF':>13s}  {'IsoF':>13s}  {'cost':>13s}")
    for m, Zm in Z.items():
        # Per-individual scores (one number per rejected individual)
        m1_arr     = ((Zm @ w_p + b_p) >= 0).astype(float)
        scores_b   = Zm @ W_boot.T + b_boot              # (n_rej, N_BOOT)
        m2_arr     = (scores_b >= 0).mean(axis=1)        # fraction per individual
        dists_topo = knn_topo.kneighbors(Zm, n_neighbors=1)[0].ravel()
        topo_arr   = (dists_topo <= topo_scale).astype(float)
        knn_arr    = knn_fut.kneighbors(Zm, return_distance=True)[0].mean(axis=1)
        lof_arr    = -lof.score_samples(Zm)
        iso_arr    = -iso.score_samples(Zm)
        cost_arr   = np.linalg.norm(Zm - rejected, axis=1)

        # mean +/- std for each metric (across rejected individuals)
        m1m,  m1s  = ms(m1_arr)
        m2m,  m2s  = ms(m2_arr)
        tpm,  tps  = ms(topo_arr)
        knnm, knns = ms(knn_arr)
        lofm, lofs = ms(lof_arr)
        isom, isos = ms(iso_arr)
        cm,   cs   = ms(cost_arr)

        rows.append({
            "method":    m,
            "M_1":       f"{m1m:.3f}+/-{m1s:.3f}",
            "M_2":       f"{m2m:.3f}+/-{m2s:.3f}",
            "TopoPlaus": f"{tpm:.3f}+/-{tps:.3f}",
            "kNN":       f"{knnm:.3f}+/-{knns:.3f}",
            "LOF":       f"{lofm:.3f}+/-{lofs:.3f}",
            "IsoForest": f"{isom:.3f}+/-{isos:.3f}",
            "cost":      f"{cm:.3f}+/-{cs:.3f}",
        })
        print(f"  {m:<7s}  "
              f"{m1m:.3f}+/-{m1s:.3f}  {m2m:.3f}+/-{m2s:.3f}  "
              f"{tpm:.3f}+/-{tps:.3f}  {knnm:.3f}+/-{knns:.3f}  "
              f"{lofm:.3f}+/-{lofs:.3f}  {isom:.3f}+/-{isos:.3f}  "
              f"{cm:.3f}+/-{cs:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(f"real_split_plausibility_{dataset}.csv", index=False)
    print(f"\n  Saved real_split_plausibility_{dataset}.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="heloc",
                    choices=["adult", "heloc", "gmc"])
    main(ap.parse_args().dataset)