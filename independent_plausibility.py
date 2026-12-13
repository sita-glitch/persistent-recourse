"""
independent_plausibility.py -- plausibility metrics that use no persistence
(k-NN distance, LOF, Isolation Forest, KDE) computed alongside TopoPlaus, and
their Spearman rank correlation with TopoPlaus across methods.

Run:  python independent_plausibility.py --dataset adult
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor, KernelDensity
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GridSearchCV
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from phcr_core import (
    build_s_eps, split_present_future, future_ensemble,
    naive, face_setup, face, phcr, rphcr, MIN_PERS_FRAC,
)

DEFAULT_DEPTH_FRAC = 0.50


def fit_kde_bandwidth(X_lat, seed=0):
    grid = {"bandwidth": np.logspace(-1.0, 0.7, 8)}
    n_splits = min(5, max(2, len(X_lat) // 20))
    gs = GridSearchCV(KernelDensity(kernel="gaussian"), grid, cv=n_splits)
    gs.fit(X_lat)
    return gs.best_estimator_


def main(dataset, seed=0, eta=MIN_PERS_FRAC):
    P = np.load(f"processed_{dataset}.npz", allow_pickle=True)
    X, y = P["X"], P["y"]
    fn = list(P["feature_names"])

    X_tr, y_tr, X_te, X_fut, y_fut, feat = split_present_future(X, y, fn, dataset, seed=seed)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
    w_p = clf.coef_.ravel().astype(np.float64)
    b_p = float(clf.intercept_[0])

    X_fav_pres = X_tr[y_tr == 1]
    X_fav_fut  = X_fut[y_fut == 1]

    print("Building S_eps^present / S_eps^future ...")
    Spres_X, Spres_dtm = build_s_eps(X_fav_pres, eta=eta, seed=seed)
    Sfut_X,  Sfut_dtm  = build_s_eps(X_fav_fut,  eta=eta, seed=seed)
    print(f"  |S_pres|={len(Spres_X)}  |S_fut|={len(Sfut_X)}")

    thr_depth = float(np.quantile(Spres_dtm, DEFAULT_DEPTH_FRAC))
    face_valid, face_sources = face_setup(X_fav_pres, w_p, b_p)

    rejected = X_te[(X_te @ w_p + b_p) < 0.0]
    print(f"  rejected: {len(rejected)} / {len(X_te)}")

    methods = {
        "naive":  lambda x: naive(x, X_fav_pres, w_p, b_p),
        "FACE":   lambda x: face(x, X_fav_pres, face_valid, face_sources),
        "PHCR":   lambda x: phcr(x, Spres_X, w_p, b_p),
        "RPHCR":  lambda x: rphcr(x, Spres_X, Spres_dtm, thr_depth, w_p, b_p),
    }
    Z = {m: np.array([fn(x) for x in rejected]) for m, fn in methods.items()}

    # ---- Metric 1: continuous TopoPlaus distance (not thresholded) --------
    knn_topo = NearestNeighbors(n_neighbors=1).fit(Sfut_X)
    topo_scale = float(np.median(pdist(Sfut_X))) if len(Sfut_X) > 1 else 1.0


    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_fav_fut)
    iso = IsolationForest(n_estimators=100, random_state=0).fit(X_fav_fut)
    knn5 = NearestNeighbors(n_neighbors=5).fit(X_fav_fut)

    
    pca_dim = min(10, X_fav_fut.shape[1], len(X_fav_fut) - 1)
    pca = PCA(n_components=pca_dim, random_state=0).fit(X_fav_fut)
    X_fut_lat = pca.transform(X_fav_fut)
    print("Fitting KDE (independent of DTM/persistence) via 5-fold CV bandwidth ...")
    kde = fit_kde_bandwidth(X_fut_lat, seed=seed)
    print(f"  KDE bandwidth = {kde.bandwidth:.4f}")

    rows = []
    per_method_summary = {}
    for m, Zm in Z.items():
        d_topo = knn_topo.kneighbors(Zm, n_neighbors=1)[0].ravel()
        topo_bin = (d_topo <= topo_scale).astype(float)
        topo_cont = d_topo / max(topo_scale, 1e-9)   # normalised continuous distance

        lof_arr = -lof.score_samples(Zm)              # higher = more anomalous
        iso_arr = -iso.score_samples(Zm)
        knn_arr = knn5.kneighbors(Zm, return_distance=True)[0].mean(axis=1)

        Zm_lat = pca.transform(Zm)
        kde_logdens = kde.score_samples(Zm_lat)        # higher = more plausible

        rows.append({
            "method": m,
            "TopoPlaus_binary_mean": float(topo_bin.mean()),
            "TopoPlaus_binary_std":  float(topo_bin.std()),
            "TopoPlaus_dist_mean":   float(topo_cont.mean()),
            "TopoPlaus_dist_std":    float(topo_cont.std()),
            "LOF_mean":   float(lof_arr.mean()),
            "IsoF_mean":  float(iso_arr.mean()),
            "kNN_mean":   float(knn_arr.mean()),
            "KDE_logdensity_mean": float(kde_logdens.mean()),
        })
        per_method_summary[m] = rows[-1]
        print(f"  {m:8s}  TopoPlaus_bin={topo_bin.mean():.3f}  "
              f"TopoPlaus_dist={topo_cont.mean():.3f}  "
              f"LOF={lof_arr.mean():.3f}  IsoF={iso_arr.mean():.3f}  "
              f"kNN={knn_arr.mean():.3f}  KDE_logdens={kde_logdens.mean():.3f}")

    df = pd.DataFrame(rows)
    out_csv = f"independent_plausibility_{dataset}.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")

    
    binary_vals = df["TopoPlaus_binary_mean"].values
    binary_is_constant = np.isclose(binary_vals.std(), 0.0)
    if binary_is_constant:
        print(f"\n  NOTE: TopoPlaus_binary_mean is CONSTANT across all methods "
              f"({binary_vals[0]:.3f}) on {dataset} -- a rank correlation "
              f"against it is undefined (0/0) because TopoPlaus "
              f"saturates. Falling back to TopoPlaus_dist_mean "
              f"(continuous, unsaturated) for the correlation below.")
        topo_ref = -df["TopoPlaus_dist_mean"].values   
        topo_ref_name = "TopoPlaus_dist (binary was constant)"
    else:
        topo_ref = binary_vals
        topo_ref_name = "TopoPlaus_binary"

    corr_rows = []
    for col, higher_is_more_plausible in [
        ("LOF_mean", False), ("IsoF_mean", False),
        ("kNN_mean", False), ("KDE_logdensity_mean", True),
    ]:
        other = df[col].values if higher_is_more_plausible else -df[col].values
        if np.isclose(other.std(), 0.0):
            rho, p = np.nan, np.nan
        else:
            rho, p = spearmanr(topo_ref, other)
        corr_rows.append({"topo_reference": topo_ref_name,
                           "independent_metric": col,
                           "spearman_rho": rho, "p_value": p, "n_methods": len(df)})
        print(f"  Spearman({topo_ref_name}, {col}) = {rho:.3f}  (p={p:.3f}, n={len(df)})")

    pd.DataFrame(corr_rows).to_csv(f"topoplaus_rank_correlation_{dataset}.csv", index=False)
    print(f"Saved topoplaus_rank_correlation_{dataset}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "heloc", "gmc"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.dataset, seed=a.seed)
