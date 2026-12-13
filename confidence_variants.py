"""
confidence_variants.py -- separates GenRe's ingredients from its generative model.

GenRe trains on pairs whose targets are favourable points with h(x+) > gamma (= 0.7) and, at
inference, keeps the most confident of 10 samples. Both ingredients push recourse to where the
deployed model is confident, independently of the generative model. This script adds the same
ingredient to the retrieval methods, on the same seeds and evaluation as Table 2:

  Naive              nearest accepted favourable point (Table 2)
  Naive_conf         nearest favourable point with h > gamma   (GenRe paper's "NNR(gamma, y=1)")
  RPHCR_a{alpha}     RPHCR at depth fraction alpha (alpha sweep: cost-validity curve)
  RPHCR_conf         RPHCR restricted to vertices with h > gamma (alpha = .5)
  RPHCR_conf_full    the same on the full favourable cloud's DTM core
  RPHCR_conf{g}_a{a} confidence g in {.7, .9} with deeper cores (extends the cost range)

Run:  python confidence_variants.py --dataset heloc --n-seeds 10
Output: confidence_variants_{seeds,summary}_{dataset}.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

import phcr_core as pc
import shift_robustness as sr
from full_cloud_check import latent_dtm

ALPHAS = (1.0, 0.5, 0.3, 0.1, 0.05, 0.02)


def nearest(R, P):
    return P[cKDTree(P).query(R)[1]]


def run_seed(dataset, seed, gamma, persistence):
    P = np.load(f"processed_{dataset}.npz", allow_pickle=True)
    X, y = P["X"].astype(np.float64), P["y"]
    fn = [str(f) for f in P["feature_names"]]
    X_tr, y_tr, X_te, X_fut, y_fut = sr.split(X, y, fn, dataset, "orig", seed)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
    w, b = clf.coef_.ravel(), float(clf.intercept_[0])
    h = lambda A: clf.predict_proba(A)[:, 1]
    R = X_te[(X_te @ w + b) < 0.0]
    X_fav, X_fav_fut = X_tr[y_tr == 1], X_fut[y_fut == 1]
    if persistence:
        Xs, dtm, st, pairs = pc.build_tree(X_fav, seed=seed)
        V = pc.seps_from_tree(pairs, st, pc.MIN_PERS_FRAC, False, (0, 1, 2))
        S, Sd = Xs[V], dtm[V]
        Xf, _, st_f, pairs_f = pc.build_tree(X_fav_fut, seed=seed)
        Sfut = Xf[pc.seps_from_tree(pairs_f, st_f, pc.MIN_PERS_FRAC, False, (0, 1, 2))]
    else:
        S, _, Sd, _, _ = sr.sample_latent(X_fav, seed)
        Sfut = sr.sample_latent(X_fav_fut, seed)[0]
    acc_S, conf_S = (S @ w + b) >= 0, h(S) > gamma
    Z = {"Naive": nearest(R, X_fav[(X_fav @ w + b) >= 0]),
         "Naive_conf": nearest(R, X_fav[h(X_fav) > gamma])}
    for a in ALPHAS:
        deep = (Sd <= np.quantile(Sd, a)) & acc_S
        Z[f"RPHCR_a{a}"] = nearest(R, S[deep] if deep.any() else S[acc_S])
    deep = (Sd <= np.quantile(Sd, .5)) & conf_S
    Z["RPHCR_conf"] = nearest(R, S[deep] if deep.any() else S[conf_S])
    hS = h(S)
    for g in (0.7, 0.9):                       # extend the cost range (Pareto curve)
        for a in (0.3, 0.1, 0.05):
            deep = (Sd <= np.quantile(Sd, a)) & (hS > g)
            if not deep.any():
                deep = hS > g
            Z[f"RPHCR_conf{g}_a{a}"] = nearest(R, S[deep] if deep.any() else S[acc_S])
    dfull = latent_dtm(X_fav, max(1, int(np.ceil(pc.MASS * len(X_fav)))))
    deep = (dfull <= np.quantile(dfull, .5)) & (h(X_fav) > gamma)
    Z["RPHCR_conf_full"] = nearest(R, X_fav[deep])

    topo_thr = float(np.median(pdist(Sfut)))
    nn_topo = NearestNeighbors(n_neighbors=1).fit(Sfut)
    nn5 = NearestNeighbors(n_neighbors=5).fit(X_fav_fut)
    iso = IsolationForest(n_estimators=100, random_state=seed).fit(X_fav_fut)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_fav_fut)
    ens = pc.future_ensemble(X_fut, y_fut, seed=seed)
    W, B = np.array([e[0] for e in ens]), np.array([e[1] for e in ens])
    rows = []
    for m, Zm in Z.items():
        rows.append({"seed": seed, "method": m,
                     "M2": float((Zm @ W.T + B >= 0).mean()),
                     "topo": float((nn_topo.kneighbors(Zm)[0].ravel() <= topo_thr).mean()),
                     "knn": float(nn5.kneighbors(Zm)[0].mean(axis=1).mean()),
                     "iso": float((-iso.score_samples(Zm)).mean()),
                     "lof": float((-lof.score_samples(Zm)).mean()),
                     "cost": float(np.linalg.norm(Zm - R, axis=1).mean()),
                     "h_mean": float(h(Zm).mean())})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "heloc", "gmc"])
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--gamma", type=float, default=0.7)
    ap.add_argument("--no-persistence", action="store_true")
    ap.add_argument("--seeds", default="", help="comma list (writes a partial file; rerun without it to merge)")
    a = ap.parse_args()
    import os
    if a.seeds:
        for s in [int(x) for x in a.seeds.split(",")]:
            pd.DataFrame(run_seed(a.dataset, s, a.gamma, not a.no_persistence)).to_csv(
                f"confidence_variants_{a.dataset}_seed{s}.csv", index=False)
            print(f"  seed {s} ok", flush=True)
        raise SystemExit
    rows = []
    for s in range(a.n_seeds):
        part = f"confidence_variants_{a.dataset}_seed{s}.csv"
        if os.path.exists(part):
            rows += pd.read_csv(part).to_dict("records")
            continue
        rows += run_seed(a.dataset, s, a.gamma, not a.no_persistence)
        print(f"  seed {s} ok", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"confidence_variants_seeds_{a.dataset}.csv", index=False)
    summ = df.groupby("method").mean(numeric_only=True).drop(columns="seed")
    summ.to_csv(f"confidence_variants_summary_{a.dataset}.csv")
    print(summ.round(3).to_string())
