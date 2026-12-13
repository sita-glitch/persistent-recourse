"""
shift_robustness.py -- other shift designs and a check of the Theorem 2(ii) certificate.

Shift designs (PRESENT = top quantile of a score, FUTURE = the rest):
  orig     Table 2's split feature (age / x10 / age), fixed partition
  feature2 a second feature: hours-per-week / x1 / MonthlyIncome, fixed partition
  randdir  a random direction u ~ N(0, I) per seed (multi-feature shift whose
           partition changes with the seed); score = X @ u

Methods: Naive, FACE, PHCR, RPHCR (alpha = 0.5), as in Table 2. Metrics: M2
(future LR ensemble), TopoPlaus, 5-NN distance, Isolation Forest, LOF, cost.

Certificate diagnostics (PCA-10 latent of the 300-point present sample, k = ceil(m n)):
  W2        W2 between the present and future 300-point samples
  W2_noise  W2 between two disjoint present 300-point samples (sampling floor)
  dtm_sup   max over sample points of |d_present - d_future| (Thm 2(ii) bounds it by W2/sqrt(m))
  r_cert    median certified radius sqrt(m) (q_alpha - omega_v) of RPHCR's recourse vertices
  core_<M>  share of method M's recourses inside the FUTURE alpha-core

--no-persistence: S_eps is replaced by the whole 300-point sample, which is
what S_eps retains at eta = 0.05 on our benchmarks (ph_ablation.py), and the
future sample stands in for the future support in TopoPlaus. Use it only
where gudhi is unavailable.

Run (after preprocess.py):
    python shift_robustness.py --dataset adult --design feature2 --n-seeds 10
    python shift_robustness.py --dataset adult --design randdir  --n-seeds 10
Output: shift_robustness_{seeds,summary,paired}_{dataset}_{design}.csv
"""
import argparse
import itertools
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

import phcr_core as pc

warnings.filterwarnings("ignore")
ALPHA = 0.50
FEATURE2 = {"adult": "hours-per-week", "heloc": "x1", "gmc": "MonthlyIncome"}
METHODS = ("Naive", "FACE", "PHCR", "RPHCR")
METRICS = ("M2", "topo", "knn", "iso", "lof", "cost")
COMPARISONS = [("RPHCR", "Naive"), ("RPHCR", "FACE"), ("RPHCR", "PHCR")]


def split(X, y, fn, dataset, design, seed):
    if design == "orig":
        return pc.split_present_future(X, y, fn, dataset, seed=seed)[:5]
    if design == "feature2":
        score = X[:, fn.index(FEATURE2[dataset])]
    else:
        u = np.random.default_rng(1000 + seed).standard_normal(X.shape[1])
        score = X @ (u / np.linalg.norm(u))
    pm = score >= np.quantile(score, 1.0 - pc.PRESENT_FRAC_BY_DATASET[dataset])
    Xp, yp, Xf, yf = X[pm], y[pm], X[~pm], y[~pm]
    perm = np.random.default_rng(seed + 1).permutation(len(Xp))
    ntr = int(0.80 * len(Xp))
    return Xp[perm[:ntr]], yp[perm[:ntr]], Xp[perm[ntr:]], Xf, yf


def sample_latent(X_fav, seed):
    """build_tree's subsample, PCA and DTM without the filtration."""
    rng = np.random.default_rng(seed)
    n = min(pc.N_SUB, len(X_fav))
    Xs = X_fav[rng.choice(len(X_fav), n, replace=False)]
    pca = PCA(n_components=min(pc.PCA_DIM, Xs.shape[1], n - 1), random_state=0).fit(Xs)
    k = max(1, int(np.ceil(pc.MASS * n)))
    L = pca.transform(Xs)
    dtm = np.sqrt(np.sort(squareform(pdist(L)) ** 2, axis=1)[:, :k].mean(axis=1))
    return Xs, L, dtm, pca, k


def dtm_at(Q, L, k):
    """DTM of the empirical measure on L, evaluated at the points Q."""
    return np.sqrt(np.sort(cdist(Q, L) ** 2, axis=1)[:, :k].mean(axis=1))


def w2(A, B):
    C = cdist(A, B) ** 2
    r, c = linear_sum_assignment(C)
    return float(np.sqrt(C[r, c].mean()))


def nearest(R, P):
    return P[NearestNeighbors(n_neighbors=1).fit(P).kneighbors(R)[1].ravel()]


def run_once(dataset, design, seed, persistence=True, max_rejected=None):
    P = np.load(f"processed_{dataset}.npz", allow_pickle=True)
    X, y = P["X"].astype(np.float64), P["y"]
    fn = [str(f) for f in P["feature_names"]]
    X_tr, y_tr, X_te, X_fut, y_fut = split(X, y, fn, dataset, design, seed)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
    w, b = clf.coef_.ravel().astype(np.float64), float(clf.intercept_[0])
    R = X_te[(X_te @ w + b) < 0.0]
    if max_rejected:
        R = R[:max_rejected]
    X_fav, X_fav_fut = X_tr[y_tr == 1], X_fut[y_fut == 1]
    if len(R) == 0 or len(X_fav_fut) < 50 or len(np.unique(y_fut)) < 2:
        return None

    Xs, L, dtm, pca, k = sample_latent(X_fav, seed)
    if persistence:
        Xs2, dtm2, st, pairs = pc.build_tree(X_fav, seed=seed)
        V = pc.seps_from_tree(pairs, st, pc.MIN_PERS_FRAC, False, (0, 1, 2))
        S, Sd = Xs2[V], dtm2[V]
        Xf, _, st_f, pairs_f = pc.build_tree(X_fav_fut, seed=seed)
        Sfut = Xf[pc.seps_from_tree(pairs_f, st_f, pc.MIN_PERS_FRAC, False, (0, 1, 2))]
    else:
        S, Sd = Xs, dtm
        Sfut = sample_latent(X_fav_fut, seed)[0]

    acc_S = (S @ w + b) >= 0
    thr = np.quantile(Sd, ALPHA)
    deep = acc_S & (Sd <= thr)
    pool_r = S[deep] if deep.any() else (S[acc_S] if acc_S.any() else S)
    fv, fs = pc.face_setup(X_fav, w, b)
    acc_full = (X_fav @ w + b) >= 0
    Z = {"Naive": nearest(R, X_fav[acc_full] if acc_full.any() else X_fav),
         "FACE": np.array([pc.face(x, X_fav, fv, fs) for x in R]),
         "PHCR": nearest(R, S[acc_S] if acc_S.any() else S),
         "RPHCR": nearest(R, pool_r)}

    topo_thr = float(np.median(pdist(Sfut)))
    nn_topo = NearestNeighbors(n_neighbors=1).fit(Sfut)
    nn5 = NearestNeighbors(n_neighbors=5).fit(X_fav_fut)
    iso = IsolationForest(n_estimators=100, random_state=seed).fit(X_fav_fut)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_fav_fut)
    ens = pc.future_ensemble(X_fut, y_fut, seed=seed)
    W, B = np.array([e[0] for e in ens]), np.array([e[1] for e in ens])

    # certificate diagnostics, all in the present sample's latent space
    rng = np.random.default_rng(seed + 7)
    Lf = pca.transform(X_fav_fut[rng.choice(len(X_fav_fut), min(len(L), len(X_fav_fut)), replace=False)])
    pres_idx = rng.permutation(len(X_fav))
    A = pca.transform(X_fav[pres_idx[:len(L)]])
    Bn = pca.transform(X_fav[pres_idx[len(L):2 * len(L)]]) if len(X_fav) >= 2 * len(L) else None
    dfut_L = dtm_at(L, Lf, k)
    q_fut = np.quantile(dtm_at(Lf, Lf, k), ALPHA)
    om = dtm_at(pca.transform(Z["RPHCR"]), L, k)
    r_cert = np.sqrt(pc.MASS) * np.maximum(thr - om, 0.0)
    w2_pf = w2(L, Lf)
    info = {"W2": w2_pf, "W2_noise": w2(A, Bn) if Bn is not None else np.nan,
            "dtm_sup": float(np.abs(dtm - dfut_L).max()), "dtm_bound": w2_pf / np.sqrt(pc.MASS),
            "r_cert_median": float(np.median(r_cert)), "q_alpha": float(thr),
            "share_certified_at_W2": float((r_cert >= w2_pf).mean()),
            "n_rejected": int(len(R)), "n_support": int(len(S))}

    out = {"_info": info}
    for m, Zm in Z.items():
        out[m] = {"M2": float((Zm @ W.T + B >= 0).mean()),
                  "topo": float((nn_topo.kneighbors(Zm)[0].ravel() <= topo_thr).mean()),
                  "knn": float(nn5.kneighbors(Zm)[0].mean(axis=1).mean()),
                  "iso": float((-iso.score_samples(Zm)).mean()),
                  "lof": float((-lof.score_samples(Zm)).mean()),
                  "cost": float(np.linalg.norm(Zm - R, axis=1).mean()),
                  "core": float((dtm_at(pca.transform(Zm), Lf, k) <= q_fut).mean())}
    return out


def signflip_p(d):
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return 1.0
    s = np.array(list(itertools.product([1.0, -1.0], repeat=len(d))))
    return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def main(dataset, design, n_seeds, persistence, max_rejected):
    runs = []
    for seed in range(n_seeds + 5):
        if len(runs) == n_seeds:
            break
        r = run_once(dataset, design, seed, persistence, max_rejected)
        if r:
            runs.append((seed, r))
            print(f"  seed={seed} ok", flush=True)
    tag = f"{dataset}_{design}"
    rows = [{"seed": s, "method": m, **v} for s, r in runs for m, v in r.items()]
    df = pd.DataFrame(rows)
    df.to_csv(f"shift_robustness_seeds_{tag}.csv", index=False)
    cols = list(METRICS) + ["core"]
    summ = df[df.method != "_info"].groupby("method")[cols].mean()
    summ.to_csv(f"shift_robustness_summary_{tag}.csv")
    print(f"\n{tag}: mean over {len(runs)} seeds\n{summ.loc[list(METHODS)].round(3)}")
    info = df[df.method == "_info"][["W2", "W2_noise", "dtm_sup", "dtm_bound", "q_alpha",
                                     "r_cert_median", "share_certified_at_W2"]].mean()
    print(f"\ncertificate diagnostics (mean):\n{info.round(3)}")
    prow = []
    for a, bm in COMPARISONS:
        pa, pb = df[df.method == a].set_index("seed"), df[df.method == bm].set_index("seed")
        line = {"A": a, "B": bm}
        for k in cols:
            d = (pa[k] - pb[k]).values
            line[f"{k}_diff"], line[f"{k}_p"] = float(d.mean()), signflip_p(d)
        prow.append(line)
        print(f"  {a}-{bm}: " + "  ".join(f"{k} {line[k+'_diff']:+.3f} (p={line[k+'_p']:.3f})" for k in cols))
    pd.DataFrame(prow).to_csv(f"shift_robustness_paired_{tag}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "heloc", "gmc"])
    ap.add_argument("--design", default="feature2", choices=["orig", "feature2", "randdir"])
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--no-persistence", action="store_true")
    ap.add_argument("--max-rejected", type=int, default=None)
    a = ap.parse_args()
    main(a.dataset, a.design, a.n_seeds, not a.no_persistence, a.max_rejected)
