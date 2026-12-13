"""
full_cloud_check.py -- is the 300-point support faithful at deployment scale?

At the default eta = 0.05 the persistent support retains (essentially) the
whole 300-point sample, so RPHCR coincides with the DTM-depth core of that
sample (ph_ablation.py, difference 0.000 on every metric). A DTM-depth core
needs no persistence computation, so it can be built on the ENTIRE favourable
training cloud (8.8k points on Adult, 18k on GMC). This script compares:

  RPHCR_300        RPHCR as in Table 2 (300-point support, canonical pairs)
  RPHCR_full_m     DTM-depth core of the full favourable cloud, mass m = 0.10
                   (Definition 1 applied to the whole cloud: k = ceil(m n))
  RPHCR_full_k30   same, but with k = 30 neighbours (the 300-point sample's
                   local scale)
  Naive_full       nearest accepted favourable training point (Table 2's Naive;
                   also what PHCR becomes on the full cloud, since its support
                   then retains every point)

All variants share each seed's split, deployed classifier, rejected set, and
the Table 2 evaluation (M2 ensemble, TopoPlaus vs the future support, 5-NN
distance, Isolation Forest and LOF on the future favourable cloud, cost).

Run (after preprocess.py):
    python full_cloud_check.py --dataset adult --n-seeds 10 --isolate-seeds
    python full_cloud_check.py --dataset heloc --n-seeds 10
    python full_cloud_check.py --dataset gmc   --n-seeds 10 --isolate-seeds
Output: full_cloud_check_{seeds,summary,paired}_{dataset}.csv
"""
import argparse
import itertools
import json
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from phcr_core import (build_tree, seps_from_tree, split_present_future,
                       future_ensemble, MIN_PERS_FRAC, MASS, PCA_DIM)

warnings.filterwarnings("ignore")
ALPHA = 0.50
METRICS = ("M1", "M2", "topo", "knn", "iso", "lof", "cost")
COMPARISONS = [("RPHCR_full_m", "RPHCR_300"), ("RPHCR_full_k30", "RPHCR_300"),
               ("RPHCR_full_m", "Naive_full"), ("RPHCR_300", "Naive_full")]


def latent_dtm(X, k):
    """Definition 1 (k nearest points including the point itself) in the
    PCA-10 latent space, as build_tree does for the 300-point sample."""
    pca = PCA(n_components=min(PCA_DIM, X.shape[1], len(X) - 1), random_state=0).fit(X)
    Z = pca.transform(X)
    d, _ = cKDTree(Z).query(Z, k=k)
    d = d.reshape(len(Z), -1)
    return np.sqrt((d ** 2).mean(axis=1))


def nearest_accepted(R, P, w, b):
    acc = (P @ w + b) >= 0
    pool = P[acc] if acc.any() else P
    return pool[cKDTree(pool).query(R)[1]]


def core_recourse(R, X, dtm, w, b, alpha=ALPHA):
    """Algorithm 1 on a candidate set X with depth dtm: accepted vertices with
    dtm <= alpha-quantile; falls back to all accepted vertices if none."""
    acc = (X @ w + b) >= 0
    deep = (dtm <= np.quantile(dtm, alpha)) & acc
    pool = X[deep] if deep.any() else (X[acc] if acc.any() else X)
    return pool[cKDTree(pool).query(R)[1]], int(not deep.any())


def run_once(dataset, seed=0, max_rejected=None):
    P = np.load(f"processed_{dataset}.npz", allow_pickle=True)
    X, y = P["X"].astype(np.float64), P["y"]
    fn = list(P["feature_names"])
    X_tr, y_tr, X_te, X_fut, y_fut, _ = split_present_future(X, y, fn, dataset, seed=seed)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
    w, b = clf.coef_.ravel().astype(np.float64), float(clf.intercept_[0])
    R = X_te[(X_te @ w + b) < 0.0]
    if max_rejected:
        R = R[:max_rejected]
    if len(R) == 0:
        return None
    X_fav, X_fav_fut = X_tr[y_tr == 1], X_fut[y_fut == 1]

    # 300-point persistent support (Table 2's RPHCR)
    Xs, dtm_s, st, pairs = build_tree(X_fav, seed=seed)
    V = seps_from_tree(pairs, st, MIN_PERS_FRAC, False, (0, 1, 2))
    S, Sd = Xs[V], dtm_s[V]

    # evaluation objects (Table 2 conventions)
    Xf, _, st_f, pairs_f = build_tree(X_fav_fut, seed=seed)
    Sfut = Xf[seps_from_tree(pairs_f, st_f, MIN_PERS_FRAC, False, (0, 1, 2))]
    if len(Sfut) < 2:
        return None
    topo_thr = float(np.median(pdist(Sfut)))
    nn_topo = NearestNeighbors(n_neighbors=1).fit(Sfut)
    nn5 = NearestNeighbors(n_neighbors=5).fit(X_fav_fut)
    iso = IsolationForest(n_estimators=100, random_state=seed).fit(X_fav_fut)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_fav_fut)
    ens = future_ensemble(X_fut, y_fut, seed=seed)
    W, B = np.array([e[0] for e in ens]), np.array([e[1] for e in ens])

    k_m = max(1, int(np.ceil(MASS * len(X_fav))))
    t0 = time.time()
    dtm_full_m = latent_dtm(X_fav, k_m)
    t_full = time.time() - t0
    dtm_full_30 = latent_dtm(X_fav, 30)

    Z, fb = {}, {}
    Z["RPHCR_300"], fb["RPHCR_300"] = core_recourse(R, S, Sd, w, b)
    Z["RPHCR_full_m"], fb["RPHCR_full_m"] = core_recourse(R, X_fav, dtm_full_m, w, b)
    Z["RPHCR_full_k30"], fb["RPHCR_full_k30"] = core_recourse(R, X_fav, dtm_full_30, w, b)
    Z["Naive_full"], fb["Naive_full"] = nearest_accepted(R, X_fav, w, b), 0

    out = {"_info": {"n_fav": int(len(X_fav)), "k_mass": k_m, "n_support_300": int(len(S)),
                     "n_rejected": int(len(R)), "t_dtm_full_s": round(t_full, 2)}}
    for name, Zm in Z.items():
        out[name] = {
            "M1": float(((Zm @ w + b) >= -1e-9).mean()),
            "M2": float((Zm @ W.T + B >= 0).mean()),
            "topo": float((nn_topo.kneighbors(Zm)[0].ravel() <= topo_thr).mean()),
            "knn": float(nn5.kneighbors(Zm)[0].mean(axis=1).mean()),
            "iso": float((-iso.score_samples(Zm)).mean()),
            "lof": float((-lof.score_samples(Zm)).mean()),
            "cost": float(np.linalg.norm(Zm - R, axis=1).mean()),
            "fallback": fb[name],
        }
    return out


def _run_isolated(dataset, seed, max_rejected, timeout=1800):
    cmd = [sys.executable, __file__, "--dataset", dataset, "--_single-seed", str(seed)]
    if max_rejected:
        cmd += ["--max-rejected", str(max_rejected)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0:
        print(f"  seed={seed}: worker exited with code {proc.returncode}, skipped")
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("SEED_RESULT:"):
            p = line[len("SEED_RESULT:"):]
            return None if p == "null" else json.loads(p)
    return None


def signflip_p(d):
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return 1.0
    s = np.array(list(itertools.product([1.0, -1.0], repeat=len(d))))
    return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def main(dataset, n_seeds, isolate=False, max_rejected=None, max_extra=5):
    runs, seed = [], 0
    while len(runs) < n_seeds and seed < n_seeds + max_extra:
        t0 = time.time()
        r = _run_isolated(dataset, seed, max_rejected) if isolate else run_once(dataset, seed, max_rejected)
        if r:
            runs.append((seed, r))
            i = r["_info"]
            print(f"  seed={seed} ok ({time.time()-t0:.0f}s)  favourable cloud {i['n_fav']}, "
                  f"k(mass)={i['k_mass']}, 300-support {i['n_support_300']}")
        else:
            print(f"  seed={seed}: degenerate/crashed, skipped")
        seed += 1
    rows = [{"seed": s, "method": m, **v} for s, r in runs for m, v in r.items() if m != "_info"]
    df = pd.DataFrame(rows)
    df.to_csv(f"full_cloud_check_seeds_{dataset}.csv", index=False)
    summ = df.groupby("method")[list(METRICS) + ["fallback"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(f"full_cloud_check_summary_{dataset}.csv", index=False)
    print(f"\n{dataset}: mean +/- std over {len(runs)} seeds")
    print(f"{'method':<16s}" + "".join(f"{m:>15s}" for m in METRICS))
    for m in ["Naive_full", "RPHCR_300", "RPHCR_full_m", "RPHCR_full_k30"]:
        print(f"{m:<16s}" + "".join(f"{summ.loc[m, f'{k}_mean']:8.3f}+/-{summ.loc[m, f'{k}_std']:.3f}"
                                    .rjust(15) for k in METRICS))
    prow = []
    print("\npaired differences A - B (sign-flip p):")
    for a, bm in COMPARISONS:
        pa, pb = df[df.method == a].set_index("seed"), df[df.method == bm].set_index("seed")
        line, txt = {"A": a, "B": bm}, []
        for k in ("M2", "topo", "knn", "iso", "lof", "cost"):
            d = (pa[k] - pb[k]).dropna().values
            line[f"{k}_diff"], line[f"{k}_p"] = float(d.mean()), signflip_p(d)
            txt.append(f"{k} {d.mean():+.3f} (p={line[f'{k}_p']:.3f})")
        prow.append(line)
        print(f"  {a} - {bm}: " + "  ".join(txt))
    pd.DataFrame(prow).to_csv(f"full_cloud_check_paired_{dataset}.csv", index=False)
    print(f"Saved full_cloud_check_{{seeds,summary,paired}}_{dataset}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "heloc", "gmc"])
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--isolate-seeds", action="store_true")
    ap.add_argument("--max-rejected", type=int, default=None)
    ap.add_argument("--_single-seed", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a._single_seed is not None:
        r = run_once(a.dataset, seed=a._single_seed, max_rejected=a.max_rejected)
        print("SEED_RESULT:" + (json.dumps(r) if r is not None else "null"))
        sys.exit(0)
    main(a.dataset, a.n_seeds, isolate=a.isolate_seeds, max_rejected=a.max_rejected)
