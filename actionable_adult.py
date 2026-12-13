"""
actionable_adult.py -- RPHCR with actionability constraints on Adult.

Because PHCR/RPHCR select from a finite candidate set, actionability is a
filter applied before the arg-min. For each rejected individual x, a
candidate z is admissible only if
  * immutable attributes are unchanged: sex, race, native-country, and
  * monotone attributes do not decrease: age(z) >= age(x), education-num(z) >= education-num(x).

Methods (same seeds, classifier, rejected set and Table-2 evaluation):
  RPHCR             Table 2's RPHCR (300-point support, depth alpha = 0.5)
  RPHCR+act         the same candidates, filtered by the constraints
  RPHCR_full+act    DTM-depth core of the full favourable cloud, filtered
  Naive+act         nearest accepted favourable point, filtered
Metrics are computed on individuals with at least one admissible candidate;
the share without any is reported as `infeasible`.

Run (after preprocess.py):
    python actionable_adult.py --n-seeds 10 --isolate-seeds
Output: actionable_adult_{seeds,summary}.csv
"""
import argparse
import json
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from phcr_core import (build_tree, seps_from_tree, split_present_future,
                       future_ensemble, MIN_PERS_FRAC, MASS)
from full_cloud_check import latent_dtm

warnings.filterwarnings("ignore")
ALPHA = 0.50
IMMUTABLE = ("sex", "race", "native-country")
MONOTONE = ("age", "education-num")
METRICS = ("M2", "topo", "knn", "iso", "lof", "cost")


def schema(fn):
    blocks = {p: [i for i, f in enumerate(fn) if f.startswith(p + "_")] for p in IMMUTABLE}
    mono = [fn.index(f) for f in MONOTONE]
    return blocks, mono


def group_code(Xm, blocks):
    """Integer code of the immutable categories (one-hot blocks, drop-first)."""
    code = np.zeros(len(Xm), dtype=np.int64)
    for idx in blocks.values():
        e = np.column_stack([1.0 - Xm[:, idx].sum(1), Xm[:, idx]])
        code = code * (len(idx) + 1) + e.argmax(1)
    return code


def constrained_nearest(R, C, ok_pool, blocks, mono):
    """Nearest admissible candidate per row of R; returns (Z, feasible mask)."""
    Cp = C[ok_pool]
    if len(Cp) == 0:
        return np.zeros_like(R), np.zeros(len(R), bool)
    cc, rc = group_code(Cp, blocks), group_code(R, blocks)
    Z = np.zeros_like(R)
    feas = np.zeros(len(R), bool)
    for i, x in enumerate(R):
        m = cc == rc[i]
        for j in mono:
            m &= Cp[:, j] >= x[j] - 1e-9
        if m.any():
            P = Cp[m]
            Z[i] = P[np.argmin(((P - x) ** 2).sum(1))]
            feas[i] = True
    return Z, feas


def run_once(seed=0, max_rejected=None):
    P = np.load("processed_adult.npz", allow_pickle=True)
    X, y = P["X"].astype(np.float64), P["y"]
    fn = [str(f) for f in P["feature_names"]]
    blocks, mono = schema(fn)
    X_tr, y_tr, X_te, X_fut, y_fut, _ = split_present_future(X, y, fn, "adult", seed=seed)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
    w, b = clf.coef_.ravel().astype(np.float64), float(clf.intercept_[0])
    R = X_te[(X_te @ w + b) < 0.0]
    if max_rejected:
        R = R[:max_rejected]
    X_fav, X_fav_fut = X_tr[y_tr == 1], X_fut[y_fut == 1]

    Xs, dtm_s, st, pairs = build_tree(X_fav, seed=seed)
    V = seps_from_tree(pairs, st, MIN_PERS_FRAC, False, (0, 1, 2))
    S, Sd = Xs[V], dtm_s[V]
    dtm_full = latent_dtm(X_fav, max(1, int(np.ceil(MASS * len(X_fav)))))

    Xf, _, st_f, pairs_f = build_tree(X_fav_fut, seed=seed)
    Sfut = Xf[seps_from_tree(pairs_f, st_f, MIN_PERS_FRAC, False, (0, 1, 2))]
    topo_thr = float(np.median(pdist(Sfut)))
    nn_topo = NearestNeighbors(n_neighbors=1).fit(Sfut)
    nn5 = NearestNeighbors(n_neighbors=5).fit(X_fav_fut)
    iso = IsolationForest(n_estimators=100, random_state=seed).fit(X_fav_fut)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_fav_fut)
    ens = future_ensemble(X_fut, y_fut, seed=seed)
    W, B = np.array([e[0] for e in ens]), np.array([e[1] for e in ens])

    def deep_acc(C, d):
        acc = (C @ w + b) >= 0
        deep = (d <= np.quantile(d, ALPHA)) & acc
        return deep if deep.any() else acc

    pools = {
        "RPHCR": (S, deep_acc(S, Sd), False),
        "RPHCR+act": (S, deep_acc(S, Sd), True),
        "RPHCR_full+act": (X_fav, deep_acc(X_fav, dtm_full), True),
        "Naive+act": (X_fav, (X_fav @ w + b) >= 0, True),
    }
    out = {"_info": {"n_rejected": int(len(R))}}
    for name, (C, ok, constrained) in pools.items():
        if constrained:
            Z, feas = constrained_nearest(R, C, ok, blocks, mono)
        else:
            Cp = C[ok]
            Z = Cp[NearestNeighbors(n_neighbors=1).fit(Cp).kneighbors(R)[1].ravel()]
            feas = np.ones(len(R), bool)
        Zf, Rf = Z[feas], R[feas]
        out[name] = {"infeasible": float(1 - feas.mean())}
        if len(Zf):
            out[name].update({
                "M2": float((Zf @ W.T + B >= 0).mean()),
                "topo": float((nn_topo.kneighbors(Zf)[0].ravel() <= topo_thr).mean()),
                "knn": float(nn5.kneighbors(Zf)[0].mean(axis=1).mean()),
                "iso": float((-iso.score_samples(Zf)).mean()),
                "lof": float((-lof.score_samples(Zf)).mean()),
                "cost": float(np.linalg.norm(Zf - Rf, axis=1).mean()),
            })
    return out


def _run_isolated(seed, max_rejected, timeout=1800):
    cmd = [sys.executable, __file__, "--_single-seed", str(seed)]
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


def main(n_seeds, isolate=False, max_rejected=None):
    runs = []
    for seed in range(n_seeds + 3):
        if len(runs) == n_seeds:
            break
        t0 = time.time()
        r = _run_isolated(seed, max_rejected) if isolate else run_once(seed, max_rejected)
        if r:
            runs.append((seed, r))
            print(f"  seed={seed} ok ({time.time()-t0:.0f}s)")
    rows = [{"seed": s, "method": m, **v} for s, r in runs for m, v in r.items() if m != "_info"]
    df = pd.DataFrame(rows)
    df.to_csv("actionable_adult_seeds.csv", index=False)
    cols = ["infeasible"] + list(METRICS)
    summ = df.groupby("method")[cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv("actionable_adult_summary.csv", index=False)
    print(f"\nAdult with actionability constraints: mean +/- std over {len(runs)} seeds")
    print(f"{'method':<16s}" + "".join(f"{c:>15s}" for c in cols))
    for m in ["RPHCR", "RPHCR+act", "RPHCR_full+act", "Naive+act"]:
        print(f"{m:<16s}" + "".join(f"{summ.loc[m, f'{c}_mean']:8.3f}+/-{summ.loc[m, f'{c}_std']:.3f}"
                                    .rjust(15) for c in cols))
    print("Saved actionable_adult_{seeds,summary}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--isolate-seeds", action="store_true")
    ap.add_argument("--max-rejected", type=int, default=None)
    ap.add_argument("--_single-seed", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a._single_seed is not None:
        r = run_once(seed=a._single_seed, max_rejected=a.max_rejected)
        print("SEED_RESULT:" + (json.dumps(r) if r is not None else "null"))
        sys.exit(0)
    main(a.n_seeds, isolate=a.isolate_seeds, max_rejected=a.max_rejected)
