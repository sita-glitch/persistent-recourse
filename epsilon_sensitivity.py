"""
epsilon_sensitivity.py -- persistence-threshold sensitivity for PHCR.

Sweeps the persistence threshold used to build S_eps (Table 2-4's
construction, via phcr_core.py) rather than a synthetic proxy for it, so
the reported sensitivity matches the method actually evaluated in the
paper: same present/future split, same S_eps definition (the active
subcomplex from canonical persistence pairs), same M_2 bootstrap ensemble.

What is swept: the relative threshold eta (MIN_PERS_FRAC), applied per
homological degree as

        eps_i = eta * max_pers_i .

Both eta and the induced absolute thresholds eps_0 / eps_1 are reported, so
the sweep can be read in the absolute persistence units used by the theory.
Note that eps_i is data-dependent (it rescales with max_pers_i).

Usage
-----
    python epsilon_sensitivity.py --dataset adult
    python epsilon_sensitivity.py --dataset adult --keep-finite-h0
    python epsilon_sensitivity.py --dataset adult --keep-dims 1
    python epsilon_sensitivity.py --dataset adult --n-seeds 10 --isolate-seeds

Writes epsilon_sensitivity_{dataset}.csv
"""
import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist

from phcr_core import (build_tree, seps_from_tree, split_present_future,
                       future_ensemble, MIN_PERS_FRAC)

ETA_GRID = [0.01, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.50, 0.65, 0.80, 0.95]


def max_pers_by_dim(pairs, st):
    by = defaultdict(list)
    for sb, sd in pairs:
        if len(sb) == 0 or len(sd) == 0:
            continue
        dim = len(sb) - 1
        b, d = st.filtration(sb), st.filtration(sd)
        by[dim].append(d - b)
    return {dim: max(v) for dim, v in by.items() if v}


def phcr(x, S_X, w, b):
    """Vertex projection onto S_eps, restricted to the favourable halfspace."""
    valid = (S_X @ w + b) >= 0
    pool = S_X[valid] if valid.any() else S_X
    return pool[int(np.argmin(np.linalg.norm(pool - x, axis=1)))]


def run_once(dataset, seed=0, drop_finite_h0=False, keep_dims=(0, 1, 2),
             max_rejected=None, verbose=True):
    P = np.load(f"processed_{dataset}.npz", allow_pickle=True)
    X, y = P["X"], P["y"]
    fn = list(P["feature_names"])

    # ---- split + deployed classifier: identical to real_split_plausibility.py,
    # via phcr_core ------------------------------------------------------------
    X_tr, y_tr, X_te, X_fut, y_fut, feat = split_present_future(
        X, y, fn, dataset, seed=seed)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
    w_p = clf.coef_.ravel().astype(np.float64)     # float64: no boundary jitter
    b_p = float(clf.intercept_[0])

    rejected = X_te[(X_te @ w_p + b_p) < 0.0].astype(np.float64)
    if max_rejected:
        rejected = rejected[:max_rejected]
    if len(rejected) == 0:
        return None
    if verbose:
        print(f"{dataset} seed={seed}: split on '{feat}'  present train/test="
              f"{len(X_tr)}/{len(X_te)}  future={len(X_fut)}  rejected={len(rejected)}")

    Xs_p, dtm_p, st_p, pairs_p = build_tree(
        X_tr[y_tr == 1].astype(np.float64), seed=seed)
    Xs_f, dtm_f, st_f, pairs_f = build_tree(
        X_fut[y_fut == 1].astype(np.float64), seed=seed)
    mp_p = max_pers_by_dim(pairs_p, st_p)
    if len(Xs_p) == 0 or len(Xs_f) == 0:
        return None

    ens = future_ensemble(X_fut, y_fut, seed=seed)
    if not ens:
        return None
    W = np.array([w for w, _ in ens])
    B = np.array([b for _, b in ens])

    
    Vf0 = seps_from_tree(pairs_f, st_f, MIN_PERS_FRAC, drop_finite_h0, keep_dims)
    thr_pinned = float(np.median(pdist(Xs_f[Vf0]))) if len(Vf0) > 1 else np.inf

    out = {}
    for eta in ETA_GRID:
        Vp = seps_from_tree(pairs_p, st_p, eta, drop_finite_h0, keep_dims)
        Vf = seps_from_tree(pairs_f, st_f, eta, drop_finite_h0, keep_dims)
        if len(Vp) == 0 or len(Vf) < 2:
            continue
        Spres_X, Sfut_X = Xs_p[Vp], Xs_f[Vf]

        Z = np.array([phcr(x, Spres_X, w_p, b_p) for x in rejected])
        m2 = float((Z @ W.T + B >= 0).mean(axis=1).mean())

        d_topo = NearestNeighbors(n_neighbors=1).fit(Sfut_X)\
                    .kneighbors(Z, n_neighbors=1)[0].ravel()
        topo = float((d_topo <= thr_pinned).mean())
        cost = float(np.linalg.norm(Z - rejected, axis=1).mean())

        out[str(eta)] = {
            "|S_pres|": len(Vp),
            "|S_fut|": len(Vf),
            "frac_retained": len(Vp) / len(Xs_p),
            "M_2": m2,
            "TopoPlaus": topo,
            "cost": cost,
            "eps_H0": eta * mp_p.get(0, np.nan),
            "eps_H1": eta * mp_p.get(1, np.nan),
        }
    return out


def _run_seed_isolated(dataset, seed, drop_finite_h0, keep_dims, timeout=900):
    cmd = [sys.executable, __file__, "--dataset", dataset, "--_single-seed", str(seed),
           "--keep-dims", ",".join(str(d) for d in keep_dims)]
    if drop_finite_h0:
        cmd.append("--drop-finite-h0")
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


def main(dataset, n_seeds=1, isolate=False, drop_finite_h0=False,
         keep_dims=(0, 1, 2), max_rejected=None, max_extra=10):
    all_results = []   # list of {eta: {metrics}} dicts, one per valid seed
    seed = 0
    attempts = 0
    max_attempts = n_seeds + max_extra
    while len(all_results) < n_seeds and attempts < max_attempts:
        attempts += 1
        t0 = time.time()
        if isolate:
            r = _run_seed_isolated(dataset, seed, drop_finite_h0, keep_dims)
        else:
            r = run_once(dataset, seed=seed, drop_finite_h0=drop_finite_h0,
                         keep_dims=keep_dims, max_rejected=max_rejected)
        if r:
            all_results.append(r)
            print(f"  seed={seed} collected ({time.time()-t0:.1f}s), "
                  f"{len(all_results)}/{n_seeds}")
        else:
            print(f"  seed={seed}: degenerate/crashed, skipped")
        seed += 1
    if len(all_results) < n_seeds:
        print(f"  WARNING: only {len(all_results)}/{n_seeds} valid seeds collected.")

    # ---- aggregate mean +/- std across seeds, per eta -------------------------
    rows = []
    for eta in ETA_GRID:
        key = str(eta)
        vals = {m: [] for m in ("|S_pres|", "|S_fut|", "frac_retained", "M_2", "TopoPlaus",
                                 "cost", "eps_H0", "eps_H1")}
        for r in all_results:
            if key in r:
                for m in vals:
                    vals[m].append(r[key][m])
        n = len(vals["M_2"])
        if n == 0:
            continue
        row = {"eta": eta, "n_seeds": n}
        for m in vals:
            arr = np.array(vals[m], dtype=float)
            row[f"{m}_mean"] = float(arr.mean())
            row[f"{m}_std"] = float(arr.std())
        rows.append(row)
        print(f"  eta={eta:.2f}  n={n}  |S_pres|={row['|S_pres|_mean']:.0f}  "
              f"M_2={row['M_2_mean']:.3f}+/-{row['M_2_std']:.3f}  "
              f"Topo={row['TopoPlaus_mean']:.3f}+/-{row['TopoPlaus_std']:.3f}  "
              f"cost={row['cost_mean']:.3f}+/-{row['cost_std']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(f"epsilon_sensitivity_{dataset}.csv", index=False)
    print(f"\nSaved epsilon_sensitivity_{dataset}.csv "
          f"(mean+/-std across {len(all_results)} seeds per eta)")
    print(f"deployed default eta = {MIN_PERS_FRAC}   "
          f"drop_finite_h0 = {drop_finite_h0}   keep_dims = {keep_dims}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "heloc", "gmc"])
    ap.add_argument("--n-seeds", type=int, default=1,
                    help="number of seeds to average over (default 1 = old "
                         "single-seed behaviour)")
    ap.add_argument("--isolate-seeds", action="store_true",
                    help="run each seed in its own subprocess so a native "
                         "crash on one seed doesn't lose the whole batch "
                         "(recommended for GMC with --n-seeds > 1)")
    ap.add_argument("--drop-finite-h0", action="store_true",
                    help="Legacy ablation: discard finite H0 (reproduces the old "
                         "|S_eps|~80 build). Default KEEPS finite H0, matching "
                         "Definition 8 and real_split_plausibility.py (|S_eps|~299).")
    ap.add_argument("--keep-dims", default="0,1,2",
                    help="Homological degrees to retain, e.g. '0' or '1' or '0,1'.")
    ap.add_argument("--max-rejected", type=int, default=None,
                    help="Debug only: cap the rejected set. Omit for paper numbers.")
    ap.add_argument("--_single-seed", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    keep_dims = tuple(int(d) for d in a.keep_dims.split(","))

    if a._single_seed is not None:
        r = run_once(a.dataset, seed=a._single_seed, drop_finite_h0=a.drop_finite_h0,
                     keep_dims=keep_dims, max_rejected=a.max_rejected, verbose=False)
        print("SEED_RESULT:" + (json.dumps(r) if r else "null"))
        sys.exit(0)

    main(a.dataset, n_seeds=a.n_seeds, isolate=a.isolate_seeds,
         drop_finite_h0=a.drop_finite_h0, keep_dims=keep_dims,
         max_rejected=a.max_rejected)
