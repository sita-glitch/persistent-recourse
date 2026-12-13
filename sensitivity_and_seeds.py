"""
sensitivity_and_seeds.py -- seed variance + one-at-a-time hyperparameter
sensitivity for the real-split pipeline (real_split_plausibility.py /
Tables 2-4 of the paper).

Run:
    python sensitivity_and_seeds.py --dataset adult
    python sensitivity_and_seeds.py --dataset adult --n-seeds 20
    python sensitivity_and_seeds.py --dataset heloc --skip-full-nsub

Output (per dataset):
    seed_variance_{dataset}.csv
    seed_variance_summary_{dataset}.csv
    sensitivity_mass_{dataset}.csv
    sensitivity_n_sub_{dataset}.csv
    sensitivity_pca_dim_{dataset}.csv
    sensitivity_alpha_{dataset}.csv
"""

import argparse
import json
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist

from phcr_core import (
    build_s_eps, split_present_future, future_ensemble,
    naive, phcr, rphcr,
    MIN_PERS_FRAC, MASS, N_SUB, PCA_DIM,
)

DEFAULT_DEPTH_FRAC = 0.50          # alpha in the paper (RPHCR depth quantile)

def run_once(X, y, feature_names, dataset, seed=0,
             mass=None, n_sub=None, pca_dim=None,
             depth_frac=DEFAULT_DEPTH_FRAC,
             eta=MIN_PERS_FRAC):
    X_tr, y_tr, X_te, X_fut, y_fut, feat = split_present_future(
        X, y, feature_names, dataset, seed=seed)

    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
    w_p = clf.coef_.ravel().astype(np.float64)
    b_p = float(clf.intercept_[0])

    X_fav_pres = X_tr[y_tr == 1]
    X_fav_fut  = X_fut[y_fut == 1]

    Spres_X, Spres_dtm = build_s_eps(
        X_fav_pres, eta=eta, seed=seed, mass=mass, n_sub=n_sub, pca_dim=pca_dim)
    Sfut_X, Sfut_dtm = build_s_eps(
        X_fav_fut, eta=eta, seed=seed, mass=mass, n_sub=n_sub, pca_dim=pca_dim)

    if len(Spres_X) == 0 or len(Sfut_X) < 2:
        return None

    ens = future_ensemble(X_fut, y_fut, seed=seed)
    if not ens:
        return None
    W = np.array([w for w, _ in ens])
    Bv = np.array([b for _, b in ens])

    rejected = X_te[(X_te @ w_p + b_p) < 0.0]
    if len(rejected) == 0:
        return None

    thr_depth = float(np.quantile(Spres_dtm, depth_frac))
    topo_thr  = float(np.median(pdist(Sfut_X))) if len(Sfut_X) > 1 else np.inf
    knn_topo  = NearestNeighbors(n_neighbors=1).fit(Sfut_X)

    methods = {
        "naive":  lambda x: naive(x, X_fav_pres, w_p, b_p),
        "phcr":   lambda x: phcr(x, Spres_X, w_p, b_p),
        "rphcr":  lambda x: rphcr(x, Spres_X, Spres_dtm, thr_depth, w_p, b_p),
    }

    out = {"|S_pres|": len(Spres_X), "|S_fut|": len(Sfut_X), "n_rejected": len(rejected)}
    for name, fn in methods.items():
        Z = np.array([fn(x) for x in rejected])
        m2 = (Z @ W.T + Bv >= 0.0).mean(axis=1).mean()
        d_topo = knn_topo.kneighbors(Z, n_neighbors=1)[0].ravel()
        topo = float((d_topo <= topo_thr).mean())
        cost = float(np.linalg.norm(Z - rejected, axis=1).mean())
        out[f"{name}_M2"]   = float(m2)
        out[f"{name}_topo"] = topo
        out[f"{name}_cost"] = cost
    return out


def _run_seed_isolated(dataset, seed, timeout=900):
    cmd = [sys.executable, __file__, "--dataset", dataset, "--_single-seed", str(seed)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"  seed={seed}: timed out after {timeout}s, skipped")
        return None
    if proc.returncode != 0:
        print(f"  seed={seed}: worker exited with code {proc.returncode} "
              f"(likely a native crash / segfault in the persistence backend "
              f"for this seed's subsample draw) -- skipped")
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("SEED_RESULT:"):
            payload = line[len("SEED_RESULT:"):]
            return None if payload == "null" else json.loads(payload)
    print(f"  seed={seed}: worker produced no parseable result, skipped")
    return None


def part_a_seed_variance(X, y, fn, dataset, n_seeds, isolate=False, max_extra=10):
    print(f"\n[A] Seed variance over {n_seeds} seeds "
          f"(train/test draw + S_eps subsample + M_2 bootstrap all vary; "
          f"PRESENT/FUTURE partition itself is fixed) ..."
          + (" [isolated: one subprocess per seed]" if isolate else ""))
    rows = []
    seed = 0
    attempts = 0
    max_attempts = n_seeds + max_extra
    while len(rows) < n_seeds and attempts < max_attempts:
        attempts += 1
        t0 = time.time()
        if isolate:
            r = _run_seed_isolated(dataset, seed)
        else:
            r = run_once(X, y, fn, dataset, seed=seed)
            if r is None:
                print(f"  seed={seed}: degenerate run, skipped")
        if r is not None:
            r["seed"] = seed
            rows.append(r)
            print(f"  seed={seed:2d}  |S_pres|={r['|S_pres|']:4d}  "
                  f"phcr_M2={r['phcr_M2']:.3f}  rphcr_M2={r['rphcr_M2']:.3f}  "
                  f"({time.time()-t0:.1f}s)")
        seed += 1
    if len(rows) < n_seeds:
        print(f"  WARNING: only collected {len(rows)}/{n_seeds} valid seeds "
              f"after {attempts} attempts -- report n={len(rows)} in the paper.")

    df = pd.DataFrame(rows)
    out_csv = f"seed_variance_{dataset}.csv"
    df.to_csv(out_csv, index=False)

    print(f"\n  Summary (mean +/- std ACROSS SEEDS, n={len(df)}):")
    summary = {}
    for m in ["naive", "phcr", "rphcr"]:
        for metric in ["M2", "topo", "cost"]:
            col = f"{m}_{metric}"
            mu, sd = df[col].mean(), df[col].std()
            summary[col] = (mu, sd)
            print(f"    {col:14s}: {mu:.4f} +/- {sd:.4f}")
    pd.DataFrame(
        [{"metric": k, "mean": v[0], "std_across_seeds": v[1]} for k, v in summary.items()]
    ).to_csv(f"seed_variance_summary_{dataset}.csv", index=False)
    print(f"  Saved {out_csv} and seed_variance_summary_{dataset}.csv")
    return df



def sweep(X, y, fn, dataset, param_name, grid, fixed_kwargs, run_kwarg_name):
    print(f"\n[B] Sensitivity sweep: {param_name}  grid={grid}")
    out_csv = f"sensitivity_{param_name}_{dataset}.csv"
    rows = []
    for val in grid:
        kwargs = dict(fixed_kwargs)
        kwargs[run_kwarg_name] = val
        t0 = time.time()
        r = run_once(X, y, fn, dataset, seed=0, **kwargs)
        elapsed = time.time() - t0
        if r is None:
            print(f"  {param_name}={val}: degenerate run, skipped")
            continue
        r[param_name] = val
        r["seconds"] = round(elapsed, 2)
        rows.append(r)
        print(f"  {param_name}={val!s:>8}  |S_pres|={r['|S_pres|']:4d}  "
              f"phcr_M2={r['phcr_M2']:.3f}  rphcr_M2={r['rphcr_M2']:.3f}  "
              f"cost(phcr)={r['phcr_cost']:.3f}  ({elapsed:.1f}s)")
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv}")
    return df


def main(dataset, n_seeds, skip_full_nsub, isolate_seeds=False,
         skip_part_a=False, sweeps=("mass", "n_sub", "pca_dim", "alpha")):
    P = np.load(f"processed_{dataset}.npz", allow_pickle=True)
    X, y = P["X"], P["y"]
    fn = list(P["feature_names"])
    X_tr, y_tr, *_ = split_present_future(X, y, fn, dataset, seed=0)
    n_fav_pres = int((y_tr == 1).sum())
    print(f"{dataset}: |D1| (present favourable training pool) = {n_fav_pres}")

    if not skip_part_a:
        part_a_seed_variance(X, y, fn, dataset, n_seeds, isolate=isolate_seeds)
    else:
        print("[A] Skipped (--skip-part-a)")

    if "mass" in sweeps:
        sweep(X, y, fn, dataset, "mass",
              [0.03, 0.05, 0.10, 0.15, 0.20, 0.30], {}, "mass")

    if "n_sub" in sweeps:
        n_sub_grid = [100, 200, 300, 600, 1000]
        if not skip_full_nsub:
            n_sub_grid = n_sub_grid + [n_fav_pres]  # "no subsampling" endpoint
            print(f"  NOTE: n_sub={n_fav_pres} rebuilds DTM-Rips on the full "
                  f"favourable cloud; per Appendix C.5 this scales ~n^3.4 in "
                  f"wall-clock, so this point can be slow. Use --skip-full-nsub "
                  f"to omit it.")
        sweep(X, y, fn, dataset, "n_sub", n_sub_grid, {}, "n_sub")

    if "pca_dim" in sweeps:
        sweep(X, y, fn, dataset, "pca_dim",
              [2, 5, 10, 15, 20], {}, "pca_dim")

    if "alpha" in sweeps:
        sweep(X, y, fn, dataset, "alpha",
              [1.0, 0.7, 0.5, 0.3, 0.2, 0.1], {}, "depth_frac")

    print(f"\nDone. Requested sensitivity_*_{dataset}.csv written.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "heloc", "gmc"])
    ap.add_argument("--n-seeds", type=int, default=10,
                     help="number of seeds for PART A (paper had exactly 1)")
    ap.add_argument("--skip-full-nsub", action="store_true",
                     help="omit the no-subsampling (full D1) point from the "
                          "n_sub sweep, which can be slow on Adult/GMC")
    ap.add_argument("--isolate-seeds", action="store_true",
                     help="run each PART A seed in its own subprocess, so a "
                          "native crash/segfault on one seed's subsample draw "
                          "(observed on GMC) only loses that seed instead of "
                          "the whole batch")
    ap.add_argument("--_single-seed", type=int, default=None,
                     help=argparse.SUPPRESS)  # internal: used by --isolate-seeds workers
    ap.add_argument("--skip-part-a", action="store_true",
                     help="skip PART A (seed variance) entirely -- use when you "
                          "already have seed_variance_{dataset}.csv and only "
                          "need to (re)run specific PART B sweeps")
    ap.add_argument("--sweeps", type=str, default="mass,n_sub,pca_dim,alpha",
                     help="comma-separated subset of PART B sweeps to run, e.g. "
                          "'alpha' to run only the alpha sweep (skips mass/n_sub/"
                          "pca_dim entirely, saving time when you already have them)")
    a = ap.parse_args()

    if a._single_seed is not None:
        P = np.load(f"processed_{a.dataset}.npz", allow_pickle=True)
        X, y = P["X"], P["y"]
        fn = list(P["feature_names"])
        r = run_once(X, y, fn, a.dataset, seed=a._single_seed)
        print("SEED_RESULT:" + (json.dumps(r) if r is not None else "null"))
        sys.exit(0)

    sweeps = tuple(s.strip() for s in a.sweeps.split(",") if s.strip())
    main(a.dataset, a.n_seeds, a.skip_full_nsub, isolate_seeds=a.isolate_seeds,
         skip_part_a=a.skip_part_a, sweeps=sweeps)
