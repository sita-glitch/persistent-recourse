"""
runtime.py -- wall-clock cost of each recourse method, split into a one-off
SETUP cost (PHCR/RPHCR: subsample -> PCA -> DTM-Rips -> persistence -> S_eps;
FACE: kNN graph + Dijkstra; G-DiRRAc: bootstrap ensemble) and a per-QUERY cost
(nearest-vertex search for PHCR/RPHCR, an SOCP solve for ROAR/G-DiRRAc).
Per-query time is the mean over N_TIMING rejected individuals.

Run:  python runtime.py --dataset heloc
      python runtime.py --dataset adult --present-frac 0.50
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import phcr_core as C
from phcr_core import (build_tree, seps_from_tree, split_present_future,
                       naive, face_setup, face, phcr, rphcr,
                       MIN_PERS_FRAC)

try:
    from baselines import (recourse_ar, recourse_roar, recourse_gdirrac,
                           _bootstrap_classifiers)
    _HAVE_BASELINES = True
except ImportError:
    _HAVE_BASELINES = False

warnings.filterwarnings("ignore")
DELTA_FRAC = 0.20
N_TIMING = 200        # individuals used for the per-query timing
N_REPEAT = 5         # repeats of each setup measurement


def timeit(fn, repeat=1):
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), out


def main(dataset, present_frac=None, scaling=False):
    if present_frac is not None:
        C.PRESENT_FRAC_BY_DATASET[dataset] = present_frac

    P = np.load(f"processed_{dataset}.npz", allow_pickle=True)
    X, y = P["X"], P["y"]
    fn = list(P["feature_names"])
    X_tr, y_tr, X_te, X_fut, y_fut, feat = split_present_future(X, y, fn, dataset)

    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
    w_p = clf.coef_.ravel().astype(np.float64)
    b_p = float(clf.intercept_[0])

    rejected_all = X_te[(X_te @ w_p + b_p) < 0.0].astype(np.float64)
    n_rej = len(rejected_all)
    probe = rejected_all[:N_TIMING]
    X_fav = X_tr[y_tr == 1].astype(np.float64)

    print(f"{dataset}: |favourable present| = {len(X_fav)},  rejected = {n_rej}")
    print(f"  timing {len(probe)} individuals per method; TOTAL extrapolates to "
          f"all {n_rej}\n")

    setup = {}

    t_tree, (Xs, dtm, st, pairs) = timeit(lambda: build_tree(X_fav), N_REPEAT)
    t_seps, Vp = timeit(lambda: seps_from_tree(pairs, st, MIN_PERS_FRAC, drop_finite_h0=False, keep_dims=(0,1,2)),
                        N_REPEAT)
    Spres_X, Spres_dtm = Xs[Vp], dtm[Vp]
    thr = float(np.quantile(Spres_dtm, 0.5))
    t_phcr_setup = t_tree + t_seps
    print(f"  [setup] DTM-Rips + persistence : {t_tree:8.3f} s  "
          f"({st.num_simplices():,} simplices, n_sub={len(Xs)})")
    print(f"  [setup] S_eps extraction       : {t_seps:8.3f} s  (|S_eps|={len(Vp)})")

    t_face_setup, (fvalid, fsrc) = timeit(lambda: face_setup(X_fav, w_p, b_p), 1)
    print(f"  [setup] FACE kNN graph+Dijkstra: {t_face_setup:8.3f} s")

    ens = None
    if _HAVE_BASELINES:
        t_ens, ens = timeit(lambda: _bootstrap_classifiers(X_tr, y_tr, B=50), 1)
        print(f"  [setup] bootstrap ensemble(50) : {t_ens:8.3f} s")

    methods = {}
    if _HAVE_BASELINES:
        methods["AR"] = (lambda x: recourse_ar(x, w_p, b_p), 0.0)
        methods["ROAR"] = (lambda x: recourse_roar(x, w_p, b_p, delta_frac=DELTA_FRAC), 0.0)
        methods["G-DiRRAc"] = (lambda x: recourse_gdirrac(x, ens, delta_dro=0.05), t_ens)
    methods["naive"] = (lambda x: naive(x, X_fav, w_p, b_p), 0.0)
    methods["FACE"] = (lambda x: face(x, X_fav, fvalid, fsrc), t_face_setup)
    methods["PHCR"] = (lambda x: phcr(x, Spres_X, w_p, b_p), t_phcr_setup)
    methods["RPHCR"] = (lambda x: rphcr(x, Spres_X, Spres_dtm, thr, w_p, b_p), t_phcr_setup)

    print()
    rows = []
    for m, (f, s_cost) in methods.items():
        f(probe[0])                                    
        t_all, _ = timeit(lambda: [f(x) for x in probe], 1)
        per_q = t_all / len(probe)
        rows.append({"method": m,
                     "setup_s": round(s_cost, 3),
                     "query_ms": round(per_q * 1e3, 4),
                     "query_us": round(per_q * 1e6, 1),
                     "total_s": round(s_cost + n_rej * per_q, 2)})
        print(f"  {m:9s} setup {s_cost:7.3f} s   query {per_q*1e6:10.1f} us   "
              f"total(n={n_rej}) {s_cost + n_rej*per_q:8.2f} s")

    df = pd.DataFrame(rows)
    df.to_csv(f"runtime_{dataset}.csv", index=False)
    print(f"\nSaved runtime_{dataset}.csv")

    ph = df[df.method == "PHCR"].iloc[0]
    print("\n  amortisation: n_rejected at which PHCR's total overtakes each baseline")
    print(f"  (PHCR = {ph.setup_s:.3f} s setup + n x {ph.query_ms:.4f} ms;"
          f"  this dataset has n = {n_rej})")
    for _, r in df.iterrows():
        if r.method == "PHCR":
            continue
        dq = (r.query_ms - ph.query_ms) / 1e3         
        ds = ph.setup_s - r.setup_s                   # extra setup PHCR must repay
        if dq <= 0:
            print(f"    vs {r.method:9s} never (PHCR's query is not faster)")
        else:
            n_star = ds / dq
            verdict = "PHCR already ahead" if n_rej >= n_star else "PHCR behind here"
            print(f"    vs {r.method:9s} n* = {n_star:9.0f}   ({verdict})")

    # ---------------- optional: filtration vs n -----------------------------
    if scaling:
        print("\n  filtration vs subsample size n (real favourable cloud, PCA-10):")
        srows = []
        rng = np.random.default_rng(0)
        for n in [100, 200, 300, 500, 750, 1000]:
            if n > len(X_fav):
                break
            sub = X_fav[rng.choice(len(X_fav), n, replace=False)]
            old = C.N_SUB
            C.N_SUB = n
            t, (Xs_n, _, st_n, _) = timeit(lambda: build_tree(sub), 1)
            C.N_SUB = old
            srows.append({"n": n, "sec": round(t, 3),
                          "simplices": int(st_n.num_simplices())})
            print(f"    n={n:5d}  {t:8.3f} s  {st_n.num_simplices():>12,} simplices")
        sd = pd.DataFrame(srows)
        if len(sd) > 1:
            ln = np.log(sd["n"].values)
            e_t = np.polyfit(ln, np.log(sd["sec"].values), 1)[0]
            e_s = np.polyfit(ln, np.log(sd["simplices"].values), 1)[0]
            print(f"    fitted exponent: time ~ n^{e_t:.2f}   simplices ~ n^{e_s:.2f}")
            print(f"    (max_dimension=2 caps the complex at triangles, so the "
                  f"simplex count is C(n,3) ~ n^3 -- NOT n^4)")
        sd.to_csv(f"runtime_scaling_{dataset}.csv", index=False)
        print(f"  Saved runtime_scaling_{dataset}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "heloc", "gmc"])
    ap.add_argument("--present-frac", type=float, default=None)
    ap.add_argument("--scaling", action="store_true",
                    help="Also fit the filtration-vs-n curve on the real cloud.")
    a = ap.parse_args()
    main(a.dataset, present_frac=a.present_frac, scaling=a.scaling)
