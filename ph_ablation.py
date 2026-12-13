"""
ph_ablation.py -- does persistent homology add anything beyond DTM depth,
plain data support, and density filtering?

All variants share the same seed-specific PRESENT favourable subsample
(n_sub=300), deployed classifier, rejected set, and M_2/TopoPlaus/LOF/cost
evaluation as Table 2, so differences isolate the candidate-set rule:

  naive_full        nearest accepted favourable point, FULL favourable cloud (Table 2's Naive)
  naive_300         same, restricted to the 300-point subsample PHCR is built on
  DTMonly_a0.5      deepest alpha-fraction of the 300 points by DTM, no persistence
  LOFcore_a0.5      most-inlying alpha-fraction by LOF on the 300 points, no persistence
  KDEcore_a0.5      highest-density alpha-fraction by KDE (PCA-10) on the 300 points
  PHCR@eta, RPHCR@eta   persistent support at eta (0.05 default, plus 0.25, 0.5,
                        and "essH0" = essential-H0 only, eta=0.05)
  DTMdeep_k@eta     controls matched in SIZE to the persistent support S_eta:
  DTMdeep_ak@eta      deepest-k / deepest-alpha*k points by DTM
  Random_k@eta        random k points
  PROBE_lin         closed-form PROBE-style margin for a linear model
                    (Gaussian input noise sigma, invalidation rate r)

It also reports Hausdorff / mean nearest-neighbour distance between the
present and future favourable subsamples, as an empirical handle on the
shift budgets in Assumption 1.

Run (after `python preprocess.py --dataset X`):
    python ph_ablation.py --dataset adult --n-seeds 10 --isolate-seeds
    python ph_ablation.py --dataset heloc --n-seeds 10
    python ph_ablation.py --dataset gmc   --n-seeds 10 --isolate-seeds --max-rejected 1000
Output:
    ph_ablation_seeds_{dataset}.csv     (one row per seed per variant)
    ph_ablation_summary_{dataset}.csv   (mean/std across seeds)
    ph_ablation_paired_{dataset}.csv    (paired differences + sign-flip p-values)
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
from scipy.spatial.distance import cdist, pdist
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KernelDensity, LocalOutlierFactor, NearestNeighbors

from phcr_core import (build_tree, seps_from_tree, split_present_future,
                       future_ensemble, MIN_PERS_FRAC)

warnings.filterwarnings("ignore")

ALPHA = 0.50                 # RPHCR depth fraction (paper default)
ETAS = (0.25, 0.50)          # larger thresholds where PH actually removes points
PROBE_SIGMA, PROBE_R = 0.25, 0.10
METRICS = ("M2", "topo", "lof", "cost")

# (variant A, variant B): is A better than B? reported as paired differences A - B
COMPARISONS = [
    ("RPHCR@0.05", "DTMonly_a0.5"),
    ("RPHCR@0.05", "LOFcore_a0.5"),
    ("RPHCR@0.05", "KDEcore_a0.5"),
    ("RPHCR@0.05", "naive_300"),
    ("RPHCR@0.05", "naive_full"),
    ("PHCR@0.05", "naive_300"),
    ("PHCR@0.05", "naive_full"),
    ("PHCR@0.25", "DTMdeep_k@0.25"), ("PHCR@0.25", "Random_k@0.25"),
    ("PHCR@0.5", "DTMdeep_k@0.5"), ("PHCR@0.5", "Random_k@0.5"),
    ("PHCR@essH0", "DTMdeep_k@essH0"), ("PHCR@essH0", "Random_k@essH0"),
    ("RPHCR@0.25", "DTMdeep_ak@0.25"),
    ("RPHCR@0.5", "DTMdeep_ak@0.5"),
    ("RPHCR@essH0", "DTMdeep_ak@essH0"),
]


# ----------------------------------------------------------------------------
# Candidate-set rules (vectorised over all rejected individuals)
# ----------------------------------------------------------------------------
def nearest_valid(R, P, w, b, chunk=512):
    """Nearest point of P accepted by f_present; falls back to all of P if none
    is accepted (same rule as phcr_core.phcr)."""
    valid = (P @ w + b) >= 0
    pool = P[valid] if valid.any() else P
    out = np.empty_like(R)
    for s in range(0, len(R), chunk):
        out[s:s + chunk] = pool[cdist(R[s:s + chunk], pool).argmin(axis=1)]
    return out


def rphcr_like(R, S_X, S_dtm, thr, w, b):
    """Algorithm 1: accepted vertices with DTM <= thr; if there are none, fall
    back to PHCR (all accepted support vertices). Returns (Z, used_fallback)."""
    acc = (S_X @ w + b) >= 0
    deep_acc = (S_dtm <= thr) & acc
    if deep_acc.any():
        return nearest_valid(R, S_X[deep_acc], w, b), 0
    return nearest_valid(R, S_X, w, b), 1


def probe_linear(R, w, b, sigma=PROBE_SIGMA, r=PROBE_R):
    """PROBE-style recourse for a linear model: require invalidation probability
    <= r under N(0, sigma^2 I) noise on the recourse, i.e.
    w.z + b >= sigma * ||w|| * Phi^{-1}(1-r). Closed form (shift along w)."""
    margin = sigma * float(np.linalg.norm(w)) * float(norm.ppf(1.0 - r))
    score = R @ w + b
    t = np.maximum(0.0, margin + 1e-6 - score) / float(w @ w)
    return R + t[:, None] * w


def lof_core(Xs, alpha=ALPHA, k=20):
    lof = LocalOutlierFactor(n_neighbors=min(k, len(Xs) - 1)).fit(Xs)
    s = -lof.negative_outlier_factor_                 # higher = more outlying
    return s <= np.quantile(s, alpha)


def kde_core(Xs, alpha=ALPHA):
    pca = PCA(n_components=min(10, Xs.shape[1], len(Xs) - 1), random_state=0).fit(Xs)
    lat = pca.transform(Xs)
    gs = GridSearchCV(KernelDensity(kernel="gaussian"),
                      {"bandwidth": np.logspace(-1.0, 0.7, 8)}, cv=5).fit(lat)
    dens = gs.best_estimator_.score_samples(lat)
    return dens >= np.quantile(dens, 1.0 - alpha)


# ----------------------------------------------------------------------------
# One seed
# ----------------------------------------------------------------------------
def run_once(dataset, seed=0, max_rejected=None):
    P = np.load(f"processed_{dataset}.npz", allow_pickle=True)
    X, y = P["X"], P["y"]
    fn = list(P["feature_names"])

    X_tr, y_tr, X_te, X_fut, y_fut, _ = split_present_future(X, y, fn, dataset, seed=seed)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
    w = clf.coef_.ravel().astype(np.float64)
    b = float(clf.intercept_[0])

    R = X_te[(X_te @ w + b) < 0.0].astype(np.float64)
    if max_rejected:
        R = R[:max_rejected]
    if len(R) == 0:
        return None

    X_fav_pres = X_tr[y_tr == 1].astype(np.float64)      # ground-truth favourable
    X_fav_fut = X_fut[y_fut == 1].astype(np.float64)

    Xs_p, dtm_p, st_p, pairs_p = build_tree(X_fav_pres, seed=seed)
    Xs_f, dtm_f, st_f, pairs_f = build_tree(X_fav_fut, seed=seed)
    Vf = seps_from_tree(pairs_f, st_f, MIN_PERS_FRAC, False, (0, 1, 2))
    if len(Vf) < 2:
        return None
    Sfut_X = Xs_f[Vf]
    topo_thr = float(np.median(pdist(Sfut_X)))
    knn_topo = NearestNeighbors(n_neighbors=1).fit(Sfut_X)

    ens = future_ensemble(X_fut, y_fut, seed=seed)
    if not ens:
        return None
    W = np.array([e[0] for e in ens])
    B = np.array([e[1] for e in ens])
    lof_fut = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_fav_fut)

    def evaluate(Z):
        m2 = float((Z @ W.T + B >= 0.0).mean())
        topo = float((knn_topo.kneighbors(Z, n_neighbors=1)[0].ravel() <= topo_thr).mean())
        lof = float((-lof_fut.score_samples(Z)).mean())
        cost = float(np.linalg.norm(Z - R, axis=1).mean())
        return m2, topo, lof, cost

    res = {}

    def record(name, Z, k, fallback=0):
        if isinstance(Z, tuple):                     # rphcr_like returns (Z, used_fallback)
            Z, fallback = Z
        m2, topo, lof, cost = evaluate(Z)
        res[name] = {"M2": m2, "topo": topo, "lof": lof, "cost": cost,
                     "k": int(k), "fallback": int(fallback)}

    n = len(Xs_p)
    order = np.argsort(dtm_p)                                  # deepest first
    rng = np.random.default_rng(seed + 10)

    record("naive_full", nearest_valid(R, X_fav_pres, w, b), len(X_fav_pres))
    record("naive_300", nearest_valid(R, Xs_p, w, b), n)
    thr_all = float(np.quantile(dtm_p, ALPHA))
    record("DTMonly_a0.5", rphcr_like(R, Xs_p, dtm_p, thr_all, w, b), n)
    keep = lof_core(Xs_p)
    record("LOFcore_a0.5", nearest_valid(R, Xs_p[keep], w, b), keep.sum())
    keep = kde_core(Xs_p)
    record("KDEcore_a0.5", nearest_valid(R, Xs_p[keep], w, b), keep.sum())
    record("PROBE_lin", probe_linear(R, w, b), 0)

    supports = [("0.05", seps_from_tree(pairs_p, st_p, 0.05, False, (0, 1, 2))),
                ("essH0", seps_from_tree(pairs_p, st_p, 0.05, True, (0, 1, 2)))]
    supports += [(str(e), seps_from_tree(pairs_p, st_p, e, False, (0, 1, 2))) for e in ETAS]
    for label, V in supports:
        V = np.asarray(V, dtype=int)
        if len(V) == 0:
            continue
        k = len(V)
        S, Sd = Xs_p[V], dtm_p[V]
        record(f"PHCR@{label}", nearest_valid(R, S, w, b), k)
        record(f"RPHCR@{label}",
               rphcr_like(R, S, Sd, float(np.quantile(Sd, ALPHA)), w, b), k)
        if label != "0.05":      # size-matched controls (at 0.05, S ~ all 300 points)
            record(f"DTMdeep_k@{label}", nearest_valid(R, Xs_p[order[:k]], w, b), k)
            ka = max(1, int(round(ALPHA * k)))
            record(f"DTMdeep_ak@{label}", nearest_valid(R, Xs_p[order[:ka]], w, b), ka)
            rr = rng.choice(n, k, replace=False)
            record(f"Random_k@{label}", nearest_valid(R, Xs_p[rr], w, b), k)

    d_fp = cdist(Xs_f, Xs_p)
    res["_shift"] = {"hausdorff": float(max(d_fp.min(axis=1).max(), d_fp.min(axis=0).max())),
                     "mean_nn": float(d_fp.min(axis=1).mean()),
                     "n_rejected": int(len(R)), "n_sub": int(n)}
    return res


def _run_seed_isolated(dataset, seed, max_rejected, timeout=1800):
    cmd = [sys.executable, __file__, "--dataset", dataset, "--_single-seed", str(seed)]
    if max_rejected:
        cmd += ["--max-rejected", str(max_rejected)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"  seed={seed}: timed out, skipped")
        return None
    if proc.returncode != 0:
        print(f"  seed={seed}: worker exited with code {proc.returncode} (likely native crash), skipped")
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("SEED_RESULT:"):
            payload = line[len("SEED_RESULT:"):]
            return None if payload == "null" else json.loads(payload)
    return None


def signflip_p(d, n_mc=20000, seed=0):
    d = np.asarray(d, dtype=float)
    if np.allclose(d, 0.0):
        return 1.0
    obs = abs(d.mean())
    if len(d) <= 14:
        signs = np.array(list(itertools.product([1.0, -1.0], repeat=len(d))))
    else:
        signs = np.random.default_rng(seed).choice([1.0, -1.0], size=(n_mc, len(d)))
    return float((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).mean())


def main(dataset, n_seeds, isolate=False, max_rejected=None, max_extra=10):
    print(f"[PH ablation] {dataset}: {n_seeds} seeds" + (" [isolated]" if isolate else ""))
    runs, seed, attempts = [], 0, 0
    while len(runs) < n_seeds and attempts < n_seeds + max_extra:
        attempts += 1
        t0 = time.time()
        r = (_run_seed_isolated(dataset, seed, max_rejected) if isolate
             else run_once(dataset, seed=seed, max_rejected=max_rejected))
        if r:
            runs.append((seed, r))
            print(f"  seed={seed} ok ({time.time()-t0:.0f}s) {len(runs)}/{n_seeds}")
        else:
            print(f"  seed={seed}: degenerate/crashed, skipped")
        seed += 1

    rows = []
    for s, r in runs:
        for name, m in r.items():
            if name.startswith("_"):
                continue
            rows.append({"seed": s, "variant": name, **m})
    long = pd.DataFrame(rows)
    long.to_csv(f"ph_ablation_seeds_{dataset}.csv", index=False)

    summ = long.groupby("variant")[list(METRICS) + ["k", "fallback"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(f"ph_ablation_summary_{dataset}.csv", index=False)
    print("\nvariant                  |S|     M2            topo          LOF           cost          fallback")
    for _, r in summ.iterrows():
        print(f"{r['variant']:<22s} {r['k_mean']:6.0f}  "
              f"{r['M2_mean']:.3f}+/-{r['M2_std']:.3f}  {r['topo_mean']:.3f}+/-{r['topo_std']:.3f}  "
              f"{r['lof_mean']:.3f}+/-{r['lof_std']:.3f}  {r['cost_mean']:.3f}+/-{r['cost_std']:.3f}  "
              f"{r['fallback_mean']:.2f}")

    piv = {m: long.pivot(index="seed", columns="variant", values=m) for m in METRICS}
    prow = []
    print("\npaired differences A - B (mean over seeds, sign-flip p):")
    for a, b in COMPARISONS:
        if a not in piv["M2"].columns or b not in piv["M2"].columns:
            continue
        line = {"A": a, "B": b}
        txt = []
        for m in METRICS:
            d = (piv[m][a] - piv[m][b]).dropna().values
            line[f"{m}_diff"], line[f"{m}_p"] = float(d.mean()), signflip_p(d)
            txt.append(f"{m} {d.mean():+.3f} (p={line[f'{m}_p']:.3f})")
        prow.append(line)
        print(f"  {a} - {b}: " + "  ".join(txt))
    pd.DataFrame(prow).to_csv(f"ph_ablation_paired_{dataset}.csv", index=False)

    sh = pd.DataFrame([r["_shift"] for _, r in runs])
    print(f"\nshift (present vs future favourable subsample): Hausdorff "
          f"{sh.hausdorff.mean():.3f}+/-{sh.hausdorff.std():.3f}, mean NN dist "
          f"{sh.mean_nn.mean():.3f}+/-{sh.mean_nn.std():.3f}")
    print(f"Saved ph_ablation_{{seeds,summary,paired}}_{dataset}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "heloc", "gmc"])
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--isolate-seeds", action="store_true",
                    help="one subprocess per seed (guards against gudhi segfaults)")
    ap.add_argument("--max-rejected", type=int, default=None)
    ap.add_argument("--_single-seed", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a._single_seed is not None:
        r = run_once(a.dataset, seed=a._single_seed, max_rejected=a.max_rejected)
        print("SEED_RESULT:" + (json.dumps(r) if r is not None else "null"))
        sys.exit(0)
    main(a.dataset, a.n_seeds, isolate=a.isolate_seeds, max_rejected=a.max_rejected)
