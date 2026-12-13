"""
capped_interior.py -- real-data test of the scale-capped persistent support
with continuous (interior) projection.

Supports, all built on the same seed-specific 300-point favourable sample
(phcr_core.build_tree: PCA-10, DTM-Rips, canonical pairs, eta = 0.05):

  Vertex           nearest accepted vertex of S_eps (= PHCR, Table 2)
  Interior         continuous projection onto the realisation of S_eps
                   (closure of persistence pairs; Definition 3 as published)
  InteriorCapped   same, keeping only edges/triangles with entry time <= t*
                   (all retained data vertices are kept), where
                   t* = largest birth among the retained persistent features.
                   Removes H1 death triangles and late H0 bridges, i.e. the
                   simplices that span holes or gaps between clusters.
  *+round          the interior recourse with integer features rounded and
                   each one-hot block snapped to its largest level; if rounding
                   leaves f's acceptance region, the vertex recourse is used
                   instead (fraction reported as repaired_frac_*)

Projection is exact: only simplices whose vertices are all accepted by f are
used (so every interior point is accepted, f being linear), and the nearest
point is found per simplex in closed form (vertex, segment, or triangle; the
faces of a triangle are separate simplices of the closure).

Metrics (Table-2 conventions): M1, M2, TopoPlaus, kNN (5-NN distance to the
future favourable cloud), LOF, cost, distance to the nearest present
favourable point, and realisability: int_valid (integer-valued features are
whole numbers) and onehot_valid (every categorical block is a valid level).

Run (after preprocess.py):
    python capped_interior.py --dataset adult --n-seeds 5 --isolate-seeds
    python capped_interior.py --dataset heloc --n-seeds 5
    python capped_interior.py --dataset gmc   --n-seeds 5 --isolate-seeds
Output:
    capped_interior_seeds_{dataset}.csv, capped_interior_summary_{dataset}.csv,
    capped_interior_paired_{dataset}.csv
"""
import argparse
import itertools
import json
import subprocess
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from phcr_core import build_tree, split_present_future, future_ensemble, MIN_PERS_FRAC

warnings.filterwarnings("ignore")
METRICS = ("M1", "M2", "topo", "knn", "lof", "cost", "dist_to_data", "int_valid", "onehot_valid")
COMPARISONS = [("InteriorCapped", "Interior"), ("InteriorCapped", "Vertex"),
               ("InteriorCapped+round", "Vertex"), ("InteriorCapped+round", "Interior+round")]


def get_complex(X_fav, seed):
    """(vertex coordinates, persistence pairs, filtration lookup). Separate
    function so tests can substitute a small exact complex."""
    X, _, st, pairs = build_tree(X_fav, seed=seed)
    return X, pairs, st.filtration


def pair_support(pairs, filt, eta=MIN_PERS_FRAC):
    """Definition 3: closure of retained persistence pairs. Also returns the
    largest birth among retained features (the default cap t*)."""
    by = defaultdict(list)
    for sb, sd in pairs:
        if len(sb) and len(sd):
            by[len(sb) - 1].append(filt(sd) - filt(sb))
    cut = {d: eta * max(v) for d, v in by.items() if v}
    keep, births = set(), []
    for sb, sd in pairs:
        if not len(sb):
            continue
        dim = len(sb) - 1
        if not len(sd):
            if dim != 0:
                continue
        elif filt(sd) - filt(sb) < cut.get(dim, 0.0) - 1e-12:
            continue
        births.append(filt(sb))
        for s in (sb, sd):
            s = tuple(sorted(int(v) for v in s))
            for r in range(1, len(s) + 1):
                keep.update(itertools.combinations(s, r))
    return keep, max(births)


def project_union(R, X, simplices):
    """Exact nearest point of the union of simplex realisations, for every row of R."""
    best_d = np.full(len(R), np.inf)
    best_P = np.zeros_like(R)
    for s in simplices:
        if len(s) == 1:
            a = X[s[0]]
            Ra = R - a
            d2 = (Ra * Ra).sum(1)
            upd = d2 < best_d
            best_d[upd], best_P[upd] = d2[upd], a
        elif len(s) == 2:
            a, b = X[s[0]], X[s[1]]
            ab = b - a
            L2 = float(ab @ ab)
            if L2 < 1e-18:
                continue
            Ra = R - a
            r = Ra @ ab
            t = np.clip(r / L2, 0.0, 1.0)
            d2 = (Ra * Ra).sum(1) - 2 * t * r + t * t * L2
            upd = d2 < best_d - 1e-15
            if upd.any():
                best_d[upd] = d2[upd]
                best_P[upd] = a + t[upd, None] * ab
        else:
            a, b, c = X[list(s)]
            v0, v1 = b - a, c - a
            g00, g01, g11 = float(v0 @ v0), float(v0 @ v1), float(v1 @ v1)
            det = g00 * g11 - g01 * g01
            if det <= 1e-12 * max(g00 * g11, 1e-30):
                continue
            Ra = R - a
            r0, r1 = Ra @ v0, Ra @ v1
            l1 = (g11 * r0 - g01 * r1) / det
            l2 = (g00 * r1 - g01 * r0) / det
            inside = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
            d2 = np.where(inside, (Ra * Ra).sum(1) - (l1 * r0 + l2 * r1), np.inf)
            upd = d2 < best_d - 1e-15
            if upd.any():
                best_d[upd] = d2[upd]
                best_P[upd] = a + l1[upd, None] * v0 + l2[upd, None] * v1
    return best_P


class Realiser:
    """Checks / restores integer features and drop-first one-hot blocks."""
    def __init__(self, P, X_all):
        fn = [str(f) for f in P["feature_names"]]
        self.num = np.where(P["num_mask"])[0]
        self.mean = P["scaler_mean"].astype(np.float64)
        self.std = P["scaler_std"].astype(np.float64)
        raw = X_all[:, self.num] * self.std + self.mean
        self.int_mask = np.all(np.abs(raw - np.round(raw)) < 0.01, axis=0)
        blocks = defaultdict(list)
        for j in np.where(P["cat_mask"])[0]:
            blocks[fn[j].split("_", 1)[0]].append(j)
        self.blocks = list(blocks.values())

    def check(self, Z):
        n = len(Z)
        int_ok = np.ones(n, bool)
        if self.int_mask.any():
            raw = Z[:, self.num][:, self.int_mask] * self.std[self.int_mask] + self.mean[self.int_mask]
            int_ok = np.all(np.abs(raw - np.round(raw)) < 0.01, axis=1)
        oh_ok = np.ones(n, bool)
        for idx in self.blocks:
            e = Z[:, idx]
            oh_ok &= np.all((np.abs(e) < 1e-3) | (np.abs(e - 1) < 1e-3), axis=1) & (e.sum(1) <= 1 + 1e-3)
        return int_ok, oh_ok

    def round(self, Z):
        Z = Z.copy()
        if self.int_mask.any():
            cols = self.num[self.int_mask]
            m, s = self.mean[self.int_mask], self.std[self.int_mask]
            Z[:, cols] = (np.round(Z[:, cols] * s + m) - m) / s
        for idx in self.blocks:
            e = Z[:, idx]
            choice = np.argmax(np.column_stack([1.0 - e.sum(1), e]), axis=1)   # 0 = reference level
            Z[:, idx] = 0.0
            rows = np.where(choice > 0)[0]
            Z[rows, np.asarray(idx)[choice[rows] - 1]] = 1.0
        return Z


def run_once(dataset, seed=0, max_rejected=None):
    P = np.load(f"processed_{dataset}.npz", allow_pickle=True)
    X_all, y = P["X"].astype(np.float64), P["y"]
    fn = list(P["feature_names"])
    rz = Realiser(P, X_all)

    X_tr, y_tr, X_te, X_fut, y_fut, _ = split_present_future(X_all, y, fn, dataset, seed=seed)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
    w, b = clf.coef_.ravel().astype(np.float64), float(clf.intercept_[0])
    R = X_te[(X_te @ w + b) < 0.0]
    if max_rejected:
        R = R[:max_rejected]
    if len(R) == 0:
        return None
    X_fav, X_fav_fut = X_tr[y_tr == 1], X_fut[y_fut == 1]

    Xs, pairs, filt = get_complex(X_fav, seed)
    S, t_star = pair_support(pairs, filt)
    capped = [s for s in S if len(s) == 1 or filt(list(s)) <= t_star]   # cap edges/triangles, keep data vertices
    acc = (Xs @ w + b) >= 0.0
    feasible = lambda simp: [s for s in simp if all(acc[v] for v in s)]
    S_f, C_f = feasible(sorted(S)), feasible(sorted(capped))

    # future-side evaluation objects (same conventions as Table 2)
    Xf, pairs_f, filt_f = get_complex(X_fav_fut, seed)
    Sfut, _ = pair_support(pairs_f, filt_f)
    Sfut_X = Xf[sorted({v for s in Sfut for v in s})]
    if len(Sfut_X) < 2:
        return None
    topo_thr = float(np.median(pdist(Sfut_X)))
    nn_topo = NearestNeighbors(n_neighbors=1).fit(Sfut_X)
    nn5 = NearestNeighbors(n_neighbors=5).fit(X_fav_fut)
    nn_data = NearestNeighbors(n_neighbors=1).fit(X_fav)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_fav_fut)
    ens = future_ensemble(X_fut, y_fut, seed=seed)
    W, B = np.array([e[0] for e in ens]), np.array([e[1] for e in ens])

    Z = {}
    acc_v = Xs[acc] if acc.any() else Xs
    Z["Vertex"] = acc_v[NearestNeighbors(n_neighbors=1).fit(acc_v).kneighbors(R)[1].ravel()]
    Z["Interior"] = project_union(R, Xs, S_f) if S_f else Z["Vertex"]
    Z["InteriorCapped"] = project_union(R, Xs, C_f) if C_f else Z["Vertex"]
    repaired = {}
    for base in ("Interior", "InteriorCapped"):
        Zr = rz.round(Z[base])
        bad = (Zr @ w + b) < 0.0                 # rounding left f's acceptance region
        Zr[bad] = Z["Vertex"][bad]               # fall back to the vertex recourse
        Z[f"{base}+round"], repaired[base] = Zr, float(bad.mean())

    out = {"_info": {"t_star": float(t_star), "n_rejected": int(len(R)),
                     "repaired_frac_interior": repaired["Interior"],
                     "repaired_frac_capped": repaired["InteriorCapped"],
                     "n_support": len(S), "n_capped": len(capped),
                     "n_support_feasible": len(S_f), "n_capped_feasible": len(C_f),
                     "n_triangles_support": sum(len(s) == 3 for s in S),
                     "n_triangles_capped": sum(len(s) == 3 for s in capped)}}
    for name, Zm in Z.items():
        int_ok, oh_ok = rz.check(Zm)
        out[name] = {
            "M1": float(((Zm @ w + b) >= -1e-9).mean()),
            "M2": float((Zm @ W.T + B >= 0).mean()),
            "topo": float((nn_topo.kneighbors(Zm)[0].ravel() <= topo_thr).mean()),
            "knn": float(nn5.kneighbors(Zm)[0].mean(axis=1).mean()),
            "lof": float((-lof.score_samples(Zm)).mean()),
            "cost": float(np.linalg.norm(Zm - R, axis=1).mean()),
            "dist_to_data": float(nn_data.kneighbors(Zm)[0].mean()),
            "int_valid": float(int_ok.mean()),
            "onehot_valid": float(oh_ok.mean()),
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
            print(f"  seed={seed} ok ({time.time()-t0:.0f}s)  t*={i['t_star']:.3f}  "
                  f"simplices {i['n_support']} -> capped {i['n_capped']}  "
                  f"(triangles {i['n_triangles_support']} -> {i['n_triangles_capped']})  "
                  f"rounding repaired {i['repaired_frac_capped']:.1%}")
        else:
            print(f"  seed={seed}: degenerate/crashed, skipped")
        seed += 1

    rows = [{"seed": s, "method": m, **v} for s, r in runs for m, v in r.items() if m != "_info"]
    df = pd.DataFrame(rows)
    df.to_csv(f"capped_interior_seeds_{dataset}.csv", index=False)
    summ = df.groupby("method")[list(METRICS)].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(f"capped_interior_summary_{dataset}.csv", index=False)
    print(f"\n{dataset}: mean +/- std over {len(runs)} seeds")
    print(f"{'method':<22s}" + "".join(f"{m:>16s}" for m in METRICS))
    for m in ["Vertex", "Interior", "InteriorCapped", "Interior+round", "InteriorCapped+round"]:
        if m in summ.index:
            print(f"{m:<22s}" + "".join(f"{summ.loc[m, f'{k}_mean']:9.3f}+/-{summ.loc[m, f'{k}_std']:.3f}"
                                        .rjust(16) for k in METRICS))
    prow = []
    print("\npaired differences A - B (sign-flip p):")
    for a, bname in COMPARISONS:
        pa, pb = df[df.method == a].set_index("seed"), df[df.method == bname].set_index("seed")
        line, txt = {"A": a, "B": bname}, []
        for k in ("M2", "topo", "knn", "lof", "cost", "onehot_valid", "M1"):
            d = (pa[k] - pb[k]).dropna().values
            line[f"{k}_diff"], line[f"{k}_p"] = float(d.mean()), signflip_p(d)
            txt.append(f"{k} {d.mean():+.3f} (p={line[f'{k}_p']:.3f})")
        prow.append(line)
        print(f"  {a} - {bname}: " + "  ".join(txt))
    pd.DataFrame(prow).to_csv(f"capped_interior_paired_{dataset}.csv", index=False)
    print(f"Saved capped_interior_{{seeds,summary,paired}}_{dataset}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "heloc", "gmc"])
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--isolate-seeds", action="store_true")
    ap.add_argument("--max-rejected", type=int, default=None)
    ap.add_argument("--_single-seed", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a._single_seed is not None:
        r = run_once(a.dataset, seed=a._single_seed, max_rejected=a.max_rejected)
        print("SEED_RESULT:" + (json.dumps(r) if r is not None else "null"))
        sys.exit(0)
    main(a.dataset, a.n_seeds, isolate=a.isolate_seeds, max_rejected=a.max_rejected)
