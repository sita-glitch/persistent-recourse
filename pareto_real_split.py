"""
pareto_real_split.py -- cost-matched comparison: sweeps ROAR's margin and
G-DiRRAc's radius and compares their (cost, TopoPlaus, M2) curves with PHCR/RPHCR
on the real present/future split.

Run:  python pareto_real_split.py --dataset adult
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist

from phcr_core import (
    build_s_eps, split_present_future, future_ensemble,
    naive, phcr, rphcr, MIN_PERS_FRAC,
)
from baselines import recourse_roar, recourse_gdirrac, _bootstrap_classifiers

DEFAULT_DEPTH_FRAC = 0.50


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

    ens = future_ensemble(X_fut, y_fut, seed=seed)
    W = np.array([w for w, _ in ens])
    Bv = np.array([b for _, b in ens])

    rejected = X_te[(X_te @ w_p + b_p) < 0.0]
    print(f"  rejected: {len(rejected)} / {len(X_te)}")

    topo_thr = float(np.median(pdist(Sfut_X))) if len(Sfut_X) > 1 else np.inf
    knn_topo = NearestNeighbors(n_neighbors=1).fit(Sfut_X)

    def score(Z):
        m2 = float((Z @ W.T + Bv >= 0.0).mean(axis=1).mean())
        d_topo = knn_topo.kneighbors(Z, n_neighbors=1)[0].ravel()
        topo = float((d_topo <= topo_thr).mean())
        cost = float(np.linalg.norm(Z - rejected, axis=1).mean())
        return cost, m2, topo

    print("Fixed-point references (naive / PHCR default) ...")
    Z_naive = np.array([naive(x, X_fav_pres, w_p, b_p) for x in rejected])
    ref_cost_naive, ref_m2_naive, ref_topo_naive = score(Z_naive)
    Z_phcr = np.array([phcr(x, Spres_X, w_p, b_p) for x in rejected])
    ref_cost_phcr, ref_m2_phcr, ref_topo_phcr = score(Z_phcr)

    curves = {}

    print("Sweeping RPHCR alpha ...")
    rows = []
    for alpha in [1.0, 0.8, 0.7, 0.5, 0.3, 0.2, 0.1]:
        thr = float(np.quantile(Spres_dtm, alpha))
        Z = np.array([rphcr(x, Spres_X, Spres_dtm, thr, w_p, b_p) for x in rejected])
        c, m2, topo = score(Z)
        rows.append((alpha, c, m2, topo))
        print(f"    alpha={alpha:.2f}  cost={c:.3f}  M2={m2:.3f}  topo={topo:.3f}")
    curves["RPHCR"] = rows

    print("Sweeping ROAR delta_frac ...")
    rows = []
    for df_r in [0.0, 0.05, 0.10, 0.20, 0.40, 0.80, 1.50]:
        try:
            Z = np.array([recourse_roar(x, w_p, b_p, delta_frac=df_r) for x in rejected])
        except ValueError:
            continue
        c, m2, topo = score(Z)
        rows.append((df_r, c, m2, topo))
        print(f"    delta_frac={df_r:.2f}  cost={c:.3f}  M2={m2:.3f}  topo={topo:.3f}")
    curves["ROAR"] = rows

    print("Sweeping G-DiRRAc delta_dro ...")
    ensemble50 = _bootstrap_classifiers(X_tr, y_tr, B=50, seed=seed + 3)
    rows = []
    for dd in [0.50, 0.25, 0.10, 0.05, 0.01, 0.001]:
        Z = np.array([recourse_gdirrac(x, ensemble50, delta_dro=dd) for x in rejected])
        c, m2, topo = score(Z)
        rows.append((dd, c, m2, topo))
        print(f"    delta_dro={dd:.3f}  cost={c:.3f}  M2={m2:.3f}  topo={topo:.3f}")
    curves["G-DiRRAc"] = rows

    all_rows = []
    for name, rows in curves.items():
        for param, c, m2, topo in rows:
            all_rows.append({"method": name, "param": param,
                              "cost": c, "M2": m2, "TopoPlaus": topo})
    df = pd.DataFrame(all_rows)
    out_csv = f"pareto_real_split_{dataset}.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")

    print("\nCost-matched M_2 (linear interpolation of each method's own "
          "sweep onto naive's / PHCR-default's mean cost):")
    matched_rows = []
    for ref_name, ref_cost in [("naive", ref_cost_naive), ("phcr_default", ref_cost_phcr)]:
        for name, rows in curves.items():
            arr = np.array([(c, m2) for _, c, m2, _ in rows])
            order = np.argsort(arr[:, 0])
            arr = arr[order]
            if ref_cost < arr[0, 0] or ref_cost > arr[-1, 0]:
                note = "extrapolated (ref cost outside this method's swept range)"
            else:
                note = "interpolated"
            m2_at_ref = float(np.interp(ref_cost, arr[:, 0], arr[:, 1]))
            matched_rows.append({"reference": ref_name, "reference_cost": ref_cost,
                                  "method": name, "M2_at_reference_cost": m2_at_ref,
                                  "note": note})
            print(f"  at {ref_name} cost ({ref_cost:.3f}): {name:10s} "
                  f"M2~={m2_at_ref:.3f}  [{note}]")
    pd.DataFrame(matched_rows).to_csv(f"cost_matched_real_split_{dataset}.csv", index=False)
    print(f"Saved cost_matched_real_split_{dataset}.csv")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(ref_cost_naive, ref_m2_naive, s=130, c="#9467bd", marker="o",
               edgecolor="black", zorder=3, label="naive (fixed)")
    style = {"RPHCR": ("#1f77b4", "^-"),
             "ROAR": ("#bcbd22", "s-"), "G-DiRRAc": ("#17becf", "D-")}
    for name, rows in curves.items():
        arr = np.array([(c, m2) for _, c, m2, _ in rows])
        order = np.argsort(arr[:, 0])
        col, mk = style[name]
        ax.plot(arr[order, 0], arr[order, 1], mk, color=col, linewidth=2,
                markersize=8, markeredgecolor="black", markeredgewidth=0.5,
                label=name)
    ax.set_xlabel("mean recourse cost (L2, standardised)")
    ax.set_ylabel("future-valid rate M_2")
    ax.set_title(f"Cost-vs-M2 Pareto curves, real split ({dataset})")
    ax.grid(linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"pareto_real_split_{dataset}.png", dpi=120)
    print(f"Saved pareto_real_split_{dataset}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "heloc", "gmc"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.dataset, seed=a.seed)
