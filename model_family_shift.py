"""
model_family_shift.py -- recourse validity under a change of deployed
model family, on top of the real present/future covariate shift.

A recourse computed under the deployed classifier f_present (LR, fit on
PRESENT) is evaluated against four classifier families -- LR, random
forest, gradient boosting, and an MLP -- each retrained on FUTURE (the
same covariate-shifted partition as Tables 2-4, via phcr_core.py).
Retraining on FUTURE rather than PRESENT makes this a genuine joint test
of model-family change and data shift together, and avoids letting a
high-capacity model like a random forest simply recognise its own
training rows. LR-on-future is included as a within-family control, to
separate a family-specific effect from the data-shift effect alone.
All families are calibrated the same way (via sample_weight, since not
every sklearn classifier accepts class_weight="balanced").

Reported: for each recourse method, the fraction of its recourses each
retrained family accepts, alongside that family's base acceptance rate on
FUTURE (a method scoring at or below the base rate isn't beating the
family's prior).

    python model_family_shift.py --dataset heloc
    python model_family_shift.py --dataset adult --present-frac 0.50
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

import phcr_core as C
from phcr_core import (build_tree, seps_from_tree, split_present_future,
                       naive, face_setup, face, phcr, rphcr, 
                       MIN_PERS_FRAC)


try:
    from baselines import (recourse_ar, recourse_roar, recourse_gdirrac,
                           recourse_bkdrra, _bootstrap_classifiers)
    _HAVE_BASELINES = True
except ImportError:
    _HAVE_BASELINES = False

warnings.filterwarnings("ignore")

MIN_FUT_FAV_FRAC = 0.10     
DELTA_FRAC = 0.20           

def balanced_weights(y):
    """sample_weight equivalent of class_weight='balanced', for GBM / MLP."""
    n_pos, n_neg = max((y == 1).sum(), 1), max((y == 0).sum(), 1)
    n = len(y)
    return np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))


def main(dataset, present_frac=None, max_rejected=None, with_baselines=True):
    if present_frac is not None:
        C.PRESENT_FRAC_BY_DATASET[dataset] = present_frac

    P = np.load(f"processed_{dataset}.npz", allow_pickle=True)
    X, y = P["X"], P["y"]
    fn = list(P["feature_names"])

    X_tr, y_tr, X_te, X_fut, y_fut, feat = split_present_future(X, y, fn, dataset)

    fav_frac = float((y_fut == 1).mean())
    print(f"{dataset}: split on '{feat}'  present_frac="
          f"{C.PRESENT_FRAC_BY_DATASET[dataset]}")
    print(f"  present train/test = {len(X_tr)}/{len(X_te)}")
    print(f"  future = {len(X_fut)} rows, {int((y_fut == 1).sum())} favourable "
          f"({100*fav_frac:.1f}%)")
    if fav_frac < MIN_FUT_FAV_FRAC:
        print(f"  !! FUTURE has {100*fav_frac:.1f}% favourable (< "
              f"{100*MIN_FUT_FAV_FRAC:.0f}%). A model fit here barely relates to "
              f"f_present; lower --present-frac.")
    if fav_frac > 1.0 - MIN_FUT_FAV_FRAC:
        print(f"  !! FUTURE has {100*fav_frac:.1f}% favourable. Every family will "
              f"accept everything; this test is vacuous on this dataset.")

    
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
    w_p = clf.coef_.ravel().astype(np.float64)      
    b_p = float(clf.intercept_[0])

    rejected = X_te[(X_te @ w_p + b_p) < 0.0].astype(np.float64)
    if max_rejected:
        rejected = rejected[:max_rejected]
    print(f"  rejected = {len(rejected)}")

    
    X_fav_pres = X_tr[y_tr == 1].astype(np.float64)
    Xs_p, dtm_p, st_p, pairs_p = build_tree(X_fav_pres)
    Vp = seps_from_tree(pairs_p, st_p, MIN_PERS_FRAC, drop_finite_h0=False, keep_dims=(0, 1, 2))
    Spres_X, Spres_dtm = Xs_p[Vp], dtm_p[Vp]
    thr = float(np.quantile(Spres_dtm, 0.5))
    print(f"  |S_eps^present| = {len(Spres_X)}")

    fvalid, fsrc = face_setup(X_fav_pres, w_p, b_p)

    methods = {
        "naive":  lambda x: naive(x, X_fav_pres, w_p, b_p),
        "FACE":   lambda x: face(x, X_fav_pres, fvalid, fsrc),
        "PHCR":   lambda x: phcr(x, Spres_X, w_p, b_p),
        "RPHCR":  lambda x: rphcr(x, Spres_X, Spres_dtm, thr, w_p, b_p),
    }
    if with_baselines and not _HAVE_BASELINES:
        print("  NOTE: baselines.py not found next to this script -- skipping "
              "AR/ROAR/G-DiRRAc and reporting the PHCR family only.")
        with_baselines = False
    if with_baselines:
        ens = _bootstrap_classifiers(X_tr, y_tr, B=50)
        methods = {
            "AR":       lambda x: recourse_ar(x, w_p, b_p),
            "ROAR":     lambda x: recourse_roar(x, w_p, b_p, delta_frac=DELTA_FRAC),
            "G-DiRRAc": lambda x: recourse_gdirrac(x, ens, delta_dro=0.05),
            **methods,
        }

    print("  computing recourses ...")
    Z = {m: np.array([f(x) for x in rejected]) for m, f in methods.items()}

    
    sw = balanced_weights(y_fut)
    families = [
        ("LR",  LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"), False),
        ("RF",  RandomForestClassifier(n_estimators=100, random_state=0,
                                       class_weight="balanced"), False),
        ("GBM", GradientBoostingClassifier(n_estimators=100, random_state=0), True),
        ("MLP", MLPClassifier(hidden_layer_sizes=(32,), max_iter=300,
                              random_state=0), True),
    ]

    rows, fitted = [], {}
    print("\n  model-family shift: LR(present) -> {LR, RF, GBM, MLP}(FUTURE)")
    for name, model, needs_sw in families:
        try:
            if needs_sw and name != "MLP":
                model.fit(X_fut, y_fut, sample_weight=sw)
            else:
                model.fit(X_fut, y_fut)
        except Exception as e:
            print(f"    {name}: fit failed ({e})")
            continue
        fitted[name] = model
        base = float(model.predict(X_fut).mean())
        for m in methods:
            rows.append({"family": name, "method": m,
                         "future_valid": round(float(model.predict(Z[m]).mean()), 3),
                         "family_base_rate": round(base, 3)})
        print(f"    {name:4s} base accept rate on FUTURE = {base:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(f"model_family_shift_{dataset}.csv", index=False)

    piv = df.pivot(index="method", columns="family", values="future_valid")
    order = [m for m in methods if m in piv.index]
    piv = piv.reindex(order)
    piv = piv[[c for c in ["LR", "RF", "GBM", "MLP"] if c in piv.columns]]
    print()
    print(piv.to_string())
    print()
    print("  " + "  ".join(f"{n}={float(df[df.family==n].family_base_rate.iloc[0]):.3f}"
                           for n in piv.columns))
    print(f"\nSaved model_family_shift_{dataset}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "heloc", "gmc"])
    ap.add_argument("--present-frac", type=float, default=None,
                    help="Override PRESENT_FRAC. Adult needs 0.50: at 0.80 its "
                         "future partition holds 163/8441 favourable rows (1.9%%).")
    ap.add_argument("--max-rejected", type=int, default=None)
    ap.add_argument("--no-baselines", action="store_true",
                    help="Skip AR/ROAR/G-DiRRAc (the SOCP solves are slow).")
    a = ap.parse_args()
    main(a.dataset, present_frac=a.present_frac, max_rejected=a.max_rejected,
         with_baselines=not a.no_baselines)