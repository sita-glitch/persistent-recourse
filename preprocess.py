"""
Step 1 -- Preprocess a tabular recourse-benchmark dataset for PHCR.

Supports four datasets via --dataset:
    adult   : UCI Adult Income           (auto-download from OpenML)
    heloc   : FICO HELOC                  (place heloc.csv next to this script)
    compas  : ProPublica COMPAS 2-year    (auto-download from github)
    gmc     : Give Me Some Credit (Kaggle) (place cs-training.csv next to this script)

Output: processed_{dataset}.npz with keys
    X, y, feature_names, num_mask, cat_mask,
    scaler_mean, scaler_std, num_cols

Convention: y = 1 is the favourable (recourse-target) class for every
dataset.  We flip COMPAS and GMC labels so "no recidivism" / "no
delinquency" are the favourable class.

Run:
    pip install scikit-learn pandas numpy
    python preprocess.py --dataset adult
"""

import argparse
import os
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler, OneHotEncoder

DATASETS = ["adult", "heloc", "compas", "gmc"]

# ============================================================================
# Per-dataset loaders.  Each returns:
#   df            -- pandas frame containing features + target column
#   target_col    -- name of the target column
#   numeric       -- list of numeric feature names
#   categorical   -- list of categorical feature names
#   favourable    -- value of df[target_col] that defines the favourable class
# ============================================================================

def load_adult():
    print("Fetching Adult Income from OpenML ...")
    data = fetch_openml(name="adult", version=2, as_frame=True)
    df = data.frame.replace("?", np.nan).dropna().reset_index(drop=True)
    if "education" in df.columns:
        df = df.drop(columns=["education"])   # collinear with education-num
    numeric = ["age", "fnlwgt", "education-num",
               "capital-gain", "capital-loss", "hours-per-week"]
    categorical = ["workclass", "marital-status", "occupation",
                   "relationship", "race", "sex", "native-country"]
    return df, "class", numeric, categorical, ">50K"

def load_heloc():
    """FICO HELOC -- tries heloc.csv then HelocData.csv in working dir."""
    for path in ("heloc.csv", "HelocData.csv", "heloc_dataset_v1.csv"):
        if os.path.exists(path):
            break
    else:
        raise FileNotFoundError(
            "Couldn't find heloc.csv / HelocData.csv / heloc_dataset_v1.csv "
            "in working directory.  Download from FICO's xML challenge "
            "page (community.fico.com) or a github mirror.")
    print(f"Loading HELOC from {path} ...")
    df = pd.read_csv(path)
    # Auto-detect target column: try common names, otherwise look for a
    # column with only two unique non-numeric values.
    target_candidates = ["RiskPerformance", "Risk_Performance",
                         "risk_performance", "RiskFlag", "Risk_Flag",
                         "Status", "status",
                         "target", "label", "y", "Default"]
    target_col = next((c for c in target_candidates if c in df.columns), None)
    if target_col is None:
        # Fallback: any column with exactly 2 unique values and is not numeric
        for c in df.columns:
            vals = df[c].dropna().unique()
            if len(vals) == 2 and not np.issubdtype(df[c].dtype, np.number):
                target_col = c
                break
    if target_col is None:
        raise KeyError(
            f"Could not auto-detect HELOC target column.  Available "
            f"columns: {list(df.columns)}.  Edit load_heloc() in "
            f"preprocess.py to set the right column name.")
    print(f"  detected target column: '{target_col}'")
    # Identify favourable value: prefer 'Good' / 1 / 'No'
    vals = df[target_col].dropna().unique()
    fav = None
    for cand in ("Good", "good", "No", "no", 0, "0"):
        if cand in vals:
            fav = cand; break
    if fav is None:
        # If only two values, pick the rarer-named one as favourable
        # (heuristic; user can override)
        fav = sorted(vals)[0]
    print(f"  favourable value: {fav!r}  (out of {list(vals)})")
    num_cols = [c for c in df.columns if c != target_col]
    df[num_cols] = df[num_cols].replace([-7, -8, -9], np.nan)
    df = df.dropna().reset_index(drop=True)
    return df, target_col, num_cols, [], fav

def load_compas():
    """ProPublica COMPAS two-year recidivism.  Auto-downloads from github."""
    url = ("https://raw.githubusercontent.com/propublica/compas-analysis/"
           "master/compas-scores-two-years.csv")
    print(f"Fetching COMPAS from {url} ...")
    df = pd.read_csv(url)
    # ProPublica's standard filter
    df = df[(df["days_b_screening_arrest"] <= 30) &
            (df["days_b_screening_arrest"] >= -30) &
            (df["is_recid"] != -1) &
            (df["c_charge_degree"] != "O") &
            (df["score_text"] != "N/A")].reset_index(drop=True)
    # Favourable = NOT recidivating (two_year_recid == 0)
    df["outcome"] = (df["two_year_recid"] == 0).astype(int)
    numeric = ["age", "priors_count", "juv_fel_count",
               "juv_misd_count", "juv_other_count"]
    categorical = ["c_charge_degree", "race", "sex"]
    keep = numeric + categorical + ["outcome"]
    df = df[keep].dropna().reset_index(drop=True)
    return df, "outcome", numeric, categorical, 1

def load_gmc():
    """Give Me Some Credit -- tries cs-training.csv then CreditScoring.csv.
    Handles both the Kaggle version (with index column) and the de-indexed
    version (target as first column)."""
    for path in ("cs-training.csv", "CreditScoring.csv", "GiveMeSomeCredit.csv"):
        if os.path.exists(path):
            break
    else:
        raise FileNotFoundError(
            "Couldn't find cs-training.csv / CreditScoring.csv / "
            "GiveMeSomeCredit.csv.  Download from Kaggle "
            "(kaggle.com/c/GiveMeSomeCredit/data).")
    print(f"Loading Give Me Some Credit from {path} ...")
    df = pd.read_csv(path)
    # Drop a leading unnamed-index column if present (Kaggle style)
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.iloc[:, 1:].reset_index(drop=True)
    print(f"  raw shape: {df.shape}, columns: {list(df.columns)[:3]}...")

    # ---- Appendix B: recode delinquency-count sentinel values as missing ---
    # NumberOfTime30-59DaysPastDueNotWorse / NumberOfTimes90DaysLate /
    # NumberOfTime60-89DaysPastDueNotWorse use 96/98 as data-entry sentinel
    # codes, not real counts (true values are ~0-20). Left in place they sit
    # far outside that range and dominate the DTM scale (this is exactly
    # what Appendix B warns this step prevents). Recode to NaN, record ONE
    # combined missingness indicator (in this dataset the sentinel fires
    # jointly across the three fields), then fill with 0 -- BEFORE dropna()
    # below, which exists to handle GENUINE missingness in MonthlyIncome /
    # NumberOfDependents and must keep dropping only those rows to reproduce
    # n=120,269 (Appendix B).
    delinq_cols = [c for c in (
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
        "NumberOfTime60-89DaysPastDueNotWorse",
    ) if c in df.columns]
    if delinq_cols:
        sentinel_mask = df[delinq_cols].isin([96, 98]).any(axis=1)
        df["delinquency_sentinel_missing"] = sentinel_mask.astype(int)
        for c in delinq_cols:
            df.loc[df[c].isin([96, 98]), c] = np.nan
        df[delinq_cols] = df[delinq_cols].fillna(0)
        print(f"  delinquency sentinel (96/98) rows: {int(sentinel_mask.sum())} "
              f"({sentinel_mask.mean():.3%}) -- recoded + missingness indicator added")
    else:
        print("  WARNING: none of the expected delinquency-count column "
              "names found -- sentinel recoding skipped (check column names "
              "against Appendix B if this dataset isn't the standard Kaggle "
              "cs-training.csv layout)")

    df = df.dropna().reset_index(drop=True)

    # ---- Appendix B: winsorise heavy-tailed fields at the 99.5th percentile
    # before standardisation, on the full cleaned pool (i.e. before the
    # GMC_CAP subsample below) -- "without this step a small number of
    # extreme records dominate the DTM scale."
    winsor_cols = [c for c in (
        "RevolvingUtilizationOfUnsecuredLines", "DebtRatio", "MonthlyIncome",
    ) if c in df.columns]
    for c in winsor_cols:
        cap = df[c].quantile(0.995)
        n_clipped = int((df[c] > cap).sum())
        df[c] = df[c].clip(upper=cap)
        print(f"  winsorised {c} at 99.5th pct (cap={cap:.2f}), "
              f"clipped {n_clipped} rows ({n_clipped/len(df):.3%})")
    if not winsor_cols:
        print("  WARNING: none of the expected heavy-tailed column names "
              "found -- winsorisation skipped")

    # Favourable = NOT delinquent
    df["outcome"] = (df["SeriousDlqin2yrs"] == 0).astype(int)
    numeric = [c for c in df.columns
               if c not in ("SeriousDlqin2yrs", "outcome")]
    df = df[numeric + ["outcome"]].reset_index(drop=True)
    # Subsample if huge -- GMC has 150k rows, which makes step 02's
    # subsampling biased and step 03's bootstrap loop crawl.  Cap at 30k.
    GMC_CAP = 30000
    if len(df) > GMC_CAP:
        print(f"  subsampling {GMC_CAP}/{len(df)} rows for tractability")
        df = df.sample(n=GMC_CAP, random_state=0).reset_index(drop=True)
    return df, "outcome", numeric, [], 1

LOADERS = {"adult": load_adult, "heloc": load_heloc,
           "compas": load_compas, "gmc": load_gmc}

# ============================================================================
# Shared encoding pipeline
# ============================================================================

def main(dataset):
    df, target_col, numeric, categorical, favourable = LOADERS[dataset]()
    print(f"  raw rows after cleaning : {len(df)}")

    # Binary target
    if isinstance(favourable, str):
        y = (df[target_col].astype(str).str.strip() == favourable
             ).astype(int).values
    else:
        y = (df[target_col] == favourable).astype(int).values
    df = df.drop(columns=[target_col])

    # Numeric block: standardise
    X_num_df = df[numeric].astype(float)
    scaler = StandardScaler()
    X_num = scaler.fit_transform(X_num_df.values)

    # Categorical block: one-hot (drop-first), or empty
    if categorical:
        X_cat_df = df[categorical].astype(str)
        enc = OneHotEncoder(drop="first", sparse_output=False)
        X_cat = enc.fit_transform(X_cat_df.values)
        cat_names = enc.get_feature_names_out(categorical)
    else:
        X_cat = np.zeros((len(df), 0), dtype=np.float32)
        cat_names = np.array([], dtype=str)

    X = np.hstack([X_num, X_cat]).astype(np.float32)
    feature_names = np.array(list(numeric) + list(cat_names))
    d_num, d_cat = len(numeric), X_cat.shape[1]
    num_mask = np.array([True] * d_num + [False] * d_cat, dtype=bool)
    cat_mask = ~num_mask

    print(f"  X shape          : {X.shape}")
    print(f"  numeric features : {d_num}")
    print(f"  one-hot features : {d_cat}")
    print(f"  favourable rate  : {y.mean():.3f}")

    out = f"processed_{dataset}.npz"
    np.savez(
        out,
        X=X, y=y,
        feature_names=feature_names,
        num_mask=num_mask, cat_mask=cat_mask,
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_std=scaler.scale_.astype(np.float32),
        num_cols=np.array(numeric),
    )
    print(f"Saved {out}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adult", choices=DATASETS)
    args = ap.parse_args()
    main(args.dataset)