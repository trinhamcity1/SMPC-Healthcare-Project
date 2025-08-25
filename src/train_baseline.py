import argparse, os, glob, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

def load_sites(sites_dir):
    files = sorted(glob.glob(os.path.join(sites_dir, "site_*.csv")))
    assert files, f"No site files found in {sites_dir}"
    dfs = [pd.read_csv(f) for f in files]
    return pd.concat(dfs, ignore_index=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites_dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--preds", required=True)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.model), exist_ok=True)
    os.makedirs(os.path.dirname(args.preds), exist_ok=True)

    df = load_sites(args.sites_dir)
    y = df["readmit_30d"].values
    X = df.drop(columns=["readmit_30d"])

    # convert timestamps
    for col in ["admit_ts","discharge_ts"]:
        X[col] = pd.to_datetime(X[col])
    min_day = X["admit_ts"].min()
    X["admit_day"] = (X["admit_ts"] - min_day).dt.days
    X["los_days"] = (X["discharge_ts"] - X["admit_ts"]).dt.days.clip(lower=0)
    X = X.drop(columns=["admit_ts","discharge_ts","patient_id"])

    num_cols = [c for c in X.columns if X[c].dtype != "object"]
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]

    pre = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    clf = Pipeline([
        ("pre", pre),
        ("lr", LogisticRegression(max_iter=200))
    ])

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:,1]
    auc = roc_auc_score(yte, p)
    print(f"Validation ROC-AUC: {auc:.3f}")
    joblib.dump(clf, args.model)

    df_te = Xte.copy()
    df_te["readmit_prob"] = p
    df_te["true"] = yte
    df_te["date"] = (df_te["admit_day"]).astype(int)
    df_te.to_csv(args.preds, index=False)
    print(f"Wrote predictions to {args.preds}")
