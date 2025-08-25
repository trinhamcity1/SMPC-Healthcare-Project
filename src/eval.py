import argparse, json, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--metrics", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.preds)
    y = df["true"].values
    p = df["readmit_prob"].values

    yhat = (p >= 0.5).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1_at_0.5": float(f1_score(y, yhat))
    }
    with open(args.metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
