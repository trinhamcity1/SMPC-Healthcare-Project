import argparse, os, pandas as pd
import matplotlib.pyplot as plt

def aggregate(df, freq, outdir):
    base = pd.Timestamp("2024-01-01")
    s = base + pd.to_timedelta(df["date"].astype(int), unit="D")
    tmp = df.copy()
    tmp["date_ts"] = s
    g = tmp.set_index("date_ts").resample(freq)["readmit_prob"].mean().to_frame("avg_risk")
    g.to_csv(os.path.join(outdir, f"risk_{freq}.csv"))
    plt.figure()
    g["avg_risk"].plot(title=f"Average Readmission Risk — {freq.upper()}")
    plt.ylabel("Avg risk")
    plt.xlabel("Time")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"risk_{freq}.png"))
    plt.close()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.preds)
    for freq in ["D","W","M"]:
        aggregate(df, freq, args.outdir)
    print(f"Wrote daily/weekly/monthly aggregates and charts to {args.outdir}")
