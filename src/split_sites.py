import argparse, os, hashlib, pandas as pd

def site_of(pid):
    h = hashlib.sha256(str(pid).encode()).hexdigest()
    return int(h, 16) % 3  # 0,1,2

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True, help="Input CSV (from make_synthetic.py)")
    ap.add_argument("--outdir", required=True, help="Output dir to write 3 site CSVs")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.inp)
    df["site"] = df["patient_id"].apply(site_of)

    for s in [0,1,2]:
        d = df[df["site"]==s].drop(columns=["site"])
        path = os.path.join(args.outdir, f"site_{s}.csv")
        d.to_csv(path, index=False)
        print(f"Wrote {len(d)} rows to {path}")
