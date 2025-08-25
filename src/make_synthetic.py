import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def gen_data(n=10000, days=60, seed=42):
    rng = np.random.default_rng(seed)
    start = datetime.now() - timedelta(days=days)
    rows = []
    for i in range(n):
        pid = rng.integers(100000, 999999)
        admit_offset = rng.integers(0, days)
        los_days = max(1, int(np.round(rng.normal(3, 1.2))))
        admit_ts = start + timedelta(days=int(admit_offset))
        discharge_ts = admit_ts + timedelta(days=los_days)
        age = int(np.clip(np.round(rng.normal(62, 15)), 18, 95))
        sex = rng.choice(['M','F'])
        lab_glucose = float(np.clip(rng.normal(110, 25), 60, 320))
        lab_creatinine = float(np.clip(rng.normal(1.1, 0.4), 0.3, 5.0))
        vitals_hr = float(np.clip(rng.normal(78, 12), 40, 150))
        vitals_bp_sys = float(np.clip(rng.normal(125, 18), 85, 210))
        dx_count = int(np.clip(np.round(rng.normal(4, 2)), 0, 20))
        prior_readmit = rng.integers(0, 4)

        # synthetic logit for readmission risk
        logit = (
            -4.0
            + 0.02*(age-60)
            + 0.015*(lab_glucose-100)
            + 0.8*(lab_creatinine-1.0)
            + 0.01*(vitals_hr-70)
            + 0.008*(vitals_bp_sys-120)
            + 0.12*dx_count
            + 0.35*prior_readmit
        )
        p = 1/(1+np.exp(-logit))
        readmit_30d = 1 if rng.random() < p else 0

        rows.append({
            "patient_id": pid,
            "admit_ts": admit_ts.strftime("%Y-%m-%d"),
            "discharge_ts": discharge_ts.strftime("%Y-%m-%d"),
            "age": age,
            "sex": sex,
            "lab_glucose": lab_glucose,
            "lab_creatinine": lab_creatinine,
            "vitals_hr": vitals_hr,
            "vitals_bp_sys": vitals_bp_sys,
            "dx_count": dx_count,
            "prior_readmit": prior_readmit,
            "readmit_30d": readmit_30d
        })
    return pd.DataFrame(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Path to output CSV, e.g., data/all_patients.csv")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--days", type=int, default=60)
    args = ap.parse_args()

    df = gen_data(n=args.n, days=args.days)
    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")
