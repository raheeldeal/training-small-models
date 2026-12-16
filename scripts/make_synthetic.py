"""Fake MBD-shaped data with planted signal, for testing the pipeline without downloading anything."""
import os
import sys

import numpy as np
import pandas as pd

out = sys.argv[1] if len(sys.argv) > 1 else "data/synthetic"
n_clients = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
rng = np.random.default_rng(0)
os.makedirs(f"{out}/trx", exist_ok=True)
os.makedirs(f"{out}/targets", exist_ok=True)

start = pd.Timestamp("2021-01-01").value // 10**9
end = pd.Timestamp("2022-12-31").value // 10**9
rows, tgt = [], []
for i in range(n_clients):
    persona = rng.integers(0, 4)
    n = rng.integers(5, 400)
    t = np.sort(rng.integers(start, end, n))
    et = rng.choice(56, n, p=None) if persona == 0 else (rng.integers(0, 8, n) + persona * 8)
    amt = np.round(rng.lognormal(6 + persona, 1.2, n), 2) * rng.choice([1, -1], n, p=[0.7, 0.3])
    rows.append(pd.DataFrame({
        "client_id": f"c{i}", "event_time": pd.to_datetime(t, unit="s"), "amount": amt,
        "currency": rng.choice(["11", "1", "4"], n, p=[0.9, 0.07, 0.03]),
        "event_type": et.astype(str), "event_subtype": (et * 3 + rng.integers(0, 3, n)).astype(str),
        "src_type11": rng.integers(0, 100, n).astype(str), "dst_type11": (persona * 25 + rng.integers(0, 25, n)).astype(str),
    }))
    for mon in pd.date_range("2022-01-01", "2022-12-01", freq="MS"):
        p = np.array([0.05, 0.1, 0.02, 0.08]) * (1 + 2 * (np.arange(4) == persona))
        tgt.append({"client_id": f"c{i}", "mon": mon, **{f"target_{k+1}": int(rng.random() < p[k]) for k in range(4)}})
df = pd.concat(rows, ignore_index=True)
for k, idx in enumerate(np.array_split(np.arange(len(df)), 3)):
    df.iloc[idx].to_parquet(f"{out}/trx/part-{k}.parquet", index=False)
pd.DataFrame(tgt).to_parquet(f"{out}/targets/targets.parquet", index=False)
print(f"wrote {len(df):,} events, {len(tgt):,} target rows to {out}")
