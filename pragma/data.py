"""Turn raw MBD transaction parquet files into compact token arrays.

Each transaction becomes F field tokens (PRAGMA's key-value idea):
  - categorical columns -> one id per value (top-K by frequency, rest -> UNK)
  - numeric columns     -> percentile bucket (plus a dedicated zero bucket)
  - time                -> log(1 + seconds since previous event) + calendar features

Token ids per field: 0 = PAD, 1 = MASK, 2 = UNK, 3+ = real values.

Output (in --out dir):
  codes.npy   int16/int32 [N_events, F]
  times.npy   int64 [N_events]          unix seconds
  offsets.npy int64 [N_clients + 1]     client i owns rows offsets[i]:offsets[i+1]
  clients.npy object/str [N_clients]    raw client ids
  meta.json   field names, vocab sizes, bin edges
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PAD, MASK, UNK, OFFSET = 0, 1, 2, 3

ID_CANDIDATES = ["client_id", "clientid", "client", "id", "app_id"]
TIME_CANDIDATES = ["event_time", "trans_date", "event_dt", "timestamp", "time", "date"]


def find_col(cols, candidates, contains=None):
    low = {c.lower(): c for c in cols}
    for c in candidates:
        if c in low:
            return low[c]
    if contains:
        for c in cols:
            if any(k in c.lower() for k in contains):
                return c
    return None


def read_table(path_glob: str, max_files: int | None = None) -> pd.DataFrame:
    files = sorted(glob.glob(path_glob, recursive=True))
    files = [f for f in files if f.endswith(".parquet") or os.path.isdir(f) is False]
    files = [f for f in files if f.endswith(".parquet")]
    if not files:
        raise SystemExit(f"No parquet files match {path_glob}")
    if max_files:
        files = files[:max_files]
    tables = [pq.read_table(f) for f in files]
    table = pa.concat_tables(tables, promote_options="default")
    # ptls format stores one row per client with list columns: explode them.
    list_cols = [f.name for f in table.schema if pa.types.is_list(f.type) or pa.types.is_large_list(f.type)]
    df = table.to_pandas(strings_to_categorical=True)  # categoricals keep RAM low on a laptop
    if list_cols:
        df = df.explode(list_cols, ignore_index=True)
        df = df.dropna(subset=[list_cols[0]])
    return df


def _vstr(v) -> str:
    """Stable string form of a category value (22.0 -> '22') so raw events can be mapped back to ids."""
    try:
        f = float(v)
        if f == int(f):
            return str(int(f))
    except (TypeError, ValueError):
        pass
    return str(v)


def to_seconds(s: pd.Series) -> np.ndarray:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.astype("datetime64[s]").astype("int64").to_numpy()
    s = pd.to_numeric(s, errors="coerce").fillna(0)
    v = s.to_numpy().astype("float64")
    if v.max() > 1e12:  # milliseconds
        v = v / 1000.0
    return v.astype("int64")


def build(df: pd.DataFrame, out: str, max_vocab: int, n_bins: int, numeric_cols=None, drop_cols=()):
    os.makedirs(out, exist_ok=True)
    id_col = find_col(df.columns, ID_CANDIDATES, contains=["client"])
    time_col = find_col(df.columns, TIME_CANDIDATES, contains=["time", "date"])
    if id_col is None or time_col is None:
        raise SystemExit(f"Could not find id/time columns in {list(df.columns)}; pass --id-col/--time-col")
    print(f"id column: {id_col}   time column: {time_col}")

    df["_t"] = to_seconds(df[time_col])
    key = df[id_col]
    kcodes = key.cat.codes.to_numpy() if isinstance(key.dtype, pd.CategoricalDtype) else pd.factorize(key)[0]
    order = np.lexsort((df["_t"].to_numpy(), kcodes))
    df = df.iloc[order].reset_index(drop=True)
    kcodes = kcodes[order]

    fields = [c for c in df.columns if c not in (id_col, time_col, "_t") and c not in drop_cols]
    if numeric_cols is None:
        # MBD: only `amount` is a true continuous value. Integer columns come back as float64 when they
        # contain nulls, so dtype alone is not a safe signal; every other column is a categorical code.
        numeric_cols = [c for c in fields if c == "amount"] or [c for c in fields if pd.api.types.is_float_dtype(df[c])]
    meta = {"fields": [], "id_col": id_col, "time_col": time_col}
    codes = np.zeros((len(df), len(fields)), dtype=np.int32)

    for j, c in enumerate(fields):
        col = df[c]
        if c in numeric_cols:
            v = pd.to_numeric(col, errors="coerce").to_numpy().astype("float64")
            nz = v[np.isfinite(v) & (v != 0)]
            sample = nz if len(nz) < 2_000_000 else np.random.default_rng(0).choice(nz, 2_000_000, replace=False)
            edges = np.unique(np.quantile(sample, np.linspace(0, 1, n_bins + 1)[1:-1])) if len(sample) else np.array([])
            ids = np.searchsorted(edges, v) + OFFSET + 1  # OFFSET reserved for exact zero
            ids[v == 0] = OFFSET
            ids[~np.isfinite(v)] = UNK
            codes[:, j] = ids
            meta["fields"].append({"name": c, "kind": "numeric", "edges": edges.tolist(), "vocab": int(len(edges) + 2 + OFFSET)})
        else:
            if not isinstance(col.dtype, pd.CategoricalDtype):
                col = col.astype("category")
            cc = col.cat.codes.to_numpy()
            counts = np.bincount(cc[cc >= 0], minlength=len(col.cat.categories))
            keep = np.argsort(-counts, kind="stable")[:max_vocab]
            lut = np.full(len(counts) + 1, UNK, dtype=np.int32)  # last slot catches missing (-1)
            lut[keep] = np.arange(len(keep)) + OFFSET
            codes[:, j] = lut[cc]
            meta["fields"].append({"name": c, "kind": "categorical", "vocab": int(len(keep) + OFFSET),
                                   "values": [_vstr(v) for v in col.cat.categories[keep]],
                                   "coverage": float(counts[keep].sum() / max(1, counts.sum()))})
        f = meta["fields"][-1]
        print(f"  field {c:<16} {f['kind']:<11} vocab={f['vocab']}")

    change = np.flatnonzero(kcodes[1:] != kcodes[:-1]) + 1
    offsets = np.concatenate([[0], change, [len(df)]]).astype("int64")
    clients = df[id_col].iloc[offsets[:-1]].astype(str).to_numpy()

    dtype = np.int16 if max(f["vocab"] for f in meta["fields"]) < 32000 else np.int32
    np.save(os.path.join(out, "codes.npy"), codes.astype(dtype))
    np.save(os.path.join(out, "times.npy"), df["_t"].to_numpy())
    for c in numeric_cols:  # raw values are kept for hand-built baselines and for display
        np.save(os.path.join(out, f"raw_{c}.npy"), pd.to_numeric(df[c], errors="coerce").to_numpy().astype("float32"))
    np.save(os.path.join(out, "offsets.npy"), offsets)
    np.save(os.path.join(out, "clients.npy"), clients.astype(str))
    meta.update({"n_events": int(len(df)), "n_clients": int(len(clients))})
    with open(os.path.join(out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"saved {len(df):,} events for {len(clients):,} clients to {out}")


class EventStore:
    """Memory-mapped view over prepared arrays."""

    def __init__(self, d: str):
        self.meta = json.load(open(os.path.join(d, "meta.json")))
        self.codes = np.load(os.path.join(d, "codes.npy"), mmap_mode="r")
        self.times = np.load(os.path.join(d, "times.npy"), mmap_mode="r")
        self.offsets = np.load(os.path.join(d, "offsets.npy"))
        self.clients = np.load(os.path.join(d, "clients.npy"), allow_pickle=True)
        self.client_index = {c: i for i, c in enumerate(self.clients)}
        self.vocab_sizes = [f["vocab"] for f in self.meta["fields"]]
        fp = os.path.join(d, "folds.npy")
        self.folds = np.load(fp) if os.path.exists(fp) else None  # client-level fold ids (-1 = unknown)
        ap_ = os.path.join(d, "raw_amount.npy")
        self.raw_amount = np.load(ap_, mmap_mode="r") if os.path.exists(ap_) else None

    def window(self, ci: int, end: int | None, max_len: int):
        """Events of client ci with row index < end (absolute), last max_len of them."""
        s, e = self.offsets[ci], self.offsets[ci + 1]
        if end is not None:
            e = min(e, end)
        s = max(s, e - max_len)
        return np.asarray(self.codes[s:e]), np.asarray(self.times[s:e])

    def cutoff_row(self, ci: int, t: int) -> int:
        """Absolute row index of the first event of client ci at or after time t."""
        s, e = self.offsets[ci], self.offsets[ci + 1]
        return s + int(np.searchsorted(self.times[s:e], t, side="left"))


class Tokenizer:
    """Turns raw events (a DataFrame with the MBD columns) into token ids, using the saved vocabularies."""

    def __init__(self, meta: dict):
        self.meta = meta
        self.fields = meta["fields"]
        self.lut = {f["name"]: {v: i + OFFSET for i, v in enumerate(f["values"])} for f in self.fields if f["kind"] == "categorical"}

    def encode(self, df: pd.DataFrame):
        """Returns codes [n, F] int64 and times [n] int64 (unix seconds), sorted by time."""
        t = to_seconds(df[self.meta["time_col"]])
        order = np.argsort(t, kind="stable")
        df = df.iloc[order]
        codes = np.full((len(df), len(self.fields)), UNK, dtype=np.int64)
        for j, f in enumerate(self.fields):
            if f["name"] not in df.columns:
                continue
            col = df[f["name"]]
            if f["kind"] == "numeric":
                v = pd.to_numeric(col, errors="coerce").to_numpy().astype("float64")
                ids = np.searchsorted(np.asarray(f["edges"]), v) + OFFSET + 1
                ids[v == 0] = OFFSET
                ids[~np.isfinite(v)] = UNK
                codes[:, j] = ids
            else:
                lut = self.lut[f["name"]]
                codes[:, j] = [lut.get(_vstr(x), UNK) if pd.notna(x) else UNK for x in col]
        return codes, t[order]


def make_folds(prepared: str, split_glob: str):
    """Attach MBD's client-level fold (0-4) to each prepared client. Saves folds.npy."""
    clients = np.load(os.path.join(prepared, "clients.npy"), allow_pickle=True)
    files = [f for f in sorted(glob.glob(split_glob, recursive=True)) if f.endswith(".parquet")]
    parts = []
    for f in files:
        fold = int(os.path.basename(os.path.dirname(f)).split("=")[1])
        parts.append(pd.DataFrame({"client_id": pq.read_table(f).column("client_id").to_pylist(), "fold": fold}))
    sp = pd.concat(parts).drop_duplicates("client_id").set_index("client_id")["fold"]
    folds = pd.Series(clients).map(sp).fillna(-1).astype("int8").to_numpy()
    np.save(os.path.join(prepared, "folds.npy"), folds)
    print("folds:", dict(zip(*np.unique(folds, return_counts=True))))


def time_features(times: np.ndarray):
    """log-scaled delta (PRAGMA: 8*ln(1+t/8)) plus hour, weekday, day-of-month ids."""
    t = times.astype("int64")
    dt = np.diff(t, prepend=t[:1] if len(t) else t).clip(min=0).astype("float32")
    logdt = 8.0 * np.log1p(dt / 8.0) / 100.0  # rescale to roughly [0, 1.5]
    ts = pd.to_datetime(t, unit="s")
    cal = np.stack([ts.hour.to_numpy(), ts.dayofweek.to_numpy(), ts.day.to_numpy() - 1], axis=-1).astype("int64")
    return logdt, cal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trx", default=None, help="glob for transaction parquet files, e.g. 'data/raw/**/trx/**/*.parquet'")
    ap.add_argument("--out", default="data/prepared")
    ap.add_argument("--max-files", type=int, default=None, help="read only the first N files (laptop subset)")
    ap.add_argument("--max-vocab", type=int, default=3000)
    ap.add_argument("--bins", type=int, default=32)
    ap.add_argument("--splits", default=None, help="glob of client_split parquet files; writes folds.npy")
    ap.add_argument("--drop", nargs="*", default=["fold"], help="columns to ignore")
    args = ap.parse_args()
    if args.splits and not args.trx:
        return make_folds(args.out, args.splits)
    df = read_table(args.trx, args.max_files)
    print(f"read {len(df):,} rows, columns: {list(df.columns)}")
    build(df, args.out, args.max_vocab, args.bins, drop_cols=set(args.drop))
    if args.splits:
        make_folds(args.out, args.splits)


if __name__ == "__main__":
    main()
