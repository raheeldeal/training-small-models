"""Frozen-embedding probe on the MBD campaigning task.

For each (client, report month) we use only events up to the end of the report date and predict
target_1..4 (purchase of 4 products in the following month). The encoder is frozen; only a linear
(logistic) head is trained. Clients of --eval-fold are never used for head training (and were
excluded from pretraining), so the score is on unseen customers. A hand-built-aggregates baseline
is scored on exactly the same split.

  python -m pragma.probe --ckpt checkpoints/final.pt --baseline
Reference (mean ROC-AUC): EventGPT embedding-only 0.787 (MBD-mini), + profile 0.804; go/no-go gate 0.78.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as pads
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .batching import collate
from .data import EventStore
from .model import load
from .train import pick_device

DAY = 86400


def load_rows(targets_dir: str, store: EventStore, eval_fold: int, n_train: int, n_eval: int | None, seed=0):
    """(client, month) rows with labels. Returns train_df, eval_df, target column names."""
    df = pads.dataset(targets_dir, format="parquet", partitioning="hive").to_table().to_pandas()
    tcols = sorted(c for c in df.columns if c.startswith("target_"))
    df["_ci"] = df["client_id"].map(store.client_index)
    df = df.dropna(subset=["_ci"]).copy()
    df["_ci"] = df["_ci"].astype(int)
    df["_fold"] = store.folds[df["_ci"].to_numpy()]
    # events up to the END of the report date are visible (the target is the month after it)
    df["_t"] = (pd.to_datetime(df["mon"]).astype("datetime64[s]").astype("int64") + DAY).to_numpy()
    for c in tcols:
        df[c] = (df[c].fillna(0) > 0).astype(int)
    rng = np.random.default_rng(seed)
    ev = df[df["_fold"] == eval_fold]
    if n_eval and len(ev) > n_eval:
        ev = ev.sample(n_eval, random_state=seed)
    tr = df[(df["_fold"] != eval_fold) & (df["_fold"] >= 0)]
    pos = tr[tr[tcols].sum(axis=1) > 0]  # keep every positive row, sample the negatives
    neg = tr[tr[tcols].sum(axis=1) == 0]
    neg = neg.sample(min(len(neg), max(0, n_train - len(pos))), random_state=seed)
    tr = pd.concat([pos, neg]).sample(frac=1.0, random_state=seed)
    return tr.reset_index(drop=True), ev.reset_index(drop=True), tcols


def windows_for(df, store, max_len):
    for ci, t in zip(df["_ci"].to_numpy(), df["_t"].to_numpy()):
        end = store.cutoff_row(ci, int(t))
        yield store.window(ci, end, max_len)


def embed_windows(model, wins, max_len, dev, bs=256, tag=""):
    """wins: iterable of (codes, times). Returns [n, 2d] float32."""
    out, buf, n = [], [], 0
    model.eval()
    t0 = time.time()
    for w in wins:
        buf.append(w)
        if len(buf) == bs:
            out.append(_embed(model, buf, max_len, dev))
            n += bs
            buf = []
            if len(out) % 100 == 0:
                print(f"  {tag} embedded {n:,}  ({n/(time.time()-t0):.0f}/s)", flush=True)
    if buf:
        out.append(_embed(model, buf, max_len, dev))
    return np.concatenate(out)


def _embed(model, wins, max_len, dev):
    codes, logdt, cal, pad = [x.to(dev) for x in collate(wins, max_len)]
    empty = pad.all(1)
    pad = pad.clone()
    pad[empty, 0] = False  # all-padding rows would break attention; they get a near-zero-history embedding
    return model.embed(codes, logdt, cal, pad).float().cpu().numpy()


def aggregates(df, store, max_events=1000, hist_fields=("event_type", "event_subtype", "currency", "src_type11", "src_type22", "src_type32", "dst_type11", "amount")):
    """Hand-built baseline features from the last <=1000 events before the cutoff:
    counts, recency, 7/30/90-day activity, sum/mean/std of raw amount, and category histograms."""
    names = [f["name"] for f in store.meta["fields"]]
    cols = [names.index(h) for h in hist_fields]
    sizes = [store.vocab_sizes[j] for j in cols]
    ja = names.index("amount")
    rows = []
    for ci, cut in zip(df["_ci"].to_numpy(), df["_t"].to_numpy()):
        end = store.cutoff_row(ci, int(cut))
        s = max(store.offsets[ci], end - max_events)
        c = np.asarray(store.codes[s:end])
        t = np.asarray(store.times[s:end])
        a = np.asarray(store.raw_amount[s:end]).astype("float64") if store.raw_amount is not None else np.zeros(len(c))
        n = len(c)
        if n == 0:
            f = [0, 0, 999, 0, 0, 0, 0, 0, 0, 0, 0] + [0] * sum(sizes)
        else:
            a = np.nan_to_num(a)
            f = [n, np.log1p(n), (cut - t[-1]) / DAY, (cut - t[0]) / DAY,
                 np.sum(t > cut - 7 * DAY), np.sum(t > cut - 30 * DAY), np.sum(t > cut - 90 * DAY),
                 np.sign(a.sum()) * np.log1p(abs(a.sum())), a.mean(), a.std(), np.log1p(np.abs(a)).mean()]
            for j, sz in zip(cols, sizes):
                f += list(np.bincount(c[:, j], minlength=sz)[:sz] / n)
        rows.append(f)
    return np.asarray(rows, dtype=np.float32)


def fit_eval(Xtr, tr, Xev, ev, tcols, C=1.0, n_boot=100, seed=0):
    """Train one logistic head per label on train rows; ROC-AUC (+ bootstrap 95% CI) on held-out clients."""
    res = {}
    rng = np.random.default_rng(seed)
    # pick the regularisation strength on a client-level slice of the TRAIN rows only (never on eval rows)
    Cs = C if isinstance(C, (list, tuple)) else [C]
    cl = tr["_ci"].to_numpy()
    in_val = (cl * 2654435761 % 5) == 0
    for c in tcols:
        best = Cs[0]
        if len(Cs) > 1:
            y_all = tr[c].to_numpy()
            scores = []
            for cand in Cs:
                m_ = make_pipeline(StandardScaler(), LogisticRegression(C=cand, max_iter=300)).fit(Xtr[~in_val], y_all[~in_val])
                scores.append(roc_auc_score(y_all[in_val], m_.predict_proba(Xtr[in_val])[:, 1]))
            best = Cs[int(np.argmax(scores))]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=best, max_iter=500))
        clf.fit(Xtr, tr[c].to_numpy())
        p = clf.predict_proba(Xev)[:, 1]
        y = ev[c].to_numpy()
        auc = roc_auc_score(y, p)
        boots = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() != y[i].max():
                boots.append(roc_auc_score(y[i], p[i]))
        res[c] = {"auc": float(auc), "C": best, "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                  "n_pos_eval": int(y.sum()), "n_pos_train": int(tr[c].sum())}
        print(f"    {c}: AUC {auc:.4f}  CI {res[c]['ci95'][0]:.3f}-{res[c]['ci95'][1]:.3f}  (eval positives {int(y.sum())})", flush=True)
    res["mean_auc"] = float(np.mean([res[c]["auc"] for c in tcols]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/prepared")
    ap.add_argument("--targets", default="data/raw/MBD-mini/targets")
    ap.add_argument("--ckpt", default="checkpoints/final.pt")
    ap.add_argument("--baseline", action="store_true", help="also score the hand-built aggregates baseline")
    ap.add_argument("--baseline-events", type=int, default=1000, help="history length the baseline may use (model sees max_len)")
    ap.add_argument("--no-model", action="store_true")
    ap.add_argument("--eval-fold", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=150_000)
    ap.add_argument("--n-eval", type=int, default=None, help="cap on eval rows (default: all)")
    ap.add_argument("--max-len", type=int, default=None, help="default: the model's max_len")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results/probe.json")
    args = ap.parse_args()

    store = EventStore(args.data)
    tr, ev, tcols = load_rows(args.targets, store, args.eval_fold, args.n_train, args.n_eval)
    info = {"eval_fold": args.eval_fold, "n_train_rows": len(tr), "n_eval_rows": len(ev),
            "n_train_clients": int(tr["_ci"].nunique()), "n_eval_clients": int(ev["_ci"].nunique()),
            "base_rate_eval": {c: float(ev[c].mean()) for c in tcols},
            "overlap_clients": int(len(set(tr["_ci"]) & set(ev["_ci"])))}
    print(info, flush=True)
    assert info["overlap_clients"] == 0
    results = {"split": info, "reference": {"EventGPT_embedding": 0.787, "EventGPT_plus_profile": 0.804, "gate": 0.78}}
    if args.baseline:
        print("baseline: building aggregate features", flush=True)
        t0 = time.time()
        Xtr, Xev = aggregates(tr, store, args.baseline_events), aggregates(ev, store, args.baseline_events)
        print(f"  features {Xtr.shape} in {time.time()-t0:.0f}s", flush=True)
        results["baseline_logreg_aggregates"] = fit_eval(Xtr, tr, Xev, ev, tcols, C=[0.01, 0.1, 1.0])
        print(f"BASELINE aggregates+logreg mean AUC {results['baseline_logreg_aggregates']['mean_auc']:.4f}", flush=True)
    if not args.no_model:
        dev = pick_device(args.device)
        model, ck = load(args.ckpt, dev)
        L = min(args.max_len or model.cfg.max_len, model.cfg.max_len)
        results["model"] = {"ckpt": args.ckpt, "step": ck.get("step"), "max_len": L,
                            "params": sum(p.numel() for p in model.parameters())}
        Etr = embed_windows(model, windows_for(tr, store, L), L, dev, tag="train")
        Eev = embed_windows(model, windows_for(ev, store, L), L, dev, tag="eval")
        np.save("results/emb_eval.npy", Eev[:5000])
        results["pragma_frozen_linear"] = fit_eval(Etr, tr, Eev, ev, tcols, C=[0.01, 0.1, 1.0])
        print(f"PRAGMA frozen embedding + linear: mean AUC {results['pragma_frozen_linear']['mean_auc']:.4f}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
