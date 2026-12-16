"""5-fold cross-validated comparison: frozen PRAGMA embeddings vs hand-built aggregates, linear and GBM.

One command (from the project folder, venv active):
  python scripts/cv_eval.py

Stages (each result is cached in results/, so a re-run skips finished work):
  1. index    results/cv_index.parquet   one row per (client, report month) with fold + labels
  2. features results/agg_all.npy        hand-built aggregates, events strictly before the cutoff
  3. embed    results/emb_all.npy        frozen-model embeddings (resumable, MPS), same cutoffs
  4. eval     results/cv_results.json    per fold x label ROC-AUC for 5 methods (+ fold-4 bootstrap)

LEAKAGE NOTE: the foundation model was pretrained (no labels) on folds 0-3. Only fold 4 was held
out of pretraining, so fold 4 is the fully clean number. Folds 0-3 follow the published
"pretrain on all, probe with CV" protocol. Labels are used only for the probe heads.
Flags: --fast (small smoke test), --stage {index,features,embed,eval,all}.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
warnings.filterwarnings("ignore")

from pragma.data import EventStore  # noqa: E402

DAY = 86400
RES = "results"
TARGETS = "data/raw/MBD-mini/targets"
STORE = None
METHODS = ["a_linear_emb", "b_logreg_agg", "c_gbm_emb", "d_gbm_agg", "e_gbm_emb_agg"]
REF = {"baseline_last1000_fold4": 0.793, "baseline_last128_fold4": 0.801, "gate": 0.78,
       "EventGPT_emb": 0.787, "EventGPT_emb_plus_profile": 0.804}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- stage 1
def build_index(store, fast):
    import pyarrow.dataset as pads
    df = pads.dataset(TARGETS, format="parquet", partitioning="hive").to_table().to_pandas()
    tcols = sorted(c for c in df.columns if c.startswith("target_"))
    df["_ci"] = df["client_id"].map(store.client_index)
    n0 = len(df)
    df = df.dropna(subset=["_ci"]).copy()
    df["_ci"] = df["_ci"].astype(int)
    df["fold"] = store.folds[df["_ci"].to_numpy()].astype(int)
    df = df[df["fold"] >= 0]
    # events strictly before midnight after the report date are visible; the label is the NEXT month
    df["cut"] = (pd.to_datetime(df["mon"]).astype("datetime64[s]").astype("int64") + DAY).to_numpy()
    for c in tcols:
        df[c] = (df[c].fillna(0) > 0).astype("int8")
    df = df[["client_id", "_ci", "mon", "fold", "cut"] + tcols].sort_values(["_ci", "cut"]).reset_index(drop=True)
    if fast:
        keep = df["_ci"].isin(df["_ci"].drop_duplicates().sample(4000, random_state=0))
        df = df[keep].reset_index(drop=True)
    df["mon"] = df["mon"].astype(str)
    df.to_parquet(f"{RES}/cv_index.parquet")
    log(f"index: {len(df):,} rows, {df['_ci'].nunique():,} clients ({n0 - len(df):,} label rows dropped: no events/fold); "
        f"rows per fold {df.groupby('fold').size().to_dict()}")
    return df


# ---------------------------------------------------------------- stage 2
def _agg_chunk(args):
    from pragma.probe import aggregates
    ci, cut = args
    d = pd.DataFrame({"_ci": ci, "_t": cut})
    return aggregates(d, STORE, 1000)


def verify_no_leak(store, idx, n=3000):
    """Every event used (window ending at cutoff_row) is before the cutoff, the next event is not."""
    rng = np.random.default_rng(0)
    bad = 0
    for i in rng.choice(len(idx), min(n, len(idx)), replace=False):
        ci, cut = int(idx["_ci"].iat[i]), int(idx["cut"].iat[i])
        end = store.cutoff_row(ci, cut)
        s, e = store.offsets[ci], store.offsets[ci + 1]
        if end > s and store.times[end - 1] >= cut:
            bad += 1
        if end < e and store.times[end] < cut:
            bad += 1
    assert bad == 0, f"{bad} leakage violations"
    log(f"leakage check passed on {min(n, len(idx))} sampled rows (all used events < cutoff, next event >= cutoff)")


def build_features(store, idx):
    global STORE
    STORE = store
    out = f"{RES}/agg_all.npy"
    if os.path.exists(out) and len(np.load(out, mmap_mode="r")) == len(idx):
        log("features cached")
        return
    verify_no_leak(store, idx)
    ci, cut = idx["_ci"].to_numpy(), idx["cut"].to_numpy()
    chunks = [(ci[i:i + 5000], cut[i:i + 5000]) for i in range(0, len(idx), 5000)]
    t0 = time.time()
    with mp.get_context("fork").Pool(8) as p:
        parts = []
        for k, r in enumerate(p.imap(_agg_chunk, chunks)):
            parts.append(r)
            if k % 40 == 0:
                log(f"  aggregates {k+1}/{len(chunks)} chunks ({time.time()-t0:.0f}s)")
    np.save(out, np.concatenate(parts))
    log(f"features saved {out} in {time.time()-t0:.0f}s")


# ---------------------------------------------------------------- stage 3
def build_embeddings(store, idx, ckpt, device, max_chunks=None):
    from pragma.model import load
    from pragma.probe import embed_windows
    from pragma.train import pick_device
    out = f"{RES}/emb_all.npy"
    if os.path.exists(out) and len(np.load(out, mmap_mode="r")) == len(idx):
        log("embeddings cached")
        return
    dev = pick_device(device)
    model, ck = load(ckpt, dev)
    L = model.cfg.max_len
    os.makedirs(f"{RES}/emb_chunks", exist_ok=True)
    CH = 50_000
    ci, cut = idx["_ci"].to_numpy(), idx["cut"].to_numpy()
    paths = []
    done_now = 0
    for k, s in enumerate(range(0, len(idx), CH)):
        p = f"{RES}/emb_chunks/c{k:04d}.npy"
        paths.append(p)
        if os.path.exists(p):
            continue
        if max_chunks is not None and done_now >= max_chunks:
            log("chunk limit reached; exiting so the next run starts with fresh memory")
            sys.exit(3)
        done_now += 1
        t0 = time.time()
        wins = (store.window(int(c), store.cutoff_row(int(c), int(t)), L) for c, t in zip(ci[s:s + CH], cut[s:s + CH]))
        e = embed_windows(model, wins, L, dev, tag=f"chunk{k}")
        np.save(p + ".tmp.npy", e)
        os.replace(p + ".tmp.npy", p)
        log(f"embedded chunk {k+1}/{-(-len(idx)//CH)} ({len(e)/(time.time()-t0):.0f}/s)")
    np.save(out, np.concatenate([np.load(p) for p in paths]))
    log(f"embeddings saved {out}")


# ---------------------------------------------------------------- stage 4
def make_gbm():
    from sklearn.ensemble import HistGradientBoostingClassifier
    # same modest settings for c/d/e; early stopping on a 15% validation slice of the TRAINING rows
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50,
                                          l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                                          n_iter_no_change=25, random_state=0)


def make_lin(X, y, cl):
    """Linear head as in the earlier probe: pick C on a client-level slice of train rows, then refit."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    val = (cl * 2654435761 % 5) == 0
    best, bs = 0.1, -1
    for C in (0.01, 0.1, 1.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=300)).fit(X[~val], y[~val])
        s = roc_auc_score(y[val], m.predict_proba(X[val])[:, 1])
        if s > bs:
            best, bs = C, s
    return make_pipeline(StandardScaler(), LogisticRegression(C=best, max_iter=500)).fit(X, y)


def boot_auc(y, p, cl_codes, w_list):
    from sklearn.metrics import roc_auc_score
    out = []
    for w in w_list:
        sw = w[cl_codes]
        out.append(roc_auc_score(y, p, sample_weight=sw) if sw[y == 1].sum() > 0 else np.nan)
    return out


def run_eval(idx, n_train, n_boot, out):
    from sklearn.metrics import roc_auc_score
    A = np.load(f"{RES}/agg_all.npy", mmap_mode="r")
    E = np.load(f"{RES}/emb_all.npy", mmap_mode="r")
    tcols = [c for c in idx.columns if c.startswith("target_")]
    fold = idx["fold"].to_numpy()
    anyp = idx[tcols].sum(axis=1).to_numpy() > 0
    res = {"folds": {}, "reference": REF, "tcols": tcols,
           "protocol": "train on 4 folds, test on the 5th; no client in both. Embedding model pretrained (no labels) on folds 0-3: "
                       "fold 4 is the only fully clean fold.",
           "n_train_rows_per_fold_cap": n_train}
    f4_pred, f4_y = {}, {}
    for k in range(5):
        t0 = time.time()
        te = np.where(fold == k)[0]
        trall = np.where(fold != k)[0]
        assert not set(idx["_ci"].iloc[te]) & set(idx["_ci"].iloc[trall])
        rng = np.random.default_rng(k)
        pos = trall[anyp[trall]]
        neg = trall[~anyp[trall]]
        neg = rng.choice(neg, min(len(neg), max(0, n_train - len(pos))), replace=False)
        tr = np.sort(np.concatenate([pos, neg]))  # all positives + sampled negatives; same rows for every method
        Etr, Ete = np.asarray(E[tr]), np.asarray(E[te])
        Atr, Ate = np.asarray(A[tr]), np.asarray(A[te])
        Ctr, Cte = np.concatenate([Etr, Atr], 1), np.concatenate([Ete, Ate], 1)
        cl = idx["_ci"].to_numpy()[tr]
        fr = {"n_train_rows": int(len(tr)), "n_eval_rows": int(len(te)), "n_eval_clients": int(idx["_ci"].iloc[te].nunique()),
              "pos_eval": {c: int(idx[c].iloc[te].sum()) for c in tcols},
              "pos_train_total": {c: int(idx[c].iloc[trall].sum()) for c in tcols}, "auc": {}}
        for c in tcols:
            y_tr, y_te = idx[c].to_numpy()[tr], idx[c].to_numpy()[te]
            preds = {}
            preds["a_linear_emb"] = make_lin(Etr, y_tr, cl).predict_proba(Ete)[:, 1]
            preds["b_logreg_agg"] = make_lin(Atr, y_tr, cl).predict_proba(Ate)[:, 1]
            preds["c_gbm_emb"] = make_gbm().fit(Etr, y_tr).predict_proba(Ete)[:, 1]
            preds["d_gbm_agg"] = make_gbm().fit(Atr, y_tr).predict_proba(Ate)[:, 1]
            preds["e_gbm_emb_agg"] = make_gbm().fit(Ctr, y_tr).predict_proba(Cte)[:, 1]
            fr["auc"][c] = {m: float(roc_auc_score(y_te, p)) for m, p in preds.items()}
            log(f"fold {k} {c} pos={int(y_te.sum())}: " + "  ".join(f"{m[:1]}={v:.4f}" for m, v in fr["auc"][c].items()))
            if k == 4:
                f4_pred[c] = preds
                f4_y[c] = y_te
        fr["auc"]["mean"] = {m: float(np.mean([fr["auc"][c][m] for c in tcols])) for m in METHODS}
        res["folds"][str(k)] = fr
        log(f"fold {k} done in {time.time()-t0:.0f}s mean AUC: {fr['auc']['mean']}")
        json.dump(res, open(out, "w"), indent=1)
    # summaries
    summ = {}
    for m in METHODS:
        per_label = {c: [res["folds"][str(k)]["auc"][c][m] for k in range(5)] for c in tcols}
        means = [res["folds"][str(k)]["auc"]["mean"][m] for k in range(5)]
        summ[m] = {"cv_mean": float(np.mean(means)), "cv_std": float(np.std(means, ddof=1)), "fold4_clean": means[4],
                   "folds0_3_mean": float(np.mean(means[:4])),
                   "per_label_cv_mean": {c: float(np.mean(v)) for c, v in per_label.items()},
                   "per_label_cv_std": {c: float(np.std(v, ddof=1)) for c, v in per_label.items()},
                   "per_label_fold4": {c: v[4] for c, v in per_label.items()}}
    res["summary"] = summ
    # client-level bootstrap on fold 4 (mean over labels): CI per method and paired differences
    te = np.where(fold == 4)[0]
    codes = pd.factorize(idx["_ci"].iloc[te])[0]
    rng = np.random.default_rng(0)
    ncl = codes.max() + 1
    W = [np.bincount(rng.integers(0, ncl, ncl), minlength=ncl).astype(float) for _ in range(n_boot)]
    bm = {m: np.nanmean([boot_auc(f4_y[c], f4_pred[c][m], codes, W) for c in tcols], axis=0) for m in METHODS}
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    res["fold4_bootstrap"] = {"n_boot": n_boot, "unit": "clients",
                              "mean_auc_ci95": {m: ci(bm[m]) for m in METHODS},
                              "diff_ci95": {"e_minus_d": ci(bm["e_gbm_emb_agg"] - bm["d_gbm_agg"]),
                                            "e_minus_b": ci(bm["e_gbm_emb_agg"] - bm["b_logreg_agg"]),
                                            "d_minus_c": ci(bm["d_gbm_agg"] - bm["c_gbm_emb"]),
                                            "a_minus_b": ci(bm["a_linear_emb"] - bm["b_logreg_agg"])}}
    json.dump(res, open(out, "w"), indent=1)
    np.savez_compressed(f"{RES}/cv_fold4_preds.npz", **{f"{c}__{m}": f4_pred[c][m].astype("float32") for c in tcols for m in METHODS},
                        **{f"{c}__y": f4_y[c] for c in tcols})
    markdown(res)


def markdown(res):
    tcols, S = res["tcols"], res["summary"]
    names = {"a_linear_emb": "a. Linear probe, embeddings", "b_logreg_agg": "b. Logreg, aggregates",
             "c_gbm_emb": "c. GBM, embeddings", "d_gbm_agg": "d. GBM, aggregates", "e_gbm_emb_agg": "e. GBM, embeddings + aggregates"}
    L = ["| method | " + " | ".join(t.replace("target_", "t") for t in tcols) + " | mean (5-fold, +/- std) | clean fold 4 | fold-4 95% CI |",
         "|---|" + "---|" * (len(tcols) + 3)]
    for m in METHODS:
        s = S[m]
        L.append(f"| {names[m]} | " + " | ".join(f"{s['per_label_cv_mean'][c]:.3f} / {s['per_label_fold4'][c]:.3f}" for c in tcols) +
                 f" | {s['cv_mean']:.4f} +/- {s['cv_std']:.4f} | {s['fold4_clean']:.4f} | "
                 f"{res['fold4_bootstrap']['mean_auc_ci95'][m][0]:.3f}-{res['fold4_bootstrap']['mean_auc_ci95'][m][1]:.3f} |")
    L.append("")
    L.append("Per-label cells are `5-fold mean / fold 4`.")
    L.append("")
    L.append("| fold | clients | rows | " + " | ".join(f"pos {t}" for t in tcols) + " | " + " | ".join(m.split("_")[0] for m in METHODS) + " (mean AUC) |")
    L.append("|---|---|---|" + "---|" * (len(tcols) + len(METHODS)))
    for k in range(5):
        f = res["folds"][str(k)]
        L.append(f"| {k}{' (clean)' if k == 4 else ''} | {f['n_eval_clients']:,} | {f['n_eval_rows']:,} | " +
                 " | ".join(str(f["pos_eval"][c]) for c in tcols) + " | " + " | ".join(f"{f['auc']['mean'][m]:.4f}" for m in METHODS) + " |")
    d = res["fold4_bootstrap"]["diff_ci95"]
    L.append("")
    L.append("Fold-4 client-bootstrap 95% CI of mean-AUC differences: " + "; ".join(f"{k} [{v[0]:+.4f}, {v[1]:+.4f}]" for k, v in d.items()))
    open(f"{RES}/cv_table.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["all", "index", "features", "embed", "eval"])
    ap.add_argument("--ckpt", default="checkpoints/final.pt")
    ap.add_argument("--data", default="data/prepared")
    ap.add_argument("--device", default=None)
    ap.add_argument("--n-train", type=int, default=150_000, help="max training rows per fold (all positives + sampled negatives)")
    ap.add_argument("--max-chunks", type=int, default=None, help="embed at most this many 50k-row chunks per run, then exit 3 (memory hygiene; just re-run)")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--fast", action="store_true", help="smoke test on ~4000 clients; writes results/fast_*")
    a = ap.parse_args()
    global RES
    if a.fast:
        RES = "results/fast"
    os.makedirs(RES, exist_ok=True)
    store = EventStore(a.data)
    if a.stage in ("all", "index") or not os.path.exists(f"{RES}/cv_index.parquet"):
        idx = build_index(store, a.fast)
    else:
        idx = pd.read_parquet(f"{RES}/cv_index.parquet")
    if a.stage in ("all", "features"):
        build_features(store, idx)
    if a.stage in ("all", "embed"):
        build_embeddings(store, idx, a.ckpt, a.device, a.max_chunks)
    if a.stage in ("all", "eval"):
        run_eval(idx, a.n_train, a.n_boot, f"{RES}/cv_results.json")


if __name__ == "__main__":
    main()
