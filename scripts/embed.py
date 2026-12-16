"""Embed one customer's transaction history with the pretrained model.

CLI examples (run from the pragma-mini folder, venv active):
  python scripts/embed.py --client-id <id from local data> --out emb.npy
  python scripts/embed.py --client-id <id> --before 2022-06-30       # only use events up to that date
  python scripts/embed.py --events my_customer.csv --out emb.npy      # CSV or JSON with the MBD columns
  python scripts/embed.py --list-clients 5                            # print a few client ids

An events file needs: event_time plus any of amount, event_type, event_subtype, currency,
src_type11, src_type12, dst_type11, dst_type12, src_type21, src_type22, src_type31, src_type32
(one row per transaction; missing columns are treated as unknown).

From Python:
  from scripts.embed import load_model, embed_client, embed_events
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pragma.batching import collate  # noqa: E402
from pragma.data import EventStore, Tokenizer  # noqa: E402
from pragma.model import load  # noqa: E402


def load_model(path=os.path.join(ROOT, "checkpoints", "final.pt"), device=None):
    """Returns (model, tokenizer). The tokenizer vocabulary is stored inside the checkpoint."""
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model, ck = load(path, device)
    model.eval()
    return model, Tokenizer(ck["meta"])


@torch.no_grad()
def embed_arrays(model, codes: np.ndarray, times: np.ndarray) -> np.ndarray:
    """codes [n, F] token ids, times [n] unix seconds (sorted). Uses the last max_len events. Returns [2*d]."""
    L = model.cfg.max_len
    dev = next(model.parameters()).device
    c, t = codes[-L:], times[-L:]
    c_, ld, cal, pad = [x.to(dev) for x in collate([(c, t)], L)]
    if pad.all():
        pad[:, 0] = False
    return model.embed(c_, ld, cal, pad)[0].float().cpu().numpy()


def embed_events(model, tok: Tokenizer, events: pd.DataFrame, before: str | None = None) -> np.ndarray:
    """events: DataFrame of one customer's raw transactions (see module docstring)."""
    if before is not None:
        cut = pd.Timestamp(before) + pd.Timedelta(days=1)
        events = events[pd.to_datetime(events[tok.meta["time_col"]]) < cut]
    codes, times = tok.encode(events)
    return embed_arrays(model, codes, times)


def embed_client(model, store: EventStore, client_id: str, before: str | None = None) -> np.ndarray:
    ci = store.client_index[client_id]
    end = None
    if before is not None:
        end = store.cutoff_row(ci, int((pd.Timestamp(before) + pd.Timedelta(days=1)).timestamp()))
    codes, times = store.window(ci, end, model.cfg.max_len)
    return embed_arrays(model, codes.astype("int64"), times)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "final.pt"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "prepared"))
    ap.add_argument("--client-id")
    ap.add_argument("--events", help="CSV or JSON file with one customer's transactions")
    ap.add_argument("--before", help="only use events up to this date (YYYY-MM-DD)")
    ap.add_argument("--out", default="embedding.npy")
    ap.add_argument("--list-clients", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.list_clients:
        store = EventStore(args.data)
        for c in store.clients[: args.list_clients]:
            print(c)
        return
    model, tok = load_model(args.ckpt, args.device)
    if args.client_id:
        emb = embed_client(model, EventStore(args.data), args.client_id, args.before)
    elif args.events:
        ev = pd.read_json(args.events) if args.events.endswith(".json") else pd.read_csv(args.events)
        emb = embed_events(model, tok, ev, args.before)
    else:
        raise SystemExit("give --client-id or --events (or --list-clients N)")
    np.save(args.out, emb)
    print(f"embedding: {emb.shape[0]} numbers (first {emb.shape[0]//2} = [USR] summary, last {emb.shape[0]//2} = average of event vectors)")
    print("first 8 values:", np.round(emb[:8], 4))
    print("saved to", args.out)


if __name__ == "__main__":
    main()
