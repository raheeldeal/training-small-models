"""Masked-event pretraining. Runs on Apple Silicon (MPS), CUDA, or CPU.

  python -m pragma.train --data data/prepared --size s --steps 60000 --batch 32 --max-len 128

Clients of the held-out fold (--eval-fold, default 4) are excluded from pretraining so the probe
can be scored on customers the model never saw. Checkpoints go to checkpoints/ (last.pt every
--ckpt-every steps, final.pt at the end); loss goes to logs/loss.csv and logs/loss.png.
"""
from __future__ import annotations

import argparse
import math
import os
import queue
import threading
import time

import numpy as np
import torch

from .batching import PretrainSampler
from .data import EventStore
from .model import SIZES, Config, Pragma, apply_masks, count_params, load, mlm_loss, save
from .plotting import plot_loss


def pick_device(name=None):
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Prefetch:
    """Builds batches on a background thread so the GPU is not waiting for numpy."""

    def __init__(self, sampler, batch, n=6):
        self.q = queue.Queue(maxsize=n)
        self.s, self.b = sampler, batch
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            self.q.put(self.s.batch(self.b))

    def get(self):
        return self.q.get()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/prepared")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--size", default="s", choices=list(SIZES))
    ap.add_argument("--max-len", type=int, default=128, help="events per customer window")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--steps", type=int, default=60_000, help="total steps; the LR schedule is built around this")
    ap.add_argument("--hours", type=float, default=6.0, help="safety wall-clock cap")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--plot-every-min", type=float, default=10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-fold", type=int, default=4, help="fold excluded from pretraining (-1 = use everyone)")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--no-save", action="store_true", help="timing runs")
    args = ap.parse_args()

    dev = pick_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.logs, exist_ok=True)
    store = EventStore(args.data)
    allc = np.arange(store.meta["n_clients"])
    if args.eval_fold >= 0 and store.folds is not None:
        allc = allc[store.folds != args.eval_fold]
    perm = np.random.default_rng(0).permutation(allc)
    n_val = max(1, int(len(perm) * args.val_frac))

    ckpt = os.path.join(args.out, "last.pt")
    step, elapsed0, ck = 0, 0.0, {}
    if args.resume and os.path.exists(ckpt):
        model, ck = load(ckpt, dev)
        step, elapsed0 = ck.get("step", 0), ck.get("elapsed", 0.0)
        print(f"resumed at step {step} ({elapsed0/3600:.2f}h already spent)", flush=True)
    else:
        model = Pragma(Config(vocab_sizes=store.vocab_sizes, max_len=args.max_len, **SIZES[args.size])).to(dev)
    max_len = model.cfg.max_len
    train_s = PretrainSampler(store, max_len, perm[n_val:], seed=1 + step)
    val_s = PretrainSampler(store, max_len, perm[:n_val], seed=2)
    val_batches = [val_s.batch(args.batch) for _ in range(8)]  # fixed, so val loss is comparable across steps
    feed = Prefetch(train_s, args.batch)
    print(f"device={dev} params={count_params(model)/1e6:.2f}M fields={len(store.vocab_sizes)} "
          f"pretrain_clients={len(perm)-n_val:,} val_clients={n_val:,} max_len={max_len} batch={args.batch}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.98))
    if "opt" in ck:
        opt.load_state_dict(ck["opt"])

    csv_path = os.path.join(args.logs, "loss.csv")
    if not os.path.exists(csv_path) or not args.resume:
        open(csv_path, "w").write("step,train_loss,val_loss,lr,elapsed_h,steps_per_sec\n")
    log = open(csv_path, "a")

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        prog = min(1.0, (s - args.warmup) / max(1, args.steps - args.warmup))
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog)))

    def snapshot(path, final=False):
        extra = {"step": step, "elapsed": elapsed0 + time.time() - t0, "meta": store.meta,
                 "train_args": vars(args), "eval_fold": args.eval_fold}
        if not final:
            extra["opt"] = opt.state_dict()
        tmp = path + ".tmp"
        save(model, tmp, extra)
        os.replace(tmp, path)

    def evaluate():
        model.eval()
        tot, per = [], []
        with torch.no_grad():
            for b in val_batches:
                codes, logdt, cal, pad = [x.to(dev) for x in b]
                masked, m = apply_masks(codes, pad, gen_seed=0)
                _, hist, tok = model(masked, logdt, cal, pad)
                l, _ = mlm_loss(model, hist, tok, codes, m, smoothing=0.0)
                tot.append(l.item())
        model.train()
        return float(np.mean(tot))

    t0 = time.time()
    last_plot, last_step_t, last_step_n, ema = time.time(), time.time(), step, None
    model.train()
    while step < args.steps and (elapsed0 + time.time() - t0) < args.hours * 3600:
        codes, logdt, cal, pad = [x.to(dev) for x in feed.get()]
        masked, m = apply_masks(codes, pad)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        _, hist, tok = model(masked, logdt, cal, pad)
        loss, _ = mlm_loss(model, hist, tok, codes, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        lv = loss.item()
        if not math.isfinite(lv):
            raise SystemExit(f"loss is {lv} at step {step}; stopping (last good checkpoint is {ckpt})")
        ema = lv if ema is None else 0.98 * ema + 0.02 * lv

        if step % 100 == 0:
            now = time.time()
            sps = (step - last_step_n) / (now - last_step_t)
            last_step_t, last_step_n = now, step
            vloss = evaluate() if step % 500 == 0 else float("nan")
            el = (elapsed0 + now - t0) / 3600
            if step % 500 == 0:
                print(f"step {step:>7}  train {ema:.3f}  val {vloss:.3f}  lr {lr_at(step):.2e}  {sps:.2f} it/s  {el:.2f}h", flush=True)
                log.write(f"{step},{ema:.4f},{vloss:.4f},{lr_at(step):.3e},{el:.3f},{sps:.3f}\n")
                log.flush()
            elif step % 1000 == 0 or step <= 300:
                print(f"step {step:>7}  train {ema:.3f}  {sps:.2f} it/s", flush=True)
        if not args.no_save and step % args.ckpt_every == 0:
            snapshot(ckpt)
        if not args.no_save and time.time() - last_plot > args.plot_every_min * 60:
            last_plot = time.time()
            try:
                plot_loss(csv_path, os.path.join(args.logs, "loss.png"))
            except Exception as e:  # plotting must never kill a run
                print("plot failed:", e)
    if not args.no_save:
        snapshot(ckpt)
        snapshot(os.path.join(args.out, "final.pt"), final=True)
        plot_loss(csv_path, os.path.join(args.logs, "loss.png"))
    print(f"done: {step} steps in {(elapsed0+time.time()-t0)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
