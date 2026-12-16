# USAGE: pragma-mini in plain English

pragma-mini is a small AI model that reads a bank customer's transaction history and turns it into a list of 384 numbers (an "embedding"). It was trained on Sber's public MBD-mini dataset (about 38.8 million transactions from 98,721 customers) without using any labels.

All commands below are typed into the Terminal app.

## 1. Where things are

| What | Where |
|---|---|
| Project folder | `~/Projects/pragma-mini` |
| The trained model ("weights") | `checkpoints/final.pt` (about 16 MB) |
| Format | A PyTorch file (`.pt`): a Python dictionary holding the settings, the weight tables (a "state_dict"), and the vocabulary that maps raw transaction fields to the model's tokens |
| Loss curve picture | `logs/loss.png` (numbers in `logs/loss.csv`) |
| Probe results | `results/probe.json` |
| Run diary with every step and number | `RUNLOG.md` |
| Demo notebook | `demo.ipynb` |
| Prepared data (not in git) | `data/prepared/` |

Training also leaves `checkpoints/last.pt` (about 47 MB). It includes optimizer state so training can resume. You do not need it to use the model.

## 2. Turn on the Python environment

Always do this first, in every new Terminal window:

```
cd ~/Projects/pragma-mini
source .venv/bin/activate
```

Your prompt will start with `(.venv)`.

## 3. Embed a customer

List a few customer ids from the local data:

```
python scripts/embed.py --list-clients 5
```

Embed one customer (pick any id from the list). This saves the 384 numbers to `emb.npy`:

```
python scripts/embed.py --client-id <ID> --out emb.npy
```

Use only what the bank knew up to a date (for example the end of June 2022):

```
python scripts/embed.py --client-id <ID> --before 2022-06-30 --out emb.npy
```

Embed a customer who is not in the local data, from a CSV or JSON file with one row per transaction. Columns: `event_time` plus any of `amount, event_type, event_subtype, currency, src_type11, src_type12, dst_type11, dst_type12, src_type21, src_type22, src_type31, src_type32`:

```
python scripts/embed.py --events my_customer.csv --out emb.npy
```

Read the result back in Python:

```
python -c "import numpy as np; v = np.load('emb.npy'); print(v.shape, v[:5])"
```

The model only looks at the customer's most recent 128 transactions.

## 4. Look inside the weights

```
python scripts/inspect_weights.py
```

This prints the parameter count (3.94 million), every weight table with its shape, data type, average, spread and size, the file size, and a check for broken numbers (NaN). A clean model ends with "OK, weights are clean".

## 5. Run the probe (does the embedding predict anything?)

```
python -m pragma.probe --ckpt checkpoints/final.pt --baseline
```

This takes about 15 to 25 minutes. The embeddings are frozen. A simple linear model is trained on top of them to predict four product purchases in the next month, and scored with ROC-AUC (0.5 is a coin flip, 1.0 is perfect) on customers the model never saw. `--baseline` also scores a simple model built from hand-made summaries (counts, amount totals, category shares) so you can see what pretraining adds. Results are saved to `results/probe.json`.

## 5b. Run the full 5-fold comparison (one command)

```
python scripts/cv_eval.py
```

What it does, in plain English: it splits customers into the 5 official groups ("folds"). For each group it trains on the other four and scores on the held-out one, so every customer is scored exactly once and no customer is ever in both the training and test side. It compares five predictors for each of the four products: (a) simple model on the embeddings, (b) simple model on hand-made summaries (counts, totals), (c) gradient-boosted trees on the embeddings, (d) trees on the summaries, (e) trees on both together. "Trees" means a model that learns if-then rules and handles messy, non-linear patterns better than a straight-line model.

Time and storage: about 1 to 1.5 hours the first time (most of it turning 1.18 million customer-months into embeddings), then a few minutes on re-runs because finished steps are saved in `results/` and skipped. If it is interrupted, run the same command and it resumes. Add `--fast` for a 5-minute smoke test on a small sample (output goes to `results/fast/`).

Outputs: `results/cv_results.json` (all numbers), `results/cv_table.md` (readable table), and the log in `logs/cv_eval.log`. The same table is copied into `RUNLOG.md`.

How to read the results, and one important caveat: the embedding model learned from the transactions of folds 0 to 3 during its (label-free) pretraining. Only fold 4 was kept out, so fold 4 is the only fully clean test of "does this model generalise to new customers". Folds 0 to 3 follow the usual published protocol (pretrain on everyone, then cross-validate the prediction step), which is fair for comparing with papers but slightly flattering to the embeddings. The product labels are never used in pretraining. Also remember the labels are very rare (a few hundred positives per fold, only about 100 for target_2), so differences of about 0.01 AUC are within noise; the table shows the spread across folds and a bootstrap range for fold 4.

## 6. See the loss curves

Open `logs/loss.png` (double-click it in Finder, or run `open logs/loss.png`). The curve is the model's error when guessing hidden parts of transactions. Lower is better.

To redraw it from the numbers:

```
python -m pragma.plotting
```

## 7. Open the notebook

```
jupyter notebook demo.ipynb
```

A browser tab opens. Use "Run all" from the Cell menu. The notebook loads the model, embeds customers, shows a similarity table, a 2D map coloured by who bought a product, a quick probe, and the loss curve. The saved version already contains the output, so you can read it without running anything.

## 8. Load the model in Python

```
from scripts.embed import load_model, embed_client
from pragma.data import EventStore

model, tokenizer = load_model("checkpoints/final.pt")
store = EventStore("data/prepared")
vec = embed_client(model, store, "<ID>", before="2022-06-30")   # 384 numbers
```

## What an embedding is, and how you would use it

An embedding is a customer's "fingerprint": a fixed-length list of numbers that summarises how they use their money (what they spend on, how often, how much, how their habits change over time). Two customers with similar habits get similar numbers. "Similar" is measured with cosine similarity: 1.0 means pointing the same way, 0 means unrelated.

How you would use it:

1. **Prediction.** Feed the numbers into a simple model to predict something you have labels for (will this customer take out a loan, churn, respond to an offer). This is the probe. One embedding can serve many predictions without retraining the big model.
2. **Lookalike audiences.** Take your best customers, find the customers whose embeddings are closest, and target them.
3. **Segmentation.** Cluster the embeddings to find groups of customers with similar behaviour, without defining the groups by hand.
4. **Anomaly spotting.** A customer whose embedding jumps after a date has changed behaviour.

Cautions:

- The numbers have no individual meaning. Only distances and what a model learns from them matter.
- An embedding is only as good as the data it saw. This model was trained on one bank's public sample, so do not expect it to transfer to another market without retraining.
- Check any embedding-based model against a simple hand-built baseline. Section 5 does that for you.
