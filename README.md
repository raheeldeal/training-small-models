# pragma-mini

A laptop-sized copy of Revolut's PRAGMA (arXiv 2604.08649), trained from scratch on Sber's public Multimodal Banking Dataset (MBD, CC-BY-4.0).

- **Tokenizer:** every transaction becomes one token per field. Categories get a vocabulary id, amounts get a percentile bucket, and time is log(seconds since last event) plus hour, weekday and day of month.
- **Model:** an event encoder turns each transaction's tokens into one vector. A history encoder reads the sequence of events and outputs a customer vector ([USR]).
- **Objective:** PRAGMA's three masks. 15% of tokens, 10% of whole events and 10% of whole fields are hidden, and the model predicts them back.
- **Eval:** the MBD campaigning task. Predict next-month purchase of 4 products using only earlier events, scored as mean ROC-AUC over 5 folds.

## Numbers to beat

| Model | Data | Mean ROC-AUC |
|---|---|---|
| CoLES (Sber), frozen embedding | full MBD | 0.773 |
| EventGPT, frozen embedding | MBD-mini | 0.787 |
| EventGPT + profile features | MBD-mini | 0.804 |
| CatBoost on hand-built features | MBD-mini | 0.808 |
| Supervised RNN (best published) | full MBD | 0.819 (0.824 with geo+dialog fusion) |

## Run it on a Mac

```bash
git clone https://github.com/raheeldeal/training-small-models.git
cd training-small-models
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 0. Optional sanity check, about 2 minutes, no download needed
python scripts/make_synthetic.py data/synthetic 1500
python -m pragma.data --trx 'data/synthetic/trx/*.parquet' --out data/prep_syn
python -m pragma.train --data data/prep_syn --out runs/syn --size xs --hours 0.05 --max-len 64

# 1. Download MBD-mini (transactions + targets only)
python scripts/download.py
python scripts/inspect_data.py data/raw/MBD-mini      # check column names and folder layout

# 2. Tokenize (adjust the glob to the trx folder that inspect_data printed)
python -m pragma.data --trx 'data/raw/MBD-mini/**/trx/**/*.parquet' --out data/prepared

# 3. Baseline first, so you know what "good" looks like on your machine
python -m pragma.probe --data data/prepared --targets 'data/raw/MBD-mini/**/targets/**/*.parquet' --baseline

# 4. Pretrain overnight (keep the lid open; `caffeinate -i` stops sleep)
caffeinate -i python -m pragma.train --data data/prepared --out runs/s --size s --hours 8 --batch 32

# 5. Probe the frozen customer vector
python -m pragma.probe --data data/prepared --targets 'data/raw/MBD-mini/**/targets/**/*.parquet' --ckpt runs/s/last.pt
```

To continue a run, add `--resume`. Each run writes its loss curve to `runs/<name>/log.tsv`.

## Budgets

| Budget | Where | Data | Model | Expected ceiling |
|---|---|---|---|---|
| $0 | MacBook (MPS), overnight runs | MBD-mini (~100k clients, ~39M txns) | `s`, ~3-8M params | ~0.78-0.80, matching EventGPT |
| $0 | Kaggle free GPU, 30h/week | full MBD transactions | `s` or `m` | ~0.80-0.81 |
| ~$10-30 | Rented RTX 4090 (Vast/RunPod, ~$0.30-0.70/h), 20-40h | full MBD transactions | `m` | ~0.81-0.82 frozen, more with fine-tuning |

## Known gaps

- MBD's exact column names aren't published. The loader detects the id column, the time column, and which fields are numeric or categorical. Check them with `inspect_data.py`.
- Full MBD (950M rows) won't fit in laptop RAM in one go. Use `--max-files N` to tokenize a subset.
- The probe currently trains only a linear head on the frozen embedding. LoRA or full fine-tuning would come next.

## What we built and what we learned

### What we built

- **Data:** MBD-mini, the public slice of Sber's banking dataset: 38.8M card transactions from 98,721 customers, with 4 yes/no labels per customer per month (did they buy product 1, 2, 3, 4 next month).
- **Model:** a 3.9M-parameter transformer that reads a customer's transactions like words in a sentence. It learns by hiding parts of transactions and guessing them back. Its output is one vector per customer.
- **Training:** 40,000 steps in 4.9 hours on a MacBook M3 Pro (18 GB RAM), no paid GPU. Weights are in `checkpoints/final.pt` (15.9 MB, included in this repo).
- **Evaluation:** `scripts/cv_eval.py` scores five setups on all 5 official MBD splits with one command. No customer is in both training and test.
- **Tools:** `scripts/embed.py` turns one customer into a vector, `scripts/inspect_weights.py` checks the weights, `demo.ipynb` walks through it. See `USAGE.md`.

### How to read the score

ROC-AUC measures how well a model ranks the customers who will buy above those who won't. 0.5 is a coin flip, 1.0 is a perfect ranking.

### Results

Mean ROC-AUC over the 4 labels. The first number is the average over 5 splits. The second is split 4, the only one the model never saw during training.

| Setup | 5 splits | Clean split 4 |
|---|---|---|
| Model vectors + simple classifier | 0.784 | 0.771 |
| Spending totals + simple classifier | 0.805 | 0.790 |
| Model vectors + tree model | 0.746 | 0.734 |
| Spending totals + tree model | **0.853** | **0.849** |
| Model vectors and spending totals + tree model | 0.848 | 0.846 |

References: EventGPT 0.804, our go/no-go gate 0.78.

### What we learned

1. **Check the simple baseline first.** Per-customer spending totals and category counts, fed to a tree model, beat everything else. That is the bar any model has to clear.
2. **At this size, pretraining added nothing.** The model's vectors scored below the simple totals on every label, and adding them to the totals made results slightly worse, within noise.
3. **The classifier mattered more than the model.** Swapping a simple classifier for a tree model on the same totals added about 0.05. No change to the neural model came close.
4. **The pipeline works.** Data in, model trained, results out, all on a laptop for $0. The model can be retrained and re-scored with a handful of commands.

### Caveats

- **Rare labels.** Only 0.05% to 0.5% of customer-months are positive. target_2 has about 100 to 130 positives per split, so differences under about 0.01 are noise.
- **Splits 0 to 3 are not fully clean.** The model read those customers' transactions (never their labels) during training. Published work does the same, but split 4 is the honest number.
- **Untuned trees.** LightGBM would not install, so we used scikit-learn's HistGradientBoostingClassifier with default-ish settings for all tree setups.
- **One small model.** One size, one 128-event window, one training run. A larger model trained longer could do better.
- **Compare to published numbers with care.** Our 0.853 is well above the 0.808 published for CatBoost on hand-built features. That gap is large enough that our scoring setup (per customer-month, our feature window) may differ from the published one. Check this before claiming a result.

### What to try next

1. Confirm the evaluation matches the published MBD protocol, so the 0.853 can be trusted.
2. Pick a task where the order of events matters more than totals, such as fraud or churn timing, and test whether a sequence model beats the totals there.
3. Only then spend on a larger model on a rented GPU (about $20), with 0.853 as the bar to beat on this task.
