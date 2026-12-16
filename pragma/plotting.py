"""Render the loss curve from logs/loss.csv to a PNG."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_loss(csv="logs/loss.csv", png="logs/loss.png"):
    df = pd.read_csv(csv)
    if df.empty:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(df["step"], df["train_loss"], label="train (smoothed, label smoothing 0.1)")
    ax[0].plot(df["step"], df["val_loss"], label="held-out clients (no smoothing)")
    ax[0].set_xlabel("step")
    ax[0].set_ylabel("masked-token cross-entropy")
    ax[0].set_title("Pretraining loss")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    ax[1].plot(df["step"], df["val_loss"], color="C1")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("step")
    ax[1].set_title("Held-out loss (log scale)")
    ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    plot_loss(*(sys.argv[1:3]))
