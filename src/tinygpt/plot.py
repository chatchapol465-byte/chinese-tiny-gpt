"""Step 5: draw the training chart from checkpoints/log.csv.

Usage:
    python -m tinygpt.plot --log checkpoints/log.csv --out docs/loss.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, default=Path("checkpoints/log.csv"))
    ap.add_argument("--out", type=Path, default=Path("docs/loss.png"))
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with args.log.open() as f:
        rows = list(csv.DictReader(f))
    steps = [int(r["step"]) for r in rows]
    train = [float(r["train_loss"]) for r in rows]
    val = [float(r["val_loss"]) for r in rows]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(steps, train, label="train loss", color="#2a6fdb", linewidth=2)
    ax.plot(steps, val, label="validation loss", color="#e8743b", linewidth=2, linestyle="--")
    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy loss (lower is better)")
    ax.set_title("Tiny Chinese GPT: loss during training")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.annotate(f"{val[-1]:.2f}", (steps[-1], val[-1]), textcoords="offset points", xytext=(-10, 10), ha="right")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
