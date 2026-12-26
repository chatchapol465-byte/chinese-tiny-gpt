"""Step 3: train the tiny GPT on the encoded stories.

Usage:
    python -m tinygpt.train                      # the full run on your GPU
    python -m tinygpt.train --max-iters 50 --eval-interval 25 --n-layer 2 --n-embd 64 --n-head 2
                                                 # a quick smoke test

What one training step does:
1. Pick ``batch_size`` random windows of ``block_size + 1`` tokens from train.bin.
   The input is the first ``block_size`` tokens; the target is the same window
   shifted one to the left, so every position learns to predict the next token.
2. Run the model, measure the loss (cross-entropy), and backpropagate.
3. AdamW nudges every weight a little to make that loss smaller.

The learning rate warms up, then follows a cosine curve down. Every
``eval_interval`` steps we measure the loss on val.bin (text the model never
trains on), write it to ``log.csv``, print a sample, and save a checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from tinygpt.model import GPT, GPTConfig


def get_batch(data: np.ndarray, batch_size: int, block_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    ix = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    x = torch.from_numpy(np.stack([data[i : i + block_size].astype(np.int64) for i in ix]))
    y = torch.from_numpy(np.stack([data[i + 1 : i + 1 + block_size].astype(np.int64) for i in ix]))
    if device == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def lr_at(step: int, max_lr: float, min_lr: float, warmup: int, max_iters: int) -> float:
    """Linear warmup, then cosine decay from max_lr down to min_lr."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= max_iters:
        return min_lr
    progress = (step - warmup) / max(1, max_iters - warmup)
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss(model: GPT, splits: dict[str, np.ndarray], iters: int, batch_size: int, device: str, ctx) -> dict[str, float]:
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y = get_batch(data, batch_size, model.cfg.block_size, device)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("checkpoints"))
    ap.add_argument("--device", default="auto", help="auto, cuda or cpu")
    ap.add_argument("--max-iters", type=int, default=6000)
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--eval-iters", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-embd", type=int, default=384)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("GPU:", torch.cuda.get_device_name(0))
    # Mixed precision: do most maths in 16-bit on the GPU, which is about 2x faster.
    # bfloat16 on recent GPUs; float16 with a gradient scaler on older ones (Colab's T4).
    use_fp16 = device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False)
    amp_dtype = torch.float16 if use_fp16 else torch.bfloat16
    ctx = torch.autocast("cuda", dtype=amp_dtype) if device == "cuda" else torch.autocast("cpu", enabled=False)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    from tinygpt.tokenizer import load_tokenizer

    tok = load_tokenizer(args.data / "tokenizer.json")
    splits = {name: np.memmap(args.data / f"{name}.bin", dtype=np.uint16, mode="r") for name in ("train", "val")}
    print(f"train tokens: {len(splits['train']):,}  val tokens: {len(splits['val']):,}")

    cfg = GPTConfig(
        vocab_size=tok.get_vocab_size(),
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(cfg).to(device)
    print(f"model: {model.num_params() / 1e6:.2f}M parameters")

    # Weight decay on the big matrices only, not on biases or LayerNorm weights.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=device == "cuda",
    )

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "log.csv"
    with log_path.open("w", newline="") as f:
        csv.writer(f).writerow(["step", "train_loss", "val_loss", "lr", "tokens_seen", "elapsed_s"])

    eos_id = tok.token_to_id("<|endoftext|>")
    prompt = torch.tensor([tok.encode("从前，有一个小女孩").ids], device=device)
    tokens_per_step = args.batch_size * args.block_size
    best_val = float("inf")
    t0 = time.time()

    for step in range(args.max_iters + 1):
        lr = lr_at(step, args.lr, args.min_lr, args.warmup, args.max_iters)
        for g in opt.param_groups:
            g["lr"] = lr

        if step % args.eval_interval == 0 or step == args.max_iters:
            losses = estimate_loss(model, splits, args.eval_iters, args.batch_size, device, ctx)
            elapsed = time.time() - t0
            print(f"step {step:5d} | train {losses['train']:.3f} | val {losses['val']:.3f} | lr {lr:.2e} | {elapsed / 60:.1f} min")
            with log_path.open("a", newline="") as f:
                csv.writer(f).writerow(
                    [step, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{lr:.6f}", step * tokens_per_step, f"{elapsed:.1f}"]
                )
            model.eval()
            with ctx:
                sample = model.generate(prompt, 60, temperature=0.8, top_k=50, eos_id=eos_id)
            model.train()
            print("  sample:", tok.decode(sample[0].tolist()).replace("\n", " "))
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(
                    {"model": model.state_dict(), "config": asdict(cfg), "step": step, "val_loss": best_val},
                    args.out / "model.pt",
                )

        if step == args.max_iters:
            break

        x, y = get_batch(splits["train"], args.batch_size, args.block_size, device)
        with ctx:
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # stop rare huge updates
        scaler.step(opt)
        scaler.update()

    summary = {
        "best_val_loss": best_val,
        "params_millions": round(model.num_params() / 1e6, 2),
        "steps": args.max_iters,
        "tokens_seen": args.max_iters * tokens_per_step,
        "minutes": round((time.time() - t0) / 60, 1),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "config": asdict(cfg),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("done:", json.dumps(summary))


if __name__ == "__main__":
    main()
