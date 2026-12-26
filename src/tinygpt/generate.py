"""Step 4: try the model. Type a few Chinese words and it continues the story.

Usage:
    python -m tinygpt.generate                       # interactive: type, press Enter
    python -m tinygpt.generate --prompt "从前，有一只小猫"   # one-off
    python -m tinygpt.generate --prompt "小明" --samples 3 --temperature 1.0

Settings to play with:
- ``--temperature``: below 1 is safer and more repetitive, above 1 is wilder.
- ``--top-k``: only pick among the k most likely next tokens.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from tinygpt.model import GPT, GPTConfig
from tinygpt.tokenizer import EOS, load_tokenizer


def load_model(ckpt_path: Path, device: str) -> GPT:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def continue_text(model, tok, prompt: str, max_new_tokens: int, temperature: float, top_k: int, device: str) -> str:
    ids = tok.encode(prompt).ids or [tok.token_to_id(EOS)]
    x = torch.tensor([ids], device=device)
    out = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k, eos_id=tok.token_to_id(EOS))
    return tok.decode(out[0].tolist())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/model.pt"))
    ap.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer.json"))
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    # Windows consoles default to a code page that can't print Chinese.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model = load_model(args.ckpt, device)
    tok = load_tokenizer(args.tokenizer)

    def run(prompt: str) -> None:
        for i in range(args.samples):
            text = continue_text(model, tok, prompt, args.max_new_tokens, args.temperature, args.top_k, device)
            print(f"\n[{i + 1}] {text}" if args.samples > 1 else f"\n{text}")

    if args.prompt is not None:
        run(args.prompt)
        return
    print("Type the start of a story in Chinese and press Enter. An empty line quits.")
    while True:
        try:
            prompt = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt:
            break
        run(prompt)


if __name__ == "__main__":
    main()
