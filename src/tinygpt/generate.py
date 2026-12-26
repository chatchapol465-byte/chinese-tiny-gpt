"""Step 4: try the model. Type the start of a story and it continues it.

You can type in pinyin, so you don't need a Chinese keyboard. Tones are optional:
    congqian you yi zhi xiaomao        ->  从前有一只小猫
    xiao3ming2 he mama qu gongyuan     ->  小明和妈妈去公园
Chinese characters work too.

Every sentence of the story is shown three ways: characters, pinyin with tone
marks, and a rough word-by-word English line. The English line needs the free
dictionary, downloaded once with ``python -m tinygpt.pinyin``.

Usage:
    python -m tinygpt.generate                               # interactive
    python -m tinygpt.generate --prompt "congqian you yi zhi xiaomao"
    python -m tinygpt.generate --prompt "小明" --samples 3 --temperature 1.0
    python -m tinygpt.generate --chars-only                  # characters only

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
from tinygpt.pinyin import Glossary, PinyinConverter, is_chinese, split_sentences, to_pinyin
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


def show_learner(text: str, glossary: Glossary | None) -> None:
    """Print each sentence as characters, then pinyin, then English."""
    for sentence in split_sentences(text):
        print(f"  {sentence}")
        print(f"  {to_pinyin(sentence)}")
        if glossary:
            print(f"  ({glossary.gloss(sentence)})")
        print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/model.pt"))
    ap.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer.json"))
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--chars-only", action="store_true", help="print only Chinese characters")
    args = ap.parse_args()

    # Windows consoles default to a code page that can't print Chinese.
    for stream in (sys.stdout, sys.stdin):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model = load_model(args.ckpt, device)
    tok = load_tokenizer(args.tokenizer)
    converter = PinyinConverter(model, tok, device)
    glossary = None if args.chars_only else Glossary.load()
    if not args.chars_only and glossary is None:
        print("(For English meanings, run once: python -m tinygpt.pinyin)")

    def run(prompt: str) -> None:
        if not is_chinese(prompt):
            chars = converter.convert(prompt)
            if chars is None:
                print("  Sorry, I couldn't turn that pinyin into characters. Check the spelling and try again.")
                return
            print(f"  You typed: {chars}  ({to_pinyin(chars)})")
            prompt = chars
        for i in range(args.samples):
            text = continue_text(model, tok, prompt, args.max_new_tokens, args.temperature, args.top_k, device)
            if args.samples > 1:
                print(f"\n[{i + 1}]")
            if args.chars_only:
                print(text)
            else:
                print()
                show_learner(text, glossary)

    if args.prompt is not None:
        run(args.prompt)
        return
    print("Type the start of a story in pinyin (like: congqian you yi zhi xiaomao) or in Chinese.")
    print("Press Enter on an empty line to quit.")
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
