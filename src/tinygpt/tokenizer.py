"""Step 2: the tokenizer, which turns Chinese text into numbers and back.

Usage:
    python -m tinygpt.tokenizer --data data --vocab-size 4096

A model can't read characters, only numbers. A tokenizer splits text into
pieces ("tokens") and gives each piece an id.

We use byte-level BPE (byte-pair encoding), the same idea GPT-2 uses:
- Start from the 256 possible bytes. Any text, in any language, is a list of
  bytes, so nothing is ever "unknown". A Chinese character is 3 bytes in UTF-8.
- Count which pair of neighbouring pieces appears most often, merge it into a
  new piece, and repeat until the vocabulary reaches ``vocab_size``.
Common characters (的, 是, 小) and words (妈妈, 一天) end up as single tokens.

Chinese has no spaces between words, so we don't pre-split on spaces. We do
cut the text after punctuation (，。！？ and so on), so a merge never spans two
sentences. That also keeps training fast: BPE has to recount pairs inside each
piece, and whole stories as single pieces would need tens of GB of memory.

This script trains the tokenizer on a sample of ``train.txt`` (the first
``--sample`` stories are plenty to learn common pieces), saves it to
``tokenizer.json``, then encodes train and val into ``train.bin`` / ``val.bin``:
flat arrays of token ids that the training script reads very quickly.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

EOS = "<|endoftext|>"  # marks the end of one story and the start of the next
# Cut after these (Chinese and English) punctuation marks; the mark stays with its sentence.
PUNCT = Regex(r"[，。！？、：；…“”‘’（）《》,.!?:;\"()\s]")


def train_tokenizer(lines: Iterable[str], vocab_size: int = 4096) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(PUNCT, behavior="merged_with_previous"),
            # Byte-level, with no further splitting and no extra space added in front.
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(lines, trainer=trainer)
    return tok


def load_tokenizer(path: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def _batches(path: Path, size: int = 10_000) -> Iterator[list[str]]:
    batch: list[str] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                batch.append(line)
                if len(batch) == size:
                    yield batch
                    batch = []
    if batch:
        yield batch


def encode_file(tok: Tokenizer, src: Path, dst: Path) -> int:
    """Encode every story in ``src``, followed by EOS, into a uint16 array at ``dst``."""
    eos_id = tok.token_to_id(EOS)
    assert tok.get_vocab_size() < 2**16, "uint16 storage needs a vocabulary under 65,536"
    chunks: list[np.ndarray] = []
    for batch in _batches(src):
        for enc in tok.encode_batch(batch):
            chunks.append(np.array(enc.ids + [eos_id], dtype=np.uint16))
    arr = np.concatenate(chunks)
    arr.tofile(dst)
    return int(arr.size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--sample", type=int, default=100_000, help="stories to learn the tokenizer from")
    args = ap.parse_args()

    train_txt = args.data / "train.txt"
    lines = (line for b in _batches(train_txt) for line in b)
    tok = train_tokenizer(islice(lines, args.sample), args.vocab_size)
    tok.save(str(args.data / "tokenizer.json"))
    print(f"tokenizer saved, vocabulary size {tok.get_vocab_size()}")

    sample = "从前，有一个小女孩叫莉莉。她喜欢在公园里玩。"
    pieces = tok.encode(sample).tokens
    print(f"example: {sample}")
    print(f"  -> {len(pieces)} tokens: {[tok.decode([tok.token_to_id(p)]) for p in pieces]}")

    for name in ("train", "val"):
        n = encode_file(tok, args.data / f"{name}.txt", args.data / f"{name}.bin")
        print(f"{name}.bin: {n:,} tokens")


if __name__ == "__main__":
    main()
