"""Step 1 of the pipeline: load the Chinese stories and clean them.

Usage:
    python -m tinygpt.data --raw data/raw --out data

It reads every ``*.parquet`` file under ``--raw``, cleans each story, drops the
bad ones and duplicates, shuffles them, and writes ``train.txt`` and ``val.txt``
with one story per line.
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

# A character in the main CJK (Chinese) block.
_CJK = re.compile(r"[\u4e00-\u9fff]")
_SPACES = re.compile(r"[ \t\u3000\xa0]+")
_NEWLINES = re.compile(r"\s*\n\s*")
# Characters we don't want: control characters and the "replacement" box.
_BAD_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\ufffd]")


def clean_story(text: str) -> str:
    """Tidy one story: strip junk characters and squash extra whitespace.

    Newlines become a single space so every story fits on one line of the
    output files. Full-width Chinese punctuation (，。！？) is kept as is.
    """
    text = _BAD_CHARS.sub("", text)
    text = _NEWLINES.sub(" ", text.strip())
    text = _SPACES.sub(" ", text)
    # A space between two Chinese characters is a leftover from translation.
    text = re.sub(r"(?<=[\u4e00-\u9fff，。！？、：；“”‘’（）]) (?=[\u4e00-\u9fff，。！？、：；“”‘’（）])", "", text)
    return text.strip()


def cjk_ratio(text: str) -> float:
    """The share of characters in ``text`` that are Chinese."""
    if not text:
        return 0.0
    return len(_CJK.findall(text)) / len(text)


def keep_story(text: str, min_chars: int = 40, max_chars: int = 2000, min_cjk: float = 0.6) -> bool:
    """Is this cleaned story worth training on?

    Drops stories that are too short to be a story, very long outliers, and ones
    that are mostly not Chinese (failed translations).
    """
    return min_chars <= len(text) <= max_chars and cjk_ratio(text) >= min_cjk


def clean_all(stories, **keep_kwargs) -> list[str]:
    """Clean a list of stories, keep the good ones and drop exact duplicates."""
    seen: set[str] = set()
    out: list[str] = []
    for s in stories:
        if not isinstance(s, str):
            continue
        c = clean_story(s)
        if keep_story(c, **keep_kwargs) and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def split(stories: list[str], val_frac: float = 0.01, seed: int = 1337) -> tuple[list[str], list[str]]:
    """Shuffle, then hold out ``val_frac`` of the stories for validation."""
    stories = list(stories)
    random.Random(seed).shuffle(stories)
    n_val = max(1, int(len(stories) * val_frac))
    return stories[n_val:], stories[:n_val]


def load_parquet_texts(raw_dir: Path, column: str = "text") -> list[str]:
    import pyarrow.parquet as pq

    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no .parquet files in {raw_dir}. See the README for the download step.")
    texts: list[str] = []
    for f in files:
        texts.extend(pq.read_table(f, columns=[column]).column(column).to_pylist())
    return texts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--val-frac", type=float, default=0.01)
    args = ap.parse_args()

    raw = load_parquet_texts(args.raw)
    stories = clean_all(raw)
    train, val = split(stories, args.val_frac)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        (args.out / f"{name}.txt").write_text("\n".join(part) + "\n", encoding="utf-8")
    dropped = len(raw) - len(stories)
    print(f"read {len(raw):,} stories, kept {len(stories):,} (dropped {dropped:,})")
    print(f"train: {len(train):,} stories, val: {len(val):,} stories, written to {args.out}/")
    print("example:", train[0][:120])


if __name__ == "__main__":
    main()
