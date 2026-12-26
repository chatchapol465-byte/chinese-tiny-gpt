"""Pinyin helpers for learners who can't read or type Chinese characters yet.

Three things live here:

1. ``PinyinConverter`` turns typed pinyin ("congqian you yi zhi xiaomao") into
   characters (从前有一只小猫). It uses the trained model itself as the
   input method: a beam search keeps only tokens whose pinyin matches what you
   typed, and the model's own probabilities choose between characters that
   sound the same (猫 māo, not 毛 máo, after 小). Tones are optional.
2. ``to_pinyin`` writes pinyin with tone marks under the model's Chinese output.
3. ``Glossary`` gives a rough English meaning for each word, from the free
   CC-CEDICT dictionary. Download it once with ``python -m tinygpt.pinyin``.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import re
import unicodedata
import urllib.request
from collections import defaultdict
from pathlib import Path

import torch
from pypinyin import Style, lazy_pinyin, pinyin

CEDICT_URL = "https://www.mdbg.net/chinese/export/cedict/cedict_1_0_ts_utf-8_mdbg.txt.gz"
CEDICT_PATH = Path("data/cedict.txt.gz")

# Half-width punctuation you can type, and the Chinese punctuation it stands for.
PUNCT = {",": "，", ".": "。", "!": "！", "?": "？", ";": "；", ":": "：", '"': "“"}
_FULL_PUNCT = set("，。！？；：、“”‘’（）…《》")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def is_chinese(text: str) -> bool:
    return bool(_CJK.search(text))


def normalize_pinyin(text: str) -> str:
    """Make typed pinyin easy to match: lowercase, no tones, no spaces.

    "Nǐ hǎo, lǜ" and "ni3 hao3, lu:4" both become "nihao，lv".
    """
    # Split letters from their tone marks (ǎ -> a + ˇ, ǜ -> u + ¨ + `), write ü as v, drop the marks.
    text = unicodedata.normalize("NFD", text.lower()).replace("u\u0308", "v").replace("u:", "v")
    text = "".join(c for c in text if not unicodedata.combining(c))
    out = []
    for c in text:
        if "a" <= c <= "z":
            out.append(c)
        elif c in PUNCT:
            out.append(PUNCT[c])
        elif c in _FULL_PUNCT:
            out.append(c)
        # digits (tone numbers), spaces, apostrophes and anything else are dropped
    return "".join(out)


def token_keys(text: str, max_combos: int = 16) -> set[str]:
    """Every way the token ``text`` could be typed in toneless pinyin.

    A character with several readings (了 le / liǎo, 长 cháng / zhǎng) gives
    several keys. Tokens with non-Chinese letters or broken bytes give none.
    """
    parts: list[list[str]] = []
    for ch in text:
        if _CJK.match(ch):
            readings = {r.replace("ü", "v") for r in pinyin(ch, style=Style.NORMAL, heteronym=True)[0]}
            parts.append(sorted(readings))
        elif ch in _FULL_PUNCT:
            parts.append([ch])
        elif ch in PUNCT:
            parts.append([PUNCT[ch]])
        elif ch.isspace():
            continue
        else:
            return set()
    if not parts:
        return set()
    return {"".join(c) for c in itertools.islice(itertools.product(*parts), max_combos)}


class PinyinConverter:
    """Typed pinyin -> Chinese characters, using the language model to choose."""

    def __init__(self, model, tok, device: str = "cpu", eos: str = "<|endoftext|>"):
        self.model, self.tok, self.device = model, tok, device
        self.eos_id = tok.token_to_id(eos)
        self.index: dict[str, set[int]] = defaultdict(set)
        for tid in range(tok.get_vocab_size()):
            if tid == self.eos_id:
                continue
            piece = tok.decode([tid])
            if not piece or "\ufffd" in piece:
                continue
            for key in token_keys(piece):
                self.index[key].add(tid)
        self.max_key = max((len(k) for k in self.index), default=1)

    @torch.no_grad()
    def _next_logprobs(self, ids: list[int]) -> torch.Tensor:
        x = torch.tensor([ids[-self.model.cfg.block_size :]], device=self.device)
        logits, _ = self.model(x)
        return torch.log_softmax(logits[0, -1].float(), dim=-1)

    def convert(self, text: str, beam: int = 8, context: list[int] | None = None) -> str | None:
        """Return the most likely characters for ``text``, or None if no match."""
        target = normalize_pinyin(text)
        if not target:
            return None
        start = list(context) if context else [self.eos_id]
        beams: list[tuple[float, int, list[int]]] = [(0.0, 0, [])]
        done: list[tuple[float, int, list[int]]] = []
        while beams:
            candidates: dict[tuple[int, tuple[int, ...]], float] = {}
            for score, pos, ids in beams:
                logp = self._next_logprobs(start + ids)
                for n in range(1, min(self.max_key, len(target) - pos) + 1):
                    for tid in self.index.get(target[pos : pos + n], ()):
                        key = (pos + n, (*ids, tid))
                        candidates[key] = max(candidates.get(key, -1e9), score + logp[tid].item())
            ranked = sorted(((s, p, list(i)) for (p, i), s in candidates.items()), key=lambda b: -b[0])[:beam]
            done += [b for b in ranked if b[1] == len(target)]
            beams = [b for b in ranked if b[1] < len(target)]
            # Scores only go down as a beam grows, so stop once a finished one is ahead.
            if done and (not beams or max(d[0] for d in done) >= beams[0][0]):
                break
        if not done:
            return None
        return self.tok.decode(max(done, key=lambda b: b[0])[2])


def to_pinyin(text: str) -> str:
    """Pinyin with tone marks for Chinese text: 小猫。 -> xiǎo māo."""
    out = ""
    for piece in lazy_pinyin(text, style=Style.TONE):
        if out and piece[:1] not in _FULL_PUNCT and not out.endswith(" "):
            out += " "
        out += piece
    return out


def split_sentences(text: str) -> list[str]:
    """Cut text after 。！？ (and a closing quote) so each sentence gets its own pinyin."""
    return [s for s in re.findall(r"[^。！？]*[。！？]+[”’]?|[^。！？]+$", text) if s.strip()]


class Glossary:
    """Word-by-word English meanings from CC-CEDICT (CC BY-SA 4.0, mdbg.net).

    A word can have several dictionary entries (鸟 niǎo "bird", but also a rude
    slang reading), so we pick the entry whose pronunciation matches how pypinyin
    reads the word in this sentence, and skip "variant of" and surname senses.
    """

    _UNHELPFUL = re.compile(r"(surname|variant of|old variant|archaic variant|CL:|see |used in |abbr\. for)")

    def __init__(self, entries: dict[str, list[tuple[str, list[str]]]]):
        self.entries = entries  # word -> [(toneless-or-toned reading, senses), ...]
        self.max_len = max((len(w) for w in entries), default=1)

    @staticmethod
    def _reading(syllables: str) -> list[str]:
        return syllables.lower().replace("u:", "v").replace("ü", "v").split()

    @classmethod
    def parse(cls, lines) -> Glossary:
        entries: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
        for line in lines:
            if line.startswith("#"):
                continue
            m = re.match(r"\S+ (\S+) \[([^\]]*)\] /(.+)/", line.strip())
            if m and not m.group(2)[:1].isupper():  # capitalised pinyin = a name or place
                entries[m.group(1)].append((m.group(2), m.group(3).split("/")))
        return cls(dict(entries))

    @classmethod
    def load(cls, path: Path = CEDICT_PATH) -> Glossary | None:
        if not path.exists():
            return None
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return cls.parse(f)

    @staticmethod
    def _readings(text: str) -> list[str]:
        """One tone-numbered reading per character, read in context (一只 -> yi1 zhi1)."""
        out = pinyin(text, style=Style.TONE3, neutral_tone_with_five=True, errors=lambda s: list(s))
        return [x[0].replace("ü", "v") for x in out]

    def meaning(self, word: str, said: list[str] | None = None) -> str | None:
        """The most useful short English meaning of ``word``, or None.

        ``said`` is how the word is pronounced in its sentence, if known.
        """
        options = self.entries.get(word)
        if not options:
            return None
        said = said or self._readings(word)

        def matches(reading: str) -> bool:
            r = self._reading(reading)
            # A neutral tone (5) in either reading matches any tone.
            return len(r) == len(said) and all(a == b or a[:-1] == b[:-1] and "5" in (a[-1], b[-1]) for a, b in zip(r, said, strict=True))

        def rank(opt) -> tuple[int, int]:
            reading, senses = opt
            helpful = sum(1 for x in senses if not self._UNHELPFUL.match(x))
            # Right pronunciation first, then the entry with the most useful senses:
            # everyday words have many, rare characters that share the form have one.
            return (0 if matches(reading) else 1, -helpful)

        reading, senses = min(options, key=rank)  # min keeps file order on ties
        good = [x for x in senses if not self._UNHELPFUL.match(x)]
        if not good:  # e.g. 莉 is only "used in 茉莉": better to show nothing
            return None
        short = re.sub(r"\s*\([^)]*\)", "", good[0]).split(";")[0].strip()
        return short or good[0]

    def words(self, text: str) -> list[tuple[str, str | None]]:
        """Split ``text`` into dictionary words, longest match first."""
        said = self._readings(text)
        if len(said) != len(text):  # couldn't line readings up with characters
            said = None
        out, i = [], 0
        while i < len(text):
            for n in range(min(self.max_len, len(text) - i), 0, -1):
                w = text[i : i + n]
                if w in self.entries:
                    out.append((w, self.meaning(w, said[i : i + n] if said else None)))
                    i += n
                    break
            else:
                out.append((text[i], None))
                i += 1
        return out

    def gloss(self, text: str) -> str:
        """A rough word-by-word English line: 小猫很开心 -> kitten · very · to feel happy."""
        return " · ".join(m for w, m in self.words(text) if m)


def main() -> None:
    ap = argparse.ArgumentParser(description="Download the CC-CEDICT dictionary used for English meanings.")
    ap.add_argument("--out", type=Path, default=CEDICT_PATH)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(CEDICT_URL, args.out)
    print(f"saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB), {len(Glossary.load(args.out).entries):,} words")


if __name__ == "__main__":
    main()
