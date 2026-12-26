"""Natural English translations of the model's Chinese, made offline.

This uses Helsinki-NLP/opus-mt-zh-en, a free translation model (CC BY 4.0, about
300 MB). It runs on your own machine with no account or API key. It downloads
from Hugging Face the first time it's used, and after that it loads from the cache.

Install the extra libraries it needs with:
    pip install -e ".[translate]"
"""

from __future__ import annotations

MODEL_NAME = "Helsinki-NLP/opus-mt-zh-en"


class Translator:
    def __init__(self, device: str = "cpu", model_name: str = MODEL_NAME):
        import os

        import huggingface_hub
        from huggingface_hub import try_to_load_from_cache

        # Already downloaded? Then stay offline: faster, and no network warnings.
        if isinstance(try_to_load_from_cache(model_name, "pytorch_model.bin"), str):
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            huggingface_hub.constants.HF_HUB_OFFLINE = True
        from transformers import MarianMTModel, MarianTokenizer
        from transformers.utils import logging

        logging.set_verbosity_error()  # hide download and loading chatter
        logging.disable_progress_bar()
        self.tok = MarianTokenizer.from_pretrained(model_name)
        # The model is published as pytorch_model.bin only (no safetensors file).
        model = MarianMTModel.from_pretrained(model_name, use_safetensors=False)
        model.generation_config.max_length = None  # we pass max_new_tokens instead
        self.model = model.to(device).eval()
        self.device = device

    def __call__(self, sentences: list[str]) -> list[str]:
        """Translate a batch of Chinese sentences into English."""
        if not sentences:
            return []
        import torch

        batch = self.tok(sentences, return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**batch, max_new_tokens=128, num_beams=4)
        return [self.tok.decode(o, skip_special_tokens=True) for o in out]


def load_translator(device: str = "cpu") -> Translator | None:
    """A Translator, or None (with a hint printed) if it can't be loaded."""
    try:
        return Translator(device)
    except ImportError:
        print('(For full English translations, run once: pip install -e ".[translate]")')
    except OSError as e:  # e.g. offline on first use, so the model can't download
        print(f"(Couldn't load the translation model: {e})")
    return None
