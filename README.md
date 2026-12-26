# chinese-tiny-gpt

A tiny GPT-style language model that writes simple Chinese stories, trained from scratch on a laptop GPU.

This is week 1 of a project to build a Chinese speaking tutor. Results and a training chart will be added here once the first training run finishes.

## Run it yourself

```powershell
py -3.14 -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu130   # GPU build (use /whl/cpu for CPU only)
pip install -e ".[dev]"

# 1. Download one part (about 280 MB) of TinyStories-Zh
mkdir data\raw
curl -L -o data\raw\train-00000-of-00003.parquet https://huggingface.co/datasets/RobinChen2001/TinyStories-Zh-2M/resolve/main/data/train-00000-of-00003.parquet

python -m tinygpt.data        # clean the stories, split train / val
python -m tinygpt.tokenizer   # learn the tokenizer, encode the text
python -m tinygpt.train       # train
python -m tinygpt.plot        # draw the loss chart
python -m tinygpt.generate    # type Chinese, watch it continue
```

Tests: `pytest -q`. They also run on every push via GitHub Actions.
