# chinese-tiny-gpt

[![tests](https://github.com/chatchapol465-byte/chinese-tiny-gpt/actions/workflows/ci.yml/badge.svg)](https://github.com/chatchapol465-byte/chinese-tiny-gpt/actions/workflows/ci.yml)

A tiny GPT-style language model that writes simple Chinese stories, trained from scratch in 20 minutes on a laptop GPU.

This is week 1 of a project to build a Chinese speaking tutor. The goal here was to understand every piece of a language model by building one: the data, the tokenizer, the transformer, the training loop and the sampling.

## What it can do

Give it the start of a story and it continues it. Here is the trained model, unedited, with `--seed 42`:

> **从前，有一只小猫**去散步。猫看到一棵大柠檬树。猫想摧毁柠檬树。猫爬上树，伸手去拿柠檬。但是猫爬得太高了！猫摔倒了，受了重伤。猫很伤心，因为它不能吃柠檬。结束。

> **有一天，下雨了**下雨，雨淋得屋外很深。莉莉喜欢玩雨伞，但她不喜欢被淋湿。雨一直下着，雨水也越来越大。莉莉想要回她舒适的庇护所，并尽可能多地呆在里面。突然，雨停了，太阳出来了。

> **小明和妈妈去公园**散步。有一天，他们在路上看到了一朵漂亮的花。“妈妈，我们可以摘花吗？”莉莉问道。“是的，我们很可爱，”她妈妈回答道。他们摘了好花，放进了罐子里。

The grammar is mostly right and the stories hang together for a few sentences. It still slips: in the last one 小明 turns into 莉莉 halfway, and 我们很可爱 doesn't answer the question. A model this small can't keep track of who is who for long. It can only write stories like the ones it learned from, and it can't hold a conversation.

### You can type in pinyin

You don't need a Chinese keyboard or to read characters. Type pinyin (tones optional) and every sentence comes back four ways: characters, pinyin with tone marks, what each word means, and a natural English translation:

```text
> you yi tian, xiaoming he mama qu gongyuan
  You typed: 有一天，小明和妈妈去公园  (yǒu yī tiān， xiǎo míng hé mā mā qù gōng yuán)

  有一天，小明和妈妈去公园散步。
  yǒu yī tiān， xiǎo míng hé mā mā qù gōng yuán sàn bù。
  word by word: to have · one · day · small · bright · and · mama · to go · park · to take a walk
  English: One day, Ming and Mom went for a walk in the park.
```

The pinyin is turned into characters by the model itself ([`pinyin.py`](src/tinygpt/pinyin.py)). A beam search only allows tokens whose pinyin matches what you typed, and the model's probabilities choose between characters that sound alike, so `xiaomao` becomes 小猫 and not 小毛. The pinyin line comes from [pypinyin](https://github.com/mozillazg/python-pinyin). The word-by-word line comes from the free [CC-CEDICT](https://www.mdbg.net/chinese/dictionary?page=cc-cedict) dictionary (CC BY-SA 4.0). It shows what each word means in Chinese word order, so names come out literally (小明 → "small · bright"). The English line is a real translation from [Helsinki-NLP/opus-mt-zh-en](https://huggingface.co/Helsinki-NLP/opus-mt-zh-en) ([`translate.py`](src/tinygpt/translate.py)), a free translation model (CC BY 4.0, about 300 MB) that runs offline on your machine with no account or API key.

### How it learned

The same prompt, 从前，有一个小女孩, at three points in training:

| Step | Validation loss | What it wrote |
|---|---|---|
| 0 | 8.40 | 从前，有一个小女孩大声车。油来越来越她说在一起很害怕火她说另一个…… (random pieces) |
| 250 | 4.64 | ……的小男孩，名叫蒂姆。他喜欢和玩具并承诺并享受乐趣。有一天，蒂姆和妈妈一起去公园。 (story shape, broken grammar) |
| 6,000 | 2.33 | Short, mostly coherent stories like the ones above |

![Loss during training](docs/loss.png)

The loss measures how surprised the model is by the real next token, so lower is better. It starts at 8.4, which is about ln(4096): a uniform guess among 4,096 tokens. It ends at 2.33, which is like choosing among about 10 tokens. Training loss and validation loss (stories it never trained on) stay almost identical, so the model is learning patterns, not memorising stories.

## How it works

| Step | File | What it does |
|---|---|---|
| 1. Data | [`data.py`](src/tinygpt/data.py) | Loads [TinyStories-Zh](https://huggingface.co/datasets/RobinChen2001/TinyStories-Zh-2M) (MIT licence), a Chinese translation of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories): simple stories a 3 to 4 year old could follow. It cleans whitespace and junk characters, drops stories that are too short or not really Chinese, and removes duplicates. That leaves 664,592 stories from one of three files. 1% are held out for validation. |
| 2. Tokenizer | [`tokenizer.py`](src/tinygpt/tokenizer.py) | Byte-level BPE with 4,096 tokens, learned from 100,000 stories. It cuts after punctuation, never on spaces, because Chinese has none. Common words become single tokens: 从前，有一个小女孩叫莉莉。她喜欢在公园里玩。 is 22 characters but only 8 tokens (从前，/有一个/小女孩/叫/莉莉。/她喜欢/在公园里/玩。). The 490 MB of text becomes 91.7M tokens. |
| 3. Model | [`model.py`](src/tinygpt/model.py) | A GPT-2-style decoder-only transformer with 6 layers, 6 attention heads, 384-wide embeddings and a 256-token context. That's 12.2M parameters. The code is commented line by line. |
| 4. Training | [`train.py`](src/tinygpt/train.py) | AdamW with warmup and cosine learning-rate decay, gradient clipping and bfloat16 mixed precision. It runs 6,000 steps of 64 × 256 tokens, about 98M tokens or one pass over the data. |
| 5. Try it | [`generate.py`](src/tinygpt/generate.py), [`pinyin.py`](src/tinygpt/pinyin.py) | Samples one token at a time with temperature and top-k. Accepts pinyin input and shows pinyin, word meanings and an English translation under each sentence. |

**Training run:** NVIDIA RTX 5050 Laptop GPU (8 GB), 19.8 minutes, best validation loss 2.325.

## Run it yourself

```powershell
py -3.14 -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu130   # GPU build (use /whl/cpu for CPU only)
pip install -e ".[dev,translate]"     # translate = the English translation line (optional)

# Download one part (about 280 MB) of TinyStories-Zh
mkdir data\raw
curl -L -o data\raw\train-00000-of-00003.parquet https://huggingface.co/datasets/RobinChen2001/TinyStories-Zh-2M/resolve/main/data/train-00000-of-00003.parquet

python -m tinygpt.data        # clean the stories, split train / val      (~1 min)
python -m tinygpt.tokenizer   # learn the tokenizer, encode the text      (~5 min)
python -m tinygpt.train       # train                                      (~20 min on an RTX 5050)
python -m tinygpt.plot        # draw the loss chart
python -m tinygpt.pinyin      # download the word-by-word dictionary (4 MB, once)
python -m tinygpt.generate    # type pinyin or Chinese, watch it continue
```

No GPU? Use the [Colab notebook](notebooks/train_on_colab.ipynb) with a free T4, or train a smaller model on the CPU with `python -m tinygpt.train --n-layer 4 --n-embd 256 --n-head 4 --max-iters 2000`.

Try changing `--temperature` when generating. 0.5 is safe and repetitive, 1.2 is wild.

## Tests

`pytest -q` runs 25 tests. They check text cleaning, that the tokenizer gives back exactly the text it was given, model shapes, that the model never looks at future tokens, that it can memorise one batch, generation, the learning-rate schedule, pinyin conversion and the dictionary lookup. They run on every push with GitHub Actions.

## What's next

- **Weeks 2 and 3:** a bigger model and more data, so stories stay consistent for longer.
- **Weeks 4 and 5:** fine-tune Qwen3 into a Chinese speaking tutor.

## Licence

Code: MIT. Data: TinyStories-Zh, MIT. Dictionary: CC-CEDICT, CC BY-SA 4.0. Translation model: opus-mt-zh-en, CC BY 4.0. Both are downloaded, not included.
