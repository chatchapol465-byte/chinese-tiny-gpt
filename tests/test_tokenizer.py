import numpy as np

from tinygpt.tokenizer import EOS, encode_file, train_tokenizer

LINES = [
    "从前，有一个小女孩叫莉莉。她喜欢在公园里玩。",
    "有一天，小明看到一只小狗。小狗很开心。",
    "妈妈说：“我们一起去买苹果吧！”",
] * 50


def test_round_trip_chinese():
    tok = train_tokenizer(LINES, vocab_size=400)
    for text in LINES[:3] + ["没见过的字：龘靐，also English!"]:
        assert tok.decode(tok.encode(text).ids) == text


def test_bpe_merges_common_text():
    tok = train_tokenizer(LINES, vocab_size=400)
    # Each Chinese character is 3 bytes; after training, common text is far shorter.
    assert len(tok.encode("从前，有一个小女孩").ids) < len("从前，有一个小女孩".encode())
    assert tok.token_to_id(EOS) is not None


def test_encode_file_appends_eos(tmp_path):
    tok = train_tokenizer(LINES, vocab_size=400)
    src = tmp_path / "x.txt"
    src.write_text("小狗很开心。\n小明\n", encoding="utf-8")
    n = encode_file(tok, src, tmp_path / "x.bin")
    arr = np.fromfile(tmp_path / "x.bin", dtype=np.uint16)
    assert arr.size == n
    eos = tok.token_to_id(EOS)
    assert int((arr == eos).sum()) == 2 and arr[-1] == eos
