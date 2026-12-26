import torch

from tinygpt.model import GPT, GPTConfig
from tinygpt.pinyin import Glossary, PinyinConverter, normalize_pinyin, split_sentences, to_pinyin, token_keys
from tinygpt.tokenizer import train_tokenizer

LINES = ["从前，有一只小猫。小猫很开心。", "小明和妈妈去公园。妈妈说：“我们走吧！”"] * 50


def test_normalize_pinyin_drops_tones_spaces_and_numbers():
    assert normalize_pinyin("Nǐ hǎo, Lǜ!") == "nihao，lv！"
    assert normalize_pinyin("ni3 hao3 lu:4") == "nihaolv"
    assert normalize_pinyin("xi'an") == "xian"


def test_token_keys_cover_multiple_readings():
    assert "xiaomao" in token_keys("小猫")
    assert {"le", "liao"} <= token_keys("了")
    assert "congqian，" in token_keys("从前，")
    assert token_keys("Tom") == set()


def test_to_pinyin_has_tone_marks():
    assert to_pinyin("小猫。") == "xiǎo māo。"


def test_split_sentences():
    assert split_sentences("小猫很开心。它跑了！好吗？") == ["小猫很开心。", "它跑了！", "好吗？"]
    assert split_sentences("他说：“走吧。”我们走了") == ["他说：“走吧。”", "我们走了"]


def test_converter_turns_pinyin_into_characters():
    torch.manual_seed(0)
    tok = train_tokenizer(LINES, vocab_size=1000)
    model = GPT(GPTConfig(vocab_size=tok.get_vocab_size(), block_size=32, n_layer=1, n_head=2, n_embd=32)).eval()
    conv = PinyinConverter(model, tok)
    assert conv.convert("xiao3 mao1 hen kaixin.") == "小猫很开心。"
    assert conv.convert("xiaoming he mama qu gongyuan.") == "小明和妈妈去公园。"
    assert conv.convert("qqqq") is None


def test_glossary_parse_and_gloss():
    g = Glossary.parse(
        [
            "# comment",
            "小貓 小猫 [xiao3 mao1] /kitten/",
            "很 很 [hen3] /very/quite/",
            "開心 开心 [kai1 xin1] /to feel happy/to rejoice/",
            "開 开 [kai1] /to open/",
            "鳥 鳥 [diao3] /variant of 屌[diao3]/rude word/",
            "鳥 鸟 [niao3] /bird/",
            "只 只 [zhi1] /variant of 隻|只[zhi1]/",
            "秖 只 [zhi1] /grain that has begun to ripen/",
            "隻 只 [zhi1] /classifier for animals/single/",
            "只 只 [zhi3] /only/",
            "一 一 [yi1] /one/",
            "王 王 [Wang2] /Wang (surname)/",
            "王 王 [wang2] /king or monarch; best of its type/",
        ]
    )
    assert g.gloss("小猫很开心。") == "kitten · very · to feel happy"
    assert g.meaning("鸟") == "bird"  # matches the reading niǎo, not the rude one
    assert g.gloss("一只鸟") == "one · classifier for animals · bird"  # 只 read zhī here
    assert g.meaning("只") == "only"  # on its own, pypinyin reads it zhǐ
    assert g.meaning("王") == "king or monarch"
    assert g.meaning("狗") is None


def test_show_learner_prints_four_lines_per_sentence(capsys):
    from tinygpt.generate import show_learner

    g = Glossary.parse(["小貓 小猫 [xiao3 mao1] /kitten/", "跑 跑 [pao3] /to run/"])
    show_learner("小猫跑。小猫跑！", g, translate=lambda xs: [f"EN{i}" for i in range(len(xs))])
    out = capsys.readouterr().out
    assert "  小猫跑。\n  xiǎo māo pǎo。\n  word by word: kitten · to run\n  English: EN0\n" in out
    assert "English: EN1" in out
    show_learner("小猫跑。", None, translate=None)  # without a dictionary or translator
    assert "English" not in capsys.readouterr().out
