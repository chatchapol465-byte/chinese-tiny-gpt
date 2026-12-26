from tinygpt.data import cjk_ratio, clean_all, clean_story, keep_story, split

STORY = "从前，有一个小女孩叫莉莉。她喜欢在公园里玩。有一天，她看到一只小狗在树下睡觉。她很高兴，就和小狗一起玩。"


def test_clean_story_squashes_whitespace_and_newlines():
    assert clean_story("  从前，\n\n 有一个  小女孩。\t") == "从前，有一个小女孩。"


def test_clean_story_keeps_spaces_between_latin_words():
    assert clean_story("Tom 和 Lily  are friends") == "Tom 和 Lily are friends"


def test_clean_story_removes_control_chars():
    assert clean_story("小\x00猫\ufffd") == "小猫"


def test_cjk_ratio():
    assert cjk_ratio("") == 0.0
    assert cjk_ratio("小猫") == 1.0
    assert cjk_ratio("ab小猫") == 0.5


def test_keep_story_filters_short_and_non_chinese():
    assert keep_story(STORY)
    assert not keep_story("太短了。")
    assert not keep_story("This story was never translated into Chinese at all, sorry.")


def test_clean_all_drops_duplicates_and_non_strings():
    out = clean_all([STORY, STORY + " ", None, "短"])
    assert out == [STORY]


def test_split_is_deterministic_and_disjoint():
    stories = [f"{STORY}{i}" for i in range(200)]
    tr1, va1 = split(stories, 0.1, seed=1)
    tr2, va2 = split(stories, 0.1, seed=1)
    assert (tr1, va1) == (tr2, va2)
    assert len(va1) == 20 and len(tr1) == 180
    assert not set(tr1) & set(va1)
