import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mood import NaiveBayes, build_dataset, tokenize  # noqa: E402


def model():
    train, _ = build_dataset()
    return NaiveBayes(0.5).fit([t for t, _, _ in train], [m for _, m, _ in train])


def test_negation_marks_words_until_punctuation():
    assert tokenize("I am not happy, but okay") == ["NOT_happy", "but", "okay"]


def test_split_is_by_template():
    train, test = build_dataset()
    assert not {g for *_, g in train} & {g for *_, g in test}


def test_obvious_moods():
    m = model()
    assert m.predict("i feel so happy and excited") == "happy"
    assert m.predict("i am so angry and annoyed") == "angry"
    assert m.predict("i feel lonely and sad") == "sad"


def test_negation_flips_mood():
    assert model().predict("i am not happy at all") == "sad"


def test_unknown_words_default_to_calm():
    assert model().predict("zxqv blorp") == "calm"


def test_probabilities_sum_to_one():
    assert abs(sum(model().scores("what a great day").values()) - 1) < 1e-9
