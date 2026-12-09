"""Mochi's brain: a multinomial Naive Bayes mood classifier, written from scratch.

    P(mood | words) ∝ P(mood) · Π P(word | mood)        (computed in log space)

with Laplace smoothing and simple negation handling: after "not / never / don't / n't"
every word gets a NOT_ prefix until the next punctuation, so "not happy" is a
different feature from "happy".
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict

MOODS = ["happy", "sad", "angry", "calm"]
# function words carry no mood, only noise (they appear in every template)
STOPWORDS = {"i", "i'm", "im", "am", "is", "are", "was", "a", "an", "the", "and", "so", "my", "me", "it", "it's", "to",
             "at", "all", "of", "in", "on", "for", "with", "just", "really", "today", "now", "right", "feel",
             "feeling", "honestly", "because", "since", "we", "this", "that", "pretty", "tbh", "after", "anymore", "again"}
NEGATORS = {"not", "no", "never", "dont", "don't", "isnt", "isn't", "wasnt", "wasn't", "cant", "can't", "didnt", "didn't", "aint"}


def tokenize(text: str) -> list[str]:
    out, neg = [], False
    for tok in re.findall(r"[a-z']+|[.!?,;]", text.lower()):
        if tok in ".!?,;":
            neg = False
            continue
        if tok in NEGATORS or tok.endswith("n't"):
            neg = True
            continue
        if tok in STOPWORDS:
            continue
        out.append(("NOT_" + tok) if neg else tok)
    return out


class NaiveBayes:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, texts, labels):
        self.word_counts = {m: Counter() for m in MOODS}
        self.doc_counts = Counter(labels)
        for t, y in zip(texts, labels):
            self.word_counts[y].update(tokenize(t))
        self.vocab = sorted(set().union(*self.word_counts.values()))
        n = sum(self.doc_counts.values())
        self.log_prior = {m: math.log((self.doc_counts[m] + 1) / (n + len(MOODS))) for m in MOODS}  # smoothed
        self.log_lik = {}
        V = len(self.vocab)
        for m in MOODS:
            total = sum(self.word_counts[m].values())
            self.log_lik[m] = {w: math.log((self.word_counts[m][w] + self.alpha) / (total + self.alpha * V)) for w in self.vocab}
            self.log_lik[m]["<unk>"] = math.log(self.alpha / (total + self.alpha * V))
        return self

    def scores(self, text: str) -> dict:
        toks = [w for w in tokenize(text) if w in self.log_lik[MOODS[0]]]
        if not toks:  # nothing recognised → stay calm
            return {m: (1.0 if m == "calm" else 0.0) for m in MOODS}
        logp = {m: self.log_prior[m] + sum(self.log_lik[m][w] for w in toks) for m in MOODS}
        mx = max(logp.values())
        exp = {m: math.exp(v - mx) for m, v in logp.items()}
        z = sum(exp.values())
        return {m: exp[m] / z for m in MOODS}

    def predict(self, text: str) -> str:
        s = self.scores(text)
        return max(s, key=s.get)

    def export(self) -> dict:
        """Model for the browser (log-probabilities rounded to 3 decimals)."""
        keep = self.vocab   # full vocabulary, so the browser model matches Python exactly
        return {"moods": MOODS, "prior": {m: round(self.log_prior[m], 4) for m in MOODS},
                "unk": {m: round(self.log_lik[m]["<unk>"], 4) for m in MOODS},
                "words": {w: [round(self.log_lik[m][w], 3) for m in MOODS] for w in keep}}


# ---------------------------------------------------------------- tiny dataset
I = ["i", "honestly i", "today i", "right now i", "tbh i"]   # subjects only; templates add the verb
ADJ = {
    "happy": ["happy", "glad", "excited", "thrilled", "cheerful", "delighted", "joyful", "proud", "grateful", "great", "amazing", "wonderful"],
    "sad": ["sad", "lonely", "down", "gloomy", "heartbroken", "miserable", "hopeless", "blue", "empty", "upset", "tired", "hurt"],
    "angry": ["angry", "furious", "annoyed", "mad", "irritated", "frustrated", "livid", "fed up", "outraged", "sick of it", "cross", "fuming"],
    "calm": ["fine", "relaxed", "okay", "peaceful", "chill", "alright", "settled", "quiet", "normal", "content", "steady", "comfy"],
}
EVENT = {
    "happy": ["we won the match", "i got the job", "my best friend visited", "i passed my exam", "it's my birthday",
              "my code finally works", "i got a puppy", "the trip is booked"],
    "sad": ["my cat is sick", "i lost my wallet", "my friend moved away", "i failed the test", "nobody called me",
            "the trip got cancelled", "i miss my family", "it's raining again and i'm alone"],
    "angry": ["the bus was late again", "someone cut the line", "the build broke again", "they lied to me",
              "the wifi keeps dropping", "my laptop crashed and lost my work", "they ignored my message", "the bug came back"],
    "calm": ["i made some tea", "i'm reading a book", "the meeting ended", "i went for a walk", "i cleaned my desk",
             "i watered the plants", "i'm cooking dinner", "the train is on time"],
}
# generic templates shared by every mood – train/test are split by template
TEMPLATES = [
    "{i} feel {adj}", "{event} and {i} feel {adj}", "{event}", "so {adj} right now", "{i} am {adj} because {event}",
    "i'm {adj}", "i'm so {adj} that {event}",
    "{event}, honestly {adj}", "feeling {adj} today", "{event}. {adj}!", "just {adj}", "{adj} {adj2} day",
    "ugh, {event}", "guess what, {event}", "{i} feel really {adj} since {event}", "pretty {adj} tbh",
    "{event} so {i} am {adj}", "{adj} vibes after {event}",
]
# negation flips: "not happy" -> sad, "not angry anymore" -> calm, "not sad anymore" -> happy
NEGATED = [("happy", "sad"), ("sad", "happy"), ("angry", "calm")]
NEG_TEMPLATES = ["{i} am not {adj} at all", "{i} don't feel {adj}", "not {adj} anymore", "{i} am not {adj} today"]


def build_dataset(per_template: int = 5, test_fraction: float = 0.25, seed: int = 7):
    """Returns (train, test) as lists of (sentence, mood, template_id).
    Split by template: every test sentence uses a phrasing never seen in training."""
    rng = random.Random(seed)
    tpl_ids = list(range(len(TEMPLATES)))
    rng.shuffle(tpl_ids)
    test_tpls = set(tpl_ids[: round(len(TEMPLATES) * test_fraction)])
    neg_ids = list(range(len(NEG_TEMPLATES)))
    rng.shuffle(neg_ids)
    test_neg = set(neg_ids[:1])
    train, test, seen = [], [], set()

    def add(sentence, mood, tid, is_test):
        if sentence not in seen:
            seen.add(sentence)
            (test if is_test else train).append((sentence, mood, tid))

    for ti, tpl in enumerate(TEMPLATES):
        for mood in MOODS:
            for _ in range(per_template):
                s = tpl.format(i=rng.choice(I), adj=rng.choice(ADJ[mood]), adj2=rng.choice(ADJ[mood]), event=rng.choice(EVENT[mood]))
                add(s, mood, f"t{ti}", ti in test_tpls)
    for ni, tpl in enumerate(NEG_TEMPLATES):           # every adjective is negated in every template
        for src, dst in NEGATED:
            for adj in ADJ[src]:
                add(tpl.format(i=rng.choice(I), adj=adj), dst, f"n{ni}", ni in test_neg)
    rng.shuffle(train)
    return train, test
