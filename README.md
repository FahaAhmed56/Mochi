# Mochi ♡ — a tiny pet that can tell how you feel

Tell Mochi about your day and it reads your mood:
* **Happy:** it bounces with hearts 💖
* **Sad:** it gets a little rain cloud 🌧️
* **Angry:** it puffs steam 💨
* **Calm:** it just breathes peacefully 🍃

The brain is a **Naive Bayes mood classifier written from scratch**. It's trained in Python and then exported to the browser, so Mochi runs entirely client-side.

| Happy | Sad | Angry | Negation ("not sad anymore") |
|---|---|---|---|
| ![](outputs/04_mochi_happy.png) | ![](outputs/05_mochi_sad.png) | ![](outputs/06_mochi_angry.png) | ![](outputs/07_mochi_negation.png) |

## Play

Just open **`web/index.html`** in your browser. There's no server and nothing to install.

To retrain the brain and regenerate the charts:

```bash
pip install -r requirements.txt
python train.py        # writes web/model.js + outputs/*.png + outputs/metrics.json
pytest -q              # 6 tests
```

## How Mochi's brain works

```
P(mood | words) ∝ P(mood) × Π P(word | mood)        computed in log space, Laplace-smoothed
```

* **Negation handling.** Words after "not / never / don't / …" get a `NOT_` prefix until the next punctuation mark. So "not happy" becomes a *different* word from "happy" and can mean sad.
* **Stopwords.** Words like "i", "am", "the" and "so" are ignored. They appear in every mood, so they only add noise.
* **Browser export.** `train.py` writes all word log-probabilities to `web/model.js`, and `index.html` repeats the same tokenising and scoring. A check confirmed Python and the browser give **the same answer on 32/32 test sentences**.

## Results ("training" outputs)

| | Accuracy |
|---|---|
| Test set (112 sentences in phrasings never seen in training) | **100%** |
| Same model without negation handling | 77.7% |
| Negated test sentences: with vs without negation handling | **36/36 vs 11/36** |
| **24 hand-written natural sentences (the honest number)** | **54%** (random guessing = 25%) |

**Please read this before quoting the 100%.** The training data is generated from templates filled with mood words, and the test set uses new templates but the *same* mood words. That makes it an easy test. The hand-written sentences, such as "my manager blamed me for his mistake" and "the client loved my design", show the real picture: when Mochi meets a word it has never seen, like *blamed*, *loved* or *cried*, it has no evidence and falls back to calm.

The fix is more varied training data. I intentionally did **not** add those exact words to the training data, because that would just be teaching to the test.

![training](outputs/01_training.png)
![confusion](outputs/02_confusion.png)
![words](outputs/03_mood_words.png)

## Bugs found while building (kept here because they're instructive)
* **"i am am not blue."** The subject list contained "i am", and a template added another "am". The fix was to keep subjects and verbs separate.
* **`NOT_happy` was never learned.** Negated examples were sampled at random, and "happy" was simply never picked. Now every adjective is negated in every negation template.
* **The browser disagreed with Python.** The export dropped rare words, including some `NOT_` words. Now the full vocabulary is exported, and agreement is 32/32.

## Files

```
web/index.html   Mochi (HTML + CSS + JS, SVG pet, animations)
web/model.js     the trained brain (generated)
mood.py          tokeniser with negation, Naive Bayes, dataset generator
train.py         α tuning (leave-one-template-out), learning curve, charts, export
tests/           6 tests
```

MIT License — made with 💖
