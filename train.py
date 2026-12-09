"""Train Mochi's mood model, draw the charts, export the model for the browser.

    python train.py      →  web/model.js  +  outputs/*.png
"""
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from mood import MOODS, NaiveBayes, build_dataset, tokenize  # noqa: E402

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
COL = {"happy": "#ffb703", "sad": "#8ecae6", "angry": "#ff6b6b", "calm": "#a7c957"}
BG, PANEL, INK, MUTED = "#fff8f0", "#ffffff", "#3d3044", "#9a8fa0"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": "#eadfd6",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.grid": True, "grid.color": "#f1e8e0", "axes.titleweight": "bold",
                     "legend.frameon": False, "savefig.dpi": 160, "savefig.facecolor": BG,
                     "font.family": "DejaVu Sans"})


def acc(model, data):
    return sum(model.predict(d[0]) == d[1] for d in data) / len(data)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", OUT / name)


train, test = build_dataset()
X, y = [t for t, _, _ in train], [m for _, m, _ in train]
print(f"train {len(train)} · test {len(test)} (unseen phrasings)")

# smoothing alpha chosen by leave-template-out-ish validation on a slice of train
alphas = [0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 4]
rng = random.Random(0)
val_scores = []
groups = sorted({g for _, _, g in train})
for a in alphas:
    runs = []
    for g in groups:   # leave-one-template-out validation: no near-duplicate leakage
        tr = [d for d in train if d[2] != g]
        va = [d for d in train if d[2] == g]
        m = NaiveBayes(a).fit([t for t, _, _ in tr], [l for _, l, _ in tr])
        runs.append(acc(m, va))
    val_scores.append(np.mean(runs))
best_alpha = max(zip(val_scores, alphas), key=lambda t: (round(t[0], 4), t[1]))[1]  # ties -> more smoothing

model = NaiveBayes(best_alpha).fit(X, y)
test_acc = acc(model, test)
no_neg = NaiveBayes(best_alpha)
import mood as _m  # noqa: E402

_saved = _m.NEGATORS
_m.NEGATORS = set()
no_neg.fit(X, y)
neg_tests = [d for d in test if d[2].startswith("n")]
nn_neg = sum(no_neg.predict(t) == l for t, l, _ in neg_tests)
nn_test = acc(no_neg, test)
_m.NEGATORS = _saved
w_neg = sum(model.predict(t) == l for t, l, _ in neg_tests)
print(f"  alpha={best_alpha}  test acc {test_acc:.3f}  (no negation handling: {nn_test:.3f})")
print(f"  negated test sentences: with {w_neg}/{len(neg_tests)}, without {nn_neg}/{len(neg_tests)}")

# hand-written "wild" sentences: no template, mostly new wording – the honest score
WILD = [
    ("finally got my visa approved, can't believe it", "happy"), ("my sister had her baby, i'm an aunt!", "happy"),
    ("best biryani of my life tonight", "happy"), ("we're going to the beach this weekend yay", "happy"),
    ("the client loved my design", "happy"), ("i got full marks in the quiz", "happy"),
    ("i really miss how things used to be", "sad"), ("my grandfather passed away last week", "sad"),
    ("nobody showed up to my party", "sad"), ("i feel so alone in this city", "sad"),
    ("i didn't get into the university", "sad"), ("i cried during the movie and still feel low", "sad"),
    ("my manager blamed me for his mistake", "angry"), ("the delivery guy threw my parcel", "angry"),
    ("why is the server down AGAIN", "angry"), ("they charged me twice, this is unacceptable", "angry"),
    ("my neighbour plays loud music at 3am", "angry"), ("stop interrupting me", "angry"),
    ("i'm having breakfast", "calm"), ("the sky is cloudy today", "calm"), ("i'm sorting my emails", "calm"),
    ("going to the shop to buy milk", "calm"), ("sitting in the garden", "calm"), ("i finished the laundry", "calm"),
]
wild_acc = acc(model, WILD)
wild_errors = [(t, l, model.predict(t)) for t, l in WILD if model.predict(t) != l]
print(f"  hand-written wild sentences: {wild_acc:.3f} ({len(WILD) - len(wild_errors)}/{len(WILD)})")
for e in wild_errors:
    print("    miss:", e)

# learning curve
sizes = [10, 25, 50, 100, 200, len(train)]
lc = []
for n in sizes:
    runs = []
    for s in range(8):
        sub = random.Random(s).sample(train, min(n, len(train)))
        runs.append(acc(NaiveBayes(best_alpha).fit([t for t, _, _ in sub], [l for _, l, _ in sub]), test))
    lc.append((np.mean(runs), np.std(runs)))

# confusion
cm = np.zeros((4, 4), int)
for t, l, _ in test:
    cm[MOODS.index(l), MOODS.index(model.predict(t))] += 1

report = {"train": len(train), "test": len(test), "alpha": best_alpha, "test_accuracy": test_acc,
          "test_accuracy_without_negation": nn_test, "negated_test_sentences": {"with_negation_handling": w_neg, "without": nn_neg, "of": len(neg_tests)},
          "vocab": len(model.vocab), "wild_accuracy": wild_acc,
          "wild_errors": [{"text": t, "true": l, "predicted": p} for t, l, p in wild_errors], "learning_curve": dict(zip(map(str, sizes), [m for m, _ in lc]))}
(OUT / "metrics.json").write_text(json.dumps(report, indent=2))
exported = model.export()
(ROOT / "web" / "model.js").write_text("// generated by train.py — Mochi's Naive Bayes mood model\nconst MODEL = "
                                       + json.dumps(exported, separators=(",", ":")) + ";\n")
print(f"  exported web/model.js ({len(exported['words'])} words)")

# ------------------------------------------------------------------ charts
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
a1.plot(alphas, val_scores, "-o", color="#c77dff", lw=2.4, ms=7)
a1.scatter([best_alpha], [max(val_scores)], s=260, facecolors="none", edgecolors="#ff6b6b", lw=2.5, zorder=3)
a1.set_xscale("log"); a1.set_xlabel("smoothing α"); a1.set_ylabel("validation accuracy")
a1.set_title(f"Tuning Mochi's brain → α = {best_alpha}")
m_, s_ = np.array([a for a, _ in lc]), np.array([b for _, b in lc])
a2.plot(sizes, m_, "-o", color="#ffb703", lw=2.4, ms=7)
a2.fill_between(sizes, m_ - s_, m_ + s_, color="#ffb703", alpha=0.2)
a2.set_xlabel("training sentences"); a2.set_ylabel("test accuracy (unseen phrasings)")
a2.set_title("Learning curve — more examples, smarter Mochi"); a2.set_ylim(0, 1.02)
save(fig, "01_training.png")

fig, ax = plt.subplots(figsize=(5.6, 4.8))
ax.imshow(cm, cmap="RdPu"); ax.grid(False)
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, v, ha="center", va="center", fontsize=14, weight="bold", color="white" if v > cm.max() / 2 else INK)
ax.set_xticks(range(4), MOODS); ax.set_yticks(range(4), MOODS)
ax.set_xlabel("Mochi guessed"); ax.set_ylabel("actual mood")
ax.set_title(f"Confusion matrix — {test_acc:.0%} on unseen sentences")
save(fig, "02_confusion.png")

fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, m in zip(axes, MOODS):
    i = MOODS.index(m)
    others = [k for k in range(4) if k != i]
    lift = {w: model.log_lik[m][w] - np.mean([model.log_lik[MOODS[k]][w] for k in others])
            for w in model.vocab if sum(model.word_counts[x][w] for x in MOODS) >= 3}
    top = sorted(lift, key=lift.get, reverse=True)[:8][::-1]
    ax.barh(top, [lift[w] for w in top], color=COL[m])
    ax.set_title(f"{m} words"); ax.tick_params(axis="y", labelsize=10); ax.set_xlabel("log-likelihood lift")
fig.suptitle("Words that make Mochi feel each mood (NOT_ = negated word)", weight="bold")
save(fig, "03_mood_words.png")
