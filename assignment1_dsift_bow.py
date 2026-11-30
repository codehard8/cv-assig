# %% [markdown]
# # Assignment 1 — Dense SIFT + Bag of Visual Words + Linear SVM
#
# * Dataset: `pizza_steak_sushi` (train and test merged → 300 images, 3 classes).
# * Features: SIFT descriptors on a dense grid (step 8 px, patch sizes 8/16/24 px) on 256×256 greyscale images.
# * Vocabulary: MiniBatch k-means with K ∈ {10, 50, 100, 200, 400}, **re-learned inside every fold using only the
#   training images**, so the test images never influence the vocabulary.
# * Encoding: K-bin histogram of visual words, L1-normalised, then square-rooted (Hellinger map) and standardised.
# * Classifier: `LinearSVC` (one-vs-rest, C = 1).
# * Evaluation: Repeated Stratified 5-Fold CV (5 repeats = 25 folds); macro precision/recall/F1 and accuracy.

# %%
import time

import cv2
import numpy as np
import pandas as pd
from IPython.display import Image as IPImage, display
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from common import (RESULTS, fmt_table, load_dataset, plot_cm, plot_pos_neg,
                    run_cv, summarize)

VOCAB_SIZES = [10, 50, 100, 200, 400]
IMG_SIZE, STEP, PATCH_SIZES = 256, 8, (8, 16, 24)
DESC_PER_IMG = 300  # descriptors sampled per training image for k-means

paths, y, classes = load_dataset()
print(len(paths), "images; classes:", classes, "; per class:", np.bincount(y))

# %% [markdown]
# ## Dense SIFT extraction (done once and cached; it doesn't depend on the fold)

# %%
sift = cv2.SIFT_create()
grid = [cv2.KeyPoint(float(x), float(yy), float(s))
        for s in PATCH_SIZES
        for yy in range(STEP, IMG_SIZE - STEP + 1, STEP)
        for x in range(STEP, IMG_SIZE - STEP + 1, STEP)]


def dense_sift(path):
    g = cv2.resize(cv2.imread(path, cv2.IMREAD_GRAYSCALE), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    _, d = sift.compute(g, grid)
    return d.astype(np.float32)


t = time.time()
descs = [dense_sift(p) for p in paths]
print(f"{len(grid)} descriptors per image, extracted in {time.time() - t:.1f}s")

all_desc = np.vstack(descs)
owner = np.repeat(np.arange(len(descs)), [len(d) for d in descs])
rng = np.random.default_rng(0)

# %% [markdown]
# ## Cross-validation for every vocabulary size

# %%


def make_fit_predict(k):
    def fit_predict(tr, te):
        # 1) vocabulary from training images only
        sample = np.vstack([descs[i][rng.choice(len(descs[i]), DESC_PER_IMG, replace=False)] for i in tr])
        km = MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=3, random_state=0).fit(sample)
        # 2) BoW histograms for all images
        words = km.predict(all_desc)
        H = np.zeros((len(descs), k), dtype=np.float32)
        np.add.at(H, (owner, words), 1)
        H = np.sqrt(H / H.sum(1, keepdims=True))
        # 3) linear SVM
        sc = StandardScaler().fit(H[tr])
        clf = LinearSVC(C=1.0, max_iter=20000).fit(sc.transform(H[tr]), y[tr])
        return clf.decision_function(sc.transform(H[te]))
    return fit_predict


summaries, per_k = [], {}
for k in VOCAB_SIZES:
    t = time.time()
    df, cm, oof = run_cv(y, make_fit_predict(k), len(classes))
    per_k[k] = (df, cm, oof)
    summaries.append(summarize(df, f"K={k}"))
    print(f"K={k:4d}  acc={df.accuracy.mean():.4f} ± {df.accuracy.std():.4f}   ({time.time() - t:.0f}s)")

summary = pd.DataFrame(summaries)
summary.to_csv(RESULTS / "a1_summary.csv", index=False)
fmt_table(summary)

# %% [markdown]
# ## Accuracy vs. vocabulary size

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 3.8))
for m in ("accuracy", "f1"):
    ax.errorbar(VOCAB_SIZES, summary[f"{m}_mean"], yerr=summary[f"{m}_std"], marker="o", capsize=4, label=m)
ax.set_xscale("log"); ax.set_xticks(VOCAB_SIZES); ax.set_xticklabels(VOCAB_SIZES)
ax.set_xlabel("Number of visual words K"); ax.set_ylabel("score (mean ± std over 25 folds)")
ax.set_title("Dense SIFT BoW + Linear SVM"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(RESULTS / "a1_vocab_curve.png", dpi=120); plt.show()

# %% [markdown]
# ## Confusion matrices (one per K)

# %%
for k in VOCAB_SIZES:
    f = RESULTS / f"a1_cm_K{k}.png"
    plot_cm(per_k[k][1], classes, f"Dense SIFT BoW (K={k}) + Linear SVM", f)
    display(IPImage(str(f)))

# %% [markdown]
# ## Top-10 positives and negatives per class (best vocabulary size)
# Scores are the out-of-fold SVM decision values (averaged over the 5 repeats).
# For each class the images are ranked by that class's score; the 10 highest are its *positives* and the 10 lowest
# its *negatives*.

# %%
best_k = VOCAB_SIZES[int(summary.accuracy_mean.values.argmax())]
print("Best K:", best_k)
for k in sorted({best_k, VOCAB_SIZES[-1]}):
    f = RESULTS / f"a1_pos_neg_K{k}.png"
    plot_pos_neg(paths, y, per_k[k][2], classes, f"Dense SIFT BoW (K={k}) + Linear SVM", f)
    display(IPImage(str(f)))
