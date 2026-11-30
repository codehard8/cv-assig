"""Shared helpers: dataset loading, repeated stratified 5-fold CV with a linear SVM,
metric aggregation, confusion matrix and top positive / negative image grids."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "pizza_steak_sushi"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

N_SPLITS, N_REPEATS, SEED = 5, 5, 42


def load_dataset():
    """Merge the given train/ and test/ splits into one pool of images."""
    classes = sorted(p.name for p in (DATA_DIR / "train").iterdir() if p.is_dir())
    paths, labels = [], []
    for split in ("train", "test"):
        for ci, c in enumerate(classes):
            for f in sorted((DATA_DIR / split / c).glob("*.jpg")):
                paths.append(str(f))
                labels.append(ci)
    return np.array(paths), np.array(labels), classes


def cv_splits(y):
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    return list(rskf.split(np.zeros(len(y)), y))


def run_cv(y, fit_predict, n_classes):
    """fit_predict(train_idx, test_idx) -> decision scores (n_test, n_classes).

    Returns per-fold metrics, the summed confusion matrix, and out-of-fold scores
    averaged over repeats (every image is in the test fold once per repeat)."""
    rows, cm = [], np.zeros((n_classes, n_classes), dtype=int)
    oof = np.zeros((len(y), n_classes))
    counts = np.zeros(len(y))
    for k, (tr, te) in enumerate(cv_splits(y)):
        scores = fit_predict(tr, te)
        pred = scores.argmax(1)
        p, r, f, _ = precision_recall_fscore_support(y[te], pred, average="macro", zero_division=0)
        rows.append(dict(fold=k, accuracy=accuracy_score(y[te], pred), precision=p, recall=r, f1=f))
        cm += confusion_matrix(y[te], pred, labels=range(n_classes))
        oof[te] += scores
        counts[te] += 1
    return pd.DataFrame(rows), cm, oof / counts[:, None]


def summarize(df, name):
    m, s = df[["precision", "recall", "f1", "accuracy"]].mean(), df[["precision", "recall", "f1", "accuracy"]].std()
    return {"model": name, **{f"{k}_mean": m[k] for k in m.index}, **{f"{k}_std": s[k] for k in s.index}}


def fmt_table(summary_df):
    out = summary_df[["model"]].copy()
    for k in ("precision", "recall", "f1", "accuracy"):
        out[k] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(summary_df[f"{k}_mean"], summary_df[f"{k}_std"])]
    return out


def plot_cm(cm, classes, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    cmn = cm / cm.sum(1, keepdims=True)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=axes[0], cbar=False)
    sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=axes[1],
                cbar=False, vmin=0, vmax=1)
    axes[0].set_title("Counts (summed over all folds & repeats)")
    axes[1].set_title("Row-normalised (recall per class)")
    for a in axes:
        a.set_xlabel("Predicted"); a.set_ylabel("True")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_pos_neg(paths, y, scores, classes, title, path, k=10):
    """For each class c, rank all images by their out-of-fold SVM score for c.
    Positives = the 10 highest-scoring images (most confidently 'is c').
    Negatives = the 10 lowest-scoring images (most confidently 'is not c').
    Border: green = the SVM's decision about c is correct, red = it is wrong."""
    n = len(classes)
    fig, axes = plt.subplots(2 * n, k, figsize=(k * 1.75, 2 * n * 2.0))
    for c in range(n):
        order = np.argsort(-scores[:, c])
        for row, (idxs, kind) in enumerate(((order[:k], "positive"), (order[::-1][:k], "negative"))):
            for j, i in enumerate(idxs):
                ax = axes[2 * c + row, j]
                ax.imshow(Image.open(paths[i]).convert("RGB").resize((128, 128)))
                ok = (y[i] == c) if kind == "positive" else (y[i] != c)
                for s in ax.spines.values():
                    s.set_edgecolor("green" if ok else "red"); s.set_linewidth(3)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"{classes[y[i]]}\n{scores[i, c]:+.2f}", fontsize=7)
                if j == 0:
                    ax.set_ylabel(f"{classes[c]}\n{kind}s", fontsize=10)
    fig.suptitle(title + "\n(label above image = true class, number = SVM score; green = correct, red = wrong)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
