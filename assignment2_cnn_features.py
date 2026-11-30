# %% [markdown]
# # Assignment 2 — Pre-trained CNN encodings + Linear SVM
#
# Five less-common pre-trained CNN backbones from the Hugging Face Hub (via `timm`), each with "1k"/"21k" in its name:
#
# | # | Hugging Face model | Family | Pre-training |
# |---|---|---|---|
# | 1 | `timm/tresnet_m.miil_in21k` | TResNet-M (high-throughput ResNet redesign) | ImageNet-21K |
# | 2 | `timm/resnest50d.in1k` | ResNeSt-50d (split-attention) | ImageNet-1K |
# | 3 | `timm/dla34.in1k` | Deep Layer Aggregation-34 | ImageNet-1K |
# | 4 | `timm/rexnet_150.nav_in1k` | ReXNet-1.5× (rank-expansion) | ImageNet-1K |
# | 5 | `timm/ghostnetv2_100.in1k` | GhostNetV2 (ghost modules + DFC attention) | ImageNet-1K |
#
# The classifier head is removed and the globally pooled penultimate activations are used as the image encoding
# (frozen backbone, each model's own eval preprocessing). The encodings are standardised and classified with
# `LinearSVC` (C = 1) under Repeated Stratified 5-Fold CV (5 repeats = 25 folds), on train+test merged.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
from IPython.display import Image as IPImage, display
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from common import (RESULTS, fmt_table, load_dataset, plot_cm, plot_pos_neg,
                    run_cv, summarize)

MODELS = [
    "tresnet_m.miil_in21k",
    "resnest50d.in1k",
    "dla34.in1k",
    "rexnet_150.nav_in1k",
    "ghostnetv2_100.in1k",
]
torch.set_num_threads(8)
paths, y, classes = load_dataset()
print(len(paths), "images; classes:", classes)

# %% [markdown]
# ## Feature extraction (once per model, cached to `results/`)

# %%


@torch.no_grad()
def extract(name, bs=32):
    cache = RESULTS / f"feat_{name}.npy"
    if cache.exists():
        return np.load(cache)
    model = timm.create_model(f"hf-hub:timm/{name}", pretrained=True, num_classes=0).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    tf = timm.data.create_transform(**cfg)
    feats = []
    for i in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + bs]])
        feats.append(model(x).numpy())
    F = np.concatenate(feats)
    np.save(cache, F)
    return F


features = {}
for name in MODELS:
    t = time.time()
    features[name] = extract(name)
    print(f"{name:28s} feature dim = {features[name].shape[1]:5d}   ({time.time() - t:.0f}s)")

# %% [markdown]
# ## Cross-validation

# %%


def make_fit_predict(X):
    def fit_predict(tr, te):
        sc = StandardScaler().fit(X[tr])
        clf = LinearSVC(C=1.0, max_iter=20000).fit(sc.transform(X[tr]), y[tr])
        return clf.decision_function(sc.transform(X[te]))
    return fit_predict


summaries, per_model = [], {}
for name in MODELS:
    df, cm, oof = run_cv(y, make_fit_predict(features[name]), len(classes))
    per_model[name] = (df, cm, oof)
    summaries.append(summarize(df, name))
    print(f"{name:28s} acc={df.accuracy.mean():.4f} ± {df.accuracy.std():.4f}")

summary = pd.DataFrame(summaries)
summary.to_csv(RESULTS / "a2_summary.csv", index=False)
fmt_table(summary)

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
xs = np.arange(len(MODELS)); w = 0.2
for j, m in enumerate(("precision", "recall", "f1", "accuracy")):
    ax.bar(xs + (j - 1.5) * w, summary[f"{m}_mean"], w, yerr=summary[f"{m}_std"], capsize=3, label=m)
ax.set_xticks(xs); ax.set_xticklabels([m.split(".")[0] for m in MODELS])
ax.set_ylim(0.6, 1.0); ax.set_ylabel("mean ± std over 25 folds"); ax.legend(ncol=4, fontsize=8, loc="lower right")
ax.set_title("Pre-trained CNN encodings + Linear SVM"); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(RESULTS / "a2_model_comparison.png", dpi=120); plt.show()

# %% [markdown]
# ## Confusion matrices

# %%
for name in MODELS:
    f = RESULTS / f"a2_cm_{name.split('.')[0]}.png"
    plot_cm(per_model[name][1], classes, f"{name} + Linear SVM", f)
    display(IPImage(str(f)))

# %% [markdown]
# ## Top-10 positives and negatives per class
# Out-of-fold SVM decision values (averaged over repeats). For each class the 10 highest-scoring images are its
# *positives* and the 10 lowest-scoring images its *negatives*.

# %%
for name in MODELS:
    f = RESULTS / f"a2_pos_neg_{name.split('.')[0]}.png"
    plot_pos_neg(paths, y, per_model[name][2], classes, f"{name} + Linear SVM", f)
    display(IPImage(str(f)))
