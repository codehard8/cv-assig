# Image Classification: Dense SIFT BoW vs. Pre-trained CNN Features (Pizza / Steak / Sushi)

Computer Vision assignments 1 and 2. Both use a **Linear SVM** classifier on the `pizza_steak_sushi` dataset
(3 classes, 300 images) and are evaluated with **Repeated Stratified 5-Fold Cross-Validation**.

- **Assignment 1:** Dense SIFT descriptors encoded as a Bag of Visual Words (K = 10, 50, 100, 200, 400) + Linear SVM
- **Assignment 2:** Features from 5 pre-trained CNNs (ImageNet-1K / 21K, Hugging Face) + Linear SVM

## Results summary

All numbers are the **mean ± std over 25 folds** (5 folds × 5 repeats). Precision, recall and F1 are macro averages.

### Assignment 1: Dense SIFT + BoW + Linear SVM

| Visual words (K) | Precision | Recall | F1-score | Accuracy |
|---|---|---|---|---|
| 10  | 0.4963 ± 0.0826 | 0.4895 ± 0.0799 | 0.4844 ± 0.0801 | 0.4907 ± 0.0804 |
| 50  | 0.5901 ± 0.0688 | 0.5821 ± 0.0671 | 0.5806 ± 0.0673 | 0.5820 ± 0.0679 |
| 100 | 0.5723 ± 0.0475 | 0.5672 ± 0.0458 | 0.5635 ± 0.0472 | 0.5660 ± 0.0463 |
| 200 | 0.5963 ± 0.0622 | 0.5931 ± 0.0594 | 0.5900 ± 0.0617 | 0.5920 ± 0.0599 |
| **400** | **0.6343 ± 0.0498** | **0.6262 ± 0.0470** | **0.6243 ± 0.0485** | **0.6253 ± 0.0479** |

### Assignment 2: Pre-trained CNN features + Linear SVM

| Hugging Face model | Pre-training | Precision | Recall | F1-score | Accuracy |
|---|---|---|---|---|---|
| **[timm/tresnet_m.miil_in21k](https://huggingface.co/timm/tresnet_m.miil_in21k)** | ImageNet-21K | **0.9725 ± 0.0140** | **0.9720 ± 0.0146** | **0.9714 ± 0.0149** | **0.9713 ± 0.0148** |
| [timm/resnest50d.in1k](https://huggingface.co/timm/resnest50d.in1k) | ImageNet-1K | 0.9536 ± 0.0287 | 0.9523 ± 0.0293 | 0.9519 ± 0.0294 | 0.9520 ± 0.0298 |
| [timm/dla34.in1k](https://huggingface.co/timm/dla34.in1k) | ImageNet-1K | 0.8987 ± 0.0286 | 0.8941 ± 0.0298 | 0.8939 ± 0.0298 | 0.8940 ± 0.0296 |
| [timm/rexnet_150.nav_in1k](https://huggingface.co/timm/rexnet_150.nav_in1k) | ImageNet-1K | 0.9622 ± 0.0219 | 0.9611 ± 0.0226 | 0.9608 ± 0.0228 | 0.9607 ± 0.0230 |
| [timm/ghostnetv2_100.in1k](https://huggingface.co/timm/ghostnetv2_100.in1k) | ImageNet-1K | 0.9354 ± 0.0334 | 0.9328 ± 0.0335 | 0.9322 ± 0.0344 | 0.9320 ± 0.0343 |

The best CNN encoding (97.1%) beats the best Dense SIFT BoW model (62.5%) by about 35 points.

<p align="center">
  <img src="results/a1_vocab_curve.png" width="45%"> <img src="results/a2_model_comparison.png" width="52%">
</p>

## Method

### Dataset and evaluation protocol
- The given `train/` (225) and `test/` (75) folders are **merged** into one set of 300 images
  (pizza 103, steak 94, sushi 103).
- `RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)` gives 25 splits of 240 train / 60 test images.
  Every method uses the same splits.
- **Metrics:** accuracy and macro precision, recall and F1 per fold, reported as mean ± std.
- **Confusion matrix:** summed over all 25 test folds (1500 predictions in total), shown as counts and row-normalised.
- **Top-10 positives / negatives:** each image gets an out-of-fold SVM decision score for every class
  (averaged over the 5 repeats). For each class, the 10 highest-scoring images are the positives and the 10
  lowest-scoring images are the negatives. Green border = correct decision, red = wrong.

### Assignment 1: Dense SIFT Bag of Visual Words
1. Grayscale, resize to 256×256.
2. **Dense SIFT:** OpenCV SIFT descriptors on a fixed grid (step 8 px, patch sizes 8/16/24 px) → 2883 × 128-D per image.
3. **Vocabulary:** MiniBatch k-means with K ∈ {10, 50, 100, 200, 400}, **re-fitted inside every fold on training images
   only** (300 random descriptors per image), so no test information leaks into the vocabulary.
4. **Encoding:** K-bin word histogram → L1 normalise → square root (Hellinger) → standardise.
5. **Classifier:** `LinearSVC(C=1)` (one-vs-rest).

### Assignment 2: Pre-trained CNN encodings
Five less commonly used CNN families from the Hugging Face Hub, loaded with `timm`. Each model name contains
`1k`/`21k`:

| Model | Architecture | Feature dim |
|---|---|---|
| `timm/tresnet_m.miil_in21k` | TResNet-M | 2048 |
| `timm/resnest50d.in1k` | ResNeSt-50d (split-attention) | 2048 |
| `timm/dla34.in1k` | Deep Layer Aggregation-34 | 512 |
| `timm/rexnet_150.nav_in1k` | ReXNet ×1.5 | 1920 |
| `timm/ghostnetv2_100.in1k` | GhostNetV2 ×1.0 | 1280 |

Each backbone is **frozen** and its classification head removed (`num_classes=0`). The global-average-pooled
features are the image encoding, computed with each model's own eval preprocessing. Features are standardised and
classified with `LinearSVC(C=1)`.

## Confusion matrices

**Assignment 1 (best, K = 400)**
![A1 confusion matrix](results/a1_cm_K400.png)

**Assignment 2 (best, TResNet-M ImageNet-21K)**
![A2 confusion matrix](results/a2_cm_tresnet_m.png)

The confusion matrices for every K and every model are in [`results/`](results/).

## Top-10 positive and negative images per class

**Assignment 1 (K = 400)**
![A1 positives and negatives](results/a1_pos_neg_K400.png)

**Assignment 2 (TResNet-M ImageNet-21K)**
![A2 positives and negatives](results/a2_pos_neg_tresnet_m.png)

The figures for the other four CNNs are in [`results/`](results/) (`a2_pos_neg_*.png`).

## Repository structure

```
├── pizza_steak_sushi/             # dataset (train/ and test/, merged at load time)
├── common.py                      # data loading, repeated stratified CV, metrics, plots
├── assignment1_dsift_bow.py       # Assignment 1 (jupytext percent script)
├── assignment1_dsift_bow.ipynb    # same, executed with outputs
├── assignment2_cnn_features.py    # Assignment 2 (jupytext percent script)
├── assignment2_cnn_features.ipynb # same, executed with outputs
├── make_report.py                 # builds report.pdf from results/ + report_text.md
├── report_text.md                 # report text
├── report.pdf                     # final report
├── results/                       # CSV summaries + all figures
└── requirements.txt
```

## Usage

```bash
git clone https://github.com/codehard8/cv-assig.git
cd cv-assig

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run as plain scripts ...
python assignment1_dsift_bow.py    # ~ 30-60 min on a laptop CPU (125 k-means fits)
python assignment2_cnn_features.py # ~ 10 min on CPU, downloads the 5 models from Hugging Face

# ... or open the notebooks
jupyter notebook assignment1_dsift_bow.ipynb

# Rebuild the PDF report from the results
python make_report.py
```

Outputs (CSV tables and PNG figures) are written to `results/`. CNN features are cached as `results/feat_*.npy`,
so re-running Assignment 2 skips extraction. Tested with Python 3.11, torch 2.2, timm 1.0, scikit-learn 1.9,
OpenCV 5.1 (CPU only).
