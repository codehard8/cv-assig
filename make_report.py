"""Builds report.pdf (plain style) from results/ and report_text.md. Run both notebooks first."""
import tempfile
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
W = A4[0] - 5 * cm

TITLE = ParagraphStyle("t", fontName="Times-Bold", fontSize=14, leading=18, spaceAfter=4)
H = ParagraphStyle("h", fontName="Times-Bold", fontSize=12, leading=16, spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("b", fontName="Times-Roman", fontSize=11, leading=15, spaceAfter=6)
SMALL = ParagraphStyle("s", parent=BODY, fontSize=10, leading=13)


def P(t, s=BODY):
    return Paragraph(t, s)


TMP = Path(tempfile.mkdtemp())


def fig(path, caption, width=W):
    # re-save as a downsized JPEG so the PDF stays small enough to email
    im = PILImage.open(path).convert("RGB")
    im.thumbnail((1500, 1500))
    small = TMP / (Path(path).stem + ".jpg")
    im.save(small, quality=82)
    w, h = im.size
    return KeepTogether([Image(str(small), width=width, height=width * h / w), P(caption, SMALL), Spacer(1, 6)])


def table(rows, widths):
    t = Table(rows, colWidths=widths)
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Times-Roman", 9.5),
                           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                           ("LINEABOVE", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.black)]))
    return t


def metrics_rows(df, first):
    rows = [[first, "Precision", "Recall", "F1-score", "Accuracy"]]  # mean +/- std
    for _, r in df.iterrows():
        rows.append([r["model"]] + [f"{r[k + '_mean']:.4f} +/- {r[k + '_std']:.4f}"
                                    for k in ("precision", "recall", "f1", "accuracy")])
    return KeepTogether([table(rows, [W * 0.24] + [W * 0.19] * 4)])


# plain-text sections written in report_text.md, split on lines starting with "## "
text = {}
for part in (ROOT / "report_text.md").read_text().split("\n## ")[1:]:
    key, body = part.split("\n", 1)
    text[key.strip()] = [P(p.strip().replace("\n", " ")) for p in body.strip().split("\n\n") if p.strip()]

a1, a2 = pd.read_csv(R / "a1_summary.csv"), pd.read_csv(R / "a2_summary.csv")
best_k = a1.loc[a1.accuracy_mean.idxmax(), "model"].split("=")[1]

s = [P("Computer Vision Assignment 1 and 2: Image Classification (Pizza, Steak, Sushi)", TITLE),
     P("Name: ____________________"), P("Roll No: ____________"),
     P("GitHub repository: https://github.com/codehard8/cv-assig"), Spacer(1, 6)]
s += [P("1. Dataset and Evaluation", H)] + text["DATA"]
s += [P("2. Assignment 1: Dense SIFT Bag of Words + Linear SVM", H)] + text["A1_METHOD"]
s += [P("Results (mean +/- std over 25 folds):"), metrics_rows(a1, "Visual words"), Spacer(1, 8)]
s += [fig(R / "a1_vocab_curve.png", "Accuracy and F1 for different numbers of visual words (error bars show std).", W * 0.6)]
for k in a1.model.str.split("=").str[1]:
    s.append(fig(R / f"a1_cm_K{k}.png", f"Confusion matrix for K = {k} (summed over all 25 test folds).", W * 0.8))
s += [fig(R / f"a1_pos_neg_K{best_k}.png",
          f"Top 10 positive and top 10 negative images for each class, K = {best_k}. "
          "Text above each image is the true class and the SVM score. Green border = correct, red = wrong.")]
s += text["A1_DISCUSSION"]

s += [PageBreak(), P("3. Assignment 2: Pre-trained CNN Features + Linear SVM", H)] + text["A2_METHOD"]
s += [table([["Hugging Face model", "Pre-trained on", "Feature size"],
             ["timm/tresnet_m.miil_in21k", "ImageNet-21K", "2048"],
             ["timm/resnest50d.in1k", "ImageNet-1K", "2048"],
             ["timm/dla34.in1k", "ImageNet-1K", "512"],
             ["timm/rexnet_150.nav_in1k", "ImageNet-1K", "1920"],
             ["timm/ghostnetv2_100.in1k", "ImageNet-1K", "1280"]], [W * 0.5, W * 0.3, W * 0.2]), Spacer(1, 8)]
s += [P("Results (mean +/- std over 25 folds):"), metrics_rows(a2, "Model"), Spacer(1, 8)]
s += [fig(R / "a2_model_comparison.png", "Comparison of the five models (error bars show std).", W * 0.85)]
for m in a2.model:
    short = m.split(".")[0]
    s.append(fig(R / f"a2_cm_{short}.png", f"Confusion matrix for {m} (summed over all 25 test folds).", W * 0.8))
for m in a2.model:
    short = m.split(".")[0]
    s.append(fig(R / f"a2_pos_neg_{short}.png", f"Top 10 positive and top 10 negative images for each class, {m}."))
s += text["A2_DISCUSSION"]
s += [P("4. Conclusion", H)] + text["CONCLUSION"]


def num(c, d):
    c.setFont("Times-Roman", 9)
    c.drawCentredString(A4[0] / 2, 1.2 * cm, str(d.page))


SimpleDocTemplate(str(ROOT / "report.pdf"), pagesize=A4, leftMargin=2.5 * cm, rightMargin=2.5 * cm,
                  topMargin=2 * cm, bottomMargin=2 * cm, title="CV Assignment Report").build(s, onFirstPage=num,
                                                                                            onLaterPages=num)
print("wrote", ROOT / "report.pdf")
