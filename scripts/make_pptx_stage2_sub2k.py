#!/usr/bin/env python3
"""
make_pptx_stage2_sub2k.py

Deck: stage-2 SupCon-AE trained on all labelled patches + 2000 random unlabelled patches
(vs the full 12,571 pool).  Run after sbatch_stage2_sub2k.sh and eval_stage2_sub2k.py.

Inputs : results/stage2_sub2k/{val_metrics.csv, split_check.csv, cm_*.png, summary.png}
         results/stage2_rebuild/umap_*_sub2k.png (+ umap_{arm}.png of the full-pool runs)
Output : results/stage2_sub2k.pptx
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_pptx_le_benchmark import (_prs, _blank, _txt, _slide_header, _img, _bullet_box,
                                    C_HEAD, C_BODY, C_GREY, C_WHITE, C_ACCENT, C_ROW_A, C_ROW_B,
                                    SW, SH, PP_ALIGN, RGBColor, Inches, Pt)

REPO = Path(__file__).resolve().parents[1]
D = REPO / "results" / "stage2_sub2k"
U = REPO / "results" / "stage2_rebuild"
OUT = REPO / "results" / "stage2_sub2k.pptx"
ARMS = {"B1+B2": "stage2", "B1": "stage2_b1", "B2": "stage2_b2"}

def table(slide, rows, left, top, width, col_w, row_h=0.32, size=11, bold_first_col=False):
    nr, nc = len(rows), len(rows[0])
    tb = slide.shapes.add_table(nr, nc, left, top, width, Inches(row_h * nr)).table
    tot = sum(col_w)
    for j, w in enumerate(col_w):
        tb.columns[j].width = int(width * w / tot)
    for i, r in enumerate(rows):
        tb.rows[i].height = Inches(row_h)
        for j, v in enumerate(r):
            c = tb.cell(i, j); c.text = str(v)
            c.margin_left = c.margin_right = Inches(0.06); c.margin_top = c.margin_bottom = Inches(0.02)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            f = p.runs[0].font; f.size = Pt(size)
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = C_ACCENT; f.color.rgb = C_WHITE; f.bold = True
            else:
                c.fill.fore_color.rgb = C_ROW_A if i % 2 else C_ROW_B; f.color.rgb = C_BODY
                f.bold = bold_first_col and j == 0
    return tb


V = pd.read_csv(D / "val_metrics.csv", keep_default_na=False)
SPLIT = pd.read_csv(D / "split_check.csv", index_col=0).same_val_patches
get = lambda arm, feat, pool: V[(V.arm == arm) & (V.feat == feat) & (V.pool == pool)].iloc[0]


def title_slide(prs):
    s = _blank(prs)
    bg = s.shapes.add_shape(1, 0, 0, SW, SH); bg.fill.solid(); bg.fill.fore_color.rgb = C_HEAD; bg.line.fill.background()
    _txt(s, "Stage-2 SupCon-AE: all labelled + 2,000 unlabelled", Inches(0.8), Inches(2.4), Inches(11.5), Inches(1.0), bold=True, size_pt=36, color=C_WHITE)
    _txt(s, "Does shrinking the unlabelled part of the stage-2 pool improve the FA4 latent space?",
         Inches(0.8), Inches(3.5), Inches(11.5), Inches(0.8), size_pt=18, color=RGBColor(0xCA, 0xDC, 0xFC))


def design_slide(prs):
    s = _blank(prs); _slide_header(s, "Design", "Only the pool changes; everything else is identical to the stage-2 rebuild")
    _bullet_box(s, Inches(0.5), Inches(1.3), Inches(6.0), Inches(5.4), "Test", [
        "Hypothesis: the ~11k unlabelled stage-2 patches dilute the supervised signal; a small unlabelled set might give a better latent",
        "Full pool (baseline): 12,571 patches = predicted adhesion (p≥0.5) ∪ FA4-labelled; ~1,360 labelled",
        "sub2k pool: every FA4-labelled patch of the arm + 2,000 random unlabelled patches from the same pool (seed 0)",
        "At least one patch is kept for every image, so the image-grouped 80/20 split (seed 42) is the same as the full-pool run (checked)",
        "Three label arms: B1+B2, B1 only, B2 only"], bullet_size=13)
    _bullet_box(s, Inches(6.8), Inches(1.3), Inches(6.0), Inches(5.4), "Held fixed", [
        "SupCon-AE: latent 32, projection 16, nl1 recon + SupCon (λ=0.5, τ=0.5), batch 256, 300 epochs, lr 1e-3, no early stopping",
        "Evaluation: logistic regression on latents, train-split fit, val-split score (balanced accuracy, 4 FA classes)",
        "CP and ilastik logreg on the same labelled patches / split shown as reference (they never see unlabelled patches, so the pool cannot change them)",
        "Caveat: one split, one seed per run; val n = 112–250"], bullet_size=13)


def results_slide(prs):
    s = _blank(prs); _slide_header(s, "Held-out balanced accuracy: full pool vs sub2k", "Logreg on AE latents; CP / ilastik on the same split for reference")
    rows = [["Label arm", "n val", "AE full", "AE sub2k", "Δ (sub2k − full)", "AE train full", "AE train sub2k", "CP", "ilastik", "same val patches"]]
    for arm in ARMS:
        f, k = get(arm, "latent", "full"), get(arm, "latent", "sub2k")
        rows.append([arm, int(k.n_val), f"{f.bal_acc_val:.3f}", f"{k.bal_acc_val:.3f}", f"{k.bal_acc_val - f.bal_acc_val:+.3f}",
                     f"{f.bal_acc_train:.3f}", f"{k.bal_acc_train:.3f}", f"{get(arm, 'cp', 'n/a').bal_acc_val:.3f}",
                     f"{get(arm, 'ilastik', 'n/a').bal_acc_val:.3f}", "yes" if SPLIT[arm] else "NO"])
    table(s, rows, Inches(0.4), Inches(1.3), Inches(12.5), [1.2, 0.7, 0.9, 0.9, 1.4, 1.1, 1.2, 0.8, 0.9, 1.3], row_h=0.5, size=12)
    _img(s, D / "summary.png", Inches(2.6), Inches(3.9), height=Inches(3.4))


def recall_slide(prs):
    s = _blank(prs); _slide_header(s, "Per-class recall on the validation split", "AE latents; full pool → sub2k")
    rows = [["Label arm", "nascent", "f.complex", "f.adhesion", "fibrillar"]]
    for arm in ARMS:
        f, k = get(arm, "latent", "full"), get(arm, "latent", "sub2k")
        rows.append([arm] + [f"{f['rec_' + c]:.2f} → {k['rec_' + c]:.2f}" for c in ("nascent", "f.complex", "f.adhesion", "fibrillar")])
    table(s, rows, Inches(0.8), Inches(1.4), Inches(11.5), [1.4, 1, 1, 1, 1], row_h=0.55, size=14)
    _txt(s, "Small classes (fibrillar, and focal complex in B2) rest on very few validation patches; individual recalls move in steps of several points.",
         Inches(0.8), Inches(4.2), Inches(11.5), Inches(0.8), size_pt=13, color=C_GREY)


def cm_slide(prs, arm, run):
    s = _blank(prs); _slide_header(s, f"Confusion matrices, {arm} labels: full pool vs sub2k", "AE latents, logreg, val split, rows normalised")
    _img(s, D / f"cm_{run}.png", Inches(0.6), Inches(1.2), height=Inches(5.4))
    _img(s, D / f"cm_{run}_sub2k.png", Inches(7.0), Inches(1.2), height=Inches(5.4))
    f, k = get(arm, "latent", "full"), get(arm, "latent", "sub2k")
    _txt(s, f"full pool: {f.bal_acc_val:.3f}", Inches(0.6), Inches(6.7), Inches(6), Inches(0.35), size_pt=12, color=C_GREY)
    _txt(s, f"sub2k: {k.bal_acc_val:.3f}", Inches(7.0), Inches(6.7), Inches(6), Inches(0.35), size_pt=12, color=C_GREY)


def umap_slide(prs, arm, run):
    s = _blank(prs); _slide_header(s, f"UMAP of AE latents, {arm} labels: full pool vs sub2k", "Black-edge / split details as in the stage-2 deck; sub2k plot shows only the 2,000 sampled unlabelled patches")
    _img(s, U / f"umap_{run}.png", Inches(0.3), Inches(1.2), width=Inches(6.4))
    _img(s, U / f"umap_{run}_sub2k.png", Inches(6.7), Inches(1.2), width=Inches(6.4))


FEATS = {"cp": "CellProfiler features", "ilastik": "ilastik features"}


def feat_slide(prs, feat, arm, run):
    """Same layout as slide 5 of the stage-2 deck: UMAP (left) + val confusion matrix (right), for hand-crafted features."""
    v = pd.read_csv(U / f"val_metrics_{feat}.csv").set_index("run").loc[run]
    s = _blank(prs)
    _slide_header(s, f"{FEATS[feat]}: Stage-2 pool (p≥0.5) · {arm} FA4 labels",
                  f"pool 12,571 patches · val bal. acc {v.bal_acc_val:.3f} (train {v.bal_acc_train:.3f}) · n_val = {int(v.n_val)}")
    _img(s, U / f"umap_{feat}_{run}.png", Inches(0.4), Inches(1.15), height=Inches(5.9))
    _img(s, U / f"cm_{feat}_{run}.png", Inches(7.3), Inches(1.15), height=Inches(5.0))
    _txt(s, "Left: UMAP of standardised features (same pool and UMAP settings as the SupCon-AE slides; labelled coloured, others grey). "
            "Right: val-split confusion matrix, logreg on the features.",
         Inches(0.5), Inches(7.1), Inches(12.3), Inches(0.3), size_pt=10, color=C_GREY)


def takeaway_slide(prs):
    d = {a: get(a, "latent", "sub2k").bal_acc_val - get(a, "latent", "full").bal_acc_val for a in ARMS}
    better = [a for a in ARMS if d[a] > 0.03]; worse = [a for a in ARMS if d[a] < -0.03]
    if len(better) == len(ARMS): verdict = "sub2k is higher in all three arms (> +0.03): the large unlabelled pool plausibly hurts."
    elif len(worse) == len(ARMS): verdict = "sub2k is lower in all three arms (< −0.03): the unlabelled patches help."
    elif not better and not worse: verdict = "All differences are within ±0.03: no evidence the unlabelled pool size matters at this sample size."
    else: verdict = f"Mixed: sub2k higher in {better or 'none'}, lower in {worse or 'none'}; treat as noise unless it replicates."
    s = _blank(prs); _slide_header(s, "Takeaways and caveats", "Auto-summarised from val_metrics.csv; check against the numbers before quoting")
    _bullet_box(s, Inches(0.5), Inches(1.3), Inches(6.0), Inches(5.4), "What the results show", [
        verdict,
        "Δ balanced accuracy (sub2k − full): " + ", ".join(f"{a} {d[a]:+.3f}" for a in ARMS),
        "Reference: CP / ilastik on the same split: " + ", ".join(f"{a} {get(a, 'cp', 'n/a').bal_acc_val:.2f}/{get(a, 'ilastik', 'n/a').bal_acc_val:.2f}" for a in ARMS),
        "Whether the AE closes the gap to CP / ilastik is visible in the table on the results slide"], bullet_size=13)
    _bullet_box(s, Inches(6.8), Inches(1.3), Inches(6.0), Inches(5.4), "Caveats", [
        "One 80/20 image-grouped split and one training seed per run; AE run-to-run variance is not measured, and balanced-accuracy differences of a few points are within it",
        "Val sets of 112–250 patches (±0.06 intervals in the earlier CV analysis)",
        "Labelled patches are a fixed set; only unlabelled patches change, but with fewer total patches there are fewer steps per epoch at batch 256",
        "To make this decisive: repeat with 3+ seeds and image-grouped CV, and try 500 / 5,000 unlabelled"], bullet_size=13)


def section_slide(prs):
    s = _blank(prs)
    bg = s.shapes.add_shape(1, 0, 0, SW, SH); bg.fill.solid(); bg.fill.fore_color.rgb = C_HEAD; bg.line.fill.background()
    _txt(s, "Addendum: sub2k test", Inches(0.8), Inches(2.4), Inches(11.5), Inches(1.0), bold=True, size_pt=36, color=C_WHITE)
    _txt(s, "Stage-2 SupCon-AE trained on all labelled patches + 2,000 random unlabelled patches (vs the full 12,571 pool)",
         Inches(0.8), Inches(3.5), Inches(11.5), Inches(0.8), size_pt=18, color=RGBColor(0xCA, 0xDC, 0xFC))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--append-to", help="existing .pptx to extend with the sub2k section")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.append_to:
        from pptx import Presentation
        prs = Presentation(a.append_to); section_slide(prs); design_slide(prs)
    else:
        prs = _prs(); title_slide(prs); design_slide(prs)
    results_slide(prs); recall_slide(prs)
    for arm, run in ARMS.items():
        cm_slide(prs, arm, run)
    for arm, run in ARMS.items():
        umap_slide(prs, arm, run)
    for feat in FEATS:
        for arm, run in ARMS.items():
            feat_slide(prs, feat, arm, run)
    takeaway_slide(prs)
    prs.save(a.out); print("saved", a.out, len(prs.slides), "slides")


if __name__ == "__main__":
    main()
