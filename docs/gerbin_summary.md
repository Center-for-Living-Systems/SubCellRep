# Gerbin cardiomyocyte dataset: summary of what we have and what we tried

Updated 13 December 2026. Detail and scripts: `data_prep/gerbin/Gerbin_dataset_why_and_how.md` (sections cited below as §n), `data_prep/gerbin/`.
Figures/results on disk: `/home/lding/lding/data/gerbin_actn2/` (`cnn_repro/`, `feature_methods/`, `patch_inspection/`, `gerbin_patch_classifier_results.pptx`).

## 1. Why this dataset

Gerbin et al. (2021), *Cell states beyond transcriptomics: Integrating structural organization and gene expression in hiPSC-derived cardiomyocytes*, Cell Systems 12(6):670-687, [doi:10.1016/j.cels.2021.05.001](https://doi.org/10.1016/j.cels.2021.05.001).

It is a second test of the patch-based workflow on a different subcellular structure (sarcomeres, GFP-tagged alpha-actinin-2) instead of focal adhesions. The question is whether local patterns can be classified with few labels and summarised as a per-cell composition. It is an extension of our benchmark, not a new biological claim.

## 2. Dataset

Public Quilt package `aics/integrated_transcriptomics_structural_organization_hipsc_cm` (pinned manifest version recorded by the download script).

| Item | Content |
|---|---|
| FOVs | 2,911 total: 1,215 FISH FOVs (12,941 cells) + 1,696 live-imaging FOVs (18,045 cells) |
| Cell-level expert scores | 6,677 cells (organization score; not local-pattern labels) |
| 2D FISH TIFFs | OME-TIFF, CYX, (10, 1736, 1776), uint16. Channels: bf, 488 (alpha-actinin-2), 561, 638, nuc, seg488/561/638, backmask, **cell** (index 9, integer cell labels) |
| Subsets | `2d_segmented_fields_fish_1..4` (7.96 / 69.06 / 2.47 / 19.61 GB), release subdivisions only, not train/test splits |
| Raw images | 4.35 TB, not needed |

Pilot (§10): 5 FISH-1 FOVs downloaded and checked. Masks are contiguous per-FOV labels and look aligned (visual check only). Caveats:
- All five FOVs come from one plate and day, so they are not representative.
- Not every cell is labelled.
- `backmask` is undocumented and not a usable background mask.
- No physical pixel size is in the files.
- The pilot FOVs have no expert scores.

## 3. Annotations (local-pattern labels)

From `actn2_pattern_ml_classifier_train` (108 MB, §11):

- **Images:** one multi-page TIFF with 18 pages (1736×1776), which we treat as `image_index` 0–17. The README lists the source FOV dates as 2019-05-28, 06-04, 06-10 (typed `20910610` in the README), 06-11, 06-18, 06-20 and 06-25. No cell masks come with these 18 images, and none is byte-identical to the five pilot FOVs.
- **Points:** 3,489 point coordinates (row, column; decimals), five classes:

| Class | Points |
|---|---:|
| diffuse/other | 596 |
| fibers | 727 |
| disorganized puncta | 688 |
| organized puncta | 906 |
| organized Z-disks | 572 |

- Points per image range from 50 to 487. Overlays on three images confirm row = y, column = x, and that page *i* is `image_index` *i*.
- **The labels are local, sparse and dense in clusters** (§13). The median nearest-neighbour distance is 18 px, so 96×96 windows overlap heavily. The union of windows covers only 5–37% of each image. There is **no empty/background class**: only 32 of 3,489 points sit in dim areas.
- Because neighbouring points are not independent, we split by image as well as by point.

## 4. Paper results

**Verified from the sources we could open**
- Abstract: more than 30,000 individual hiPSC-derived cardiomyocytes quantified for subcellular organization and gene expression. The two metrics are "heterogeneous and often uncorrelated". The abstract names MYH7 (beta-myosin heavy chain) as one gene whose mRNA abundance correlates with organization.
- Release README: the counts in §2 above, and a per-cell structural feature set that includes `Frac_Area_*` fractions of cell area per pattern (including background) and expert organization scores.
- The authors' code (`AllenCellModeling/fish_morphology_code`; read, not run, §12–13):
  - Classifier: pretrained ResNet18 with a 4-layer FC head, 5 outputs and no background class.
  - Input: 96×96 crops on the annotation points, each divided by its own maximum.
  - Training: SGD at lr 1e-5 for 750 epochs, random 80/20 patch split.
  - Inference: the window slides at stride 8 and is averaged over four views. Background is then removed by a classical step: vesselness segmentation of the structure plus a 64×64-block rule.

**Not obtained: the paper's classifier accuracy and the full results.** The Elsevier page and the bioRxiv full text (10.1101/2020.05.26.081083) could not be fetched. We therefore have **no published accuracy, confusion matrix, expert-score agreement, FISH gene list or per-condition cell counts**, and we cannot say whether our 0.96 matches the paper. To fill this in, save the PDF into the project (or paste the Methods and the classifier-validation part of the Results) and the section can be completed.

## 5. Our tests with the CNN (§12, §14)

Reproduction of the paper's classifier setup with **EfficientNet-B0** (timm, ImageNet-pretrained) on the 3,489 patches.

Same as the paper:
- 96×96 crops, each divided by its own maximum
- mean/std normalisation, resized to 224
- flip/rotation augmentation
- random 80/20 patch split with `random_state=42`

Different from the paper:
- EfficientNet-B0 instead of ResNet18
- AdamW at lr 5e-4 with a cosine schedule, 60 epochs (paper: SGD at lr 1e-5, 750 epochs)
- no augmentation at validation
- one seed

| Split | Train / val | Accuracy | Balanced acc. |
|---|---|---|---|
| Random patch split (paper style) | 2,791 / 698 | 0.958 (rerun 0.966) | 0.961 (rerun 0.968) |
| Whole-image held out (images 0, 1, 5, 8) | 2,532 / 957 | 0.725 (rerun 0.729) | 0.725 (rerun 0.740) |

The reruns were made to save the weights. Run-to-run noise is about 1 point even with the same seed.

Findings:
- The random patch split is about 23 points more optimistic than held-out images. Training loss is about 0.002 in both runs, so the model memorises its training patches, and patches from the same image appear in both train and validation under the random split. **The 0.96 figure is not a generalisation estimate.**
- On held-out images, fibers (recall 0.94) and organized Z-disks (0.91) transfer best. Diffuse/other (0.53) and disorganized puncta (0.54) are worst. Disorganized puncta is mostly mistaken for organized puncta.
- The image split is one split with four validation images and one seed, so it is noisy, and its validation class mix differs from training.
- **Full-image map (§15):** the network has no background class, so it paints empty areas with confident labels. On image 1, 97% of windows in the empty region are called organized puncta at mean top probability 0.97. A background or foreground gate is needed before per-cell composition means anything. We used a proxy mask, not the authors' segmentation.

## 6. Our attempt with CP, ilastik (IL) and SupCon-AE (§14)

Same patches, same two splits and same per-crop-max normalisation as the CNN. All feature methods are followed by the repo's LightGBM settings from `eval_le_b1b2_handcrafted.py`.

- **CP:** 50 intensity and Haralick features (`extract_cp_features.py`).
- **IL:** 80 ilastik-style filter-bank statistics (`extract_ilastik_features.py`). Its scales were chosen for 32 px FA patches.
- **SupCon-AE:** the 32-d latent of a ContrastiveAE trained from scratch on each split's labelled training patches (32×32 crops, `le_b2_supcon` values, 300 epochs instead of 500, final epoch used).
- CP and IL were run on the native 96×96 crop and on a 32×32 downsized crop. SupCon-AE used 32×32.

Validation accuracy / balanced accuracy, one run each:

| Method | Random patch split | Whole-image split |
|---|---|---|
| CP, 96×96 | 0.764 / 0.764 | 0.416 / 0.469 |
| CP, 32×32 | 0.696 / 0.696 | 0.423 / 0.463 |
| IL, 96×96 | 0.774 / 0.776 | 0.557 / 0.589 |
| IL, 32×32 | 0.739 / 0.741 | 0.572 / 0.596 |
| SupCon-AE, 32×32 | 0.682 / 0.682 | 0.515 / 0.552 |
| EfficientNet-B0 (rerun) | 0.966 / 0.968 | 0.729 / 0.740 |

Per-class recall on the whole-image split (diffuse/other, fibers, disorganized puncta, organized puncta, organized Z-disks):
- IL 96: 0.42, 0.79, 0.53, 0.63, 0.57
- SupCon-AE: 0.38, 0.76, 0.47, 0.62, 0.52
- CP 96: 0.40, 0.71, 0.36, 0.52, 0.35
- CNN: 0.52, 0.97, 0.54, 0.80, 0.89

Readings:
- The end-to-end CNN is clearly best on both splits. On held-out images it leads IL by about 0.16 accuracy.
- Every method loses accuracy on held-out images: CP −0.35, IL −0.17 to −0.22, SupCon-AE −0.17, CNN −0.24. CP drops most.
- IL is the best feature method. SupCon-AE sits between CP and IL on held-out images and below both on the random split, so it is **not better than hand-crafted features here**.
- This is **not the usual SupCon-AE test.** It saw only the labelled training patches (14–18 images) and no unlabelled patches, which is where it is strongest on FA. The CP/IL/SupCon comparison used default settings, with no tuning for sarcomeres.
- This differs from the FA benchmark (`le_benchmark_overview.md`), where CP/IL are strongest at low budgets and SupCon-AE catches up with more labels. Whether that carries over needs the label-budget curve below.

### 6b. Scale test: native center 32×32 (`eval_gerbin_center32.py`)

Prompted by the thought that 96×96 windows are too coarse for 32 px-scale methods. The middle 32×32 pixels of each crop are kept at native resolution (no resampling) and divided by their own maximum. Everything else is unchanged.

| Method | Random patch split | Whole-image split |
|---|---|---|
| CP, center 32 | 0.629 / 0.627 | 0.519 / 0.531 |
| IL, center 32 | 0.686 / 0.687 | 0.659 / 0.670 |
| SupCon-AE, center 32 | 0.597 / 0.598 | 0.609 / 0.617 |

- On held-out images all three improve over the earlier runs (IL 0.56 to 0.66, SupCon-AE 0.52 to 0.61, CP 0.42 to 0.52), and IL is within 0.07 of the CNN (0.73).
- On the random split all three get worse (about −0.09 to −0.13), because context that helps when neighbouring patches share an image is discarded.
- Per-class recall on held-out images (diffuse/other, fibers, disorganized puncta, organized puncta, organized Z-disks): IL 0.42, 0.78, 0.72, 0.71, 0.71; SupCon-AE 0.35, 0.68, 0.69, 0.71, 0.65; CP 0.44, 0.48, 0.65, 0.65, 0.44.

### 6c. Context test: center tile plus its 8 neighbours (`eval_gerbin_3x3.py`)

Requested by the PI. The 96×96 crop is split exactly into nine native 32×32 tiles. Per-tile feature vectors are concatenated (CP 9×50, IL 9×80). SupCon-AE is trained on the center tile only (only the center has a label), then all nine tiles are encoded with that encoder (9×32). CP/IL tiles keep the 96×96 crop's normalisation, so relative brightness between tiles is preserved. "Ring mean" is the center vector plus the mean of the 8 neighbour vectors.

| Features | Random patch split | Whole-image split |
|---|---|---|
| CP center / 9 tiles / ring mean | 0.623 / 0.732 / 0.736 | 0.521 / 0.482 / 0.493 |
| IL center / 9 tiles / ring mean | 0.678 / 0.754 / 0.759 | 0.620 / 0.558 / 0.607 |
| SupCon-AE center / 9 tiles / ring mean | 0.606 / 0.612 / 0.612 | 0.602 / 0.600 / 0.606 |

(accuracy; balanced accuracy is within 0.03 of these, see `feature_methods_3x3/results.json`.)

- Random split: 9 tiles add 0.08–0.11 for CP and IL.
- Held-out images: 9 tiles are the same or worse than the center alone. A likely cause is overfitting a 450–720-d vector to 2,532 training patches (untested). Ring mean is the safest context feature but does not beat center-only on new images.
- SupCon-AE gets nothing from context, which is expected since it never trained on neighbours.
- The center-only baselines differ slightly from 6b (IL held-out 0.62 vs 0.66) because the center tile is not renormalised on its own maximum here, so normalisation matters about as much as context.
- Single run each, four validation images; differences of 0.02–0.06 on held-out images are within what we'd expect from split noise.

### 6d. What we can and cannot claim

Can claim:
- We reproduced the Allen local-pattern classifier setup on their released labels (EfficientNet-B0: 0.96 under the paper-style random split, 0.73 on held-out images).
- Our pipeline (patch extraction, CP / ilastik / SupCon-AE features, LightGBM, CNN) runs on this structure without modification beyond input size, so we can do similar work.
- A random patch split overstates performance by about 0.2.

Cannot claim:
- That SupCon-AE or any of our methods does better than the Allen approach. Best feature methods reach 0.60–0.66 on held-out images, below the CNN (0.73). SupCon-AE does not beat ilastik.
- That we match the paper: its accuracy is not yet checked.
- That neighbour context helps on new images.
- A SupCon-AE advantage test: its benefit on FA comes from unlabelled data, and the 18 labelled images give none.

## 7. Caveats and next steps

- One seed and one image split everywhere. Repeat with several grouped-by-image splits before quoting numbers.
- Per-crop-max normalisation removes absolute brightness, which handicaps CP intensity features. Raw crops were not tested.
- The labels have no empty class and cover only 5–37% of each image, so random patches from a whole image include many the labels never represented.
- Next steps:
  1. Get the paper PDF and fill in §4.
  2. Run label-budget curves with SupCon-AE pretrained on unlabelled patches from the 5 pilot FISH FOVs, which have cell masks, against CP and IL. This is the only experiment that can show a benefit of our approach.
  3. Add an explicit background class or gate.
  4. Extract per-cell composition on the masked FOVs and compare with `Frac_Area_*`, after matching class definitions and denominators.
  5. Find the pixel size to settle the patch size.
  6. Train SupCon-AE on all nine tiles with the center's label so it can use context; run the center-32 and 3×3 comparisons over several grouped-by-image splits.
