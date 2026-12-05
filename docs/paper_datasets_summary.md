# Datasets used in the paper

Draft summary (2026-11-19). Items marked **[confirm]** are not recorded anywhere in the repo or on disk and need a human answer. Counts were taken from files on this workstation unless a source is cited.

## Overview

| Tag | Short name | What | Role | Raw files |
|---|---|---|---|---|
| DS1 | vinc | Vinculin (rb647) + paxillin (m568) experiment, 2025-03-11 | Main training and label-efficiency benchmark set | 91 CZI (50 control, 41 Ycomp) |
| DS2 | pfak | pFAK (rb647) + paxillin (m568), 2025-07-20 | Second benchmark set; external test | 12 CZI (one unlabeled folder `072025`) |
| DS3 | ppax | pPaxillin-Y118 (rb647) + paxillin (m568), 2025-07-21 | Third benchmark set; external test | 21 CZI (10 control, 11 Y-comp) |
| DS4 | nih3t3 | NIH3T3 cell line, vinculin (rb647) + paxillin (m555), 2026-02-27 | External test on a different cell line | 30 CZI (16 control, 14 YCompound) |
| Ernest MT | microtubule | U2OS DMSO beta-tubulin + acetylated tubulin, ND2 | Cross-structure application (microtubules) | 6 ND2 -> 375 TIFF series |
| Ernest Airyscan | airyscan | U2OS Airyscan CZI: paxillin/pFAK/pPax118 and tubulin/acetylated tubulin | Higher-resolution, new-marker data | 139 CZI |
| Allen | allen_data, allen_mito_er | Public Allen Cell FOVs (5 structures x 20; mito and ER extended to 40), plus single-cell 2D prep | Public cross-structure validation; current focus mito and ER | 100 + 40 new FOVs |

DS1-DS4 share the labelling and patch pipeline: 32x32 px patches, minimum inter-patch spacing 10 px (`mr10`), CIO intensity normalisation. Raw CZI files are under `/home/lding/lding/fa_data_analysis/fa_data/`; cluster copies are under `/net/projects/CLS/lding/data/fa_data_analysis`.

---

## DS1-DS4: focal-adhesion (paxillin-family) datasets

All four are fixed-cell, multichannel CZI experiments with a control condition and a Y-compound (`ycomp`) condition. The common panel is eGFP-zyxin (488), phalloidin (405), a rabbit-antibody target (647) and paxillin (568, or 555 for DS4). Channel 0 is the 647 target (vinculin, pFAK or pPax118) in `pack_data_h5.py` (`_CZI_CH`).

### DS1 (vinc), 2025-03-11
- Folder: `other_paxillin/20250311_eGFPZyxin488_Phalloidin405_Vinculin(rb)647_paxillin(m)568` plus `031125data` (91 CZI, which looks like the same experiment, so the relationship needs checking **[confirm]**).
- ~14k control + ~13k ycomp patches (ch0 = vinculin).
- Used for: SupCon-AE training, the label-efficiency (LE) benchmark, actin/zyxin patch clustering (ch3, ch2), and the generalisation experiments (train on DS1 only vs DS1+DS3).
- Annotations: B2 (Annabel, Aug 2026): 1,224 patches (770 no-adhesion, 454 adhesion), 18 images. B1 (Margaret, ~Jun 2026): 327 patches, a matched subset of the B2 images. B12 = B1+B2 merged, ~2,428 patches after dropping 53 conflicts, with B2 taking priority.

### DS2 (pfak), 2025-07-20
- ch0 = pFAK. ~7k control + ~1.4k ycomp patches.
- Raw folder is a single unlabeled folder (12 CZI), so the control/ycomp split is not visible in the folder names **[confirm]**.
- Annotations: B2, 244 patches, 8 images; B12 labels on the pFAK channel.
- Used for: LE benchmark (series 3), external test set.

### DS3 (ppax), 2025-07-21
- ch0 = pPaxillin-Y118. Control + ycomp (10 + 11 CZI).
- Used for: LE B2 SupCon benchmark (`config/le_b2_supcon/*_ds3_*`), DS1+DS3 balanced training, CP feature distribution comparison, external test.
- Older scripts call this "newdata".

### DS4 (nih3t3), 2026-02-27
- Different cell line (NIH3T3), vinculin (rb647) + paxillin (m555). Control + YCompound (16 + 14 CZI).
- Used only as an external, never-trained-on test of cell-line generalisation (the repo calls it "truly new, different cell line"). Also in the dataset-combination sweeps (15 combinations of DS1-4).

### Open points for DS1-DS4
- **[confirm]** Cell line for DS1-DS3 (DS4 is NIH3T3). The Ernest data is U2OS, so is DS1-DS3 U2OS too?
- **[confirm]** What "Y-compound" is, so the paper can state the drug and dose.
- **[confirm]** The DS1 relationship to `031125data`, and the DS2 condition split.
- Dataset descriptions in `scripts/make_generalizability_pptx.py` (for example "FAK cell line" for DS2) are loose and should not be copied into the paper.

---

## Ernest microtubule data

- Location: `/home/lding/lding/data/Ernest/microtubule/`
- Contents: 6 ND2 files (~0.8 GB each): `U2OS_DMSO_AcTub_bTub_scan001/003/004` and `U2OS_DMSO_bTub_AcTub_scan001/002/003`. Exported to 375 TIFF series in `mt_tiff/`.
- Cells: U2OS, DMSO control. 3 channels per series: RFP / GFP / JF646 (per the PPT script). Channel order differs between the two file families (AcTub_bTub vs bTub_AcTub), so verify which channel is beta-tubulin in each **[confirm]**.
- Derived: `mt_patches/` (13,241 patches, 10,468 after filtering) and `mt_patches_mr80/` (6,647, 4,341 after filtering), with CP and ilastik features and clusters. Patches are from channel 1.
- Used for: showing the patch representation and clustering extends to microtubules (Fig. 1 and Fig. 4 panels).

## Ernest Airyscan data

- Location: `/home/lding/lding/data/Ernest/airyscan/` (139 CZI, ~5 GB). Not yet inspected beyond filenames.
- Format: Airyscan CZI, U2OS.

| Date | Subset | Files | Markers (per Ernest's notes) |
|---|---|---:|---|
| 2026-06-15 | `U2OS_pax_pFAK` | 20 (10 DMSO, 10 PF) | ch2 paxillin, ch3 pFAK |
| 2026-06-15 | `U2OS_pax_ppax118` | 10 (5 DMSO, 5 PF) | ch2 paxillin, ch3 pPax118 |
| 2026-06-17 | `U2OS_pax_pFAK` | 16 (8 DMSO, 8 PF) | same |
| 2026-06-17 | `U2OS_pax_ppax118` | 20 (10 DMSO, 10 PF) | same |
| 2026-06-25 | glutaraldehyde-fixed | 70 | ch2 tubulin, ch3 acetylated tubulin |
| 2026-06-25 | root, `U2OS_PFA_fixed_*` | 3 (PFA-fixed; the `PFA/` subfolder is empty) | same |

- Also one stray TIFF (`U2OS_glut_fixed_tub_ac_tub_cell01-1.tif`).
- **[confirm]** What "PF" is (the treatment), and whether channel numbering is 1-based.
- Still to do: read CZI metadata (channels, Z, pixel size, Airyscan processing state) for all files.
- Intended role: higher-resolution data and phospho/acetylation markers extending the pipeline beyond the standard confocal sets.

## Allen Cell public data

- Source: Allen Cell `aics/pipeline_integrated_cell` (public S3, no login). Terms: https://www.allencell.org/terms-of-use.html
- Selection: 100x FOVs, round-robin across shuffled plates and wells, seed 42. Not filtered by intensity or morphology. The selection is deterministic: a larger `--per-structure` with the same seed starts with the same FOVs.
- Each structure is a separate tagged cell line, FOVs are not independent replicates, and the data includes mitotic fields. Split by FOV or plate.

### Downloads on disk (`/home/lding/lding/data/`)

| Folder | Content | Status |
|---|---|---|
| `allen_data` | 5 structures x 20 FOVs (100 FOVs, 42 GB incl. originals, GFP stacks, whole-cell masks) | complete, 0 failures |
| `allen_mito_er` | mito + ER x 40 FOVs (34 GB). First 20 per structure are hard links to `allen_data`; 20 new each | complete, 0 failures |
| `allen_trial`, `allen_trial_singlecell`, `allen_trial_sc2` | 1-per-structure trial and test outputs | disposable |

| Structure | Gene | Cell line | FOVs in `allen_data` | Plates |
|---|---|---|---:|---:|
| Mitochondria | TOMM20 | AICS-11 | 20 | 20 |
| ER | SEC61B | AICS-10 | 20 | 13 |
| Actin | ACTB | AICS-16 | 20 | 10 |
| Microtubules | TUBA1B | AICS-12 | 20 | 20 |
| Focal adhesions | PXN | AICS-5 | 20 | 11 |

Per FOV: original 7-channel OME-TIFF (membrane, GFP and Hoechst each listed twice, plus brightfield), unscaled single-channel GFP Z stack (65-75 planes x 624 x 924, uint16, 0.108 x 0.108 x 0.29 um), and a 3D whole-cell instance mask. Downloader: `data_prep/download_allen_structures.py` (see `data_prep/README.md`). Always keep originals (no `--discard-originals`), because the single-cell prep needs the DNA and membrane channels.

### Single-cell 2D prep (`data_prep/make_single_cell_images.py`)

The FOVs contain several cells, so each catalogued cell is converted to one 2D multichannel image.

1. **Channels.** DNA, membrane and GFP indices come from the per-FOV metadata (`ChannelNumber405`, `ChannelNumber638`, `ChannelNumberStruct`) and are checked against the OME channel names.
2. **Normalisation.** Each channel is clipped to its 1st-99th percentile (over the whole 3D FOV) and rescaled to [0, 1], before any cropping.
3. **Crop and slab.** Crop to the 3D-mask bounding box (largest connected component only). Take 5 planes (about 1.45 um) chosen from the cell's own Z extent: `mid` (centred) for mito, ER and microtubules; `basal-mean` (centred on the GFP-mean peak among the bottom 10 mask planes) for actin and paxillin.
4. **Projection.** Mean over the planes where each pixel is inside this cell. Pixels in no slab plane of this cell are filled with the per-channel median of all FOV voxels belonging to no cell (`--fill zero` gives 0).
5. **Output.** One (C, Y, X) float32 OME-TIFF per cell, channels DNA, membrane, GFP, cell_mask (0/1), with a JSON sidecar (slab planes, source channels, percentile bounds, fill values) and `manifest.csv`. Cells touching the image edge or Z limits are flagged (none were in the runs so far); cells with fewer than 5 mask planes are skipped (none so far).

| Output folder | Settings | Cells |
|---|---|---:|
| `allen_singlecell` | all 5 structures, 20 FOVs each, **no normalisation, zero background** (older version of the script) | 342 (mito 73, ER 62, actin 69, microtubule 71, paxillin 67) |
| `allen_mito_er_singlecell` | mito + ER, 40 FOVs each, **1-99 normalisation, median background** (current script) | 268 |

### Findings and caveats

- Paxillin Z profile (29 cells, 8 FOVs): GFP focal contrast and membrane signal peak 2-4 planes above the mask's lowest plane, so the mask bottom is near the true basal plane. The PXN signal is weak and diffuse, and basal slabs showed no clear adhesions in the FOVs inspected. The contrast metric can reward noise, so paxillin currently uses the actin rule (GFP mean). Not validated across many FOVs.
- Actin: GFP mean peaks at the bottom (planes 2-5) in most cells; the contrast metric peaks near the top (apical cortex), so it is unreliable for actin.
- A 2D projection looks very different from the 3D data, and the user is focusing on mito and ER. The slab rule for those is still the mid-cell slab; a thicker or basal slab has not been tried.
- A mito cell mask contains a small blob connected in 3D that survives the largest-component filter.
- The 1-99 stretch magnifies noise in the narrow-range DNA channel outside the nucleus.
- Pixel size (0.108 um/px) has not been matched to the DS1-DS4 data.
- For later 2D patch classification, split train/validation by FOV or plate, not neighbouring patches.
