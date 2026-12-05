# Gerbin ACTN2 cardiomyocytes and released annotations

This companion downloader targets the separate Allen/Gerbin cardiomyocyte
dataset, not the general hiPSC ACTN1/alpha-actinin line.

Dataset: https://app.quilt.bio/b/allencell/packages/aics/integrated_transcriptomics_structural_organization_hipsc_cm

Paper: Gerbin et al. (2021), Cell states beyond transcriptomics: Integrating
structural organization and gene expression in hiPSC-derived cardiomyocytes.
https://doi.org/10.1016/j.cels.2021.05.001

## Requirements

Python 3.10+ and curl. No pip packages, AWS account, or Quilt installation needed.
All transfers use public HTTPS. The script does not modify or project images.

## Download the released training annotations first

```bash
python download_gerbin_actn2.py \
  --output /run/media/lding/fastdata/gerbin_actn2 \
  --annotations-only --download
```

This downloads the matching training TIFF (about 111 MB), five small compressed
coordinate files, their metadata/README, and the separate expert-score CSVs.
It also creates `annotations/annotation_points.csv` and
`annotations/annotation_counts.json`. The original files are retained unchanged.
To preview without downloading the images, replace `--download` with `--plan`.

The five human-labeled pattern classes, in the released training-code order:

| Class ID | Class |
|---:|---|
| 0 | Diffuse/other |
| 1 | Fibers |
| 2 | Disorganized puncta |
| 3 | Organized puncta |
| 4 | Organized Z-disks |

Checked directly against the released files on November 20, 2026: the training
TIFF is uint16 with shape (18, 1736, 1776), an 18-image collection. The five files
contain 596, 727, 688, 906 and 572 coordinate rows respectively (3,489 total).
These counts describe annotated patch centers, not independent cells or
independent mouse clicks. All coordinates were checked against image bounds.

These are sparse annotation coordinates, not dense pixel segmentation masks.
The released loader treats each coordinate row as (image index, row, column),
converts the values to integers, and extracts a 96x96 crop. It also normalizes
each crop by its maximum. This downloader only exposes the coordinates; it does
not crop, normalize, or assign unlabeled pixels to background. Decimal
coordinates are preserved in the converted CSV.

The training TIFF is an image collection referenced by those coordinates. Its
first dimension should not automatically be interpreted as biological Z, and
the labels are not attached to all newly sampled raw fields. The paper describes
six output categories including background; the released manual coordinate
files cover the five structure categories above.

The separate `expert_scores/` tables contain whole-cell scores. They are not
additional local patch labels. Likewise, automated class-area fractions in
`live_metadata.csv` are model outputs, not manual ground truth.

Source code documenting the coordinates and 96x96 crop:
https://github.com/AllenCellModeling/fish_morphology_code/blob/master/fish_morphology_code/processing/structure_organization/local_organization/train/functions.py
https://github.com/AllenCellModeling/fish_morphology_code/blob/master/fish_morphology_code/processing/structure_organization/local_organization/train/model_training.py

## Preview 20 live ACTN2-GFP fields

```bash
python download_gerbin_actn2.py \
  --output /run/media/lding/fastdata/gerbin_actn2 \
  --count 20 --annotations --plan
```

The script downloads a roughly 17-MB metadata table, deduplicates cells to fields,
and samples distinct raw FOVs across recorded cell ages and plates with seed 42.
The available ages are days 18, 19, 25, 26, 32 and 33. Twenty fields yield
4, 4, 3, 3, 3, 3 fields respectively. This is coverage-oriented sampling,
not uniform random sampling across every cell. Cell-level quality flags remain
in the full metadata; fields are not preselected for attractive morphology.

The metadata's `FOV` column points to the structure channel (C3 in the live
release). The script uses this explicit path, rather than the six-channel mapping
in the general raw-image README, which does not match these four-channel live
files. It downloads the original single-channel GFP TIFF and accompanying XML
for each field; other raw channels are not downloaded.

The checked default 20-field selection plus training annotations/expert-score
files totals 6.283 GB, in addition to the small metadata download. All 40 selected
raw TIFF/XML URLs passed availability checks. The annotation download was tested
end to end; the full 20-stack download was not performed here.

Selection is saved in `selection.json` and `selected_fovs.csv`, including FOV IDs,
age, plate, well, date and source path. Reruns reuse it. Use a different output
folder if changing `--count` or `--seed`.

## Download those 20 fields

```bash
python download_gerbin_actn2.py \
  --output /run/media/lding/fastdata/gerbin_actn2 \
  --count 20 --annotations --download
```

GFP stacks are saved under `gfp/PLATE/`. The XML sidecars describe the original
multichannel acquisition, including channels that were not downloaded. The
original TIFFs and XML are preserved byte for byte. The script performs no
axis rewriting, filtering, projection or intensity rescaling.

The 20 raw fields are independent of the supplied training image collection.
Do not assume the training annotations can be overlaid on a sampled raw stack.
No cell-mask download is implemented in this companion script.

## Resume and integrity

Rerun the same command after an interruption. Curl resumes `.part` files.
Completed files are skipped when source identity and byte size match their
receipts. Add `--verify-checksums` to recheck local SHA-256 values. Single-part
S3 ETags are checked as MD5; multipart ETags are not used as content checksums.
All downloaded files receive a local SHA-256 receipt. Unverified existing files
are reported instead of overwritten. Failed files are listed in `run_report.json`.
Do not run multiple copies into the same output folder simultaneously.

For a small raw-image trial, use `--count 1` with a separate output folder.
For label-efficiency experiments, split by source image/cell or experiment,
not by neighboring annotated patches. The supplied training code uses a random
patch split; that does not establish generalization to unseen source images.

Allen usage terms: https://www.allencell.org/terms-of-use.html
