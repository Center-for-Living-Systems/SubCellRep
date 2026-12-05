# Gerbin cardiomyocyte dataset: why we want it and how to download it

Prepared for the FA / SubCellRep project · 20 November 2026

## 1. Purpose

Use the Gerbin cardiomyocyte dataset as an additional test of our patch-based representation workflow beyond focal adhesions. The immediate question is whether local structural patterns can be represented and classified efficiently, then summarized as a composition for each cell.

This is a proposed extension of our benchmark, not a claim that the dataset will establish a new biological finding. Gerbin et al. already connect local sarcomere patterns, cell organization, and gene expression. Our emphasis would be the practical performance of the workflow: feature choice, annotation budget, number of training images, and generalization.

**Paper:** Gerbin et al. (2021), *Cell states beyond transcriptomics: Integrating structural organization and gene expression in hiPSC-derived cardiomyocytes*. [Cell Systems, DOI: 10.1016/j.cels.2021.05.001](https://doi.org/10.1016/j.cels.2021.05.001).

## 2. Why this dataset fits

- **A different subcellular structure:** GFP-tagged alpha-actinin-2 reveals sarcomere organization, providing a useful extension beyond FA morphology.
- **Images and cell masks are available together:** We can extract patches within identified cells and aggregate predictions without first developing a new cell-segmentation pipeline.
- **Existing local-pattern annotations:** The release includes annotated coordinates for diffuse/other, fibers, disorganized puncta, organized puncta, and organized Z-disks. These may help define a benchmark after inspecting their format and coverage.
- **A cell-level comparison:** Released structural features include fractions of cell area assigned to different patterns, providing a reference for composition analysis.

The shared Allen origin is useful context, but does not make this interchangeable with other Allen datasets. Use this paper's specific package, rather than a generic Allen hiPSC or mitochondria download.

## 3. What is available, and where are the masks?

The public release README describes 2,911 fields of view (FOVs): 1,215 FISH FOVs containing 12,941 cells, and 1,696 live-imaging FOVs containing 18,045 cells. It also lists expert organization scores for 6,677 cells. **These cell-level scores are different from local-pattern training annotations.**

**Confirmed: the FISH 2D image files contain a cell-mask channel.** These are multichannel TIFFs with intensity projections and segmentation channels bundled together. They are processed 2D data, not the original 3D acquisitions.

The channel definition verified for `2d_segmented_fields_fish_1` is:

| Zero-based index | Released name | Meaning / use |
| --- | --- | --- |
| 0 | `bf` | Brightfield |
| 1 | `488` | GFP / alpha-actinin-2 structure channel |
| 2 | `561` | FISH fluorescence channel |
| 3 | `638` | FISH fluorescence channel |
| 4 | `nuc` | Nuclear fluorescence |
| 5–7 | `seg488`, `seg561`, `seg638` | Derived segmentation channels |
| 8 | `backmask` | Background mask |
| 9 | `cell` | Cell segmentation labels |

Read each subset's own `supporting_files/channel_defs.json`; do not assume this mapping applies to the live data or every other Allen release. Inspect the TIFF axes before extracting channel 9.

The structural-feature documentation identifies `napariCell_ObjectNumber` as the segmentation label within an FOV, and `CellId` as an identifier incorporating the FOV and cell label. Preserve both FOV identity and object label when joining images to measurements.

## 4. What to download first

Start with metadata and **5–10 non-autocontrasted FISH 2D FOVs** to check images, masks, and patch scale. This is a technical pilot, not a statistically representative benchmark.

Sizes below are approximate decimal GB, summed from the public package manifest checked on 20 November 2026. They include each folder's supporting files.

| Package folder | Size | Priority / purpose |
| --- | ---: | --- |
| `2d_segmented_fields_fish_1` | 7.96 GB | Recommended starting pool; images plus cell masks |
| `2d_segmented_fields_fish_2` | 69.06 GB | Later expansion |
| `2d_segmented_fields_fish_3` | 2.47 GB | Smaller complete subset; inspect its experimental composition |
| `2d_segmented_fields_fish_4` | 19.61 GB | Later expansion |
| `actn2_pattern_ml_classifier_train` | 0.111 GB | Local-pattern annotation coordinates and training image |
| `manual_expert_scores` | 0.002 GB | Cell-level expert organization scores |
| `revised_manuscript_plots` | 0.016 GB | Processed table used for revised manuscript plots |
| `automated_local_and_global_structure_fish_1` | 47.06 GB | Derived local/global results; inspect tables before downloading all result images |
| `raw_images` | 4,348.44 GB (~4.35 TB) | Original acquisitions; unnecessary for the first 2D pilot |

The four `2d_autocontrasted_fields_and_single_cells_fish_*` folders are convenient for visual inspection. Their documentation says contrast adjustment is intended for visualization, not downstream quantitative analysis. Prefer the non-autocontrasted 2D files for an intensity/texture benchmark.

The `fish_1` through `fish_4` folder names are release subdivisions, not predefined train/test splits.

## 5. How to download

### Option A: select files in the public catalog

Open the [Gerbin public Quilt package](https://open.quiltdata.com/b/allencell/packages/aics/integrated_transcriptomics_structural_organization_hipsc_cm).

1. Read the package README.
2. Open `2d_segmented_fields_fish_1`.
3. Download its `metadata.csv`, `README.md`, and `supporting_files/channel_defs.json`.
4. Open `2D_fov_tiff_path` and download a few TIFFs.
5. Keep the package-relative folder structure so metadata paths remain usable.

The release README describes a **DOWNLOAD FILE** control for individual files and a **CODE** tab for folder-level download examples. The catalog UI was not tested interactively for this guide.

### Option B: repeatable download over public HTTPS

The script below uses Python's standard library and the public package manifest. It requires no AWS account or credentials. It downloads the root README, the selected subset's metadata and support files, and the first five TIFFs in sorted manifest order.

Save the block as `download_gerbin_pilot.py` and run:

```bash
python3 download_gerbin_pilot.py
```

This is a pinned release. Keep the manifest and checksum information with the data. Existing complete files are verified and skipped; interrupted files are downloaded again to a temporary `.part` file before replacement.

```python
import hashlib
import json
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path("gerbin_pilot")
SUBSET = "2d_segmented_fields_fish_1"
N_FOV = 5
VERSION = "82a1b930d227daafb339e546d8aa578b07fe81fc38518d74a1d3827952091222"
BASE = "https://allencell.s3.amazonaws.com"
ROOT.mkdir(parents=True, exist_ok=True)

manifest_path = ROOT / ("package_" + VERSION + ".jsonl")
if not manifest_path.exists():
    part = manifest_path.with_suffix(".part")
    with urllib.request.urlopen(BASE + "/.quilt/packages/" + VERSION,
                                timeout=120) as src, part.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    part.replace(manifest_path)

with manifest_path.open() as handle:
    entries = [json.loads(line) for line in handle if line.strip()]
entries = [entry for entry in entries if "logical_key" in entry]

support_keys = {
    "README.md",
    SUBSET + "/README.md",
    SUBSET + "/metadata.csv",
    SUBSET + "/supporting_files/channel_defs.json",
}
images = sorted(
    (entry for entry in entries
     if entry["logical_key"].startswith(SUBSET + "/2D_fov_tiff_path/")
     and entry["logical_key"].lower().endswith((".tif", ".tiff"))),
    key=lambda entry: entry["logical_key"],
)[:N_FOV]
selected = [entry for entry in entries
            if entry["logical_key"] in support_keys] + images

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

for entry in selected:
    key = entry["logical_key"]
    rel = Path(key)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Unsafe package path: " + key)
    target = ROOT / rel
    expected = entry["hash"]
    if expected["type"].upper() != "SHA256":
        raise ValueError("Unexpected checksum type")
    if (target.exists() and target.stat().st_size == entry["size"]
            and digest(target) == expected["value"]):
        print("Verified, skipping:", key)
        continue

    source = urllib.parse.urlsplit(entry["physical_keys"][0])
    if source.scheme != "s3" or source.netloc != "allencell":
        raise ValueError("Unexpected source location")
    url = BASE + urllib.parse.quote(source.path, safe="/%")
    if source.query:
        url += "?" + source.query
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    print("Downloading:", key)
    with urllib.request.urlopen(url, timeout=120) as src, part.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    if part.stat().st_size != entry["size"] or digest(part) != expected["value"]:
        raise ValueError("Download verification failed: " + key)
    part.replace(target)

(ROOT / "download_selection.json").write_text(
    json.dumps(selected, indent=2) + "\n"
)
print("Finished:", ROOT.resolve())
```

The manifest itself is about 34.5 MB. Increase `N_FOV` only after checking the pilot. For a representative benchmark, choose FOVs using experimental metadata instead of keeping the first files alphabetically.

The original repository also has Quilt-based download helpers, but several default to `allencell-internal-quilt`. Use the **public** package linked above, not those internal defaults.

## 6. How to load and check the data

Open one TIFF in Fiji or napari with a TIFF/OME-aware reader. Before batch extraction:

1. Confirm the channel dimension and image shape; do not infer axes from array shape alone.
2. Display the alpha-actinin-2 channel with the cell-label mask overlaid.
3. Confirm that cell-mask pixels carry discrete object IDs, and identify the background value.
4. Check alignment, boundary quality, and whether neighboring cells are separated adequately.
5. Match the FOV to `metadata.csv`. The `2D_fov_tiff_path` column is relative to that subset; `original_fov_location` is an Allen internal acquisition path, not a download URL.
6. Check physical pixel size and the projection method before deciding whether 32×32 pixels is an appropriate sarcomere patch size.

For each selected cell, use equality to its object label to obtain a binary mask. Do not merge all positive labels into one cell. Preserve the original label image.

Suggested patch records: subset, FOV ID, cell label, cell ID when available, patch center, patch size, physical pixel size, mask coverage, annotation, and split assignment.

## 7. How we would use it in SubCellRep

**First milestone:** demonstrate image–mask pairing, extract representative patches, and make a per-cell composition plot.

A proposed sequence:

1. Inspect local-pattern annotations and agree on patch-label definitions. Coordinate annotations do not automatically define labels for every surrounding crop.
2. Define a fixed test population using held-out FOVs; use independent experiments/batches for stronger generalization tests when metadata supports them.
3. Compare CP, Ilastik, and learned representations on the same patches and labels.
4. Vary labeled-patch budget and training-FOV budget separately.
5. Aggregate predicted patch states within each cell.

For uniformly sampled, equally weighted patches, a simple composition is the number assigned to each class divided by the total included patches in that cell. Record whether background is included. If sampling is biased or patch sizes differ, patch fractions are not automatically cell-area fractions.

Gerbin's released `Frac_Area_*` features describe cell-area fractions. Compare them with our results only after matching class definitions, sampling, and denominator. Their model-generated maps and COS values are useful references, but are not independent human ground truth.

Keep all patches from the same FOV in the same train/test group. For an inductive generalization benchmark, exclude held-out images from representation learning as well as classifier training. If unlabeled test images are used, explicitly describe that evaluation as transductive.

## 8. Transfer to a workstation or cluster, if needed

No upload to Allen is required. If downloading on one machine and analyzing on another, copy the pilot folder, including metadata, manifest, and selection record.

Example only—replace the SSH destination and path:

```bash
rsync -avh --partial --info=progress2 \
  gerbin_pilot/ USER@HOST:/PATH/TO/PROJECT/data/gerbin_pilot/
```

Run large transfers only through a host permitted by the institution's transfer policy. Do not delete the source until the destination has been verified against the saved SHA-256 checksums. Keep derived patches and results separate from the source TIFFs.

## 9. Verification and sources

**Checked for this guide:** the public package manifest, release README, FISH-1 channel definitions and metadata, annotation README, and structural-feature README. Folder sizes were calculated from manifest entries. The embedded download script was syntax-checked and successfully tested on the four small README/metadata/channel-definition files, including SHA-256 verification, with image downloads disabled. The complete image collection was not downloaded. The five-FOV pilot is recorded in section 10.

## 10. Pilot results: what actually worked (20 November 2026)

**Scripts in this repository** (`data_prep/gerbin/`):

- `download_gerbin_pilot.py` is the section 5 script with argparse added (`--root`, `--subset`, `--n-fov`). It is otherwise unchanged. The default root is `/home/lding/lding/data/gerbin_pilot`. It ran as written on Python 3.13, which provides `hashlib.file_digest` (3.11+). It needs no extra packages. Run: `python3 download_gerbin_pilot.py --n-fov 5`.
- `check_gerbin_pilot.py` checks axes, channel mapping and label sanity, and writes previews. It needs numpy, tifffile, matplotlib, scipy and scikit-image. Run: `python3 -I check_gerbin_pilot.py`.
- The existing `download_gerbin_actn2.py` is a different tool, for the live raw GFP stacks and the training annotations. It has no cell masks and is not the pilot downloader.

**Download.** The manifest (about 35 MB), the four support files and five TIFFs downloaded without errors, and every SHA-256 checked out. The five files are the first five in sorted manifest order. They are all from one plate/day (`5500000013`, 7 August 2019), so they are not representative. Output is in `/home/lding/lding/data/gerbin_pilot/`, with `download_selection.json` and the manifest kept alongside.

**Axes and channels.** All five TIFFs are OME-TIFF, `CYX`, shape (10, 1736, 1776), uint16. The channel count matches `channel_defs.json` (bf 0, 488 1, 561 2, 638 3, nuc 4, seg488–638 5–7, backmask 8, cell 9). The OME XML names the channels only `C:0`–`C:9`, so `channel_defs.json` is the only source of the mapping. The README says channels 0–4 are maximum-intensity projections and 5–9 are derived from them.

**Cell mask (channel 9).**

- Labels are integers, 0 is background, and they are contiguous 1..N within each FOV. N is 10, 16, 16, 12 and 10 for the five FOVs.
- Each label is a single connected component (no split labels).
- Label areas range from about 40,000 to 361,000 px, and 29–50% of each image is unlabelled.
- Not every cell in an FOV is labelled. In the previews, several nuclei fall outside every label (only 48–90% of bright nuclear pixels are inside a label). Per-cell aggregation therefore covers only the labelled cells, and the unlabelled area is not "background" in the biological sense.
- `metadata.csv` has only `fov_id`, `original_fov_location` and `2D_fov_tiff_path`. The `fov_id` values are 1106, 929, 937, 1042 and 1134.

**Alignment: checked visually, not by a quantitative test.** The preview overlays (`preview/*_preview.png`) and the full-resolution crops (`preview/zoom_boundary_check.png`) show the label boundaries following the cell edges, including along empty background. I judged the masks aligned with the 488 channel in all five FOVs. I also tried an in/out GFP contrast test, comparing contrast at zero shift with shifts of ±40 px. It did not discriminate: the best shift varied by FOV, because cells are large and the contrast changes little. Do not cite it as evidence. The zoom crop was made ad hoc and is not in the scripts. `check_summary.json` contains the per-FOV numbers.

**Not usable or unresolved.**

- `backmask` (channel 8) is 1 over about 82% of the image. It overlaps cell labels (0.92 inside cells, 0.60 outside) but is not their complement. Its meaning is undocumented, so do not use it as a background mask.
- `seg488` is all zero in the one FOV I inspected (the other four were not checked). `seg561` and `seg638` are 0/255.
- There is no physical pixel size. The TIFF resolution tag is a placeholder (1, 1) and the OME `Pixels` element has no `PhysicalSizeX`. Before choosing a patch size, find the pixel size in the paper or the Allen metadata (the 63× objective alone does not give it).
- The pilot FOVs have no expert scores or age/condition information. Selecting a representative set needs the other tables in the package.

**Next:** extract patches and per-cell masks from these five FOVs (equality with each label), then decide the patch size once the pixel size is known.

Primary sources:

- [Published paper](https://doi.org/10.1016/j.cels.2021.05.001)
- [Public data package](https://open.quiltdata.com/b/allencell/packages/aics/integrated_transcriptomics_structural_organization_hipsc_cm)
- [Release README](https://allencell.s3.amazonaws.com/aics/integrated_transcriptomics_structural_organization_hipsc_cm/README.md)
- [FISH-1 channel definitions](https://allencell.s3.amazonaws.com/aics/integrated_transcriptomics_structural_organization_hipsc_cm/2d_segmented_fields_fish_1/supporting_files/channel_defs.json)
- [Local classifier training annotations](https://allencell.s3.amazonaws.com/aics/integrated_transcriptomics_structural_organization_hipsc_cm/actn2_pattern_ml_classifier_train/README.md)
- [Local/global structural-feature definitions](https://allencell.s3.amazonaws.com/aics/integrated_transcriptomics_structural_organization_hipsc_cm/automated_local_and_global_structure_fish_1/README.md)
- [Authors' processing code](https://github.com/AllenCellModeling/fish_morphology_code)
- [Allen data download page](https://www.allencell.org/data-downloading.html)
- [Allen terms of use](https://www.allencell.org/terms-of-use.html)

The links above may follow the current release; the download script records the exact manifest version used.


## 11. Local-pattern annotations and their 18 training images (20 November 2026)

**Command that worked** (existing `download_gerbin_actn2.py`, 13/13 files, 108 MB, no errors):

```bash
python3 download_gerbin_actn2.py --output /home/lding/lding/data/gerbin_actn2 --annotations-only --download
```

The README's example path (`/run/media/lding/fastdata/gerbin_actn2`) does not exist on this machine, so the output went under `/home/lding/lding/data/`. The command also downloaded the expert-score CSVs (`expert_scores/`), which are cell-level scores and not local labels. The curl progress output is noisy but harmless.

**The "18 images" are one file.** `annotations/DataPath/9e529b4f_data.tif` is a single multi-page TIFF with 18 pages, shape (18, 1736, 1776), uint16, values 83–26289. tifffile reports the page axis only as the generic `Q`, so I treated page *i* as `image_index` *i*. The overlay check below supports that. The frame size equals the FISH-1 FOV size, but none of the 18 frames is byte-identical to channels 0–4 of the five pilot FISH FOVs. I did not test other FISH FOVs, so I do not know which fields these frames come from or whether they have masks.

**Annotation table.** `annotations/annotation_points.csv` has the columns `class_id, class_name, image_index, row, column`. It has 3,489 points: diffuse/other 596, fibers 727, disorganized puncta 688, organized puncta 906, organized Z-disks 572. The `image_index` values are all integers from 0 to 17. Rows lie in 8.8–1724.9 and columns in 10.0–1762.4, so all are inside the frame. Row and column are decimals; keep them unrounded in the source table. Points per image range from 50 (image 9) to 487 (image 4).

**Alignment check.** I overlaid the points on the three most annotated images (`/home/lding/lding/data/gerbin_actn2/annotation_overlay_preview.png`, from an ad hoc script that is not in the repo). The labels fall on the expected structure: organized Z-disks on straight striated bands, disorganized puncta on punctate regions, and fibers on thin lines. This is a visual check of three images only. It confirms that `row` is the y coordinate and `column` is the x coordinate, and that page *i* matches `image_index` *i*.

**Still open.** The points are sparse coordinates with no mask and no per-point confidence. The 96×96 crop used by Allen's training code is not applied here. No cell masks come with these 18 images. Splitting should be by `image_index` and not by point, because neighbouring points in one image are not independent.

## 12. Patch classifier reproduction with EfficientNet-B0 (20 November 2026)

**Script:** `train_gerbin_patch_cnn.py`, run in `~/miniconda3/envs/core_env` (torch 2.8, timm 1.0.31, RTX 4090). Outputs are in `/home/lding/lding/data/gerbin_actn2/cnn_repro/effb0_{random,image}_split/` (`results.json`, `history.json`, `confusion_matrix.{csv,png}`, `val_indices.npy`).

**Followed from the released training code** (read, not run: `local_organization/train/{functions,model_training}.py`):

- 96×96 crops centred on the coordinates (truncated to integers), zero padded at image edges, each crop divided by its own maximum. The 3,489 patches come straight from `annotation_points.csv`.
- Normalize(mean 0.0966, std 0.1153), the one-channel crop repeated to 3 channels and resized to 224.
- Augmentation is random flips and rotation within ±90°.
- Split: random 80/20 of patches, `train_test_split(test_size=0.2, random_state=42)`, not stratified and not by image.

**Deviations:**

- **Model:** the authors use a pretrained ResNet18 with a 4-layer fully-connected head. I used `timm` EfficientNet-B0 (ImageNet-pretrained), as requested.
- **Training:** the authors use SGD at lr 1e-5 for 750 epochs. I used AdamW at lr 5e-4 with a cosine schedule, batch size 64 and 60 epochs, which are the hyperparameters of the repo's other CNN script.
- **Validation:** the authors' validation transform includes random flips. Mine has no augmentation.
- **Loss:** no class weights.
- **Seed:** one seed (42), one run.

**Result 1: the paper-style random patch split** (2,791 train / 698 val). Metrics are from the final epoch (60), with no epoch selected on the validation set.

| | |
|---|---|
| Accuracy | **0.958** |
| Balanced accuracy | **0.961** |
| Best epoch's accuracy, for reference only | 0.963 |

Confusion matrix (rows true, columns predicted; order diffuse/other, fibers, disorganized puncta, organized puncta, organized Z-disks):

```
[[129   9   2   6   0]    recall 0.884
 [  0 141   0   1   0]    0.993
 [  1   2 128   0   0]    0.977
 [  0   1   4 168   2]    0.960
 [  0   0   0   1 103]]   0.990
```

The main confusion is diffuse/other predicted as fibers (9) or organized puncta (6). Training loss reaches about 0.002 by epoch 60 and validation accuracy is flat after about epoch 30.

**Result 2 (extra): whole images held out.** I added this because neighbouring points in an image are not independent (section 11). `GroupShuffleSplit` by `image_index` gave 2,532 train / 957 val (27% of patches, not exactly 20%). The validation images are 0, 1, 5 and 8. Metrics are again from the final epoch.

| | |
|---|---|
| Accuracy | **0.725** |
| Balanced accuracy | **0.725** |
| Best epoch's accuracy, for reference only | 0.760 |

```
[[104  28  21  21  24]    recall 0.525
 [  3  59   1   0   0]    0.937
 [ 25   7 104  53   3]    0.542
 [ 13  11  20 114   3]    0.708
 [ 12   5   0  13 313]]   0.913
```

**Reading the two together:**

- The random patch split scores about 23 points higher than the image-held-out split. Training loss is about 0.002 in both runs, so the model fits the training patches almost exactly. Patches from the same image sit in both train and validation under the random split. The 0.958 is therefore an optimistic number for new images, and it should not be used as a generalization estimate.
- The image-split figure comes from a single split with four validation images and one seed, so it is noisy. The class mix in validation also differs from training (organized Z-disks are 343 of 957 there, but only 229 of 2,532 in training). Repeat it over several image splits before quoting a number.
- I did not find a published accuracy for this classifier, so I cannot say whether 0.958 matches the paper. The paper's own numbers were not checked.
- Diffuse/other (recall 0.53) and disorganized puncta (0.54) are the weakest classes on held-out images. Diffuse/other errors spread across all four other classes; disorganized puncta is mostly mistaken for organized puncta (53 of 192). Fibers and organized Z-disks transfer best.

## 13. What the training patches look like, and how background is handled (1 December 2026)

Figures are in `/home/lding/lding/data/gerbin_actn2/patch_inspection/`: `patch_montage.png` (10 random 96×96 crops per class, each divided by its own maximum as in training) and `label_coverage.png` (three images, with the area inside any labelled window bright and the rest dimmed). The scripts that made them are in the session scratchpad and are not in the repo.

**The labels are local and follow structures.** Measured on the 3,489 points:

- The median distance from a point to its nearest neighbour in the same image is 18 px (10th–90th percentile: 12–28 px). Every point has a neighbour within 48 px, so 96×96 windows around neighbouring points overlap by more than half.
- The union of all 96×96 windows covers 5–37% of each image (median 15%). Image 9, with 50 points, is covered 5%.
- Only 32 of 3,489 points sit in dim areas (31 px mean below 5% of the image's 99th percentile). The images themselves are 6–27% dim.
- So the training set contains no empty or background patches. Large parts of every image, including many cells with visible sarcomeres, are never inside a labelled window.
- In the montage, a few crops are nearly empty (for example one "fibers" crop). Dividing each crop by its own maximum amplifies faint signal, so a dim crop looks like structure after normalisation.

**How the authors' inference handles background** (read from `local_organization/inference/inference.py` and the structure-organization README; I did not run it):

- The network has five outputs and no background class. A 96×96 window slides over the whole image at stride 8. The README says each window is classified four times (raw plus three random rotations/flips) and the probabilities averaged. The input is the single middle slice of a 7-slice slab around the brightest z, divided by the image maximum.
- Background is removed afterwards by a separate classical step. The Allen Cell Structure Segmenter's vesselness filter (sigma 1, threshold 1e-3) segments the structure. The segmentation is counted in 64×64 blocks. A block with fewer than 64 positive pixels (of 4,096) counts as empty.
- Only large empty regions are called background: those with a point farther than 64 px from any structured block. Their probabilities are set to 0 and their class to 0. Smaller empty gaps keep whichever of the five classes the network predicted.
- The released features include `Frac_Area_Background`, which comes from this mask.
- The network therefore never learned what empty looks like. Background handling depends on the vesselness threshold and the 64 px rule, and on cells being separately segmented.

**Consequences for our use:**

- Per-cell composition from this classifier is conditional on a pre-selected structured region. Class fractions are only meaningful together with the background fraction.
- In a patch-based benchmark of our own, an explicit "empty / no structure" class or a foreground gate is needed. This is the role the "no adhesion" class plays in B2.
- The 5–37% window coverage suggests random patches from a whole image will include many that the labels never represented. A benchmark with prototype-style labels should say so, as the B2 protocol does.

## 14. Same split, project feature methods vs the CNN (1 December 2026)

**Scripts:** `eval_gerbin_feature_methods.py` (core_env). It writes `/home/lding/lding/data/gerbin_actn2/feature_methods/` (`results.json` with confusion matrices, `features.npz`, SupCon-AE training logs and reconstruction figures per split).

**Setup, same patches and splits as section 12** (random patch split 2,791 / 698; whole-image split 2,532 / 957):

- **Input:** every method sees the crop divided by its own maximum, as the CNN does. This removes absolute brightness, so brightness-based CP intensity features carry less information than they would on raw crops. I did not test raw crops.
- **CP:** `intensity_features` + `haralick_features` from `scripts/extract_cp_features.py` (50 features), unchanged.
- **IL:** `ilastik_features` from `scripts/extract_ilastik_features.py` (80 features), unchanged. Its filter scales (0.3–3.5 px) were chosen for 32 px FA patches.
- **Sizes:** CP and IL were computed on the native 96×96 crop and on a 32×32 downsized crop (anti-aliased, divided by its maximum). I ran both because you only specified the downsizing for SupCon-AE.
- **SupCon-AE:** `ContrastiveAE` and `train_supervised_contrastive_ae` from `subcellae`, on the 32×32 crops. Values come from the `le_b2_supcon` config: latent 32, projection 8, no BatchNorm, normalised-L1 reconstruction, temperature 0.5, λ_recon 1, λ_contrast 0.5, λ_supcon 5, lr 1e-3, weight decay 1e-4, batch 128, intensity scale 0.8–1.2, 90° rotations. Differences: 300 epochs (config: 500), no enlarged context crop, and the final epoch is used. The FA checkpoints live on the cluster, so the model is trained from scratch on each split's training patches. All training patches are labelled and the validation patches are never seen by it. No extra unlabelled patches were used, which is where SupCon-AE is normally strongest.
- **Classifier:** LightGBM with the parameters from `eval_le_b1b2_handcrafted.py` (200 trees, 31 leaves, lr 0.05, balanced class weights), fitted on the training features. SupCon-AE uses the 32-d latent z.
- Single run each (seed 42). Final-epoch numbers for the CNN.

**Results (validation accuracy / balanced accuracy):**

| Method | Random patch split | Whole-image split |
|---|---|---|
| CP, 96×96 | 0.764 / 0.764 | 0.416 / 0.469 |
| CP, 32×32 | 0.696 / 0.696 | 0.423 / 0.463 |
| IL, 96×96 | 0.774 / 0.776 | 0.557 / 0.589 |
| IL, 32×32 | 0.739 / 0.741 | 0.572 / 0.596 |
| SupCon-AE (32×32) | 0.682 / 0.682 | 0.515 / 0.552 |
| EfficientNet-B0 (retrained, 96→224) | 0.966 / 0.968 | 0.729 / 0.740 |

Per-class recall on the whole-image split, in the order diffuse/other, fibers, disorganized puncta, organized puncta, organized Z-disks:

- IL 96: 0.42, 0.79, 0.53, 0.63, 0.57
- SupCon: 0.38, 0.76, 0.47, 0.62, 0.52
- CP 96: 0.40, 0.71, 0.36, 0.52, 0.35
- CNN: 0.52, 0.97, 0.54, 0.80, 0.89

**Readings, within the limits of one run each:**

- The end-to-end CNN is clearly best on both splits, and the gap to the feature methods is largest on the random split (about 0.19 accuracy over IL).
- Every method loses accuracy when whole images are held out: CP 0.35, IL 0.17–0.22, SupCon-AE 0.17, CNN 0.24. CP drops the most (0.76 to 0.42). The CNN stays best on the whole-image split, by about 0.16 accuracy over IL.
- IL is the strongest feature method on both splits. SupCon-AE sits between CP and IL on the whole-image split and below both on the random split. In this setting it is not better than the hand-crafted features. It learned only from the labelled training patches (18 images in the random split, 14 in the whole-image split), so this does not test its usual advantage from unlabelled data.
- The 32×32 downsizing hurts CP on the random split (0.76 to 0.70) and IL slightly (0.77 to 0.74), but not on the image split.
- On the whole-image split fibers are the easiest class for every method.
- No hyperparameters were tuned for any method. The SupCon-AE settings were tuned for FA patches.

**Retraining note for section 12.** I retrained the EfficientNet to save its weights. The numbers moved slightly even with the same seed (GPU non-determinism): random split 0.966 / 0.968 (earlier 0.958 / 0.961), whole-image split 0.729 / 0.740 (earlier 0.725 / 0.725). The table above uses the retrained runs; sections 12 and the slide deck still show the first runs. Treat the differences as run-to-run noise of about 1 point.

## 15. Full-image prediction map (1 December 2026)

**Script:** `predict_gerbin_fov.py`. Output: `/home/lding/lding/data/gerbin_actn2/cnn_repro/prediction_map_image_img1.png` and `.json`.

**What it does.** The whole-image-split EfficientNet slides a 96×96 window over image 1 (stride 8, zero padded at edges, each window divided by its own maximum). Four 90° rotations are averaged, and the 5-way softmax at each window is upsampled to full resolution. Image 1 is one of the four held-out images of that split. I used four fixed rotations where the authors use the raw view plus three random rotations/flips.

**Background step: a proxy, not the authors' segmentation.** `aicssegmentation` is not installed here, so I ported the authors' 64×64-block and distance-transform rule unchanged but fed it a proxy structure mask (Gaussian-smoothed image above 0.2 × the 99th percentile; my choice, not theirs). The masked panel illustrates the rule. It is not the released `Frac_Area_Background`.

**What the map shows (image 1, 371 labelled points):**

- Without masking, every window gets a class. The black area outside the cells is confidently labelled organized puncta.
- The proxy rule marks 19% of the image as empty. In that region 97% of windows are called organized puncta with a mean top probability of 0.97. Outside it the mean top probability is 0.78.
- Over the whole image the predicted split is diffuse/other 13.8%, fibers 12.2%, disorganized puncta 8.6%, organized puncta 53.9% and organized Z-disks 11.6%. Organized puncta is 26% of the released points, so labelled-point proportions are not a guide to area proportions.
- Low-confidence windows form thin lines along the boundaries between predicted classes. Large uniform regions are predicted at probability close to 1, including the empty areas.
- Predicted organized Z-disks (red) fall on the bright striated bands where the released labels are also Z-disks. I did not check the map against ground truth outside the labelled points, which cover about 5–37% of an image.
- Consequence: a full prediction map like the one in the paper's figure needs a background step, because the network alone paints empty areas confidently. Per-cell class fractions from it depend on that step and on the cell masks.
