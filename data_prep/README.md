# Allen Cell: 20 fields each for five structures

Download full 3D fields of view (FOVs) from the public Allen Cell
`aics/pipeline_integrated_cell` dataset. Each FOV can contain several cells.
The default selection is **100 distinct FOV stacks: 20 per structure**.

| Folder / CLI name | Structure | GFP-tagged gene | Cell line |
|---|---|---|---|
| `mito` | Mitochondria | TOMM20 | AICS-11 |
| `er` | Endoplasmic reticulum | SEC61B | AICS-10 |
| `actin` | Actin | ACTB | AICS-16 |
| `microtubule` | Microtubules | TUBA1B | AICS-12 |
| `paxillin` | Focal adhesions | PXN | AICS-5 |

## Install

Python 3.10 or newer. On your Ubuntu workstation, an isolated conda environment
is convenient:

```bash
conda create -n allen-data python=3.11 -y
conda activate allen-data
python -m pip install numpy tifffile imagecodecs
```

No AWS account, access keys, Quilt installation or sign-in is needed.

## Preview the selection and download size

Run from the folder containing `download_allen_structures.py`:

```bash
python download_allen_structures.py \
  --output /run/media/lding/fastdata/allen_structures \
  --per-structure 20 --cell-masks --plan
```

This fetches approximately 45 MB of metadata, deduplicates its per-cell rows
into FOVs, selects 100x fields, and checks the selected image URLs and sizes.
It **does not download image stacks**. See `selected_fovs.csv` to review the
chosen fields, plates, wells, workflows, pixel sizes and source paths.

The default seed-42 selection checked on November 19, 2026 totals **39.04 GB**
of originals plus cell masks, before adding extracted GFP output. Plan for
additional space for GFP stacks (their compressed size depends on image content).
`example_selected_fovs.csv` in this bundle records that checked selection.

| Structure | Fields | Plates represented | Original data (GB, decimal) |
|---|---:|---:|---:|
| Mitochondria | 20 | 20 | 7.65 |
| ER | 20 | 13 | 8.50 |
| Actin | 20 | 10 | 8.70 |
| Microtubules | 20 | 20 | 6.86 |
| Paxillin | 20 | 11 | 7.27 |

## Download

```bash
python download_allen_structures.py \
  --output /run/media/lding/fastdata/allen_structures \
  --per-structure 20 --cell-masks --download
```

This keeps the original multichannel OME-TIFFs **and** writes separate
single-channel GFP OME-TIFF Z stacks. It also downloads whole-cell instance
masks when `--cell-masks` is present. By default, all five structures are included.

The program processes one field at a time. It reads only the selected channel
into the extraction array, rather than loading all channels together.
GFP output retains original pixel values, integer dtype and voxel spacing;
compression is lossless. Each extracted stack is read back and compared to
the source GFP pixels before being marked complete. No intensity normalization,
denoising, projection, cropping or resampling is applied.

### Save disk space

Add `--discard-originals` to delete each script-managed original **after** its
GFP extraction has passed the pixel equality check (and requested masks are
downloaded and checked). This reduces retained storage, but does not reduce
network traffic: the complete original must still be downloaded temporarily.

```bash
python download_allen_structures.py \
  --output /run/media/lding/fastdata/allen_structures \
  --per-structure 20 --cell-masks --download --discard-originals
```

Use this only if you do not need the original DNA, membrane or brightfield
channels. Repeating the command **without** `--discard-originals` will download
missing originals again. Do not mix concurrent runs into the same output folder.

### Resume or verify

Rerun exactly the same command after interruption. The saved selection is reused;
partial raw downloads resume when the server supports ranges; completed files
are skipped based on their source identity, file size and completion receipt.
`--verify-checksums` additionally rehashes existing files before skipping them.
New downloads are checked against their published byte size and, when the S3
ETag is a single-part MD5, against that MD5. Multipart ETags are not treated as
checksums. Local SHA-256 values are recorded for later verification.

If a completed raw file fails verification, the script reports it rather than
overwriting it: move that file aside and rerun. Failures are listed in
`run_report.json`; a run with failures exits with a nonzero code. Extraction
failures do not cause substitution with a different field.

### Start with a small end-to-end trial

For a quick trial before committing to all 100 fields, use a **different output
folder** and one stack per structure:

```bash
python download_allen_structures.py \
  --output /run/media/lding/fastdata/allen_trial \
  --per-structure 1 --cell-masks --download
```

To select a subset, append e.g. `--structures mito er`. To change the sample,
use a different `--seed` and a **new output folder**. The default seed is 42.
A saved selection cannot be silently overwritten with different sampling
arguments. Keep the same structure list/order when resuming.

## Output

At the output root:

- `selection.json`: frozen FOV selection, source metadata, source URLs/ETags,
  per-FOV cell IDs and metadata snapshot SHA-256.
- `selected_fovs.csv`: one row per chosen field, suitable for spreadsheet review.
- `selected_cells.csv`: cells cataloged in the source metadata, with `CellIndex`
  for matching the instance labels. This is not necessarily every visible cell.
- `metadata.csv`: cached source metadata.
- `run_report.json`: final completion count and any failures.

Inside each of `mito/`, `er/`, `actin/`, `microtubule/`, and `paxillin/`:

- `originals/`: full released multichannel OME-TIFF FOVs, unless discarded.
- `gfp/FOV..._GENE_GFP.ome.tif`: unscaled single-channel Z stacks.
- `gfp/*.source_OME.xml`: original OME metadata.
- `cell_masks/`: original whole-cell label TIFFs, if requested.
- `*.receipt.json` next to each output: source identity, byte size, SHA-256,
  and, for GFP, axes, dimensions, voxel sizes and channel provenance.

Open GFP stacks in Fiji or napari and scroll through Z. The structure-channel
number comes from each source metadata row and is checked against the OME GFP
channel label; it is not hardcoded to channel 3. This matters for microtubules.

## Sampling and analysis notes

Selection round-robins shuffled plates and wells using a fixed seed. It favors
coverage across plates over uniform sampling of all FOVs, and it does not select
fields based on intensity or morphology. Distinct FOVs are not automatically
independent biological replicates. The released data include different imaging
workflows, colony positions and selection modes, including mitosis-enriched
fields; this script does not filter them to interphase or a treatment cohort.

These structures are acquired in separate tagged cell lines, not as five
simultaneous channels in the same cell. They are useful for testing performance
across structures, but differences between lines are not controlled perturbation
effects. Actin is ACTB, not alpha-actinin.

Cell masks contain integer instance IDs (zero is background). They are whole-cell
labels, not mitochondrial/ER morphology labels. The script checks mask dimensions
against GFP, but you should inspect spatial alignment and segmentation quality
before computing cell-level composition. It does not automatically segment or
classify the structures. Nuclear and structure segmentation paths are retained
in the selection CSV for possible later use, but those masks are not downloaded.

Preserve the 3D data. For later 2D patch classification, choose a consistent
physical slab thickness and check the Z position. A basal slab is particularly
relevant for paxillin. A brightest-five-plane rule is not a universal way to
choose the basal plane. For per-cell measurements, use the 3D cell mask before
projection where appropriate, and distinguish slab composition from whole-cell
3D composition. Split training/validation by FOV or plate, not neighboring patches.

## Dataset provenance

- Catalog: https://app.quilt.bio/b/allencell/packages/aics/pipeline_integrated_cell
- Source README: https://allencell.s3.amazonaws.com/aics/pipeline_integrated_cell/README.md
- Metadata: https://allencell.s3.amazonaws.com/aics/pipeline_integrated_cell/metadata.csv
- Allen Cell terms: https://www.allencell.org/terms-of-use.html

The downloader uses the publicly released FOV files. "Original" here means those
released files; it does not claim access to an earlier microscope-camera export.
Retain the source URLs and metadata and follow the dataset's citation/usage terms
when publishing results.
