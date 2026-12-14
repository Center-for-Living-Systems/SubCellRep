# SubCellRep GUI

Panel web app for the whole workflow: **Data → Label → Features → Train → Predict → Profile**.
Code: `subcellrep_gui/` (`core/` has no UI imports, `ui/` is Panel). Last updated 2026-12-05.

## Run

```bash
/home/lding/miniconda3/envs/subcellae-cuda/bin/python -m subcellrep_gui [--project DIR] [--port 5006]
```

- Use the `subcellae-cuda` env: it has panel, torch, timm, lightgbm, umap, phate. The base env has none of them.
- Binds to localhost; reach it from another machine with `ssh -L 5006:localhost:5006 <host>`.
- With no `--project`, the most recently saved project under the default projects folder is opened.
- The server must be restarted by hand after a crash or a code change. Each browser session has its own state; heavy
  work runs in detached processes and survives a page reload or server restart.
- Defaults (input / projects folders) are constants in `app.py`, or `--input-dir` / `--output-dir`.

## Project folder

A project is a folder with `project.yaml` plus everything the tabs write:

```
<project>/
  project.yaml                      channels, pixel size, patch settings, label sets, test_sets, export_dir
  labels/sets/<set>/labels.sqlite   labels, one store per label set
  cache/masks/                      cached cell masks
  features/<set>/                   handcrafted.csv, supcon.csv, *_umap.csv, *_phate.csv, supcon/ (AE run), hac/ (tree, UMAP, thumbnails)
  models/<set>/<source>/<model>/    cv_summary.json, cv_predictions.csv, final_model.*, model_meta.json
  predictions/<set>/                <source>__<model>.csv (every patch of every image)
  predictions/<set>/test/<name>/    test dataset: patches.csv, features_*.csv, <source>__<model>.csv, status_/log of its jobs
```

Label sets = one labelling task per main channel (own class names, own labels, own **mask ratio**: minimum fraction of a
patch on the cell, e.g. 0.8 for actin; set in Label tab > Patch & segmentation settings, `LabelSet.mask_ratio`,
`Project.patch_for(label_set)`). Segmentation, patch size and pixel size are shared. Recompute a set's features after
changing its mask ratio (the patch grid changes).

## Tabs

| Tab | What it does | Code |
|---|---|---|
| **Data** | File types: czi, nd2 (needs `pip install nd2`; Z max-projected; each stage position of a multi-position file is one image named `file.nd2#p012`, see `core/scan.split_position`), tif, npy. Pick a known dataset (`subcellrep_gui/data/datasets.csv`, user additions in `~/.subcellrep/user_datasets.csv`) or type a folder. Channels, pixel size, patch size, export folder. Picking a dataset whose project exists opens it. | `ui/data_tab.py`, `core/datasets.py`, `core/scan.py` |
| **Label** | Patches generated on the fly (cell mask + grid). Click to label, double-click to remove. Editable class names (`/` = unused); *Find classes by clustering (HAC)…* in that card: dendrogram + example patches per cluster + UMAP coloured by cluster, name clusters, copy names into the class fields (`ui/hac_panel.py`, `core/hac.py`). A cluster named `/` is not used (its patches stay unlabelled, so k can exceed the 5 class slots); *Save clusters as labels* stores the clustered patches of the named clusters as labels of the annotator `HAC_handcraft` (`core/labels.HAC_ANNOTATOR`), so the usual Label > Train > Predict > Profile path works without manual labelling (Train: *Use labels from* `HAC_handcraft`). `Uncertain…` button (multi-class). Random yellow-box patches to finish. **Don't use this image** toggle (bad image): flags the image in the label set (`excluded_images` table in `labels.sqlite`, marked ✗ in the image list); it is then skipped by feature extraction, training labels (`LabelStore.to_frame`), prediction and profiles; click again to undo. Import / export CSV. | `ui/label_tab.py`, `core/labels.py`, `core/patches.py` |
| **Features** | Handcrafted (intensity, Haralick, filters; all patches) and SupCon-AE (all labelled + N unlabelled). UMAP and PHATE plots. | `ui/features_tab.py`, `core/features.py`, `core/jobs.py` |
| **Train** | 5-fold CV (grouped by image by default) then a final model on all labels. Handcrafted and SupCon latents: LightGBM / logistic regression / MLP. Direct CNN: ResNet-18 / EfficientNet-B0. Table + confusion matrix + per-fold scores. | `ui/train_tab.py`, `core/train.py` |
| **Predict** | Model dropdown (best CV balanced accuracy first, ★). Predicted-class boxes in the Label tab's colours; outline = human label; confidence slider; click a patch for probabilities. Second section **New dataset (test)** applies the selected model to images it was not trained on: (1) pick a known dataset or a folder, name it, *Check & save dataset* (must have the project's channel count; a pixel-size mismatch only warns; stored in `project.yaml` `test_sets`); (2) *Extract features* (handcrafted features with the training recipe / SupCon latents from the model's encoder / patch table for a CNN); (3) *Predict* (extracts features first if missing or older than the model); (4) the same image browser as for the training set, read from the saved CSV (no human-label outline: test images are unlabelled). | `ui/predict_tab.py`, `ui/test_panel.py`, `core/predict.py`, `core/testset.py` |
| **Profile** | Predicts all images with the chosen model automatically (saved, reused). Composition of each cell, of each group (mean ± SD, dots per cell), per-class histograms of cell fractions. Saves cell / group CSVs. *Dataset* dropdown: training dataset, a test dataset (predicted automatically with the same model), or *Training + test* (groups prefixed with the dataset name, so both are compared in the same plots). | `ui/profile_tab.py`, `core/profile.py` |

Background jobs: `python -m subcellrep_gui.core.jobs <project> <label set> <kind> '<params json>'`, kinds
`handcrafted, supcon, train_handcrafted, train_supcon, train_cnn, predict, hac, test_features, test_predict` (the two `test_*` kinds take `testset` in the params JSON and keep status / log in `predictions/<set>/test/<name>/`). Status in `status_<kind>.json`, log in `<kind>.log`.

## Added 2026-12-13

- **Class colours:** each class slot has a colour box in the Label tab's *Class names* card (default blue, orange, green, red, purple); stored in `project.yaml` (`label_sets[].colors`) and used by Label, Features, Predict and Profile. *Reset colours* restores the defaults.
- **Import CSV with new class names:** the mapping panel has *Use the file's class names*, which puts the adhesion names in their usual slots (colours) and imports.
- **SQLite on network shares:** SQLite cannot lock files on CIFS/SMB mounts (`database is locked`). If a project's `labels/` folder cannot hold a database, the label store goes to `~/.subcellrep/label_stores/<project>_<hash>/` (see `core/labels.store_path`); export CSVs still go to the export folder. Back labels up with *Export CSV*.
- **nd2 positions:** each stage position is one image (`file.nd2#p012`); groups of root-level positions are the file; CV is grouped by file.
- Picking a dataset without a project closes the open project (patch-size lock and other tabs follow the new dataset).

## Things to know

- **SupCon CV scores are optimistic.** The AE latents are learned using the labels of all labelled patches, including each
  test fold. Handcrafted and CNN scores do not have this problem. The Train tab says so.
- A SupCon classifier needs the AE encoder it was trained with. New runs keep a copy (`ae_model.pt`); older ones use
  `features/<set>/supcon/run/model_final.pt`. Retraining the AE afterwards makes old classifiers unreliable (Predict warns).
- Classes with fewer labels than CV folds are left out of the CV.
- Final models are fitted on all labels, so their agreement with labelled patches is in-sample. Judge by the CV numbers.
- Panel text inputs commit on blur; code reads `value_input`.
- The mask ratio rule keeps patches with coverage >= the value. Labels are keyed by patch position, so labelled patches
  outside the new grid stay stored (they just stop showing).
- Class colours follow class position (adhesion palette), so renamed classes keep their colour.

## Open issues

1. **Output / export path is not what the user expects (unresolved).** CSV exports (Label tab labels, Profile tables) are
   written to `project.export_path` = `export_dir` if set, else the project folder. The real project
   `fa_projects/pax_0311/project.yaml` has **no `export_dir`**, so everything lands in `fa_projects/pax_0311/`
   (e.g. `labels_pax_*.csv`, `profile_pax_supcon_logreg_*.csv`). The user wants the dataset's output folder
   (`<output_root_folder>/<dataset_id>` from the datasets CSV). Saving works only for an *opened* project; picking a dataset sets the
   name to the dataset id (e.g. `20250311-vinc-pax`), which differs from the existing `pax_0311` project. Next steps:
   - Check what the Data tab shows in "Export folder" after opening `pax_0311` and after Save project, and whether
     `export_dir` appears in `project.yaml`. Only py_compile and Python-level tests were done; this flow was never clicked
     through in a browser.
   - Decide whether exports should simply default to the dataset output folder whenever it is known, instead of
     depending on a saved `export_dir`; also show the resolved export path on the Label and Profile tabs.
   - Use one place for the rule (`Project.export_path`) so Label, Profile and any later export agree.
2. Label tab is slow to load on a remote connection (about 5 MB per image sent to the browser); side panels could be downsampled.
3. The "Segmentation channel" dropdown in the Patch & segmentation card looked empty once; not investigated.
4. Test-dataset support (Predict > New dataset, Profile dataset dropdown) was written without a GUI-capable environment on the dev machine: only `py_compile` was run, never clicked through in a browser. Test it first. Not built: predict-all-and-save from the Predict tab; control-vs-group classifier / PCA of compositions in Profile;
   Annabel's old labels (`scripts/convert_patch_labels_to_gui.py` output) are not imported into the real project yet.
5. The Predict tab's model list updates only on project load or **Refresh models**.

## Testing notes

No selenium. Drive headless Chrome over CDP: `google-chrome --headless=new --remote-debugging-port=9333`, then a small
tornado websocket script (`Runtime.evaluate`, `Page.captureScreenshot`); Panel uses shadow DOM, so search it recursively.
Kill servers with `fuser -k PORT/tcp`, not `pkill -f` (it kills your own shell).
