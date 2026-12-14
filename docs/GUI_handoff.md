# GUI handoff (2026-12-13): test on the local computer

Full GUI description: `docs/GUI.md`. Run: `python -m subcellrep_gui [--project DIR] [--port 5006]` in an env with
panel, torch, timm, lightgbm, umap, phate, czifile, tifffile (and `pip install nd2` for Nikon files).

## What is new in this commit (all untested in a browser)
1. **Don't use this image** (Label tab, red toggle beside the class buttons; needs the Annotator name). Stored per label
   set in `labels.sqlite` table `excluded_images`; ✗ in the image list. Skipped by candidate/feature extraction,
   `LabelStore.to_frame` (so Train / Features label tables), `profile.predict_images`, and the Predict tab image list.
   Existing labels stay stored but are ignored; toggle again to undo. Recompute features/predictions after flagging.
   Core: `core/labels.py` (`exclude_image`, `include_image`, `excluded_images`, `usable_files`).
2. **`.nd2` file type** (`core/scan.py` `read_nd2`, `_probe_nd2`; `core/patches.py` `load_image`; file-type dropdowns).
   Needs the `nd2` package; Z stacks are max-projected. Never run on a real file: check channel count / pixel size
   in the Data tab first.
3. Earlier uncommitted GUI work included here: **New dataset (test)** panel in Predict (`ui/test_panel.py`,
   `core/testset.py`, `test_features` / `test_predict` jobs), per-label-set mask ratio, HAC class finder tweaks.

## To check locally
- `subcellrep_gui/data/datasets.csv` rows 5-7 (`20260615_mt`, `20260617_mt`, `20260625_mt`, Ernest Airyscan, paths under
  `/mnt/p/...`) have no channel names / pixel size: pick one in the Data tab, fill them in, check the file type
  (czi vs nd2) is guessed right. Adjust the paths to your local mount.
- Label tab: flag an image, confirm ✗ shows, labels on it vanish from Export / counts used by Train, unflag restores.
- Open issue list (export path) is in `docs/GUI.md`.

## Update 2026-12-13 (local GPU workstation session)
- Fixed/added: per-class colours, nd2 stage positions as images (`file.nd2#pNNN`), SQLite fallback to `~/.subcellrep/label_stores/`
  when the project is on a CIFS share (`/mnt/p`: SQLite cannot lock there), import with the file's class names, stale-project
  fix when picking a dataset, generic class names for new projects. Details: `docs/GUI.md` "Added 2026-12-13".
- Start with `--project <dir>` to open a given project; otherwise the latest project under `fa_projects` opens.
- Still never clicked through in a browser: the New dataset (test) panel, the nd2 dataset flow, colour pickers.
- Annabel's DS1 labels for import: `fa_projects/pax_0311/labels_import_vinc_combined_label_Annabel_20260911.csv`.
