# Hierarchical agglomerative clustering (HAC) of actin patches — context (2026-12-04)

Follow-up to `patch_feature_clustering_context.md`: replace KMeans with Ward HAC on the same actin CP features and
inspect the dendrogram at several cuts.

## Data / features

- DS1 actin (ch3), 32 px patches, ≥80 % inside cell mask: **N = 21,223**
  (`/home/lding/lding/fa_data_analysis/ae_results/ds1_actin_patches_mr80`, files `patches32.npy`, `features_cp32.csv`, `umap_cp32.npy`).
- 50 CP features -> `np.nan_to_num` -> `QuantileTransformer(normal, n_quantiles=1000, random_state=0)` per feature.
  Same transform as the feature-space KMeans runs (`run_mt_features_clusters.py`, `make_pptx_umap_space_clusters.py ... feat`).
  The original `save_actin_kmeans_patches.py` instead used `StandardScaler` (z-score) and reads from `/net/projects/CLS/...`
  (not available on this machine).
- Normalisation is per feature across patches only. There is no per-patch intensity normalisation, so intensity scale/offset
  still influences the clusters (see invariance test in the earlier context doc).

## Method

`scipy.cluster.hierarchy.linkage(X, 'ward')` once, then `fcluster(Z, k, 'maxclust')` for k = 2, 4, 6, 8, 10 (cuts are nested).
Silhouette on a fixed 8,000-patch subsample (seed 0).

## Script and output

- Script: `scripts/make_pptx_hier_clusters.py`
  `python scripts/make_pptx_hier_clusters.py DIR KIND SIZE OUT.pptx [CUTS=2,4,6,8,10] [LINKAGE=ward]`
  Env: `/home/lding/miniconda3/envs/subcellae-cuda/bin/python`. It imports helpers from `make_pptx_mt_patches.py`.
- Deck: `results/ds1_actin_cp32_hier_ward_mr80.pptx` (12 slides, not tracked):
  1. dendrogram (truncated) with cuts + silhouette per cut + cluster sizes
  2. **merge tree with an example patch at every node** (see below)
  3. UMAP coloured by each cut, ARI vs feature-space KMeans k=10
  4–13. per cut: 16 patches nearest the cluster centroid, and 16 random members
- Labels: `clusters_hierward_cp32.csv` in the data dir, columns `k2..k10`, **1-based**.

## Cluster IDs

`cut{k}_{j}` = cluster j (1-based) at the k-cluster cut; used in panel titles and the tree. Leaves of the tree are `cut10_1..cut10_10`.
Internal nodes list every cut at which that exact group exists, e.g. `cut2_1=cut4_1` (7,047 patches, unchanged between the
2- and 4-cut), `cut4_2=cut6_3`. Nodes that exist only between inspected cuts get the id of the cut where they appear (`cut3_3`, `cut4_4`).
A node's thumbnail is the patch nearest the centroid of its members.

## Results

Silhouette (8k subsample): k=2 0.174, k=4 0.130, k=6 0.123, k=8 0.141, k=10 0.144. Low and nearly flat, consistent with
the "continuum, weak cluster structure" finding for KMeans.

Tree at 10 clusters (sizes):
- Root (21,223) splits into `cut2_1` (7,047, speckled / diffuse texture) and `cut2_2` (14,176, fibre-like).
- `cut2_1` -> four small speckled clusters (1,966 / 2,825 / 1,136 / 1,120) whose centroid patches look alike.
- `cut2_2` -> `cut4_2` (5,980; -> 2,640 + 854 + 2,486) and `cut3_3` (8,196; -> 2,701 + 1,635 + 3,860).

## Caveats

- The top-level nodes (root, `cut2_2`) have centroid patches that are poor summaries of such large groups; judge coherence from the
  leaf clusters and the random-member slides, not the central examples.
- I only inspected slides 1, 2 and 3 (k=2) plus one k=6/k=8 slide visually. The random-member slides at the finer cuts were not reviewed for coherence.
- The first split (speckled vs fibre) may partly reflect intensity/contrast rather than texture, given the non-invariance to brightness.

## Possible next steps

- Run on Haralick-only features (`KIND=hc`) to test the intensity confound.
- Per-patch z-score before CP features.
- Other linkages (average, complete) via the 6th argument.
- Show 2–3 patches per tree node instead of one.
