# Independent depth controls

The external depth study uses Cora and Chameleon with GCN, GAT and GPFN at depths 2, 4, 8, 16, 32 and 64. The depth variable counts message-passing layers for GCN and GAT and the filter truncation order for GPFN. Each setting trains a separate model. The depth-specific recipes in `config/baseline_depth.json` come from the recorded fits.

Of the 360 planned fits, 351 have completed records. Chameleon GAT at 64 layers has only split 0. Each other setting has ten splits. The file `reference/baseline_depth_scores.csv` contains one row per completed fit with validation and test accuracy in percent. The nine missing scores are left unavailable. These controls are independent of the SPGCF depth ablations.

## Execution

From the repository root, list the settings, prepare inputs and reproduce a single recorded fit with

```sh
python src/baseline_depth.py list
python tools/prepare_data.py cora chameleon
python src/baseline_depth.py fit --task depth_cora_GCN_K2 --split 0
python src/baseline_depth.py metrics --task depth_cora_GCN_K2 --csv results/cora_gcn_2.csv
```

Use one process per fit. The permitted split indices appear in each task's `observed_splits` field. The training seed is 20261201 plus the split index. The runner saves a record for each fit and exports representations for split 0 only.

## Diagnostics without additional training

The command below reads the 36 saved split-0 embeddings after they are available. Supply `--archive PATH` to reuse an existing result directory and `--processed PATH` to specify the graph directory. The default locations are `results/baseline_depth` and `data/processed`. The numerical reference is `reference/baseline_depth_metrics.csv`. Embedding archives are generated locally by the fit command.

```sh
python src/baseline_depth.py metrics --csv results/depth_diagnostics.csv
```

The metric calculation reads the embedding array, graph edges and provenance fields. It uses no labels or prediction scores. The global deviation is the Frobenius norm of the centered representation divided by its original norm. This statistic is reported for the raw matrix and after row normalization. For each unique undirected non-loop edge, the code computes one minus the cosine similarity and half the squared distance of normalized rows. A zero vector remains zero, so its dot product with another row is zero. A separate calculation checks both metrics and the symmetric Dirichlet energy. All diagnostics use double precision.
