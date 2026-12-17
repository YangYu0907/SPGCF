# Data and evaluation masks

The repository contains preprocessing code and reference checksums. The graph files are obtained from their respective providers under their terms. No checkpoint or third-party dataset is needed to inspect the code.

## Build and verify

From the repository root, with the project dependencies installed, a small first run is

```sh
python tools/prepare_data.py cora
python tools/prepare_data.py --check cora
```

For the complete set run

```sh
python tools/prepare_data.py
python tools/prepare_data.py --check
```

The reference environment used Python 3.11, PyTorch 2.12.0 (CPU), PyTorch Geometric 2.8.1, NumPy 2.4.4, SciPy 1.17.1 and pandas 3.0.3. The DBLP top-25 rule is sensitive to the ordering of tied entries in the sparse product. Use this environment if a relation checksum differs. Physics requires space for the original 34,493 × 8,415 floating-point array, about 1.08 GiB, in addition to the local PyG cache.

The default location is `data/processed/<graph>.pt`. An existing file is checked and left intact. To isolate a new build, supply `--data-dir /path/to/data`. To use a separate archive, pass `--raw-dir /path/to/data`, the directory containing `raw_geom_gcn` and `raw_expanded`. A fully cached input check can run without network access or writing processed bundles.

```sh
python tools/prepare_data.py --raw-dir /path/to/data --offline --verify-raw
```

The offline command expects the original Geom-GCN files, the compressed arXiv archive and the five processed PyG cache files listed below. Use only trusted local PyG caches. Some legacy citation files use Python pickle. The script verifies their SHA-256 checksums before deserializing them. A cached-input check regenerates the feature, edge, relation and mask tensors used by the training pipeline. It does not fit any models.

## Sources and graph identifiers

| Graph identifiers | Input | Splits used in training |
|---|---|---|
| `cora`, `citeseer`, `pubmed` | [Geom-GCN](https://github.com/graphdml-uiuc-jlu/geom-gcn/tree/1124af17444d7fd09686504ec46caa3f39f4f632) Planetoid files | Ten supplied mask triples |
| `actor`, `cornell`, `texas` | Same repository, `new_data` and `splits`. Actor uses the folder `film`. | Ten supplied mask triples |
| `chameleon`, `squirrel` | [Original Wikipedia graph files](https://github.com/graphdml-uiuc-jlu/geom-gcn/tree/f1fc0d14b3b019c562737240d06ec83b07d16a8f/new_data) and the same Geom-GCN splits | Ten supplied mask triples |
| `roman_empire`, `minesweeper` | [Heterophilous graphs](https://github.com/yandex-research/heterophilous-graphs) via PyG HeterophilousGraphDataset | Ten supplied mask triples |
| `physics` | PyG Coauthor, Physics | Ten stratified splits with 10% train and 10% validation targets |
| `hin_acm` | PyG HGBDataset, ACM papers | Ten stratified splits with 20% train and 20% validation targets |
| `hin_dblp` | PyG DBLP authors | Ten stratified splits with 20% train and 20% validation targets |
| `ogbn_arxiv` | [OGB node classification](https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip), original citation directions | One official time split with five training seeds |

If a provider requires a manual download, the PyG raw directories below are relative to `data/raw_expanded`. Put the unpacked raw inputs in the indicated location and run the standard build. PyG creates a sibling `processed/data.pt` for each graph.

| Graph | Raw input directory or file |
|---|---|
| Roman-empire | `heterophilous/roman_empire/raw/roman_empire.npz` |
| Minesweeper | `heterophilous/minesweeper/raw/minesweeper.npz` |
| Physics | `coauthor/Physics/raw/ms_academic_phy.npz` |
| ACM | `hgb/acm/raw/ACM/` with info, links, node features and both label files |
| DBLP | `dblp/raw/` with the adjacency, features, labels, node types and split files |
| ogbn-arxiv | `ogbn_arxiv/arxiv.zip`, read directly from the archive |

Keep `data/raw_expanded/dblp/processed/data.pt` and `data/raw_expanded/hgb/acm/processed/data.pt` after preparing the graphs. The Simple-HGN baseline reads these typed PyG graphs directly. Running `python tools/prepare_data.py hin_acm hin_dblp` on a clean checkout creates both files. If the two SPGCF bundles already exist but the PyG caches are missing, run `python tools/prepare_data.py --verify-raw hin_acm hin_dblp` to rebuild the caches and recheck the derived relations.

## Tensor and mask contract

Every bundle contains a float32 feature matrix `x`, int64 class labels `y` and int64 stored arcs `edge_index` of shape [2, E]. The loader performs model-specific normalization later. The original Wikipedia graph directions and raw self-edges are retained. PyG's preprocessing symmetrizes Roman-empire and Minesweeper. The graph-specific edge counts in `tools/dataset_digest.json` refer to stored arcs, before the construction of any propagation operators.

For ACM the primary graph is PAP and the relation dictionary also contains PSP and PCP. For DBLP the primary graph is APA. APVPA retains every positive venue overlap. APTPA retains up to 25 authors per row, selected by the unnormalized shared-term path count. These matrices keep their original row ordering and diagonal entries during data preparation.

Each of `train_mask_pei`, `val_mask_pei` and `test_mask_pei` is a boolean matrix with one column per split. On arXiv all five seeds share the sole column. A supplied mask can exclude nodes from all three partitions. The loader never fills such exclusions. For Physics and both heterogeneous graphs the ten draws use NumPy RandomState seeds 28 through 37, in order. For each known class, training takes the ceiling of its count times the target fraction. Validation takes the rounded target count from a permutation of the remaining labeled nodes. The rest form the test set. The split seeds and the model seeds are distinct.

The checksum file records SHA-256 digests of each numerical input in contiguous row-major order. Each mask digest concatenates boolean vectors in train, validation, test order within each run and then in increasing run order. It includes the same arXiv split five times to match the 135 training records. Partition creation is separate from validation and model selection. The evaluation target is ROC-AUC for Minesweeper and accuracy for the other graphs.
