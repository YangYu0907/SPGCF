# SPGCF research data and statistical analyses

**Spectral Propagation with Graph-Calibrated Fusion for Node Classification**

[Download the research data (ZIP)](06_Research_Data.zip) · [Browse the records](files/) · [Figure and table index](files/index.csv) · [Model and plotting code](../)

The archive contains the split-level scores, graph-level ranks, paired comparisons, resource measurements and numerical inputs for the article. The [index](files/index.csv) maps 7 figures and 38 tables to their sources. The public graph datasets remain available from their [original providers](files/DATASETS.md).

## Statistical analyses

| Table | What it reports | Display values |
| --- | --- | --- |
| S31 | Paired graph differences, Hodges–Lehmann estimates and signed-rank intervals | [CSV](files/statistics/results/Table_S31.csv) |
| S32 | Bayesian signed-rank comparisons under two equivalence margins | [CSV](files/statistics/results/Table_S32.csv) |
| S33 | Refitted ablation effects by encoder route and input symmetry | [CSV](files/statistics/results/Table_S33.csv) |

[Methods and assumptions](files/statistics/README.md) · [Analysis scripts](files/statistics/) · [All statistical outputs](files/statistics/results/)

Extract the ZIP and run the commands below from the directory containing `index.csv`. For a repository checkout, use `SPGCF-Revised/Research-Data/files`. The reference environment uses Python 3.12.16 and NumPy 2.3.5. All inputs are local. The script regenerates the nine CSV outputs from existing measurements without training a model.

```sh
python -B statistics/rebuild.py
shasum -a 256 -c SHA256SUMS.txt
```

The manifest covers 69 files. The SHA-256 digest of `06_Research_Data.zip` is

```text
978c191696c1f76fbc6c37e445774c937705273fed895a7c7ea1ccb615f60d33
```

The [original code release](https://github.com/YangYu0907/SPGCF/tree/0242d3db672209ac4887bca26941c2a391a7cfce/SPGCF-Revised) contains the training and plotting code. Use this research data directory for the supplementary statistics and article numbering.
