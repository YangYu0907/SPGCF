# SPGCF

**Spectral Propagation with Graph-Calibrated Fusion for Node Classification**

[Download the complete code and results package](SPGCF-GitHub.zip)

[Research data and supplementary statistical analyses](Research-Data/) · [Download the data ZIP](Research-Data/06_Research_Data.zip)

The data release includes the article index, Python scripts and numerical results for Tables S31–S33.

The archive contains the model, training and evaluation scripts, experiment configurations, baseline adapters, split-level results, the revised analyses and Python code for all seven figures and 33 numerical tables. The original repository files remain available in the parent directory.

## Getting started

Unpack the archive and run the following commands from its `SPGCF` directory with Python 3.11.

```sh
python -m pip install -r requirements.txt
python rebuild.py
```

The rebuild runs offline from the included records and writes to a new directory under `results/`. See `README.md`, `DATASETS.md`, `paper/README.md` and `updates/README.md` inside the archive for training, dataset preparation, rendering dependencies and strict verification. Datasets, trained checkpoints, per-node predictions and third-party repositories are excluded.

## Integrity

SHA-256 for `SPGCF-GitHub.zip`

```text
8bc810a1b302d7dd928dc6bb7282545e9ed101f6cf85375902b858f128a5492d
```

Run `shasum -a 256 -c SHA256SUMS` inside the extracted directory to verify the 308 listed files.
