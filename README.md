# SPGCF

**Self-Paced Graph Contrastive Learning with Power Series Graph Filtering for Node Classification**

SPGCF combines a global spectral filter and linear attention with a local residual graph encoder. Its contrastive objective distinguishes agreement between views of a node from agreement across a graph edge. This repository contains the implementation, experiment settings, split-level measurements and plotting code.

## Reproduce the reported comparisons

Use Python 3.11 in a fresh environment. The recorded runs used the CPU build of PyTorch on Windows. The first check uses only the Python standard library.

```bash
git clone https://github.com/YangYu0907/SPGCF.git
cd SPGCF
python tools/check_release.py
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python tools/compare.py
python tools/ablation_table.py
python src/supplement_tables.py --reference
```

The comparison scripts use the measurements in [reference](reference) and [plotting/work](plotting/work). They can run before the graph downloads. Each row of [folds.csv](reference/folds.csv) identifies a graph, method, split, seed and mask digest. The file contains 135 main-model and 1,846 external baseline records. Only methods with all matched splits enter each reported graph comparison.

| Comparison | Methods compared with SPGCF | Graphs | SPGCF mean test rank |
|---|---|---:|---:|
| Focused | LSGNN, Dir-GNN, GPFN | 12 | 1.083 |
| Common | MLP, GCN, GAT, LSGNN | 14 | 1.143 |

Accuracy is reported in percent, except on Minesweeper where scores are ROC-AUC multiplied by 100. Each graph contributes one mean per method. The comparison script computes midranks, the Friedman test, Nemenyi critical differences and exact two-sided Wilcoxon signed-rank tests with Holm adjustment. The ablation script uses the 33 active contrasts across six graphs. Within-graph Holm and pooled Benjamini–Hochberg adjustments are exploratory. Paired splits of a graph can share nodes.

## Run a single split

[Data preparation](DATASETS.md) explains how to download the datasets from their providers and check the graph tensors and fixed masks. A compact example uses Texas.

```bash
python tools/prepare_data.py texas
python tools/prepare_data.py --check texas
python tools/check_model.py --graph texas
python src/train.py --task-id main__texas__s00
```

[The model](src/spgcf.py) uses the [registered configuration](config/main.json). [Training](src/train.py) selects the checkpoint using validation scores and evaluates the selected state on the test mask. Output files go to `results/benchmark/SPGCF/`. The eight small graph benchmarks use ten published splits. The ogbn-arxiv experiments repeat the official temporal split with five training seeds. See the data guide for the other protocols. The split index starts at zero and the training seed is 20261201 plus the index.

## Match external baselines

```bash
python tools/prepare_data.py cora
python tools/fetch_baselines.py
python src/run_baselines.py --graph cora --method LSGNN --split 0
python src/train.py --task-id main__cora__s00
python src/analysis.py --task-id ablation_cora_no_psgf --split 0
```

[Baseline configurations](config/baselines.json) record the effective settings by method and graph. The [adapters](src/baseline_models.py) use selected definitions from the upstream repositories identified in [the source manifest](config/upstream.json). The fetcher checks their SHA-256 digests before use. Upstream software and data retain their respective terms. The LINKX validation subset can be replayed with `python src/linkx_screen.py cora`. The [additional convergence checks](BASELINE_CHECKS.md) have their own output directory.

## Run multiple jobs

List the registered commands before launching a group. Add `--run` to execute the listed commands sequentially, with a fresh Python process for each job. The baseline group follows the archived split list. Use a fresh output directory for a new study. The baseline and validation runners protect existing records against overwrites.

```bash
python tools/run_suite.py main
python tools/run_suite.py baselines --graph cora
python tools/run_suite.py analysis
python tools/run_suite.py validation --graph texas
```

After the matching training jobs finish, use `python tools/compare.py --local` and `python tools/ablation_table.py --local` to summarize fresh outputs. These options require complete inputs for their comparisons. The source checks in the main and analysis entry points bind the distributed code and configuration. Keep the line endings specified by Git.

## Experiment guide

| Experiment | Entry point | Scope |
|---|---|---|
| Main benchmark | [train.py](src/train.py) | 14 graphs, 135 runs |
| Test ablations and controlled analyses | [analysis.py](src/analysis.py) | [Plan](config/analysis.json) with 360 ablations, 240 depth runs, 180 basis comparisons, 20 quadratic attention controls, 12 edge interventions and 630 sensitivity runs |
| Independent depth controls | [baseline_depth.py](src/baseline_depth.py) | [GCN, GAT and GPFN depth and representation metrics](BASELINE_DEPTH.md) |
| Additional experiments | [supplements.py](src/supplements.py) | [True directed depth, filtering interventions, extended ablations and scarce labels](docs/supplements.md) |
| Calibrated model in Appendix E | [validate.py](src/validate.py) | [177 validation records](reference/validation.csv) comprising 35 full models, 140 ablations and two matched noise interventions |

The analysis plan enumerates scheduled jobs. The reference files contain observed measurements and can cover fewer runs. The [calibrated model](src/calibrated.py) uses validation data to calibrate view fusion. Its seven-graph validation scores are separate from the fourteen-graph test benchmark. To reproduce one calibration run, use `python src/validate.py --task clean__texas__full__s00`.

## Figures and case studies

```bash
python plotting/run.py
```

This command reconstructs Figures 2–8 from the archived measurements and coordinates. It exports complete PNG and PDF figures, including axes, labels and error bars. See the [plotting guide](plotting/README.md) for font requirements and byte-level verification. Figure 1 is a conceptual illustration.

For fresh case-study inputs, run `python tools/cases.py` after the CiteSeer and Chameleon split-zero fits. Run `python tools/embedding.py` after the Cora and Chameleon split-zero fits for SPGCF, GCN, LSGNN and GPFN. Both scripts write to `results/cases/`. The original plotting inputs remain available for comparison.

The project distributes source code and numeric summaries. Raw graphs, fitted checkpoints, machine-specific training caches and submission correspondence are excluded. Timings depend on the CPU, thread count and operating system.
