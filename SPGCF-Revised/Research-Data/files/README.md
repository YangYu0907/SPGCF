# SPGCF: Spectral Propagation with Graph-Calibrated Fusion for Node Classification

## Finding a result

Start with index.csv. It links the 7 figures and 38 tables in the main article and supplementary material to the versioned source records. Labels prefixed with S appear in the supplementary material. The original files retain their repository names. Tables S31–S33 use their article labels. The first figure is a diagram. Tables S1 and S6 define notation and contain no experimental results.

The 36 numerical and configuration tables preserve the text and precision displayed in the article. Read CSV files as UTF-8 and import their columns as text to preserve signs, identifiers and trailing zeros. The article reports scores in percent and paired score differences in percentage points. The manuscript specifies the metric and the split or seed count for each comparison.

## Records

- paper/current/folds.csv contains per-split validation and test scores, split identifiers and source checksums. paper/current/measurements.csv lists resource measurements. Their row counts differ because not every score has an associated timing measurement. Use the timing protocols in Section S4.3.
- paper/current/ranks.csv gives per-graph mean scores and ranks. primary12.json and common14.json describe the two comparison panels.
- paper/figures contains the eight CSV inputs for the six empirical plots. The figure PDFs are provided separately.
- paper/table_inputs contains graph structure and fitted model quantities. paper/tables and paper/supplement/tables contain display matrices.
- paper/supplement/inputs contains timing, paired filter and fusion results, operator diagnostics and summaries for the low-label and perturbed-edge analyses. In matched.csv each row corresponds to one graph and one split. The columns dual and equal share the fitted classifiers and differ in the weighting rule.
- case_study/distance.csv gives the spatial response for each split on CiteSeer.
- DATASETS.md identifies the original graph providers and the preparation procedure. Run the commands it describes from the code repository. Obtain the benchmarks under the terms set by their providers.

## Code and integrity

https://github.com/YangYu0907/SPGCF/tree/0242d3db672209ac4887bca26941c2a391a7cfce/SPGCF-Revised

The paper/ and case_study/ paths follow SPGCF-Revised at the linked commit. The statistics/ directory is included with this submission. It contains the analysis scripts, effect estimates and simulation output for Tables S31–S33. See statistics/README.md for the commands. The code repository includes the plotting and table construction scripts and the full environment specifications. The article's numbering is given in index.csv. SHA256SUMS.txt lists the checksum of each other file in this package.
