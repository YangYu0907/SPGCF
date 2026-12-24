# Supplementary analyses for Tables S31–S33

Extract the research data archive. From its root directory, run the following command with Python 3.12.16 and NumPy 2.3.5 to regenerate the three display tables and the six supporting CSV files in statistics/results/.

```sh
python -B statistics/rebuild.py
```

The script uses only the files in this data package. The archived comparisons are unchanged. Each unit of analysis is a graph. The input files use the archive identifiers listed in index.csv.

## Refitted components and propagation depth

- Tables S31 and S33 use paired differences in paper/figures/Fig3_paired_effects.csv. The two contrasts are full model minus No filter (no_psgf) and full model minus No RFA (no_rfa). Both use all twelve graphs in Table 4. results/ablation_effects.csv gives effect estimates and two-sided exact signed-rank tests with the original two-comparison Holm adjustment.
- results/ablation_groups.csv joins the paired differences to paper/tables/Table_2.csv (input asymmetry and training-edge homophily, Table S2) and paper/tables/Table_B1.csv (local encoder, Table S7). Each graph belongs to one group per partition. Directional encoders use the GCN and Mean configurations in this panel. Groups are descriptive.
- results/depth_effects.csv aggregates the ten within-split differences at each graph and propagation depth from paper/figures/Fig4_pairs.csv (Figure 3). The depth and spectral order change together.

## SPGCF versus LSGNN across graphs

These post hoc diagnostics supplement the original tests. Each graph contributes one test-score difference, SPGCF minus LSGNN, in percentage points (pp). The comparisons share graphs. Their results describe the selected benchmarks under the assumptions below.

### Run the LSGNN analysis separately

Extract the research data archive and run this command from the folder containing this file. The script locates the data root by looking for `paper/current/folds.csv` in its own folder and ancestors.

```sh
python compare_lsgnn.py --out rebuilt
```

If the script and data are in separate directories, add `--root /path/to/extracted/data`. The archived outputs are in `results/`. The only third-party dependency is NumPy. The reference run used Python 3.12.16 and NumPy 2.3.5. Use the same versions to compare the Monte Carlo counts exactly. No training or network access is required.

### Inputs and outputs

- `paper/current/primary12.json` and `paper/current/common14.json` supply the graph order and archived differences for cross-checking. The script computes all means from `test_pct` in `paper/current/folds.csv` at the stored precision and checks the split identifiers, hashes and metrics. Each mean uses ten splits, except on ogbn-arxiv, where five initializations share one temporal split.
- `results/graph_differences.csv` lists both graph means and their difference. The 12- and 14-graph panels report ROC-AUC on Minesweeper and accuracy elsewhere on the same percentage scale. The corresponding 11- and 13-graph subsets omit Minesweeper to isolate accuracy.
- `results/paired_effects.csv` reports the mean, raw median and paired Hodges–Lehmann estimate alongside pointwise signed-rank intervals. Positive values favor SPGCF.
- `results/bayesian_signed_rank.csv` reports two ways to summarize the Bayesian signed-rank posterior. All probabilities and Monte Carlo standard errors are on the 0–1 scale.

### Paired effects and pointwise intervals

For graph differences d₁,…,dₙ, the paired [Hodges–Lehmann estimator](https://doi.org/10.1214/aoms/1177704172) is the median of the N = n(n+1)/2 Walsh averages (dᵢ+dⱼ)/2 with i ≤ j. It estimates a pseudomedian. The raw median instead summarizes individual graph differences.

We [invert the two-sided signed-rank test](https://doi.org/10.1080/01621459.1972.10481279) at nominal 95% confidence. Let T be the sum of a uniformly sampled subset of ranks 1,…,n. The script counts subsets exactly and finds the largest c with Pr(T ≤ c) ≤ 0.025. With one-based indices in the sorted Walsh averages, the endpoints are c+1 and N−c. The [attained confidence level](https://www.stat.umn.edu/geyer/s06/5601/examp/signrank.html) is 1−2Pr(T ≤ c). There are no zero differences or tied absolute ranks. Coverage uses the working model of independent continuous graph differences symmetric about a common location. The observed benchmarks may depart from this model. Coverage is pointwise and unadjusted for multiple comparisons.

### Bayesian signed rank

Following [Benavoli et al. (2017), Eq. (11)](https://www.jmlr.org/papers/volume18/16-305/16-305.pdf#page=22), augment the graph differences with a single pseudo-observation of zero pp. Draw weights w from Dirichlet(s,1,…,1), with the first entry corresponding to zero. The main diagnostic uses s = 1. The sensitivity analysis uses s = 0.5, as in §4.2.2 of the tutorial. We treat graph differences as exchangeable observations under this model and retain both region-of-practical-equivalence (ROPE) radii, 0.5 and 1.0 pp. These radii are exploratory.

Given weights w, index every ordered pair (i,j), including self-pairs and the pseudo-observation. Assign mass wᵢwⱼ to the average (dᵢ+dⱼ)/2. Sum these masses above +r, within [−r,+r] and below −r to obtain θ for SPGCF, the ROPE and LSGNN. No pair lies exactly on a boundary.

- `mean_*` is the exact posterior expectation of each regional mass. For a Dirichlet parameter vector α with total A, E[wᵢwⱼ] = αᵢ(αⱼ + 1{i=j}) / [A(A+1)].
- `largest_*` estimates the posterior probability that the corresponding regional mass is the largest of the three. It uses the same decision rule as [baycomp, Posterior.probs](https://github.com/janezd/baycomp/blob/master/baycomp/multiple.py). The largest mass can be below 0.5. The script checks for ties. The columns `count_*` and `mcse_*` give counts and binomial Monte Carlo standard errors for these frequencies.
- Each panel and prior strength uses 2,000,000 draws in blocks of 20,000. NumPy PCG64 receives the integer sequence [20261224, n, 2s]. The two radii share each draw. The worst-case Monte Carlo standard error is 0.000354, or about 0.0354 percentage points. This is simulation error only.

For example, with 14 graphs, s = 1 and r = 0.5 pp, the SPGCF region has expected mass 0.5917 and is largest in 0.8956 of draws. Both summaries describe the distribution of pair averages on the selected benchmark panel. The original multiplicity-adjusted comparisons remain the primary tests.
