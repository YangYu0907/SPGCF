# Supplemental baseline checks

These experiments are separate from the primary comparison. The original benchmark results remain in their own output directory. All commands below run from the repository root. The graph cache must include the original typed ACM graph used by Simple-HGN.

```sh
python tools/prepare_data.py ogbn_arxiv hin_acm
python src/baseline_checks.py list
python src/baseline_checks.py validation
python src/baseline_checks.py select
python src/baseline_checks.py formal
```

For a single record use `python src/baseline_checks.py validation --job dir_lr001` or `python src/baseline_checks.py formal --job dir_lr001__ogbn_arxiv__s00`. Separate invocations permit fresh processes for each fit. The complete manifest is `config/baseline_checks.json`. The list command requires no datasets.

Eight configurations were screened on split 0 at seed 20261201. Dir-GNN used two learning rates on ogbn-arxiv with normalization and patience 200. GCN compared 128 and 256 hidden units and two and three layers on ogbn-arxiv, with hidden-layer batch normalization before ReLU. Simple-HGN on ACM compared two learning rates with gradient norm clipping at 5. Validation accuracy determines the winner in each group. Ties favor fewer parameters, smaller hidden width, fewer layers and then the lexicographically first ID, in that order.

The select command recomputes this choice from the eight validation records. The formal command replays the original choices fixed in the manifest, independently of local screen results. It covers five temporal-split seeds each for Dir-GNN and GCN and ten ACM splits for Simple-HGN. Each run restores its first highest-validation checkpoint, verifies the validation predictions and evaluates the test labels once. Accuracy is reported in percent. The output directory is `results/baseline_checks/`, with separate validation and formal directories. Each completed job has a JSON record. Formal jobs also save the model state, and split 0 saves predicted labels, logits, embeddings and masks. Execution time depends on hardware.
