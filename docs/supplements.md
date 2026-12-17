# Additional experiments

The commands below run from the repository root. They use the data bundles and environment of the main experiments. Each invocation fits one model. The initialization seed is 20261201 plus the split index. The default is four CPU threads.

```bash
python src/supplements.py --list
python src/supplements.py --list --study filter
python src/supplements.py --check scarce_cornell_full_00
python tests/check_supplements.py
python src/supplement_tables.py --reference
```

The first two commands list fit identifiers. The third checks split identity and training-label allocation without fitting a model. The fourth checks forward computations on CiteSeer and Chameleon. The last command uses only the four CSV files in `reference/`.

| Study | Additional fits | Endpoint | Other observations used |
|---|---:|---|---|
| `depth` | 8 | Chameleon validation accuracy | None |
| `filter` | 30 | Cora and CiteSeer validation accuracy | 10 full-model and 5 CiteSeer no-PSGF validation scores |
| `scarce` | 180 | Validation accuracy or ROC-AUC | Includes the initial 30 Cora and Chameleon fits |
| `extended` | 320 | Held-out accuracy or ROC-AUC | 330 active ablations on the original six graphs and paired full-model controls |

There are 538 distinct supplemental fit IDs, including the initial low-label runs. The two expanded panels are exploratory. The CSV snapshots contain the measured results available when the files were exported. In particular, `extended.csv` has 541 of 650 ablations and `scarce.csv` has 165 of 180 fits. The summary prints paired contrasts only when all required splits are present. It uses ROC-AUC on Minesweeper and accuracy elsewhere. Scores are percentages and differences are in percentage points.

## Run individual fits

```bash
python src/supplements.py --task depth_8_full
python src/supplements.py --task depth_8_no_rfa
python src/supplements.py --task filter_citeseer_output_off_00
python src/supplements.py --task filter_cora_init_minus1_00
python src/supplements.py --task scarce_cornell_full_00
python src/supplements.py --task extended_texas_undirected_01
python src/supplement_tables.py
```

The extended task in this example requires the corresponding full-model run on Texas split 1. The last command reads local results only. Each new result is stored in `results/supplements/<id>.json`. Existing files are protected against accidental reruns. To run the inventory sequentially after the main controls are ready, save the following snippet in the repository root and run it with the same Python interpreter.

```python
from pathlib import Path
import subprocess
import sys

cmd = [sys.executable, "src/supplements.py"]
for name in subprocess.check_output(cmd + ["--list"], text=True).splitlines():
    if not (Path("results/supplements") / (name + ".json")).exists():
        subprocess.run(cmd + ["--task", name], check=True)
```

## Directed depth

The Chameleon experiment uses split 0 with 8, 16, 32 or 64 directed layers. The model constructs the entire chain before initialization and counts visits to every layer on each forward pass. Both arms use the same depth. The comparison removes residual feature augmentation.

At the epoch chosen by validation, the diagnostic records the concatenated output and the last directed state before maximum pooling. The NPZ file stores these arrays as `embedding` and `last_directional`, together with `edge_index`. The shared `extra_metrics` implementation uses the loop-free undirected union and FP64 arithmetic. It reports normalized deviation, deviation after row normalization, edge MAD, normalized energy and the number of zero rows. The archived values are in `directed_depth.csv`.

## Filtering and fusion

The CiteSeer factorial contrasts independently switch attention presmoothing and output propagation. The full model has both active. The standard no-PSGF ablation disables both. The two additional fits per split keep just one operation active. In `output_off`, attention still sees the two-hop presmoothed inputs. In `presmooth_off`, the model still propagates the classification logits. The reported interaction is the output-filter effect with presmoothing minus that effect without presmoothing.

Two further conditions on Cora and CiteSeer interpolate between raw and propagated logits. A learned sigmoid starts at a logit of zero or minus one. Its scalar parameter belongs to the spectral optimizer group. The summary recovers accuracy from integer validation counts. Each split's fusion margin is the fused accuracy minus the higher of the two single-view accuracies on that split. The reported margin averages these five paired differences. The controls are read from the main and analysis outputs. Only validation scores enter this comparison.

## Limited supervision and expanded ablations

The limited-supervision experiment retains 10% of the existing training indices on splits 0 through 4. It rounds the total budget to the nearest integer, allocates class quotas by largest remainder and repairs a zero quota by moving one slot from an overallocated class. Sampling uses a separate NumPy generator with seed 20261215 plus the split index. The validation set is fixed. The discarded training labels are masked, and the full model, no-SPCL and naive-SPCL conditions share the same reduced training mask. The expected hashes for all 60 masks are in `config/low_label_masks.json`.

The expanded ablations add Cornell, Texas, Minesweeper, Physics, ACM and DBLP to Cora, CiteSeer, PubMed, Chameleon, Squirrel and Actor. Each graph contributes ten matched splits for five common ablations. The direction comparison applies only to Chameleon, Squirrel, Actor, Cornell and Texas. The main analysis supplies the original six graphs. The additional fits use the corresponding full-model configuration and split. The implementation loads the final test labels after restoring and checking the selected checkpoint. ACM and DBLP also record global and local relation weights. A positive paired difference favors the full model.
