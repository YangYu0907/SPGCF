"""Recover Figure 7 coordinates and unprojected-space diagnostics on matched nodes."""

from pathlib import Path as P
import argparse
import hashlib
import json
import numpy as np

ROOT = P(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--main",
        type=P,
        default=ROOT / "results/benchmark/SPGCF/results",
        help="Folder of completed main__GRAPH__s00.json files",
    )
    parser.add_argument(
        "--output",
        type=P,
        default=ROOT / "results/cases",
        help="Destination for regenerated numerical inputs",
    )
    parser.add_argument(
        "--baselines",
        type=P,
        default=ROOT / "artifacts/baselines",
        help="Root of METHOD/GRAPH/split0_outputs.npz artifacts",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    return args


def secure(artifacts, name):
    record = artifacts[name]
    path = P(record["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Artifact checksum mismatch: {path}")
    return path


def main():
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score, davies_bouldin_score
    from threadpoolctl import threadpool_limits
    from inspect import signature

    args = parse_args()
    out, W = args.main, args.output
    data = {}
    metrics = {}
    with threadpool_limits(limits=1):
        for g in ["cora", "chameleon"]:
            results = json.loads((out / f"main__{g}__s00.json").read_bytes())
            assert (
                results["status"] == "completed"
                and results["task"]["dataset"] == g
                and results["task"]["split"] == 0
            )
            pred = np.load(secure(results["artifacts"], "predictions"))
            for m in ["GCN", "LSGNN", "GPFN", "SPGCF"]:
                file = args.baselines / m / g / "split0_outputs.npz"
                a = pred if m == "SPGCF" else np.load(file)
                y = a["y"].astype(int) if m != "SPGCF" else data[g]
                if g not in data:
                    data[g] = y
                emb = a["embedding"].astype(np.float64)
                print(g, m, emb.shape, np.unique(y), flush=True)
                assert (
                    np.array_equal(data[g], y)
                    and np.all(y >= 0)
                    and np.array_equal(a["test_mask"], pred["test_mask"])
                )
                assert np.array_equal(y[pred["test_mask"]], pred["test_labels"])
                tag = g + "_" + m
                metrics[tag] = [
                    float(silhouette_score(emb, y, metric="euclidean")),
                    float(davies_bouldin_score(emb, y)),
                ]
                arg = (
                    "max_iter" if "max_iter" in signature(TSNE).parameters else "n_iter"
                )
                tsne = TSNE(
                    n_components=2,
                    perplexity=30,
                    init="pca",
                    learning_rate="auto",
                    random_state=20261201,
                    n_jobs=1,
                    **{arg: 1000},
                )
                data[tag] = tsne.fit_transform(emb)
                print(tag, metrics[tag], flush=True)
                if a is not pred:
                    a.close()
            pred.close()
    np.savez_compressed(W / "embedding.npz", **data)
    (W / "embedding.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
