"""Reproduce depth controls and recompute split-zero diagnostics from stored embeddings."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "config/baseline_depth.json").read_bytes())
OUT = ROOT / "results/baseline_depth"
FIELDS = (
    "normalized_deviation",
    "rownorm_normalized_deviation",
    "mad_edge",
    "rw_normalized_energy",
)


def fit(task, split):
    from data_protocol import load_dataset, release_dataset, atomic_json
    from run_baselines import run_one

    folder = OUT / task["id"]
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"split_{split:02d}.json"
    if dest.exists():
        raise FileExistsError(dest)
    cfg = dict(
        task["config"], artifact_root=str(folder / "artifacts"), validation_only=False
    )
    data = load_dataset(task["graph"], split=split)
    try:
        result = run_one(task["model"], data, split, cfg, folder)
        if result["seed"] != PLAN["seeds"][split]:
            raise ValueError("Seed mismatch")
        atomic_json(dest, result)
        print(dest, result["test_metric_pct"])
    finally:
        release_dataset(data)


def reference(h, edges, deg):
    # Independent moment and dot-product identities. Compute squared differences directly
    # for the historical symmetric Dirichlet energy, not using any evaluation score.
    norms = np.linalg.norm(h, axis=1, keepdims=True)
    u = np.divide(h, norms, out=np.zeros_like(h), where=norms != 0)

    def centered(x):
        den = np.sum(x * x)
        return float(np.sqrt(max(0.0, 1 - np.sum(x.sum(axis=0) ** 2) / (len(x) * den))))

    dots = energy = 0.0
    v = h / np.sqrt(deg)[:, None]
    for b in range(0, edges.shape[1], 2048):
        i, j = edges[:, b : b + 2048]
        dots += float(np.sum(u[i] * u[j]))
        energy += float(np.sum((v[i] - v[j]) ** 2))
    total = int(edges.shape[1])
    return (
        centered(h),
        centered(u),
        1.0 - dots / total,
        (float(deg @ np.sum(u * u, axis=1)) * 0.5 - dots) / total,
    ), energy / len(h)


def read_graph(folder, graph):
    path = folder / (graph + ".pt")
    raw = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    n = len(raw["x"])
    arcs = raw["edge_index"].numpy()
    arcs = arcs[:, arcs[0] != arcs[1]]
    edges = np.unique(np.sort(arcs, axis=0), axis=1)
    deg = np.bincount(edges.ravel(), minlength=n)
    if (
        len(deg) != n
        or deg.min() <= 0
        or edges.shape[1] != {"cora": 5278, "chameleon": 31371}[graph]
    ):
        raise ValueError(f"Incompatible graph {graph}")
    return arcs, edges, deg


def measure(tasks, base, data):
    from diagnostics import extra_metrics

    torch.set_num_threads(1)
    graphs = {}
    rows = []
    for task in tasks:
        g, m, k = task["graph"], task["model"], task["depth"]
        if g not in graphs:
            graphs[g] = read_graph(data, g)
        arcs, edges, deg = graphs[g]
        folder = base / task["id"]
        if not folder.exists():
            # Accept an archived directory with a configuration hash suffix.
            folders = list(base.glob(task["id"] + "_*"))
            if len(folders) != 1:
                raise FileNotFoundError(folder)
            folder = folders[0]
        record = json.loads((folder / "split_00.json").read_bytes())
        if (record["dataset"], record["method"], record["split"], record["seed"]) != (
            g,
            m,
            0,
            PLAN["seeds"][0],
        ):
            raise ValueError("Unexpected source record")
        if any(
            record["config"].get(key) != value for key, value in task["config"].items()
        ):
            raise ValueError("Configuration mismatch")
        with np.load(
            folder / "artifacts" / m / g / "split0_outputs.npz", allow_pickle=False
        ) as f:
            h = np.asarray(f["embedding"], dtype=np.float64)
        if h.shape != (len(deg), record["embedding_width"]) or not np.isclose(
            float(np.sum(h * h)),
            record["embedding_squared_frobenius"],
            rtol=2e-12,
            atol=1e-15,
        ):
            raise ValueError("Embedding mismatch")
        vals = extra_metrics(h, arcs)
        ref, legacy = reference(h, edges, deg)
        if not np.isclose(legacy, record["dirichlet_energy"], atol=1e-10, rtol=1e-5):
            raise ValueError("Dirichlet energy mismatch")
        errors = [abs(vals[key] - value) for key, value in zip(FIELDS, ref)]
        if max(errors) > 1e-10:
            raise ValueError("Diagnostic cross-check failed")
        rows.append(
            dict(
                dataset=g,
                method=m,
                K=k,
                split=0,
                seed=record["seed"],
                nodes=len(h),
                width=h.shape[1],
                edges=edges.shape[1],
                **vals,
                saved_dirichlet_energy=record["dirichlet_energy"],
                recomputed_dirichlet_energy=legacy,
                max_reference_delta=max(errors),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["list", "fit", "metrics"])
    parser.add_argument("--task", choices=[t["id"] for t in PLAN["tasks"]])
    parser.add_argument("--split", type=int, choices=range(10))
    parser.add_argument(
        "--archive", type=Path, default=OUT, help="Source directory for metrics"
    )
    parser.add_argument(
        "--processed",
        type=Path,
        default=ROOT / "data/processed",
        help="Prepared graph directory for metrics",
    )
    parser.add_argument("--csv", type=Path, default=OUT / "metrics.csv")
    args = parser.parse_args()
    tasks = [t for t in PLAN["tasks"] if args.task in (None, t["id"])]
    if args.mode == "list":
        for t in tasks:
            print(t["id"], len(t["observed_splits"]), "/ 10 recorded")
    elif args.mode == "fit":
        if not args.task or args.split is None:
            parser.error("fit requires --task and --split")
        if args.split not in tasks[0]["observed_splits"]:
            parser.error("This split has no completed reference fit")
        fit(tasks[0], args.split)
    else:
        if args.split is not None:
            parser.error("Only split 0 contains exported embeddings")
        rows = measure(tasks, args.archive, args.processed)
        args.csv.parent.mkdir(exist_ok=True, parents=True)
        with args.csv.open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("Measured", len(rows), "saved embeddings:", args.csv)


if __name__ == "__main__":
    main()
