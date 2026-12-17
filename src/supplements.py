"""Reproduce directed depth, filtering, extended ablations and scarce supervision."""
from __future__ import annotations
import argparse
import hashlib
import math
import os
from functools import partial
from pathlib import Path

import train

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "supplements"
MASKS = ROOT / "config" / "low_label_masks.json"
ORIGINAL = ("cora", "citeseer", "pubmed", "chameleon", "squirrel", "actor")
EXTENDED = ("cornell", "texas", "minesweeper", "physics", "hin_acm", "hin_dblp")
DIRECTED = ("chameleon", "squirrel", "actor", "cornell", "texas")
COMMON = ("no_psgf", "no_attention", "no_rfa", "no_spcl", "naive_spcl")
SCARCE = ("full", "no_spcl", "naive_spcl")
GATES = {"init0": 0.0, "init_minus1": -1.0}


def inventory():
    """One process per new fit. The initial six-graph ablations are read separately."""
    for depth in (8, 16, 32, 64):
        for variant in ("full", "no_rfa"):
            yield f"depth_{depth}_{variant}", ("depth", "chameleon", variant, 0, depth)
    for dataset in ("citeseer", "cora"):
        for variant in (("presmooth_off", "output_off") if dataset == "citeseer" else ()) + tuple(GATES):
            for i in range(5):
                yield f"filter_{dataset}_{variant}_{i:02}", ("filter", dataset, variant, i, None)
    for dataset in ORIGINAL + EXTENDED:
        for variant in SCARCE:
            for i in range(5):
                yield f"scarce_{dataset}_{variant}_{i:02}", ("scarce", dataset, variant, i, None)
    for dataset in EXTENDED:
        for variant in COMMON + (("undirected",) if dataset in DIRECTED else ()):
            for i in range(10):
                yield f"extended_{dataset}_{variant}_{i:02}", ("extended", dataset, variant, i, None)


def mask_hash(mask):
    return hashlib.sha256(mask.cpu().contiguous().numpy().tobytes()).hexdigest()


def reduce_labels(prep, dataset, i):
    from label_sampling import sample
    tr, va, y = prep["masks"][i]
    keep, details = sample(tr, y, i)
    expected = train.read(MASKS)[dataset][str(i)]
    fields = dict(train_initial_sha=mask_hash(tr), val_sha=mask_hash(va),
                  train_sha=mask_hash(keep), train_used=int(keep.sum()),
                  sample_seed=details["sample_seed"])
    if fields != expected or (keep & ~tr).any():
        raise ValueError("Unexpected low-label split")
    y = y.clone()
    y[~(keep | va)] = -1
    prep["masks"][i] = keep, va, y
    prep["formal_masks"][i]["train"] = keep
    return dict(fields, train_original=int(tr.sum()), quotas=details["quotas"],
                quota_repaired=details["quota_repaired"])


def control(dataset, i):
    ref = next(t for t in train.tasks() if t["dataset"] == dataset and t["split"] == i)
    main = train.validate_result(train.OUTPUT, ref, train.binding(), artifacts=False)
    if main is None:
        raise FileNotFoundError("Run the matching main task first: " + ref["id"])
    return main


def run(task, identity, threads, check_only=False):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(threads)
    os.environ["KMP_BLOCKTIME"] = "0"
    import numpy as np
    import torch
    import protocol
    import spgcf as release
    from diagnostics import extra_metrics
    from supplement_layers import FilterStudy, DirectedDepth

    study, dataset, variant, i, depth = identity
    dest = OUTPUT / (task + ".json")
    if not check_only and dest.exists():
        raise FileExistsError(dest)
    train.binding()
    train.set_execution(threads, None)
    cfg = train.CONFIG.copy()
    cfg.update(cfg.pop("dataset_configs")[dataset])
    if cfg.pop("hidden") != 64:
        raise RuntimeError("Unexpected hidden width")
    original_depth = cfg.pop("K")
    cfg["K_override"] = original_depth if depth is None else depth
    if study == "filter":
        cfg["ablation"] = "no_psgf" if variant == "output_off" else "full"
        factory = partial(FilterStudy, presmooth=variant != "presmooth_off", gate_init=GATES.get(variant))
    else:
        cfg["ablation"] = variant
        factory = DirectedDepth if study == "depth" else None

    prep = protocol.load_golden_fix_prep(dataset, K=cfg["K_override"], label_access="train_val", split=i)
    try:
        train.set_execution(threads, None)
        md = prep["metadata"]
        expected = train.read(train.PLAN)["split_sha256"][f"main__{dataset}__s{i:02d}"]
        if (md["selected_split"] != i or md["label_access"] != "selected_split_train_val"
                or md["split_sha256"] != expected):
            raise ValueError("Unmatched split")
        subset = reduce_labels(prep, dataset, i) if study == "scarce" else None
        tr, va, y = prep["masks"][i]
        if ((tr & va).any() or (y[~(tr | va)] != -1).any() or (y[tr | va] < 0).any()
                or any((z != -1).any() for j, (_, _, z) in enumerate(prep["masks"]) if j != i)):
            raise ValueError("Label visibility mismatch")
        if cfg["local_conv"] in ("dir_sage", "dir_gat_sep"):
            release.prepare_sage_operators(prep)
        kind = prep["metric"]
        if kind != ("roc_auc" if dataset == "minesweeper" else "accuracy"):
            raise ValueError("Metric mismatch")
        if check_only:
            print(task, "prepared", "train", int(tr.sum()), "validation", int(va.sum()), kind)
            return
        main = control(dataset, i) if study == "extended" else None
        seed = cfg["seed_base"] + i
        row = dict(task=task, study=study, dataset=dataset, variant=variant, metric=kind,
                   split=i, seed=seed, split_sha256=expected, config=cfg, sample=subset, n_valid=int(va.sum()))

        def metric(z, labels, mask):
            if not torch.equal(va, mask):
                raise RuntimeError("Expected the validation mask")
            return train.metric(z, labels, mask, kind)

        @torch.no_grad()
        def capture(record, model, confidence):
            if (record["seed"] != seed or record["split"] != i or
                    model.ablation != cfg["ablation"] or "training" in row):
                raise RuntimeError("Unexpected selection callback")
            model.eval()
            if study == "depth":
                out, hd = model.restored_views(prep, confidence)
                if (model.counts["train_passes"] != record["epochs_run"] or
                        model.counts["eval_passes"] != len(record["validation_history"]) + 1):
                    raise RuntimeError("Unexpected directed forward count")
                edge = prep["edge_index_ns"].cpu().numpy()
                h, last = out["embedding"].cpu().numpy(), hd.cpu().numpy()
                row.update(metrics=extra_metrics(h, edge),
                           last_directional_metrics=extra_metrics(last, edge),
                           depth_audit=model.counts)
                OUTPUT.mkdir(parents=True, exist_ok=True)
                np.savez(dest.with_suffix(".npz"), embedding=h, last_directional=last, edge_index=edge)
            else:
                out = model(prep, confidence)
            for field, key in (("val_score", "logits"), ("validation_global", "logits_g"),
                               ("validation_local", "logits_l")):
                observed = metric(out[key], y, va)
                if not math.isfinite(observed) or abs(observed - record[field]) > 2e-5:
                    raise RuntimeError("Selected checkpoint metric mismatch")
            if study == "filter" and variant in GATES:
                record["a_post"] = float(torch.sigmoid(model.theta_g_post_r1))
                record["theta_g_post_r1"] = float(model.theta_g_post_r1)
                record["gate_init"] = GATES[variant]
            if study == "extended":
                if (main["final_test"]["metric"] != kind or main["training"]["seed"] != seed
                        or main["dataset_metadata"]["split_sha256"] != expected):
                    raise ValueError("Mismatched main control")
                # Test labels are obtained only after validation selection and replay.
                mask, test_y = protocol.load_test_labels(prep, i)
                score = protocol.classification_metric(out["logits"][mask], test_y, kind)
                base = main["final_test"]["score_percent"]
                row.update(test_score=score, full_test_score=base, delta_pp=base-score,
                           final_test=dict(metric=kind, score_percent=score, used_for_selection=False))
                if cfg["relation_fusion"] == "semantic_attn":
                    weights = out["relation_weights"]
                    if weights.shape != (2, 3) or not torch.allclose(weights.sum(1), weights.new_ones(2)):
                        raise ValueError("Invalid relation weights")
                    row.update(relation_names=prep["relation_names"], relation_weights=weights.tolist())
            row.update(training=record, val_score=record["val_score"])

        release.eval_golden(prep, splits=[i], split_callback=capture, validation_metric_fn=metric,
                            model_factory=factory, **cfg)
        if "training" not in row:
            raise RuntimeError("No restored checkpoint")
        train.atomic_json(dest, dict(row, status="completed"))
        print(dest, row["val_score"])
    finally:
        protocol.release_golden_fix_prep(prep)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--list", action="store_true", help="Print one new fit ID per line")
    modes.add_argument("--task", metavar="ID", help="Run one fit")
    modes.add_argument("--check", metavar="ID", help="Check the data and split without fitting")
    ap.add_argument("--study", choices=("depth", "filter", "scarce", "extended"), help="Filter --list")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    jobs = dict(inventory())
    if args.list:
        for job, identity in jobs.items():
            if not args.study or args.study == identity[0]:
                print(job)
        return
    name = args.task or args.check
    if name not in jobs or args.threads < 1 or args.study:
        ap.error("Use a registered ID from --list and a positive thread count")
    run(name, jobs[name], args.threads, bool(args.check))


if __name__ == "__main__":
    main()
