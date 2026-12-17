"""Screen and reproduce three supplemental baselines in an isolated output tree."""

from __future__ import annotations
import argparse, gc, json, os, time, random, statistics
from pathlib import Path

for k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[k] = "4"
os.environ["KMP_BLOCKTIME"] = "0"

import numpy as np
import torch
import torch.nn.functional as F
import baseline_models as bm
import data_protocol as dp
import baseline_recipes as recipes

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "config/baseline_checks.json").read_bytes())

OUT = ROOT / "results" / "baseline_checks"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load_inputs(job):
    SPLITS = json.loads((ROOT / "tools/dataset_digest.json").read_bytes())["graphs"]
    dataset = job["dataset"]
    s = job["split"]
    data = dp.load_dataset(dataset, label_access="train_val", split=s)
    check(
        data["metadata"]["split_sha256"] == SPLITS[dataset]["mask_sha256"],
        "Unexpected partition",
    )
    if dataset == "hin_acm":
        typed = torch.load(
            ROOT / "data/raw_expanded/hgb/acm/processed/data.pt",
            weights_only=False,
            mmap=True,
        )[0]
        data["hetero_raw"] = {
            k: {key: v[key] for key in ("x", "num_nodes", "edge_index") if key in v}
            for k, v in typed.items()
            if isinstance(k, tuple) or isinstance(k, str) and not k.startswith("_")
        }
        data["target_type"] = "paper"
    return data


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def model_for(j, data):
    cfg = j["config"]
    if j["method"] != "GCN":
        return bm.make_baseline(j["method"], data, cfg)

    class GCNBN(bm.GCN):
        """Original symmetric normalized GCN, BN on hidden layers before ReLU only."""

        def __init__(self, bundle, c):
            super().__init__(bundle, c)
            self.bns = torch.nn.ModuleList(
                [torch.nn.BatchNorm1d(self.hidden) for _ in self.linears[:-1]]
            )

        def forward(self, x, edge_index, aux=None):
            self.last_embedding = None
            for i, (lin, bias) in enumerate(zip(self.linears, self.biases)):
                x = F.dropout(x, self.dropout, self.training)
                x = torch.sparse.mm(self.a, lin(x))
                x.add_(bias)
                if i < len(self.bns):
                    x = F.relu(self.bns[i](x), inplace=True)
                    self.last_embedding = x
            return x

    return GCNBN(data, cfg)


def checked_masks(data):
    m = data["masks"][0]
    tr, val = m["train"], m["val"]
    visible = tr | val
    y = data["y"]
    check(
        not bool((tr & val).any())
        and not bool((visible & m["test"]).any())
        and bool((y[~visible] == -1).all())
        and bool((y[visible] >= 0).all()),
        "Protected label check failed",
    )
    return tr, val


def clear_embedding(model):
    # The training loop and validation evaluator only consume logits.
    model.last_embedding = None


def backward(model, opt, data, tr, cfg):
    model.train()
    opt.zero_grad(set_to_none=True)
    logits = model(data["x"], data["edge_index"])
    loss = F.cross_entropy(logits[tr], data["y"][tr])
    check(bool(torch.isfinite(loss)), "Nonfinite loss")
    clear_embedding(model)
    del logits
    loss.backward()
    if cfg.get("clip_grad_norm"):
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True
        )
    return float(loss.detach())


def evaluate(model, data, val):
    model.eval()
    with torch.no_grad():
        labels = data["y"][val]
        check(bool((labels >= 0).all()), "Redacted labels")
        logits = model(data["x"], data["edge_index"])[val]
        clear_embedding(model)
        check(bool(torch.isfinite(logits).all()), "Nonfinite validation logits")
        pred = logits.argmax(1)
        counts = torch.bincount(pred, minlength=data["num_classes"])
        return int((labels == pred).sum()) / len(labels) * 100, counts.tolist()


def due(cfg, e):
    return e == 1 or e % cfg["eval_every"] == 0 or e == cfg["epochs"]


def reached_patience(cfg, e, best):
    return e >= cfg["min_epochs"] and e - best >= cfg["patience"]


def train(job, data, tr, val):
    cfg = job["config"]
    seed_all(job["seed"])
    model = model_for(job, data)
    if "expected_parameters" in job:
        check(
            sum(q.numel() for q in model.parameters() if q.requires_grad)
            == job["expected_parameters"],
            "Parameter drift",
        )
    start = time.perf_counter()
    opt = recipes.optimizer_for(job["method"], model, cfg)
    check(
        type(opt) == torch.optim.Adam
        and all(
            g["lr"] == cfg["lr"] and g["weight_decay"] == cfg["weight_decay"]
            for g in opt.param_groups
        ),
        "Optimizer mismatch",
    )
    history = []
    step_ms = []
    best = None
    for epoch in range(1, cfg["epochs"] + 1):
        tic = time.perf_counter()
        loss = backward(model, opt, data, tr, cfg)
        opt.step()
        step_ms.append(1000 * (time.perf_counter() - tic))
        if not due(cfg, epoch):
            continue
        score, counts = evaluate(model, data, val)
        row = dict(
            epoch=epoch, loss=loss, val_score=score, val_pred_class_counts=counts
        )
        history.append(row)
        if best is None or score > best["val_score"]:
            best = row
            state = {k: x.detach().clone() for k, x in model.state_dict().items()}
        stop = reached_patience(cfg, epoch, best["epoch"])
        if epoch == 1 or epoch % 10 == 0 or epoch == cfg["epochs"] or stop:
            print(job["id"], epoch, score, best["val_score"], flush=True)
        if stop:
            break
    duration = time.perf_counter() - start
    del opt
    model.load_state_dict(state)
    model.eval()
    score, counts = evaluate(model, data, val)
    check(
        (score, counts) == (best["val_score"], best["val_pred_class_counts"]),
        "Validation replay mismatch",
    )
    check(
        all(
            torch.isfinite(x).all()
            for x in state.values()
            if torch.is_floating_point(x)
        ),
        "Nonfinite state",
    )
    stats = dict(
        history=history,
        best_epoch=best["epoch"],
        val_score=score,
        epochs_run=epoch,
        validation=dict(
            metric="accuracy",
            score_percent=score,
            best_epoch=best["epoch"],
            replayed=True,
            predicted_class_counts=counts,
        ),
        selection_rule="First maximum validation accuracy. Restore complete state including BN buffers.",
        first_epoch_predicted_classes=sum(
            v > 0 for v in history[0]["val_pred_class_counts"]
        ),
        best_epoch_predicted_classes=sum(v > 0 for v in counts),
        train_s=duration,
        training_s=duration,
        epoch_ms=statistics.median(step_ms),
        epoch_statistic="median",
        epoch_all_ms=step_ms,
        epoch_ms_mean=statistics.mean(step_ms),
        epoch_ms_median=statistics.median(step_ms),
        precompute_s=float(getattr(model, "precompute_s", 0.0)),
        params=sum(v.numel() for v in model.parameters()),
        param_bytes=sum(v.numel() * v.element_size() for v in model.parameters()),
    )
    return model, state, stats


def energy_stats(embedding, ei):
    # Same diagnostic operator as the main baseline diagnostics. Partition
    # dimensions for bounded FP64 memory at hidden=256; no change to training.
    a = bm.sparse_tensor(
        bm.adjacency(ei, len(embedding), loops=False, symmetric=True, norm="sym")
    ).double()
    diag = norm = 0.0
    for col in embedding.split(16, dim=1):
        h = col.double()
        diag += float((h * (h - torch.sparse.mm(a, h))).sum())
        norm += float(h.square().sum())
        del h
    n, d = embedding.shape
    energy = max(0.0, diag / n)
    return dict(
        embedding_width=d,
        embedding_squared_frobenius=norm,
        dirichlet_energy=energy,
        dirichlet_definition="tr(H^T (I-S_loop_free) H)/N, FP64 blocks on final embedding",
        dirichlet_energy_per_feature=energy / d,
        energy_per_feature=energy / d,
        dirichlet_rayleigh=energy * n / max(norm, 1e-30),
        energy_per_squared_frobenius=energy / max(norm, 1e-30),
    )


def export(job, model, state, data, target):
    x, ei = data["x"], data["edge_index"]
    masks = data["masks"][job["split"]]
    with torch.no_grad():
        model.eval()
        logits = model(x, ei).detach()
        check(bool(torch.isfinite(logits).all()), "Nonfinite final scores")
        emb = model.last_embedding.detach()
        pred = logits.argmax(1)
        clear_embedding(model)
        diagnostics = energy_stats(emb, ei)
        for _ in range(2):
            model(x, ei)
            clear_embedding(model)
        times = []
        for _ in range(job["inference_repeats"]):
            start = time.perf_counter()
            model(x, ei)
            times.append(1000 * (time.perf_counter() - start))
            clear_embedding(model)
        torch.save(
            dict(
                state_dict=state,
                config=job["config"],
                seed=job["seed"],
                split=job["split"],
            ),
            target / "checkpoint.pt",
        )
        if job["split"] == 0:
            np.savez_compressed(
                target / "outputs.npz",
                embedding=emb.numpy(),
                logits=logits.numpy(),
                prediction=pred.numpy(),
                train_mask=masks["train"].numpy(),
                val_mask=masks["val"].numpy(),
                test_mask=masks["test"].numpy(),
            )
        mask = masks["test"]
        path = ROOT / "data/processed" / (job["dataset"] + ".pt")
        raw = torch.load(path, weights_only=True, mmap=True)
        verified, _ = dp._fixed_masks(job["dataset"], raw, "train_val")
        check(
            dp.mask_digest(verified) == data["metadata"]["split_sha256"],
            "Mask mismatch",
        )
        truth = raw["y"].reshape(-1)[mask].long()
        check(bool((truth >= 0).all()), "Invalid test partition")
        correct = int((pred[mask] == truth).sum())
        return dict(
            **diagnostics,
            test_score=correct / len(truth) * 100,
            test_correct=correct,
            test_n=len(truth),
            inference_ms=statistics.median(times),
            inference_all_ms=times,
        )


def execute(job, stage):
    target = OUT / stage / job["id"]
    dest = target / "record.json"
    if dest.exists():
        old = json.loads(dest.read_bytes())
        check(
            all(old[k] == v for k, v in job.items()),
            "Existing job configuration differs",
        )
        return old
    data = load_inputs(job)
    try:
        tr, val = checked_masks(dict(data, masks=[data["masks"][job["split"]]]))
        model, state, stats = train(job, data, tr, val)
        target.mkdir(parents=True, exist_ok=True)
        if stage == "formal":
            stats.update(export(job, model, state, data, target))
        result = dict(
            job,
            **stats,
            metric="accuracy",
            score_units="percent",
            split_sha256=data["metadata"]["split_sha256"],
        )
        with dest.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        return result
    finally:
        dp.release_dataset(data)
        gc.collect()


def select():
    rows = []
    for j in PLAN["validation"]:
        record = json.loads((OUT / "validation" / j["id"] / "record.json").read_bytes())
        check(
            all(record[k] == v for k, v in j.items()),
            "Validation configuration mismatch",
        )
        rows.append(record)
    winners = {}
    for method in sorted({j["method"] for j in rows}):
        best = min(
            (r for r in rows if r["method"] == method),
            key=lambda r: (
                -r["val_score"],
                r["params"],
                r["config"]["hidden"],
                r["config"]["layers"],
                r["id"],
            ),
        )
        winners[method] = best["id"]
    return winners


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["list", "validation", "select", "formal"])
    parser.add_argument("--job", help="Restrict execution to this record ID")
    args = parser.parse_args()
    if args.stage == "list":
        for stage, jobs in PLAN.items():
            for j in jobs:
                print(stage, j["id"], j["method"], j["dataset"], j["split"])
        return
    if args.stage == "select":
        print(json.dumps(select(), indent=2))
        return
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)
    jobs = [j for j in PLAN[args.stage] if not args.job or j["id"] == args.job]
    if not jobs:
        parser.error("Unknown job in this stage")
    for job in jobs:
        record = execute(job, args.stage)
        print(
            json.dumps(
                {
                    k: record[k]
                    for k in ["id", "val_score", "best_epoch", "test_score"]
                    if k in record
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
