"""Fold-level summaries. Read either the shipped CSV snapshot or local fits."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from statistics import mean, stdev

from supplements import ROOT, OUTPUT, ORIGINAL, GATES, inventory
import train


def load_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def local_rows():
    """Only local runs contribute to a local report. A partial panel stays partial."""
    tables = defaultdict(list)
    for name, (study, g, v, i, depth) in inventory():
        path = OUTPUT / (name + ".json")
        if not path.exists():
            continue
        row = train.read(path)
        if (row["status"] != "completed" or row["task"] != name or
                row["seed"] != 20261201 + i or row["split"] != i or row["dataset"] != g):
            raise ValueError(path)
        if study == "depth":
            tables["directed_depth"].append(dict(K=depth, ablation=v, validation_accuracy_pct=row["val_score"]))
        elif study == "filter":
            tables["filtering"].append(filter_row(g, v, i, row["training"], row["n_valid"]))
        elif study == "scarce":
            tables["scarce"].append(dict(dataset=g, variant=v, split=i, validation_pct=row["val_score"]))
        else:
            tables["extended"].append(dict(dataset=g, variant=v, split=i, test_pct=row["test_score"],
                                           full_test_pct=row["full_test_score"]))
    # Read the matching pre-existing controls to avoid duplicate training.
    import analysis
    for job in analysis.build_jobs():
        task, i = job["task"], job["split"]
        g = task["dataset"]
        if task["kind"] != "ablation" or g not in ORIGINAL:
            continue
        v = task["config"]["ablation"]
        if v == "undirected" and g in ("cora", "pubmed", "citeseer"):
            continue
        if not analysis.is_done(job):
            continue
        r = train.read(analysis.result_path(task["task_id"], i))
        tables["extended"].append(dict(dataset=g, variant=v, split=i, test_pct=r["test_score"],
                                       full_test_pct=r["matched_main"]["test_score"]))
        if g == "citeseer" and v == "no_psgf" and i < 5:
            tables["filtering"].append(filter_row(g, v, i, r["training"],
                                                   r["dataset_metadata"]["split_sizes"][i]["val"]))
    for g in ("cora", "citeseer"):
        for i in range(5):
            path = train.OUTPUT / "results" / f"main__{g}__s{i:02d}.json"
            if path.exists():
                from supplements import control
                r = control(g, i)
                tables["filtering"].append(filter_row(g, "full", i, r["training"],
                                                       r["dataset_metadata"]["split_sizes"][i]["val"]))
    return tables


def filter_row(dataset, variant, split, train_record, n):
    # Recover integer correct counts before averaging across folds.
    def pct(key):
        return 100 * round(train_record[key] * n / 100) / n
    return dict(dataset=dataset, variant=variant, split=split, fused=pct("val_score"),
                global_acc=pct("validation_global"), local_acc=pct("validation_local"),
                a_post=train_record.get("a_post", ""))


def report(tables):
    print("Observed rows / inventory")
    for k, n in (("directed_depth", 8), ("filtering", 45), ("extended", 650), ("scarce", 180)):
        print(k, len(tables[k]), "/", n)
    depth = {(int(r["K"]), r["ablation"]):float(r["validation_accuracy_pct"])
             for r in tables["directed_depth"]}
    for k in (8, 16, 32, 64):
        if all((k, v) in depth for v in ("full", "no_rfa")):
            print(f"Depth {k}: full minus no RFA = {depth[k,'full']-depth[k,'no_rfa']:+.4f} pp")
    filters = {(r["dataset"], r["variant"], int(r["split"])):r for r in tables["filtering"]}
    for g in ("cora", "citeseer"):
        for v in ("full", "output_off", "presmooth_off", "no_psgf", *GATES):
            if not all((g,v,i) in filters for i in range(5)):
                continue
            rows = [filters[g,v,i] for i in range(5)]
            avg = {k:mean(float(r[k]) for r in rows) for k in ("fused", "global_acc", "local_acc")}
            margin = mean(float(r["fused"]) - max(float(r["global_acc"]), float(r["local_acc"])) for r in rows)
            gate = "" if v not in GATES else f" gate={mean(float(r['a_post']) for r in rows):.4f}"
            print(f"{g} {v}: fused={avg['fused']:.3f}% margin={margin:+.3f} pp{gate}")
    cells = ("full", "output_off", "presmooth_off", "no_psgf")
    if all(("citeseer",v,i) in filters for v in cells for i in range(5)):
        effects = []
        for i in range(5):
            a,b,c,d = [float(filters["citeseer",v,i]["fused"]) for v in cells]
            effects.append(((a-c+b-d)/2, (a-b+c-d)/2, (a-b)-(c-d)))
        for term, values in zip(("presmoothing", "output", "interaction"), zip(*effects)):
            print(f"CiteSeer {term}: {mean(values):+.3f} pp, SD {stdev(values):.3f}")
    for key, folds in (("extended", 10), ("scarce", 5)):
        rows = {(r["dataset"],r["variant"],int(r["split"])):r for r in tables[key]}
        if len(rows) != len(tables[key]):
            raise ValueError("Repeated split in " + key)
        print(key, "complete paired contrasts only, full minus variant in percentage points")
        for g,v in sorted(set((g,v) for g,v,i in rows if v != "full")):
            if not all((g,v,i) in rows for i in range(folds)):
                continue
            if key == "extended":
                delta = [float(rows[g,v,i]["full_test_pct"])-float(rows[g,v,i]["test_pct"]) for i in range(folds)]
            else:
                if not all((g,"full",i) in rows for i in range(folds)):
                    continue
                delta = [float(rows[g,"full",i]["validation_pct"])-float(rows[g,v,i]["validation_pct"]) for i in range(folds)]
            print(f"{g} {v}: mean={mean(delta):+.4f} SD={stdev(delta):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="Summarize the archived CSV measurements")
    args = parser.parse_args()
    if args.reference:
        report({k:load_csv(ROOT / "reference" / (k + ".csv"))
                for k in ("directed_depth", "filtering", "extended", "scarce")})
    else:
        report(local_rows())
