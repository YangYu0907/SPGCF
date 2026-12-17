"""Check source bindings, task counts and an evaluation-only forward pass."""
from pathlib import Path
import sys
import json
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train
import analysis
import protocol
import spgcf
import diagnostics
import arxiv_memory
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", default="texas", choices=list(train.TABLE))
    args = parser.parse_args()
    graph = args.graph
    train.binding()
    assert len(train.tasks()) == 135
    assert len(analysis.build_jobs()) == analysis.prepare()["total"] == 1442
    with arxiv_memory.install(spgcf):
        pass
    task_id = f"main__{graph}__s00"
    torch.manual_seed(20261201)
    torch.set_num_threads(4)
    with torch.no_grad():
        prep = protocol.load_golden_fix_prep(graph, split=0)
        try:
            tr, va, y = prep["masks"][0]
            assert (y[~(tr | va)] == -1).all()
            assert prep["metadata"]["split_sha256"] == train.read(train.PLAN)["split_sha256"][task_id]
            cfg = train.TABLE[graph]
            if cfg["local_conv"] in ("dir_gat_sep", "dir_sage"):
                spgcf.prepare_sage_operators(prep)
            model = spgcf.SPGCF(prep["d"], prep["num_classes"], K=10, hidden=64,
                relation_names=prep["relation_names"], prep=prep, **cfg)
            model.eval()
            out = model(prep, torch.ones(prep["n"]))
            assert out["logits"].shape == (prep["n"], prep["num_classes"])
            assert torch.isfinite(out["logits"]).all()
            print(json.dumps({"dataset": graph, "forward": "finite", "split_identity": "matched",
                              "main_fits": len(train.tasks()), "analysis_fits": len(analysis.build_jobs())}))
        finally:
            protocol.release_golden_fix_prep(prep)


if __name__ == "__main__":
    main()
