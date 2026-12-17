"""Forward and data checks for the supplements. No optimizer or test labels."""
from pathlib import Path
import sys
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
import protocol
import spgcf
import train
import supplements
from supplement_layers import DirectedDepth, FilterStudy


@torch.no_grad()
def check():
    train.set_execution(1, None)
    jobs = dict(supplements.inventory())
    assert Counter(v[0] for v in jobs.values()) == dict(depth=8, filter=30, scarce=180, extended=320)
    for dataset in ("citeseer", "chameleon"):
        depth = 10 if dataset == "citeseer" else 8
        prep = protocol.load_golden_fix_prep(dataset, K=depth, label_access="train_val", split=0)
        try:
            cfg = dict(K=depth, prep=prep, **train.TABLE[dataset])

            def construct(cls, **kwargs):
                torch.manual_seed(20261201)
                return cls(prep["d"], prep["num_classes"], **cfg, **kwargs).eval()

            if dataset == "citeseer":
                for ablation in ("full", "no_psgf"):
                    control = construct(spgcf.SPGCF, ablation=ablation)(prep)
                    study = construct(FilterStudy, ablation=ablation,
                                      presmooth=(ablation == "full"))(prep)
                    for key, value in control.items():
                        if value is not None:
                            assert torch.equal(value, study[key]), key
                for init in (-1.0, 0.0):
                    model = construct(FilterStudy, gate_init=init)
                    assert float(model.theta_g_post_r1) == init
                    assert torch.isfinite(model(prep)["logits"]).all()
            else:
                for ablation in ("full", "no_rfa"):
                    model = construct(DirectedDepth, ablation=ablation)
                    output, terminal = model.restored_views(prep, None)
                    assert terminal.shape == (prep["n"], 128)
                    assert model.counts == dict(depth=8, train_passes=0, eval_passes=1)
                    assert torch.isfinite(output["embedding"]).all()
            before = torch.get_rng_state()
            details = supplements.reduce_labels(prep, dataset, 0)
            assert torch.equal(before, torch.get_rng_state())
            assert details["train_used"] == (details["train_original"] + 5) // 10
            print(dataset, "passed")
        finally:
            protocol.release_golden_fix_prep(prep)


if __name__ == "__main__":
    check()
