"""Recover Figure 6 from the two saved split-zero SPGCF checkpoints and outputs."""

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
    import scipy.sparse as sp
    from scipy.sparse.csgraph import shortest_path, connected_components
    from scipy.special import softmax, expit
    import torch

    torch.set_num_threads(1)
    args = parse_args()
    out, W = args.main, args.output
    allstats = {}
    for g in ["citeseer", "chameleon"]:
        r = json.loads((out / f"main__{g}__s00.json").read_bytes())
        m = r["artifacts"]
        assert (
            r["status"] == "completed"
            and r["task"]["dataset"] == g
            and r["task"]["split"] == 0
        )
        with np.load(secure(m, "predictions")) as f:
            a = dict(f)
        d = {
            k: v.detach().numpy().astype(float)
            for k, v in torch.load(
                secure(m, "checkpoint"), map_location="cpu", weights_only=True
            )["model_state_dict"].items()
        }
        x = a["attention_input"].astype(float)
        n = len(x)
        phi = lambda z: np.where(z > 0, z + 1, np.exp(np.minimum(z, 0)))
        q = phi(x @ d["global_attention.q.weight"].T)
        k = phi(x @ d["global_attention.k.weight"].T)
        edge = np.load(secure(m, "edge_diagnostics"))["edge_index"]
        A = sp.csr_matrix((np.ones(edge.shape[1]), edge), shape=(n, n))
        A = A.maximum(A.T)
        A.setdiag(0)
        A.eliminate_zeros()
        A.data[:] = 1.0
        ncc, cc = connected_components(A)
        deg = A.sum(axis=1).A1
        num = np.zeros(6)
        mass = np.zeros(6)
        rows = np.zeros(n)
        # Exclude self-pairs, then renormalize each attention row for the distance panel.
        for i in range(0, n, 96):
            I = np.arange(i, min(n, i + 96))
            dist = shortest_path(A, indices=I, unweighted=True, directed=False)
            w = q[I] @ k.T
            w[np.arange(len(I)), I] = 0
            w /= w.sum(1, keepdims=True)
            cats = np.where(np.isinf(dist), 6, np.minimum(dist, 5)).astype(int)
            num += np.bincount(cats.ravel(), minlength=7)[1:]
            mass += np.bincount(cats.ravel(), weights=w.ravel(), minlength=7)[1:]
            rows[I] = (w * (cats == 6)).sum(1)
        beta = 0.88 * expit(d["theta_beta"][0])
        h = softmax(d["family_logits"][0]) @ d["families"] * beta ** d["orders"]
        h /= h.sum()
        dd = dict(
            n=n,
            connected_components=ncc,
            isolates=int((deg == 0).sum()),
            bins=["1", "2", "3", "4", "5+", "inf"],
            mass=(mass / n).tolist(),
            pairs=(num / (n * (n - 1))).tolist(),
            power=h.tolist(),
            mix=float(expit(d["theta_spec_mix"])),
            attgate=r["mechanism"]["w_att"],
        )
        assert np.isclose(sum(dd["mass"]), 1)
        if g == "citeseer":
            who = np.flatnonzero((deg == 0) & a["test_mask"])
            ix = (
                int(who[0])
                if len(who)
                else int(
                    np.flatnonzero(a["test_mask"] & (cc != np.bincount(cc).argmax()))[0]
                )
            )
            raw = q[ix] @ k.T
            raw /= raw.sum()
            # Select the highest-weight key outside the query component.
            peer = int(np.where(cc != cc[ix], raw, -1).argmax())
            adj = A[peer].indices[:5].tolist()
            # The feature cache is produced by the main training run.
            X = np.load(r["dataset_metadata"]["feature_cache"], mmap_mode="r")
            h0 = np.maximum(0, X @ d["g_lin1.weight"].T + d["g_lin1.bias"])
            v = x @ d["global_attention.v.weight"].T
            val = (
                x
                + (q @ (k.T @ v) / (q @ k.sum(0))[:, None])
                @ d["global_attention.out.weight"].T
            )
            val = (val - val.mean(1, keepdims=True)) / np.sqrt(
                val.var(1, keepdims=True) + 1e-5
            )
            val = np.maximum(
                0,
                val * d["global_attention.norm.weight"]
                + d["global_attention.norm.bias"],
            )

            def linear(t):
                return t @ d["g_psgf_head.weight"].T + d["g_psgf_head.bias"]

            step = linear(h0 + dd["attgate"] * val)

            def norm(S):
                D = sp.diags(np.maximum(S.sum(1).A1, 1) ** -0.5)
                return D @ S @ D

            sl = norm(A + sp.eye(n))
            nl = -norm(A)
            co = d["cheb_dct"] @ np.maximum(0, d["cheb_nodes"])
            p = h[0] * step
            cur = step
            t0 = step
            t1 = nl @ t0
            vch = 0.5 * co[0] * t0 + co[1] * t1
            for j in range(1, len(h)):
                cur = sl @ cur
                p += h[j] * cur
                if j >= 2:
                    t0, t1 = t1, 2 * nl @ t1 - t0
                    vch += co[j] * t1
            z = dd["mix"] * vch + (1 - dd["mix"]) * p
            err = np.abs(z - a["logits_g"]).max()
            print("replay", err)
            assert err < 0.001
            cls = int(a["logits"][ix].argmax())
            dd["example"] = dict(
                query=ix,
                component_size=int((cc == cc[ix]).sum()),
                degree=int(deg[ix]),
                key=peer,
                key_neighbors=adj,
                affinity=float(raw[peer]),
                uniform=1 / n,
                key_rank=int((raw > raw[peer]).sum() + 1),
                predicted_class=cls,
                prob=[
                    float(softmax(y[ix])[cls])
                    for y in (linear(h0), step, z, a["logits"])
                ],
                replay_max_error=float(err),
            )
        allstats[g] = dd
        print(
            g,
            dd["connected_components"],
            "components,",
            dd["isolates"],
            "isolates",
            flush=True,
        )
    (W / "case.json").write_text(json.dumps(allstats, indent=2))


if __name__ == "__main__":
    main()
