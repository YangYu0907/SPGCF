"""Build the 14 graph bundles or audit them against the archived training inputs."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
from shutil import copyfileobj
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import scipy.sparse as sp
import torch

TOOLS = Path(__file__).resolve().parent
REFERENCE = json.loads((TOOLS / "dataset_digest.json").read_bytes())
GRAPHS = REFERENCE["graphs"]
GEOM = "https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/"
COMMIT = "1124af17444d7fd09686504ec46caa3f39f4f632"
WIKI = "f1fc0d14b3b019c562737240d06ec83b07d16a8f"
ARXIV = "https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"
PARTS = ("train", "val", "test")
CITATIONS = {"cora", "citeseer", "pubmed"}
LEGACY = CITATIONS | {"actor", "chameleon", "squirrel", "texas", "cornell"}


def fetch(path, url, offline, digest=None):
    """Fetch only missing inputs. Check the original bytes before reading pickle files."""
    def verify(file):
        if digest:
            with file.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Raw checksum mismatch for {path.name}")

    if path.is_file():
        verify(path)
        return path
    if offline:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        local = Path(tmp) / path.name
        with urlopen(url, timeout=120) as response, local.open("wb") as stream:
            copyfileobj(response, stream, length=1024 * 1024)
        verify(local)
        os.replace(local, path)
    return path


def geom_graph(name, data, offline):
    raw = data / "raw_geom_gcn"
    alias = "film" if name == "actor" else name

    def get(rel):
        sha = REFERENCE["raw"].get(rel)
        rev = WIKI if rel.startswith(("new_data/chameleon/", "new_data/squirrel/")) else COMMIT
        return fetch(raw / rel, f"{GEOM}{rev}/{rel}", offline, sha)

    if name in CITATIONS:
        def part(field):
            rel = f"data/ind.{name}.{field}"
            if rel not in REFERENCE["raw"]:
                raise ValueError(f"Missing source digest for {rel}")
            with get(rel).open("rb") as f:
                return pickle.load(f, encoding="latin1")

        tx, ty, allx, ally, edges = map(part, ("tx", "ty", "allx", "ally", "graph"))
        reorder = np.loadtxt(get(f"data/ind.{name}.test.index"), dtype=np.int64)
        idx = np.sort(reorder)
        if name == "citeseer":
            length = int(idx[-1] - idx[0] + 1)
            padded_x = sp.lil_matrix((length, tx.shape[1]))
            padded_x[idx - idx[0], :] = tx
            padded_y = np.zeros((length, ty.shape[1]))
            padded_y[idx - idx[0], :] = ty
            tx, ty = padded_x, padded_y
        x = sp.vstack((allx, tx)).tolil()
        x[reorder, :] = x[idx, :]
        x = x.toarray().astype(np.float32)
        y = np.vstack((ally, ty))
        y[reorder, :] = y[idx, :]
        y = y.argmax(1).astype(np.int64)
        pairs = [(i, j) for i, nbrs in edges.items() for j in nbrs
                 if i < len(x) and j < len(x)]
    else:
        base = f"new_data/{alias}"
        nodes = {}
        with get(f"{base}/out1_node_feature_label.txt").open(encoding="utf8") as f:
            next(f)
            for row in f:
                i, feat, label = row.rstrip().split("\t")
                if alias == "film":
                    vector = np.zeros(932, dtype=np.float32)
                    if feat.strip():
                        vector[np.fromstring(feat, sep=",", dtype=np.int64)] = 1
                else:
                    vector = np.fromstring(feat, sep=",", dtype=np.float32)
                nodes[int(i)] = vector, int(label)
        ids = sorted(nodes)
        ix = {j: i for i, j in enumerate(ids)}
        x = np.stack([nodes[j][0] for j in ids])
        y = np.array([nodes[j][1] for j in ids], dtype=np.int64)
        pairs = []
        with get(f"{base}/out1_graph_edges.txt").open(encoding="utf8") as f:
            next(f)
            for line in f:
                fields = line.rstrip().split("\t")
                if len(fields) == 2:
                    pairs.append(tuple(ix[int(i)] for i in fields))
    edge = np.unique(np.array(pairs, dtype=np.int64).T, axis=1)
    masks = []
    for i in range(10):
        with np.load(get(f"splits/{alias}_split_0.6_0.2_{i}.npz"), allow_pickle=False) as z:
            masks.append(np.stack([z[f"{key}_mask"].astype(bool) for key in PARTS]))
    return bundle(name, torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(edge),
                  np.stack(masks))


def author_masks(y, fraction):
    """Match the order of all class draws and the subsequent validation draw."""
    y = y.numpy().reshape(-1)
    ids = np.flatnonzero(y >= 0)
    masks = np.zeros((10, 3, len(y)), dtype=bool)
    for s in range(10):
        rng = np.random.RandomState(28 + s)
        for cls in np.unique(y[ids]):
            group = rng.permutation(ids[y[ids] == cls])
            masks[s, 0, group[:math.ceil(len(group) * fraction)]] = True
        rest = rng.permutation(ids[~masks[s, 0, ids]])
        nv = round(fraction * len(ids))
        masks[s, 1, rest[:nv]] = True
        masks[s, 2, rest[nv:]] = True
    return masks


def bundle(name, x, y, edge, masks, relations=None):
    b = dict(name=name, x=x.float(), y=y.long().reshape(-1), edge_index=edge.long(),
             num_nodes=int(len(x)), num_features=int(x.shape[1]),
             num_classes=int(y.max()) + 1, directed_edges=int(edge.shape[1]))
    if relations:
        b["relations"] = relations
    for j, key in enumerate(PARTS):
        b[key + "_mask_pei"] = torch.from_numpy(masks[:, j].T.copy())
    return b


def arxiv(data, offline):
    import pandas as pd

    path = data / "raw_expanded/ogbn_arxiv/arxiv.zip"
    with ZipFile(fetch(path, ARXIV, offline, REFERENCE["raw"]["arxiv.zip"])) as z:
        def read(member, dtype):
            with z.open(f"arxiv/{member}.csv.gz") as f:
                return pd.read_csv(f, compression="gzip", header=None).values.astype(dtype)
        x = read("raw/node-feat", np.float32)
        y = read("raw/node-label", np.int64).ravel()
        edges = read("raw/edge", np.int64).T
        masks = np.zeros((1, 3, len(x)), dtype=bool)
        for j, key in enumerate(("train", "valid", "test")):
            masks[0, j, read("split/time/" + key, np.int64).ravel()] = True
    return bundle("ogbn_arxiv", torch.from_numpy(x), torch.from_numpy(y),
                  torch.from_numpy(edges), masks)


def hin(name, graph):
    def mat(a, b):
        edge = graph[a, "to", b].edge_index.numpy()
        return sp.csr_matrix((np.ones(edge.shape[1]), tuple(edge)),
                             shape=(graph[a].num_nodes, graph[b].num_nodes))

    def positive_rows(a):
        pairs = (a @ a.T > 0).tocoo()
        return torch.from_numpy(np.stack([pairs.row, pairs.col]).astype(np.int64))

    if name == "hin_acm":
        target = graph["paper"]
        rels = {"PAP": positive_rows(mat("paper", "author")),
                "PSP": positive_rows(mat("paper", "subject")),
                "PCP": graph["paper", "cite", "paper"].edge_index.long()}
        primary = rels["PAP"]
    else:
        target = graph["author"]
        ap = mat("author", "paper")
        primary = positive_rows(ap)
        venue = positive_rows(ap @ mat("paper", "conference"))
        at = ap @ mat("paper", "term")
        affinities = (at @ at.T).tocsr()
        rr, cc = [], []
        for i in range(affinities.shape[0]):
            row = affinities.getrow(i)
            # Preserve the original argsort tie order on this sparse product.
            chosen = row.indices[np.argsort(row.data)[-25:]]
            rr.extend([i] * len(chosen))
            cc.extend(chosen)
        rels = {"APA": primary, "APVPA": venue,
                "APTPA": torch.tensor([rr, cc], dtype=torch.long)}
    masks = author_masks(target.y, .20)
    return bundle(name, target.x, target.y, primary, masks, rels)


def pyg_graph(name, data, offline):
    import torch_geometric.datasets as ds

    root = data / "raw_expanded"
    args = {
        "roman_empire": (ds.HeterophilousGraphDataset, "heterophilous", "Roman-empire"),
        "minesweeper": (ds.HeterophilousGraphDataset, "heterophilous", "Minesweeper"),
        "physics": (ds.Coauthor, "coauthor", "Physics"),
        "hin_acm": (ds.HGBDataset, "hgb", "ACM"),
        "hin_dblp": (ds.DBLP, "dblp", None),
    }
    factory, folder, label = args[name]
    if offline:
        # Use a trusted local PyG cache without triggering a new download.
        import torch_geometric.data as tg
        key = {"physics": "Physics", "hin_acm": "acm", "hin_dblp": ""}.get(name, name)
        cached = root / folder / key / "processed" / "data.pt"
        if not cached.exists():
            raise FileNotFoundError(cached)
        records = torch.load(cached, weights_only=False, map_location="cpu", mmap=True)
        cls = tg.HeteroData if name.startswith("hin_") else tg.Data
        g = cls.from_dict(records[0]) if isinstance(records[0], dict) else records[0]
    else:
        kw = {"name": label} if label is not None else {}
        g = factory(root=str(root / folder), **kw)[0]
    if name.startswith("hin_"):
        return hin(name, g)
    if name == "physics":
        masks = author_masks(g.y, .10)
    else:
        masks = np.stack([g[k + "_mask"].numpy().T for k in PARTS], axis=1)
    return bundle(name, g.x, g.y, g.edge_index, masks)


def checksum(t):
    """Hash logical row-major bytes independently of Torch archive metadata."""
    h = hashlib.sha256()
    for i in range(0, len(t), 256):
        h.update(memoryview(t[i:i + 256].contiguous().numpy()).cast("B"))
    return h.hexdigest()


def validate(name, b):
    ref = GRAPHS[name]

    def require(ok, what):
        if not ok:
            raise ValueError(f"{name} failed validation for {what}")

    require(b["x"].shape == (ref["nodes"], ref["features"]), "x shape")
    require(b["edge_index"].shape == (2, ref["edges"]), "edge shape")
    require(b["y"].shape == (ref["nodes"],), "label shape")
    require(int(b["y"].max()) + 1 == ref["classes"], "number of classes")
    for key, digest in ref["fields"].items():
        require(checksum(b[key]) == digest, key)
    relations = b.get("relations", {})
    require(set(relations) == set(ref["relations"]), "relation names")
    for key, digest in ref["relations"].items():
        require(checksum(relations[key]) == digest, key)
    cols = 1 if name == "ogbn_arxiv" else ref["splits"]
    masks = [b[key + "_mask_pei"] for key in PARTS]
    require(all(m.dtype == torch.bool and m.shape == (ref["nodes"], cols)
                for m in masks), "mask shape or dtype")
    m = np.stack([k.numpy().T for k in masks], axis=1)
    require((m.sum(axis=2) > 0).all() and (m.sum(axis=1) <= 1).all(), "partition separation")
    if cols == 1:
        m = m.repeat(ref["splits"], axis=0)
    require(hashlib.sha256(m.tobytes()).hexdigest() == ref["mask_sha256"], "formal masks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", metavar="GRAPH", help="Default: all 14 graphs")
    parser.add_argument("--data-dir", type=Path, default=TOOLS.parent / "data")
    parser.add_argument("--raw-dir", type=Path, help="Alternate parent of raw_geom_gcn and raw_expanded")
    parser.add_argument("--offline", action="store_true", help="Use trusted local inputs only")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Audit existing bundles only")
    group.add_argument("--verify-raw", action="store_true", help="Recompute inputs without saving bundles")
    args = parser.parse_args()
    torch.set_num_threads(1)
    names = args.datasets or list(GRAPHS)
    if not set(names) <= GRAPHS.keys():
        parser.error("Choose from " + ", ".join(GRAPHS))
    for name in names:
        path = args.data_dir / "processed" / (name + ".pt")
        raw = args.raw_dir or args.data_dir
        if args.check or (path.exists() and not args.verify_raw):
            b = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            validate(name, b)
            action = "checked"
        else:
            factory = geom_graph if name in LEGACY else pyg_graph
            b = arxiv(raw, args.offline) if name == "ogbn_arxiv" else factory(name, raw, args.offline)
            validate(name, b)
            action = "verified inputs"
            if not args.verify_raw:
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    source = Path(tmp) / path.name
                    torch.save(b, source)
                    if path.exists():
                        raise FileExistsError(path)
                    os.replace(source, path)
                action = "saved"
        del b
        gc.collect()
        print(f"{name}: {action}, {GRAPHS[name]['splits']} runs, masks and tensors match", flush=True)


if __name__ == "__main__":
    main()
