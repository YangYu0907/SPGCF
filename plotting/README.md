# SPGCF figures 2–8

Use 64-bit Python 3.11.15. From this folder run

    python -m pip install -r requirements.txt
    python run.py

The script uses Times New Roman from Windows. On other systems run python run.py --font-dir FOLDER with licensed copies of times.ttf, timesbd.ttf, timesi.ttf and timesbi.ttf. Once installed, rendering works offline. The output folder contains seven 600 dpi PNGs, seven PDFs and checks.json. The checks compare file hashes and decoded pixels with the reference files. Font or rendering library differences may affect these checks.

The plotting functions are in work/graphs.py. The package reproduces plots from saved measurements. It does not train models or recompute embedding projections.

| Figure | Input in work | Content |
|---|---|---|
| 2 | figure_data.json | Average ranks and Nemenyi critical differences for 12 and 14 graphs |
| 3 | abl.json | 33 active contrasts across six graphs, ten paired test splits each. Error bars show sample SD. Stars use exploratory within-graph Holm adjustment |
| 4 | figure_data.json | Eight validation runs on Chameleon split 0 with 8 to 64 directed layers |
| 5 | figure_data.json | Cora latency, accuracy and parameter size for 20 methods, plus memory observations on 14 graphs |
| 6 | case.json | Filter weights, pair counts as shares, attention mass and an isolated node |
| 7 | embedding.npz, embedding.json | Saved two-dimensional coordinates, class labels and scores on the original embeddings |
| 8 | figure_data.json | Global and local relation weights across ten splits of ACM and DBLP |
