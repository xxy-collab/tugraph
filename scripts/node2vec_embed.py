"""Step 4a: Export the undirected edge list from TuGraph and train Node2Vec."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from neo4j import GraphDatabase
from node2vec import Node2Vec

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "result"
if not RES_DIR.exists():
    RES_DIR.mkdir()
IMPORT_DIR = ROOT / "tugraph_import"

ap = argparse.ArgumentParser()
ap.add_argument("--dimensions", type=int, default=128)
ap.add_argument("--walk-length", type=int, default=40)
ap.add_argument("--num-walks", type=int, default=10)
ap.add_argument("--p", type=float, default=1.0)
ap.add_argument("--q", type=float, default=1.0)
ap.add_argument("--window", type=int, default=10)
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--tag", type=str, default="base")
args = ap.parse_args()

# ------------------------------------------------------------------
# 1) Export undirected edges from TuGraph (keep one direction only)
# ------------------------------------------------------------------
edgedf_path = RES_DIR / "edges_from_tugraph.csv"
if not edgedf_path.exists():
    import os

    driver = GraphDatabase.driver(
        os.environ.get("TUGRAPH_URI", "bolt://localhost:7687"),
        auth=(os.environ.get("TUGRAPH_USER", "admin"), os.environ.get("TUGRAPH_PASSWORD", "")),
    )
    with driver.session(database="lastfm") as s:
        rows = list(s.run(
            "MATCH (u:User)-[:FRIEND]->(v:User) WHERE u.id < v.id "
            "RETURN u.id AS src_id, v.id AS dst_id"
        ))
    driver.close()
    edf = pd.DataFrame([{"src_id": r["src_id"], "dst_id": r["dst_id"]} for r in rows])
    edf.to_csv(edgedf_path, index=False)
    print("exported edges from TuGraph:", len(edf))
else:
    edf = pd.read_csv(edgedf_path)
    print("cached edges from TuGraph:", len(edf))

nodes = pd.read_csv(IMPORT_DIR / "nodes.csv", usecols=["id", "target"])
G = nx.from_pandas_edgelist(edf, source="src_id", target="dst_id", create_using=nx.Graph())
G.add_nodes_from(nodes["id"].astype(int).tolist())
print("NetworkX graph: %d nodes, %d edges, connected components: %d" % (
    G.number_of_nodes(), G.number_of_edges(), nx.number_connected_components(G)))
print("density=%.6f, transitivity=%.4f, avg clustering=%.4f, diameter(approx)..." % (
    nx.density(G), nx.transitivity(G), nx.average_clustering(G)))

# ------------------------------------------------------------------
# 2) Node2Vec
# ------------------------------------------------------------------
t0 = time.time()
n2v = Node2Vec(
    G,
    dimensions=args.dimensions,
    walk_length=args.walk_length,
    num_walks=args.num_walks,
    p=args.p,
    q=args.q,
    workers=4,
    seed=args.seed,
    quiet=True,
)
model = n2v.fit(window=args.window, min_count=1, sg=1, epochs=args.epochs, alpha=0.025, seed=args.seed)
train_time = time.time() - t0
print("Node2Vec trained in %.1fs (p=%s, q=%s, dim=%d)" % (train_time, args.p, args.q, args.dimensions))

records = []
for node_id in sorted(G.nodes()):
    key = str(node_id)
    vec = model.wv[key] if key in model.wv else np.full(args.dimensions, np.nan, dtype=np.float32)
    row = {"id": node_id}
    for i, v in enumerate(vec):
        row[f"z{i}"] = float(v)
    records.append(row)
emb = pd.DataFrame(records)
suffix = f"{args.tag}"
emb.to_csv(RES_DIR / f"node2vec_embeddings_{suffix}.csv", index=False)
print("saved embeddings:", emb.shape, "->", RES_DIR / f"node2vec_embeddings_{suffix}.csv")
with open(RES_DIR / f"node2vec_train_time_{suffix}.txt", "w") as f:
    f.write(f"train_time_sec={train_time:.3f}\n")
