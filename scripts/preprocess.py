"""Step 1: Preprocess SNAP LastFM Asia Social Network for TuGraph import."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "tugraph_import"
OUT_DIR.mkdir(parents=True, exist_ok=True)

edges = pd.read_csv(RAW_DIR / "lastfm_asia_edges.csv")
targets = pd.read_csv(RAW_DIR / "lastfm_asia_target.csv")
with open(RAW_DIR / "lastfm_asia_features.json", "r", encoding="utf-8") as f:
    features = json.load(f)

edges["node_1"] = edges["node_1"].astype("int64")
edges["node_2"] = edges["node_2"].astype("int64")
targets["id"] = targets["id"].astype("int64")
targets["target"] = targets["target"].astype("int32")

print("raw nodes =", len(targets))
print("raw edges =", len(edges))
print("missing targets =", int(targets["target"].isna().sum()))

edges["u"] = edges[["node_1", "node_2"]].min(axis=1)
edges["v"] = edges[["node_1", "node_2"]].max(axis=1)
self_loops = int((edges["u"] == edges["v"]).sum())
edges = edges[edges["u"] != edges["v"]].copy()
before = len(edges)
edges = edges[["u", "v"]].drop_duplicates()
print("self loops =", self_loops)
print("duplicate undirected edges removed =", before - len(edges))

node_ids = set(targets["id"].tolist())
edge_ids = set(edges["u"]).union(set(edges["v"]))
unknown = edge_ids - node_ids
assert not unknown, f"{len(unknown)} edge endpoints missing from target table"
print("isolated nodes =", len(node_ids - edge_ids))


def get_features(node_id: int) -> list[int]:
    value = features.get(str(node_id))
    if value is None:
        value = features.get(node_id, [])
    return list(value) if value is not None else []


nodes = targets[["id", "target"]].copy()
nodes["features"] = nodes["id"].map(get_features)
nodes["feature_count"] = nodes["features"].map(len)
nodes["features_json"] = nodes["features"].map(
    lambda x: json.dumps(x, separators=(",", ":"))
)
print("feature_count: min=%d max=%d mean=%.2f" % (
    nodes["feature_count"].min(), nodes["feature_count"].max(), nodes["feature_count"].mean()))
print("max features_json length =", int(nodes["features_json"].str.len().max()))

# Node table for TuGraph: id,target,feature_count,features_json
nodes_out = nodes[["id", "target", "feature_count", "features_json"]]
nodes_out.to_csv(OUT_DIR / "nodes.csv", index=False, encoding="utf-8")

# Undirected -> bidirectional for TuGraph
forward = edges.rename(columns={"u": "src_id", "v": "dst_id"})
reverse = edges.rename(columns={"v": "src_id", "u": "dst_id"})[["src_id", "dst_id"]]
bi_edges = pd.concat([forward[["src_id", "dst_id"]], reverse], ignore_index=True).drop_duplicates()
bi_edges.to_csv(OUT_DIR / "edges.csv", index=False, encoding="utf-8")

# Also keep unique undirected edge list for Python-side graph analysis
edges.rename(columns={"u": "src_id", "v": "dst_id"}).to_csv(
    OUT_DIR / "undirected_edges.csv", index=False, encoding="utf-8"
)

print("\n=== Final TuGraph files ===")
print("nodes.csv:", len(nodes_out))
print("edges.csv (directed):", len(bi_edges))
print("undirected edges:", len(edges))
print("target classes:", int(nodes_out["target"].nunique()))
print(nodes_out["target"].value_counts().sort_index().to_frame("count").T.to_string())
