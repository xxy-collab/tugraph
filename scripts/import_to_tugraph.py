"""Step 2: Create the LastFM graph in remote TuGraph and bulk-import nodes/edges."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "tugraph_import"

import os

URI = os.environ.get("TUGRAPH_URI", "bolt://localhost:7687")
AUTH = (os.environ.get("TUGRAPH_USER", "admin"), os.environ.get("TUGRAPH_PASSWORD", ""))
GRAPH = "lastfm"

driver = GraphDatabase.driver(URI, auth=AUTH)


def run(cypher, db=GRAPH, **params):
    with driver.session(database=db) as s:
        return [dict(r) for r in s.run(cypher, **params)]


# ------------------------------------------------------------------
# 1) Create new graph (only our own experiment graph) and create schema
# ------------------------------------------------------------------
t0 = time.time()
with driver.session(database="default") as s:
    graphs = [r["graph_name"] for r in s.run("CALL dbms.graph.listGraphs()")]
print("graphs before:", graphs)
if GRAPH in graphs:
    raise SystemExit("Graph already exists. Import cancelled.")

run("CALL dbms.graph.createGraph('lastfm', 'LastFM Asia Social Network', 4096)", db="default")
print("graph created:", GRAPH)

vertex_schema = {
    "label": "User",
    "type": "VERTEX",
    "primary": "id",
    "properties": [
        {"name": "id", "type": "INT64"},
        {"name": "target", "type": "INT32"},
        {"name": "feature_count", "type": "INT32"},
        {"name": "features_json", "type": "STRING"},
    ],
}
edge_schema = {"label": "FRIEND", "type": "EDGE", "constraints": [["User", "User"]]}
run("CALL db.createVertexLabelByJson($json)", json=json.dumps(vertex_schema))
run("CALL db.createEdgeLabelByJson($json)", json=json.dumps(edge_schema))
print("labels:", run("CALL db.vertexLabels()"), run("CALL db.edgeLabels()"))

# ------------------------------------------------------------------
# 2) Import vertices
# ------------------------------------------------------------------
nodes = pd.read_csv(OUT_DIR / "nodes.csv")
vertices = [
    {
        "id": int(r.id),
        "target": int(r.target),
        "feature_count": int(r.feature_count),
        "features_json": str(r.features_json),
    }
    for r in nodes.itertuples(index=False)
]
BATCH_V = 500
for i in range(0, len(vertices), BATCH_V):
    rows = vertices[i:i + BATCH_V]
    res = run("CALL db.upsertVertex('User', $data)", data=rows)[0]
    if res.get("data_error", 0):
        print("vertex data_error at batch", i, res)
print("vertices imported:", run("MATCH (u:User) RETURN count(u) AS c")[0]["c"],
      "time %.1fs" % (time.time() - t0))

# ------------------------------------------------------------------
# 3) Import edges (bidirectional expansion already done)
# ------------------------------------------------------------------
edges = pd.read_csv(OUT_DIR / "edges.csv")
edge_rows = [{"src_id": int(r.src_id), "dst_id": int(r.dst_id)} for r in edges.itertuples(index=False)]
BATCH_E = 2000
err = 0
for i in range(0, len(edge_rows), BATCH_E):
    rows = edge_rows[i:i + BATCH_E]
    res = run(
        "CALL db.upsertEdge('FRIEND', {type:'User', key:'src_id'}, {type:'User', key:'dst_id'}, $data)",
        data=rows,
    )[0]
    err += res.get("data_error", 0)
    if (i // BATCH_E) % 5 == 0:
        print("  edges batch", i, res, "elapsed %.1fs" % (time.time() - t0))
print("edge data_error total:", err)

# ------------------------------------------------------------------
# 4) Verify
# ------------------------------------------------------------------
counts = run("CALL dbms.meta.countDetail()")
print("meta.countDetail:", counts)
print("vertex count:", run("MATCH (u:User) RETURN count(u) AS c")[0]["c"])
print("edge count:", run("MATCH (:User)-[r:FRIEND]->(:User) RETURN count(r) AS c")[0]["c"])
print("sample:", run("MATCH (u:User)-[r:FRIEND]->(v:User) RETURN u.id AS src, v.id AS dst LIMIT 3"))
print("top degree:", run(
    "MATCH (u:User)-[:FRIEND]->(v:User) RETURN u.id AS user_id, count(v) AS degree "
    "ORDER BY degree DESC LIMIT 5"))
print("total time %.1fs" % (time.time() - t0))
driver.close()
