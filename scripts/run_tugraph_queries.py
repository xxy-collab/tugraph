"""Step 3: Run Cypher queries and native TuGraph algorithms, save results."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "live_result"
if not RES_DIR.exists():
    RES_DIR.mkdir()

import os

URI = os.environ.get("TUGRAPH_URI", "bolt://localhost:7687")
AUTH = (os.environ.get("TUGRAPH_USER", "admin"), os.environ.get("TUGRAPH_PASSWORD", ""))

driver = GraphDatabase.driver(URI, auth=AUTH)


def query(cypher, db="lastfm"):
    with driver.session(database=db) as s:
        return [dict(r) for r in s.run(cypher)]


out = {}

# ---- basic counts ----
out["user_count"] = query("MATCH (u:User) RETURN count(u) AS user_count")[0]["user_count"]
out["edge_count"] = query("MATCH (:User)-[r:FRIEND]->(:User) RETURN count(r) AS edge_count")[0]["edge_count"]
out["meta_count_detail"] = query("CALL dbms.meta.countDetail()")

# ---- label distribution ----
dist = query(
    "MATCH (u:User) RETURN u.target AS target, count(*) AS users "
    "ORDER BY users DESC"
)
out["target_distribution"] = dist
print("target distribution:", len(dist), "classes")
for r in dist:
    print("  target", r["target"], "users", r["users"])

# ---- degree ranking (from graph, out-degree == degree because bidirectional) ----
t0 = time.time()
degree = query(
    "MATCH (u:User)-[:FRIEND]->(v:User) RETURN u.id AS user_id, count(v) AS degree "
    "ORDER BY degree DESC"
)
print("degree query time: %.2fs" % (time.time() - t0))
out["top_degree"] = degree[:10]
pd.DataFrame(degree).to_csv(RES_DIR / "degree_tugraph.csv", index=False)
print("top degree:", degree[:10])

# ---- 2-hop neighbours of user 0 ----
t0 = time.time()
two_hop = query(
    "MATCH (u:User {id: 0})-[:FRIEND*1..2]->(v:User) "
    "RETURN DISTINCT v.id AS neighbor_id, v.target AS target LIMIT 20"
)
print("2-hop query time: %.2fs, rows=%d" % (time.time() - t0, len(two_hop)))
out["two_hop_user0"] = two_hop

# ---- native PageRank ----
t0 = time.time()
pr_rows = query("CALL algo.pagerank(30) YIELD node, pr RETURN node.id AS id, pr")
pr_time = time.time() - t0
pr_df = pd.DataFrame([{"id": r["id"], "pagerank": r["pr"]} for r in pr_rows])
pr_df.to_csv(RES_DIR / "tugraph_pagerank.csv", index=False)
print("native PageRank: %d rows, %.2fs" % (len(pr_df), pr_time))
out["pagerank_time_sec"] = round(pr_time, 3)
out["top_pagerank"] = pr_df.sort_values("pagerank", ascending=False).head(10).to_dict("records")
print("top pagerank:", out["top_pagerank"][:5])

# ---- native shortest path (example) ----
try:
    sp = query(
        "MATCH (x:User {id: 0}), (y:User {id: 1}) "
        "CALL algo.shortestPath(x, y) YIELD nodeCount, totalCost, path "
        "RETURN nodeCount, totalCost, path"
    )
    print("shortestPath 0->1:", sp)
    out["shortest_path_0_1"] = sp
except Exception as e:
    print("shortestPath error:", str(e).split("\n")[0][:300])
    out["shortest_path_error"] = str(e).split("\n")[0][:300]

with open(RES_DIR / "cypher_results.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
driver.close()
print("saved ->", RES_DIR / "cypher_results.json")

# Preserve archived evidence, verify every edge in a separate output directory.
with GraphDatabase.driver(URI, auth=AUTH) as live:
    with live.session(database="lastfm") as session:
        edges = pd.DataFrame([dict(r) for r in session.run(
            "MATCH (a:User)-[:FRIEND]->(b:User) RETURN a.id AS src_id,b.id AS dst_id")])
        targets = dict((r["id"],r["target"]) for r in session.run(
            "MATCH (a:User) RETURN a.id AS id,a.target AS target"))
arcs=set(edges.itertuples(index=False,name=None))
assert len(arcs)==len(edges)==55612 and all((v,u) in arcs for u,v in arcs)
assert targets==pd.read_csv(ROOT/'data/raw/lastfm_asia_target.csv').set_index('id').target.to_dict()
edges.query('src_id < dst_id').sort_values(['src_id','dst_id']).to_csv(RES_DIR/'edges_from_tugraph.csv',index=False)
