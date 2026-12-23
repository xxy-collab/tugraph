# -*- coding: utf-8 -*-
"""Step 5: 参照课程示例 ceshi_bolt.py 的 Bolt 用法补充操作。

- 查看标签 Schema（CALL db.getVertexSchema('User') / db.edgeLabels()）
- 为 User.target 建立二级索引（CALL db.addIndex）
- 执行参数化 Cypher 查询（$id / $target 占位符，演示示例中的 parameterized query）
结果写入 result/bolt_extras.json。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "result"
import os

URI = os.environ.get("TUGRAPH_URI", "bolt://localhost:7687")
AUTH = (os.environ.get("TUGRAPH_USER", "admin"), os.environ.get("TUGRAPH_PASSWORD", ""))
DB = "lastfm"

driver = GraphDatabase.driver(URI, auth=AUTH)
out = {}


def run(q, **kw):
    with driver.session(database=DB) as s:
        t0 = time.time()
        rows = [dict(r) for r in s.run(q, **kw)]
        return rows, round(time.time() - t0, 4)


# 1. Schema 信息
out["vertex_schema_User"], _ = run("CALL db.getVertexSchema('User')")
out["edge_labels"], _ = run("CALL db.edgeLabels()")

# 2. 二级索引：target（类别字段，用于按类别过滤/统计）
try:
    rows, dt = run("CALL db.addIndex('User', 'target', false)")
    out["add_index_target"] = {"result": rows, "elapsed_s": dt}
except Exception as e:
    out["add_index_target"] = {"error": str(e).split("\n")[0][:300]}
out["indexes"], _ = run("CALL db.listLabelIndexes('User', 'VERTEX')")

# 3. 参数化查询（示例 ceshi_bolt.py 的 Parameterized Query 用法）
rows, dt = run(
    "MATCH (n1:User {id:$id})-[r]-(n2:User {target:$target}) "
    "RETURN DISTINCT n1.id AS src, n2.id AS dst, n2.target AS target",
    id=0, target=8)
out["param_query_user0_target8"] = {"rows": rows, "elapsed_s": dt}

# 4. 对比：同一查询走索引前后的执行时间（3 次取最小）
times = []
for _ in range(3):
    _, dt = run("MATCH (u:User) WHERE u.target = $t RETURN count(u) AS users", t=8)
    times.append(dt)
out["indexed_count_query_min_s"] = min(times)

# 5. 原生算法过程清单（C++ 插件，随服务端加载）
out["native_plugins"] = run("CALL db.plugin.listPlugin('CPP', 'any')")[0]

with open(RES / "bolt_extras.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2, default=str)
driver.close()
print(json.dumps(out, ensure_ascii=False, default=str)[:1200])
