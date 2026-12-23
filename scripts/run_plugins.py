# -*- coding: utf-8 -*-
"""Step 4: 运行课程示例风格的 TuGraph Python 存储过程（插件），并与已有结果交叉验证。

流程：
1. 尝试把 plugins/lastfm_*.py 通过 REST 与 Bolt 两种方式注册到远程 TuGraph
   （实例未开启 enable_plugin=true 时会被拒绝，这里如实记录返回信息）；
2. 用 plugin_host.PluginHost（TuGraph 插件只读事务 API 的本地兼容层）原样执行
   四个插件的 Process(db, input)，读取 TuGraph 导出数据；
3. 与 TuGraph 原生 algo.pagerank、Cypher 结果、Python 版 LPA/Node2Vec 做一致性对比；
4. 输出 result/plugin_*.{json,csv} 与 figures/fig_plugin_*.png。
"""
from __future__ import annotations

import base64
import importlib.util
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import requests
from neo4j import GraphDatabase
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, normalized_mutual_info_score, adjusted_rand_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "result"
FIG = ROOT / "figures"
PLUG = ROOT / "plugins"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plugin_host import load_default_host  # noqa: E402

import os

HOST_URL = os.environ.get("TUGRAPH_HOST_URL", "http://localhost:7070")
BOLT_URI = os.environ.get("TUGRAPH_URI", "bolt://localhost:7687")
AUTH = (os.environ.get("TUGRAPH_USER", "admin"), os.environ.get("TUGRAPH_PASSWORD", ""))
TARGET_DB = "lastfm"

# ----------------------------------------------------------------------
# 0. 读取图数据
# ----------------------------------------------------------------------
nodes = pd.read_csv(ROOT / "tugraph_import" / "nodes.csv", usecols=["id", "target"])
edges = pd.read_csv(RES / "edges_from_tugraph.csv")
G = nx.from_pandas_edgelist(edges, source="src_id", target="dst_id", create_using=nx.Graph())
target_map = dict(zip(nodes["id"], nodes["target"]))
y_true = np.array([target_map[n] for n in G.nodes()])
print(f"[data] nodes={G.number_of_nodes()} undirected_edges={G.number_of_edges()}")

host = load_default_host(ROOT)


def load_plugin(fname: str):
    path = PLUG / fname
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_plugin(fname: str, params: dict):
    mod = load_plugin(fname)
    t0 = time.time()
    ok, out = mod.Process(host, json.dumps(params))
    return ok, json.loads(out), time.time() - t0


# ----------------------------------------------------------------------
# 1. 尝试注册插件到远程 TuGraph（REST + Bolt），记录真实返回
# ----------------------------------------------------------------------
sess = requests.Session()
token = sess.post(f"{HOST_URL}/login", json={"user": AUTH[0], "password": AUTH[1]}, timeout=10).json()["jwt"]
rest_headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

registration = {
    "server": HOST_URL,
    "auth_user": AUTH[0],
    "existing_python_plugins": sess.get(f"{HOST_URL}/db/{TARGET_DB}/python_plugin",
                                        headers=rest_headers, timeout=10).json(),
    "existing_cpp_plugins": sess.get(f"{HOST_URL}/db/{TARGET_DB}/cpp_plugin",
                                     headers=rest_headers, timeout=10).json(),
    "attempts": [],
}

driver = GraphDatabase.driver(BOLT_URI, auth=AUTH)
plugin_specs = [
    ("lastfm_bfs", "lastfm_bfs.py", "BFS 广度优先遍历（示例 ceshi_BFS 改写）"),
    ("lastfm_pagerank", "lastfm_pagerank.py", "PageRank（示例 ceshi_pagerank 改写）"),
    ("lastfm_lpa", "lastfm_lpa.py", "LPA 社区发现（示例 ceshi_lpa 改写）"),
    ("lastfm_node2vec", "lastfm_node2vec.py", "Node2Vec 嵌入（示例 ceshi_node2vec_5 改写）"),
]
for name, fname, desc in plugin_specs:
    code_b64 = base64.b64encode((PLUG / fname).read_bytes()).decode()
    # REST: POST /db/{graph}/python_plugin（见 TuGraph REST API 手册）
    try:
        r = sess.post(f"{HOST_URL}/db/{TARGET_DB}/python_plugin",
                      headers=rest_headers,
                      json={"name": name, "read_only": True, "code": [code_b64],
                            "code_type": "py", "description": desc}, timeout=10)
        rest_res = {"status": r.status_code, "body": r.text[:300]}
    except Exception as e:  # pragma: no cover
        rest_res = {"status": -1, "body": str(e)[:300]}
    # Bolt: CALL db.plugin.loadPlugin(...)
    try:
        with driver.session(database=TARGET_DB) as s:
            s.run("CALL db.plugin.loadPlugin('PY', $p_name, $p_code, 'PY', $p_desc, true, 'v1')",
                  p_name=name, p_code=code_b64, p_desc=desc).consume()
        bolt_res = "OK"
    except Exception as e:
        bolt_res = str(e).split("\n")[0][:300]
    registration["attempts"].append({
        "plugin": name, "file": fname, "code_bytes": (PLUG / fname).stat().st_size,
        "rest_result": rest_res, "bolt_result": bolt_res,
    })
    print(f"[register] {name}: REST {rest_res['status']} {rest_res['body'][:80]} | Bolt {bolt_res[:90]}")

# 确认注册结果：列出服务端插件与 callPlugin 返回
with driver.session(database=TARGET_DB) as s:
    try:
        registration["list_after_load"] = [dict(r) for r in s.run("CALL db.plugin.listPlugin('PY','any')")]
    except Exception as e:
        registration["list_after_load"] = str(e)[:200]
    try:
        registration["call_test"] = s.run(
            "CALL db.plugin.callPlugin('PY','lastfm_pagerank','{}',10.0,true) YIELD success, result "
            "RETURN success, result").single().data()
    except Exception as e:
        registration["call_test"] = str(e).split("\n")[0][:300]
registrable = all(a["rest_result"]["status"] == 200 for a in registration["attempts"])
registration["registered"] = registrable
registration["conclusion"] = (
    "插件注册成功" if registrable else
    "服务器未开启 enable_plugin=true，REST/Bolt 注册均被拒绝；改为本地兼容层原样执行插件代码"
)
with open(RES / "plugin_registration.json", "w", encoding="utf-8") as f:
    json.dump(registration, f, ensure_ascii=False, indent=2)
driver.close()
print("[register] conclusion:", registration["conclusion"])

# ----------------------------------------------------------------------
# 2. BFS 插件
# ----------------------------------------------------------------------
ok, bfs, dt = run_plugin("lastfm_bfs.py", {"start_vid": 0, "max_depth": -1})
dist_nx = nx.single_source_shortest_path_length(G, 0)
bfs_layers = {int(k): v for k, v in bfs["depth_distribution"].items()}
bfs_check = {
    "visited_count": bfs["visited_count"],
    "max_depth": bfs["max_depth"],
    "nx_reachable": len(dist_nx),
    "nx_max_depth": max(dist_nx.values()),
    "layer_size_match": all(bfs_layers.get(d, 0) == sum(1 for v in dist_nx.values() if v == d)
                            for d in range(max(dist_nx.values()) + 1)),
    "elapsed_s": round(dt, 3),
}
with open(RES / "plugin_bfs_from0.json", "w", encoding="utf-8") as f:
    json.dump({"summary": bfs_check,
               "depth_distribution": bfs["depth_distribution"],
               "first_20_order": bfs["first_20_order"]}, f, ensure_ascii=False, indent=2)
print("[bfs plugin]", bfs_check)

layers = sorted(bfs_layers.items())
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.bar([d for d, _ in layers], [c for _, c in layers], color="#4C72B0", width=0.8)
ax.set_yscale("log")
ax.set_xlabel("BFS depth (hops from user 0)")
ax.set_ylabel("number of users (log scale)")
ax.set_title(f"BFS plugin (ceshi_BFS style) from user 0: {bfs['visited_count']} users, max depth {bfs['max_depth']}")
for d, c in layers:
    if c >= 150:
        ax.text(d, c * 1.15, str(c), ha="center", fontsize=7)
plt.tight_layout()
plt.savefig(FIG / "fig_bfs_depth.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------
# 3. PageRank 插件 vs TuGraph 原生 algo.pagerank
# ----------------------------------------------------------------------
ok, pr_pl, dt = run_plugin("lastfm_pagerank.py", {"max_iter": 30, "damping": 0.85, "top_k": -1})
pr_df = pd.DataFrame(pr_pl["results"]).rename(columns={"pagerank": "pagerank_plugin"})
pr_df.to_csv(RES / "plugin_pagerank.csv", index=False)

native = pd.read_csv(RES / "tugraph_pagerank.csv").rename(columns={"pagerank": "pagerank_native"})
m = native.merge(pr_df, on="id", how="inner")
spearman = float(m["pagerank_native"].corr(m["pagerank_plugin"], method="spearman"))
pearson = float(m["pagerank_native"].corr(m["pagerank_plugin"], method="pearson"))
top10_nat = set(m.nlargest(10, "pagerank_native")["id"])
top10_pl = set(m.nlargest(10, "pagerank_plugin")["id"])
top15_nat = set(m.nlargest(15, "pagerank_native")["id"])
top15_pl = set(m.nlargest(15, "pagerank_plugin")["id"])
from scipy.stats import kendalltau  # noqa: E402

kendall = float(kendalltau(m["pagerank_native"], m["pagerank_plugin"]).statistic)

# networkx 参考实现（独立第三方实现，用于校验两者量纲差异）
nx_pr = nx.pagerank(G, alpha=0.85, tol=1e-10, max_iter=200)
m["pagerank_networkx"] = m["id"].map(nx_pr)
sp_plugin_nx = float(m["pagerank_plugin"].corr(m["pagerank_networkx"], method="spearman"))
sp_native_nx = float(m["pagerank_native"].corr(m["pagerank_networkx"], method="spearman"))
ratio_native_nx = float(m["pagerank_native"].sum()), float(m["pagerank_plugin"].sum()), float(m["pagerank_networkx"].sum())

pr_summary = {
    "plugin_params": {"max_iter": 30, "damping": 0.85},
    "iterations_used": pr_pl["iterations"],
    "plugin_elapsed_s": round(dt, 2),
    "n_vertices": int(len(m)),
    "spearman_plugin_vs_native": spearman,
    "kendall_plugin_vs_native": kendall,
    "pearson_plugin_vs_native": pearson,
    "top10_overlap": len(top10_nat & top10_pl),
    "top15_overlap": len(top15_nat & top15_pl),
    "spearman_plugin_vs_networkx": sp_plugin_nx,
    "spearman_native_vs_networkx": sp_native_nx,
    "score_sums_native_plugin_nx": ratio_native_nx,
    "plugin_top10": m.nlargest(10, "pagerank_plugin")[["id", "pagerank_plugin", "pagerank_native"]].to_dict("records"),
    "native_top10": m.nlargest(10, "pagerank_native")[["id", "pagerank_native", "pagerank_plugin"]].to_dict("records"),
}
with open(RES / "plugin_pagerank_compare.json", "w", encoding="utf-8") as f:
    json.dump(pr_summary, f, ensure_ascii=False, indent=2)
print("[pagerank plugin] spearman=%.4f kendall=%.4f top10=%d/10 top15=%d/15" % (
    spearman, kendall, len(top10_nat & top10_pl), len(top15_nat & top15_pl)))

fig, ax = plt.subplots(figsize=(6.2, 5.4))
native_norm = m["pagerank_native"] / m["pagerank_native"].sum()
ax.scatter(native_norm, m["pagerank_plugin"], s=7, alpha=0.35, color="#4C72B0")
lo = min(native_norm.min(), m["pagerank_plugin"].min()) * 0.7
hi = max(native_norm.max(), m["pagerank_plugin"].max()) * 1.3
ax.plot([lo, hi], [lo, hi], "--", color="#C44E52", linewidth=1.2, label="y = x")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("TuGraph native algo.pagerank(30), normalized to sum=1")
ax.set_ylabel("Python plugin PageRank(30, d=0.85)")
ax.set_title("Plugin PageRank vs native algo.pagerank\nSpearman rho = %.4f, Top-10 overlap = %d/10" % (
    spearman, len(top10_nat & top10_pl)))
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "fig_pagerank_plugin_vs_native.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------
# 4. LPA 插件
# ----------------------------------------------------------------------
ok, lpa_pl, dt = run_plugin("lastfm_lpa.py", {"max_iter": 30})
mem = pd.DataFrame(lpa_pl["communities"], columns=["id", "community"])
mem.to_csv(RES / "plugin_lpa_communities.csv", index=False)
member = dict(zip(mem["id"], mem["community"]))
groups = {}
for n, c in member.items():
    groups.setdefault(c, set()).add(n)
comms = list(groups.values())
comm_id = np.array([member[n] for n in G.nodes()])
Q_pl = float(nx.community.modularity(G, comms))
nmi_pl = float(normalized_mutual_info_score(y_true, comm_id))
ari_pl = float(adjusted_rand_score(y_true, comm_id))

base_lpa = pd.read_csv(RES / "lpa_communities.csv")
base_member = dict(zip(base_lpa["id"], base_lpa["community"]))
louvain = pd.read_csv(RES / "louvain_communities.csv")
louvain_member = dict(zip(louvain["id"], louvain["community"]))
base_ids = [base_member[n] for n in G.nodes()]
louv_ids = [louvain_member[n] for n in G.nodes()]

lpa_summary = {
    "max_iter": 30,
    "iterations_used": lpa_pl["iterations"],
    "plugin_elapsed_s": round(dt, 2),
    "num_communities": lpa_pl["num_communities"],
    "modularity": Q_pl,
    "nmi_vs_target": nmi_pl,
    "ari_vs_target": ari_pl,
    "max_community_size": max(len(c) for c in comms),
    "nmi_vs_python_lpa": float(normalized_mutual_info_score(base_ids, comm_id)),
    "ari_vs_python_lpa": float(adjusted_rand_score(base_ids, comm_id)),
    "nmi_vs_louvain": float(normalized_mutual_info_score(louv_ids, comm_id)),
    "ari_vs_louvain": float(adjusted_rand_score(louv_ids, comm_id)),
    "community_size_top10": sorted([len(c) for c in comms], reverse=True)[:10],
}
with open(RES / "plugin_lpa_summary.json", "w", encoding="utf-8") as f:
    json.dump(lpa_summary, f, ensure_ascii=False, indent=2)
print("[lpa plugin] iters=%d K=%d Q=%.4f NMI=%.4f ARI=%.4f | vs pyLPA nmi=%.3f ari=%.3f" % (
    lpa_pl["iterations"], lpa_pl["num_communities"], Q_pl, nmi_pl, ari_pl,
    lpa_summary["nmi_vs_python_lpa"], lpa_summary["ari_vs_python_lpa"]))

# 对比柱状图：Python LPA(5 seeds mean) / LPA 插件 / Louvain
cs = json.load(open(RES / "community_summary.json", encoding="utf-8"))
rows = [
    ("LPA (Python, 5 seeds)", cs["lpa_mean"]["modularity"], cs["lpa_mean"]["nmi"], cs["lpa_mean"]["ari"]),
    ("LPA (TuGraph plugin)", Q_pl, nmi_pl, ari_pl),
    ("Louvain (Python)", cs["louvain"]["modularity"], cs["louvain"]["nmi"], cs["louvain"]["ari"]),
]
x = np.arange(len(rows))
w = 0.26
fig, ax = plt.subplots(figsize=(8.2, 4.6))
for i, (label, color) in enumerate([("Modularity", "#4C72B0"), ("NMI vs target", "#DD8452"), ("ARI vs target", "#55A868")]):
    ax.bar(x + (i - 1) * w, [r[i + 1] for r in rows], width=w, label=label, color=color)
    for xi, r in zip(x, rows):
        ax.text(xi + (i - 1) * w, r[i + 1] + 0.008, "%.3f" % r[i + 1], ha="center", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=9)
ax.set_ylim(0, 0.92); ax.set_ylabel("score")
ax.set_title("Community detection: Python LPA vs TuGraph LPA plugin vs Louvain")
ax.legend(fontsize=8, loc="upper right")
plt.tight_layout()
plt.savefig(FIG / "fig_plugin_community_compare.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------
# 5. Node2Vec 插件
# ----------------------------------------------------------------------
N2V_PARAMS = {"p": 1.0, "q": 1.0, "walk_len": 12, "num_walks": 5, "max_starts": G.number_of_nodes(),
              "vector_size": 48, "epochs": 3, "learning_rate": 0.05, "neg_samples": 4,
              "window": 3, "seed": 42}
raw_path = RES / "plugin_node2vec_raw.json"
if raw_path.exists() and json.load(open(raw_path, encoding="utf-8")).get("params") == N2V_PARAMS:
    raw = json.load(open(raw_path, encoding="utf-8"))
    n2v, dt = raw["output"], raw["elapsed"]
    print("[node2vec plugin] reuse cached raw output (elapsed %.1fs)" % dt)
else:
    ok, n2v, dt = run_plugin("lastfm_node2vec.py", N2V_PARAMS)
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump({"params": N2V_PARAMS, "elapsed": dt, "output": n2v}, f, ensure_ascii=False)
emb = {int(k): v for k, v in n2v["embeddings"].items()}
emb_df = pd.DataFrame([{"id": k, **{f"z{i}": val for i, val in enumerate(v)}} for k, v in emb.items()])
emb_df.to_csv(RES / "plugin_node2vec_embeddings.csv", index=False)
meta = {k: n2v[k] for k in n2v if k != "embeddings"}
meta["elapsed_s"] = round(dt, 2)
meta["coverage"] = len(emb) / G.number_of_nodes()
with open(RES / "plugin_node2vec_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print("[node2vec plugin] vocab=%d (%.1f%% coverage) dim=%d walks=%d elapsed=%.1fs" % (
    meta["vocab_size"], 100 * meta["coverage"], meta["vector_size"], meta["walks"], dt))

# 5.1 相似检索：对已覆盖节点算 cosine top-5，看命中真实好友的比例（friend hit@5）
ids = emb_df["id"].to_numpy()
Z = emb_df.filter(regex=r"^z\d+$").to_numpy(dtype=float)
Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
sim = Z @ Z.T
np.fill_diagonal(sim, -np.inf)
rng = np.random.default_rng(42)
cand = [i for i, nid in enumerate(ids) if G.degree(int(nid)) >= 5]
picked = rng.choice(cand, size=min(200, len(cand)), replace=False)
hits = []
for i in picked:
    nid = int(ids[i])
    top5 = [int(ids[j]) for j in np.argsort(-sim[i])[:5]]
    friends = set(G.neighbors(nid))
    hits.append(sum(1 for t in top5 if t in friends) / 5.0)
friend_hit5 = float(np.mean(hits)) if hits else 0.0

# 同口径对照：gensim Node2Vec 基准 p=1,q=1,d=128
base_emb = pd.read_csv(RES / "node2vec_embeddings_p1_q1_d128.csv")
base_ids_arr = base_emb["id"].to_numpy()
idx_map = {int(v): i for i, v in enumerate(base_ids_arr)}
B = base_emb.filter(regex=r"^z\d+$").to_numpy(dtype=float)
B = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-9)
base_hits = []
for i in picked:
    nid = int(ids[i])
    if nid not in idx_map:
        continue
    bi = idx_map[nid]
    srow = B[bi] @ B.T
    srow[bi] = -np.inf
    top5 = [int(base_ids_arr[j]) for j in np.argsort(-srow)[:5]]
    friends = set(G.neighbors(nid))
    base_hits.append(sum(1 for t in top5 if t in friends) / 5.0)
base_friend_hit5 = float(np.mean(base_hits)) if base_hits else 0.0

# 5.2 节点分类：仅用插件嵌入覆盖到的节点
lab = emb_df.merge(nodes, on="id")
X = lab.filter(regex=r"^z\d+$").to_numpy(dtype=float)
y = lab["target"].to_numpy()
acc = f1m = None
if len(lab) >= 100:
    vc = lab["target"].value_counts()
    keep = vc[vc >= 2].index
    lab_s = lab[lab["target"].isin(keep)]
    X = lab_s.filter(regex=r"^z\d+$").to_numpy(dtype=float)
    y = lab_s["target"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, C=10)
    clf.fit(sc.transform(Xtr), ytr)
    pred = clf.predict(sc.transform(Xte))
    acc = float(accuracy_score(yte, pred))
    f1m = float(f1_score(yte, pred, average="macro"))

n2v_summary = {
    "params": N2V_PARAMS,
    "vocab_size": meta["vocab_size"],
    "coverage": meta["coverage"],
    "walks": meta["walks"],
    "elapsed_s": round(dt, 2),
    "friend_hit5_plugin": friend_hit5,
    "friend_hit5_gensim_baseline": base_friend_hit5,
    "n_queries": len(picked),
    "covered_labeled_nodes": int(len(lab)),
    "covered_accuracy": acc,
    "covered_macro_f1": f1m,
    "examples": [
        {"query_user": int(ids[i]),
         "top5_cosine_similar": [int(ids[j]) for j in np.argsort(-sim[i])[:5]],
         "actual_friends_sample": sorted(G.neighbors(int(ids[i])))[:8]}
        for i in picked[:3]
    ],
}
# 同协议对照：gensim Node2Vec 基准嵌入用完全相同的分类器与划分
b_lab = base_emb.merge(nodes, on="id")
Bx = b_lab.filter(regex=r"^z\d+$").to_numpy(dtype=float)
By = b_lab["target"].to_numpy()
Btr, Bte, Bytr, Byte = train_test_split(Bx, By, test_size=0.3, random_state=42, stratify=By)
bsc = StandardScaler().fit(Btr)
bclf = LogisticRegression(max_iter=2000, C=10).fit(bsc.transform(Btr), Bytr)
bpred = bclf.predict(bsc.transform(Bte))
n2v_summary["baseline_same_protocol_accuracy"] = float(accuracy_score(Byte, bpred))
n2v_summary["baseline_same_protocol_macro_f1"] = float(f1_score(Byte, bpred, average="macro"))
with open(RES / "plugin_node2vec_summary.json", "w", encoding="utf-8") as f:
    json.dump(n2v_summary, f, ensure_ascii=False, indent=2)
with open(RES / "plugin_node2vec_summary.json", "w", encoding="utf-8") as f:
    json.dump(n2v_summary, f, ensure_ascii=False, indent=2)
print("[node2vec plugin] friend hit@5 = %.3f (gensim baseline %.3f), covered acc=%s macroF1=%s" % (
    friend_hit5, base_friend_hit5, acc, f1m))
print("ALL PLUGIN RUNS DONE")
