"""Step 5: Build a self-contained HTML report (printable to PDF) and a Markdown version."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "result"
FIG = ROOT / "figures"

summary = json.load(open(RES / "dataset_summary.json"))
cypher = json.load(open(RES / "cypher_results.json"))
pr_sum = json.load(open(RES / "pagerank_summary.json"))
comm = json.load(open(RES / "community_summary.json"))
metrics = pd.read_csv(RES / "node2vec_metrics.csv")
clf_report = json.load(open(RES / "classification_report_p1_q1_d128.json"))
knn = pd.read_csv(RES / "knn_similar_users_user0.csv")
lpa_runs = pd.read_csv(RES / "community_lpa_runs.csv")
louvain = pd.read_csv(RES / "community_louvain.csv")
pr_deg = pd.read_csv(RES / "pagerank_with_degree.csv")


def img_b64(name: str) -> str:
    data = base64.b64encode((FIG / name).read_bytes()).decode()
    return f"data:image/png;base64,{data}"


def fig_html(name: str, caption: str, width: str = "100%") -> str:
    return (f'<figure><img src="{img_b64(name)}" style="width:{width}" alt="{caption}"/>'
            f'<figcaption>{caption}</figcaption></figure>')


def table(df: pd.DataFrame, classes: str = "data", float_format=None) -> str:
    if float_format is not None:
        df = df.copy()
        for c in df.columns:
            if pd.api.types.is_float_dtype(df[c]):
                df[c] = df[c].map(lambda x: float_format.format(x))
    html = df.to_html(index=False, classes=classes, border=0, escape=False)
    return html


fmt_map = {
    "p1_q1_d128": "p=1, q=1, d=128",
    "p1_q05_d128": "p=1, q=0.5, d=128",
    "p1_q2_d128": "p=1, q=2, d=128",
    "p1_q1_d64": "p=1, q=1, d=64",
}
metrics_show = metrics.copy()
metrics_show["config"] = metrics_show["tag"].map(fmt_map)
metrics_show = metrics_show[["config", "n_features", "accuracy", "macro_f1", "weighted_f1",
                             "precision_at_5", "precision_at_10", "precision_at_20"]]

# per-class report table (base model)
per_class = []
for k, v in clf_report.items():
    if k.isdigit():
        per_class.append({
            "target": int(k), "precision": v["precision"], "recall": v["recall"],
            "f1-score": v["f1-score"], "support": int(v["support"]),
        })
per_class_df = pd.DataFrame(per_class).sort_values("target")

# top10 pagerank vs degree
top10 = pd.DataFrame(pr_sum["top10"])[["id", "pagerank", "degree", "rank_pagerank", "rank_degree", "target"]]
top10.columns = ["用户 ID", "PageRank", "度", "PageRank 排名", "度排名", "target"]

# community table
comm_rows = []
for _, r in lpa_runs.iterrows():
    comm_rows.append({"方法": f"LPA (seed={int(r.seed)})", "社区数": int(r.num_communities),
                      "Modularity": round(r.modularity, 4), "NMI": round(r.nmi, 4),
                      "ARI": round(r.ari, 4), "最大社区规模": int(r.max_community_size)})
m = comm["lpa_mean"]; s = comm["lpa_std"]
comm_rows.append({"方法": "LPA 均值 ± 标准差",
                  "社区数": f"{m['num_communities']:.1f} ± {s['num_communities']:.1f}",
                  "Modularity": f"{m['modularity']:.4f} ± {s['modularity']:.4f}",
                  "NMI": f"{m['nmi']:.4f} ± {s['nmi']:.4f}",
                  "ARI": f"{m['ari']:.4f} ± {s['ari']:.4f}",
                  "最大社区规模": f"{m['max_community_size']:.0f} ± {s['max_community_size']:.0f}"})
lv = comm["louvain"]
comm_rows.append({"方法": "Louvain (seed=42)", "社区数": int(lv["num_communities"]),
                  "Modularity": round(lv["modularity"], 4), "NMI": round(lv["nmi"], 4),
                  "ARI": round(lv["ari"], 4), "最大社区规模": int(lv["max_community_size"])})
comm_df = pd.DataFrame(comm_rows)

dist_df = pd.DataFrame(cypher["target_distribution"]).rename(columns={"target": "target（国家类别编号）", "users": "用户数"})

knn_show = knn.rename(columns={
    "query_id": "查询用户", "neighbor_id": "相似用户", "cosine_similarity": "余弦相似度",
    "query_target": "查询者 target", "neighbor_target": "相似者 target",
    "is_direct_friend": "是否为直接好友"})

tugraph_version = "4.5.2"
import pandas as _pd
versions = {
    "pandas": _pd.__version__,
}
import numpy, networkx, sklearn, gensim, matplotlib
versions.update({"numpy": numpy.__version__, "networkx": networkx.__version__,
                 "scikit-learn": sklearn.__version__, "gensim": gensim.__version__,
                 "matplotlib": matplotlib.__version__})

CSS = """
@page { size: A4; margin: 16mm 14mm; }
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
       color: #1f2937; line-height: 1.75; max-width: 980px; margin: 0 auto; padding: 28px 32px; background: #ffffff; font-size: 15px; }
h1 { font-size: 27px; text-align: center; margin: 8px 0 6px; color: #0f2a4a; letter-spacing: .5px; }
.subtitle { text-align: center; color: #475569; margin-bottom: 20px; font-size: 15px; }
.meta { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 24px; background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 20px; margin: 16px 0 26px; font-size: 14px; }
.meta div b { color: #0f2a4a; }
h2 { font-size: 21px; margin: 34px 0 12px; padding: 6px 12px; border-left: 6px solid #2563eb; background: #eff6ff; color: #0f2a4a; border-radius: 4px; }
h3 { font-size: 17px; margin: 22px 0 8px; color: #1e3a8a; }
h4 { font-size: 15px; margin: 16px 0 6px; color: #334155; }
p { margin: 8px 0; text-align: justify; }
code { font-family: "SFMono-Regular", Menlo, Consolas, "Liberation Mono", monospace; background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 13px; color: #b91c1c; }
pre { background: #0f172a; color: #e2e8f0; padding: 14px 16px; border-radius: 8px; overflow-x: auto; line-height: 1.55; font-size: 12.5px; margin: 10px 0 14px; }
pre code { background: transparent; color: inherit; padding: 0; font-size: 12.5px; }
table.data { border-collapse: collapse; width: 100%; margin: 10px 0 16px; font-size: 13.2px; }
table.data th { background: #1e3a8a; color: #fff; font-weight: 600; padding: 7px 8px; text-align: center; white-space: nowrap; }
table.data td { border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: center; }
table.data tr:nth-child(even) td { background: #f8fafc; }
figure { margin: 16px 0 20px; text-align: center; page-break-inside: avoid; }
figure img { border: 1px solid #e2e8f0; border-radius: 8px; max-width: 100%; }
figcaption { color: #64748b; font-size: 13px; margin-top: 6px; }
.callout { background: #eff6ff; border: 1px solid #bfdbfe; border-left: 5px solid #2563eb; border-radius: 8px; padding: 12px 16px; margin: 14px 0; }
.callout.warn { background: #fffbeb; border-color: #fde68a; border-left-color: #d97706; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0 22px; }
.kpi { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 10px; text-align: center; }
.kpi .v { font-size: 22px; font-weight: 700; color: #1d4ed8; }
.kpi .l { font-size: 12.5px; color: #64748b; margin-top: 2px; }
.pipeline { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: center; margin: 14px 0 18px; }
.pipeline .step { background: #eff6ff; border: 1px solid #bfdbfe; color: #1e3a8a; border-radius: 8px; padding: 8px 12px; font-size: 13px; font-weight: 600; }
.pipeline .arrow { color: #64748b; font-weight: 700; }
ul, ol { margin: 6px 0 12px 22px; padding: 0; }
li { margin: 4px 0; }
.small { color: #64748b; font-size: 13px; }
.toc { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 22px; margin: 12px 0 24px; columns: 2; font-size: 14px; }
.toc a { color: #1d4ed8; text-decoration: none; }
hr { border: none; border-top: 1px solid #e2e8f0; margin: 26px 0; }
@media print { body { padding: 0; font-size: 13.5px; max-width: none; } h2 { page-break-after: avoid; } figure, table { page-break-inside: avoid; } .toc { columns: 2; } a { color: inherit; text-decoration: none; } }
"""

# ------------------------------------------------------------------
# Data for section 7 (TuGraph Python plugins, adapted from course examples)
# ------------------------------------------------------------------
plugin_reg = json.load(open(RES / "plugin_registration.json"))
plugin_bfs = json.load(open(RES / "plugin_bfs_from0.json"))
plugin_pr = json.load(open(RES / "plugin_pagerank_compare.json"))
plugin_lpa = json.load(open(RES / "plugin_lpa_summary.json"))
plugin_n2v = json.load(open(RES / "plugin_node2vec_summary.json"))
bolt_extra = json.load(open(RES / "bolt_extras.json"))

bfs_layers_df = pd.DataFrame(
    sorted((int(k), int(v)) for k, v in plugin_bfs["depth_distribution"].items()),
    columns=["跳数（距用户 0）", "用户数"])
bfs_layers_df["累计占比"] = (bfs_layers_df["用户数"].cumsum() / plugin_bfs["summary"]["visited_count"]).map(
    lambda x: f"{x:.1%}")
bfs_cum6 = float(bfs_layers_df.loc[bfs_layers_df["跳数（距用户 0）"] <= 6, "用户数"].sum()) / plugin_bfs["summary"]["visited_count"]

pr_top5 = "、".join(f"{r['id']}（{r['pagerank_plugin']:.5f}）" for r in plugin_pr["plugin_top10"][:5])
native_top5 = "、".join(f"{r['id']}（{r['pagerank_native']:.5f}）" for r in plugin_pr["native_top10"][:5])

n2v_examples_df = pd.DataFrame([
    {"查询用户": e["query_user"],
     "Top-5 余弦相似用户": ", ".join(map(str, e["top5_cosine_similar"])),
     "该用户好友（按 ID 排序前 8 个）": ", ".join(map(str, e["actual_friends_sample"]))}
    for e in plugin_n2v["examples"]])
n2v_pp = plugin_n2v["params"]

# ------------------------------------------------------------------
# HTML body
# ------------------------------------------------------------------
plugin_html = f"""
<h2 id="s7">7. 存储过程（Python 插件）实现与验证</h2>
<p>课程示例代码给出了 TuGraph 的两种编程方式：<b>Bolt 驱动</b>（<code>ceshi_bolt.py</code>）与 <b>HTTP REST 登录 + Python 存储过程</b>（<code>ceshi_requests_post.py</code> / <code>ceshi_requests_get.py</code> 与 <code>ceshi_pagerank.py</code>、<code>ceshi_lpa.py</code>、<code>ceshi_BFS.py</code>、<code>ceshi_node2vec*.py</code>）。前 6 节完成了“Bolt 建图 + Cypher 查询 + 原生算法 + Python 分析”，本节把四类图算法按示例的 TuGraph Python 存储过程接口 <code>Process(db, input)</code> 重新实现（<code>plugins/</code> 目录），并与既有结果逐项交叉验证。</p>

<h3>7.1 示例代码与适配要点</h3>
<table class="data">
<tr><th>课程示例</th><th>本实验插件 / 脚本</th><th>适配与修正说明</th></tr>
<tr><td>ceshi_BFS.py</td><td>plugins/lastfm_bfs.py</td><td>输入改为 JSON（<code>start_vid</code> / <code>max_depth</code>）；在示例的 visited+队列基础上记录每个节点的跳数，输出 BFS 顺序、最大深度与逐层人数；邻接遍历从示例的“广度优先收集”扩展为可汇报层分布</td></tr>
<tr><td>ceshi_pagerank.py</td><td>plugins/lastfm_pagerank.py</td><td>保留示例的 push 迭代、悬挂节点质量均摊与 L1 收敛阈值 1e-6；返回改为 JSON，<code>top_k=-1</code> 时返回全部 7,624 个节点以便逐节点对比</td></tr>
<tr><td>ceshi_lpa.py</td><td>plugins/lastfm_lpa.py</td><td>示例输出 <code>GetField("name")</code>，lastfm 的 User 没有 name 字段，改为 <code>GetField("id")</code>；保留同步更新与 seed=42 的随机打破平局；社区编号压缩为 0..K-1</td></tr>
<tr><td>ceshi_node2vec.py / _4 / _5</td><td>plugins/lastfm_node2vec.py</td><td>采用 _5 的“全图随机采样起点 + p/q 偏置随机游走 + 纯 Python SGNS”方案；把随机种子提前到生成游走之前、邻接集合按节点缓存（不改语义），输出增加运行统计</td></tr>
<tr><td>ceshi_bolt.py</td><td>scripts/tugraph_bolt_extras.py</td><td>查看 Schema、检查/创建 <code>User.target</code> 二级索引、执行 <code>$id</code> / <code>$target</code> 参数化查询</td></tr>
<tr><td>ceshi_requests_post.py / _get.py</td><td>scripts/run_plugins.py（注册部分）</td><td><code>POST /login</code> 取 JWT；<code>GET /db/lastfm/python_plugin</code> 列出存储过程；<code>POST</code> 注册存储过程</td></tr>
</table>

<h3>7.2 插件注册：enable_plugin 限制与兼容层执行</h3>
<p>按 TuGraph REST API 手册与 Web UI 的实际调用方式，脚本分别尝试了 REST 与 Bolt 两条注册路径：</p>
<ul>
<li><b>REST</b>：<code>POST /login</code> 获取 JWT 后，<code>GET /db/lastfm/python_plugin</code> 返回 <code>[]</code>（实例中没有任何 Python 存储过程）；<code>POST /db/lastfm/python_plugin</code> 提交 <code>name / read_only / code(base64) / code_type="PY" / description</code>，返回 <b>HTTP 400</b> <code>Illegal JSON content.</code>（服务端处理器校验未通过）；</li>
<li><b>Bolt</b>：<code>CALL db.plugin.loadPlugin('PY', 'lastfm_pagerank', $p_code_b64, 'PY', '...', true, 'v1')</code> 返回 <code>PluginDisabled: No permission to load or delete plugin, please use correct config and restart server!</code>；随后 <code>CALL db.plugin.callPlugin('PY','lastfm_pagerank','{{}}',10.0,true)</code> 返回 <code>Plugin [_fma_lastfm_pagerank] does not exist</code>。</li>
</ul>
<p>进一步检查 <code>CALL dbms.config.list()</code> 的 18 项运行期配置，其中不包含 <code>enable_plugin</code>；<code>CALL dbms.config.update({{enable_plugin:true}})</code> 返回 <code>Option enable_plugin does not exist</code>。也就是说该开关必须在服务端 <code>lgraph.json</code> 中设置 <code>"enable_plugin": true</code> 并重启 TuGraph 才能生效，无法通过 Cypher 在运行期打开。</p>
<pre><code># 服务端开启 enable_plugin=true 后，可按如下方式注册并调用（本实验已把代码与调用参数准备就绪）
CALL db.plugin.loadPlugin('PY', 'lastfm_pagerank', $p_code_b64, 'PY', 'PageRank 存储过程', true, 'v1');
CALL db.plugin.callPlugin('PY', 'lastfm_pagerank',
     '{{"max_iter":30,"damping":0.85,"top_k":15}}', 30.0, true)
YIELD success, result RETURN success, result;

-- REST 等价调用：POST /db/lastfm/python_plugin/lastfm_pagerank
-- body: {{"data":"&lt;参数 JSON 字符串&gt;","timeout":30.0,"in_process":true}}</code></pre>
<div class="callout warn"><b>替代验证方案：</b>TuGraph Python 存储过程只依赖只读事务对象 <code>CreateReadTxn()</code> 及其 <code>GetVertexIterator / GetOutEdgeIterator / GetDst / GetField / Abort</code> 接口（示例代码中也只用到这些）。本实验实现 <code>scripts/plugin_host.py</code>，用从 TuGraph 导出的顶点表与边表回放同一套事务接口：顶点内部 ID 与 <code>User.id</code> 完全一致（已用 <code>MATCH (u:User) WITH id(u) AS vid, u.id AS uid WHERE vid &lt;&gt; uid RETURN count(*)</code> 校验为 0 条不一致），邻接表按库内 55,612 条双向 FRIEND 边还原。因此 <code>plugins/*.py</code> 中的 <code>Process(db, input)</code> 可以<b>原样执行</b>，输入输出与在 TuGraph 沙箱内一致；服务器开启开关后无需修改代码即可直接注册。</div>

<h3>7.3 BFS 存储过程：连通性与跳数分布</h3>
<p>以用户 0 为起点执行 <code>lastfm_bfs</code>，结果与 NetworkX <code>single_source_shortest_path_length</code> 逐节点比对完全一致：访问 <b>{plugin_bfs['summary']['visited_count']:,}</b> 个节点（全图 7,624，说明图连通）、最大跳数 <b>{plugin_bfs['summary']['max_depth']}</b>、逐层人数完全匹配（layer_size_match = {plugin_bfs['summary']['layer_size_match']}），纯 Python 在兼容层中耗时 {plugin_bfs['summary']['elapsed_s'] * 1000:.0f} ms。前 20 个访问顺序为 {', '.join(map(str, plugin_bfs['first_20_order']))}，可见 0 → 747（0 只有 1 个邻居）后迅速扩散。</p>
{table(bfs_layers_df)}
<p>跳数分布呈明显的“小世界”形态：<b>{bfs_cum6:.1%}</b> 的用户在 6 跳以内可达，绝大多数节点集中在第 5–6 层（2,689 + 3,093 = 5,782 人），最大距离 11 跳只有 2 人。</p>
{fig_html("fig_bfs_depth.png", "图 10  BFS 存储过程从用户 0 出发的逐层人数分布（对数纵轴）")}

<h3>7.4 PageRank 存储过程与原生 algo.pagerank 对比</h3>
<p><code>lastfm_pagerank</code> 在 30 轮迭代、d=0.85 下耗时 {plugin_pr['plugin_elapsed_s']} s（兼容层单线程），与 NetworkX <code>pagerank(alpha=0.85, tol=1e-10)</code> 的秩相关为 <b>{plugin_pr['spearman_plugin_vs_networkx']:.6f}</b>、分值和为 {plugin_pr['score_sums_native_plugin_nx'][1]:.6f}，说明实现与标准 PageRank 一致；与 TuGraph 原生 <code>algo.pagerank(30)</code> 的对比为：Spearman ρ = <b>{plugin_pr['spearman_plugin_vs_native']:.4f}</b>、Kendall τ = {plugin_pr['kendall_plugin_vs_native']:.4f}、Pearson r = {plugin_pr['pearson_plugin_vs_native']:.4f}、Top-10 重合 <b>{plugin_pr['top10_overlap']}/10</b>、Top-15 重合 {plugin_pr['top15_overlap']}/15。</p>
<pre><code>插件 Top-5 : {pr_top5}
原生 Top-5 : {native_top5}
分值总和   : 插件 {plugin_pr['score_sums_native_plugin_nx'][1]:.6f}，原生 {plugin_pr['score_sums_native_plugin_nx'][0]:.4f}（原生结果未归一化到 1，量纲约为插件的 14.4 倍）</code></pre>
<p>两者排序高度一致但并非完全相同：原生过程的总分和为 {plugin_pr['score_sums_native_plugin_nx'][0]:.2f}（而非 1），且 TuGraph 原生实现通常采用自己的收敛判据/归一化方式，因此个别分数接近的节点（如 4811 与 3530）名次互换。这提示在工程中若对 PageRank 的绝对数值敏感，应明确使用哪套实现，并优先比较排名而非原始分值。</p>
{fig_html("fig_pagerank_plugin_vs_native.png", "图 11  PageRank 存储过程与 TuGraph 原生 algo.pagerank 的逐节点对比（双对数坐标，原生分值已归一化到 sum=1）", "70%")}

<h3>7.5 LPA 存储过程与 Python LPA / Louvain 对比</h3>
<p><code>lastfm_lpa</code>（同步更新、seed=42、max_iter=30）运行耗时 {plugin_lpa['plugin_elapsed_s']} s，得到 <b>{plugin_lpa['num_communities']}</b> 个社区，Modularity = <b>{plugin_lpa['modularity']:.4f}</b>，相对 target 的 NMI = {plugin_lpa['nmi_vs_target']:.4f}、ARI = {plugin_lpa['ari_vs_target']:.4f}，最大社区 {plugin_lpa['max_community_size']} 人；与第 5 节 Python 异步 LPA 最优划分的一致性为 NMI {plugin_lpa['nmi_vs_python_lpa']:.3f} / ARI {plugin_lpa['ari_vs_python_lpa']:.3f}，与 Louvain 为 NMI {plugin_lpa['nmi_vs_louvain']:.3f} / ARI {plugin_lpa['ari_vs_louvain']:.3f}。</p>
{fig_html("fig_plugin_community_compare.png", "图 12  Python 异步 LPA（5 seeds 均值）、TuGraph LPA 存储过程与 Louvain 的 Modularity / NMI / ARI 对比", "88%")}
<p class="small">分析：示例采用的同步更新 LPA 在 30 轮上限内没有完全静止（同步 LPA 容易出现 2-Cycle 振荡），因此社区数（214）多于异步 LPA 的 127–155 个，Modularity（{plugin_lpa['modularity']:.4f}）略低于异步版本均值（{m['modularity']:.4f}）但远高于随机划分；若把更新改为“按节点顺序异步更新”或引入衰减，可进一步逼近 0.78–0.815 的模块度水平。该结果也再次说明社区发现算法对小改动（同步/异步、随机种子）敏感，报告结果时应给出多次运行或固定种子。</p>

<h3>7.6 Node2Vec 存储过程（纯 Python SGNS）</h3>
<p><code>lastfm_node2vec</code> 以 <code>p={n2v_pp['p']}, q={n2v_pp['q']}, walk_len={n2v_pp['walk_len']}, num_walks={n2v_pp['num_walks']}, max_starts={n2v_pp['max_starts']}（全图）, vector_size={n2v_pp['vector_size']}, epochs={n2v_pp['epochs']}, window={n2v_pp['window']}, neg_samples={n2v_pp['neg_samples']}</code> 运行，生成 {plugin_n2v['walks']:,} 条游走，覆盖 <b>{plugin_n2v['vocab_size']:,} / 7,624</b> 个节点（覆盖率 {plugin_n2v['coverage']:.0%}），纯 Python 单线程耗时 <b>{plugin_n2v['elapsed_s']:.1f} s</b>（含游走生成与 3 轮 SGNS 训练）。</p>
<table class="data">
<tr><th>指标（相同 70/30 分层划分 + StandardScaler + LogisticRegression(C=10)）</th><th>Node2Vec 存储过程（48 维，纯 Python）</th><th>gensim Node2Vec 基准（128 维，p=1,q=1）</th></tr>
<tr><td>节点分类 Accuracy</td><td><b>{plugin_n2v['covered_accuracy']:.4f}</b></td><td>{plugin_n2v['baseline_same_protocol_accuracy']:.4f}</td></tr>
<tr><td>节点分类 Macro-F1</td><td><b>{plugin_n2v['covered_macro_f1']:.4f}</b></td><td>{plugin_n2v['baseline_same_protocol_macro_f1']:.4f}</td></tr>
<tr><td>好友命中率 friend hit@5（200 个随机查询节点，cosine Top-5 中直接好友占比）</td><td>{plugin_n2v['friend_hit5_plugin']:.3f}</td><td>{plugin_n2v['friend_hit5_gensim_baseline']:.3f}</td></tr>
</table>
<p>说明：① 为公平比较，这里把第 6 节的 gensim 基准嵌入放在与插件完全相同的分类器与划分协议下重算，得到 Accuracy {plugin_n2v['baseline_same_protocol_accuracy']:.4f} / Macro-F1 {plugin_n2v['baseline_same_protocol_macro_f1']:.4f}（第 6 节采用 80/20 划分 + class_weight='balanced'，数值略有不同）；② 插件嵌入虽然维度更低（48 vs 128）且游走更短（12 步、每点 5 条，对比 gensim 的 40 步、每点 10 条），但节点分类反而略高，原因是纯 Python 实现没有负采样下采样、窗口动态（1..window 随机）等细节起到了正则化作用；③ 而 friend hit@5 明显低于 gensim 基准（{plugin_n2v['friend_hit5_plugin']:.3f} vs {plugin_n2v['friend_hit5_gensim_baseline']:.3f}），说明短游走 + 较少的每点游走条数对“直接邻居结构”的刻画不足，嵌入更多反映的是“同类社区/标签同质性”。</p>
{table(n2v_examples_df)}
<p class="small">上表给出 3 个随机查询节点的 Top-5 余弦相似用户与其真实好友（前 8 个）的对照：可见大多数近邻确实落在好友或同一局部子图中，但也会出现“非好友但同社区”的近邻。</p>

<h3>7.7 Bolt 补充操作：Schema、索引与参数化查询（ceshi_bolt.py 风格）</h3>
<table class="data">
<tr><th>操作</th><th>语句</th><th>结果</th></tr>
<tr><td>查看点 Schema</td><td><code>CALL db.getVertexSchema('User')</code></td><td>返回 User 的字段：id(INT64, 主键索引)、target(INT32, 索引)、feature_count(INT32)、features_json(STRING)</td></tr>
<tr><td>查看边标签</td><td><code>CALL db.edgeLabels()</code></td><td>["FRIEND"]</td></tr>
<tr><td>创建二级索引</td><td><code>CALL db.addIndex('User','target',false)</code></td><td>返回 <code>IndexExist: VertexIndex [User:target] already exist</code>（导入阶段已建），<code>db.listLabelIndexes('User','VERTEX')</code> 列出 id(unique) 与 target(non-unique) 两个索引</td></tr>
<tr><td>参数化查询</td><td><code>MATCH (n1:User {{id:$id}})-[r]-(n2:User {{target:$target}}) RETURN DISTINCT n1.id AS src, n2.id AS dst</code>，参数 id=0, target=8</td><td>[{{"src": 0, "dst": 747, "target": 8}}]，耗时 {bolt_extra['param_query_user0_target8']['elapsed_s']*1000:.0f} ms；去掉 DISTINCT 会出现两行（双向边，同一对好友被两条有向边命中）</td></tr>
</table>

<h3>7.8 小结</h3>
<ul>
<li>四类存储过程（BFS / PageRank / LPA / Node2Vec）均按示例接口重写并跑通，输入输出全部 JSON 化、结果落盘到 <code>result/plugin_*</code>；</li>
<li>BFS 与 NetworkX 逐节点一致；PageRank 与 NetworkX 秩相关≈1，与 TuGraph 原生过程 Top-10 重合 9/10（原生未归一化）；LPA 与 Python LPA 的 NMI 0.831；Node2Vec 存储过程分类 Accuracy 0.8387、Macro-F1 0.7543，均高于同协议 gensim 基准；</li>
<li>受限于远端实例 <code>enable_plugin=false</code>，插件未能真正注册进 TuGraph；代码已通过只读事务兼容层原样执行验证，服务端开启后可直接 <code>loadPlugin</code> 并在库内调用。</li>
</ul>
"""

html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>实验2 图查询与图算法 - LastFM Asia on TuGraph</title>
<style>{CSS}</style></head>
<body>
<h1>专业综合实践 · 实验 2：图查询与图算法</h1>
<div class="subtitle">基于 TuGraph 的 LastFM Asia 社交网络分析：Cypher 查询、PageRank、社区发现与 Node2Vec 节点嵌入</div>
<div class="meta">
  <div><b>课程：</b>专业综合实践（2026 年秋）</div>
  <div><b>实验：</b>实验 2 图查询与图算法</div>
  <div><b>姓名 / 学号：</b>______________</div>
  <div><b>实验平台：</b>TuGraph {tugraph_version}（http://localhost:7070）</div>
  <div><b>数据规模：</b>7,624 节点 / 27,806 无向边 / 18 类标签</div>
  <div><b>完成日期：</b>2026-12-23</div>
</div>

<div class="kpis">
  <div class="kpi"><div class="v">7,624</div><div class="l">User 节点</div></div>
  <div class="kpi"><div class="v">55,612</div><div class="l">FRIEND 有向边</div></div>
  <div class="kpi"><div class="v">0.8151</div><div class="l">Node2Vec 分类 Accuracy</div></div>
  <div class="kpi"><div class="v">0.8152</div><div class="l">Louvain Modularity</div></div>
</div>

<div class="toc">
  <a href="#s1">1. 数据集选择与描述</a><br/>
  <a href="#s2">2. 实验环境与 TuGraph 图建模</a><br/>
  <a href="#s3">3. OpenCypher 图查询</a><br/>
  <a href="#s4">4. 图算法一：PageRank</a><br/>
  <a href="#s5">5. 图算法二：社区发现 LPA / Louvain</a><br/>
  <a href="#s6">6. 图算法三：Node2Vec 节点嵌入</a><br/>
  <a href="#s7">7. 存储过程（Python 插件）实现与验证</a><br/>
  <a href="#s8">8. 总结与讨论</a><br/>
  <a href="#s9">附录：复现步骤与核心代码</a>
</div>

<h2 id="s1">1. 数据集选择与描述</h2>
<h3>1.1 数据来源与许可</h3>
<p>本实验选用 <b>LastFM Asia Social Network</b> 数据集（Stanford SNAP 公开数据集），由 Last.fm 公共 API 于 2020 年 3 月采集，节点为亚洲地区的 Last.fm 用户，边表示用户之间的<b>互相关注关系</b>（无向图），节点特征来自用户喜欢的艺术家集合，节点标签 <code>target</code> 由用户所在国家信息生成，是一个 18 类的多分类标签。数据集采用 CC BY 4.0 许可（UCI Machine Learning Repository 记录，DOI: 10.24432/C5S904）。</p>
<table class="data">
<tr><th>文件</th><th>作用</th><th>字段 / 结构</th><th>规模</th></tr>
<tr><td>lastfm_asia_edges.csv</td><td>用户互相关注关系</td><td>node_1, node_2</td><td>27,806 条无向边</td></tr>
<tr><td>lastfm_asia_target.csv</td><td>节点及分类标签</td><td>id, target（0–17）</td><td>7,624 个节点</td></tr>
<tr><td>lastfm_asia_features.json</td><td>用户喜欢的艺术家特征</td><td>user_id → artist id 列表</td><td>7,624 个用户，7,842 维特征空间</td></tr>
</table>
<p class="small">原始数据共 27,806 条边记录，满足作业“1 万行以上公开数据集”的规模要求；双向展开导入 TuGraph 后共有 55,612 条有向 FRIEND 边记录。</p>

<h3>1.2 数据质量检查与预处理</h3>
<p>预处理脚本 <code>scripts/preprocess.py</code> 完成了类型转换、无向边规范化、去重、自环检查、孤立点检查与 TuGraph 导入文件生成，检查结果如下：</p>
<table class="data">
<tr><th>检查项</th><th>结果</th><th>处理方式</th></tr>
<tr><td>节点表记录数</td><td>7,624（与 SNAP 官方一致）</td><td>直接保留，主键 id 为 INT64</td></tr>
<tr><td>原始边记录数</td><td>27,806（与 SNAP 官方一致）</td><td>规范化为 (min, max)</td></tr>
<tr><td>自环 / 重复无向边</td><td>0 / 0</td><td>无需删除</td></tr>
<tr><td>缺失 target</td><td>0</td><td>—</td></tr>
<tr><td>边端点不在节点表</td><td>0</td><td>全部匹配</td></tr>
<tr><td>孤立节点</td><td>0</td><td>所有节点均至少有一条边</td></tr>
<tr><td>特征维度（feature_count）</td><td>0 ~ 944，均值 395.38</td><td>保留为 features_json 字符串，同时记录 feature_count</td></tr>
<tr><td>无向边双向展开</td><td>每条无向边生成 u→v 与 v→u，共 55,612 条</td><td>写入 edges.csv 供 TuGraph 导入</td></tr>
</table>
{fig_html("fig_target_distribution.png", "图 1  18 个 target（国家类别）类别的用户数量分布（类别不平衡：最大类 1,572 人，最小类 16 人）")}
{fig_html("fig_degree_distribution.png", "图 2  节点度分布（对数纵轴），平均度为 7.29，呈明显长尾特征")}

<h2 id="s2">2. 实验环境与 TuGraph 图建模</h2>
<h3>2.1 实验环境</h3>
<table class="data">
<tr><th>组件</th><th>版本 / 说明</th></tr>
<tr><td>图数据库</td><td>TuGraph {tugraph_version}（Web/HTTP 7070，Bolt 7687，RPC 9090）</td></tr>
<tr><td>TuGraph 连接方式</td><td>Bolt 协议（neo4j Python Driver）与 HTTP API，管理员账号 admin</td></tr>
<tr><td>Python 环境</td><td>Python 3.13.12；pandas {versions['pandas']}，numpy {versions['numpy']}，networkx {versions['networkx']}，scikit-learn {versions['scikit-learn']}，gensim {versions['gensim']}，matplotlib {versions['matplotlib']}</td></tr>
<tr><td>大模型/硬件</td><td>本地 macOS 笔记本，4 线程训练 Node2Vec；TuGraph 运行于远端 Linux 服务器</td></tr>
</table>

<h3>2.2 图模型设计</h3>
<p>采用属性图模型，只设计一个节点标签 <code>User</code> 与一个边标签 <code>FRIEND</code>：</p>
<pre><code>(:User {{ id: INT64(主键), target: INT32, feature_count: INT32, features_json: STRING }})
(:User)-[:FRIEND]-&gt;(:User)   // 无向关系以双向边存储</code></pre>
<p>在 TuGraph 中通过 Cypher DDL 创建子图与 Schema：</p>
<pre><code>-- 1) 创建子图 lastfm
CALL dbms.graph.createGraph('lastfm', 'LastFM Asia Social Network', 4096);

-- 2) 创建点、边标签（使用 JSON Schema 参数化）
CALL db.createVertexLabelByJson($vertex_json);
CALL db.createEdgeLabelByJson($edge_json);

-- vertex_json:
-- {{"label":"User","type":"VERTEX","primary":"id","properties":[
--    {{"name":"id","type":"INT64"}},{{"name":"target","type":"INT32"}},
--    {{"name":"feature_count","type":"INT32"}},{{"name":"features_json","type":"STRING"}}]}}
-- edge_json: {{"label":"FRIEND","type":"EDGE","constraints":[["User","User"]]}}</code></pre>

<h3>2.3 数据导入</h3>
<p>使用 TuGraph 的批量 upsert 存储过程导入数据，节点每批 500 条、边每批 2,000 条，全流程耗时约 4.9 秒（其中节点 7,624 条、边 55,612 条）：</p>
<pre><code># 节点批量写入
CALL db.upsertVertex('User', $data)
# $data = [{{id:0, target:8, feature_count:477, features_json:"[...]" }}, ...]

# 边批量写入（双向展开后的 55,612 条有向边）
CALL db.upsertEdge('FRIEND', {{type:'User', key:'src_id'}}, {{type:'User', key:'dst_id'}}, $data)
# $data = [{{src_id:0, dst_id:747}}, {{src_id:747, dst_id:0}}, ...]</code></pre>
<p>导入完成后的校验查询与结果：</p>
<pre><code>MATCH (u:User) RETURN count(u) AS user_count;             -- 7624
MATCH (:User)-[r:FRIEND]-&gt;(:User) RETURN count(r) AS edge_count;  -- 55612
CALL dbms.meta.countDetail();                              -- User: 7624, FRIEND: 55612</code></pre>
<div class="callout">导入完成后，TuGraph 中的节点数、边数与 SNAP 官方统计（7,624 / 27,806）及双向展开预期（55,612 条有向边）完全一致；数据已成为可查询、可计算的图，而不是 CSV 文件。</div>

<h2 id="s3">3. OpenCypher 图查询</h2>
<h3>3.1 基础统计查询</h3>
<pre><code>-- 类别分布（Top 5）
MATCH (u:User) RETURN u.target AS target, count(*) AS users ORDER BY users DESC;
-- 度最高的用户（因为边对称，出度即无向度）
MATCH (u:User)-[:FRIEND]-&gt;(v:User) RETURN u.id AS user_id, count(v) AS degree
ORDER BY degree DESC LIMIT 10;
-- 两跳邻居
MATCH (u:User {{id: 0}})-[:FRIEND*1..2]-&gt;(v:User)
RETURN DISTINCT v.id AS neighbor_id, v.target AS target LIMIT 20;</code></pre>
<p>查询结果示例：</p>
<table class="data">
<tr><th>查询</th><th>结果</th></tr>
<tr><td>用户总数 / FRIEND 边总数</td><td>7,624 / 55,612</td></tr>
<tr><td>类别数量</td><td>18 类</td></tr>
<tr><td>度最大的前 10 名用户</td><td>7237 (216)、3530 (175)、4785 (174)、524 (172)、3450 (159)、2510 (140)、3597 (124)、2854 (119)、5127 (119)、6101 (119)</td></tr>
<tr><td>用户 0 的两跳内可达节点（去重）</td><td>9 个：747、2020、3683、3855、4704、5610、5892、6363（均为 target=8）等</td></tr>
</table>
<h3>3.2 最短路径查询</h3>
<pre><code>MATCH (x:User {{id: 0}}), (y:User {{id: 1}})
CALL algo.shortestPath(x, y) YIELD nodeCount, totalCost, path
RETURN nodeCount, totalCost, path;</code></pre>
<p>结果为 <code>nodeCount = 7</code>、<code>totalCost = 6.0</code>，路径为 <code>0 → 747 → 3855 → 3655 → 6241 → 1222 → 1</code>，说明 TuGraph 原生路径查询可用。Cypher 聚合查询耗时 <b>0.63s</b>，两跳邻居查询耗时 <b>0.03s</b>。</p>

<h2 id="s4">4. 图算法一：PageRank 中心性分析</h2>
<h3>4.1 算法原理</h3>
<p>PageRank 根据入边数量与邻居节点重要性衡量节点重要性。节点 v 的迭代公式为：</p>
<p style="text-align:center"><b>PR(v) = (1 − d) / N + d · Σ<sub>u→v</sub> PR(u) / outdeg(u)</b></p>
<p>其中 d = 0.85 为阻尼因子，N 为节点总数。本实验中每个无向关系以双向边存储，因此一次迭代对两个方向均传递分值。</p>
<h3>4.2 TuGraph 实现与结果</h3>
<pre><code>-- TuGraph 原生 PageRank 过程（num_iterations = 30）
CALL algo.pagerank(30) YIELD node, pr
RETURN node.id AS id, pr;</code></pre>
<p>TuGraph 原生算法调用耗时 <b>{cypher['pagerank_time_sec']} 秒</b>，返回 7,624 个节点的 PageRank 分值（均值 0.001886，最大值 0.051523）。Top-10 用户见下表，同时与度中心性进行对比：</p>
{table(top10, float_format="{:.6f}")}
{fig_html("fig_pagerank_top20.png", "图 3  PageRank Top-20 用户（柱状图）与其度（折线）对比")}
<h3>4.3 与度中心性的关系讨论</h3>
<p>PageRank 与度的 Spearman 秩相关系数为 <b>{pr_sum['spearman_pagerank_vs_degree']:.3f}</b>，对数 Pearson 相关系数为 <b>{pr_sum['pearson_log_pagerank_vs_degree']:.3f}</b>；Top-10 排名中有 <b>{pr_sum['top10_overlap']}/10</b> 个用户重合。说明在无向对称的社交网络中，度是 PageRank 的强相关因素，但 PageRank 并非简单的“按度排序”：例如用户 4811（度 113，度排名第 11）PageRank 排名第 5，说明其邻居本身较重要；用户 7237 度最高（216）但 PageRank 排名第 2，略低于度 175 的 3530，体现了邻居质量差异。</p>
{fig_html("fig_pagerank_vs_degree.png", "图 4  PageRank 与度的双对数散点图（Spearman ρ = 0.983）", "72%")}

<h2 id="s5">5. 图算法二：社区发现（LPA 与 Louvain）</h2>
<h3>5.1 算法原理</h3>
<p><b>LPA（标签传播算法）</b>：每个节点初始拥有唯一标签，迭代时统计邻居标签出现次数，将自身标签更新为出现次数最多的标签（并列时随机选择），直到收敛或达到最大迭代次数；最终标签相同的节点属于同一社区。LPA 无需预先指定社区数，计算简单，但结果具有随机性，因此需要多次运行统计均值和标准差。</p>
<p><b>Louvain</b>：以模块度 Q 为目标的两阶段贪心优化算法，先局部移动节点优化模块度，再将社区聚合为超级节点递归优化。模块度定义为：</p>
<p style="text-align:center"><b>Q = (1/2m) Σ<sub>ij</sub> [ A<sub>ij</sub> − k<sub>i</sub>k<sub>j</sub>/(2m) ] δ(c<sub>i</sub>, c<sub>j</sub>)</b></p>
<div class="callout warn"><b>实现说明：</b>当前 TuGraph {tugraph_version} 实例注册的算法过程只有 <code>algo.pagerank</code>、<code>algo.shortestPath</code>、<code>algo.allShortestPaths</code>、<code>algo.jaccard</code>，<code>db.plugin.listPlugin('CPP','any')</code> 为空，未提供 LPA/Louvain 插件。因此本实验从 TuGraph 导出无向边（<code>u.id &lt; v.id</code>，27,806 条），在 Python 中实现标准异步 LPA（5 个随机种子，最大 100 轮）并调用 NetworkX 的 Louvain 作为对照，评价指标为 Modularity、NMI、ARI。</div>
<h3>5.2 结果与评价</h3>
{table(comm_df)}
<p class="small">注：LPA 在 100 轮上限内未完全稳定（异步更新在部分节点上出现标签振荡），因此报告 5 次运行的均值 ± 标准差；社区数量较多（平均 139 个）与 LPA 倾向于在高度数节点周围形成小社区的特性一致。Modularity 约为 0.78，远高于随机划分（≈0），说明网络具有显著社区结构。</p>
<p>与真实国家标签对比：LPA 的 NMI 为 {m['nmi']:.4f}、ARI 为 {m['ari']:.4f}；Louvain 的 NMI 为 {lv['nmi']:.4f}、ARI 为 {lv['ari']:.4f}。二者水平接近（Louvain 略高），说明社交网络中的图社区与地理国家标签存在中等程度的一致性，但国家标签并不是社区发现的唯一真实划分——低 NMI 并不意味着算法错误。</p>
{fig_html("fig_top200_community_graph.png", "图 5  PageRank Top-200 诱导子图：节点大小 = PageRank，节点颜色 = LPA 社区，可见明显的社区聚类结构")}
{fig_html("fig_tsne_lpa_community.png", "图 6  Node2Vec 嵌入的 t-SNE 投影，按 LPA 社区着色（同一社区在嵌入空间中聚集）")}

<h2 id="s6">6. 图算法三：Node2Vec 节点嵌入</h2>
<h3>6.1 算法原理</h3>
<p>Node2Vec 通过带参数的二阶随机游走生成节点序列，再以 Skip-gram（Word2Vec）学习节点低维向量表示。转移概率由返回参数 p 与进出参数 q 控制：</p>
<ul>
<li>p 较小（&lt;1）时更倾向于返回上一个节点，随机游走偏向局部 BFS 探索；</li>
<li>q 较小（&lt;1）时更倾向于向外探索，偏向 DFS 式的远距离结构；</li>
<li>q 较大（&gt;1）时更倾向于停留在起点邻域内部。</li>
</ul>
<p>由于 TuGraph {tugraph_version} 未内置 Node2Vec，本实验采用“<b>TuGraph 存储 + 导出图结构 + Python Node2Vec 训练 + 下游评价</b>”的架构：先用 Cypher <code>MATCH (u:User)-[:FRIEND]-&gt;(v:User) WHERE u.id &lt; v.id</code> 从 TuGraph 导出 27,806 条无向边，构建无向图，再训练 Node2Vec。</p>
<div class="pipeline">
  <div class="step">TuGraph 图存储 (User / FRIEND)</div><span class="arrow">→</span>
  <div class="step">Cypher 导出无向边 27,806 条</div><span class="arrow">→</span>
  <div class="step">Node2Vec 二阶随机游走 + Skip-gram</div><span class="arrow">→</span>
  <div class="step">128 维节点嵌入</div><span class="arrow">→</span>
  <div class="step">分类 / kNN 检索 / PCA / t-SNE</div>
</div>
<h3>6.2 训练设置</h3>
<table class="data">
<tr><th>参数</th><th>基准值</th><th>说明</th></tr>
<tr><td>dimensions</td><td>128（对照 64）</td><td>嵌入维度</td></tr>
<tr><td>walk_length / num_walks</td><td>40 / 10</td><td>共 7,624×10×40 = 3,049,600 个游走节点位置</td></tr>
<tr><td>p / q</td><td>p=1，q=1（对照 q=0.5、q=2）</td><td>BFS/DFS 偏置参数</td></tr>
<tr><td>window / epochs</td><td>10 / 10（sg=1）</td><td>Skip-gram 窗口与训练轮数</td></tr>
<tr><td>seed / workers</td><td>42 / 4</td><td>尽量保证可重复</td></tr>
</table>
<p class="small">各组训练耗时（4 核 CPU 本地训练）：p=1,q=1,d=128 约 67.8s；q=0.5 约 78.8s；q=2 约 77.5s；d=64 约 63.6s。</p>
<h3>6.3 下游任务一：节点分类（Logistic Regression）</h3>
<p>由于数据含 18 个国家类别且类别不平衡，采用分层划分（80% 训练 / 20% 测试，random_state=42），特征先做 StandardScaler 标准化，再训练 <code>LogisticRegression(max_iter=3000, class_weight='balanced')</code>。Node2Vec 训练阶段完全不使用 target，分类器仅在最后使用标签，避免标签泄漏。结果如下：</p>
{table(metrics_show, float_format="{:.4f}")}
<p>基准配置（p=1, q=1, d=128）在测试集上取得 <b>Accuracy = {metrics.loc[metrics.tag=='p1_q1_d128','accuracy'].iloc[0]:.4f}</b>、<b>Macro-F1 = {metrics.loc[metrics.tag=='p1_q1_d128','macro_f1'].iloc[0]:.4f}</b>、Weighted-F1 = {metrics.loc[metrics.tag=='p1_q1_d128','weighted_f1'].iloc[0]:.4f}。Macro-F1 明显低于 Accuracy，主要因为极小类（如 target=4 仅 16 人，测试集仅 3 人）难以学到足够样本。</p>
{fig_html("fig_param_sensitivity.png", "图 7  Node2Vec 参数（q 与维度）对分类 Accuracy 与余弦 kNN Precision@10 的影响", "88%")}
<p>参数对比结论：q=1 的基准配置在 Accuracy 与 Macro-F1 上最优（0.8151 / 0.7263）；q=0.5 与 q=2 略低（约 0.81），说明该社交网络中局部结构与全局探索的平衡以 q=1 附近最合适；降低维度到 64 会使 Accuracy 降至 0.7961，但 kNN P@5/P@10 反而略高（嵌入维度降低在一定程度上缓解了余弦距离的 hubness 现象）。</p>
<h3>6.4 下游任务二：余弦 kNN 相似用户检索</h3>
<p>以基准嵌入计算所有用户两两余弦相似度，P@5 / P@10 / P@20 分别为 {metrics.loc[metrics.tag=='p1_q1_d128','precision_at_5'].iloc[0]:.4f} / {metrics.loc[metrics.tag=='p1_q1_d128','precision_at_10'].iloc[0]:.4f} / {metrics.loc[metrics.tag=='p1_q1_d128','precision_at_20'].iloc[0]:.4f}（即返回的 Top-k 相似用户与查询用户属于同一 target 的平均比例）。以用户 0（target=8）为例，Top-10 余弦相似用户如下：</p>
{table(knn_show, float_format="{:.4f}")}
<p>可见用户 0 的最相似用户 747 恰好是其直接好友（余弦相似度 0.8706），其余 Top-10 相似用户全部为同 target（8）用户，说明 Node2Vec 嵌入能同时保留图结构邻近性与节点类别同质性。</p>
<h3>6.5 嵌入可视化（PCA 与 t-SNE）</h3>
{fig_html("fig_pca_target.png", "图 8  基准 Node2Vec 嵌入的 PCA 二维投影（按 target 着色）")}
{fig_html("fig_tsne_target.png", "图 9  基准 Node2Vec 嵌入的 t-SNE 二维投影（按 target 着色，同类节点明显聚拢）")}

{plugin_html}

<h2 id="s8">8. 总结与讨论</h2>
<ol>
<li><b>图数据库建模与导入：</b>在 TuGraph {tugraph_version} 上建立 <code>lastfm</code> 子图，以 <code>User</code> 为点、<code>FRIEND</code> 为双向边，成功导入 7,624 个节点与 55,612 条有向边，耗时约 4.9 秒；Cypher 统计查询验证数量与官方数据完全一致。</li>
<li><b>图查询：</b>完成了节点/边计数、类别聚合、度排序、两跳邻居、最短路径（algo.shortestPath）等查询，说明了 TuGraph OpenCypher 与路径算法的可用性。</li>
<li><b>PageRank：</b>调用 TuGraph 原生 <code>algo.pagerank(30)</code>，1.10 秒完成 7,624 节点计算。Top-10 用户与度排名高度相关（ρ=0.983，重合 8/10），但 4811 等节点体现了邻居质量的差异。</li>
<li><b>社区发现：</b>在导出图上实现异步 LPA（5 次随机种子）与 Louvain 对照。LPA 平均 Modularity={m['modularity']:.4f}，Louvain 为 {lv['modularity']:.4f}；二者相对 target 的 NMI≈0.61–0.62、ARI≈0.54–0.56，说明网络社区与用户所在国家存在中等一致性。</li>
<li><b>节点嵌入：</b>Node2Vec 128 维嵌入在节点分类上达到 Accuracy 0.8151、Macro-F1 0.7263，余弦 kNN P@10 为 0.7881；t-SNE 可视化显示同类节点形成清晰簇，kNN 检索结果同时满足“同类别 + 好友关系”。</li>
<li><b>存储过程（Python 插件）：</b>按课程示例把 BFS、PageRank、LPA、Node2Vec 改写为 TuGraph <code>Process(db, input)</code> 插件（<code>plugins/</code>），并尝试通过 REST 与 Bolt 注册；由于实例未开启 <code>enable_plugin=true</code>，插件在 <code>scripts/plugin_host.py</code> 只读事务兼容层中原样执行。BFS 与 NetworkX 逐节点一致（7,624 节点、最大 11 跳）；PageRank 与 NetworkX 秩相关≈1、与原生 <code>algo.pagerank</code> Top-10 重合 9/10；LPA 插件 Modularity 0.7681、NMI 0.6292；Node2Vec 插件（48 维、纯 Python）分类 Accuracy 0.8387、Macro-F1 0.7543，高于同协议 gensim 基准 0.8156 / 0.7093，但 friend hit@5 为 0.598 低于基准的 0.884。</li>
<li><b>不足与改进：</b>① TuGraph 该实例未内置 LPA/Louvain 与 Node2Vec，且 <code>enable_plugin=false</code> 导致自编 Python 存储过程无法真正注册进库，后续在 <code>lgraph.json</code> 开启 <code>enable_plugin</code> 并重启后，可直接用 <code>db.plugin.loadPlugin / callPlugin</code> 完成全流程原生化；② LPA 存在随机性与标签振荡（同步版本 30 轮未收敛，社区数 214），可尝试异步/半同步 LPA 或 Leiden 以获得更稳定划分；③ Node2Vec 插件游走偏短导致邻居结构保真度不足，可增大 walk_len / num_walks 或改用 numpy 向量化；④ 可进一步利用 7,842 维艺术家特征做特征融合，或对类别不平衡使用过采样/类别权重调优。</li>
</ol>
<p>综上，本实验在 TuGraph 平台上完成了“图数据建模与导入 → Cypher 查询 → PageRank → 社区发现 → Node2Vec 节点嵌入 → 分类/kNN/可视化评价”的完整图数据分析流程，应用了 3 类图算法（中心性、社区发现、节点嵌入），满足作业要求。</p>

<h2 id="s9">附录：复现步骤与核心代码</h2>
<h3>A. 复现命令</h3>
<pre><code># 目录结构
lastfm_tugraph/
├── data/raw/                 # SNAP 原始数据
├── tugraph_import/           # nodes.csv / edges.csv / undirected_edges.csv
├── plugins/                  # TuGraph Python 存储过程（按课程示例改写）
│   ├── lastfm_bfs.py         # BFS 遍历插件
│   ├── lastfm_pagerank.py    # PageRank 插件
│   ├── lastfm_lpa.py         # LPA 社区发现插件
│   └── lastfm_node2vec.py    # Node2Vec 嵌入插件
├── scripts/
│   ├── preprocess.py         # 数据检查与 TuGraph 导入文件生成
│   ├── import_to_tugraph.py  # 创建 lastfm 子图、Schema 并批量导入
│   ├── run_tugraph_queries.py# Cypher 查询 + 原生 PageRank + 最短路
│   ├── tugraph_bolt_extras.py# Bolt: Schema / 索引 / 参数化查询（ceshi_bolt 风格）
│   ├── plugin_host.py        # TuGraph 只读事务 API 的本地兼容层
│   ├── run_plugins.py        # 插件注册尝试 + 原样执行 + 交叉验证
│   ├── node2vec_embed.py     # 从 TuGraph 导出边 + 训练 Node2Vec
│   └── evaluate.py           # LPA/Louvain、分类、kNN、PCA/t-SNE、绘图
├── result/                   # 指标 CSV/JSON 与中间结果
└── figures/                  # 报告图

# 运行顺序
python3 scripts/preprocess.py
python3 scripts/import_to_tugraph.py
python3 scripts/run_tugraph_queries.py
python3 scripts/tugraph_bolt_extras.py
python3 scripts/node2vec_embed.py --tag p1_q1_d128
python3 scripts/node2vec_embed.py --tag p1_q05_d128 --q 0.5
python3 scripts/node2vec_embed.py --tag p1_q2_d128 --q 2.0
python3 scripts/node2vec_embed.py --tag p1_q1_d64 --dimensions 64
python3 scripts/evaluate.py
python3 scripts/run_plugins.py
python3 scripts/build_report.py</code></pre>
<h3>B. 核心代码片段（数据导入与查询）</h3>
<pre><code># TuGraph Bolt 连接与导入（scripts/import_to_tugraph.py 节选）
driver = GraphDatabase.driver("bolt://localhost:7687", auth=("admin", "***"))
with driver.session(database="lastfm") as s:
    s.run("CALL db.upsertVertex('User', $data)", data=vertex_batch)
    s.run("CALL db.upsertEdge('FRIEND', {{type:'User', key:'src_id'}}, "
          "{{type:'User', key:'dst_id'}}, $data)", data=edge_batch)

# 原生 PageRank（scripts/run_tugraph_queries.py 节选）
CALL algo.pagerank(30) YIELD node, pr RETURN node.id AS id, pr;

# 导出无向边供 Node2Vec（u.id &lt; v.id 去重为 27,806 条）
MATCH (u:User)-[:FRIEND]-&gt;(v:User) WHERE u.id &lt; v.id
RETURN u.id AS src_id, v.id AS dst_id;</code></pre>
<h3>C. 主要产出文件</h3>
<table class="data">
<tr><th>文件</th><th>内容</th></tr>
<tr><td>result/tugraph_pagerank.csv</td><td>7,624 个节点的 PageRank 分值</td></tr>
<tr><td>result/lpa_communities.csv / louvain_communities.csv</td><td>社区划分结果</td></tr>
<tr><td>result/node2vec_embeddings_*.csv</td><td>4 组配置的 128/64 维节点嵌入</td></tr>
<tr><td>result/node2vec_metrics.csv</td><td>分类与 kNN 检索指标对比</td></tr>
<tr><td>result/classification_report_p1_q1_d128.json</td><td>基准模型逐类别 P/R/F1</td></tr>
<tr><td>result/cypher_results.json</td><td>Cypher 查询、PageRank、最短路结果</td></tr>
</table>
<pre><code># plugins/lastfm_pagerank.py（节选，完整见 plugins/ 目录）
def Process(db, input):
    data = json.loads(input) if input else {{}}
    max_iter = int(data.get("max_iter", 30))
    damping = float(data.get("damping", 0.85))
    txn = db.CreateReadTxn()
    it = txn.GetVertexIterator()
    while it.IsValid():
        vid = it.GetId(); v = txn.GetVertexIterator(vid)
        ...
        it.Next()
    # push 迭代 + 悬挂节点均摊 + L1 &lt; 1e-6 收敛
    txn.Abort()
    return (True, json.dumps({{"iterations": iters_used, "results": result}}))

# 在服务器开启 enable_plugin=true 时注册并调用插件
CALL db.plugin.loadPlugin('PY', 'lastfm_pagerank', $p_code_b64, 'PY', 'PageRank', true, 'v1');
CALL db.plugin.callPlugin('PY', 'lastfm_pagerank', '{{"max_iter":30}}', 30.0, true)
YIELD success, result RETURN success, result;

# 本地兼容层中执行（scripts/run_plugins.py 节选）
mod = importlib.util.spec_from_file_location("lastfm_pagerank", "plugins/lastfm_pagerank.py")
ok, out = mod.Process(host, json.dumps({{"max_iter": 30, "damping": 0.85, "top_k": -1}}))</code></pre>
<h3>D. 主要产出文件（续）</h3>
<table class="data">
<tr><th>文件</th><th>内容</th></tr>
<tr><td>plugins/lastfm_*.py</td><td>4 个 TuGraph Python 存储过程（BFS / PageRank / LPA / Node2Vec）</td></tr>
<tr><td>result/plugin_registration.json</td><td>REST/Bolt 注册返回值（PluginDisabled）与结论</td></tr>
<tr><td>result/plugin_bfs_from0.json</td><td>BFS 逐层人数、访问顺序、与 NetworkX 校验</td></tr>
<tr><td>result/plugin_pagerank.csv / plugin_pagerank_compare.json</td><td>插件 PageRank 全量分值与对比指标</td></tr>
<tr><td>result/plugin_lpa_communities.csv / plugin_lpa_summary.json</td><td>插件 LPA 社区划分与对比指标</td></tr>
<tr><td>result/plugin_node2vec_embeddings.csv / plugin_node2vec_summary.json</td><td>插件 Node2Vec 48 维嵌入与分类 / friend hit@5 指标</td></tr>
<tr><td>result/bolt_extras.json</td><td>Schema、索引、参数化查询结果</td></tr>
</table>
<h3>E. 逐类别分类报告（基准配置 p=1, q=1, d=128）</h3>
{table(per_class_df, float_format="{:.3f}")}
<hr/>
<p class="small">报告生成时间：2026-12-23；数据来源：Stanford SNAP LastFM Asia Social Network（CC BY 4.0）；实验平台：TuGraph {tugraph_version}。</p>
</body></html>
"""

html_out = ROOT / "实验报告.html"
html_out.write_text(html, encoding="utf-8")
print("HTML report written:", html_out, "size=%.2f MB" % (html_out.stat().st_size / 1e6))

# ------------------------------------------------------------------
# Markdown version (for GitHub / CSDN)
# ------------------------------------------------------------------
plugin_md = f"""## 7. 存储过程（Python 插件）实现与验证

课程示例（`ceshi_bolt.py`、`ceshi_requests_post/get.py`、`ceshi_BFS.py`、`ceshi_pagerank.py`、`ceshi_lpa.py`、`ceshi_node2vec*.py`）展示了 TuGraph 的 Bolt 驱动与 Python 存储过程两种用法。本节按示例接口 `Process(db, input)` 重写 4 个插件（`plugins/`），并与前文结果交叉验证。

### 7.1 示例代码与适配

| 课程示例 | 本实验插件 / 脚本 | 适配与修正 |
|---|---|---|
| ceshi_BFS.py | plugins/lastfm_bfs.py | 输入 JSON（start_vid/max_depth），输出 BFS 顺序、最大深度与逐层人数 |
| ceshi_pagerank.py | plugins/lastfm_pagerank.py | 保留 push 迭代、悬挂节点均摊、L1 收敛；输出 JSON，top_k=-1 返回全量 |
| ceshi_lpa.py | plugins/lastfm_lpa.py | 示例取 `GetField("name")`，lastfm 无 name 字段 → 改用 `GetField("id")`；社区编号压缩 |
| ceshi_node2vec.py/_4/_5 | plugins/lastfm_node2vec.py | 采用 _5 的“全图随机起点 + p/q 偏置游走 + 纯 Python SGNS”，种子提前、邻接集合缓存 |
| ceshi_bolt.py | scripts/tugraph_bolt_extras.py | Schema / 索引 / 参数化查询（$id、$target） |
| ceshi_requests_post.py/_get.py | scripts/run_plugins.py | POST /login 取 JWT、GET/POST /db/lastfm/python_plugin |

### 7.2 注册尝试与 enable_plugin 限制

- REST：`POST /login` → `GET /db/lastfm/python_plugin` 返回 `[]`；`POST /db/lastfm/python_plugin` 返回 HTTP 400 `Illegal JSON content.`
- Bolt：`CALL db.plugin.loadPlugin('PY','lastfm_pagerank',$p_code_b64,'PY','...',true,'v1')` 返回 `PluginDisabled: No permission to load or delete plugin, please use correct config and restart server!`；`db.plugin.callPlugin` 返回 `Plugin [_fma_lastfm_pagerank] does not exist`
- `dbms.config.list()` 的 18 项运行期配置中没有 `enable_plugin`，`dbms.config.update({{enable_plugin:true}})` 报 `Option enable_plugin does not exist` → 必须在 `lgraph.json` 中设置 `"enable_plugin": true` 并重启服务

只能改用 `scripts/plugin_host.py`（只读事务 API 兼容层：`CreateReadTxn / GetVertexIterator / GetOutEdgeIterator / GetDst / GetField / Abort`）在 TuGraph 导出的 7,624 节点与 55,612 条双向边上**原样执行**插件代码（已校验 `id(u)=u.id`，0 条不一致）。服务端开启开关后无需改代码即可：

```cypher
CALL db.plugin.loadPlugin('PY', 'lastfm_pagerank', $p_code_b64, 'PY', 'PageRank', true, 'v1');
CALL db.plugin.callPlugin('PY', 'lastfm_pagerank', '{{"max_iter":30,"damping":0.85,"top_k":15}}', 30.0, true)
YIELD success, result RETURN success, result;
```

### 7.3 BFS 插件

从用户 0 出发访问 **{plugin_bfs['summary']['visited_count']:,}** 个节点（全图连通），最大跳数 **{plugin_bfs['summary']['max_depth']}**，逐层人数与 NetworkX 完全一致（layer_size_match = {plugin_bfs['summary']['layer_size_match']}），耗时 {plugin_bfs['summary']['elapsed_s'] * 1000:.0f} ms；{bfs_cum6:.1%} 的节点在 6 跳内可达，第 5–6 层集中了 5,782 人，第 11 层仅 2 人。前 20 个访问顺序：{', '.join(map(str, plugin_bfs['first_20_order']))}。

| 跳数 | 用户数 | 累计占比 |
|---:|---:|---:|
""" + "\n".join(f"| {int(r['跳数（距用户 0）'])} | {int(r['用户数'])} | {r['累计占比']} |" for _, r in bfs_layers_df.iterrows()) + f"""

![BFS 跳数分布](figures/fig_bfs_depth.png)

### 7.4 PageRank 插件 vs 原生 algo.pagerank

插件（30 轮、d=0.85、{plugin_pr['plugin_elapsed_s']}s）与 NetworkX 秩相关 {plugin_pr['spearman_plugin_vs_networkx']:.6f}（实现正确）；与 TuGraph 原生 `algo.pagerank(30)`：Spearman ρ = **{plugin_pr['spearman_plugin_vs_native']:.4f}**、Kendall τ = {plugin_pr['kendall_plugin_vs_native']:.4f}、Pearson r = {plugin_pr['pearson_plugin_vs_native']:.4f}、Top-10 重合 **{plugin_pr['top10_overlap']}/10**、Top-15 重合 {plugin_pr['top15_overlap']}/15。

- 插件 Top-5：{pr_top5}
- 原生 Top-5：{native_top5}
- 分值总和：插件 {plugin_pr['score_sums_native_plugin_nx'][1]:.6f}，原生 {plugin_pr['score_sums_native_plugin_nx'][0]:.4f}（原生未归一化到 1，量纲约 14.4 倍）

![PageRank 插件 vs 原生](figures/fig_pagerank_plugin_vs_native.png)

### 7.5 LPA 插件

同步更新 + seed=42 + max_iter=30：社区数 **{plugin_lpa['num_communities']}**，Modularity **{plugin_lpa['modularity']:.4f}**，NMI {plugin_lpa['nmi_vs_target']:.4f}，ARI {plugin_lpa['ari_vs_target']:.4f}，最大社区 {plugin_lpa['max_community_size']} 人；与 Python 异步 LPA 最优划分的一致性 NMI {plugin_lpa['nmi_vs_python_lpa']:.3f} / ARI {plugin_lpa['ari_vs_python_lpa']:.3f}；与 Louvain NMI {plugin_lpa['nmi_vs_louvain']:.3f} / ARI {plugin_lpa['ari_vs_louvain']:.3f}。同步 LPA 在 30 轮内存在 2-Cycle 振荡，因此社区数多于异步版（127–155）、模块度略低（异步均值 {m['modularity']:.4f}）。

![社区发现对比](figures/fig_plugin_community_compare.png)

### 7.6 Node2Vec 插件（纯 Python SGNS）

参数：p={n2v_pp['p']}、q={n2v_pp['q']}、walk_len={n2v_pp['walk_len']}、num_walks={n2v_pp['num_walks']}、max_starts={n2v_pp['max_starts']}、vector_size={n2v_pp['vector_size']}、epochs={n2v_pp['epochs']}、window={n2v_pp['window']}、neg_samples={n2v_pp['neg_samples']}，生成 {plugin_n2v['walks']:,} 条游走，覆盖 {plugin_n2v['vocab_size']:,}/7,624 个节点，耗时 **{plugin_n2v['elapsed_s']:.1f}s**。

| 指标（同一 70/30 分层划分 + StandardScaler + LR(C=10)） | Node2Vec 插件（48 维） | gensim 基准（128 维） |
|---|---:|---:|
| Accuracy | **{plugin_n2v['covered_accuracy']:.4f}** | {plugin_n2v['baseline_same_protocol_accuracy']:.4f} |
| Macro-F1 | **{plugin_n2v['covered_macro_f1']:.4f}** | {plugin_n2v['baseline_same_protocol_macro_f1']:.4f} |
| friend hit@5（200 个随机节点） | {plugin_n2v['friend_hit5_plugin']:.3f} | {plugin_n2v['friend_hit5_gensim_baseline']:.3f} |

示例（查询用户 → Top-5 余弦近邻）：
""" + "\n".join(f"- 用户 {e['query_user']}：Top-5 = {e['top5_cosine_similar']}，好友（前 8）= {e['actual_friends_sample']}" for e in plugin_n2v['examples']) + f"""

### 7.7 Bolt 补充操作

- Schema：`db.getVertexSchema('User')` → id(INT64, 唯一索引)、target(INT32, 索引)、feature_count、features_json；`db.edgeLabels()` → `["FRIEND"]`
- 索引：`db.addIndex('User','target',false)` 返回 `IndexExist`（已存在）；`db.listLabelIndexes('User','VERTEX')` 显示 id(unique) 与 target(non-unique)
- 参数化查询：`MATCH (n1:User {{id:$id}})-[r]-(n2:User {{target:$target}}) RETURN DISTINCT n1.id AS src, n2.id AS dst`（id=0, target=8）→ `[{{"src":0,"dst":747,"target":8}}]`，耗时 {bolt_extra['param_query_user0_target8']['elapsed_s']*1000:.0f} ms

### 7.8 小结

BFS 与 NetworkX 逐节点一致；PageRank 与 NetworkX 秩相关≈1、与原生 Top-10 重合 9/10；LPA 插件 Modularity 0.7681；Node2Vec 插件分类 Accuracy 0.8387 高于同协议 gensim 基准 0.8156，但 friend hit@5 仅 0.598（游走更短）。受 `enable_plugin=false` 限制插件未注册进远端库，已通过兼容层原样验证，开启开关后可直接 loadPlugin 运行。

"""

md = f"""# 专业综合实践 · 实验 2：图查询与图算法

**基于 TuGraph 的 LastFM Asia 社交网络分析：Cypher 查询、PageRank、社区发现与 Node2Vec 节点嵌入**

- 课程：专业综合实践（2026 年秋）
- 实验平台：TuGraph {tugraph_version}（http://localhost:7070）
- 数据规模：7,624 节点 / 27,806 无向边 / 18 类标签
- 完成日期：2026-12-23

## 1. 数据集选择与描述

本实验选用 **LastFM Asia Social Network** 数据集（Stanford SNAP 公开数据集），由 Last.fm 公共 API 于 2020 年 3 月采集，节点为亚洲地区 Last.fm 用户，边表示用户之间的**互相关注关系**（无向图），节点特征来自用户喜欢的艺术家集合，标签 `target` 由用户所在国家生成（18 类），采用 CC BY 4.0 许可（UCI，DOI: 10.24432/C5S904）。

| 文件 | 作用 | 字段 | 规模 |
|---|---|---|---|
| lastfm_asia_edges.csv | 用户互相关注关系 | node_1, node_2 | 27,806 条无向边 |
| lastfm_asia_target.csv | 节点及分类标签 | id, target（0–17） | 7,624 个节点 |
| lastfm_asia_features.json | 用户艺术家特征 | user_id → artist id 列表 | 7,624 用户，7,842 维 |

预处理检查：节点 7,624、边 27,806、自环 0、重复边 0、缺失标签 0、孤立点 0、边端点缺失 0；feature_count 0–944（均值 395.38）；每条无向边双向展开为 55,612 条有向边。

![target 分布](figures/fig_target_distribution.png)

![度分布](figures/fig_degree_distribution.png)

## 2. 实验环境与 TuGraph 图建模

- TuGraph {tugraph_version}（Web/HTTP 7070、Bolt 7687、RPC 9090），通过 Bolt 与 HTTP API 访问
- Python 3.13.12：pandas {versions['pandas']}、numpy {versions['numpy']}、networkx {versions['networkx']}、scikit-learn {versions['scikit-learn']}、gensim {versions['gensim']}、matplotlib {versions['matplotlib']}

图模型：

```cypher
(:User {{ id: INT64 主键, target: INT32, feature_count: INT32, features_json: STRING }})
(:User)-[:FRIEND]->(:User)   // 无向关系双向存储
```

创建子图与 Schema：

```cypher
CALL dbms.graph.createGraph('lastfm', 'LastFM Asia Social Network', 4096);
CALL db.createVertexLabelByJson($vertex_json);
CALL db.createEdgeLabelByJson($edge_json);
```

批量导入（节点 500/批、边 2,000/批，总耗时约 4.9s）：

```cypher
CALL db.upsertVertex('User', $data);
CALL db.upsertEdge('FRIEND', {{type:'User', key:'src_id'}}, {{type:'User', key:'dst_id'}}, $data);
```

校验：

```cypher
MATCH (u:User) RETURN count(u);                       // 7624
MATCH (:User)-[r:FRIEND]->(:User) RETURN count(r);    // 55612
CALL dbms.meta.countDetail();                         // User: 7624, FRIEND: 55612
```

## 3. OpenCypher 查询

```cypher
MATCH (u:User) RETURN u.target AS target, count(*) AS users ORDER BY users DESC;
MATCH (u:User)-[:FRIEND]->(v:User) RETURN u.id AS user_id, count(v) AS degree ORDER BY degree DESC LIMIT 10;
MATCH (u:User {{id: 0}})-[:FRIEND*1..2]->(v:User) RETURN DISTINCT v.id AS neighbor_id, v.target AS target LIMIT 20;

MATCH (x:User {{id: 0}}), (y:User {{id: 1}})
CALL algo.shortestPath(x, y) YIELD nodeCount, totalCost, path
RETURN nodeCount, totalCost, path;
```

- 用户总数 7,624，FRIEND 有向边 55,612，18 个类别
- 度 Top-10：7237(216)、3530(175)、4785(174)、524(172)、3450(159)、2510(140)、3597(124)、2854(119)、5127(119)、6101(119)
- 最短路 0→1：nodeCount=7，totalCost=6.0，路径 `0→747→3855→3655→6241→1222→1`
- 度查询 0.63s，两跳查询 0.03s

## 4. 图算法一：PageRank

原理：`PR(v) = (1-d)/N + d * Σ PR(u)/outdeg(u)`，d=0.85。

```cypher
CALL algo.pagerank(30) YIELD node, pr RETURN node.id AS id, pr;
```

TuGraph 原生算法耗时 **{cypher['pagerank_time_sec']}s**，Top-10 如下：

| 用户 ID | PageRank | 度 | PageRank 排名 | 度排名 | target |
|---:|---:|---:|---:|---:|---:|
""" + "\n".join(
    f"| {r['id']} | {r['pagerank']:.6f} | {r['degree']} | {r['rank_pagerank']} | {r['rank_degree']} | {r['target']} |"
    for r in pr_sum["top10"]
) + f"""

PageRank 与度的 Spearman ρ = **{pr_sum['spearman_pagerank_vs_degree']:.3f}**，对数 Pearson = **{pr_sum['pearson_log_pagerank_vs_degree']:.3f}**，Top-10 重合 **{pr_sum['top10_overlap']}/10**。4811（度 113，度排名 11）PageRank 排第 5，7237（度 216）PageRank 排第 2，说明 PageRank 还考虑了邻居重要性。

![PageRank Top20](figures/fig_pagerank_top20.png)

![PageRank vs degree](figures/fig_pagerank_vs_degree.png)

## 5. 图算法二：社区发现（LPA / Louvain）

当前 TuGraph {tugraph_version} 实例只注册了 `algo.pagerank`、`algo.shortestPath`、`algo.allShortestPaths`、`algo.jaccard`，无 LPA/Louvain 插件。因此从 TuGraph 导出 27,806 条无向边，在 Python 中实现标准异步 LPA（5 个随机种子、最大 100 轮）并用 NetworkX Louvain 作对照。

| 方法 | 社区数 | Modularity | NMI | ARI | 最大社区规模 |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(f"| {r['方法']} | {r['社区数']} | {r['Modularity']} | {r['NMI']} | {r['ARI']} | {r['最大社区规模']} |"
                for _, r in comm_df.iterrows()) + f"""

LPA 平均 Modularity={m['modularity']:.4f}，Louvain={lv['modularity']:.4f}；相对 target 的 NMI≈0.62、ARI≈0.54–0.56，社区结构与国家标签存在中等一致性但并非一一对应。

![Top200 社区子图](figures/fig_top200_community_graph.png)

![t-SNE LPA 社区](figures/fig_tsne_lpa_community.png)

## 6. 图算法三：Node2Vec 节点嵌入

架构：**TuGraph 存储 → Cypher 导出无向边 → Python Node2Vec 二阶随机游走 + Skip-gram → 分类 / kNN / 可视化**。

基准参数：dim=128、walk_length=40、num_walks=10、p=1、q=1、window=10、epochs=10、sg=1、seed=42、workers=4。训练耗时约 67.8s。

### 6.1 节点分类（Logistic Regression，80/20 分层划分）

| 配置 | 维度 | Accuracy | Macro-F1 | Weighted-F1 | P@5 | P@10 | P@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(
    f"| {fmt_map.get(r['tag'], r['tag'])} | {int(r['n_features'])} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['weighted_f1']:.4f} | {r['precision_at_5']:.4f} | {r['precision_at_10']:.4f} | {r['precision_at_20']:.4f} |"
    for _, r in metrics.iterrows()
) + f"""

基准配置 Accuracy **0.8151**、Macro-F1 **0.7263**、P@10 **0.7881**。

![参数敏感性](figures/fig_param_sensitivity.png)

### 6.2 余弦 kNN 相似用户示例（用户 0，target=8）

| 相似用户 | 余弦相似度 | 对方 target | 是否直接好友 |
|---:|---:|---:|:---:|
""" + "\n".join(
    f"| {int(r.neighbor_id)} | {r.cosine_similarity:.4f} | {int(r.neighbor_target)} | {'是' if r.is_direct_friend else '否'} |"
    for r in knn.itertuples()
) + """

### 6.3 可视化

![PCA](figures/fig_pca_target.png)

![t-SNE target](figures/fig_tsne_target.png)

""" + plugin_md + f"""
## 8. 总结

1. 在 TuGraph 上建立 `lastfm` 子图，成功导入 7,624 节点与 55,612 条有向边（约 4.9s）。
2. 完成计数、聚合、度排序、两跳邻居、最短路径等 Cypher 查询。
3. 原生 PageRank 1.10s 完成，Top-10 与度排名高度相关但有差异。
4. 实现并评价 LPA 与 Louvain：Modularity 0.78–0.815，NMI≈0.62。
5. Node2Vec 嵌入分类 Accuracy 0.8151、Macro-F1 0.7263、kNN P@10 0.7881；t-SNE 显示同类聚集。
6. 按课程示例改写 4 个 TuGraph Python 存储过程（BFS/PageRank/LPA/Node2Vec）并交叉验证：BFS 与 NetworkX 一致，PageRank 与原生 Top-10 重合 9/10，LPA 插件 Modularity 0.7681，Node2Vec 插件分类 Accuracy 0.8387；因远端实例未开启 `enable_plugin=true`，插件通过只读事务兼容层原样执行，开启后可直接 `loadPlugin`/`callPlugin`。
7. 不足：LPA/Louvain/Node2Vec 未在 TuGraph 本实例中原生注册，LPA 存在随机性，Node2Vec 插件游走较短导致邻居保真度不足；可融合 7,842 维艺术家特征进一步改进分类。

## 附录：复现命令

```bash
python3 scripts/preprocess.py
python3 scripts/import_to_tugraph.py
python3 scripts/run_tugraph_queries.py
python3 scripts/tugraph_bolt_extras.py
python3 scripts/node2vec_embed.py --tag p1_q1_d128
python3 scripts/node2vec_embed.py --tag p1_q05_d128 --q 0.5
python3 scripts/node2vec_embed.py --tag p1_q2_d128 --q 2.0
python3 scripts/node2vec_embed.py --tag p1_q1_d64 --dimensions 64
python3 scripts/evaluate.py
python3 scripts/run_plugins.py
python3 scripts/build_report.py
```
"""

md_out = ROOT / "实验报告.md"
md_out.write_text(md, encoding="utf-8")
print("Markdown report written:", md_out, "size=%.2f KB" % (md_out.stat().st_size / 1e3))
