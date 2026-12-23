# 专业综合实践 · 实验 2：图查询与图算法

**基于 TuGraph 的 LastFM Asia 社交网络分析：Cypher 查询、PageRank、社区发现与 Node2Vec 节点嵌入**

- 课程：专业综合实践（2026 年秋）
- 实验平台：TuGraph 4.5.2（远程实例，Bolt 7687 / HTTP 7070；连接参数通过环境变量配置）
- 数据规模：7,624 节点 / 27,806 无向边 / 18 类标签
- 完成日期：2026-12-23

> 本文是课程「专业综合实践」实验二的完整实验记录：在 **TuGraph 4.5.2** 上对 **LastFM Asia Social Network**（7,624 个用户节点、27,806 条好友关系、18 类国家标签）完成图建模与导入、OpenCypher 查询、PageRank、LPA / Louvain 社区发现、Node2Vec 节点嵌入，并参照课程示例实现 BFS、PageRank、LPA、Node2Vec 四个 TuGraph Python 存储过程做交叉验证。

## 0. 仓库说明

### 目录结构

```text
.
├── README.md                 # 实验报告全文（本文件）
├── report.html               # 同内容的自包含 HTML 版报告（可打印为 PDF）
├── requirements.txt          # Python 依赖
├── scripts/                  # 实验主流程脚本
│   ├── preprocess.py         # 读取 SNAP 原始数据 → 生成 nodes.csv / edges.csv
│   ├── import_to_tugraph.py  # 创建 lastfm 子图、Schema，通过 Bolt 批量导入
│   ├── run_tugraph_queries.py# Cypher 查询 + 原生 algo.pagerank / shortestPath
│   ├── tugraph_bolt_extras.py# Schema 校验、二级索引、参数化查询
│   ├── node2vec_embed.py     # 从 TuGraph 导出边并训练 Node2Vec
│   ├── evaluate.py           # LPA / Louvain、节点分类、kNN、PCA / t-SNE 与绘图
│   ├── plugin_host.py        # TuGraph 插件只读事务 API 的本地兼容层
│   ├── run_plugins.py        # 运行 4 个 Python 存储过程并与原生结果交叉验证
│   └── build_report.py       # 汇总结果为 HTML / Markdown 报告
├── plugins/                  # 参照课程示例编写的 TuGraph Python 存储过程
│   ├── lastfm_bfs.py         # 广度优先搜索（对应示例 ceshi_BFS.py）
│   ├── lastfm_pagerank.py    # PageRank（对应示例 ceshi_pagerank.py）
│   ├── lastfm_lpa.py         # 标签传播社区发现（对应示例 ceshi_lpa.py）
│   └── lastfm_node2vec.py    # Node2Vec + SGNS 节点嵌入（对应示例 ceshi_node2vec*.py）
├── figures/                  # 12 张实验结果图
├── result/                   # 主要结果 CSV / JSON（大体积嵌入向量未入库）
└── data/                     # 原始数据说明（SNAP 数据需自行下载）
```

### 快速开始

```bash
pip install -r requirements.txt

# 1) 下载数据（SNAP: LastFM Asia Social Network）放到 data/raw/ 下
#    https://snap.stanford.edu/data/lastfm-asia.html
#    lastfm_asia_edges.csv / lastfm_asia_target.csv / lastfm_asia_features.json

# 2) 配置 TuGraph 连接（Bolt 端口 7687，注意你的服务端实际地址）
export TUGRAPH_URI="bolt://<your-host>:7687"
export TUGRAPH_HOST_URL="http://<your-host>:7070"
export TUGRAPH_USER="admin"
export TUGRAPH_PASSWORD="<your-password>"

# 3) 按顺序复现
python3 scripts/preprocess.py
python3 scripts/import_to_tugraph.py
python3 scripts/run_tugraph_queries.py
python3 scripts/tugraph_bolt_extras.py
python3 scripts/node2vec_embed.py --tag p1_q1_d128
python3 scripts/evaluate.py
python3 scripts/run_plugins.py
python3 scripts/build_report.py
```

> 原始数据与导入用的中间 CSV（`tugraph_import/`）体积较大，未提交到仓库，按上面第 1、3 步生成即可。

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

- TuGraph 4.5.2（Web/HTTP 7070、Bolt 7687、RPC 9090），通过 Bolt 与 HTTP API 访问
- Python 3.13.12：pandas 3.1.2、numpy 2.5.5、networkx 3.7、scikit-learn 1.10.0、gensim 4.4.0、matplotlib 3.11.2

图模型：

```cypher
(:User { id: INT64 主键, target: INT32, feature_count: INT32, features_json: STRING })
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
CALL db.upsertEdge('FRIEND', {type:'User', key:'src_id'}, {type:'User', key:'dst_id'}, $data);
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
MATCH (u:User {id: 0})-[:FRIEND*1..2]->(v:User) RETURN DISTINCT v.id AS neighbor_id, v.target AS target LIMIT 20;

MATCH (x:User {id: 0}), (y:User {id: 1})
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

TuGraph 原生算法耗时 **1.095s**，Top-10 如下：

| 用户 ID | PageRank | 度 | PageRank 排名 | 度排名 | target |
|---:|---:|---:|---:|---:|---:|
| 3530 | 0.051523 | 175 | 1 | 2 | 17 |
| 7237 | 0.050242 | 216 | 2 | 1 | 0 |
| 3450 | 0.046520 | 159 | 3 | 5 | 17 |
| 4785 | 0.043910 | 174 | 4 | 3 | 6 |
| 4811 | 0.036278 | 113 | 5 | 11 | 17 |
| 524 | 0.036085 | 172 | 6 | 4 | 15 |
| 2510 | 0.035471 | 140 | 7 | 6 | 14 |
| 5127 | 0.034715 | 119 | 8 | 8 | 17 |
| 2854 | 0.032836 | 119 | 9 | 8 | 0 |
| 5274 | 0.030118 | 102 | 10 | 15 | 17 |

PageRank 与度的 Spearman ρ = **0.983**，对数 Pearson = **0.805**，Top-10 重合 **8/10**。4811（度 113，度排名 11）PageRank 排第 5，7237（度 216）PageRank 排第 2，说明 PageRank 还考虑了邻居重要性。

![PageRank Top20](figures/fig_pagerank_top20.png)

![PageRank vs degree](figures/fig_pagerank_vs_degree.png)

## 5. 图算法二：社区发现（LPA / Louvain）

当前 TuGraph 4.5.2 实例只注册了 `algo.pagerank`、`algo.shortestPath`、`algo.allShortestPaths`、`algo.jaccard`，无 LPA/Louvain 插件。因此从 TuGraph 导出 27,806 条无向边，在 Python 中实现标准异步 LPA（5 个随机种子、最大 100 轮）并用 NetworkX Louvain 作对照。

| 方法 | 社区数 | Modularity | NMI | ARI | 最大社区规模 |
|---|---:|---:|---:|---:|---:|
| LPA (seed=42) | 155 | 0.7734 | 0.6124 | 0.5199 | 1419 |
| LPA (seed=43) | 133 | 0.7964 | 0.6162 | 0.5267 | 1100 |
| LPA (seed=44) | 127 | 0.7889 | 0.6367 | 0.5857 | 1459 |
| LPA (seed=45) | 127 | 0.7896 | 0.6331 | 0.597 | 1586 |
| LPA (seed=46) | 153 | 0.7706 | 0.6171 | 0.5473 | 1607 |
| LPA 均值 ± 标准差 | 139.0 ± 12.5 | 0.7838 ± 0.0100 | 0.6231 ± 0.0098 | 0.5553 ± 0.0310 | 1434 ± 182 |
| Louvain (seed=42) | 28 | 0.8152 | 0.614 | 0.5433 | 1089 |

LPA 平均 Modularity=0.7838，Louvain=0.8152；相对 target 的 NMI≈0.62、ARI≈0.54–0.56，社区结构与国家标签存在中等一致性但并非一一对应。

![Top200 社区子图](figures/fig_top200_community_graph.png)

![t-SNE LPA 社区](figures/fig_tsne_lpa_community.png)

## 6. 图算法三：Node2Vec 节点嵌入

架构：**TuGraph 存储 → Cypher 导出无向边 → Python Node2Vec 二阶随机游走 + Skip-gram → 分类 / kNN / 可视化**。

基准参数：dim=128、walk_length=40、num_walks=10、p=1、q=1、window=10、epochs=10、sg=1、seed=42、workers=4。训练耗时约 67.8s。

### 6.1 节点分类（Logistic Regression，80/20 分层划分）

| 配置 | 维度 | Accuracy | Macro-F1 | Weighted-F1 | P@5 | P@10 | P@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| p=1, q=0.5, d=128 | 128 | 0.8138 | 0.7144 | 0.8205 | 0.7997 | 0.7882 | 0.7778 |
| p=1, q=1, d=128 | 128 | 0.8151 | 0.7263 | 0.8210 | 0.8020 | 0.7881 | 0.7783 |
| p=1, q=1, d=64 | 64 | 0.7961 | 0.6940 | 0.8097 | 0.8070 | 0.7959 | 0.7868 |
| p=1, q=2, d=128 | 128 | 0.8085 | 0.7078 | 0.8146 | 0.8002 | 0.7863 | 0.7750 |

基准配置 Accuracy **0.8151**、Macro-F1 **0.7263**、P@10 **0.7881**。

![参数敏感性](figures/fig_param_sensitivity.png)

### 6.2 余弦 kNN 相似用户示例（用户 0，target=8）

| 相似用户 | 余弦相似度 | 对方 target | 是否直接好友 |
|---:|---:|---:|:---:|
| 747 | 0.8706 | 8 | 是 |
| 3683 | 0.8014 | 8 | 否 |
| 4568 | 0.7778 | 8 | 否 |
| 4704 | 0.7473 | 8 | 否 |
| 6363 | 0.7334 | 8 | 否 |
| 636 | 0.7266 | 8 | 否 |
| 1040 | 0.7250 | 8 | 否 |
| 3822 | 0.7219 | 8 | 否 |
| 3855 | 0.7132 | 8 | 否 |
| 5892 | 0.7127 | 8 | 否 |

### 6.3 可视化

![PCA](figures/fig_pca_target.png)

![t-SNE target](figures/fig_tsne_target.png)

## 7. 存储过程（Python 插件）实现与验证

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
- `dbms.config.list()` 的 18 项运行期配置中没有 `enable_plugin`，`dbms.config.update({enable_plugin:true})` 报 `Option enable_plugin does not exist` → 必须在 `lgraph.json` 中设置 `"enable_plugin": true` 并重启服务

只能改用 `scripts/plugin_host.py`（只读事务 API 兼容层：`CreateReadTxn / GetVertexIterator / GetOutEdgeIterator / GetDst / GetField / Abort`）在 TuGraph 导出的 7,624 节点与 55,612 条双向边上**原样执行**插件代码（已校验 `id(u)=u.id`，0 条不一致）。服务端开启开关后无需改代码即可：

```cypher
CALL db.plugin.loadPlugin('PY', 'lastfm_pagerank', $p_code_b64, 'PY', 'PageRank', true, 'v1');
CALL db.plugin.callPlugin('PY', 'lastfm_pagerank', '{"max_iter":30,"damping":0.85,"top_k":15}', 30.0, true)
YIELD success, result RETURN success, result;
```

### 7.3 BFS 插件

从用户 0 出发访问 **7,624** 个节点（全图连通），最大跳数 **11**，逐层人数与 NetworkX 完全一致（layer_size_match = True），耗时 21 ms；84.1% 的节点在 6 跳内可达，第 5–6 层集中了 5,782 人，第 11 层仅 2 人。前 20 个访问顺序：0, 747, 2020, 3683, 3855, 4704, 5610, 5892, 6363, 1040, 1462, 1598, 2299, 2659, 2832, 3031, 3822, 4024, 4126, 4146。

| 跳数 | 用户数 | 累计占比 |
|---:|---:|---:|
| 0 | 1 | 0.0% |
| 1 | 1 | 0.0% |
| 2 | 7 | 0.1% |
| 3 | 125 | 1.8% |
| 4 | 498 | 8.3% |
| 5 | 2689 | 43.6% |
| 6 | 3093 | 84.1% |
| 7 | 1021 | 97.5% |
| 8 | 156 | 99.6% |
| 9 | 27 | 99.9% |
| 10 | 4 | 100.0% |
| 11 | 2 | 100.0% |

![BFS 跳数分布](figures/fig_bfs_depth.png)

### 7.4 PageRank 插件 vs 原生 algo.pagerank

插件（30 轮、d=0.85、0.44s）与 NetworkX 秩相关 1.000000（实现正确）；与 TuGraph 原生 `algo.pagerank(30)`：Spearman ρ = **0.9686**、Kendall τ = 0.8496、Pearson r = 0.9776、Top-10 重合 **9/10**、Top-15 重合 14/15。

- 插件 Top-5：4811（0.00327）、4785（0.00324）、3530（0.00273）、7237（0.00261）、3450（0.00245）
- 原生 Top-5：3530（0.05152）、7237（0.05024）、3450（0.04652）、4785（0.04391）、4811（0.03628）
- 分值总和：插件 1.000000，原生 14.3767（原生未归一化到 1，量纲约 14.4 倍）

![PageRank 插件 vs 原生](figures/fig_pagerank_plugin_vs_native.png)

### 7.5 LPA 插件

同步更新 + seed=42 + max_iter=30：社区数 **214**，Modularity **0.7681**，NMI 0.6292，ARI 0.5707，最大社区 1119 人；与 Python 异步 LPA 最优划分的一致性 NMI 0.831 / ARI 0.764；与 Louvain NMI 0.755 / ARI 0.688。同步 LPA 在 30 轮内存在 2-Cycle 振荡，因此社区数多于异步版（127–155）、模块度略低（异步均值 0.7838）。

![社区发现对比](figures/fig_plugin_community_compare.png)

### 7.6 Node2Vec 插件（纯 Python SGNS）

参数：p=1.0、q=1.0、walk_len=12、num_walks=5、max_starts=7624、vector_size=48、epochs=3、window=3、neg_samples=4，生成 38,120 条游走，覆盖 7,624/7,624 个节点，耗时 **135.5s**。

| 指标（同一 70/30 分层划分 + StandardScaler + LR(C=10)） | Node2Vec 插件（48 维） | gensim 基准（128 维） |
|---|---:|---:|
| Accuracy | **0.8387** | 0.8156 |
| Macro-F1 | **0.7543** | 0.7093 |
| friend hit@5（200 个随机节点） | 0.598 | 0.884 |

示例（查询用户 → Top-5 余弦近邻）：
- 用户 2772：Top-5 = [7568, 2404, 6952, 370, 1940]，好友（前 8）= [291, 370, 1940, 2162, 2404, 6952, 7143, 7568]
- 用户 3813：Top-5 = [5432, 6107, 1860, 2000, 2177]，好友（前 8）= [1150, 1189, 1349, 1860, 1956, 2000, 2170, 2340]
- 用户 3430：Top-5 = [1960, 5815, 7194, 1305, 2550]，好友（前 8）= [95, 429, 1008, 1305, 1326, 1721, 1960, 2036]

### 7.7 Bolt 补充操作

- Schema：`db.getVertexSchema('User')` → id(INT64, 唯一索引)、target(INT32, 索引)、feature_count、features_json；`db.edgeLabels()` → `["FRIEND"]`
- 索引：`db.addIndex('User','target',false)` 返回 `IndexExist`（已存在）；`db.listLabelIndexes('User','VERTEX')` 显示 id(unique) 与 target(non-unique)
- 参数化查询：`MATCH (n1:User {id:$id})-[r]-(n2:User {target:$target}) RETURN DISTINCT n1.id AS src, n2.id AS dst`（id=0, target=8）→ `[{"src":0,"dst":747,"target":8}]`，耗时 33 ms

### 7.8 小结

BFS 与 NetworkX 逐节点一致；PageRank 与 NetworkX 秩相关≈1、与原生 Top-10 重合 9/10；LPA 插件 Modularity 0.7681；Node2Vec 插件分类 Accuracy 0.8387 高于同协议 gensim 基准 0.8156，但 friend hit@5 仅 0.598（游走更短）。受 `enable_plugin=false` 限制插件未注册进远端库，已通过兼容层原样验证，开启开关后可直接 loadPlugin 运行。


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
