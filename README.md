# 基于 TuGraph 的 LastFM Asia 社交网络分析

**专业综合实践 · 实验二　图查询与图算法**

## 摘要

本实验研究三个问题：从低度用户出发能否遍历全图，中心性排序能否跨实现复现，社交关系能否用于识别用户所属的国家类别。以 LastFM Asia 的 7,624 名用户及 27,806 条互相关注关系构建属性图。对 TuGraph 导出边表与原始数据逐边核验后，采用广度优先搜索、PageRank、社区发现和 Node2Vec 分析网络结构。结果表明，用户 0 至全图的最大距离为 11 跳。第 30 轮原生与参考 PageRank 前十名重合 9 人。用叶节点初值复算六个轮次，最大逐节点误差小于 5×10⁻¹⁶。仅利用网络拓扑训练的 64 维基准嵌入在三次分层划分中的平均准确率为 **86.19%**，宏平均 F1 为 **0.7752**。该结果反映已知网络内的标签可预测性。

**关键词**　属性图　TuGraph　社区发现　节点嵌入　多分类

## 1　数据来源与研究设计

LastFM Asia 由研究者于 2020 年 3 月通过 Last.fm 公开接口采集，收录亚洲地区用户。国家字段编码为 18 类，用于多分类评价。互相关注构成无向边，适合研究社交联系与标签的关联 [1]。关系表含 27,806 条数据记录，超过公开数据集一万行的课程要求。

**表 1　数据文件及字段**  
*Table 1  Files and attributes*

| 文件 | 字段与含义 | 用途 |
|---|---|---|
| lastfm_asia_target.csv | id、target（0–17） | 顶点主键与监督标签 |
| lastfm_asia_edges.csv | node_1、node_2 | 无向关系端点 |
| lastfm_asia_features.json | 用户编号 → 艺术家编号列表 | 保留属性，未输入嵌入模型 |

![国家标签频数与节点度分布](figures/sample.png)

**图 1　国家标签频数与节点度分布**  
*Fig. 1  Country labels and degree distribution*

右图双轴取对数。多数节点只有少量连接，少数节点拥有上百个邻居。仅凭图形无法判定度分布服从幂律。

---
### 1.1　研究问题与技术路线

**问题一　网络可达性。** 已知用户 0 仅有一位好友，从该用户出发能否遍历全部用户？以最短距离分布和独立实现的一致性检验回答。

**问题二　中心性排序。** 对同一张图，TuGraph 原生 PageRank 与均匀初值的标准实现是否一致？比较总质量、归一化距离和前十名，并改变迭代轮数检验初始化假设。

**问题三　结构与标签。** 在不输入国家标签和艺术家特征的条件下，社区划分和节点向量能保留多少类别信息？分别考察外部一致性、分类和近邻重构。

![从原始数据到分析结果回读的技术路线](figures/route.png)

**图 2　从原始数据到分析结果回读的技术路线**  
*Fig. 2  Workflow from raw data to database read-back*

绿色环节在 TuGraph 上执行，蓝色环节在本地准备数据或计算模型。每次在线分析先验证原图与清洗结果一致。模型输出按用户主键对应到独立子图，避免新增相似边改变原图上的中心性。

**表 2　计算环境与版本依据**  
*Table 2  Execution environment and version provenance*

| 环节 | 软件和版本 | 核验依据 |
|---|---|---|
| 客户端 | macOS 13.7 arm64，PyCharm CE 2023.2.8 | 本机系统与应用信息 |
| 运行环境 | Python 3.12.0b3，Neo4j 驱动 5.28.8 | PyCharm 测试运行器与依赖目录 |
| 数据与图计算 | NumPy 2.1.3，pandas 2.2.3，NetworkX 3.6.1 | 项目安装记录 |
| 训练和评估 | Gensim 4.4.0，scikit-learn 1.6.1 | 项目安装记录 |
| 服务端 | TuGraph 4.5.2，Bolt 7687 | 版本取原实验记录，连接经实测 |

---
## 2　TuGraph 建模与查询

### 2.1　数据导入与验证

原实验使用 TuGraph 4.5.2，通过 Bolt 连接 lastfm 子图。顶点 User 以 INT64 型 id 为主键，保存 target、feature_count 和 features_json。每对互相关注用户写入两条方向相反的 FRIEND 边。按 500 个顶点、2,000 条有向边分批写入，先导入顶点，确保关系端点已存在。

```cypher
CALL db.upsertVertex('User', $data);
CALL db.upsertEdge('FRIEND', {type:'User', key:'src_id'},
                   {type:'User', key:'dst_id'}, $data);
MATCH (u:User) RETURN count(u);
MATCH (:User)-[r:FRIEND]->(:User) RETURN count(r);
```

**表 3　数据导入核验**  
*Table 3  Import checks*

| 核验项 | 结果 | 证据 |
|---|---:|---|
| User 顶点 | 7,624 | 原生计数查询 |
| FRIEND 有向边 | 55,612 | 原生计数查询 |
| 无向边 | 27,806 | 导出边集与原始边集相等 |
| 自环、重复无向边、缺失标签 | 均为 0 | 原始表及简单图检查 |

### 2.2　从属性图提取分析网络

```cypher
MATCH (u:User)-[:FRIEND]->(v:User)
RETURN u.id AS id, count(v) AS degree ORDER BY degree DESC LIMIT 10;

MATCH (u:User)-[:FRIEND]->(v:User) WHERE u.id < v.id
RETURN u.id AS src_id, v.id AS dst_id;
```

按出边计数时，每位好友恰好贡献一次。用户 7237 的度为 216，位居首位。导出时只保留起点编号较小的边，避免双向存储使无向边计数翻倍。设节点数为 n、无向边数为 m，则平均度 2m/n 为 7.294，密度 2m/[n(n−1)] 为 0.000957，平均局部聚类系数为 0.2194。全图连边稀疏，但部分用户的好友彼此相连。

### 2.3　属性图结构

![用户 0 与 747 在两个子图中的关系](figures/schema.png)

**图 3　用户 0 与 747 在两个子图中的关系**  
*Fig. 3  User 0 and user 747 in the two property graphs*

左图为互相关注的双向存储，右图仅示出从 0 出发的一条近邻边。两图通过 id 对应。右图中的 2 表示近邻名次，0.9890 为余弦相似度。

---
## 3　可达性与节点重要性

### 3.1　广度优先搜索与最短路径

从用户 0 出发，将源点距离置零。按先进先出顺序取出顶点 u，将未访问邻居 v 的距离置为 d(u)+1 并入队。无权图中顶点按距离递增顺序首次被访问，时间复杂度为 O(n+m)。下面的 TuGraph 查询用于检查一个具体点对。

```cypher
MATCH (x:User {id:0}), (y:User {id:1})
CALL algo.shortestPath(x,y) YIELD nodeCount,totalCost,path
RETURN nodeCount,totalCost,path;
```

原生查询返回 0 → 747 → 3855 → 3655 → 6241 → 1222 → 1，共 7 个顶点，代价为 6。用户 0 只有一位好友，但经 6 跳已可到达含自身在内的 6,414 个节点，约占 84.1%。最远的两人距离为 11，该值为源点离心率，不能据此直接确定全图直径。

```python
while queue:
    u = queue.popleft()
    for v in adj[u]:
        if v not in d:
            d[v] = d[u] + 1
            queue.append(v)
assert d == dict(nx.single_source_shortest_path_length(g, 0))
```

逐节点比较距离字典，7,624 个节点全部一致，最大绝对误差为 0。该验证针对本次队列实现，原插件仅保存分层统计。

![源点距离分布与参考 PageRank 的迭代变化](figures/bfs.png)

**图 4　源点距离分布与参考 PageRank 的迭代变化**  
*Fig. 4  BFS layers and PageRank convergence*

左图第 5、6 层共 5,782 人。右图纵轴为相邻迭代向量的 L1 距离，采用对数刻度。

---
### 3.2　PageRank 原理

随机浏览者以概率 0.85 沿出边均匀移动，以概率 0.15 随机跳转至任意节点 [2]。本图无孤立点。以均匀分布初始化，参考实现按下式同步更新，单轮计算量为 O(n+m)。

![公式 1](figures/eq1.png)

式（1）中，N(v) 为邻居集合，kᵤ 为节点 u 的度。参考实现取 r₀(v)=1/n。每个节点只分配自身得分的 d 倍，剩余质量通过全图均匀跳转补足。

![PageRank 单轮分配示例](figures/push.png)

**图 5　PageRank 单轮分配示例**  
*Fig. 5  PageRank contribution along one outgoing edge*

例中节点 u 得分为 0.12，三个邻居各获得 0.034。每个邻居还会接收来自其他节点的贡献和均匀跳转项。图中数值仅用于解释更新规则。

### 3.3　原生调用与稀疏矩阵实现

```cypher
CALL algo.pagerank(30) YIELD node, pr
RETURN node.id AS id, pr;
```

参考实现将邻接矩阵 A 的行列按用户编号排列，以度向量 D 对得分逐项相除，通过稀疏矩阵乘法更新。第 30 轮保存结果用于对照，并继续迭代至第 100 轮检查稳定性。

```python
p = np.ones(len(g)) / len(g)
for i in range(100):
    z = .15 / len(g) + .85 * (A @ (p / D))
    delta.append(abs(z - p).sum())
    p = z
    if i == 29:
        p30 = p.copy()
```

---
## 4　原生 PageRank 的交叉验证

![原生前十名及逐节点得分对照](figures/pr.png)

**图 6　原生前十名及逐节点得分对照**  
*Fig. 6  Top ten native scores and paired comparison*

左图分值除以全图总和后乘以 1,000。右图虚线为两种实现完全一致时的参考线。

**表 4　第 30 轮原生与参考结果**  
*Table 4  Native and reference scores at iteration 30*

| 比较项目 | TuGraph 存档 | 本地参考实现 |
|---|---|---|
| 30 轮得分总和 | 14.376722 | 1.000000 |
| 前五名（按得分降序） | 3530、7237、3450、4785、4811 | 4811、4785、3530、7237、3450 |
| 最高分节点的度 | 175 | 113 |

两组得分的 Spearman 秩相关系数为 0.9686，前十名重合 9 人。以原生得分除以其总和后，两向量的 L1 距离仍为 0.2324。统一尺度不会改变排序，故单一比例因子无法解释差异。

参考实现第 30 轮相邻变化为 2.39×10⁻⁵，第 100 轮与 NetworkX 独立求解结果的 L1 距离约为 3.01×10⁻⁹。后者支持本地实现的数值一致性。

### 4.1　总质量为何偏离 1

对式（1）按顶点求和，每个非孤立点的得分恰好按出度均分一次。记总质量为 Sₜ。对任意非负初值，由一阶递推可得

![公式 2](figures/eq2.png)

因此，归一化初值在各轮保持总质量 1。若首轮原生得分总和为 1,491.05，在同一递推模型下，反推初始总质量为 (1491.05−0.15)/0.85=1754。这个数恰好等于本图度为 1 的节点数。

---
### 4.2　初始化假设的逐节点检验

仅凭总和无法确定质量分布。为检验质量集中在叶节点上的假设，令每个度为 1 的节点初值为 1，其余节点为 0。代入式（2）得到

![公式 3](figures/eq3.png)

该假设还预测首轮节点得分等于 0.15/n 加上 0.85 倍的叶邻居数。通过 Bolt 分别调用六次原生过程，按用户编号对齐每次返回的 7,624 个分值，使用未经归一化的结果检验式（3）。

**表 5　不同轮次下的 PageRank 复算误差**  
*Table 5  PageRank replay errors by iteration*

| 轮数 | 原生总和 | 均匀初值 L1 距离¹ | 叶节点初值最大绝对误差 | 原生首位 |
|---:|---:|---:|---:|---:|
| 1 | 1491.050000 | 1.15077 | 3.39×10⁻²¹ | 4811 |
| 2 | 1267.542500 | 0.55177 | 4.44×10⁻¹⁶ | 2854 |
| 5 | 778.815413 | 0.26855 | 2.22×10⁻¹⁶ | 4811 |
| 10 | 346.120831 | 0.20168 | 2.22×10⁻¹⁶ | 3530 |
| 30 | 14.376722 | 0.23237 | 1.00×10⁻¹⁶ | 3530 |
| 60 | 1.102075 | 0.02517 | 9.99×10⁻¹⁷ | 4785 |

¹ 第三列比较归一化原生向量与均匀初值参考向量。第四列直接比较两组未缩放的原始分值。

### 4.3　数值解释与适用范围

六个轮次、45,744 个配对分值的最大绝对误差小于 5×10⁻¹⁶。叶节点初值在该实例和数据集上能同时解释异常总和与排序变化。对每个顶点做同倍缩放只能改变得分总和，无法消除不同初始分布造成的有限轮次差异。

第 10 轮到第 30 轮，归一化距离由 0.20168 增至 0.23237，表明该指标不必逐轮下降。到第 60 轮，原生首位仍与第 30 轮不同。若分析目标为稳态中心性，应同时报告初值、轮数和残差，并检验排名稳定性。

上述结果支持一种可复现的等效初值。转移矩阵可能把不同初值映射到相同的首轮向量，故仅用输出不能唯一确定内部初始化代码。各轮原始分值见 live_result/round_*.csv，统计结果见 rounds.csv 与 replay.csv。

---
## 5　社区发现与国家标签的一致性

### 5.1　算法与评价方法

异步标签传播算法（LPA）为每个节点初始化独立标签，随机遍历节点并采用邻居中出现次数最多的标签。当前标签已属众数时保留，否则从众数中随机选取。更新立即对后续节点生效，直至没有节点需要更改 [3, 8]。

Louvain 逐个尝试将节点移入相邻社区，接受可提高模块度的移动，再将社区压缩为超节点并重复优化 [4]。对无向图，令 m_c 表示社区 c 的内部边数，K_c 表示该社区所有节点的度数之和。分辨率取 1 时，模块度为

![公式 4](figures/eq4.png)

第一项统计社区内边的实际比例，第二项给出保持度数期望的随机模型下的参照比例。以国家标签为外部参照，归一化互信息 NMI 衡量划分共享的信息，调整兰德指数 ARI 衡量扣除随机一致性后的样本对归属一致性。国家类别仅作外部参照，不能视为社交社区的唯一真实划分。

![标签传播的局部投票与 Louvain 社区聚合](figures/comm.png)

**图 7　标签传播的局部投票与 Louvain 社区聚合**  
*Fig. 7  Local label voting and community aggregation*

左图待更新节点的三个邻居分别持有 A、A、B，故选 A。右图将两个社区各自压缩为超节点，聚合后保留跨社区边权和社区内自环权重，图中省略自环。

### 5.2　计算代价

一次异步扫描需统计全部邻接表中的标签频数，哈希表操作按平均常数时间计，T 轮的代价为 O(T(n+m))。Louvain 在第 ℓ 层有 nℓ 个节点与 mℓ 条边，若维护社区度数和增量统计，Tℓ 次局部扫描的估计成本为 O(Tℓ(nℓ+mℓ))。各层累加后还需计入聚合开销，实际轮数取决于网络与访问次序。

---
### 5.3　重复实验与社区解释

固定无向导出图，分别使用 NetworkX 的 asyn_lpa_communities 和 louvain_communities，种子取 42 至 46。表中为均值 ± 样本标准差。

**表 6　社区划分的五次重复结果**  
*Table 6  Community partitions across five seeds*

| 方法 | 社区数 | Q | NMI | ARI |
|---|---:|---:|---:|---:|
| LPA | 671.6 ± 26.8 | 0.741 ± 0.012 | 0.564 ± 0.013 | 0.399 ± 0.051 |
| Louvain | 28.4 ± 1.1 | 0.815 ± 0.001 | 0.628 ± 0.009 | 0.590 ± 0.046 |

![高分用户诱导子图及社区评价](figures/community.png)

**图 8　高分用户诱导子图及社区评价**  
*Fig. 8  Induced subgraph and community scores*

左图节点面积与归一化分值成正比，颜色按种子 42 下 Louvain 全图社区规模排序，前五个社区单列，其余合并为灰色。右图误差棒表示样本标准差。

Louvain 的平均模块度高出约 0.074。该方法直接优化模块度，结合 NMI 和 ARI 同向提高的结果，可判断本图上较粗的划分与国家标签更一致。仅展示高分节点会遗漏外围用户，图中布局不能代表全网社区规模。

社区标签的编号没有数值顺序。图中按社区规模为主要群体着色，灰色仅表示未单独展示的群体。布局使用 Kamada–Kawai 方法，节点的平面距离不参与模块度或分类指标计算。

---
## 6　Node2Vec 节点嵌入

### 6.1　二阶随机游走

Node2Vec 将用户映射到低维向量空间，使游走上下文相似的节点获得相近的表示 [5]。设上一步节点为 t，当前节点为 v，候选邻居为 x。无权图中按下表确定权重，并除以全部候选权重之和得到转移概率。

![二阶随机游走的三类候选转移](figures/walk.png)

**图 9　二阶随机游走的三类候选转移**  
*Fig. 9  Three candidate moves in a second-order walk*

蓝色箭头表示已走过的 t → v，橙色箭头表示候选转移。中图虚线表示 t 与 x 相邻。记偏置权重为 α，转移概率为

![公式 5](figures/eq5.png)

**表 7　候选节点的转移权重**  
*Table 7  Transition weights for candidate nodes*

| t 到 x 的最短距离 | 结构关系 | 权重 |
|---|---|---:|
| 0 | 立即回到 t | 1/p |
| 1 | t 与 x 相邻 | 1 |
| 2 | 经 v 向外探索 | 1/q |

固定 p=1，q 小于 1 时向外探索的相对权重增加，大于 1 时游走更偏向局部。以三种关系各有一个候选点为例，q=0.5 时向外转移的概率为 2/(1+1+2)=0.5，q=2 时降为 0.2。实现从邻居中均匀提议候选点，按相对最大权重进行拒绝采样。

```python
x = r.choice(adj[v])
if q == 1 or len(w) == 1:
    break
weight = 1 if x == w[-2] or g.has_edge(w[-2], x) else 1/q
if r.random() < weight / max(1, 1/q):
    break
```

---
### 6.2　训练与分类

每个节点作为起点 4 次，生成 30,496 条长度为 20 个节点的序列。Skip-gram 以中心节点预测窗口内上下文。负采样 [6] 对真实节点对提高内积，对随机负样本降低内积，从而避免每次遍历全部词表。使用 Gensim 4.4.0，最大窗口 5，负样本数 5，训练 4 轮，单线程。基准维度 64，p=q=1。

![Skip-gram 负采样训练框架](figures/sgns.png)

**图 10　Skip-gram 负采样训练框架**  
*Fig. 10  Skip-gram with negative sampling*

以 v 为中心，u 为真实上下文，wⱼ 为噪声样本。z 和 h 分别来自输入与输出嵌入表，σ 为逻辑函数。每个正样本对的最大化目标为

![公式 6](figures/eq6.png)

每轮以 80% 的标签训练多项逻辑回归，余下 20% 测试。模型通过 softmax 将各类线性得分转换为概率，预测概率最大的类别。标准化仅在训练集拟合。每个种子下四组配置使用相同的用户划分，分别改变 q 或维度。

### 6.3　指标定义

准确率为正确预测数除以测试人数。每类 F1 为 2TP/(2TP+FP+FN)，Macro-F1 对 18 类等权平均。

![公式 7](figures/eq7.png)

令 U 为度至少为 5 的用户中固定抽取的 200 人，R₅(v) 为排除自身后的五个余弦近邻。好友精确率定义为

![公式 8](figures/eq8.png)

训练时可见这些边，指标衡量已有结构的重构能力。

---
## 7　节点分类与相似用户检索

对种子 42、43、44 分别训练和划分样本。多数类基线始终预测训练集中最常见的国家类别。表中为三轮均值 ± 样本标准差，最后一列为好友精确率。

**表 8　嵌入配置与分类、检索结果**  
*Table 8  Classification and retrieval across configurations*

|配置|Accuracy|Macro-F1|Friend P@5|
|---|---:|---:|---:|
|Majority|0.2059 ± 0.0000|0.0190 ± 0.0000|—|
|q=1 d=64|0.8619 ± 0.0021|0.7752 ± 0.0036|0.5177 ± 0.0097|
|q=0.5 d=64|0.8603 ± 0.0047|0.7713 ± 0.0093|0.5237 ± 0.0065|
|q=2 d=64|0.8577 ± 0.0017|0.7712 ± 0.0033|0.5183 ± 0.0047|
|q=1 d=32|0.8555 ± 0.0078|0.7674 ± 0.0125|0.5227 ± 0.0095|

![三轮实验的分类结果与离散程度](figures/compare.png)

**图 11　三轮实验的分类结果与离散程度**  
*Fig. 11  Classification scores across three runs*

纵轴为 q 和维度。绿点为单轮值，蓝色标记为均值 ± 样本标准差。

64 维基准的平均准确率明显超过多数类基线。不同 q 值下的准确率相近，种子 42 时 q=0.5 优于 q=1，而种子 43 时次序互换。三次重复同时改变了划分与训练随机性，尚无法认定某个 q 普遍更优。

### 7.1　类别不平衡与评价口径

多数类基线说明单一类别可以覆盖约五分之一的测试用户。基准模型同时提高了准确率和 Macro-F1，但两者仍有明显差距。按类别等权统计可以揭示少数类错误。下页展示同一训练种子的投影与分类结果，避免将不同运行误作配对观察。

---
### 7.2　嵌入投影与分类误差

![同一组 64 维向量的二维投影](figures/map.png)

**图 12　同一组 64 维向量的二维投影**  
*Fig. 12  Two projections of the same embedding*

颜色为国家标签。PCA 沿最大方差方向线性投影；t-SNE [7] 通过匹配局部邻域相似性进行非线性降维，困惑度为 30。簇间空白距离不能直接解释为国家间差异。

![归一化混淆矩阵与分类别 F1](figures/class.png)

**图 13　归一化混淆矩阵与分类别 F1**  
*Fig. 13  Row-normalized confusion matrix and per-class F1*

每行表示一个真实类别，深蓝表示比例接近 1，白色表示接近 0。类别 4 只有 3 名测试用户，F1 为 0；类别 17 有 314 人，F1 约为 0.905。样本量悬殊使总体准确率难以体现小类的识别困难。

---
## 8　结论、复杂度与局限

**网络结构。** 以用户 0 为源点的搜索覆盖全部节点。87.39% 的无向边连接相同国家标签的用户，为仅用拓扑预测国家标签提供了经验依据。该比例受类别分布影响，不能据此推断地理位置造成好友关系。

**算法比较。** 均匀初值下的 PageRank 与原生结果存在差异，采用叶节点初值能在六个轮次复现原生分值。Louvain 在五次实验中表现出较稳定的模块度，划分与国家标签只部分一致。社区发现与国家分类回答不同问题，不能按社区数是否等于 18 判断结果优劣。

**预测范围。** 嵌入阶段可观察测试节点的连接，仅隐藏其标签，属于传导式学习。对于没有任何连接的新用户，现有结果无法估计预测效果。后续可在相同划分下加入艺术家特征作消融对照，检验其对稀有类别的增益。

### 8.1　主要算法的时间与空间代价

**表 9　主要计算环节的复杂度**  
*Table 9  Computational costs of the main stages*

| 环节 | 时间代价 | 主要空间需求 |
|---|---|---|
| BFS | O(n+m) | 邻接表 O(n+m)，队列和距离 O(n) |
| 稀疏 PageRank | O(T(n+m)) | O(n+m) |
| 异步 LPA | O(T(n+m))，平均哈希成本 | 邻接表与标签 O(n+m) |
| 二阶游走 | 期望 O(nrLa)，a 为平均提议次数 | 保存序列 O(nrL) |
| SGNS | O(EP(K+1)d) | 两张嵌入表 O(nd) |
| 全图近邻排序 | O(n²d+n² log n) | O(nd+Bn) |

r 为每节点游走次数，L 为游走长度，E 为训练轮数，P 为每轮上下文正样本对数，K 为负样本数。此表 d 表示嵌入维度。在线实现按 B=256 行分块计算相似度，逐行完整稳定排序。分块减少峰值内存，全图两两比较的计算量仍随用户数平方增长。

### 8.2　复现实验的边界

附录 B、C 给出在线数据证据。原始图与分析图分开存储，因此写入 SIMILAR 不会改变 FRIEND 的度分布。原图发生变化后需重新导出并训练，旧的向量与相似关系只能解释对应快照。

---
## 参考文献

[1] ROZEMBERCZKI B, SARKAR R. Characteristic functions on graphs: Birds of a feather, from statistical descriptors to parametric models[EB/OL]. 2020. [arXiv:2005.07959](https://arxiv.org/abs/2005.07959). [LastFM Asia 数据集](https://archive.ics.uci.edu/dataset/595/lastfm+asia+social+network).

[2] PAGE L, BRIN S, MOTWANI R, et al. The PageRank citation ranking: Bringing order to the web[R]. Stanford InfoLab, 1999.

[3] RAGHAVAN U N, ALBERT R, KUMARA S. Near linear time algorithm to detect community structures in large-scale networks[J]. Physical Review E, 2007, 76: 036106.

[4] BLONDEL V D, GUILLAUME J L, LAMBIOTTE R, et al. Fast unfolding of communities in large networks[J]. Journal of Statistical Mechanics: Theory and Experiment, 2008(10): P10008.

[5] GROVER A, LESKOVEC J. node2vec: Scalable feature learning for networks[C]//KDD. 2016: 855-864. [Stanford 项目页](https://snap.stanford.edu/node2vec/).

[6] MIKOLOV T, SUTSKEVER I, CHEN K, et al. Distributed representations of words and phrases and their compositionality[C]//Advances in Neural Information Processing Systems. 2013, 26: 3111–3119. [论文](https://papers.nips.cc/paper/5021-distributed-representations-of-words-and-phrases-and-their-compositionality).

[7] VAN DER MAATEN L, HINTON G. Visualizing data using t-SNE[J]. Journal of Machine Learning Research, 2008, 9: 2579–2605. [论文](https://www.jmlr.org/papers/v9/vandermaaten08a.html).

[8] NETWORKX DEVELOPERS. Asynchronous label propagation communities[EB/OL]. [算法说明](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.label_propagation.asyn_lpa_communities.html).

## 附录 A　实验复现

在 PyCharm 中选择 Python 3.12，安装 requirements.txt，设置 PYTHONHASHSEED=42。依次运行 experiment.py、analysis.py、visual.py 和 report.py。原始文件位于 data/raw，TuGraph 存档与复核明细位于 result，test_42.txt 至 test_44.txt 记录测试用户编号。图表同时输出 SVG 和 300 dpi PNG。

如需核对在线实例，设置环境变量 TUGRAPH_URI、TUGRAPH_USER、TUGRAPH_PASSWORD，运行 scripts/run_tugraph_queries.py，输出至 live_result。仅在空白实例首次建图时运行 scripts/preprocess.py 和 scripts/import_to_tugraph.py。已有同名子图时导入脚本会停止。

PyCharm 测试运行器先运行 test_pipeline.py 复核在线基准与写回结果。test_rank.py 只读采集六组原生向量，test_diag.py 使用同一边表复算。test_art.py 和 test_equations.py 分别生成示意图与公式，随后运行 report.py。仓库已附六轮分值与边表，可直接离线运行 test_diag.py 复算。网络连接与发布选项见《在线流程》。

---
## 附录 B　TuGraph 在线核验与结果回写

2026 年 12 月 29 日通过 Bolt 采集在线查询记录。下表按实验环节列出结果，编号与 evidence 目录中的 JSON 文件对应。每份记录保存采集时间、执行子图、查询语句及返回行。子图清单仅保留本实验使用的两个子图。对应 Web 界面截图见附录 D。

**表 10　在线核验记录**  
*Table 10  Online verification records*

| 编号 | 核验内容 | 在线返回结果摘要 |
|---|---|---|
| 01 | 子图管理 | lastfm 与 lastfm_analysis_42 |
| 02a、02b | 图模型 | User 以 id 为主键，target 建有索引，边标签为 FRIEND |
| 03 | 导入后统计 | User 7,624 个，FRIEND 55,612 条 |
| 04 | 度排序 | 用户 7237、3530、4785 的度依次为 216、175、174 |
| 05 | 两跳邻域 | 用户 0 经 747 到达 7 个不同的二跳邻居 |
| 06 | 原生 PageRank | 3530 得分 0.051523，7237 得分 0.050242 |
| 07 | 最短路径 | 0 至 1 的路径包含 7 个顶点，代价 6 |
| 08a、08b | 分析结果 | 7,624 个 Analysis 顶点，27 个社区，向量维度 64 |

### B.1　两跳邻域与路径核验

在 lastfm 中查询用户 0 的两跳路径，排除返回起点的路径。返回结果中，中间节点均为 747，终点分别为 2020、3683、3855、4704、5610、5892 和 6363。其中 3855 位于第 3 节所列最短路径上。该查询提取的是经 747 的路径，未检验所有二跳用户之间是否互为好友。

```cypher
MATCH (a:User {id:0})-[:FRIEND]->(b:User)-[:FRIEND]->(c:User)
WHERE c.id <> a.id RETURN a.id AS src, b.id AS mid, c.id AS dst;
```

### B.2　独立子图中的分析结果

为保持原图拓扑不变，在 lastfm_analysis_42 中以 id 为主键保存 Analysis 顶点。community 为种子 42 的 Louvain 社区按规模降序排列后的编号，从 1 起算。embedding 为种子 42、p=q=1 的 Node2Vec 向量，以 JSON 数组字符串保存。两个子图通过相同的用户编号对应。

```cypher
MATCH (n:Analysis) RETURN count(n) AS users,
    count(DISTINCT n.community) AS communities;
MATCH (n:Analysis) RETURN n.id AS id, n.community AS community,
    n.dim AS dim, n.embedding AS embedding ORDER BY id LIMIT 3;
```

用户 0 属于第 7 社区，向量前三项约为 0.16343、0.09187、−0.11514。逐条读取全部顶点并解析向量后，7,624 个用户编号、社区编号、维度与 487,936 个向量分量均与本地结果一致。该核验确认了结果的存储完整性，算法训练仍在本地完成。

---
## 附录 C　TuGraph 与 Python 联合分析

### C.1　从原始数据到相似关系图

在线流程以 test_pipeline.py 为入口。先对原始关系去重并双向展开，复用 lastfm 中的 User 和 FRIEND 模型。通过 Cypher 获取用户标签、关系、PageRank 与最短路径。核验全部端点和标签后，在 Python 中以实时导出图重新训练 64 维 Node2Vec，并计算 Louvain 社区。固定种子 42，重新计算的向量与分析子图中的向量逐项一致。

将回读向量按行归一化，分块计算余弦相似度。排除自身后按相似度降序选取五位近邻，同分时按用户编号升序排列。将结果分批写入分析子图的有向边 SIMILAR，分别保存名次 position、相似度 cosine 和原图好友标记 friend_flag。两个用户互选时保留两条边。原图 FRIEND 关系保持不变。

### C.2　查询与可视化验证

在 lastfm_analysis_42 中执行第一条语句获得图视图所需的五条路径，第二条按名次汇总直接好友数。只有完整回读的端点、名次、相似度、好友标记及两端社区与本地结果一致时才通过检查。相似度比较的绝对误差容限为 10⁻¹⁰。

```cypher
MATCH p=(a:Analysis {id:0})-[:SIMILAR]->(b:Analysis)
RETURN p LIMIT 5;

MATCH (a:Analysis)-[r:SIMILAR]->(b:Analysis)
RETURN r.position AS pos, count(r) AS links,
       sum(r.friend_flag) AS friends ORDER BY pos;
```

![用户 0 的相似关系及全图分名次统计](figures/readback.png)

**图 14　用户 0 的相似关系及全图分名次统计**  
*Fig. 14  User 0 and rank-specific overlap across all users*

Python 根据 TuGraph 回读数据绘制。左图数值为余弦相似度，橙色标出直接好友。右图各名次的分母均为 7,624。

用户 0 的首位近邻为 3683，唯一直接好友 747 排第二。全图 38,120 条近邻关系中，35,589 条位于同一社区（93.36%），13,081 条对应原图直接好友（34.32%）。从第一名到第五名，直接好友占比从 58.15% 降至 20.20%，同社区占比仍超过 90%。嵌入近邻体现了超出直接邻接的社区联系。此处覆盖全部用户，与第 7 节限定度数并抽样的评价口径不同。

---
## 附录 D　TuGraph 平台操作截图

2026 年 12 月 29 日在 TuGraph 4.5.2 Web 界面按实验步骤逐项截图，覆盖子图管理、图模型、数据导入计数、Cypher 查询、社交网络拓扑可视化、原生 PageRank、最短路径，以及分析子图的结果回写与回读。截图取自 1440×900 视口、2 倍像素比的浏览器渲染，数值与附录 B 的 Bolt 采集记录一致。查询页隐藏了图模型面板并展开结果区，以完整显示表格。

**表 11　平台截图与核验内容对照**  
*Table 11  Platform screenshots and checked items*

| 图号 | 界面位置 | 核验内容 | 在线显示摘要 |
|---|---|---|---|
| 15 | 图项目首页 | 子图管理 | lastfm：1 类点 / 7,624 点，1 类边 / 55,612 边；lastfm_analysis_42：7,624 点、38,120 边 |
| 16 | 图构建 · 模型定义 | User 与 FRIEND 图模型 | 点类型 1 个（User），边类型 1 个（FRIEND，User → User） |
| 17 | 图构建 · 编辑点类型 | User 属性与索引 | feature_count INT32、id INT64 主键、target INT32、features_json STRING；索引 #1 id 唯一、#2 target |
| 18 | lastfm · 语句查询 | 导入后节点、边数量 | User 7,624；FRIEND 55,612 |
| 19 | lastfm · 语句查询 | 度排序 Cypher 结果 | 7237：216，3530：175，4785：174，524：172，3450：159，2510：140，3597：124，6101：119 |
| 20 | lastfm · 图分析 | 社交网络拓扑可视化 | 用户 0 经 747 的两跳邻域，共 9 个顶点、8 条有向边 |
| 21 | lastfm · 语句查询 | 原生 PageRank 前十名 | 3530：0.051523，7237：0.050242，3450：0.046520，4785：0.043910，4811：0.036278 |
| 22 | lastfm · 语句查询 | 0 至 1 最短路径 | nodeCount 7，totalCost 6，路径 0→747→3855→3655→6241→1222→1 |
| 23 | lastfm_analysis_42 · 语句查询 | 分析结果规模 | Analysis 7,624 个顶点，27 个社区 |
| 24 | lastfm_analysis_42 · 语句查询 | 用户 0 的 SIMILAR 出边 | 3683、747、2545、7194、760，含名次、余弦相似度、好友标记与社区 |
| 25 | lastfm_analysis_42 · 语句查询 | 各名次近邻统计 | 每个名次 7,624 条；直接好友 4,433、3,020、2,234、1,854、1,540 |
| 26 | lastfm_analysis_42 · 图分析 | SIMILAR 关系图谱视图 | 顶点标签为 id，边标签为名次 position |

### D.1　子图管理与图模型

首页以卡片列出各图项目及点、边规模。lastfm 卡片显示 7,624 个点、55,612 条边，lastfm_analysis_42 显示 7,624 个点、38,120 条边，后者等于 7,624 名用户各 5 条有向近邻关系。

![图项目首页与子图管理](screenshots/ui_01_home_subgraphs.png)

**图 15　图项目首页与子图管理**  
*Fig. 15  Graph projects and subgraph management*

图构建页的模型定义画布显示点类型 User 与边类型 FRIEND。FRIEND 的起点和终点类型均为 User。模型画布上的环形连线表示类型约束。实际数据中每对好友由两个不同的用户组成，双向存储后不存在自环。

![User 与 FRIEND 图模型](screenshots/ui_02_model_graph.png)

**图 16　User 与 FRIEND 图模型**  
*Fig. 16  Vertex type User and edge type FRIEND*

点开 User 可查看属性列表与索引列表。主键 id 为 INT64 且建有唯一索引，target 建有普通索引以支持按类别筛选，feature_count 与 features_json 保存艺术家特征的数量和原始列表。

![User 点类型属性与索引](screenshots/ui_03_model_user_props.png)

**图 17　User 点类型的属性与索引**  
*Fig. 17  Properties and indexes of vertex type User*

### D.2　导入计数与 Cypher 查询

在 lastfm 的语句查询页执行 `CALL dbms.meta.countDetail()`，返回 User 7,624 个、FRIEND 55,612 条，与附录 B 编号 03 的 Bolt 记录一致。

![导入后的节点与边计数](screenshots/ui_04_import_counts.png)

**图 18　导入后的节点与边计数**  
*Fig. 18  Vertex and edge counts after import*

按出度降序查询前十名，界面显示前 8 行，第 9、10 名为用户 5127 与 2854（度均为 119），可通过分页查看。结果与表 4 的度排序一致。

![Cypher 度排序查询结果](screenshots/ui_05_cypher_degree.png)

**图 19　Cypher 度排序查询结果**  
*Fig. 19  Degree ranking returned by Cypher*

### D.3　社交网络拓扑可视化

在图分析页执行两跳路径查询，画布以力导向布局绘出用户 0 的邻域：中心为唯一直接好友 747，周围依次为起点 0 与二跳用户 2020、3683、3855、4704、5610、5892、6363。顶点样式选择 User 点类型并将文本对应属性设为 ID，使标签显示用户编号。

![用户 0 的两跳社交网络拓扑](screenshots/ui_06_topology.png)

**图 20　用户 0 的两跳社交网络拓扑**  
*Fig. 20  Two-hop social network topology around user 0*

### D.4　原生 PageRank 与最短路径

原生 PageRank 第 30 轮的前十名由 `algo.pagerank` 直接返回。界面显示 3530 得分 0.05152291795850677，7237 得分 0.050242413926323407，与第 4 节的归一化交叉验证和附录 B 编号 06 的记录一致。

![原生 PageRank 前十名](screenshots/ui_07_pagerank.png)

**图 21　原生 PageRank 前十名**  
*Fig. 21  Top ten vertices returned by native PageRank*

最短路径查询返回 nodeCount 7、totalCost 6，路径列以顶点与边交替的形式给出 0→747→3855→3655→6241→1222→1，与第 3.1 节一致。

![用户 0 至用户 1 的最短路径](screenshots/ui_08_shortest_path.png)

**图 22　用户 0 至用户 1 的最短路径**  
*Fig. 22  Shortest path from user 0 to user 1*

### D.5　分析子图的结果回写与查询

切换到 lastfm_analysis_42 后，Analysis 顶点共 7,624 个，按规模降序编号的社区共 27 个，与种子 42 的 Louvain 划分一致。

![分析子图规模统计](screenshots/ui_09_analysis_count.png)

**图 23　分析子图的顶点与社区数量**  
*Fig. 23  Vertices and communities in the analysis subgraph*

查询用户 0 的 SIMILAR 出边，按名次返回 5 条：3683（名次 1，余弦 0.992307）、747（名次 2，余弦 0.988969，friend_flag 为 1）、2545（名次 3，余弦 0.984076）、7194（名次 4，余弦 0.982944）、760（名次 5，余弦 0.982096），五个近邻均属于第 7 社区。

![用户 0 的 SIMILAR 近邻查询结果](screenshots/ui_10_similar_table.png)

**图 24　用户 0 的 SIMILAR 近邻查询结果**  
*Fig. 24  SIMILAR neighbours of user 0*

按名次汇总全图 38,120 条 SIMILAR 边，每个名次均有 7,624 条，直接好友数依次为 4,433、3,020、2,234、1,854 和 1,540，对应图 14 右图的占比。

![SIMILAR 边分名次统计](screenshots/ui_11_similar_rank.png)

**图 25　SIMILAR 边分名次统计**  
*Fig. 25  SIMILAR edges grouped by rank*

在图分析页以图视图展示用户 0 的 5 条 SIMILAR 边，顶点文本属性为 id，边文本属性为 position，可直观看到近邻编号与对应名次；直接好友 747 的名次为 2，位于 3683 之后。

![用户 0 的 SIMILAR 关系图谱视图](screenshots/ui_12_similar_graph.png)

**图 26　用户 0 的 SIMILAR 关系图谱视图**  
*Fig. 26  Graph view of SIMILAR relations from user 0*
