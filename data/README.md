# 数据说明

本实验使用 **LastFM Asia Social Network**（Stanford SNAP 公开数据集，CC BY 4.0）：

- 下载地址：https://snap.stanford.edu/data/lastfm-asia.html
- 解压后把以下 3 个文件放到 `data/raw/`：

```
data/raw/
├── lastfm_asia_edges.csv      # 27,806 条无向好友边 (node_1, node_2)
├── lastfm_asia_target.csv     # 7,624 个用户及 18 类国家标签 (id, target)
└── lastfm_asia_features.json  # 用户喜欢的艺术家特征 (7,624 用户 / 7,842 维)
```

运行 `python3 scripts/preprocess.py` 会生成 `tugraph_import/nodes.csv`、`edges.csv`、`undirected_edges.csv`，供 `import_to_tugraph.py` 导入 TuGraph。原始数据与中间 CSV 体积较大，不随仓库提交。
