# -*- coding: utf-8 -*-
"""TuGraph Python 存储过程：标签传播社区发现 LPA（lastfm 图）。

由课程示例 ceshi_lpa.py 改写：
- 适配 lastfm 图：顶点没有 ``name`` 字段，输出时改用主键字段 ``id``（示例中 GetField("name") 会取不到值）；
- 输入 JSON：{"max_iter": 30}，随机种子固定为 42 保证可复现；
- 输出 JSON：{"iterations": 迭代轮数, "num_communities": 社区数, "communities": [[uid, cid], ...]}。

算法逻辑与示例一致：同步更新（每轮基于上一轮标签）、邻居标签频次最高者胜出、平局随机打破。
"""
from __future__ import annotations

import json
import random


def Process(db, input):
    # 1. 解析输入参数
    data = json.loads(input) if input else {}
    max_iter = int(data.get("max_iter", 30))
    random.seed(42)

    # 2. 创建只读事务
    txn = db.CreateReadTxn()

    # 3. 收集全图顶点 ID
    vids = []
    it = txn.GetVertexIterator()
    while it.IsValid():
        vids.append(it.GetId())
        it.Next()

    # 初始化标签：每个节点初始独立为一个社区（标签 = 自身 ID）
    labels = {vid: vid for vid in vids}
    iters_used = 0

    # 4. 标签传播（LPA）核心逻辑
    for it_no in range(max_iter):
        iters_used = it_no + 1
        changed = False
        new_labels = labels.copy()      # 同步更新：本迭代使用上一轮标签状态

        for vid in vids:
            v = txn.GetVertexIterator(vid)
            if not v.IsValid():
                continue

            label_freq = {}
            edge_it = v.GetOutEdgeIterator()
            while edge_it.IsValid():
                dst_vid = edge_it.GetDst()
                if dst_vid in labels:
                    lbl = labels[dst_vid]
                    label_freq[lbl] = label_freq.get(lbl, 0) + 1
                edge_it.Next()

            if label_freq:
                max_count = max(label_freq.values())
                candidates = [lbl for lbl, cnt in label_freq.items() if cnt == max_count]
                new_label = random.choice(candidates)
                if new_label != labels[vid]:
                    new_labels[vid] = new_label
                    changed = True

        labels = new_labels
        if not changed:
            break

    # 5. 输出 [用户ID, 社区ID] 列表后在最后统一释放事务
    result = []
    for vid in vids:
        v = txn.GetVertexIterator(vid)
        uid = v.GetField("id") if v.IsValid() else vid
        result.append([int(uid), int(labels[vid])])
    txn.Abort()

    # 社区 ID 重新压缩为 0..K-1 便于后续评估（不影响划分本身）
    renum = {}
    communities = []
    for uid, cid in result:
        if cid not in renum:
            renum[cid] = len(renum)
        communities.append([uid, renum[cid]])

    return (True, json.dumps({
        "iterations": iters_used,
        "num_communities": len(renum),
        "communities": communities,
    }, ensure_ascii=False))
