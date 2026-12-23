# -*- coding: utf-8 -*-
"""TuGraph Python 存储过程：PageRank（lastfm 图）。

由课程示例 ceshi_pagerank.py 改写：
- 顶点主键字段为 ``id``，边类型为 ``FRIEND``（双向展开，每个节点出度 = 无向度）；
- 输入 JSON：{"max_iter": 30, "damping": 0.85, "top_k": 15}，``top_k`` 设为 -1 时返回全部节点；
- 输出 JSON：[{"id": 用户ID, "pagerank": 分值}, ...] 按分值降序。

说明：算法逻辑与示例保持一致（push 模式 + 悬挂节点质量均摊 + L1 收敛阈值 1e-6），
仅调整了返回格式以便与 TuGraph 原生 algo.pagerank 结果逐节点对比。
"""
from __future__ import annotations

import json


def Process(db, input):
    # 1. 解析输入参数
    data = json.loads(input) if input else {}
    max_iter = int(data.get("max_iter", 30))
    damping = float(data.get("damping", 0.85))
    top_k = int(data.get("top_k", 15))

    # 2. 创建只读事务
    txn = db.CreateReadTxn()

    # 3. 收集全图顶点 ID 并统计出度
    vids = []
    out_deg = {}
    it = txn.GetVertexIterator()
    while it.IsValid():
        vid = it.GetId()
        vids.append(vid)
        deg = 0
        v = txn.GetVertexIterator(vid)
        if v.IsValid():
            eit = v.GetOutEdgeIterator()
            while eit.IsValid():
                deg += 1
                eit.Next()
        out_deg[vid] = deg
        it.Next()

    N = len(vids)
    if N == 0:
        txn.Abort()
        return (True, "[]")

    # 初始化 PageRank 值（均匀分布）
    pr = {vid: 1.0 / N for vid in vids}

    # 4. 迭代计算 PageRank（Push 模式）
    iters_used = 0
    for _ in range(max_iter):
        iters_used += 1
        new_pr = {vid: (1.0 - damping) / N for vid in vids}

        # 悬挂节点（出度为 0）的总权重
        dangling_mass = sum(pr[vid] for vid in vids if out_deg[vid] == 0) * damping

        # 沿出边推送权重
        it = txn.GetVertexIterator()
        while it.IsValid():
            vid = it.GetId()
            if out_deg[vid] > 0:
                contrib = pr[vid] * damping / out_deg[vid]
                v = txn.GetVertexIterator(vid)
                if v.IsValid():
                    eit = v.GetOutEdgeIterator()
                    while eit.IsValid():
                        dst = eit.GetDst()
                        if dst in new_pr:
                            new_pr[dst] += contrib
                        eit.Next()
            it.Next()

        # 悬挂节点权重均摊给所有顶点
        if dangling_mass > 0:
            equal_share = dangling_mass / N
            for vid in vids:
                new_pr[vid] += equal_share

        # 收敛判断
        diff = sum(abs(new_pr[vid] - pr[vid]) for vid in vids)
        pr = new_pr
        if diff < 1e-6:
            break

    # 5. 释放只读事务资源
    txn.Abort()

    # 6. 排序输出
    sorted_pr = sorted(pr.items(), key=lambda x: x[1], reverse=True)
    if top_k > 0:
        sorted_pr = sorted_pr[:top_k]
    result = [{"id": int(vid), "pagerank": round(score, 8)} for vid, score in sorted_pr]
    return (True, json.dumps({"iterations": iters_used, "damping": damping, "results": result},
                             ensure_ascii=False))
