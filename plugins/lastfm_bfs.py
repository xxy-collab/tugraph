# -*- coding: utf-8 -*-
"""TuGraph Python 存储过程：BFS 广度优先遍历（lastfm 图）。

由课程示例 ceshi_BFS.py 改写：
- 适配 lastfm 子图：顶点主键字段为 ``id``，边类型为双向的 ``FRIEND``；
- 输入 JSON 支持 ``start_vid``（起始顶点内部 ID，缺省 0）与 ``max_depth``（最大层数，-1 表示不限）；
- 输出 JSON：访问顺序、访问节点数、最大层数、每层节点数统计。

部署方式（服务器开启 enable_plugin=true 后）:
    CALL db.plugin.loadPlugin('PY','lastfm_bfs', $base64_code, 'PY', 'BFS 遍历', true, 'v1');
    CALL db.plugin.callPlugin('PY','lastfm_bfs','{"start_vid":0}', 30.0, true);
"""
from __future__ import annotations

import json
from collections import deque


def Process(db, input):
    # 1. 解析输入参数
    data = json.loads(input) if input else {}
    start_vid = int(data.get("start_vid", 0))
    max_depth = int(data.get("max_depth", -1))

    # 2. 创建只读事务
    txn = db.CreateReadTxn()

    # 3. BFS 核心逻辑（示例中的队列 + visited 集合，这里额外记录层数）
    visited = {start_vid: 0}          # vid -> 距起点的跳数
    queue = deque([start_vid])
    bfs_order = []
    depth_dist = {}

    while queue:
        current_vid = queue.popleft()
        bfs_order.append(current_vid)
        depth = visited[current_vid]
        depth_dist[depth] = depth_dist.get(depth, 0) + 1

        if max_depth >= 0 and depth >= max_depth:
            continue

        vertex = txn.GetVertexIterator(current_vid)
        if not vertex.IsValid():
            continue

        # 遍历当前顶点的出边迭代器（FRIEND 已双向展开，等价于无向邻居）
        edge_it = vertex.GetOutEdgeIterator()
        while edge_it.IsValid():
            dst_vid = edge_it.GetDst()
            if dst_vid not in visited:
                visited[dst_vid] = depth + 1
                queue.append(dst_vid)
            edge_it.Next()

    # 4. 释放只读事务资源
    txn.Abort()

    # 5. 返回结果（TuGraph 插件标准格式：成功标志, 结果字符串）
    result = {
        "start_vid": start_vid,
        "visited_count": len(bfs_order),
        "max_depth": max(visited.values()) if visited else 0,
        "depth_distribution": {str(k): v for k, v in sorted(depth_dist.items())},
        "first_20_order": bfs_order[:20],
        "bfs_order": bfs_order,
    }
    return (True, json.dumps(result, ensure_ascii=False))
