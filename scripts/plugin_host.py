# -*- coding: utf-8 -*-
"""TuGraph Python 存储过程运行宿主（本地兼容层）。

用途：远程 TuGraph 4.5.2 实例未开启 ``enable_plugin=true``，``CALL db.plugin.loadPlugin``
会返回 ``PluginDisabled: No permission to load or delete plugin``，无法把 plugins/ 下的
Python 存储过程真正注册进数据库。为了让"按课程示例代码原样写的插件"仍可运行并验证，
这里用 TuGraph Python 插件 API 的最小兼容层实现 ``CreateReadTxn`` 事务对象：

    txn.GetVertexIterator()        -> 全图顶点扫描迭代器（IsValid / GetId / GetField / Next）
    txn.GetVertexIterator(vid)     -> 指定顶点句柄（IsValid / GetId / GetField / GetOutEdgeIterator）
    vertex.GetOutEdgeIterator()    -> 出边迭代器（IsValid / GetDst / Next）
    txn.Abort()                    -> 结束只读事务

数据来自从 TuGraph 导出的顶点表（nodes.csv）与边表（edges_from_tugraph.csv），
顶点内部 ID 与业务主键 ``User.id`` 一一对应（已经通过 Cypher ``id(u) = u.id`` 校验）。
因此同一份插件代码在 TuGraph 沙箱中与在本地兼容层中语义一致。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


class EdgeIterator:
    def __init__(self, dsts):
        self._dsts = dsts
        self._i = 0

    def IsValid(self):
        return self._i < len(self._dsts)

    def GetDst(self):
        return self._dsts[self._i]

    def Next(self):
        self._i += 1


class VertexHandle:
    def __init__(self, host, vid):
        self._host = host
        self._vid = vid

    def IsValid(self):
        return self._vid in self._host.fields

    def GetId(self):
        return self._vid

    def GetField(self, name):
        return self._host.fields[self._vid].get(name)

    def GetOutEdgeIterator(self, *args, **kwargs):
        return EdgeIterator(self._host.adj.get(self._vid, ()))


class VertexScanIterator:
    """对应 txn.GetVertexIterator()（无参）：顺序扫描全图顶点。"""

    def __init__(self, host):
        self._host = host
        self._vids = host.sorted_vids
        self._i = 0

    def IsValid(self):
        return self._i < len(self._vids)

    def GetId(self):
        return self._vids[self._i]

    def GetField(self, name):
        return self._host.fields[self._vids[self._i]].get(name)

    def GetOutEdgeIterator(self, *args, **kwargs):
        return EdgeIterator(self._host.adj.get(self._vids[self._i], ()))

    def Next(self):
        self._i += 1


class ReadTxn:
    def __init__(self, host):
        self._host = host
        self.aborted = False

    def GetVertexIterator(self, vid=None):
        if vid is None:
            return VertexScanIterator(self._host)
        return VertexHandle(self._host, int(vid))

    def Abort(self):
        self.aborted = True


class PluginHost:
    """模拟 TuGraph 的 ``db`` 句柄（只实现只读事务所需的接口）。"""

    def __init__(self, nodes: pd.DataFrame, edges: pd.DataFrame):
        self.fields = {}
        for row in nodes.itertuples(index=False):
            self.fields[int(row.id)] = {
                "id": int(row.id),
                "target": int(getattr(row, "target", -1)),
                "feature_count": int(getattr(row, "feature_count", 0)),
            }
        self.adj = {vid: [] for vid in self.fields}
        # edges_from_tugraph.csv 是无向边去重后的 27806 条记录；TuGraph 中 FRIEND 为双向边
        # （55612 条有向边），这里补全反向边以还原数据库内的真实邻接关系。
        for s, d in edges[["src_id", "dst_id"]].itertuples(index=False):
            s, d = int(s), int(d)
            if s in self.adj and d in self.adj:
                if d not in self.adj[s]:
                    self.adj[s].append(d)
                if s not in self.adj[d]:
                    self.adj[d].append(s)
        for vid in self.adj:
            self.adj[vid].sort()
        self.sorted_vids = sorted(self.fields)
        self.txn_count = 0

    def CreateReadTxn(self):
        self.txn_count += 1
        return ReadTxn(self)


def load_default_host(root: Path) -> PluginHost:
    nodes = pd.read_csv(root / "tugraph_import" / "nodes.csv", usecols=["id", "target", "feature_count"])
    edges = pd.read_csv(root / "result" / "edges_from_tugraph.csv", usecols=["src_id", "dst_id"])
    return PluginHost(nodes, edges)
