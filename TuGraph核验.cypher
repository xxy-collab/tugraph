// 选择 lastfm 子图，逐条执行。以下语句均为只读。
// 1. 顶点和边计数。原记录为 User 7624、FRIEND 55612。
CALL dbms.meta.countDetail();

// 2. 顶点字段及主键
CALL db.getVertexSchema('User');

// 3. 图视图展示用户 0 的两跳关系
MATCH p=(a:User {id:0})-[:FRIEND]->(b:User)-[:FRIEND]->(c:User)
WHERE c.id <> a.id RETURN p LIMIT 20;

// 4. 原生 PageRank 前十名
CALL algo.pagerank(30) YIELD node, pr
RETURN node.id AS id, pr ORDER BY pr DESC LIMIT 10;

// 5. 核验全图分值总和，供归一化分析
CALL algo.pagerank(30) YIELD node, pr
RETURN count(node) AS users, sum(pr) AS score_sum;

// 6. 用户 0 至用户 1 的最短路径
MATCH (x:User {id:0}), (y:User {id:1})
CALL algo.shortestPath(x,y) YIELD nodeCount,totalCost,path
RETURN nodeCount,totalCost,path;

// 7. 在 lastfm_analysis_42 中执行以下两条查询
MATCH (n:Analysis) RETURN count(n) AS users, count(DISTINCT n.community) AS communities;
MATCH (n:Analysis) RETURN n.id AS id,n.community AS community,n.dim AS dim,n.embedding AS embedding ORDER BY id LIMIT 3;
