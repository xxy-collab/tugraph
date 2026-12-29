MATCH (a:Analysis {id:0})-[r:SIMILAR]->(b:Analysis) RETURN b.id AS neighbor, r.position AS pos, r.cosine AS score, r.friend_flag AS direct, b.community AS community ORDER BY pos;
MATCH (a:Analysis)-[r:SIMILAR]->(b:Analysis) RETURN r.position AS pos, count(r) AS links, sum(r.friend_flag) AS friends ORDER BY pos;
MATCH (a:Analysis)-[r:SIMILAR]->(b:Analysis) WHERE a.community=b.community RETURN count(r) AS within_count;
MATCH p=(a:Analysis {id:0})-[:SIMILAR]->(b:Analysis) RETURN p LIMIT 5;
