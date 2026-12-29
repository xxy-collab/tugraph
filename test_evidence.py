import os,sys,unittest,getpass,json,datetime
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'.deps')
import networkx as nx,numpy as np,pandas as pd
from neo4j import GraphDatabase
OUT=Path('evidence')
OUT.mkdir(exist_ok=True)
DB='lastfm_analysis_42'
class Evidence(unittest.TestCase):
 @unittest.skipUnless(os.getenv('TUGRAPH_URI'),'set TUGRAPH_URI')
 def test_collect(self):
  pw=getpass.getpass('Bolt password: ')
  driver=GraphDatabase.driver(os.environ['TUGRAPH_URI'],auth=('admin',pw))
  self.addCleanup(driver.close)
  def run(q,db='lastfm',**params):
   with driver.session(database=db) as s:
    return [dict(r) for r in s.run(q,**params)]
  def record(key,q,db='lastfm'):
   rows=run(q,db)
   if key=='01':rows=[r for r in rows if r['graph_name'] in ('lastfm',DB)]
   rec=dict(time=datetime.datetime.now().astimezone().isoformat(),graph=db,query=q,rows=rows)
   (OUT/(key+'.json')).write_text(json.dumps(rec,ensure_ascii=False,indent=2,default=str))
   print(key,str(rows)[:180],flush=True)
   return rows
  graphs=record('01','CALL dbms.graph.listGraphs()','default')
  record('02a',"CALL db.getVertexSchema('User')")
  record('02b','CALL db.edgeLabels()')
  record('03','CALL dbms.meta.countDetail()')
  record('04','MATCH (u:User)-[:FRIEND]->(v:User) RETURN u.id AS id, count(v) AS degree ORDER BY degree DESC LIMIT 10')
  record('05','MATCH (a:User {id:0})-[:FRIEND]->(b:User)-[:FRIEND]->(c:User) WHERE c.id <> a.id RETURN a.id AS src,b.id AS mid,c.id AS dst')
  record('06','CALL algo.pagerank(30) YIELD node, pr RETURN node.id AS id, pr ORDER BY pr DESC LIMIT 10')
  record('07','MATCH (x:User {id:0}), (y:User {id:1}) CALL algo.shortestPath(x,y) YIELD nodeCount,totalCost,path RETURN nodeCount,totalCost,path')
  if DB not in [r['graph_name'] for r in graphs] and os.getenv('CREATE_RESULT')!='yes':return
  e=pd.read_csv('result/edges_from_tugraph.csv')
  g=nx.from_edgelist(e.values.tolist())
  C=sorted(nx.community.louvain_communities(g,seed=42),key=len,reverse=True)
  groups={v:j+1 for j,S in enumerate(C) for v in S}
  X=np.load('result/X.npy')
  assert len(C)==27 and X.shape==(7624,64) and np.isfinite(X).all()
  assert abs(nx.community.modularity(g,C)-.8157544943759567)<1e-9
  edges=run('MATCH (a:User)-[:FRIEND]->(b:User) RETURN a.id AS u,b.id AS v')
  assert len(edges)==55612 and {(r['u'],r['v']) for r in edges}==set(g.to_directed().edges)
  if DB not in [r['graph_name'] for r in graphs]:
   run("CALL dbms.graph.createGraph('lastfm_analysis_42','LastFM Node2Vec 64 and Louvain seed 42',1)",'default')
   schema=dict(label='Analysis',type='VERTEX',primary='id',properties=[dict(name=k,type=t) for k,t in [('id','INT64'),('community','INT32'),('dim','INT32'),('embedding','STRING')]])
   run('CALL db.createVertexLabelByJson($json)',DB,json=json.dumps(schema))
   for start in range(0,len(X),500):
    data=[dict(id=i,community=groups[i],dim=64,embedding=json.dumps(X[i].tolist(),separators=(',',':'))) for i in range(start,min(start+500,len(X)))]
    res=run("CALL db.upsertVertex('Analysis',$data)",DB,data=data)
    assert not res[0].get('data_error'),res
  record('01','CALL dbms.graph.listGraphs()','default')
  record('08a','MATCH (n:Analysis) RETURN count(n) AS users, count(DISTINCT n.community) AS communities',DB)
  record('08b','MATCH (n:Analysis) RETURN n.id AS id,n.community AS community,n.dim AS dim,n.embedding AS embedding ORDER BY id LIMIT 3',DB)
  back=run('MATCH (n:Analysis) RETURN n.id AS id,n.community AS c,n.embedding AS x,n.dim AS d',DB)
  assert len(back)==len(X)==len({r['id'] for r in back})
  for r in back:
   i=r['id']
   assert r['d']==64 and groups[i]==r['c'] and np.array_equal(X[i],json.loads(r['x']))
  (OUT/'verified.txt').write_text('7624/7624 records matched: user ID, Louvain community, dimension and all 64 Node2Vec components.\n')
