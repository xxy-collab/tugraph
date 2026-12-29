"""Run with PyCharm, PYTHONHASHSEED=42. Writes only with explicit PUBLISH=yes."""
import unittest,os,sys,runpy,getpass,json
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'.deps')
from neo4j import GraphDatabase
import numpy as np,pandas as pd,networkx as nx

DB='lastfm_analysis_42'
out=Path('live_result')
class Pipeline(unittest.TestCase):
 @unittest.skipUnless(os.getenv('TUGRAPH_URI'),'Requires TuGraph')
 def test_online(self):
  publish=os.getenv('PUBLISH')=='yes'
  pw=getpass.getpass('Bolt password: ')
  os.environ.update(TUGRAPH_PASSWORD=pw,LASTFM_ONLINE='1')
  driver=GraphDatabase.driver(os.environ['TUGRAPH_URI'],auth=(os.getenv('TUGRAPH_USER','admin'),pw))
  self.addCleanup(driver.close)
  def query(q,db=DB,**args):
   with driver.session(database=db) as s:
    return [dict(r) for r in s.run(q,**args)]
  runpy.run_path('scripts/preprocess.py')
  graphs={r['graph_name'] for r in query('CALL dbms.graph.listGraphs()','default')}
  if 'lastfm' not in graphs:
   assert publish
   runpy.run_path('scripts/import_to_tugraph.py')
  runpy.run_path('scripts/run_tugraph_queries.py')
  live=pd.read_csv(out/'edges_from_tugraph.csv')
  clean=pd.read_csv('tugraph_import/undirected_edges.csv').sort_values(['src_id','dst_id'])
  assert live.equals(clean.reset_index(drop=True))
  assert 'shortest_path_0_1' in json.loads((out/'cypher_results.json').read_text())
  model=runpy.run_path('experiment.py')
  g,X=model['g'],model['X']
  C=sorted(nx.community.louvain_communities(g,seed=42),key=len,reverse=True)
  groups={i:j+1 for j,S in enumerate(C) for i in S}
  assert X.shape==(7624,64) and len(groups)==7624
  if DB not in graphs:
   assert publish
   query("CALL dbms.graph.createGraph('lastfm_analysis_42','LastFM Node2Vec 64 and Louvain seed 42',1)",'default')
   schema=dict(label='Analysis',type='VERTEX',primary='id',properties=[dict(name=k,type=t) for k,t in [('id','INT64'),('community','INT32'),('dim','INT32'),('embedding','STRING')]])
   query('CALL db.createVertexLabelByJson($json)',json=json.dumps(schema))
   for i in range(0,len(X),500):
    rows=[dict(id=j,community=groups[j],dim=64,embedding=json.dumps(X[j].tolist())) for j in range(i,min(i+500,len(X)))]
    query("CALL db.upsertVertex('Analysis',$data)",data=rows)
  back=query('MATCH (a:Analysis) RETURN a.id AS id,a.embedding AS x,a.community AS c,a.dim AS d ORDER BY id')
  assert [r['id'] for r in back]==list(range(len(X)))
  assert all(r['c']==groups[r['id']] and r['d']==64 for r in back)
  Z=np.array([json.loads(r['x']) for r in back])
  print('vector error',abs(Z-X).max(),flush=True)
  assert np.array_equal(Z,X),'Model changed. Refusing to mix different runs.'
  Z/=np.linalg.norm(Z,axis=1,keepdims=True)
  # Deterministic ties by ascending user ID. Only 256 rows of similarity scores at once.
  expected={}
  for start in range(0,len(Z),256):
   scores=Z[start:start+256]@Z.T
   for i,s in enumerate(scores,start):
    s[i]=-np.inf
    for k,j in enumerate(np.argsort(-s,kind='stable')[:5],1):
     expected[i,int(j)]=dict(src=i,dst=int(j),position=k,cosine=float(s[j]),friend_flag=int(g.has_edge(i,j)))
  labels={r['label'] for r in query('CALL db.edgeLabels()')}
  if 'SIMILAR' not in labels:
   assert publish
   schema=dict(label='SIMILAR',type='EDGE',constraints=[['Analysis','Analysis']],properties=[dict(name=k,type=t) for k,t in [('position','INT32'),('cosine','DOUBLE'),('friend_flag','INT32')]])
   query('CALL db.createEdgeLabelByJson($json)',json=json.dumps(schema))
  sql='MATCH (a:Analysis)-[r:SIMILAR]->(b:Analysis) RETURN a.id AS src,b.id AS dst,r.position AS pos,r.cosine AS score,r.friend_flag AS direct,a.community AS ca,b.community AS cb'
  def inspect():
   rows=query(sql)
   seen=set()
   for r in rows:
    key=r['src'],r['dst']
    assert key not in seen
    seen.add(key)
    v=expected[key]
    assert v['position']==r['pos'] and abs(v['cosine']-r['score'])<1e-10 and v['friend_flag']==r['direct']
    assert groups[key[0]]==r['ca'] and groups[key[1]]==r['cb']
   return rows,seen
  rows,seen=inspect()
  missing=[v for key,v in expected.items() if key not in seen]
  if missing:
   assert publish
   for i in range(0,len(missing),1000):
    res=query("CALL db.upsertEdge('SIMILAR',{type:'Analysis',key:'src'},{type:'Analysis',key:'dst'},$data)",data=missing[i:i+1000])
    assert not res[0].get('data_error'),res
   rows,seen=inspect()
  assert len(rows)==38120
  df=pd.DataFrame(rows).sort_values(['src','pos'])
  df.to_csv(out/'similar.csv',index=False)
  print('new edges',len(missing),'same',sum(df.ca==df.cb),'friend',df.direct.sum(),flush=True)
  print(df.head().to_string(),flush=True)
  runpy.run_path('draw_online.py')
  checks=[]
  for line in Path('分析图查询.cypher').read_text(encoding='utf-8').splitlines():
   q=line.rstrip(';')
   checks.append(dict(query=q,rows=query(q)))
  assert [r['neighbor'] for r in checks[0]['rows']]==df[df.src==0].dst.tolist()
  assert [r['friends'] for r in checks[1]['rows']]==df.groupby('pos').direct.sum().tolist()
  assert checks[2]['rows'][0]['within_count']==int((df.ca==df.cb).sum())
  assert len(checks[3]['rows'])==5
  (out/'verified_queries.json').write_text(json.dumps(checks,indent=2,default=str))
