import os,sys,getpass,unittest,platform
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'.deps')
import networkx as nx,pandas as pd,numpy as np
from neo4j import GraphDatabase
class Rank(unittest.TestCase):
 @unittest.skipUnless(os.getenv('TUGRAPH_URI'),'requires Bolt')
 def test_rank(self):
  pw=getpass.getpass('Bolt password: ')
  g=nx.from_edgelist(pd.read_csv('live_result/edges_from_tugraph.csv').values.tolist())
  n=len(g)
  M=nx.to_scipy_sparse_array(g,nodelist=range(n))
  D=np.array(M.sum(axis=1)).ravel()
  out=[]
  a=np.ones(n)/n
  step=lambda x:.15/n+.85*(M@(x/D))
  print(platform.python_version())
  with GraphDatabase.driver(os.environ['TUGRAPH_URI'],auth=('admin',pw)) as driver,driver.session(database='lastfm') as s:
   for i in range(1,61):
    a=step(a)
    if i not in [1,2,5,10,30,60]:continue
    f=pd.DataFrame([dict(r) for r in s.run(f'CALL algo.pagerank({i}) YIELD node, pr RETURN node.id AS id, pr')]).sort_values('id')
    assert np.array_equal(f.id,np.arange(n))
    f.to_csv(f'live_result/round_{i}.csv',index=False)
    b=f.pr.to_numpy()/f.pr.sum()
    out.append([i,f.pr.sum(),abs(a-b).sum(),abs(step(b)-b).sum(),abs(step(a)-a).sum(),np.argmax(b),b.min()])
    pd.DataFrame(out,columns=['round','sum','distance','native_residual','ref_residual','top','min']).to_csv('live_result/rounds.csv',index=False)
