import unittest,sys,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'.deps')
import numpy as np,pandas as pd, networkx as nx
class Verify(unittest.TestCase):
 def test_replay(self):
  g=nx.from_edgelist(pd.read_csv('live_result/edges_from_tugraph.csv').values.tolist())
  n=len(g)
  A=nx.to_scipy_sparse_array(g,nodelist=range(n))
  d=np.array(A.sum(axis=1)).ravel()
  v=(d==1).astype(float)
  print('leaves',v.sum())
  tab=[]
  for i in range(1,61):
   v=.15/n+.85*(A@(v/d))
   if i in (1,2,5,10,30,60):
    y=pd.read_csv(f'live_result/round_{i}.csv').pr.values
    tab.append([i,abs(v-y).max(),abs(v-y).sum(),abs(y.sum()-(1+((d==1).sum()-1)*.85**i))])
  pd.DataFrame(tab,columns=['i','max_abs','l1','mass_error']).to_csv('live_result/replay.csv',index=False)
