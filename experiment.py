import sys,os,random
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'.deps')
import numpy as np,pandas as pd,networkx as nx
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import NearestNeighbors
e=pd.read_csv('data/raw/lastfm_asia_edges.csv')
y=pd.read_csv('data/raw/lastfm_asia_target.csv').sort_values('id')
ids=y.id.to_numpy()
assert np.array_equal(ids,np.arange(7624)) and not y.isna().any().any()
y=y.target.to_numpy()
g=nx.from_edgelist(e.values.tolist())
assert set(g)==set(ids) and len(g.edges)==len(e)==27806 and not nx.number_of_selfloops(g)
online=os.getenv('LASTFM_ONLINE')=='1'
source=Path('live_result' if online else 'result')
assert (source/'edges_from_tugraph.csv').is_file()
if Path(source/'edges_from_tugraph.csv').exists():
 h=nx.from_edgelist(pd.read_csv(source/'edges_from_tugraph.csv').values.tolist())
 assert nx.utils.graphs_equal(g,h)
 g=h
adj=[sorted(g[i]) for i in ids]
D=np.array([len(a) for a in adj])
rows=[]
for seed in ([42] if online else [42,43,44]):
 tr,te=train_test_split(ids,test_size=.2,stratify=y,random_state=seed)
 np.savetxt(source/f'test_{seed}.txt',te,fmt='%d')
 def score(name,pred,P=np.nan):
  rows.append([seed,name,accuracy_score(y[te],pred),f1_score(y[te],pred,average='macro'),P])
  print(rows[-1],flush=True)
  pd.DataFrame(rows,columns=['seed','model','Acc','F1','P5']).to_csv(source/'retest.csv',index=False)
 score('Majority',np.full(len(te),np.bincount(y[tr]).argmax()))
 for q,dim in [(1,64),(.5,64),(2,64),(1,32)]:
  if online and (q,dim)!=(1,64):continue
  r=random.Random(seed)
  walks=[]
  for _ in range(4):
   for i in r.sample(range(len(g)),len(g)):
    w=[i]
    while len(w)<20:
     v=w[-1]
     while True:
      x=r.choice(adj[v])
      if q==1 or len(w)==1 or r.random()<=(1 if x==w[-2] or g.has_edge(w[-2],x) else 1/q)/max(1,1/q):break
     w.append(x)
    walks.append(list(map(str,w)))
  m=Word2Vec(walks,vector_size=dim,window=5,sg=1,workers=1,min_count=1,negative=5,epochs=4,seed=seed)
  X=m.wv[list(map(str,range(len(g))))]
  pred=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500)).fit(X[tr],y[tr]).predict(X[te])
  I=np.where(D>=5)[0]
  I=np.random.default_rng(42).choice(I,200,replace=False)
  nn=NearestNeighbors(metric='cosine').fit(X).kneighbors(X[I],6,return_distance=False)
  P=np.mean([len(set([j for j in a if j!=i][:5])&set(adj[i]))/5 for i,a in zip(I,nn)])
  score(f'q={q} d={dim}',pred,P)
  if (seed,q,dim)==(42,1,64):
   np.save(source/'X.npy',X)
   np.save(source/'cm.npy',confusion_matrix(y[te],pred))

