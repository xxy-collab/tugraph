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
if Path('result/edges_from_tugraph.csv').exists():
 h=nx.from_edgelist(pd.read_csv('result/edges_from_tugraph.csv').values.tolist())
 assert nx.utils.graphs_equal(g,h)
 g=h
adj=[sorted(g[i]) for i in ids]
D=np.array([len(a) for a in adj])
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import normalized_mutual_info_score as nmi,adjusted_rand_score as ari
from collections import deque
from scipy.stats import spearmanr
mpl.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9babbb','axes.titlelocation':'left','axes.titleweight':'bold','font.size':10})
blue,green,red='#205585','#00887c','#d06a38'
def panel():
 return plt.subplots(1,2,figsize=(10,3.45),layout='constrained')
def save(name):
 plt.savefig('figures/'+name+'.svg')
 plt.savefig('figures/'+name+'.png',dpi=300)
 plt.close()
d={0:0}
queue=deque([0])
while queue:
 u=queue.popleft()
 for v in adj[u]:
  if v not in d:
   d[v]=d[u]+1
   queue.append(v)
assert d==dict(nx.single_source_shortest_path_length(g,0)) and len(d)==len(ids)
A=nx.to_scipy_sparse_array(g,nodelist=ids)
p=np.ones(len(g))/len(g)
delta=[]
for i in range(100):
 z=.15/len(g)+.85*(A@(p/D))
 delta.append(abs(z-p).sum())
 p=z
 if i==29:p30=p.copy()
ref=nx.pagerank(g,tol=1e-13,max_iter=300)
raw=pd.read_csv('result/tugraph_pagerank.csv').set_index('id').loc[ids].pagerank.to_numpy()
b=raw/raw.sum()
assert len(b)==len(ids)
print('N, D, density, clustering, homophily, layers',len(g),D.mean(),nx.density(g),nx.average_clustering(g),np.mean([y[i]==y[j] for i,j in g.edges]),np.bincount(list(d.values())))
print('PR',raw.sum(),spearmanr(b,p30),abs(b-p30).sum(),abs(p-np.array([ref[i] for i in ids])).sum(),delta[29],np.argsort(-p30)[:5],np.argsort(-raw)[:5],len(set(np.argsort(-p30)[:10])&set(np.argsort(-b)[:10])))
pd.DataFrame(dict(id=ids,degree=D,distance=[d[i] for i in ids],native=raw,normalized=b,reference30=p30)).to_csv('result/check.csv',index=False)
fig,(a,c)=panel()
a.bar(range(18),np.bincount(y),color=blue);a.set(xticks=range(18),xlabel='Country label',ylabel='Users',title='A   Label frequencies')
k,n=np.unique(D,return_counts=True)
c.loglog(k,n,'.',color=green);c.set(xlabel='Degree',ylabel='Users',title='B   Degree distribution')
save('sample')
fig,(a,c)=panel()
a.bar(range(12),np.bincount(list(d.values())),color=green);a.set(xticks=range(12),xlabel='Hops from user 0',ylabel='Users',title='A   BFS layers')
c.semilogy(range(1,101),delta,color=blue);c.set(xlabel='Iteration',ylabel='L1 change',title='B   PageRank convergence')
save('bfs')
fig,(a,c)=panel()
t=np.argsort(-raw)[:10][::-1]
a.barh(list(map(str,t)),b[t]*1000,color=blue);a.set(xlabel='Normalized score × 1000',title='A   TuGraph top 10')
c.scatter(p30,b,s=6,alpha=.45,color=green);c.plot([0,.004],[0,.004],'--',color=red);c.set(xlabel='Reference (30 iterations)',ylabel='Normalized TuGraph',title='B   Matched user scores')
save('pr')
rows=[]
for name,fn in [('LPA',nx.community.asyn_lpa_communities),('Louvain',nx.community.louvain_communities)]:
 for seed in range(42,47):
  C=sorted(fn(g,seed=seed),key=len,reverse=True)
  group={i:j for j,S in enumerate(C) for i in S}
  labels=[group[i] for i in ids]
  rows.append([name,seed,len(C),nx.community.modularity(g,C),nmi(y,labels),ari(y,labels)])
  if seed==42 and name=='Louvain':groups=group
r=pd.DataFrame(rows,columns=['model','seed','count','Q','NMI','ARI'])
r.to_csv('result/community.csv',index=False)
print(r.groupby('model').agg(['mean','std']).to_string())
fig,(a,c)=panel()
H=g.subgraph(np.argsort(-raw)[:200])
pos=nx.kamada_kawai_layout(H)
nx.draw_networkx_edges(H,pos,ax=a,alpha=.1,width=.5)
for j,col in enumerate([blue,green,red,'#8464ac','#e5af44','#acb7c4']):
 V=[v for v in H if min(groups[v],5)==j]
 nx.draw_networkx_nodes(H,pos,V,node_size=[16500*b[v] for v in V],node_color=col,ax=a,label=str(j+1) if j<5 else 'Other')
a.axis('off');a.set_title('A   Communities by size rank');a.legend(ncol=3,fontsize=7,loc='upper left',bbox_to_anchor=(0,0.05))
for i,(name,sub) in enumerate(r.groupby('model')):
 z=sub[['Q','NMI','ARI']]
 c.bar(np.arange(3)+.32*i,z.mean(),.31,yerr=z.std(),capsize=3,color=[blue,green][i],label=name)
c.set(xticks=np.arange(3)+.16,xticklabels=['Q','NMI','ARI'],ylim=(0,1),title='B   Five seeds per method');c.legend(ncol=2,fontsize=8)
save('community')
scores=pd.read_csv('result/retest.csv')
fig,axes=panel()
for ax,k,title in zip(axes,['Acc','F1'],['A   Accuracy','B   Macro-F1']):
 for j,(model,r) in enumerate(scores[scores.model!='Majority'].groupby('model',sort=False)):
  ax.scatter(r[k],[j]*3,color=green,s=20,alpha=.65)
  ax.errorbar(r[k].mean(),j+.16,xerr=r[k].std(),fmt='D',ms=4,capsize=3,color=blue)
 ax.set(yticks=range(4),yticklabels=['q=1, 64','q=0.5, 64','q=2, 64','q=1, 32'],title=title,ylim=(3.6,-.5))
 ax.grid(axis='x',alpha=.2)
save('compare')
