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
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
X=np.load('result/X.npy')
fig,axes=panel()
for ax,z,title in zip(axes,[PCA(2).fit_transform(X),TSNE(random_state=42,perplexity=30).fit_transform(X)],['A   PCA','B   t-SNE']):
 for j in range(18):
  ax.scatter(*z[y==j].T,s=3,color=plt.cm.tab20(j),label=str(j),alpha=.7)
 ax.set(title=title,xticks=[],yticks=[])
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=9,markerscale=3,fontsize=8)
save('map')
fig,(a,c)=panel()
cm=np.load('result/cm.npy')
a.imshow(cm/cm.sum(1,keepdims=True),vmin=0,vmax=1,cmap='Blues')
a.set(title='A   Recall by true class',xlabel='Prediction',ylabel='True label',xticks=range(18),yticks=range(18));a.tick_params(labelsize=7)
f=2*cm.diagonal()/(cm.sum(1)+cm.sum(0))
print('lowest',f.argmin(),f.min(),cm.sum(1),f)
c.bar(range(18),f,color=green);c.set(xticks=range(18),xlabel='Country label',ylabel='F1',title='B   Class-level performance',ylim=(0,1))
save('class')
