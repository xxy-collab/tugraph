import unittest,sys,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'.deps')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,Circle,Rectangle
import numpy as np
B,G,R,K,L='#194b75','#007c73','#b84d25','#162f44','#d7e4e8'
def new(h=3):
 global a
 fig,a=plt.subplots(figsize=(10,h))
 fig.subplots_adjust(0,0,1,1)
 a.set(xlim=(0,10),ylim=(0,h));a.axis('off')
def tx(x,y,s,c=K,f=11,w='normal'):
 a.text(x,y,s,color=c,fontsize=f,weight=w,ha='center',va='center',zorder=6)
def edge(u,v,c=B,p=16,arc=0,arr=True,ls='-'):
 a.add_patch(FancyArrowPatch(u,v,arrowstyle='-|>' if arr else '-',shrinkA=p,shrinkB=p,mutation_scale=13,lw=1.65,color=c,connectionstyle=f'arc3,rad={arc}',linestyle=ls))
def node(u,s,c=B,r=.21):
 a.add_patch(Circle(u,r,color=c,zorder=4));tx(*u,s,'white',10,'bold')
def box(x,y,s,t,c=B,w=2.65):
 a.add_patch(Rectangle((x-w/2,y-.45),w,.9,color='#f0f5f7'))
 a.add_patch(Rectangle((x-w/2,y-.45),.05,.9,color=c))
 tx(x,y+.15,s,c,11,'bold');tx(x,y-.18,t,K,9.6)
def save(name):
 for ext in ('svg','png'):plt.savefig(f'figures/{name}.{ext}',dpi=300,facecolor='white')
 plt.close()
class Plates(unittest.TestCase):
 def test_art(self):
  new(3.9)
  for i,(s,t) in enumerate([('01   LastFM Asia','Edges · targets · artists'),('02   Preprocessing','Deduplicate · validate IDs'),('03   TuGraph / lastfm','User · FRIEND · Bolt'),('04   Cypher','PageRank · paths · export'),('05   Python','Node2Vec · Louvain'),('06   Write-back','Analysis · SIMILAR'),('07   Read-back','38,120 edges · full check')]):
   x,y=[(1.55,3.25),(5,3.25),(8.45,3.25),(8.45,1.95),(5,1.95),(1.55,1.95),(1.55,.65)][i]
   box(x,y,s,t,[B,B,G,G,B,G,G][i])
  for x,y,s in [(2.92,3.25,1),(6.37,3.25,1),(7.08,1.95,-1),(3.63,1.95,-1)]:edge((x,y),(x+.7*s,y),G,0)
  for x,y in [(8.45,2.78),(1.55,1.48)]:edge((x,y),(x,y-.36),G,0)
  tx(6.6,.76,'Model output and observed friendships remain separate.',B,11,'bold')
  tx(6.6,.43,'Join key: User.id = Analysis.id',G)
  save('route')
  new(3.1)
  for j,(hd,title,rel,info,c) in enumerate([('lastfm','User','FRIEND','id · target · feature_count · features_json',B),('lastfm_analysis_42','Analysis','SIMILAR','id · community · dim · embedding',G)]):
   x=2.5+5*j
   tx(x,2.82,hd,c,13,'bold')
   u,v=(x-1.38,1.82),(x+1.38,1.82)
   edge(u,v,c,23,.21 if not j else 0)
   if not j:edge(v,u,c,23,.21)
   node(u,'0',c,.3);node(v,'747',c,.3)
   tx(x,2.31,rel,c,10,'bold');tx(x,1.32,['two directed edges','rank 2 · cosine 0.9890'][j],K,10)
   tx(x,.85,title,c,11,'bold');tx(x,.5,info,K,10)
  a.plot([5,5],[.3,2.9],color=L);save('schema')
  new(2.65)
  for i,(s,t) in enumerate([('Return','1 / p'),('Local','1'),('Outward','1 / q')]):
   x=1.68+3.32*i
   u,v,w=(x-.92,1.18),(x,1.95),(x+.92,1.18)
   edge(u,v,B);node(u,'t');node(v,'v',G)
   if i:
    edge(v,w,R);node(w,'x',R)
    if i==1:edge(u,w,B,16,0,False,'--')
   else:edge(v,u,R,16,.58);tx(x+.67,1.25,'x = t',R)
   tx(x,.6,f'{s}   ·   d = {i}',B,11,'bold');tx(x,.24,'Weight   '+t,R,10)
  save('walk')
  new(2.9)
  box(1.42,1.45,'Center   v','Input vector z(v)',B,2.4)
  for y,s,t,c in [(2.15,'Context   u','Positive pair',G),(.75,'Noise   w','5 draws per pair',R)]:
   box(5,y,s,t,c,2.55);edge((2.65,1.45),(3.68,y),c,0);edge((6.33,y),(7.29,1.45),c,0)
  box(8.6,1.45,'SGNS objective','Update both tables',B,2.5)
  save('sgns')
  new(2.85)
  u=(1.1,1.43);node(u,'u',B,.28)
  tx(1.1,2.3,'r(u) = 0.12',B,11,'bold');tx(1.1,.54,'degree = 3',B)
  for j,y in enumerate([2.4,1.43,.46]):
   v=(4.36,y);edge(u,v,G,21);node(v,'v'+str(j+1),G,.24);tx(5.25,y,'0.034',G,10,'bold')
  tx(7.95,2.08,'Contribution per edge',B,12,'bold');tx(7.95,1.48,'0.85 × 0.12 / 3 = 0.034',K,12);tx(7.95,.86,'Teleportation adds 0.15 / n',R,10)
  save('push')
  new(2.86)
  for j in range(2):
   x=2.5+5*j
   tx(x,2.57,['LPA   /   local majority','Louvain   /   aggregation'][j],B,12,'bold')
   U=[(x-1.8,1.86),(x-1.8,.94),(x-1,1.4),(x-.2,1.4),(x+.6,1.86),(x+.6,.94)]
   for m,n in [(0,1),(1,2),(0,2),(2,3),(3,4),(4,5),(3,5)]:edge(U[m],U[n],B,9,0,False)
   for k,v in enumerate(U):node(v,'?' if k==2 and not j else ('A' if k<3 else 'B'),(R if k==2 and not j else G if k<3 else B),.18)
   edge((x+.89,1.4),(x+1.4,1.4),R,0)
   if j:
    edge((x+1.78,1.85),(x+1.78,.95),B,14,0,False)
    for y,c,s in [(1.85,G,'A'),(.95,B,'B')]:node((x+1.78,y),s,c)
   else:node((x+1.78,1.4),'A',G)
   tx(x,.34,['2 votes for A, 1 for B','Two groups become weighted supernodes'][j],K,10)
  save('comm')
