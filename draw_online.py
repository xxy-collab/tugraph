"""Plot only records read back from the TuGraph analysis graph."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d=pd.read_csv('live_result/similar.csv')
assert d.groupby('src').size().eq(5).all()
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
blue,green,orange='#1c4d72','#00857c','#bd5423'
a.set(xlim=(-.35,1.34),ylim=(-.6,4.7))
a.axis('off')
a.set_title('A    User 0    /    Top five neighbors',loc='left',weight='bold')
for row in d[d.src==0].itertuples():
    y=5-row.pos
    color=orange if row.direct else green
    a.annotate('',(1,y),(0,2),arrowprops=dict(arrowstyle='-|>',lw=1.6,color=color,shrinkA=18,shrinkB=21))
    a.text(1,y,str(row.dst),ha='center',va='center',color='white',weight='bold',
           bbox=dict(boxstyle='round,pad=.39',fc=color,ec='none'))
    a.text(1.16,y,f'{row.score:.4f}',va='center',fontsize=9)
a.text(0,2,'0',color='white',weight='bold',ha='center',va='center',bbox=dict(boxstyle='circle,pad=.85',fc=blue,ec='none'))
a.text(-.3,-.38,'Direct friend',color=orange,weight='bold')
a.text(.35,-.38,'Other neighbor',color=green,weight='bold')
r=d.assign(same=d.ca==d.cb).groupby('pos')[['same','direct']].mean()*100
r.to_csv('live_result/by_rank.csv')
for k,col,label,offset in [('same',blue,'Same community',-.18),('direct',orange,'Direct friend',.18)]:
    bars=b.bar(r.index+offset,r[k],.35,color=col,label=label)
    b.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
b.set(xticks=range(1,6),ylim=(0,120),yticks=range(0,101,25),xlabel='Cosine similarity rank',ylabel='Share of users (%)')
b.spines[['right','top']].set_visible(False)
b.set_title('B    All 7,624 users    /    Overlap by rank',loc='left',weight='bold')
b.legend(loc='upper center',frameon=False,ncol=2,fontsize=8)
for ext in ['png','svg']:
    fig.savefig('figures/readback.'+ext,dpi=300)
plt.close(fig)
