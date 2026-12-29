import unittest,sys,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'.deps')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams['mathtext.fontset']='stix'
eqs=[
r'r_{t+1}(v)=\frac{1-d}{n}+d\sum_{u\in N(v)}\frac{r_t(u)}{k_u},\qquad d=0.85',
r'S_t=\sum_v r_t(v),\qquad S_{t+1}=1-d+dS_t,\qquad S_t=1+(S_0-1)d^t',
r'r_0(v)=\mathbf{1}_{\{k_v=1\}},\qquad S_0=1754,\qquad S_t=1+1753(0.85)^t',
r'Q=\sum_{c}\left[\frac{m_c}{m}-\left(\frac{K_c}{2m}\right)^2\right]',
r'P(X_{i+1}=x\mid X_i=v,X_{i-1}=t)=\frac{\alpha_{pq}(t,x)}{\sum_{y\in N(v)}\alpha_{pq}(t,y)}',
r'\ell(v,u)=\log\sigma(z_v^\top h_u)+\sum_{j=1}^{K}\log\sigma(-z_v^\top h_{w_j})',
r'\mathrm{Macro\!-\!F1}=\frac{1}{18}\sum_{c=0}^{17}\frac{2TP_c}{2TP_c+FP_c+FN_c}',
r'\mathrm{Friend\ P@5}=\frac{1}{5|U|}\sum_{v\in U}|R_5(v)\cap N(v)|']
class Equations(unittest.TestCase):
 def test_build(self):
  for i,e in enumerate(eqs,1):
   fig=plt.figure(figsize=(10,.78))
   fig.text(.48,.5,'$'+e+'$',fontsize=17,ha='center',va='center',color='#132c43')
   fig.text(.97,.5,f'({i})',fontsize=13,ha='right',va='center')
   for fmt in ['svg','png']:fig.savefig(f'figures/eq{i}.{fmt}',dpi=300)
   plt.close()
