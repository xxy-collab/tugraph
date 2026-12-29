import sys,os,base64
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'.deps')
import pandas as pd,markdown
data=pd.read_csv('result/retest.csv')
assert len(data)==15
groups=data.groupby('model',sort=False)
table=['|配置|Accuracy|Macro-F1|Friend P@5|','|---|---:|---:|---:|']
for model,r in groups:
 assert len(r)==3
 table.append('|'+model+'|'+'|'.join('—' if r[k].isna().all() else f'{r[k].mean():.4f} ± {r[k].std():.4f}' for k in ['Acc','F1','P5'])+'|')
z=groups.get_group('q=1 d=64')
s=Path('study.md').read_text().replace('@TABLE@','\n'.join(table)).replace('@ACC@',f'{z.Acc.mean():.2%}').replace('@F1@',f'{z.F1.mean():.4f}')
Path('README.md').write_text(s)
h='''<!doctype html><html lang="zh-CN"><meta charset=utf-8><title>LastFM Asia · 图查询与图算法</title>
<style>@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;background:#e4ebef;color:#203349;font:10.1pt/1.55 "Songti SC",serif}section{background:white;width:210mm;min-height:296mm;padding:13mm 17mm;margin:14px auto;break-after:page}section:last-child{break-after:auto}header{font: bold 9pt Arial;letter-spacing:1px;color:#00776d;border-bottom:2px solid;padding-bottom:7px;margin-bottom:16px}span{float:right}h1,h2,h3,strong{font-family:"PingFang SC",sans-serif;color:#173c60}h1{font-size:20pt;margin:10px 0}h2{font-size:15pt;margin:12px 0 6px}h3{font-size:11pt;color:#00776d;margin:10px 0 4px}p{margin:7px 0;text-align:justify}img{display:block;width:100%;margin:12px auto 5px}table{width:100%;border-collapse:collapse;font:9pt/1.5 "PingFang SC"}th{background:#203f5c;color:white}td,th{padding:5px;border-bottom:1px solid #b9ccd4}tr:nth-child(even){background:#edf5f5}pre{font:9pt/1.45 Menlo;white-space:pre-wrap;background:#edf4f7;border-left:3px solid #03837b;padding:10px}a{color:#087669}p:has(> strong + br){font:9pt/1.45 "PingFang SC";margin:5px 0}em{color:#406076;font:9pt Arial}img{margin:6px auto}img[alt^="公式"]{width:92%}pre{margin:6px 0}td,th{padding:4px}section:nth-of-type(3){line-height:1.44;padding-top:10mm;padding-bottom:8mm}section:nth-of-type(3) img{width:84%}section:nth-of-type(3) pre{padding:6px}@media print{section{margin:0}body{print-color-adjust:exact;-webkit-print-color-adjust:exact}}</style>'''
for i,page in enumerate(s.split('\n---\n'),1):
 h+=f'<section><header>LASTFM ASIA　 /　 GRAPH ANALYSIS <span>EXPERIMENT 02　 ·　 {i:02}</span></header>'+markdown.markdown(page,extensions=['tables','fenced_code'])+'</section>'
for f in list(Path('figures').glob('*.png')) + list(Path('screenshots').glob('*.png')):
 h=h.replace(str(f),'data:image/png;base64,'+base64.b64encode(f.read_bytes()).decode())
Path('report.html').write_text(h+'</html>')
