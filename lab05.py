import re, csv
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.decomposition import PCA

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
def read(path):
    rows=[]
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines()[2:]:
        parts=re.split(r'\t+',line.strip())
        if len(parts)>=3:
            rows.append((datetime.strptime(parts[0].strip(),'%Y-%m-%d %H:%M:%S'),datetime.strptime(parts[1].strip(),'%Y-%m-%d %H:%M:%S'),*[x.strip() for x in parts[2:]]))
    return rows
records=[]; sensors=set()
for person in 'AB':
    ev=read(DATA/f'Ordonez{person}_Sensors.txt'); acts=read(DATA/f'Ordonez{person}_ADLs.txt')
    for a,b,*meta in ev: sensors.add('|'.join(meta))
    for start,end,label,*_ in acts:
        if end<=start: continue
        values={}
        for a,b,*meta in ev:
            overlap=max(0,(min(end,b)-max(start,a)).total_seconds())
            if overlap: values['|'.join(meta)]=values.get('|'.join(meta),0)+overlap/(end-start).total_seconds()
        records.append((person,start,end,label,values))
names=sorted(sensors)
X=np.array([[min(1,r[4].get(n,0)) for n in names] for r in records]); y=np.array([r[3] for r in records]); Z=StandardScaler().fit_transform(X)
results=[]; assignments={}
def run(name, model):
    labels=model.fit_predict(Z); mask=labels!=-1; k=len(set(labels[mask])); coverage=mask.mean()
    if k<2 or k>=mask.sum(): return
    row=(name,k,coverage,adjusted_rand_score(y,labels),normalized_mutual_info_score(y,labels),silhouette_score(Z[mask],labels[mask]))
    results.append(row); assignments[name]=labels
for k in range(3,16):
    run(f'KMeans k={k}',KMeans(n_clusters=k,random_state=42,n_init=20))
    run(f'Ward k={k}',AgglomerativeClustering(n_clusters=k,linkage='ward'))
for eps in (1,2,3,4,5,6,8,10):
    for m in (3,5,10): run(f'DBSCAN eps={eps} min_samples={m}',DBSCAN(eps=eps,min_samples=m))
results.sort(key=lambda r:r[3],reverse=True)
with (OUT/'experiments.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f); w.writerow(['algorithm','clusters','coverage','ARI_all','NMI_all','silhouette_non_noise']); w.writerows(results)
with (OUT/'episodes.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f); w.writerow(['person','start','end','activity']+names)
    for r,x in zip(records,X): w.writerow([r[0],r[1],r[2],r[3]]+list(x))
fig,ax=plt.subplots(figsize=(9,5))
for prefix in ('KMeans','Ward'):
    rows=sorted((r for r in results if r[0].startswith(prefix)),key=lambda r:r[1]); ax.plot([r[1] for r in rows],[r[3] for r in rows],marker='o',label=prefix)
ax.set(xlabel='Число кластеров',ylabel='ARI',title='Сравнение алгоритмов по ARI'); ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'ari.png',dpi=160); plt.close(fig)
best=results[0]; labels=assignments[best[0]]; xy=PCA(n_components=2).fit_transform(Z)
fig,ax=plt.subplots(figsize=(9,6)); sc=ax.scatter(xy[:,0],xy[:,1],c=labels,cmap='tab20',s=15,alpha=.7); ax.set(title=best[0],xlabel='PC1',ylabel='PC2'); fig.colorbar(sc,ax=ax,label='Кластер'); fig.tight_layout(); fig.savefig(OUT/'clusters.png',dpi=160); plt.close(fig)
