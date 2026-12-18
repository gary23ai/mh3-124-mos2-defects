"""Match independently detected discovery sites to the paired-sweep reference.
Only locations enter translation estimation. No reverse measurement is a feature."""
import sys,json,itertools
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
from shared import evaluate
paired,first,out=map(Path,sys.argv[1:4])
out.mkdir(exist_ok=True,parents=True)
ref=np.array([[d['cand']['x'],d['cand']['y']] for d in json.loads((paired/'defects_12.json').read_bytes())['defects']])
obs=np.array(json.loads((first/'positions.json').read_bytes())['positions'])
def pairs(delta):
    d=cdist(ref,obs+delta)
    i,j=np.where(d<3)
    assert len(i)==len(set(i))==len(set(j))
    return list(zip(i.tolist(),j.tolist())),float(d[i,j].sum())
cands=[a-b for a in ref for b in obs]
delta=max(cands,key=lambda v:(len(pairs(v)[0]),-pairs(v)[1]))
links,_=pairs(delta)
delta=np.median([ref[i]-obs[j] for i,j in links],axis=0)
links,cost=pairs(delta)
print('matched',links,delta,cost)
parts=[]
for site,j in links:
    a=pd.read_csv(first/f'iv_1_D{j}.csv').sort_values('bias').reset_index(drop=True)
    d=pd.read_csv(paired/f'iv_12_D{site}.csv')
    b=d[d.dataset==2].sort_values('bias').reset_index(drop=True)
    assert len(a)==len(b)==41 and np.allclose(a.bias,b.bias)
    parts.append(pd.DataFrame(dict(site=site,bias=a.bias,amplitude=np.log1p(abs(a.z)),sign=np.sign(a.z),
                 tracked=a.track_ok.astype(int),drift=np.log1p(a.drift_sigma),
                 n=a.n_tracked,bg=np.arcsinh(1e12*a.I_bg),error=np.log1p(1e12*a.dI_se),
                 simple=(a.track_ok&(abs(a.z)>=3)).astype(int),
                 target=(b.track_ok&(abs(b.z)>=3)&(b.z*a.z>0)).astype(int))))
cols='amplitude sign tracked drift n bg error bias'.split()
data=pd.concat(parts,ignore_index=True)
X=data[cols].to_numpy();assert np.isfinite(X).all()
y=data.target.to_numpy()
for site,j in links:
    tr=data.site!=site;te=~tr
    pred=evaluate(X,y,tr,te,out/f'd{site}')
    pred['calibrated']=data.simple[te].map(data[tr].groupby('simple').target.mean()).values
    for key,p in pred.items():data.loc[te,key]=p
data.to_csv(out/'oof.csv',index=False)
def summary(d):
    vals={k:np.array([np.mean((g[k]-g.target)**2) for _,g in d.groupby('site')]) for k in ['simple','calibrated','logistic','single','shared']}
    rng=np.random.default_rng(124)
    boot=rng.integers(0,len(vals['shared']),(20000,len(vals['shared'])))
    ci={k:np.percentile((vals['shared']-vals[k])[boot].mean(1),[2.5,97.5]).tolist() for k in vals if k!='shared'}
    return dict(sites=int(d.site.nunique()),positives=int(d.target.sum()),n=len(d),brier={k:v.mean() for k,v in vals.items()},shared_minus_other=ci)
stats=dict(pairs=links,translation=delta.tolist(),columns=cols,isolated=summary(data))
if len(sys.argv)>4:
    primary=pd.read_csv(Path(sys.argv[4])/'out1.csv')
    stats['joint']=summary(primary)
    stats['joint_matched']=summary(primary[primary.site.isin(data.site)])
(out/'metrics.json').write_text(json.dumps(stats,indent=2))
for tag in ('isolated','joint','joint_matched'):
    if tag in stats:print(tag,stats[tag]['brier'],stats[tag]['shared_minus_other']['logistic'])
