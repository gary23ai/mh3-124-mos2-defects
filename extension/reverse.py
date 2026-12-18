"""Will the other sweep exhibit a same-sign trackable contrast at three SE?
No filters applied to discovery voltages. The direction swap is a stress test.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import sys,json
from shared import evaluate
from sklearn.metrics import brier_score_loss,average_precision_score
base=Path(sys.argv[1]);dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True,parents=True)
def one(site,direction):
    d=pd.read_csv(base/f'iv_12_D{site}.csv')
    a=d[d.dataset==direction].sort_values('bias').reset_index(drop=True)
    b=d[d.dataset!=direction].sort_values('bias').reset_index(drop=True)
    assert len(a)==len(b)==41 and np.allclose(a.bias,b.bias)
    return pd.DataFrame(dict(site=site,bias=a.bias,amplitude=np.log1p(abs(a.z)),sign=np.sign(a.z),
                 tracked=a.track_ok.astype(int),drift=np.log1p(a.drift_sigma),
                 n=a.n_tracked,bg=np.arcsinh(1e12*a.I_bg),error=np.log1p(1e12*a.dI_se),
                 simple=(a.track_ok&(abs(a.z)>=3)).astype(int),
                 target=(b.track_ok&(abs(b.z)>=3)&(b.z*a.z>0)).astype(int)))
cols='amplitude sign tracked drift n bg error bias'.split()
stats=dict(columns=cols)
for direction in (1,2):
    data=pd.concat([one(site,direction) for site in range(6)],ignore_index=True)
    X=data[cols].to_numpy();assert np.isfinite(X).all()
    y=data.target.to_numpy()
    for site in range(6):
        tr=data.site!=site;te=~tr
        pred=evaluate(X,y,tr,te,dest/f'f{direction}-{site}')
        # Calibrate binary threshold probabilities on the training sites only.
        pred['calibrated']=data.simple[te].map(data[tr].groupby('simple').target.mean()).values
        for key,p in pred.items():data.loc[te,key]=p
    data.to_csv(dest/f'out{direction}.csv',index=False)
    def score(key):
        site_loss=np.array([np.mean((g[key]-g.target)**2) for _,g in data.groupby('site')])
        return dict(brier=brier_score_loss(y,data[key]),ap=average_precision_score(y,data[key]),by_site=site_loss.tolist())
    scores={k:score(k) for k in ['simple','calibrated','logistic','single','shared']}
    print(direction,int(y.sum()),{k:(round(v['brier'],5),round(v['ap'],4)) for k,v in scores.items()})
    stats[str(direction)]=dict(events=int(y.sum()),scores=scores)
(dest/'metrics.json').write_text(json.dumps(stats,indent=2))
