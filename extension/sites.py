"""Compare detections in different coordinate systems before comparing statistics.
Run python extension/sites.py results to audit the new detections.
"""
from pathlib import Path
import math,sys,json,statistics
def positions(folder):
    return [[d['cand']['x'],d['cand']['y']] for d in json.loads((folder/'defects_12.json').read_bytes())['defects']]
def match(p,q):
    # Find the translation giving the most one-to-one pairs within three pixels.
    # Break count ties by sum of residual distances. Scores do not enter the fit.
    def close(delta):
        pairs=[]
        for i,(x,y) in enumerate(p):
            for j,(u,v) in enumerate(q):
                d=math.hypot(x-u-delta[0],y-v-delta[1])
                if d<=3:pairs.append((i,j,d))
        assert len(pairs)==len({i for i,j,d in pairs})==len({j for i,j,d in pairs})
        return pairs
    def key(t):
        a=close(t)
        return (len(a),-sum(d for _,_,d in a))
    t=max(((x-u,y-v) for x,y in p for u,v in q),key=key)
    first=close(t)
    t=[statistics.median(p[i][k]-q[j][k] for i,j,_ in first) for k in (0,1)]
    links=close(t)
    return dict(primary=p,retrace=q,translation=t,links=links,unmatched=[i for i in range(len(p)) if all(i!=a for a,b,d in links)])
if __name__=='__main__':
    if len(sys.argv)>1:
        folder=Path(sys.argv[1]);r=match(positions(folder),positions(folder/'retrace'))
        (folder/'site_matches.json').write_text(json.dumps(r,indent=2))
    else:
        x=json.loads((Path(__file__).resolve().parent/'site_matches.json').read_bytes())
        r=match(x['primary'],x['retrace']);assert x['unmatched']==r['unmatched']
    print('translation',r['translation'])
    for i,j,d in r['links']:print('primary',i,'retrace',j,'residual in pixels',round(d,3))
    print('unmatched primary',r['unmatched'])
