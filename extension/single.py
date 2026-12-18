"""Register and extract the first sweep in isolation, prior to site matching."""
import sys,json
from pathlib import Path
import pipeline as P
from make_all import write_csv
folder=Path(sys.argv[2]);folder.mkdir(exist_ok=True,parents=True)
R=P.run(sys.argv[1],[1],str(folder),'1',n_null=200,merge_factor=6.,frozen=True,n_match=200,n_proc=1,thr_mad=6.)
write_csv(R,str(folder),'1')
xy=[[float(c['x']),float(c['y'])] for c in R['cands']]
print('single sweep',R['pad'],xy)
(folder/'positions.json').write_text(json.dumps(dict(pad=R['pad'],positions=xy),default=float))
