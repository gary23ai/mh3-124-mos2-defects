"""Recalculate paper endpoints. Run with no arguments for the compact evidence or pass results."""
from pathlib import Path
from statistics import mean,median
from collections import defaultdict,Counter
import json,csv,sys,math
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def get(p):return json.loads(p.read_bytes())
def t124(o):
 stats=[];all_rows=[]
 for i in range(6):
  d=f'D{i}';t=defaultdict(list)
  for r in read(o/f'iv_12_{d}.csv'):t[round(float(r['bias']),2)].append(r)
  assert len(t)==41
  paired=[]
  for v,p in sorted(t.items()):
   a,b=sorted(p,key=lambda r:int(r['dataset']))
   assert [a['dataset'],b['dataset']]==['1','2']
   u,w=float(a['z']),float(b['z']);track=a['track_ok']==b['track_ok']=='True'
   good=track and u*w>0
   reason='tracking' if not track else 'sign' if not good else 'weak' if min(abs(u),abs(w))<3 else 'pass'
   paired.append(dict(site=d,bias_V=v,down_z=u,up_z=w,status=reason,outside=not .7<=v<=1.3,pass3=reason=='pass',pass6=good and min(abs(u),abs(w))>=6))
  all_rows+=paired
  q=[sum(r[key] for r in paired if not trim or r['outside']) for trim in (False,True) for key in ('pass3','pass6')]
  print(d,'3 / 6 SE, full then trimmed',q)
 for tag in ('','retrace','scale4'):
  r=get(o/tag/'fullpath_null_summary.json');t=get(o/tag/'fullpath_null_T.json')['rev']
  assert math.isclose(max(t),r['T_rev_null_max'])
  print(tag or 'primary','D0, D1',[round(x['T_rev'],3) for x in r['defects'][:2]],'controls',len(t),round(max(t),3))
 if o.name!='reference':write(o/'bias_flags.csv',all_rows)
if __name__=='__main__':
 t124(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'reference')
