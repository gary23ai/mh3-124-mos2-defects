"""Recompute reported learning comparisons without downloading the raw scans."""
import sys,csv,json
from pathlib import Path
from statistics import mean
K='1.24'
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'extension/evidence'
def table(f):
    with (root/f).open(encoding='utf8') as file:return list(csv.DictReader(file))
def data(f):return json.loads((root/f).read_bytes())
def t124():
    for f in ('forecast/out1.csv','sensitivity/oof.csv'):
        rows=table(f)
        assert len(rows) in (246,205)
        print(f,len(rows),'pairs',sum(int(r['target']) for r in rows),'same-sign events')
        for method in ('simple','calibrated','logistic','single','shared'):
            print(method,'Brier',round(mean((float(r[method])-float(r['target']))**2 for r in rows),7))
if __name__=='__main__':t124()
