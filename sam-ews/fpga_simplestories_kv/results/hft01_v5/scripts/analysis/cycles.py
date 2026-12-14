"""Export per-operation timing from the raw results. Keep warm-ups out."""
from v5_model import *
from validate import write_csv
from zipfile import ZipFile
from statistics import median
from argparse import ArgumentParser

def breakdown(out):
    check_inputs()
    rows=[]
    for archive in ARCHIVES:
      with ZipFile(archive) as z:
        for name in z.namelist():
            if not name.endswith('.stdout'):
                continue
            records=[json.loads(line) for line in z.read(name).splitlines()]
            for m in range(8):
                group=[r for r in records if r['mode']==m and r['repeat']!=0]
                if len(group)!=5:
                    raise ValueError('missing timed rows')
                fields=('mvu','logits','attn','norm','rope','append','swiglu','emb')
                parts={f:median(r['c_'+f] for r in group) for f in fields}
                total=median(r['c_total'] for r in group)
                parts['other']=total-sum(parts.values())
                if parts['other']<0:
                    raise ValueError('check counter overlap')
                row=dict(prompt=group[0]['n_prompt'],mode=m,format=FORMATS[m],core_ms=total/1e5)
                for k,v in parts.items():
                    row[k+'_ms']=v/1e5
                    row[k+'_pct']=100*v/total
                rows.append(row)
    write_csv(out/'cycles_by_stage.csv',sorted(rows,key=lambda x:(x['prompt'],x['mode'])))
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    breakdown(p.parse_args().out)
