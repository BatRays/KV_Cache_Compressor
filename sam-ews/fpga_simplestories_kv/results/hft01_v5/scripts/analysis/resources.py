"""Read the V5 system diagram's routed counts. No Vivado or board required."""
from v5_model import *
from validate import write_csv
import argparse
def run(out):
    xcl=PROJECT/'u55c/prebuilt/ss_llm_grouped_v5_100mhz.xclbin'
    if digest(xcl)!=XHASH:
        raise ValueError("Verified V5 XCLBIN required")
    raw=xcl.read_bytes()
    k=raw.index(b'"system_diagram_metadata"')
    j=raw.rfind(b'{',0,k)
    obj=json.JSONDecoder().raw_decode(raw[j:].decode('utf-8',errors='replace'))[0]['system_diagram_metadata']
    regions=obj['xclbin']['platform']
    rows=[]
    for key in ['dynamic_used','static_used']:
        record,=regions[key]
        if record['design_state']!='routed':
            raise ValueError("Expected routed design")
        rows.append(dict(region=key,**record))
    write_csv(out/'resources.csv',rows)
    print('Routed resource counts:',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
