"""Check the host storage calculation, compare algorithms and export paired estimates."""
from pathlib import Path
import argparse,csv,statistics
import numpy as np
from validate import write_csv

def get(out,stem):
    with (out/(stem+'.csv')).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def layout(m,n):
    # Source: u55c/host/host.cpp grouped_live_bytes(). Eight KV heads
    # (4 layers x 2) times bits per head divided by 8 bits/byte.
    tail=n%32
    sealed=n-tail
    if m in (6,7):
        bits=16 if m==6 else 8
        k=24*bits*sealed
        v=24*bits*n
        meta=48*(24*(sealed//32)+n)
    else:
        k=32*(16 if m==0 else 8 if m==2 else 4)*sealed
        v=32*(16 if m==0 else 4)*n
        meta=49*(sealed+n)
    open_keys=tail*32*16
    return dict(closed_key_bytes=k,open_key_bytes=open_keys,value_bytes=v,metadata_bytes=meta,
                total_bytes=k+v+meta+open_keys)
def run(out):
    hardware=get(out,'hardware_algorithms')
    quality=get(out,'quality_algorithms')
    modes=get(out,'hardware_modes')
    stats=get(out,'story_stats')
    breakdown=[]
    for row in modes:
        m=int(row['mode'])
        n=int(row['cache_positions'])
        parts=layout(m,n)
        if parts['total_bytes']!=int(row['live_bytes']):
            raise ValueError("Wrong cache accounting")
        breakdown.append(dict(prompt=row['prompt'],mode=m,positions=n,**parts))
    write_csv(out/'storage_by_component.csv',breakdown)
    summary=[]
    cases=sorted([r for r in stats if r['mode']=='0' and r['prefix']=='32'],key=lambda r:int(r['story']))
    ref={(int(r['story']),int(r['mode'])):r for r in stats if r['prefix']=='32'}
    idx=np.random.default_rng(421).integers(0,len(cases),(2000,len(cases)))
    counts=np.array([int(r['targets']) for r in cases])
    for a,m in enumerate([0,4,5,1,2,6,7,2,None],1):
        rows=[r for r in hardware if int(r['algorithm'])==a]
        q,=[r for r in quality if r['id']=='A'+str(a)]
        ratios=[float(r['core_ratio']) for r in rows]
        sizes=[]
        diffs=[]
        for r in cases:
            # The last token is a target. The last prediction uses n - 1 cached positions.
            n=int(r['targets'])+31
            selected=m if m is not None else int(r['a9_mode'])
            sizes.append(100*(1-layout(selected,n)['total_bytes']/layout(0,n)['total_bytes']))
            diffs.append(int(ref[int(r['story']),selected]['correct'])-int(r['correct']))
        lo,hi=np.percentile(100*np.array(diffs)[idx].sum(1)/counts[idx].sum(1),[2.5,97.5])
        summary.append(dict(id='A'+str(a),name=rows[0]['name'],
            board_selected_modes=' '.join('M'+x['mode'] for x in rows),
            board_mean_live_saved_pct=statistics.mean(float(r['saved_pct']) for r in rows),
            original_7_live_saved_pct=statistics.mean(float(r['saved_pct']) for r in rows[:7]),
            extension_3_live_saved_pct=statistics.mean(float(r['saved_pct']) for r in rows[7:]),
            at512_live_bytes=rows[-1]["live_bytes"],at512_core_ms=rows[-1]["core_ms"],
            at512_decode_tps=rows[-1]["decode_tps"],board_min_core_ratio=min(ratios),board_max_core_ratio=max(ratios),
            local_story_mean_live_saved_pct=statistics.mean(sizes),
            **{k:q[k] for k in ['selected_modes','scored_tokens','perplexity','delta_ppl_pct',
            'paired_low_pct','paired_high_pct','accuracy_pct','accuracy_delta_pp','agreement_int16_pct']},
            accuracy_delta_low_pp=lo,accuracy_delta_high_pp=hi))
    write_csv(out/'comparison.csv',summary)
    print('Verified all',len(breakdown),'hardware storage counts. Compared',len(cases),'stories.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
