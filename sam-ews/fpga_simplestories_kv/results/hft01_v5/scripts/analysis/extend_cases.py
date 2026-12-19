"""Create longer *input plans*. Produces no FPGA measurements."""
from quality import route
from v5_model import *
from concurrent.futures import ProcessPoolExecutor
import argparse

def compute(task):
    n,ids,m=task
    expected,_=stream(m).generate(ids,32)
    prediction=fixed(ids+expected[:-1],m)[n-1:].argmax(1).tolist()
    if prediction!=expected:
        raise ValueError("Streaming and parallel predictions disagree")
    return n,m,expected

def make(out,workers):
    check_inputs()
    prompts=json.loads((PROJECT/'results/baseline_report.json').read_text())['prompts']
    prior=json.loads((PROJECT/'test_vectors/u55c_v5_cases.json').read_text())
    cases={}
    for length in [225,353,481]:
        idx=[4,5,6,7]+[5,6,7,6]*((length-33)//32)
        ids=sum([prompts[i]['ids'] for i in idx],[])
        if len(ids)!=length or ids[:129]!=prior['p129']['ids']:
            raise ValueError("Wrong input sequence")
        mode,why=route('\n'.join(prompts[i]['text'] for i in idx),len(ids))
        cases[str(length)]=dict(ids=ids,gen=32,blocks=idx,expected={},
                    selection={'8':dict(mode=2,route='universal'),'9':dict(mode=mode,route=why)})
    tasks=[(int(n),c['ids'],mode) for n,c in cases.items() for mode in range(8)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for length,m,tokens in pool.map(compute,tasks):
            cases[str(length)]['expected'][str(m)]=tokens
            print("Verified input reference",length,m,flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(cases,indent=1)+'\n',encoding="utf-8")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    make(args.out,args.workers)
