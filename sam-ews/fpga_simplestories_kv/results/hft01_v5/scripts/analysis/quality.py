"""Evaluate V5 on disjoint SimpleStories test records. No XRT or PyTorch needed."""
from v5_model import *
from validate import write_csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import argparse, re, csv
from urllib.request import urlopen
from shutil import copyfileobj

DSET="https://huggingface.co/datasets/SimpleStories/SimpleStories/resolve/e63b8adc3b1a1bdc7cac5b500d150b71346b0628/data/test-00000-of-00001.parquet"
TEST_HASH="24a513732fd6c1158e33a6130e3977749ae13d583948e5a2198ed53235e29bec"
def assets(folder,full=True):
    folder.mkdir(exist_ok=True,parents=True)
    manifest=json.loads((PROJECT/"weights/model_manifest.json").read_text())
    url="https://huggingface.co/"+manifest["repo"]+"/resolve/"+manifest["revision"]+"/"
    urls={"test.parquet":(DSET,TEST_HASH)}
    for f in ["tokenizer.json"]+(["model.safetensors"] if full else []):
        urls[f]=(url+f,manifest["files"][f]["sha256"])
    for fname,(u,want) in urls.items():
        f=folder/fname
        if not f.exists():
            print("Downloading",fname,flush=True)
            with urlopen(u,timeout=180) as src, f.with_suffix(".part").open("wb") as dest:
                copyfileobj(src,dest)
            if digest(f.with_suffix(".part"))!=want:
                raise ValueError("Unexpected download for "+fname)
            f.with_suffix(".part").replace(f)
        if digest(f)!=want:
            raise ValueError("Wrong checksum for "+str(f))

def dataset(folder,count):
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq
    tz=Tokenizer.from_file(str(folder/"tokenizer.json"))
    stories=next(pq.ParquetFile(folder/"test.parquet").iter_batches(batch_size=count,columns=["story"])).column(0).to_pylist()
    if len(stories)!=count:
        raise ValueError("Fewer stories available than requested")
    return tz,stories

@lru_cache(None)
def policies():
    paths=[REPO/"results"/name for name in ["final_algorithm.json","dynamic_algorithm.json"]]
    a,b=[json.loads(path.read_text()) for path in paths]
    if a['recommendation']!='universal' or a['universal']['config']['name']!=FORMATS[2]:
        raise ValueError("Expected the original A8 policy")
    return b["detector"]

def route(text,ntok):
    # Same features and order as algorithms/alg9_dynamic_context_aware.py.
    # Only the visible prefix is passed to this function. A8 is always mode 2.
    d=policies()
    th=d["thresholds"]
    parts=[s.strip() for s in re.split(r"[.\n]",text) if len(s.strip())>10]
    rep=0 if not parts else 1-len(set(parts))/len(parts)
    n=max(1,len(text))
    if sum(c.isdigit() for c in text)/n>th["t_num"]:
        name="numeric"
    elif rep>th["t_rep"]:
        name="retrieval"
    elif sum(c in "{}()[];=_:#<>" for c in text)/n>th["t_code"]:
        name="code"
    elif ntok>=th["t_long"]:
        name="long_docs"
    else:
        name="short_prose"
    return FORMATS.index(d["policy"][name]),name

@lru_cache(None)
def float_weights(path):
    from safetensors.numpy import load_file
    return {k:v.astype(np.float32) for k,v in load_file(str(path/"model.safetensors")).items()}

def logp(logits):
    x=logits.astype(np.float64)
    x-=x.max(1,keepdims=True)
    return x-np.log(np.exp(x).sum(1,keepdims=True))

def story(data):
    idx,ids,selector,reason,folder=data
    n=len(ids)
    target=np.asarray(ids[1:])
    results,rec=[],[]
    base=logp(FX.logits_to_float(fixed(ids,0)[:-1]))
    bp=np.exp(base)
    choice=base.argmax(1)
    fp=SS.FloatModel(float_weights(folder))
    fplog=logp(np.stack([fp.step(i) for i in ids[:-1]]))
    fpchoice=fplog.argmax(1)
    for mode in [-1]+list(range(8)):
        errs=[]
        if mode<0:
            lp=fplog
        else:
            lp=logp(FX.logits_to_float(fixed(ids,mode,errs)[:-1]))
        for layer,kind,ss,sr,num,cos,count in errs:
            rec.append(dict(story=idx,mode=mode,layer=layer,kind=kind,sq_error=ss,sq_ref=sr,elements=num,cos_sum=cos,cos_count=count))
        pred=lp.argmax(1)
        nll=-lp[np.arange(n-1),target]
        kl=(bp*(base-lp)).sum(1)
        for start in (1,32):
            # With a 32-token prefix, logits at index 31 predict token 33.
            take=slice(start-1,None)
            r=dict(story=idx,mode=mode,prefix=start,targets=n-start,nll=float(nll[take].sum()),
                correct=int((pred==target)[take].sum()),agree=int((pred==choice)[take].sum()),
                agree_fp=int((pred==fpchoice)[take].sum()),kl_sum=float(kl[take].sum()),
                a9_mode=selector,a9_route=reason)
            results.append(r)
    return results,rec

def aggregate(rows,recs,out):
    ids=sorted(set(r['story'] for r in rows))
    dist=np.random.default_rng(421).integers(0,len(ids),(2000,len(ids)))
    def table(prefix,algs):
        group={}
        for r in rows:
            if r["prefix"]==prefix:
                group[r["story"],r["mode"]]=r
        def tot(x,k):
            return np.array([r[k] for r in x],dtype=float)
        base=[group[i,0] for i in ids]
        ns=tot(base,"targets")
        den=ns.sum()
        result=[]
        for label,mode in algs:
            block=[group[i,mode if mode is not None else group[i,0]['a9_mode']] for i in ids]
            d=tot(block,'nll')-tot(base,'nll')
            boot=100*np.expm1(d[dist].sum(1)/ns[dist].sum(1))
            lo,hi=np.percentile(boot,[2.5,97.5])
            result.append(dict(id=label,format=FORMATS[mode] if mode is not None and mode>=0 else ('FP32' if mode==-1 else 'A9 policy'),
                stories=len(ids),prefix_tokens=prefix,scored_tokens=int(den),
                perplexity=np.exp(tot(block,'nll').sum()/den),delta_ppl_pct=100*np.expm1(d.sum()/den),
                paired_low_pct=lo,paired_high_pct=hi,
                accuracy_pct=100*tot(block,'correct').sum()/den,
                accuracy_delta_pp=100*(tot(block,'correct').sum()-tot(base,'correct').sum())/den,
                agreement_int16_pct=100*tot(block,'agree').sum()/den,
                agreement_fp32_pct=100*tot(block,'agree_fp').sum()/den,
                kl_from_int16=tot(block,'kl_sum').sum()/den,
                selected_modes=' '.join(str(i)+'='+str(sum(r['mode']==i for r in block)) for i in sorted(set(r['mode'] for r in block)))))
        return result
    full=table(1,[("FP32",-1)]+[(f'M{i}',i) for i in range(8)])
    alg=table(32,[("FP32",-1)]+[(f'A{i}',m) for i,m in enumerate((*FIXED,2,None),1)])
    write_csv(out/'quality_modes.csv',full)
    write_csv(out/'quality_algorithms.csv',alg)
    write_csv(out/'story_stats.csv',rows)
    write_csv(out/'cache_story_stats.csv',recs)
    layerstats=[]
    for mode in range(8):
        for layer in ['all',0,1,2,3]:
            for kind in ['K','V']:
                b=[r for r in recs if r['mode']==mode and (layer=='all' or r['layer']==layer) and r['kind']==kind]
                def total(col):
                    return sum(r[col] for r in b)
                frac=N.F_K if kind=="K" else N.F_V
                layerstats.append(dict(mode=mode,format=FORMATS[mode],layer=layer,kind=kind,
                    elements=total('elements'),mse=total('sq_error')/total('elements')/2**(2*frac),
                    relative_rms_pct=100*np.sqrt(total('sq_error')/total('sq_ref')),
                    cosine=total('cos_sum')/total('cos_count'),nonzero_vectors=total('cos_count')))
    write_csv(out/'reconstruction.csv',layerstats)
    for r in alg:
        print(r['id'],f"PPL {r['perplexity']:.4f}, delta {r['delta_ppl_pct']:.3f}%, accuracy {r['accuracy_pct']:.3f}%",r['selected_modes'],flush=True)

def run(folder,out,n,workers):
    check_inputs()
    assets(folder)
    tz,stories=dataset(folder,n)
    tasks=[]
    for idx,text in enumerate(stories):
        enc=tz.encode(text,add_special_tokens=False)
        ids=enc.ids[:256]
        if len(ids)<=32:
            raise ValueError(f"Story {idx} too short")
        selected,name=route(text[:enc.offsets[31][1]],32)
        tasks.append((idx,ids,selected,name,folder))
    rows,recs=[],[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(stats,cache) in enumerate(pool.map(story,tasks),1):
            rows.extend(stats)
            recs.extend(cache)
            if i%10==0 or i==1:
                print(f"Scored {i}/{n} stories",flush=True)
    aggregate(rows,recs,out)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--stories',type=int,default=100)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    run(args.data.resolve(),args.out,args.stories,args.workers)
