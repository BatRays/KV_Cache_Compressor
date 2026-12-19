"""Five-digit retrieval feasibility check. Adapted from kvc/tasks.py for 512 slots.
The baseline must pass before any accuracy differences can be interpreted.
"""
from quality import dataset,assets
from validate import write_csv
from v5_model import *
from concurrent.futures import ProcessPoolExecutor
import random, argparse, re

def prompts(tz):
    def ids(s):
        z=tz.encode(s,add_special_tokens=False).ids
        if 0 in z:
            raise ValueError("Unknown token: "+s)
        return z
    filler=ids("The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. ")
    for task in ['passkey','key_value']:
        for length in (128,256,448):
            for depth in (.1,.5,.9):
                for trial in range(10):
                    seed=2000*1000003+100003*(task=='key_value')+length*101+int(depth*10)*7+trial
                    rand=random.Random(seed)
                    if task=='passkey':
                        target=str(rand.randint(10000,99999))
                        intro=ids("Remember the secret number. ")
                        item=ids(f"The pass key is {target}. Remember it. {target} is the pass key. ")
                        question=ids("What is the pass key? The pass key is")
                        size=length-len(intro+item+question)
                        fillers=(filler*length)[:size]
                        cut=int(depth*size)
                        tokens=intro+fillers[:cut]+item+fillers[cut:]+question
                    else:
                        intro=ids("Here are the keys and their values. Remember them.")
                        # Fixed-width decimal tokens avoid unknown arrow and hex symbols.
                        size=len(ids("Key: 1234. Value: 12345."))
                        questionlen=len(ids("Key: 1234. Value:"))
                        count=(length-len(intro)-questionlen)//size
                        keys=rand.sample(range(1000,10000),count)
                        values=rand.sample(range(10000,100000),count)
                        j=min(int(depth*count),count-1)
                        target=str(values[j])
                        tokens=intro+sum([ids(f"Key: {k}. Value: {v}.") for k,v in zip(keys,values)],[])
                        tokens+=filler[:length-len(tokens)-questionlen]+ids(f"Key: {keys[j]}. Value:")
                    if len(tokens)!=length or len(ids(target))!=5:
                        raise ValueError("Unexpected tokenizer")
                    yield (task,length,depth,trial,target,tokens)

def test(args):
    task,n,depth,trial,target,tokens=args
    out,_=stream(0).generate(tokens,10,stop_eos=True)
    # This tokenizer has one token for each digit and inserts spaces on decode.
    s=''.join(str(x-17) if 17<=x<=26 else '_' for x in out)
    hit=re.search(r'(?<![0-9])[0-9]{5}(?![0-9])',s)
    pred=hit.group() if hit else ''
    return dict(task=task,length=n,depth=depth,trial=trial,expected=target,predicted=pred,match=int(pred==target),
                output_ids=' '.join(map(str,out)))

def run(data,out,workers):
    check_inputs()
    assets(data,False)
    tz,_=dataset(data,1)
    if [tz.token_to_id(str(i)) for i in range(10)]!=list(range(17,27)):
        raise ValueError("Digit mapping changed")
    queue=list(prompts(tz))
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,r in enumerate(pool.map(test,queue),1):
            rows.append(r)
            if i%30==0:
                print(i,r['task'],r['length'],sum(a['match'] for a in rows[-30:]),flush=True)
                write_csv(out/'retrieval_int16_trials.csv',rows)
    groups=[]
    for task in ('passkey','key_value'):
        for n in (128,256,448):
            group=[x for x in rows if x['task']==task and x['length']==n]
            success=sum(x['match'] for x in group)
            groups.append(dict(task=task,length=n,mode=0,success=success,cases=len(group),
                accuracy_pct=100*success/len(group),meets_60pct=success/len(group)>=.60))
    write_csv(out/'retrieval_int16.csv',groups)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    run(args.data,args.out,args.workers)
