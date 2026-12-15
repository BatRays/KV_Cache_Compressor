"""Controlled single-token name recall. This runs on CPU without a board."""
from inputs_v5 import setup, MODEL, vm, savecsv
from pathlib import Path
import random, json, argparse
import numpy as np
from tokenizers import Tokenizer
from quality import float_weights, route

NAMES=('lily','mia','sam','ben','tim')
LENGTHS=(32,64,128,256,448)
# Each length has six non-name contexts. All five names see each context.
ENDINGS=("the child's name was","the little child was named","the little child was called",
         "the name of the child was","the little child's name was","the child was named")
SENTENCES="""the sun was shining.
the sky was blue.
it was a warm day.
a bird sang.
it was fun.
the grass was green.
it was sunny.
the birds sang in a tree.
the little dog ran home.
the old tree was very tall.
there was a big park near the house.
a little bird sat on a branch.
two ducks swam in the pond.
the flowers were red and yellow.
a cat was sleeping on the grass.
there was a box full of toys.
a small puppy ran down the hill.
the wind blew softly.
a big blue ball was on the ground.
the dog was very happy.
it was a beautiful day in the park.
there were many trees and flowers.
a red kite flew high in the sky.
a bee landed on a flower.
the gate was open.
the dog jumped up and down.
the path went past the pond.
near the tree was a small brown box.
the water was cool.
the clouds moved slowly.
there was a little house in the woods.
it had a green door.
a rabbit went into the woods.
the cat woke up.
a leaf fell from a tree.
the sun came out again.
it was time to play.
the park was quiet.
the birds flew away.
a butterfly danced in the air.
there were little fish in the pond.
the red ball rolled across the grass.
a tiny frog was hiding in the leaves.
the leaves were bright green.
there was a little boat on the water.
a squirrel ran up the tree.
it looked like a very nice place.
there was a big brown bear in the woods.
a blue bird came to visit.
a little mouse looked out of a hole.
the dog barked.
a bird flew over the trees.
a white cloud was high in the sky.
everyone was happy.
the apples were sweet.
there was a red apple on the table.
the door was closed.
the sun was still shining.
the ducks were hungry.
it was a lovely day.
the little cat ran away.
the garden was full of flowers.
the wind was soft.
the sky was clear.
the air was warm.
the moon was round.""".splitlines()
def design(tok):
    def ids(text):
        x=tok.encode(text,add_special_tokens=False).ids
        if 0 in x:raise ValueError("Unknown token in "+text)
        return x
    choices=[ids(n) for n in NAMES]
    if not all(len(x)==1 for x in choices):raise ValueError("Name length changed")
    labels=[x[0] for x in choices]
    sentences=[(s,len(ids(s))) for s in SENTENCES]
    first="once upon a time, there was a little child named "
    nameslot=len(ids(first))
    out=[]
    for length in LENGTHS:
        controls=set()
        for story,ending in enumerate(ENDINGS):
            need=length-len(ids(first+NAMES[0]+". "+ending))
            pool=sentences.copy()
            random.Random(length*100+story+421).shuffle(pool)
            # Exact length with no truncated sentences and no repeated filler sentence.
            fits={0:[]}
            for s,n in pool:
                for k,tail in list(fits.items()):
                    if k+n<=need:fits.setdefault(k+n,tail+[s])
                if need in fits:break
            if need not in fits: raise ValueError((length,story,need))
            suffix=". "+" ".join(fits[need])+" "+ending
            ref=None
            for name,y in zip(NAMES,labels):
                text=first+name+suffix
                x=ids(text)
                masked=tuple(x[:nameslot]+x[nameslot+1:])
                if len(x)!=length or x[nameslot]!=y or set(masked).intersection(labels) or (ref is not None and ref!=masked):
                    raise ValueError(text)
                ref=masked
                m9,tag=route(text,len(x))
                out.append(dict(length=length,frame=story,ending=ending,name=name,target=y,
                                name_index=nameslot,ids=x,text=text,a9_mode=m9,route=tag))
            controls.add(ref)
        if len(controls)!=6:raise ValueError("Duplicate frame")
    return out,labels

def fp_last(ids,model):
    model.reset()
    for i,t in enumerate(ids):
        result=model.step(t,want_logits=i==len(ids)-1)
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    setup()
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    prompts,labels=design(tok)
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    text = ",\n".join(json.dumps(p) for p in prompts)
    (out / "prompts.json").write_text("[\n" + text + "\n]\n", encoding="utf-8")
    fp=vm.SS.FloatModel(float_weights(MODEL))
    rows=[]
    # Baselines first. All other formats are exploratory if INT16 recall is poor.
    with (out/'name_modes.jsonl').open('w',encoding='utf8') as stream:
        for mode in (-1,0,2,5,1,3,4,6,7):
            for i,p in enumerate(prompts):
                x=p['ids']
                z=fp_last(x,fp) if mode==-1 else vm.FX.logits_to_float(vm.fixed(x,mode)[-1])
                z=np.asarray(z,dtype=np.float64)
                if z.shape!=(4019,) or not np.isfinite(z).all():raise ValueError((z.shape,mode))
                pred=int(np.argmax(z))
                y=p["target"]
                prob=np.exp(z-z.max())
                best=labels[int(np.argmax(z[labels]))]
                r=dict(case=i,length=p["length"],frame=p['frame'],name=p['name'],mode=mode,
                     target=y,predicted=pred,token=tok.decode([pred],skip_special_tokens=False),
                     correct=int(pred==y),choice_correct=int(best==y),choice=NAMES[labels.index(best)],
                     probability=float(prob[y]/prob.sum()),rank=1+int((z>z[y]).sum()))
                stream.write(json.dumps(r)+'\n')
                rows.append(r)
                if i%30==29:
                    stream.flush()
                    print(f"mode {mode:2d}, {p['length']:3d} tokens, exact {sum(a['correct'] for a in rows[-30:])}/30",flush=True)
    from followups import summarize_names
    trials, summary = summarize_names(prompts, rows)
    savecsv(out / "name_trials.csv", trials)
    savecsv(out / "name_summary.csv", summary)
    for row in summary:
        if row["length"] == "all":
            print(row["algorithm"], row["hits"], "/150 exact,", row["five_choice_pct"], "% five-choice")
if __name__=='__main__':main()
