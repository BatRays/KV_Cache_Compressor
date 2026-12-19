"""Batch-one cached SimpleStories inference. No model compilation or file I/O in timings."""
from inputs_v5 import setup, cases, ROOT, MODEL, savecsv, vm
import os, json, statistics, time, platform, argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

class Llama:
    def __init__(self,device,dtype):
        self.device=device
        w=load_file(str(MODEL/'model.safetensors'),device='cpu')
        self.layers=[]
        def put(t):return t.to(device=device,dtype=dtype).contiguous()
        self.emb=put(w['model.embed_tokens.weight'])
        self.norm=put(w['model.norm.weight'])
        for i in range(4):
            def a(key):return w[f'model.layers.{i}.{key}.weight']
            def fused(*keys):return put(torch.cat([a(k) for k in keys],dim=0))
            self.layers.append((put(a('input_layernorm')),
               fused('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj'),put(a('self_attn.o_proj')),
               put(a('post_attention_layernorm')),fused('mlp.gate_proj','mlp.up_proj'),put(a('mlp.down_proj'))))
        angles=torch.arange(512,dtype=torch.float32)[:,None]*torch.tensor(vm.SS.rope_inv_freq())[None,:]
        angles=angles.repeat(1,2)[:,None,:]
        self.cos=put(angles.cos())
        self.sin=put(angles.sin())
        # Four layers, two tensors, two KV heads. Reserve a fixed capacity.
        self.cache=torch.empty((4,2,1,2,512,32),device=device,dtype=dtype)
        self.reserved=self.cache.numel()*self.cache.element_size()
    def step(self,ids,pos,logits=False):
        n=ids.shape[0]
        x=F.embedding(ids,self.emb)
        end=pos+n
        cos=self.cos[pos:end]
        sin=self.sin[pos:end]
        def rotate(t):
            return t*cos+torch.cat((-t[...,16:],t[...,:16]),dim=-1)*sin
        for i,(n1,qkv,o,n2,gu,dn) in enumerate(self.layers):
            h=F.rms_norm(x,(128,),n1,eps=1e-6)
            q,k,v=F.linear(h,qkv).view(n,8,32).split([4,2,2],dim=1)
            q=rotate(q).transpose(0,1).unsqueeze(0)
            keys,vals=self.cache[i].unbind(0)
            keys[:,:,pos:end].copy_(rotate(k).transpose(0,1).unsqueeze(0))
            vals[:,:,pos:end].copy_(v.transpose(0,1).unsqueeze(0))
            att=F.scaled_dot_product_attention(q,keys[:,:,:end],vals[:,:,:end],
                     is_causal=(n>1),dropout_p=0.0,enable_gqa=True)
            x=x+F.linear(att[0].transpose(0,1).reshape(n,128),o)
            gate,up=F.linear(F.rms_norm(x,(128,),n2,eps=1e-6),gu).chunk(2,dim=-1)
            x=x+F.linear(F.silu(gate)*up,dn)
        scores=F.linear(F.rms_norm(x[-1:],(128,),self.norm,eps=1e-6),self.emb)
        return scores[0] if logits else scores.argmax(-1)
    def decode(self,first,n):
        outs=[first]
        for i in range(31):
            outs.append(self.step(outs[-1],n+i))
        return torch.cat(outs)

def check(model):
    refs=json.loads((ROOT/'results/baseline_report.json').read_text())['prompts']
    hits=0
    for r in refs:
        x=torch.tensor(r['ids'],device=model.device)
        y=model.decode(model.step(x,0),len(x)).tolist()
        hits+=int(y==r['gen_cached'])
    print('Checkpoint test, full greedy matches',hits,'/',len(refs),flush=True)
    if hits!=len(refs) and model.device=='cpu':
        raise ValueError('CPU FP32 failed a supplied golden prompt. Inspect the software environment.')
    return hits

class Request:
    def __init__(self,model,ids,graph=False):
        self.model=model
        self.gpu=model.device=='cuda'
        self.x=torch.tensor(ids,device=model.device)
        self.n=len(ids)
        self.graph=graph
        if self.gpu:
            self.ev=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            for e in self.ev:e.record()
            torch.cuda.synchronize()
        if graph:
            if not self.gpu:raise ValueError('Graphs need CUDA')
            side=torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    gold=model.decode(model.step(self.x,0),self.n)
            torch.cuda.synchronize()
            self.a,self.b=torch.cuda.CUDAGraph(),torch.cuda.CUDAGraph()
            # Keep the first token and input alive across the two captured graphs.
            with torch.cuda.graph(self.a,stream=side):
                self.first=model.step(self.x,0)
            with torch.cuda.graph(self.b,stream=side):
                self.out=model.decode(self.first,self.n)
            torch.cuda.synchronize()
            trial=self.run()[-1]
            if trial!=gold.tolist():raise ValueError("Graph output differs from eager output")
    def run(self):
        if self.gpu:torch.cuda.synchronize()
        t0=time.perf_counter_ns()
        if self.gpu:self.ev[0].record()
        if self.graph:self.a.replay()
        else:first=self.model.step(self.x,0)
        if self.gpu:self.ev[1].record()
        else:t1=time.perf_counter_ns()
        if self.graph:
            self.b.replay()
            out=self.out
        else:out=self.model.decode(first,self.n)
        if self.gpu:
            self.ev[2].record()
            torch.cuda.synchronize()
        t2=time.perf_counter_ns()
        if self.gpu:
            a=self.ev[0].elapsed_time(self.ev[1])
            b=self.ev[1].elapsed_time(self.ev[2])
        else:a,b=(t1-t0)*1e-6,(t2-t1)*1e-6
        return a,b,(t2-t0)*1e-6,out.tolist()

def stats(label,n,group,kv,alloc):
    def med(k):return statistics.median(r[k] for r in group)
    ts=[r['host_ms'] for r in group]
    return dict(platform=label,prompt=n,measured=len(group),prefill_ms=med('prefill_ms'),
        decode_ms=med('decode_ms'),decode_tps=31000/med('decode_ms'),host_ms=med('host_ms'),
        min_ms=min(ts),max_ms=max(ts),host_output_tps=32000/med('host_ms'),
        live_kv_bytes=kv,reserved_kv_bytes=alloc)
def cpu_name():
    path=Path('/proc/cpuinfo')
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith('model name'):return line.split(':',1)[1].strip()
    return platform.processor() or os.environ.get('PROCESSOR_IDENTIFIER','unknown')

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--device',choices=['cpu','cuda','both'],default='cpu')
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--graph',action='store_true',help='Also time captured CUDA graphs. Will retain eager results on failure.')
    p.add_argument('--fp16',action='store_true',help='Add a GPU FP16 configuration')
    args=p.parse_args()
    if args.repeats<1 or args.threads<1:raise ValueError("Counts must be positive")
    setup()
    hw=cases()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    has_gpu=torch.cuda.is_available()
    device_info=dict(cpu=cpu_name(),os=platform.platform(),python=platform.python_version(),
        torch=str(torch.__version__),cpu_threads=torch.get_num_threads(),cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if has_gpu else None,model='SimpleStories-V2-1.25M',
        revision='2f445183fbfc45753adb1f9444f81bbdddde9b84',seed=421,golden_matches_out_of_8={},warnings=[])
    torch.manual_seed(421)
    detail=[]
    summary=[]
    def persist():
        (args.out/'environment.json').write_text(json.dumps(device_info,indent=2),encoding='utf8')
        if detail:savecsv(args.out/'platform_runs.csv',detail)
        savecsv(args.out/'comparison.csv',summary)
    for n,(ids,rows) in hw.items():
        for m in (0,2):
            r=[q for q in rows if q["mode"]==m and q['repeat']>0]
            g=[dict(host_ms=q["host_run_ms"],prefill_ms=q["c_prefill"]/100000,decode_ms=q["c_decode"]/100000) for q in r]
            summary.append(stats("U55C_A1" if m==0 else "U55C_A5",n,g,r[0]["kv_live_bytes"],r[0]["kv_phys_bytes"]))
    persist()
    devices=['cpu','cuda'] if args.device=='both' else [args.device]
    for device in devices:
        if device=='cuda' and not has_gpu:
            raise SystemExit('CUDA unavailable. CPU results, if requested, are saved. Check nvidia-smi and torch.version.cuda.')
        for dtype in ([torch.float32,torch.float16] if device=='cuda' and args.fp16 else [torch.float32]):
            model=Llama(device,dtype)
            tag=device+('_fp32' if dtype==torch.float32 else '_fp16')
            device_info['golden_matches_out_of_8'][tag]=check(model)
            for graph in ([False,True] if device=='cuda' and args.graph else [False]):
                label=tag+('_graph' if graph else '_eager')
                for n,(ids,rows) in hw.items():
                    try:
                        req=Request(model,ids,graph)
                    except Exception as e:
                        if not graph:raise
                        msg=f'{label} unavailable at {n}, {e}'
                        device_info['warnings'].append(msg)
                        print(msg,flush=True)
                        persist()
                        break
                    batch=[]
                    match=next(r['tokens'] for r in rows if r['mode']==0)
                    start_order=list(range(args.repeats+1))
                    for rep in start_order:
                        a,b,c,tokens=req.run()
                        if len(tokens)!=32 or (rep and tokens!=batch[0]['tokens']):raise ValueError("Inconsistent repeat")
                        batch.append(dict(platform=label,prompt=n,repeat=rep,warmup=int(rep==0),
                            prefill_ms=a,decode_ms=b,host_ms=c,match_a1=int(tokens==match),tokens=tokens))
                    detail+=batch
                    st=stats(label,n,batch[1:],model.reserved*(n+31)//512,model.reserved)
                    summary.append(st)
                    print(f"{label:19s} {n:3d} +32  median {st['host_ms']:9.3f} ms    decode {st['decode_tps']:8.1f} tok/s",flush=True)
                    persist()
                    del req
    print('Saved',args.out.resolve(),flush=True)

if __name__=='__main__':main()
