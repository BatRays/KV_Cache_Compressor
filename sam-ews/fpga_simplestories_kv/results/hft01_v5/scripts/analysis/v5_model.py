"""Grouped V5 cache and batched, causal evaluation. Use with the sam-ews checkout.
No edits to the source checkout. All modes use the hardware's 32-row key groups.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import sys, hashlib, json
import numpy as np

BASE = Path(__file__).resolve().parents[2]
REPO = Path(os.environ.get("V5_REPO",BASE.parent.parent.parent)).resolve()
PROJECT = REPO/"fpga_simplestories_kv"
sys.path.insert(0,str(PROJECT/"python"))
if not (PROJECT/"python/pca_cache.py").exists():
    raise SystemExit("Start from the root of the sam-ews checkout or set V5_REPO.")
import fixed_point_reference as FX
import numerics as N
import pca_cache as PC
import ssmodel as SS

RAW = BASE/"IE421_HFT01_V5_Raw.zip"
LONG = BASE/"IE421_HFT01_V5_Long_Raw.zip"
ARCHIVES = (RAW,LONG)
FORMATS=("int16","k4v4_sym_pow2","k8v4_asym_pow2","k4v4_asym_pow2",
         "k4v4_sym_exact","k4v4_asym_exact","pca24_k16v16","pca24_k8v8")
FIXED=(0,4,5,1,2,6,7)
XHASH="a796feefa5b208588db355310dd65483e8c0358b0aa6b70f5ab855f201f5f439"
def digest(p):
    raw=Path(p).read_bytes()
    # Git on Windows may have checked the text-form hex ROM out as CRLF.
    if Path(p).suffix==".hex":
        raw=raw.replace(b"\r\n",b"\n")
    return hashlib.sha256(raw).hexdigest()

def check_inputs():
    for path,expected in [(RAW,"50836625f3de89af129eceeb681ff62f30846629e6dfd643c789e60b38621e17"),
        (LONG,"982a48f912f6f6830e576313e4a71653d003d02345e0f1b61ec40ecc5fe07393"),
        (PROJECT/"weights/quant/model_image.bin","33eede80d46e71d2037cf6ae8ebb9203d8224aa26cc0e9e190766c4a9b02a507"),
        (PROJECT/"weights/quant/quant.npz","405525aa149d1871b5fb06108b30024b52b3e14a93c6cdb34e8029801ec870b7"),
        (PC.ROM,"c0dfbdb6db2f63489d229532370cb31caacb65f088f0cf9ae4f0ab0be16f8ad8")]:
        if digest(path)!=expected:
            raise ValueError(f"Input differs from verified sam-ews V5, check {path.name}")

Q=FX.load_quant()
BASIS=PC.load_basis()
def codec(x,mode,is_key):
    """Process one or more full groups [...,32]. No rounding for open keys."""
    if mode==0:
        return x.copy()
    if mode not in range(1,6):
        raise ValueError(mode)
    symmetric=mode in (1,4)
    limit=7 if symmetric else (255 if mode==2 and is_key else 15)
    lo,hi=x.min(-1,keepdims=True),x.max(-1,keepdims=True)
    span=np.maximum(-lo,hi) if symmetric else hi-lo
    if mode in (4,5):
        scale=(span.astype(np.float32)/np.float32(limit))
        scale[span==0]=1
        xx=x.astype(np.float32)
    else:
        # Smallest nonnegative shift s with limit * 2**s >= span.
        scale=(1<<np.searchsorted(limit << np.arange(14),span))
        xx=x
    center=-limit if symmetric else np.rint(lo.astype(xx.dtype)/scale)
    code=np.clip(np.rint(xx/scale)-center,0,2*limit if symmetric else limit)
    return np.clip(np.rint((code+center)*scale),-32768,32767).astype(np.int64)

def reconstruct(k,v,layer,mode):
    """Inputs [T,2,32]. Return keys as of end of prefix and reconstructed values."""
    sealed=len(k)//32*32
    kh=k.copy()
    if mode<6:
        if sealed:
            tile=k[:sealed].reshape(-1,32,2,32).transpose(0,2,3,1)
            kh[:sealed]=codec(tile,mode,True).transpose(0,3,1,2).reshape(-1,2,32)
        return kh,codec(v,mode,False)
    vh=np.empty_like(v)
    for h in range(2):
        vh[:,h]=PC.quantized_projection(v[:,h],BASIS[layer,h,1],mode,1,13)
        for j in range(0,sealed,32):
            kh[j:j+32,h]=PC.quantized_projection(k[j:j+32,h],BASIS[layer,h,0],mode,0,10)
    return kh,vh

class ScalarHistory:
    """Streaming interface for the original FixedModel, including open keys."""
    def __init__(self,mode):
        self.mode=mode
        self.k=np.zeros((4,512,2,32),np.int64)
        self.v=np.empty_like(self.k)
        self.pos=[0]*4
    def update_layer(self,l,k,v):
        i=self.pos[l]
        self.k[l,i]=k
        self.v[l,i]=codec(v,self.mode,False)
        if (i+1)%32==0:
            tile=self.k[l,i-31:i+1]
            tile[:]=codec(tile.transpose(1,2,0),self.mode,True).transpose(2,0,1)
        self.pos[l]+=1
        return self.k[l,:i+1].swapaxes(0,1),self.v[l,:i+1].swapaxes(0,1)

def stream(mode):
    cache=(lambda: PC.BoardPCACache(mode,BASIS)) if mode>=6 else (lambda: ScalarHistory(mode))
    return FX.FixedModel(Q=Q,cache_factory=cache)

# Matrix products of signed 8-bit weights and signed 16-bit activations have
# integer sums far below 2**53. Binary64 BLAS therefore returns exact integers.
W={name:w.astype(np.float64).T.copy() for name,w in Q.items()
   if name+'_M' in Q and w.ndim==2}
def linear(x,name):
    acc=(x.astype(np.float64) @ W[name]).astype(np.int64)
    shift=Q[name+'_S']
    res=(acc*Q[name+'_M']+(np.int64(1) << (shift-1))) >> shift
    return N.sat(res,32 if name=='emb' else 16)

def norm(x,g,frac):
    ms=(np.sum(x*x,axis=1,keepdims=True)>>7)+N.EPS_INT
    shift=np.frexp(ms.astype(np.float64))[1].astype(np.int64)-1
    q=shift>>1
    lut=N.RSQRT_LUT[((ms<<9)>>(q*2))-512]
    s=15+q+N.F_GAMMA-frac
    return N.sat((x*lut*g+(np.int64(1)<<(s-1)))>>s,16)

def fixed(ids,mode,errors=None):
    """Teacher forcing. At query i, see only positions 0..i. A 32-key tile
    is compressed for the first time at its last query, never retroactively."""
    n=len(ids)
    if not 1<=n<=512:
        raise ValueError(n)
    pos=np.arange(n)
    future=pos[:,None]<pos[None,:]
    opened=(pos[:,None]//32==pos[None,:]//32)&((pos[:,None]%32)!=31)&(~future)
    ids=np.asarray(ids,np.int64)
    s=Q["emb_S"][ids,None]
    x=N.sat((Q["emb"][ids]*Q["emb_M"][ids,None]+(np.int64(1)<<(s-1)))>>s,16)
    rot=Q["rope"][:n].transpose(0,2,1)[:,:,None,:]
    for l in range(4):
        tag='L'+str(l)+'_'
        z=linear(norm(x,Q[tag+'g1'],N.F_H),tag+'qkv').reshape(n,8,32)
        q=N.rope_fx(z[:,:4],rot)
        k=N.rope_fx(z[:,4:6],rot)
        v=z[:,6:]
        kh,vh=reconstruct(k,v,l,mode)
        if errors is not None:
            for kind,raw,rec in [('K',k,kh),('V',v,vh)]:
                # The K error is measured on closed groups only, so the raw
                # uncompressed tail cannot dilute codec errors.
                length=(n//32)*32 if kind=='K' else n
                raw,rec=raw[:length].reshape(-1,32),rec[:length].reshape(-1,32)
                aa=(raw**2).sum(1)
                bb=(rec**2).sum(1)
                ab=(raw*rec).sum(1)
                valid=(aa>0)&(bb>0)
                errors.append((l,kind,int(((raw-rec)**2).sum()),int(aa.sum()),raw.size,
                               float((ab[valid]/np.sqrt(aa[valid].astype(float)*bb[valid])).sum()),int(valid.sum())))
        a=np.empty_like(q)
        for h in range(4):
            j=h//2
            score=q[:,h]@kh[:,j].T
            if mode:
                score[opened]=(q[:,h]@k[:,j].T)[opened]
            score=N.rshift_round(score*N.MS,N.SS)
            score[future]=-(1<<40)
            pr=N.exp2_neg_fx(score.max(1,keepdims=True)-score)
            inv=(1<<N.INV_SHIFT)//pr.sum(1,keepdims=True)
            a[:,h]=N.sat(N.rshift_round((pr@vh[:,j])*inv,N.INV_SHIFT),16)
        x=N.sat(x+linear(a.reshape(n,128),tag+'o'),16)
        gu=linear(norm(x,Q[tag+'g2'],N.F_H),tag+'gu')
        a=np.zeros((n,N.D_FF_PAD),np.int64)
        a[:,:N.D_FF]=N.swiglu_fx(gu[:,:N.D_FF],gu[:,N.D_FF:])
        x=N.sat(x+linear(a,tag+'d'),16)
    return linear(norm(x,Q['gf'],N.F_HF),'emb')
