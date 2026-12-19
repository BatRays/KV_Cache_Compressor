"""Build the optional single-thread numerical CPU control with native GCC."""
from inputs_v5 import cases,vm,ROOT,savecsv
from pathlib import Path
import argparse,subprocess,tempfile,statistics,json,platform

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=5)
    a=p.parse_args()
    if not 1 <= a.repeats <= 500:
        p.error("Choose between 1 and 500 repeats.")
    vm.check_inputs()
    hw=cases()
    a.out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as folder:
        rom=Path(folder)/'lut.bin'
        exe=Path(folder)/'cpu_v5'
        if platform.system()=='Windows':exe=exe.with_suffix('.exe')
        with rom.open('wb') as f:
            vm.Q['rope'].astype('<i2').tofile(f)
            for x in [vm.N.RSQRT_LUT,vm.N.EXP2_LUT,vm.N.SIGMOID_LUT]:
                x.astype('<i4').tofile(f)
        flags=['-O3','-march=native','-std=c++17']
        subprocess.run(['g++',*flags,str(Path(__file__).with_name('fixed_cpu.cpp')),'-o',str(exe)],check=True)
        env=dict(compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],flags=flags,
                 cpu=platform.processor(),machine=platform.machine(),threads=1)
        if Path("/proc/cpuinfo").exists():
            env["cpu"]=next(l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name"))
        (a.out/'environment.json').write_text(json.dumps(env,indent=2))
        payload=''.join(f"{n} {m} {a.repeats} "+' '.join(map(str,ids))+'\n' for n,(ids,_) in hw.items() for m in [0,2])
        r=subprocess.run([str(exe),str(ROOT/'weights/quant/model_image.bin'),str(rom)],
                         input=payload,capture_output=True,text=True,check=True)
    data=[]
    for line in r.stdout.splitlines():
        n,m,i,pre,dec,*tokens=map(int,line.split())
        ref=next(x for x in hw[n][1] if x['mode']==m)
        if tokens!=ref['tokens']:raise ValueError(f'{n}/{m} output differs from hardware, {tokens[:6]} vs {ref["tokens"][:6]}')
        data.append(dict(prompt=n,mode=m,repeat=i,warmup=int(i==0),prefill_ms=pre/1e6,decode_ms=dec/1e6,
                         host_ms=(pre+dec)/1e6,match=1,tokens=tokens))
    summary=[]
    for n in hw:
        for m in [0,2]:
            runs=[q for q in data if q['prompt']==n and q['mode']==m and not q['warmup']]
            if [r["repeat"] for r in runs] != list(range(1, a.repeats + 1)):
                raise ValueError(f"Incomplete fixed-point CPU batch for {n}/{m}")
            def med(k):return statistics.median(row[k] for row in runs)
            times=[r['host_ms'] for r in runs]
            fpga=statistics.median(q['host_run_ms'] for q in hw[n][1] if q['mode']==m and q['repeat']>0)
            summary.append(dict(prompt=n,mode=m,measured=a.repeats,median_ms=med('host_ms'),prefill_ms=med('prefill_ms'),
                decode_ms=med('decode_ms'),decode_tps=31000/med('decode_ms'),min_ms=min(times),max_ms=max(times),
                u55c_host_ms=fpga,fpga_time_over_cpu=fpga/med('host_ms')))
    savecsv(a.out/'fixed_runs.csv',data)
    savecsv(a.out/'fixed_summary.csv',summary)
    print(f"{len(data)} calls matched, {len(summary)} distinct prompt/format pairs.")
if __name__=='__main__':main()
