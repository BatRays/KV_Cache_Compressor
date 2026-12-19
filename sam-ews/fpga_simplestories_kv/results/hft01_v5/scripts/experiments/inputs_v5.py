"""Source data checks for the V5 follow-up."""
import os, sys, json, hashlib, csv, urllib.request, tempfile, zipfile
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
ROOT=Path(os.getenv("V5_PROJECT",Path(__file__).resolve().parents[4])).resolve()
RPT=ROOT/"results/hft01_v5"
if not (RPT/"scripts/analysis/v5_model.py").is_file():
    raise SystemExit("Run from the repository root on sam-ews or set V5_PROJECT to the full path of sam-ews/fpga_simplestories_kv.")
os.environ["V5_REPO"]=str(ROOT.parent)
sys.path.insert(0,str(RPT/"scripts/analysis"))
import v5_model as vm
MODEL=Path(os.getenv("V5_ASSETS",Path.home()/".ie421-v5-model")).resolve()
MANIFEST=json.loads((ROOT/"weights/model_manifest.json").read_text())
HASHES={"model.safetensors":"4d7b846d32e636c70ed3a342ec53775d10d56b404c357865a75eb2dce0b78f94",
        "tokenizer.json":"01b6553da99789d461cec48eed624684a803f259a5177616a67f7391700acf51"}
def setup():
    vm.check_inputs()
    MODEL.mkdir(exist_ok=True,parents=True)
    for f,h in HASHES.items():
        dst=MODEL/f
        if not dst.exists():
            src=ROOT/"weights/hf_model"/f
            if src.is_file():
                data=src.read_bytes()
            else:
                u="https://huggingface.co/SimpleStories/SimpleStories-V2-1.25M/resolve/2f445183fbfc45753adb1f9444f81bbdddde9b84/"+f
                print("Fetching",f,flush=True)
                with urllib.request.urlopen(u,timeout=90) as response:
                    data=response.read()
            if hashlib.sha256(data).hexdigest()!=h:
                raise ValueError(f"Unexpected {f} from source")
            with tempfile.NamedTemporaryFile(dir=MODEL,delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(dst)
        if vm.digest(dst)!=h or MANIFEST["files"][f]["sha256"]!=h:
            raise ValueError(f"Check model version for {dst}")
def savecsv(path,rows):
    rows=list(rows)
    if not rows: raise ValueError("No rows for "+str(path))
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def cases():
    import ie421_v5
    ie421_v5.analyze(RPT)  # validates clocks, inputs and archived V5 outputs
    records={}
    for archive in vm.ARCHIVES:
        with zipfile.ZipFile(archive) as z:
            for name,c in json.loads(z.read("manifest.json"))["cases"].items():
                k="p"+name if name.isdigit() else name
                rows=[json.loads(s) for s in z.read(f"host-output/{k}.stdout").splitlines()]
                if len(rows)!=48 or c["gen"]!=32: raise ValueError(k)
                for mode in range(8):
                    batch=[r for r in rows if r["mode"]==mode]
                    if sorted(r['repeat'] for r in batch)!=list(range(6)) or any(
                        r["tokens"]!=c["expected"][str(mode)] or r["n_out"]!=32 or r["status"] or
                        not r["magic_ok"] or r["n_prompt"]!=len(c['ids']) for r in batch):
                        raise ValueError(f"Unexpected board record {k}/{mode}")
                records[len(c["ids"])]=(c['ids'],rows)
    if sorted(records)!=[9,32,33,64,65,128,129,225,353,481]: raise ValueError("Missing prompts")
    return dict(sorted(records.items()))
