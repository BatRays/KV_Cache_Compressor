"""Recheck the raw board archive and validate the local V5 model against it."""
from v5_model import *
from zipfile import ZipFile
import csv
import ie421_v5
import argparse

def write_csv(f,rows):
    f.parent.mkdir(exist_ok=True,parents=True)
    with f.open("w",newline="",encoding="utf-8") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def validate(out):
    check_inputs()
    modes,algos=ie421_v5.analyze(RAW.parent)
    logs=[]
    refs=json.loads((PROJECT/"test_vectors/u55c_v5_cases.json").read_text())
    # The long plan lives in the archived manifest. Recompute it from the
    # source prompt blocks in extend_cases.py when checking the full pipeline.
    with ZipFile(LONG) as extension:
        refs.update(json.loads(extension.read("manifest.json"))["cases"])
    for archive in ARCHIVES:
      with ZipFile(archive) as z:
        cases=json.loads(z.read("manifest.json"))["cases"]
        for name,case in cases.items():
            ref=refs[name]
            for key in ("ids","gen","expected","selection","blocks"):
                if ref[key]!=case[key]:
                    raise ValueError(f"{key} changed in {name}")
            name="p"+name if name.isdigit() else name
            rows=[json.loads(s) for s in z.read("host-output/"+name+".stdout").splitlines()]
            for mode in range(8):
                group=[r for r in rows if r["mode"]==mode]
                expected=group[0]["tokens"]
                n=len(case["ids"])
                # Causal replay. All 32 next-token decisions must agree, so by
                # induction this also checks the complete greedy rollout.
                outputs=fixed(case["ids"]+expected[:-1],mode)[n-1:].argmax(1).tolist()
                if len(group)!=6 or not all(outputs==r["tokens"] for r in group):
                    raise ValueError(f"Mismatch at {name} mode {mode}")
                logs.append(dict(prompt=n,mode=mode,matching_calls=len(group),output_ids_per_call=len(outputs),archive=archive.name,case=name))
            print("Matched all eight modes at",name,flush=True)
    ids=np.random.default_rng(421).integers(0,4019,97)
    for mode in range(8):
        ref=stream(mode)
        serial=np.stack([ref.step(k)[1] for k in ids])
        np.testing.assert_array_equal(fixed(ids,mode),serial)
    write_csv(out/'board_validation.csv',logs)
    write_csv(out/'hardware_modes.csv',modes)
    write_csv(out/'hardware_algorithms.csv',algos)
    print('All 480 recorded calls matched. All 8 x 97 logit vectors matched streaming evaluation.')
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    validate(p.parse_args().out)
