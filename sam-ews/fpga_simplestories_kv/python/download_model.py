"""Download SimpleStories/SimpleStories-V2-1.25M and record revision + checksums."""
import hashlib, json, os, sys
from huggingface_hub import snapshot_download, HfApi

REPO = "SimpleStories/SimpleStories-V2-1.25M"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "weights", "hf_model")

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def main():
    info = HfApi().model_info(REPO)
    rev = info.sha
    path = snapshot_download(REPO, revision=rev, local_dir=DEST)
    files = {}
    for fn in sorted(os.listdir(path)):
        fp = os.path.join(path, fn)
        if os.path.isfile(fp):
            files[fn] = {"bytes": os.path.getsize(fp), "sha256": sha256(fp)}
    manifest = {"repo": REPO, "revision": rev, "files": files}
    with open(os.path.join(ROOT, "weights", "model_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
