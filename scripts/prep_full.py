# Write every PrimeVul v0.1 function as one C file: <split>_<index>_<target>.c
import json, os, sys
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True); n = 0
for split in ["train", "valid", "test"]:
    for i, l in enumerate(open(f"{src}/primevul_{split}.jsonl")):
        r = json.loads(l)
        with open(os.path.join(out, f"{split}_{i:06d}_{r['target']}.c"), "w") as f: f.write(r["func"])
        n += 1
print("wrote", n, "files")
