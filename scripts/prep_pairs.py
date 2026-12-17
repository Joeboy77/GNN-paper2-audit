# Write PrimeVul paired functions as one C file each: <split>_p<pair>_<target>.c
import json, os, sys
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
n = 0
for split in ["train", "valid", "test"]:
    rows = [json.loads(l) for l in open(f"{src}/primevul_{split}_paired.jsonl")]
    for i, r in enumerate(rows):
        name = f"{split}_p{i//2:05d}_{r['target']}.c"
        with open(os.path.join(out, name), "w") as f:
            f.write(r["func"])
        n += 1
print("wrote", n, "files to", out)
