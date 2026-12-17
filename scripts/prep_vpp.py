# Write VulnPatchPairs (Risse & Bohme, USENIX Security 2024) as C files: <split>_p<pair>_<target>.c
import json, os, sys
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True); n = same = 0
for split, f in [("train", "Train"), ("valid", "Valid"), ("test", "Test")]:
    d = json.load(open(f"{src}/VulnPatchPairs-{f}.json"))
    for k in d["vulnerable_func"]:
        v, p = d["vulnerable_func"][k], d["patched_func"][k]
        same += v == p
        for t, code in ((1, v), (0, p)):
            with open(os.path.join(out, f"{split}_p{int(k):05d}_{t}.c"), "w") as fh: fh.write(code)
            n += 1
print("wrote", n, "files;", same, "pairs have identical vulnerable and patched text")
