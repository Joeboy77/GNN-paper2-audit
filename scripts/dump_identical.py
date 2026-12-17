# Write source diffs of pairs whose model view is identical (default: full/bag).
import csv, difflib, json, sys
base, rq2, out = sys.argv[1], sys.argv[2], sys.argv[3]
col = sys.argv[4] if len(sys.argv) > 4 else "full_bag"
meta = {}
for split in ["train", "valid", "test"]:
    rows = [json.loads(l) for l in open(f"data/primevul/primevul_{split}_paired.jsonl")]
    for i, r in enumerate(rows):
        meta[(split, f"{i//2:05d}", r["target"])] = r
with open(out, "w") as fh:
    n = 0
    for r in csv.DictReader(open(rq2)):
        if r[col] != "1": continue
        n += 1
        k = r["pair"].lstrip("p")
        v, p = meta[(r["split"], k, 1)], meta[(r["split"], k, 0)]
        fh.write(f"\n{'='*90}\n#{n} {r['split']}_p{k}  {v['project']}  {v['cve']}  {v['cwe']}\n{v['commit_url']}\n")
        fh.write(f"same under seq: {r['full_seq']}   type-only: {r['full_type']}\n{'-'*90}\n")
        for line in difflib.unified_diff(v["func"].splitlines(), p["func"].splitlines(), "vulnerable", "patched", n=1, lineterm=""):
            fh.write(line + "\n")
print("wrote", n, "diffs to", out)
