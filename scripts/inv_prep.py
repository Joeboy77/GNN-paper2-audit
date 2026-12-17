# Apply Risse & Bohme's semantics-preserving transformations (USENIX 2024 repo, VulnPatchPairs version)
# to every usable VulnPatchPairs test function. Output names: <tf>_<pair>_<label>.c
import sys, os, csv, json, random, collections
sys.path.insert(0, os.path.expanduser("~/tools/USENIX_2024/scripts/VulnPatchPairs"))
import transformations as T
random.seed(0)
src, out = "data/vpp", "data/vpp_inv/raw_code"; os.makedirs(out, exist_ok=True)
TF = {"tf01": T.tf_1, "tf02": T.tf_2, "tf03": T.tf_3, "tf04": T.tf_4, "tf05": T.tf_5, "tf06": T.tf_6, "tf07": T.tf_7,
      "tf08": T.tf_8, "tf09": T.tf_9, "tf10": T.tf_10, "tf12": T.tf_12, "tf13": T.tf_13}
train = sorted(f for f in os.listdir(f"{src}/raw_code") if f.startswith("train_"))
pool = {0: [f for f in train if f.endswith("_0.c")], 1: [f for f in train if f.endswith("_1.c")]}
cov = [r for r in csv.DictReader(open("results/vpp_coverage.csv")) if r["split"] == "test" and r["category"] == "usable"]
n, errs, noop = 0, collections.Counter(), []
for r in cov:
    code = open(f"{src}/raw_code/{r['name']}", errors="ignore").read()
    for k, f in TF.items():
        try:
            if k in ("tf10", "tf13"):   # tf_10 gets a benign sample, tf_13 a vulnerable one (as in their tf_11)
                new = f(code, open(f"{src}/raw_code/{random.choice(pool[0 if k == 'tf10' else 1])}", errors="ignore").read())
            else: new = f(code)
        except Exception: errs[k] += 1; continue
        name = f"{k}_{r['pair']}_{r['label']}.c"
        if new == code: noop.append(name)
        open(f"{out}/{name}", "w").write(new); n += 1
json.dump(noop, open("data/vpp_inv/noop.json", "w"))
print("test functions", len(cov), "transformed files", n, "transformation errors", dict(errs), "text unchanged", len(noop))
