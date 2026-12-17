# Build GGNN inputs with ReVeal's own inputGeneration() (imported unchanged from create_ggnn_data.py).
# Node order inside each graph comes from iterating a Python set, so it depends on PYTHONHASHSEED.
import sys, os, json, csv, collections
csv.field_size_limit(10**9)
sys.path.insert(0, "/reveal/data_processing")
from create_ggnn_data import inputGeneration, edgeType_full
from gensim.models import Word2Vec
split, out = sys.argv[1], sys.argv[2]
wv = Word2Vec.load("data/w2v/primevul_train.100")
pairs = collections.defaultdict(dict)
for r in csv.DictReader(open("results/pv_pairs_coverage.csv")): pairs[(r["split"], r["pair"])][int(r["label"])] = r
data, skipped = [], 0
for (sp, pr), p in sorted(pairs.items()):
    if sp != split or p.get(0, {}).get("category") != "usable" or p.get(1, {}).get("category") != "usable": continue
    for lab in (1, 0):
        name = p[lab]["name"]; d = f"data/pv_pairs/out/{name}/fn/{name}"
        g = inputGeneration(d + "/nodes.csv", d + "/edges.csv", lab, wv, edgeType_full, False)
        if g is None: skipped += 1; continue
        g.update(name=name, split=sp, pair=pr, label=lab); data.append(g)
json.dump(data, open(out, "w"))
print(split, "functions", len(data), "skipped", skipped, "PYTHONHASHSEED", os.environ.get("PYTHONHASHSEED"))
