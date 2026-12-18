# Store statement nodes (type, word2vec text vector exactly as inputGeneration) and ReVeal edges among them.
import sys, os, csv, json, numpy as np
from multiprocessing import Pool
csv.field_size_limit(10**9)
sys.path.insert(0, "/reveal/data_processing")
from create_ggnn_data import type_map, edgeType_full
import nltk
from gensim.models import Word2Vec
base, covcsv, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(outdir, exist_ok=True)
wv = Word2Vec.load("data/w2v/primevul_train.100")
P = {}
for l in open(f"{base}/status.txt"):
    x = l.split(); P[x[0]] = x[2] if len(x) > 2 else f"out/{x[0]}/fn/{x[0]}"
proj = {}
if "pv_full" in base:
    for sp in ["train", "valid", "test"]:
        for i, l in enumerate(open(f"data/primevul/primevul_{sp}.jsonl")): proj[f"{sp}_{i:06d}"] = json.loads(l)["project"]
def fn(r):
    name = r["name"]; d = f"{base}/{P[name]}"; idx, types, vecs = {}, [], []
    for n in csv.DictReader(open(d + "/nodes.csv", errors="ignore"), delimiter="\t"):
        if (n.get("isCFGNode") or "").strip() in ("", "False") or n["type"] == "File": continue
        idx[n["key"]] = len(types); types.append(type_map[n["type"]])
        toks = nltk.word_tokenize(n["code"].strip()); s = np.zeros(100)
        for t in toks:
            try: s = np.add(s, wv.wv[t])
            except Exception: pass
        vecs.append(np.divide(s, len(toks)) if toks else s)
    es = [(idx[e["start"]], idx[e["end"]], edgeType_full[e["type"]])
          for e in csv.DictReader(open(d + "/edges.csv", errors="ignore"), delimiter="\t")
          if e["type"] in edgeType_full and e["start"] in idx and e["end"] in idx]
    return name, int(r["label"]), proj.get(name[:-4], ""), np.array(types, np.int16), np.array(vecs, np.float32).reshape(-1, 100), np.array(es, np.int32).reshape(-1, 3)
def flush(buf, path):
    n_off = np.cumsum([0] + [len(b[3]) for b in buf]); e_off = np.cumsum([0] + [len(b[5]) for b in buf])
    np.savez(path, name=np.array([b[0] for b in buf]), label=np.array([b[1] for b in buf], np.int8),
             project=np.array([b[2] for b in buf]), n_off=n_off, n_type=np.concatenate([b[3] for b in buf]),
             n_vec=np.concatenate([b[4] for b in buf]), e_off=e_off,
             e_src=np.concatenate([b[5][:, 0] for b in buf]), e_dst=np.concatenate([b[5][:, 1] for b in buf]),
             e_type=np.concatenate([b[5][:, 2] for b in buf]).astype(np.int8))
rows = [r for r in csv.DictReader(open(covcsv)) if r["category"] == "usable"]
for sp in ["train", "valid", "test"]:
    R = [r for r in rows if r["split"] == sp]; buf, k = [], 0
    with Pool(14) as pool:
        for out in pool.imap(fn, R, chunksize=16):
            buf.append(out)
            if len(buf) == 5000: flush(buf, f"{outdir}/{sp}_{k:03d}.npz"); buf, k = [], k + 1
    if buf: flush(buf, f"{outdir}/{sp}_{k:03d}.npz"); k += 1
    print(sp, len(R), "functions in", k, "shards", flush=True)
