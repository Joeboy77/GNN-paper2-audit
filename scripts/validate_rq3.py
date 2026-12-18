# Check that the compact format gives the same full-graph input as ReVeal's own inputGeneration (pairs train set).
import sys, json, collections, numpy as np
sys.path.insert(0, "scripts"); from rq3_data import Shards
sh = Shards("data/rq3/pairs/train_*.npz"); pos = {sh.meta(k)[0]: k for k in range(len(sh))}
ref = json.load(open("data/ggnn/pairs/train.json")); ok = bad = 0
for e in ref[:1000]:
    v = sh.view(pos[e["name"]], "full")
    A = np.array(e["node_features"], np.float32); B = v[0]
    A = A[np.lexsort(A.T[::-1])]; B = B[np.lexsort(B.T[::-1])]
    ce = collections.Counter(t for _, t, _ in e["graph"]); cb = collections.Counter((v[3] + 1).tolist())
    if A.shape == B.shape and np.allclose(A, B, atol=1e-5) and ce == cb: ok += 1
    else: bad += 1
print(f"validated against inputGeneration: {ok} identical, {bad} different (of {ok + bad})")
