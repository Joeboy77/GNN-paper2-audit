# Checks requested by the internal review of the Paper 2 draft.
# (1) RQ3 bookkeeping: test positives, number of pairs behind each P-C value.
# (2) Paired bootstrap of PR-AUC differences (edges vs no edges) on the saved test predictions.
# Run from the repository root:  python3 scripts/review_checks.py
import json, glob, os
import numpy as np
from collections import defaultdict
from sklearn.metrics import average_precision_score

R = defaultdict(dict)
for f in ("results/rq3_runs.jsonl", "results/rq3_baselines.jsonl", "results/rq3_lm.jsonl", "results/rq3_reveal.jsonl"):
    if os.path.exists(f):
        for l in open(f):
            r = json.loads(l); R[r["tag"]][r["seed"]] = r
print("== (1) bookkeeping")
for t in sorted(R):
    r = next(iter(R[t].values()))
    print(f"{t:22s} seeds {sorted(R[t])}  n_test {r.get('n_test')}  test_pos {r.get('test_pos')}  pairs {r.get('pairs')}")

print("\n== (2) paired bootstrap, PR-AUC(no edges) - PR-AUC(with edges), same test functions, 2000 resamples")
rng = np.random.RandomState(0)
def load(tag, seed):
    p = f"results/rq3_preds/{tag}_s{seed}.npz"
    return np.load(p) if os.path.exists(p) else None
comps = [("ggnn_none_chrono", e) for e in ("ggnn_full_chrono", "ggnn_flows_chrono", "ggnn_cdg_chrono", "ggnn_ddg_chrono", "ggnn_dom_chrono")]
comps += [("ggnn_none_random", "ggnn_full_random"), ("ggnn_none_xproj", "ggnn_full_xproj"), ("devign_none_chrono", "devign_full_chrono")]
for a, b in comps:
    D = []
    for seed in (1, 2, 3):
        A, B = load(a, seed), load(b, seed)
        if A is None or B is None: continue
        assert np.array_equal(A["idx"], B["idx"]), "test sets differ"
        y, pa, pb = A["y"], A["p"], B["p"]; n = len(y); d = []
        for _ in range(2000):
            i = rng.randint(0, n, n)
            if y[i].sum() == 0: continue
            d.append(average_precision_score(y[i], pa[i]) - average_precision_score(y[i], pb[i]))
        d = np.array(d) * 100; D.append(d)
        print(f"  {a} vs {b} seed {seed}: diff {d.mean():+.2f}  95% CI [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]  P(diff<=0) {np.mean(d <= 0):.3f}")
    if D:
        m = np.mean(np.stack([x[:min(map(len, D))] for x in D]), axis=0)
        print(f"  {a} vs {b} mean over seeds: {m.mean():+.2f}  95% CI [{np.percentile(m, 2.5):+.2f}, {np.percentile(m, 97.5):+.2f}]")
