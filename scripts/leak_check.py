# Review check: does view-level leakage (test functions whose view also occurs in training) change RQ3?
# Needs results/rq2_test_seen_in_train.json from scripts/rq2_dataset_views.py. Run in the reveal_ml container.
import sys, json, glob, os
from collections import defaultdict
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
sys.path.insert(0, "scripts")
from rq3_data import Shards
ntr, nva = len(Shards("data/rq3/full/train_*.npz")), len(Shards("data/rq3/full/valid_*.npz"))
seen = {ntr + nva + k for k in json.load(open("results/rq2_test_seen_in_train.json"))}
print(f"test functions seen in training (by view): {len(seen)}")
R = defaultdict(list)
for f in sorted(glob.glob("results/rq3_preds/*_chrono_s*.npz")):
    tag = os.path.basename(f).rsplit("_s", 1)[0]
    Z = np.load(f); idx, y, p = Z["idx"], Z["y"], Z["p"]
    keep = np.array([i not in seen for i in idx])
    R[tag].append((average_precision_score(y, p), average_precision_score(y[keep], p[keep]),
                   roc_auc_score(y, p), roc_auc_score(y[keep], p[keep]), int((~keep).sum()), int(y[~keep].sum())))
print(f"{'model':24s} PR-AUC all -> without seen   ROC-AUC all -> without seen   (removed, of which vulnerable)")
for t, v in sorted(R.items()):
    a = np.array(v)
    print(f"{t:24s} {100*a[:,0].mean():5.2f} -> {100*a[:,1].mean():5.2f}          {100*a[:,2].mean():5.2f} -> {100*a[:,3].mean():5.2f}          ({int(a[0,4])}, {int(a[0,5])})")
