# ReVeal phase II (SMOTE + representation learning with triplet loss), ReVeal's own code and defaults,
# on GGNN embeddings exported by train_rq3.py --save. Trained on the training sample only; threshold on valid; chrono test.
import sys, os, json, random, argparse, numpy as np, torch
from unittest.mock import MagicMock
import importlib
for _m in ("matplotlib", "matplotlib.pyplot", "matplotlib.cm", "matplotlib.colors", "seaborn", "plotly"):   # ReVeal imports plotting; we never plot
    try: importlib.import_module(_m)
    except ImportError: sys.modules[_m] = MagicMock()
sys.path.insert(0, "/reveal/Vuld_SySe/representation_learning")
import representation_learning_api as rla
from representation_learning_api import RepresentationLearningModel
from tqdm import tqdm
def _predict_proba(model, iterator_function, _batch_count, cuda_device):
    # ReVeal's trainer.predict_proba, unchanged except that each batch is converted to numpy
    # (the original calls np.array on a list of tensors, which fails for more than one row).
    model.eval()
    with torch.no_grad():
        predictions = []
        for _ in tqdm(range(_batch_count)):
            features, targets = iterator_function()
            if cuda_device != -1: features = features.cuda(device=cuda_device)
            probs, _, _ = model(example_batch=features)
            predictions.extend(probs.cpu().numpy())
        model.train()
    return np.array(predictions)
rla.predict_proba = _predict_proba
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, roc_auc_score, roc_curve
ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", default=["ggnn_full_chrono", "ggnn_none_chrono"])
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3]); ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
OUT = "results/rq3_reveal_smoke.jsonl" if args.smoke else "results/rq3_reveal.jsonl"
done = {(r["tag"], r["seed"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
def vds(y, p, r=0.005):
    fpr, tpr, _ = roc_curve(y, p); ok = fpr <= r; return float(1 - tpr[ok].max()) if ok.any() else 1.0
for tag in args.tags:
    for seed in args.seeds:
        rtag = tag.replace("ggnn_", "reveal_")
        if (rtag, seed) in done: print("skip", rtag, seed); continue
        if args.smoke:
            g = np.random.RandomState(seed); mk = lambda n: (g.randn(n, 200).astype("float32"), (g.rand(n) < 0.17).astype(int))
            Xtr, ytr = mk(600); Xva, yva = mk(200); Xte, yte = mk(300); Xp = g.randn(40, 200)
            pn = np.array([f"test_p{i//2:05d}_{i%2}.c" for i in range(40)]); pl = np.array([i % 2 for i in range(40)])
        else:
            Z = np.load(f"results/rq3_emb/{tag}_s{seed}.npz", allow_pickle=True)
            Xtr, ytr, Xva, yva, Xte, yte, Xp, pn, pl = (Z[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte", "Xp", "pn", "pl"))
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        m = RepresentationLearningModel()          # ReVeal defaults: SMOTE balance, lambda1 0.5, lambda2 0.001, hidden 256
        m.fit(Xtr, ytr.astype(int))
        def proba(X):
            # ReVeal's trained model applied to every input; ReVeal's own test iterator drops the last example
            mdl = m.model; mdl.eval(); out = []
            with torch.no_grad():
                for i in range(0, len(X), 256):
                    x = torch.FloatTensor(np.asarray(X[i:i + 256], dtype="float32"))
                    if m.cuda: x = x.cuda()
                    pr, _, _ = mdl(example_batch=x); out.append(pr.cpu().numpy())
            a = np.concatenate(out); assert len(a) == len(X); return a[:, 1]
        pv = proba(Xva); ths = np.unique(np.quantile(pv, np.linspace(0, 1, 201)))
        th = float(max(ths, key=lambda h: f1_score(yva, (pv >= h).astype(int), zero_division=0)))
        pt = proba(Xte); yh = (pt >= th).astype(int)
        r = dict(tag=rtag, model="reveal", source=tag, split="chrono", seed=seed, n_train=len(ytr), n_test=len(yte), threshold=th,
                 f1=f1_score(yte, yh, zero_division=0), precision=precision_score(yte, yh, zero_division=0),
                 recall=recall_score(yte, yh, zero_division=0), prauc=average_precision_score(yte, pt),
                 rocauc=roc_auc_score(yte, pt), vds=vds(yte, pt))
        pp = proba(Xp); P = {}
        for nm, lb, v in zip(pn, pl, pp): P.setdefault(str(nm).split("_")[1], {})[int(lb)] = int(v >= th)
        Q = [v for v in P.values() if 0 in v and 1 in v]; n = max(len(Q), 1)
        r.update({"pairs": len(Q), "P-C": sum(v[1] == 1 and v[0] == 0 for v in Q) / n, "P-V": sum(v[1] == 1 and v[0] == 1 for v in Q) / n,
                  "P-B": sum(v[1] == 0 and v[0] == 0 for v in Q) / n, "P-R": sum(v[1] == 0 and v[0] == 1 for v in Q) / n})
        open(OUT, "a").write(json.dumps(r) + "\n"); print("RESULT", json.dumps(r), flush=True)
