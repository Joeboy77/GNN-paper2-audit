# Train Devign or GGNNSum (ReVeal's GGNN) with the original model code, data entry and batching,
# but a corrected loop: model selection on validation F1, single final test evaluation, no dropped examples.
# Evaluates on 10 test files that differ only in node order (PYTHONHASHSEED 0-9).
import sys, json, copy, time, argparse, csv, collections
sys.path.insert(0, "/devign")
import numpy as np, torch
from torch.nn import BCELoss
from torch.optim import Adam
from data_loader.dataset import DataEntry
from data_loader.batch_graph import GGNNBatchGraph
from modules.model import DevignModel, GGNNSum
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["devign", "ggnn"], required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--data", default="data/ggnn/pairs")
ap.add_argument("--lr", type=float, default=0.0001); ap.add_argument("--wd", type=float, default=0.001)
ap.add_argument("--tag", default="")
args = ap.parse_args()
class ET:  # shared edge-type numbering, as DataSet.get_edge_type_number
    def __init__(self): self.m = {}
    def get_edge_type_number(self, t):
        if t not in self.m: self.m[t] = len(self.m)
        return self.m[t]
et = ET()
def load(path):
    t = time.time(); out = []
    for e in json.load(open(path)):
        out.append(dict(d=DataEntry(et, len(e["node_features"]), e["node_features"], e["graph"], e["targets"][0][0]),
                        name=e["name"], pair=e["pair"], label=e["label"]))
    print(f"loaded {path}: {len(out)} in {time.time()-t:.0f}s", flush=True); return out
train, valid = load(f"{args.data}/train.json"), load(f"{args.data}/valid.json")
tests = [load(f"{args.data}/test_seed{s}.json") for s in range(10)]
def batch(entries, idx):
    bg = GGNNBatchGraph()
    for i in idx: bg.add_subgraph(copy.deepcopy(entries[i]["d"].graph))
    return bg, torch.FloatTensor([entries[i]["d"].target for i in idx])
def predict(model, entries, bs=64):
    model.eval(); p = []
    with torch.no_grad():
        for s in range(0, len(entries), bs):
            bg, _ = batch(entries, range(s, min(s + bs, len(entries))))
            p.extend(model(bg, cuda=True).cpu().numpy().tolist())
    return np.array(p)
def metrics(entries, prob):
    y = np.array([e["label"] for e in entries]); yh = (prob >= 0.5).astype(int)
    m = dict(acc=accuracy_score(y, yh), prec=precision_score(y, yh, zero_division=0),
             rec=recall_score(y, yh, zero_division=0), f1=f1_score(y, yh, zero_division=0))
    P = collections.defaultdict(dict)
    for e, h in zip(entries, yh): P[e["pair"]][e["label"]] = h
    pc = pv = pb = pr = 0
    for v in P.values():
        a, b = v[1], v[0]
        pc += a == 1 and b == 0; pv += a == 1 and b == 1; pb += a == 0 and b == 0; pr += a == 0 and b == 1
    n = len(P); m.update({"P-C": pc / n, "P-V": pv / n, "P-B": pb / n, "P-R": pr / n}); return m
same_view = {r["pair"] for r in csv.DictReader(open("results/rq2_w2v.csv")) if r["split"] == "test" and r["w2v_train"] == "1"}
nfeat = train[0]["d"].features.size(1); ntype = len(et.m)
print("feature size", nfeat, "edge types", ntype, "identical-view test pairs", len(same_view), flush=True)
results = []
for seed in args.seeds:
    torch.manual_seed(seed); np.random.seed(seed)
    Model = DevignModel if args.model == "devign" else GGNNSum
    model = Model(input_dim=nfeat, output_dim=200, num_steps=6, max_edge_types=ntype).cuda()
    opt = Adam(model.parameters(), lr=args.lr, weight_decay=args.wd); lossf = BCELoss(reduction="sum")
    yv = np.array([e["label"] for e in valid]); best, best_state, bad = -1, None, 0
    for ep in range(args.epochs):
        t = time.time(); model.train(); perm = np.random.permutation(len(train)); tl = 0
        for s in range(0, len(perm), 128):
            bg, y = batch(train, perm[s:s + 128]); opt.zero_grad()
            loss = lossf(model(bg, cuda=True), y.cuda()); loss.backward(); opt.step(); tl += loss.item()
        f1 = f1_score(yv, (predict(model, valid) >= 0.5).astype(int), zero_division=0)
        if f1 > best: best, best_state, bad = f1, copy.deepcopy(model.state_dict()), 0
        else: bad += 1
        print(f"{args.model}{args.tag} seed {seed} epoch {ep} loss {tl/len(train):.4f} valid F1 {f1:.3f} best {best:.3f} ({time.time()-t:.0f}s)", flush=True)
        if bad >= args.patience: break
    model.load_state_dict(best_state)
    probs = [predict(model, T) for T in tests]
    by_name = [{e["name"]: p for e, p in zip(T, P)} for T, P in zip(tests, probs)]
    names = list(by_name[0]); preds = np.array([[int(bn[n] >= 0.5) for n in names] for bn in by_name])
    flips = int((preds.max(0) != preds.min(0)).sum())
    spread = float(np.max([max(bn[n] for bn in by_name) - min(bn[n] for bn in by_name) for n in names]))
    m0 = metrics(tests[0], probs[0])
    sv = [(by_name[0][f"test_{p}_1.c"], by_name[0][f"test_{p}_0.c"]) for p in same_view if f"test_{p}_1.c" in by_name[0]]
    sv_diff = sum(int(a >= 0.5) != int(b >= 0.5) for a, b in sv)
    per_order = [metrics(T, P) for T, P in zip(tests, probs)]
    r = dict(model=args.model + args.tag, lr=args.lr, wd=args.wd, seed=seed, best_valid_f1=best, epochs=ep + 1, **m0,
             f1_min_over_orders=min(x["f1"] for x in per_order), f1_max_over_orders=max(x["f1"] for x in per_order),
             pc_min_over_orders=min(x["P-C"] for x in per_order), pc_max_over_orders=max(x["P-C"] for x in per_order),
             functions_flipping_with_node_order=flips, n_test=len(names), max_prob_spread=spread,
             identical_view_pairs=len(sv), identical_view_pairs_with_different_prediction=sv_diff)
    results.append(r); print("RESULT", json.dumps(r), flush=True)
json.dump(results, open(f"results/train_{args.model}{args.tag}.json", "w"), indent=1)
keys = ["acc", "f1", "P-C", "P-V", "P-B", "P-R", "functions_flipping_with_node_order"]
print("\nSUMMARY", args.model, {k: f"{np.mean([r[k] for r in results]):.3f} ± {np.std([r[k] for r in results]):.3f}" for k in keys})
