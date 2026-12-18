# RQ3: does graph structure help? ReVeal GGNN / Devign with fixed statement nodes and varying edge sets,
# under chronological (PrimeVul official), random and cross-project splits. Resumable.
import sys, os, json, time, argparse, copy, numpy as np, torch
sys.path.insert(0, "/devign"); sys.path.insert(0, "scripts")
from data_loader.batch_graph import GGNNBatchGraph
from modules.model import DevignModel, GGNNSum
from rq3_data import Shards
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, roc_auc_score, roc_curve
ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help="model,edges,split")
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--neg_ratio", type=int, default=5); ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--patience", type=int, default=5)
ap.add_argument("--out", default="results/rq3_runs.jsonl"); ap.add_argument("--save", action="store_true")
args = ap.parse_args()
OUT = args.out
done = {(r["tag"], r["seed"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
t0 = time.time()
TR, VA, TE = (Shards(f"data/rq3/full/{s}_*.npz") for s in ("train", "valid", "test"))
PT = Shards("data/rq3/pairs/test_*.npz")
items = [(S, k) for S in (TR, VA, TE) for k in range(len(S))]
meta = [S.meta(k) for S, k in items]; labels = np.array([m[1] for m in meta]); N = len(items)
origin = np.array([0] * len(TR) + [1] * len(VA) + [2] * len(TE))
print(f"loaded {N} functions in {time.time()-t0:.0f}s", flush=True)
def make_split(split):
    rng = np.random.RandomState(0)
    if split == "chrono": part = origin.copy()
    elif split == "random":
        perm = rng.permutation(N); part = np.full(N, 2); part[perm[:len(TR)]] = 0; part[perm[len(TR):len(TR) + len(VA)]] = 1
    else:  # cross-project: whole projects to test, then valid, rest train
        projs = sorted({m[2] for m in meta}); rng.shuffle(projs)
        cnt = {}; [cnt.__setitem__(m[2], cnt.get(m[2], 0) + 1) for m in meta]
        assign, acc = {}, 0
        for p in projs:
            assign[p] = 2 if acc < len(TE) else (1 if acc < len(TE) + len(VA) else 0); acc += cnt[p]
        part = np.array([assign[m[2]] for m in meta])
    def sub(ids):
        pos = ids[labels[ids] == 1]; neg = ids[labels[ids] == 0]
        return np.concatenate([pos, rng.choice(neg, min(len(neg), args.neg_ratio * len(pos)), replace=False)])
    return sub(np.where(part == 0)[0]), sub(np.where(part == 1)[0]), np.where(part == 2)[0]
class BG(GGNNBatchGraph):
    def get_network_inputs(self, cuda=False, device=None):
        f = self.graph.ndata["features"]
        if cuda: self.cuda(device=device); return self.graph, f.cuda(device=device), self.et.cuda(device=device)
        return self.graph, f, self.et
def make_batch(pairs, edges):
    bg, F, S, D, T, off = BG(), [], [], [], [], 0
    for gid, (Sh, k) in enumerate(pairs):
        f, s, d, t = Sh.view(k, edges); n = len(f)
        if edges == "none" or len(s) == 0: s = d = np.arange(n); t = np.full(n, 12)
        F.append(f); S.append(s + off); D.append(d + off); T.append(t)
        bg.graphid_to_nodeids[gid] = torch.arange(off, off + n, dtype=torch.long); off += n
    bg.graph.add_nodes(off, data={"features": torch.from_numpy(np.concatenate(F))})
    s = np.concatenate(S)
    if len(s): bg.graph.add_edges(torch.from_numpy(s).long(), torch.from_numpy(np.concatenate(D)).long())
    bg.et = torch.from_numpy(np.concatenate(T)).long(); bg.number_of_nodes = off; bg.num_of_subgraphs = len(pairs)
    return bg
def predict(model, pairs, edges, bs=256):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(pairs), bs): out.extend(model(make_batch(pairs[i:i + bs], edges), cuda=True).cpu().numpy().tolist())
    return np.array(out)
def embed(model, pairs, edges, bs=256):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(pairs), bs):
            b = make_batch(pairs[i:i + bs], edges); g, f, et = b.get_network_inputs(cuda=True)
            h, _ = b.de_batchify_graphs(model.ggnn(g, f, et)); out.append(h.sum(dim=1).cpu().numpy())
    return np.concatenate(out)
def vds(y, p, r=0.005):
    fpr, tpr, _ = roc_curve(y, p); ok = fpr <= r; return float(1 - tpr[ok].max()) if ok.any() else 1.0
for run in args.runs:
    mname, edges, split = run.split(","); tag = f"{mname}_{edges}_{split}"
    tr, va, te = make_split(split)
    for seed in args.seeds:
        if (tag, seed) in done: print("skip", tag, seed, flush=True); continue
        torch.manual_seed(seed); rs = np.random.RandomState(seed)
        M = DevignModel if mname == "devign" else GGNNSum
        model = M(input_dim=169, output_dim=200, num_steps=6, max_edge_types=13).cuda()
        opt = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=0.001); lossf = torch.nn.BCELoss(reduction="sum")
        vp = [items[j] for j in va]; yv = labels[va]; best, state, bad = -1, None, 0
        for ep in range(args.epochs):
            t = time.time(); model.train(); order = rs.permutation(tr); tl = 0
            for i in range(0, len(order), 128):
                ids = order[i:i + 128]; opt.zero_grad()
                loss = lossf(model(make_batch([items[j] for j in ids], edges), cuda=True), torch.FloatTensor(labels[ids]).cuda())
                loss.backward(); opt.step(); tl += loss.item()
            ap_v = average_precision_score(yv, predict(model, vp, edges))
            if ap_v > best: best, state, bad = ap_v, copy.deepcopy(model.state_dict()), 0
            else: bad += 1
            print(f"{tag} seed {seed} epoch {ep} loss {tl/len(tr):.4f} valid PR-AUC {ap_v:.4f} best {best:.4f} ({time.time()-t:.0f}s)", flush=True)
            if bad >= args.patience: break
        model.load_state_dict(state)
        pv = predict(model, vp, edges)
        ths = np.unique(np.quantile(pv, np.linspace(0, 1, 201)))
        th = float(max(ths, key=lambda h: f1_score(yv, (pv >= h).astype(int), zero_division=0)))
        tp_ = [items[j] for j in te]; yt = labels[te]; pt = predict(model, tp_, edges); yh = (pt >= th).astype(int)
        r = dict(tag=tag, model=mname, edges=edges, split=split, seed=seed, epochs=ep + 1, n_train=len(tr), n_test=len(te),
                 test_pos=int(yt.sum()), valid_prauc=best, threshold=th,
                 f1=f1_score(yt, yh, zero_division=0), precision=precision_score(yt, yh, zero_division=0),
                 recall=recall_score(yt, yh, zero_division=0), prauc=average_precision_score(yt, pt),
                 rocauc=roc_auc_score(yt, pt), vds=vds(yt, pt))
        if split == "chrono":
            pp = predict(model, [(PT, k) for k in range(len(PT))], edges); P = {}
            for k in range(len(PT)):
                nm, lb, _ = PT.meta(k); P.setdefault(nm.split("_")[1], {})[lb] = int(pp[k] >= th)
            Q = [v for v in P.values() if 0 in v and 1 in v]; n = len(Q)
            r.update({"pairs": n, "P-C": sum(v[1] == 1 and v[0] == 0 for v in Q) / n, "P-V": sum(v[1] == 1 and v[0] == 1 for v in Q) / n,
                      "P-B": sum(v[1] == 0 and v[0] == 0 for v in Q) / n, "P-R": sum(v[1] == 0 and v[0] == 1 for v in Q) / n})
        np.savez(f"results/rq3_preds/{tag}_s{seed}.npz", idx=te, y=yt, p=pt)
        if args.save:
            os.makedirs("results/rq3_models", exist_ok=True); os.makedirs("results/rq3_emb", exist_ok=True)
            torch.save(state, f"results/rq3_models/{tag}_s{seed}.pt")
            ptp = [(PT, k) for k in range(len(PT))]; pm = [PT.meta(k) for k in range(len(PT))]
            np.savez(f"results/rq3_emb/{tag}_s{seed}.npz", Xtr=embed(model, [items[j] for j in tr], edges), ytr=labels[tr],
                     Xva=embed(model, vp, edges), yva=yv, Xte=embed(model, tp_, edges), yte=yt, te=te,
                     Xp=embed(model, ptp, edges), pn=np.array([m[0] for m in pm]), pl=np.array([m[1] for m in pm]))
            print("saved model and embeddings", tag, seed, flush=True)
        open(OUT, "a").write(json.dumps(r) + "\n"); print("RESULT", json.dumps(r), flush=True)
