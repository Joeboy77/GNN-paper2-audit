# RQ3 baseline: fine-tune UniXcoder (as in PrimeVul) on the same splits and training sample as the GNN runs.
import sys, os, json, time, math, argparse, numpy as np, torch
sys.path.insert(0, "scripts")
from baseline_metrics import make_split, names, labels
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, roc_auc_score, roc_curve
ap = argparse.ArgumentParser()
ap.add_argument("--splits", nargs="+", default=["chrono"]); ap.add_argument("--seeds", type=int, nargs="+", default=[1])
ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=4); ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--maxlen", type=int, default=512); ap.add_argument("--smoke", type=int, default=0)
args = ap.parse_args()
OUT = "results/rq3_lm_smoke.jsonl" if args.smoke else "results/rq3_lm.jsonl"
done = {(r["tag"], r["seed"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
tok = AutoTokenizer.from_pretrained("microsoft/unixcoder-base")
def enc(paths): return tok([open(p, errors="ignore").read() for p in paths], truncation=True, max_length=args.maxlen)["input_ids"]
def collate(seqs):
    L = max(len(s) for s in seqs); x = torch.full((len(seqs), L), tok.pad_token_id); m = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs): x[i, :len(s)] = torch.tensor(s); m[i, :len(s)] = 1
    return x.cuda(), m.cuda()
def predict(model, seqs, bs=32):
    model.eval(); order = np.argsort([len(s) for s in seqs]); out = np.zeros(len(seqs))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]; x, m = collate([seqs[j] for j in idx])
            out[idx] = torch.softmax(model(input_ids=x, attention_mask=m).logits.float(), -1)[:, 1].cpu().numpy()
    return out
pn = sorted(f for f in os.listdir("data/pv_pairs/raw_code") if f.startswith("test_"))
for split in args.splits:
    tr, va, te = make_split(split)
    if args.smoke: tr, va, te, pn = tr[:args.smoke], va[:args.smoke], te[:args.smoke], pn[:args.smoke]
    t = time.time(); T = enc([f"data/pv_full/raw_code/{names[j]}" for j in tr]); V = enc([f"data/pv_full/raw_code/{names[j]}" for j in va])
    E = enc([f"data/pv_full/raw_code/{names[j]}" for j in te]); PS = enc([f"data/pv_pairs/raw_code/{n}" for n in pn])
    print(f"tokenized {len(T)}/{len(V)}/{len(E)}/{len(PS)} in {time.time()-t:.0f}s", flush=True)
    for seed in args.seeds:
        tag = f"unixcoder_{split}"
        if (tag, seed) in done: print("skip", tag, seed); continue
        torch.manual_seed(seed); rs = np.random.RandomState(seed)
        model = AutoModelForSequenceClassification.from_pretrained("microsoft/unixcoder-base", num_labels=2).cuda()
        model.gradient_checkpointing_enable()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        steps = math.ceil(len(tr) / (args.bs * args.accum)) * args.epochs
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps); scaler = torch.cuda.amp.GradScaler()
        ytr = labels[tr]; best, state = -1, None
        for ep in range(args.epochs):
            model.train(); order = rs.permutation(len(tr)); tl, nb, t = 0, 0, time.time()
            for bi, i in enumerate(range(0, len(order), args.bs)):
                idx = order[i:i + args.bs]; x, m = collate([T[j] for j in idx]); y = torch.tensor(ytr[idx]).long().cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(input_ids=x, attention_mask=m, labels=y).loss / args.accum
                scaler.scale(loss).backward(); tl += loss.item() * args.accum; nb += 1
                if (bi + 1) % args.accum == 0: scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()
                if bi % 1000 == 0: print(f"  epoch {ep} batch {bi}/{math.ceil(len(order)/args.bs)} loss {tl/nb:.4f} ({time.time()-t:.0f}s)", flush=True)
            ap_v = average_precision_score(labels[va], predict(model, V))
            if ap_v > best: best, state = ap_v, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"{tag} seed {seed} epoch {ep} loss {tl/nb:.4f} valid PR-AUC {ap_v:.4f} best {best:.4f} ({time.time()-t:.0f}s)", flush=True)
        model.load_state_dict(state); pv = predict(model, V)
        ths = np.unique(np.quantile(pv, np.linspace(0, 1, 201)))
        th = float(max(ths, key=lambda h: f1_score(labels[va], (pv >= h).astype(int), zero_division=0)))
        pt = predict(model, E); yt = labels[te]; yh = (pt >= th).astype(int); fpr, tpr, _ = roc_curve(yt, pt); ok = fpr <= 0.005
        r = dict(tag=tag, model="UniXcoder", split=split, seed=seed, epochs=args.epochs, n_train=len(tr), n_test=len(te), valid_prauc=best,
                 threshold=th, f1=f1_score(yt, yh, zero_division=0), precision=precision_score(yt, yh, zero_division=0),
                 recall=recall_score(yt, yh, zero_division=0), prauc=average_precision_score(yt, pt),
                 rocauc=roc_auc_score(yt, pt) if len(set(yt)) > 1 else float("nan"), vds=float(1 - tpr[ok].max()) if ok.any() else 1.0)
        if split == "chrono":
            pp = predict(model, PS); P = {}
            for n, p in zip(pn, pp): P.setdefault(n.split("_")[1], {})[int(n[-3])] = int(p >= th)
            Q = [v for v in P.values() if 0 in v and 1 in v]; k = max(len(Q), 1)
            r.update({"pairs": len(Q), "P-C": sum(v[1] == 1 and v[0] == 0 for v in Q) / k, "P-V": sum(v[1] == 1 and v[0] == 1 for v in Q) / k,
                      "P-B": sum(v[1] == 0 and v[0] == 0 for v in Q) / k, "P-R": sum(v[1] == 0 and v[0] == 1 for v in Q) / k})
        if not args.smoke: np.savez(f"results/rq3_preds/{tag}_s{seed}.npz", idx=te, y=yt, p=pt)
        open(OUT, "a").write(json.dumps(r) + "\n"); print("RESULT", json.dumps(r), flush=True)
