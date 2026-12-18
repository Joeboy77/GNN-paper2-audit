# RQ3 baseline: syntactic code metrics (in the spirit of Weissberg et al., ICSE 2026) + gradient boosting,
# on exactly the same splits and training sample as train_rq3.py (same RandomState(0) sequence).
import glob, json, re, sys, numpy as np
from multiprocessing import Pool
from sklearn.experimental import enable_hist_gradient_boosting  # noqa: needed in sklearn 0.22
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, roc_auc_score, roc_curve
NEG = 5
def load_meta(split):
    N, L, P = [], [], []
    for f in sorted(glob.glob(f"data/rq3/full/{split}_*.npz")):
        z = np.load(f); N += [str(x) for x in z["name"]]; L += z["label"].tolist(); P += [str(x) for x in z["project"]]
    return N, L, P
parts = [load_meta(s) for s in ("train", "valid", "test")]
names = sum((p[0] for p in parts), []); labels = np.array(sum((p[1] for p in parts), [])); projs = sum((p[2] for p in parts), [])
sizes = [len(p[0]) for p in parts]; N = len(names); origin = np.repeat([0, 1, 2], sizes)
def make_split(split):
    rng = np.random.RandomState(0)
    if split == "chrono": part = origin.copy()
    elif split == "random":
        perm = rng.permutation(N); part = np.full(N, 2); part[perm[:sizes[0]]] = 0; part[perm[sizes[0]:sizes[0] + sizes[1]]] = 1
    else:
        ps = sorted(set(projs)); rng.shuffle(ps); cnt = {}
        for p in projs: cnt[p] = cnt.get(p, 0) + 1
        assign, acc = {}, 0
        for p in ps: assign[p] = 2 if acc < sizes[2] else (1 if acc < sizes[2] + sizes[1] else 0); acc += cnt[p]
        part = np.array([assign[p] for p in projs])
    def sub(ids):
        pos = ids[labels[ids] == 1]; neg = ids[labels[ids] == 0]
        return np.concatenate([pos, rng.choice(neg, min(len(neg), NEG * len(pos)), replace=False)])
    return sub(np.where(part == 0)[0]), sub(np.where(part == 1)[0]), np.where(part == 2)[0]
KW = "if else for while do switch case default break continue return goto sizeof struct union enum typedef static const volatile unsigned signed char int long short float double void NULL".split()
OPS = ["==", "!=", "<=", ">=", "&&", "||", "->", "++", "--", "<<", ">>", "+=", "-=", "*=", "/=", "&", "|", "^", "!", "~", "<", ">", "=", "+", "-", "*", "/", "%", "?", "[", "(", "."]
MEM = "malloc calloc realloc free memcpy memmove memset strcpy strncpy strcat strncat strlen sprintf snprintf sscanf alloca".split()
TOK = re.compile(r"[A-Za-z_]\w*|\d+\.?\d*|==|!=|<=|>=|&&|\|\||->|\+\+|--|<<|>>|[+\-*/]=|\S")
def feats(code):
    no_com = re.sub(r"/\*.*?\*/|//[^\n]*", " ", code, flags=re.S)
    nstr = len(re.findall(r'"(\\.|[^"\\])*"', no_com)); body = re.sub(r'"(\\.|[^"\\])*"', ' "" ', no_com)
    lines = code.splitlines(); code_lines = [l for l in body.splitlines() if l.strip()]
    t = TOK.findall(body); c = {}
    for x in t: c[x] = c.get(x, 0) + 1
    depth = mx = 0
    for x in t:
        if x == "{": depth += 1; mx = max(mx, depth)
        elif x == "}": depth -= 1
    idents = [x for x in t if re.match(r"[A-Za-z_]", x) and x not in KW]
    calls = sum(1 for i in range(len(t) - 1) if re.match(r"[A-Za-z_]\w*$", t[i]) and t[i + 1] == "(" and t[i] not in KW)
    cyc = 1 + sum(c.get(k, 0) for k in ("if", "for", "while", "case", "&&", "||", "?"))
    f = [len(lines), len(code_lines), len(t), len(set(t)), len(idents), len(set(idents)), calls, nstr, mx, cyc,
         sum(1 for x in t if re.match(r"\d", x)), len(code) / max(len(code_lines), 1)]
    return f + [c.get(k, 0) for k in KW] + [c.get(k, 0) for k in OPS] + [c.get(k, 0) for k in MEM]
def feat_file(path): return feats(open(path, errors="ignore").read())
if __name__ == "__main__":
    with Pool(8) as pool:
        X = np.array(pool.map(feat_file, [f"data/pv_full/raw_code/{n}" for n in names], chunksize=256), np.float32)
        pn = sorted(f for f in __import__("os").listdir("data/pv_pairs/raw_code") if f.startswith("test_"))
        XP = np.array(pool.map(feat_file, [f"data/pv_pairs/raw_code/{n}" for n in pn], chunksize=64), np.float32)
    print("features", X.shape, flush=True)
    out = open("results/rq3_baselines.jsonl", "a")
    for split in ("chrono", "random", "xproj"):
        tr, va, te = make_split(split)
        for seed in (1, 2, 3):
            m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=seed).fit(X[tr], labels[tr])
            pv = m.predict_proba(X[va])[:, 1]; ths = np.unique(np.quantile(pv, np.linspace(0, 1, 201)))
            th = float(max(ths, key=lambda h: f1_score(labels[va], (pv >= h).astype(int), zero_division=0)))
            pt = m.predict_proba(X[te])[:, 1]; yt = labels[te]; yh = (pt >= th).astype(int)
            fpr, tpr, _ = roc_curve(yt, pt); ok = fpr <= 0.005
            r = dict(tag=f"metrics_{split}", model="metrics+GBT", split=split, seed=seed, n_train=len(tr), n_test=len(te),
                     f1=f1_score(yt, yh, zero_division=0), precision=precision_score(yt, yh, zero_division=0),
                     recall=recall_score(yt, yh, zero_division=0), prauc=average_precision_score(yt, pt),
                     rocauc=roc_auc_score(yt, pt), vds=float(1 - tpr[ok].max()) if ok.any() else 1.0)
            if split == "chrono":
                pp = m.predict_proba(XP)[:, 1]; P = {}
                for n, p in zip(pn, pp): P.setdefault(n.split("_")[1], {})[int(n[-3])] = int(p >= th)
                Q = [v for v in P.values() if 0 in v and 1 in v]; k = len(Q)
                r.update({"pairs": k, "P-C": sum(v[1] == 1 and v[0] == 0 for v in Q) / k, "P-V": sum(v[1] == 1 and v[0] == 1 for v in Q) / k,
                          "P-B": sum(v[1] == 0 and v[0] == 0 for v in Q) / k, "P-R": sum(v[1] == 0 and v[0] == 1 for v in Q) / k})
            out.write(json.dumps(r) + "\n"); out.flush(); print("RESULT", json.dumps(r), flush=True)
