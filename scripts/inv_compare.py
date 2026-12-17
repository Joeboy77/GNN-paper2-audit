# Does each transformation leave the ReVeal/Devign model view unchanged? Compare with the original function.
import csv, json, collections, sys
from multiprocessing import Pool
sys.path.insert(0, "scripts"); import views as V
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
PO, PT = V.paths("data/vpp"), V.paths("data/vpp_inv")
cat = {r["name"]: r["category"] for r in csv.DictReader(open("results/vpp_inv_coverage.csv"))}
noop = set(json.load(open("data/vpp_inv/noop.json")))
DESC = {"tf01": "rename parameters", "tf02": "reorder parameters", "tf03": "rename function",
        "tf04": "append dead function (300 breaks)", "tf05": "append comment", "tf06": "move body into helper",
        "tf07": "insert whitespace", "tf08": "insert call + helper (150 returns)", "tf09": "remove comments",
        "tf10": "append benign code as comment", "tf12": "remove newlines and tabs", "tf13": "append vulnerable code as comment"}
def work(t):
    tf, pair, lab = t[:-2].split("_"); o = f"test_{pair}_{lab}.c"
    r = {"name": t, "tf": tf, "text_unchanged": int(t in noop), "category": cat.get(t, "missing")}
    if r["category"] != "usable":
        for f in ("type", "bag", "seq"): r[f] = "dropped"
        return r
    a, b = V.load("data/vpp", PO, o), V.load("data/vpp_inv", PT, t)
    for f in ("type", "bag", "seq"): r[f] = V.same(V.view(*a, f), V.view(*b, f))
    return r
names = sorted(cat)
with Pool(14) as p: rows = list(p.imap_unordered(work, names, chunksize=8))
with open("results/vpp_invariance.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
by = collections.defaultdict(list)
for r in rows: by[r["tf"]].append(r)
print(f"{'transformation':38s} {'n':>5s} {'text same':>9s} {'dropped':>8s} {'identical: type':>15s} {'bag':>7s} {'seq':>7s}")
S = {}
for tf in sorted(by):
    R = by[tf]; n = len(R); d = sum(r["bag"] == "dropped" for r in R)
    pct = lambda f: 100 * sum(r[f] == 1 for r in R) / n
    S[tf] = (pct("bag"), 100 * d / n)
    print(f"{tf} {DESC[tf]:33s} {n:5d} {sum(r['text_unchanged'] for r in R):9d} {100*d/n:7.1f}% {pct('type'):14.1f}% {pct('bag'):6.1f}% {pct('seq'):6.1f}%")
dc = collections.Counter((r["tf"], r["category"]) for r in rows if r["category"] != "usable")
print("\ndropped by reason:", {f"{k[0]} {k[1]}": v for k, v in sorted(dc.items())})
tfs = sorted(S, key=lambda k: -S[k][0]); same_ = [S[k][0] for k in tfs]; drop = [S[k][1] for k in tfs]; chg = [100 - a - b for a, b in zip(same_, drop)]
fig, ax = plt.subplots(figsize=(10, 5.5))
y = range(len(tfs))
ax.barh(y, same_, color="#257de0", edgecolor="white", linewidth=2, label="identical view (correct)")
ax.barh(y, chg, left=same_, color="#f47230", edgecolor="white", linewidth=2, label="view changed")
ax.barh(y, drop, left=[a + b for a, b in zip(same_, chg)], color="#f2a600", edgecolor="white", linewidth=2, label="dropped from dataset")
ax.set_yticks(list(y)); ax.set_yticklabels([f"{k}  {DESC[k]}" for k in tfs]); ax.invert_yaxis()
ax.set_xlabel("% of VulnPatchPairs test functions"); ax.set_xlim(0, 100)
ax.set_title("Semantics-preserving changes (Risse & Böhme 2024): does ReVeal's model view stay the same?", loc="left", fontsize=10)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="lower right", fontsize=9)
fig.savefig("results/figs/invariance_vpp.png", dpi=150, bbox_inches="tight"); print("saved results/figs/invariance_vpp.png")
