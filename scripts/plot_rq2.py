# Share of vulnerable/patched pairs with an identical model view, by edge set and node feature, per dataset.
import csv, os, collections
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
DS = [("PrimeVul pairs", "results/rq2_pairs.csv", "#257de0"), ("VulnPatchPairs", "results/vpp_rq2_pairs.csv", "#f47230")]
SETS = ["full", "control", "data", "cd", "ast"]; FEATS = [("type", "node type only"), ("bag", "type + token bag (ReVeal/Devign)"), ("seq", "type + token sequence")]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=False)
for a, (f, title) in zip(ax, FEATS):
    for j, (name, path, col) in enumerate(DS):
        if not os.path.exists(path): continue
        rows = list(csv.DictReader(open(path)))
        vals = []
        for s in SETS:
            v = [r[f"{s}_{f}"] for r in rows if r[f"{s}_{f}"] != "NA"]
            vals.append(100 * sum(x == "1" for x in v) / max(len(v), 1))
        x = np.arange(len(SETS)) + (j - 0.5) * 0.4
        a.bar(x, vals, 0.37, color=col, label=name)
        for xi, v in zip(x, vals): a.text(xi, v + 0.3, f"{v:.1f}", ha="center", fontsize=8, color=INK2)
    a.set_xticks(range(len(SETS))); a.set_xticklabels(SETS); a.set_title(title, fontsize=10)
    a.grid(axis="y", color=GRID); a.set_ylabel("% pairs with identical view" if f == "type" else "")
ax[0].legend(frameon=False)
fig.suptitle("Vulnerable and patched function give the GNN the same input (proven by exact isomorphism)", x=0.01, ha="left")
os.makedirs("results/figs", exist_ok=True)
fig.savefig("results/figs/rq2_identical_views.png", dpi=150, bbox_inches="tight"); print("saved results/figs/rq2_identical_views.png")
