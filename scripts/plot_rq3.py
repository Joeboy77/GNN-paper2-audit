# RQ3 charts from results/rq3_runs.jsonl and results/rq3.log (safe to run while training).
import json, re, os, collections
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
R = [json.loads(l) for l in open("results/rq3_runs.jsonl")] if os.path.exists("results/rq3_runs.jsonl") else []
B = [json.loads(l) for f in ("results/rq3_baselines.jsonl", "results/rq3_lm.jsonl") if os.path.exists(f) for l in open(f)]
G = collections.defaultdict(list)
for r in R + B: G[r["tag"]].append(r)
def ms(tag, k):
    v = [r[k] for r in G.get(tag, [])]; return (100 * np.mean(v), 100 * np.std(v), len(v)) if v else (np.nan, 0, 0)
ES = ["none", "full", "ast", "flows", "cdg", "ddg", "dom"]
LBL = {"none": "none\n(self-loops)", "full": "full", "ast": "AST", "flows": "control\nflow", "cdg": "control\ndep.", "ddg": "data\ndep.", "dom": "dominator"}
if R:
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for a, (k, name) in zip(ax, [("prauc", "Test PR-AUC (%)"), ("f1", "Test F1 (%)"), ("vds", "VD-S: vulnerabilities missed at FPR 0.5% (%)")]):
        vals = [ms(f"ggnn_{e}_chrono", k) for e in ES]
        cols = ["#f47230" if e == "none" else "#257de0" for e in ES]
        a.bar(range(len(ES)), [v[0] for v in vals], 0.7, yerr=[v[1] for v in vals], color=cols, capsize=3, error_kw={"ecolor": INK2, "lw": 1})
        for i, v in enumerate(vals):
            if v[2]: a.text(i, v[0] + v[1] + 0.3, f"{v[0]:.1f}", ha="center", fontsize=8, color=INK2)
        mb = ms("metrics_chrono", k)
        if mb[2]: a.axhline(mb[0], color="#00b894", lw=2, ls="--", label=f"code metrics + GBT: {mb[0]:.1f}"); a.legend(frameon=False, fontsize=8)
        ul = ms("unixcoder_chrono", k)
        if ul[2]: a.axhline(ul[0], color="#6a4ce2", lw=2, ls="-.", label=f"UniXcoder: {ul[0]:.1f}"); a.legend(frameon=False, fontsize=8)
        a.set_xticks(range(len(ES))); a.set_xticklabels([LBL[e] for e in ES], fontsize=8); a.set_title(name, fontsize=10, loc="left"); a.grid(axis="y", color=GRID)
    fig.suptitle("RQ3: ReVeal GGNN, same statement nodes, different edges (PrimeVul chronological split; mean ± s.d. over seeds; orange = no structure)", x=0.01, ha="left")
    fig.savefig("results/figs/rq3_edge_ablation.png", dpi=150, bbox_inches="tight"); plt.close(fig); print("saved results/figs/rq3_edge_ablation.png")
    fig, ax = plt.subplots(figsize=(8, 4.2)); SP = ["chrono", "random", "xproj"]; SPL = ["chronological", "random", "cross-project"]
    for j, (e, col) in enumerate([("full", "#257de0"), ("none", "#f47230")]):
        vals = [ms(f"ggnn_{e}_{s}", "prauc") for s in SP]; x = np.arange(3) + (j - 0.5) * 0.38
        ax.bar(x, [v[0] for v in vals], 0.36, yerr=[v[1] for v in vals], color=col, capsize=3, error_kw={"ecolor": INK2, "lw": 1}, label=f"GGNN, edges: {e}")
    for i, s in enumerate(SP):
        mb = ms(f"metrics_{s}", "prauc")
        if mb[2]: ax.plot([i - 0.4, i + 0.4], [mb[0]] * 2, color="#00b894", lw=2, ls="--", label="code metrics + GBT" if i == 0 else None)
        ul = ms(f"unixcoder_{s}", "prauc")
        if ul[2]: ax.plot([i - 0.4, i + 0.4], [ul[0]] * 2, color="#6a4ce2", lw=2, ls="-.", label="UniXcoder" if i == 0 else None)
        v = ms(f"devign_full_{s}", "prauc")
        if v[2]: ax.plot(i - 0.19, v[0], "D", ms=8, color="#00b894", mec="white", mew=2, label="Devign, full" if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels(SPL); ax.set_ylabel("Test PR-AUC (%)"); ax.grid(axis="y", color=GRID); ax.legend(frameon=False)
    ax.set_title("Does structure still help under realistic splits?", loc="left", fontsize=10)
    fig.savefig("results/figs/rq3_splits.png", dpi=150, bbox_inches="tight"); plt.close(fig); print("saved results/figs/rq3_splits.png")
if os.path.exists("results/rq3.log"):
    C = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open("results/rq3.log"):
        m = re.match(r"^(\S+) seed (\d+) epoch (\d+) loss ([\d.]+) valid PR-AUC ([\d.]+)", l)
        if m: C[m.group(1)][int(m.group(2))].append((int(m.group(3)), float(m.group(5))))
    if C:
        tags = sorted(C); n = len(tags); cols = 4; rows = (n + cols - 1) // cols
        fig, ax = plt.subplots(rows, cols, figsize=(4 * cols, 2.8 * rows), squeeze=False)
        SC = ["#257de0", "#f47230", "#00b894"]
        for a, tg in zip(ax.flat, tags):
            for i, (sd, c) in enumerate(sorted(C[tg].items())):
                e, v = zip(*c); a.plot(e, v, lw=2, color=SC[i % 3], label=f"seed {sd}")
            a.set_title(tg, fontsize=9, loc="left"); a.grid(axis="y", color=GRID); a.set_xlabel("epoch", fontsize=8)
        for a in list(ax.flat)[n:]: a.axis("off")
        ax.flat[0].legend(frameon=False, fontsize=8); fig.suptitle("Validation PR-AUC during training", x=0.01, ha="left")
        fig.tight_layout(); fig.savefig("results/figs/rq3_training_curves.png", dpi=130); plt.close(fig); print("saved results/figs/rq3_training_curves.png")
