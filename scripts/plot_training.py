# Plot training curves and test results from results/train_<model>.log (safe to run during training).
import re, json, os, collections
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
SEED_COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MODEL_COL = collections.defaultdict(lambda: "#00b894", {"ggnn": "#257de0", "devign": "#f47230"})
NAME = collections.defaultdict(lambda: "Devign (lr 1e-3, wd 0)", {"ggnn": "ReVeal GGNN", "devign": "Devign (released settings)"})
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})
LINE = re.compile(r"^(\S+) seed (\d+) epoch (\d+) loss ([\d.]+) valid F1 ([\d.]+) best")
os.makedirs("results/figs", exist_ok=True)
results = {}
import glob
for model in sorted(x[len("results/train_"):-4] for x in glob.glob("results/train_*.log")):
    p = f"results/train_{model}.log"
    if not os.path.exists(p): continue
    curves = collections.defaultdict(list); res = []
    for l in open(p):
        m = LINE.match(l)
        if m: curves[int(m.group(2))].append((int(m.group(3)), float(m.group(4)), float(m.group(5))))
        if l.startswith("RESULT "): res.append(json.loads(l[7:]))
    results[model] = res
    if not curves: continue
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, (seed, c) in enumerate(sorted(curves.items())):
        ep, loss, f1 = zip(*c); col = SEED_COL[i % len(SEED_COL)]
        ax[0].plot(ep, loss, color=col, lw=2, label=f"seed {seed}")
        ax[1].plot(ep, f1, color=col, lw=2, label=f"seed {seed}")
        b = max(range(len(f1)), key=lambda k: f1[k])
        ax[1].plot(ep[b], f1[b], "o", ms=8, color=col, mec="white", mew=2)
    ax[0].set(title="Training loss per example", xlabel="epoch", ylabel="BCE loss")
    ax[1].set(title="Validation F1 (dot = epoch kept)", xlabel="epoch", ylabel="F1", ylim=(0, 1))
    for a in ax: a.grid(axis="y", color=GRID); a.legend(frameon=False, fontsize=9)
    fig.suptitle(f"{NAME[model]} on PrimeVul pairs (6,876 training functions)", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"results/figs/{model}_training.png", dpi=150); plt.close(fig)
    print("saved", f"results/figs/{model}_training.png")
done = {m: r for m, r in results.items() if r}
if done:
    import numpy as np
    keys = ["acc", "f1", "P-C", "P-V", "P-B", "P-R"]; labels = ["Accuracy", "F1", "P-C\n(pair correct)", "P-V\n(both vuln.)", "P-B\n(both benign)", "P-R\n(reversed)"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 1]})
    w = 0.8 / len(done); x = np.arange(len(keys))
    for j, (m, r) in enumerate(done.items()):
        mu = [100 * np.mean([q[k] for q in r]) for k in keys]; sd = [100 * np.std([q[k] for q in r]) for k in keys]
        bars = ax[0].bar(x + (j - (len(done) - 1) / 2) * w, mu, w * 0.92, yerr=sd, capsize=3, color=MODEL_COL[m],
                         error_kw={"ecolor": INK2, "lw": 1}, label=f"{NAME[m]} ({len(r)} seeds)")
        for xi, v in zip(x + (j - (len(done) - 1) / 2) * w, mu): ax[0].text(xi, v + 2, f"{v:.0f}", ha="center", fontsize=8, color=INK2)
        fl = [100 * q["functions_flipping_with_node_order"] / q["n_test"] for q in r]
        ax[1].bar(j, np.mean(fl), 0.6, yerr=np.std(fl), capsize=3, color=MODEL_COL[m], error_kw={"ecolor": INK2, "lw": 1})
        ax[1].text(j, np.mean(fl) + 0.5, f"{np.mean(fl):.1f}%", ha="center", fontsize=9, color=INK)
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels); ax[0].set(ylabel="% of test functions / pairs", ylim=(0, 105),
        title="Test results (mean ± s.d. over seeds). P-C ceiling from identical views: 97.1%")
    ax[0].legend(frameon=False); ax[0].grid(axis="y", color=GRID)
    ax[1].set_xticks(range(len(done))); ax[1].set_xticklabels([NAME[m] for m in done])
    ax[1].set(title="Prediction flips when only\nnode order changes (10 orders)", ylabel="% of test functions"); ax[1].grid(axis="y", color=GRID)
    fig.savefig("results/figs/test_results.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print("saved results/figs/test_results.png")
