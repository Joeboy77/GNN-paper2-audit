# RQ1 robustness: stratify by project x log2(length); separate outcomes. Mantel-Haenszel OR (vulnerable vs benign).
import csv, sys, json, math, collections
rows = list(csv.DictReader(open("results/pv_full_coverage.csv")))
proj = {}
for split in ["train", "valid", "test"]:
    for i, l in enumerate(open(f"data/primevul/primevul_{split}.jsonl")):
        proj[f"{split}_{i:06d}"] = json.loads(l)["project"]
def code_lines(name):
    n = 0
    for s in open(f"data/pv_full/raw_code/{name}", errors="ignore"):
        s = s.strip()
        if s and not s.startswith(("//", "/*", "*", "#")) and s not in ("{", "}"): n += 1
    return n
for r in rows:
    r["len"] = code_lines(r["name"]); r["proj"] = proj[r["name"][:-4]]
    r["lbin"] = int(math.log2(r["len"] + 1))
OUT = {"usable": lambda c: c == "usable",
       "joern_failure (skipped/crash/timeout)": lambda c: c in ("no_function", "crash", "timeout", "no_output"),
       "too_large (>=500 statements)": lambda c: c == "too_large",
       "unknown_node_type": lambda c: c == "unknown_node_type"}
def mh(key, outcome):
    S = collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        y = outcome(r["category"]); v = r["label"] == "1"
        S[key(r)][(0 if y else 1) if v else (2 if y else 3)] += 1
    num = den = sa = sea = sva = 0; used = 0
    for a, b, c, d in S.values():
        n = a + b + c + d
        if n < 2 or a + b == 0 or c + d == 0: continue
        used += 1; num += a * d / n; den += b * c / n; sa += a
        sea += (a + b) * (a + c) / n; sva += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
    orr = num / den if den else float("nan"); chi = (abs(sa - sea) - 0.5) ** 2 / sva if sva else 0
    return orr, chi, math.erfc(math.sqrt(chi / 2)), used
nv = sum(r["label"] == "1" for r in rows); nb = len(rows) - nv
print(f"projects: {len(set(r['proj'] for r in rows))}   functions: {len(rows)}")
print(f"\n{'outcome':40s} {'vul %':>7s} {'ben %':>7s} | {'OR len':>7s} {'p':>9s} | {'OR proj x len':>13s} {'p':>9s} {'strata':>6s}")
for name, f in OUT.items():
    pv = 100 * sum(f(r["category"]) for r in rows if r["label"] == "1") / nv
    pb = 100 * sum(f(r["category"]) for r in rows if r["label"] == "0") / nb
    o1, _, p1, _ = mh(lambda r: r["lbin"], f)
    o2, _, p2, k = mh(lambda r: (r["proj"], r["lbin"]), f)
    print(f"{name:40s} {pv:7.2f} {pb:7.2f} | {o1:7.2f} {p1:9.1e} | {o2:13.2f} {p2:9.1e} {k:6d}")
print("\nOR = odds for vulnerable / odds for benign within the same stratum (Mantel-Haenszel).")
print("For 'usable', OR < 1 means vulnerable code is dropped more; for failure outcomes, OR > 1 means it fails more.")
print(f"\n{'log2 length bin':>16s} {'vul n':>7s} {'vul usable':>10s} {'ben n':>8s} {'ben usable':>10s}")
B = collections.defaultdict(lambda: [0, 0, 0, 0])
for r in rows:
    u = r["category"] == "usable"; v = r["label"] == "1"
    B[r["lbin"]][(0 if u else 1) if v else (2 if u else 3)] += 1
for k in sorted(B):
    a, b, c, d = B[k]
    print(f"{f'{2**k - 1}-{2**(k+1) - 2} lines':>16s} {a+b:7d} {100*a/max(a+b,1):9.1f}% {c+d:8d} {100*c/max(c+d,1):9.1f}%")
