# RQ1: is a vulnerable function less likely to become a GNN input than a benign one of the same length?
# Stratify by function length (deciles of code lines); Mantel-Haenszel odds ratio and test.
import csv, sys, math, collections
cov, rawdir = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(cov)))
def code_lines(name):
    n = 0
    for s in open(f"{rawdir}/{name}", errors="ignore"):
        s = s.strip()
        if s and not s.startswith(("//", "/*", "*", "#")) and s not in ("{", "}"): n += 1
    return n
for r in rows: r["len"] = code_lines(r["name"])
L = sorted(r["len"] for r in rows); cuts = [L[int(len(L) * q / 10)] for q in range(1, 10)]
binof = lambda x: sum(x > c for c in cuts)
S = collections.defaultdict(lambda: [0, 0, 0, 0])   # a: vul usable, b: vul dropped, c: ben usable, d: ben dropped
for r in rows:
    u = r["category"] == "usable"; v = r["label"] == "1"
    S[binof(r["len"])][(0 if u else 1) if v else (2 if u else 3)] += 1
print(f"{'length bin':>16s} {'vul n':>7s} {'vul usable':>10s} {'ben n':>8s} {'ben usable':>10s}")
num = den = sa = sea = sva = 0
for k in sorted(S):
    a, b, c, d = S[k]; n = a + b + c + d
    lo = 0 if k == 0 else cuts[k - 1] + 1; hi = cuts[k] if k < 9 else L[-1]
    print(f"{f'{lo}-{hi} lines':>16s} {a+b:7d} {100*a/max(a+b,1):9.1f}% {c+d:8d} {100*c/max(c+d,1):9.1f}%")
    if n > 1:
        num += a * d / n; den += b * c / n; sa += a
        sea += (a + b) * (a + c) / n; sva += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
orr = num / den if den else float("nan"); chi = (abs(sa - sea) - 0.5) ** 2 / sva if sva else 0
print(f"Mantel-Haenszel odds ratio (vulnerable vs benign, being usable): {orr:.2f}   chi2={chi:.1f}   p={math.erfc(math.sqrt(chi/2)):.2e}")
print("OR < 1 means a vulnerable function is less likely to become a GNN input than a benign one of similar length.")
tab = collections.Counter((r["category"], r["label"]) for r in rows)
nv = sum(1 for r in rows if r["label"] == "1"); nb = len(rows) - nv
print("\ncategory rates:  vulnerable / benign")
for c in sorted({c for c, _ in tab}): print(f"  {c:20s} {100*tab[(c,'1')]/nv:6.2f}% / {100*tab[(c,'0')]/nb:6.2f}%")
