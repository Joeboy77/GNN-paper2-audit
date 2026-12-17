# Does Joern silently drop code? (1) For pairs with identical views, are the changed lines covered by any node?
# (2) For all usable functions, what share of code lines has at least one Joern node?
import csv, difflib, collections, statistics, sys
csv.field_size_limit(10**9)
base = "data/pv_pairs"
def is_code(s):
    s = s.strip()
    return bool(s) and not s.startswith(("//", "/*", "*", "#")) and s not in ("{", "}", "};", "*/")
def node_lines(name):
    L = set()
    for n in csv.DictReader(open(f"{base}/out/{name}/fn/{name}/nodes.csv", errors="ignore"), delimiter="\t"):
        loc = (n.get("location") or "").strip()
        if loc: L.add(int(loc.split(":")[0]))
    return L
src = lambda name: open(f"{base}/raw_code/{name}", errors="ignore").read().splitlines()
# part 1
rows, lab = [], collections.Counter()
for r in csv.DictReader(open("results/rq2_pairs.csv")):
    if r["full_bag"] != "1": continue
    nv, np_ = f"{r['split']}_{r['pair']}_1.c", f"{r['split']}_{r['pair']}_0.c"
    V, P = src(nv), src(np_)
    cv, cp = set(), set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, V, P, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"): cv |= {i + 1 for i in range(i1, i2) if is_code(V[i])}
        if tag in ("replace", "insert"): cp |= {j + 1 for j in range(j1, j2) if is_code(P[j])}
    Lv, Lp = node_lines(nv), node_lines(np_)
    hit = len(cv & Lv) + len(cp & Lp); tot = len(cv) + len(cp)
    k = "no changed code lines" if tot == 0 else ("changed lines have NO nodes" if hit == 0 else ("some changed lines have nodes" if hit < tot else "all changed lines have nodes"))
    lab[k] += 1
    rows.append(dict(pair=f"{r['split']}_{r['pair']}", seq=r["full_seq"], changed_code_lines=tot, with_nodes=hit,
                     func_lines=len(V), last_node_line=max(Lv) if Lv else 0, verdict=k))
with open("results/partial_parse_identical.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("== identical pairs (full/bag):", len(rows))
for k, v in lab.most_common(): print(f"  {k:32s} {v}")
print("  pairs where last node line < 50% of function length:", sum(1 for r in rows if r["last_node_line"] < 0.5 * r["func_lines"]))
# part 2
cov = [r for r in csv.DictReader(open("results/pv_pairs_coverage.csv")) if r["category"] == "usable"]
fr, short = [], 0
for r in cov:
    S = src(r["name"]); code = {i + 1 for i, s in enumerate(S) if is_code(s)}
    if not code: continue
    L = node_lines(r["name"]); fr.append(len(code & L) / len(code))
    if L and max(L) < 0.5 * len(S): short += 1
print("== all usable functions:", len(fr))
print(f"  median share of code lines with a node: {100*statistics.median(fr):.1f}%")
for t in (0.9, 0.75, 0.5, 0.25): print(f"  functions with < {int(t*100)}% of code lines covered: {sum(x < t for x in fr)} ({100*sum(x < t for x in fr)/len(fr):.1f}%)")
print(f"  functions whose last node is before the middle of the function: {short} ({100*short/len(fr):.1f}%)")
