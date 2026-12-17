# RQ1: classify every function by whether ReVeal's create_ggnn_data.py would turn it into a GNN input.
# Rules copied from inputGeneration(): keep CFG nodes except File; drop if 0 or >=500 kept nodes or no edges.
import csv, os, sys, collections
csv.field_size_limit(10**9)
TYPES = set("""AndExpression Sizeof Identifier ForInit ReturnStatement SizeofOperand InclusiveOrExpression
PtrMemberAccess AssignmentExpression ParameterList IdentifierDeclType SizeofExpression SwitchStatement IncDec
Function BitAndExpression UnaryExpression DoStatement GotoStatement Callee OrExpression ShiftExpression Decl
CFGErrorNode WhileStatement InfiniteForNode RelationalExpression CFGExitNode Condition BreakStatement
CompoundStatement UnaryOperator CallExpression CastExpression ConditionalExpression ArrayIndexing
PostIncDecOperationExpression Label ArgumentList EqualityExpression ReturnType Parameter Argument Symbol
ParameterType Statement AdditiveExpression PrimaryExpression DeclStmt CastTarget IdentifierDeclStatement
IdentifierDecl CFGEntryNode TryStatement Expression ExclusiveOrExpression ClassDef File UnaryOperationExpression
ClassDefStatement FunctionDef IfStatement MultiplicativeExpression ContinueStatement MemberAccess
ExpressionStatement ForStatement InitializerList ElseStatement""".split())
EFULL = {"IS_AST_PARENT","IS_CLASS_OF","FLOWS_TO","DEF","USE","REACHES","CONTROLS","DECLARES","DOM",
         "POST_DOM","IS_FUNCTION_OF_AST","IS_FUNCTION_OF_CFG"}
base, outcsv = sys.argv[1], sys.argv[2]
status, paths = {}, {}
for l in open(f"{base}/status.txt"):
    x = l.split(); status[x[0]] = x[1]; paths[x[0]] = x[2] if len(x) > 2 else f"out/{x[0]}/fn/{x[0]}"
rows = []
for name, code in sorted(status.items()):
    split, pair, lab = name[:-2].split("_")
    nd = f"{base}/{paths[name]}"
    lp = f"{base}/logs/{name}.log"
    log = open(lp, errors="ignore").read() if os.path.exists(lp) else ""
    r = dict(name=name, split=split, pair=pair, label=int(lab), exit=int(code),
             parse_error=int("Error parsing function" in log), n_nodes=0, n_cfg=0, n_edges=0, unknown="")
    if code == "124": cat = "timeout"
    elif code != "0": cat = "crash"
    elif not os.path.exists(nd + "/nodes.csv"): cat = "no_output"
    else:
        nodes = list(csv.DictReader(open(nd + "/nodes.csv", errors="ignore"), delimiter="\t"))
        kept, unknown = {}, set()
        for n in nodes:
            cfg = (n.get("isCFGNode") or "").strip()
            if cfg in ("", "False") or n["type"] == "File": continue
            if n["type"] not in TYPES: unknown.add(n["type"])
            kept[n["key"]] = n["type"]
        ne = 0
        if os.path.exists(nd + "/edges.csv"):
            for e in csv.DictReader(open(nd + "/edges.csv", errors="ignore"), delimiter="\t"):
                if e["type"] in EFULL and e["start"] in kept and e["end"] in kept: ne += 1
        r.update(n_nodes=len(nodes), n_cfg=len(kept), n_edges=ne, unknown=";".join(sorted(unknown)))
        if not any(n["type"] == "Function" for n in nodes): cat = "no_function"
        elif unknown: cat = "unknown_node_type"
        elif len(kept) == 0: cat = "no_cfg_nodes"
        elif len(kept) >= 500: cat = "too_large"
        elif ne == 0: cat = "no_edges"
        else: cat = "usable"
    r["category"] = cat
    rows.append(r)
with open(outcsv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("functions:", len(rows))
tab = collections.Counter((r["category"], r["label"]) for r in rows)
cats = sorted({c for c, _ in tab})
print(f"{'category':20s} {'vuln(1)':>8s} {'patched(0)':>10s}")
for c in cats: print(f"{c:20s} {tab[(c,1)]:8d} {tab[(c,0)]:10d}")
for lab in (1, 0):
    n = sum(1 for r in rows if r["label"] == lab); u = tab[("usable", lab)]
    if n: print(f"usable label {lab}: {u}/{n} = {100*u/n:.1f}%")
pairs = collections.defaultdict(dict)
for r in rows: pairs[(r["split"], r["pair"])][r["label"]] = r["category"]
both = sum(1 for p in pairs.values() if p.get(0) == "usable" and p.get(1) == "usable")
print(f"pairs with both sides usable: {both}/{len(pairs)} = {100*both/len(pairs):.1f}%")
unk = collections.Counter(t for r in rows for t in r["unknown"].split(";") if t)
if unk: print("unknown node types:", unk.most_common(10))
print("parse-error messages:", sum(r["parse_error"] for r in rows))

import math
u1, n1 = tab[("usable", 1)], sum(1 for r in rows if r["label"] == 1)
u0, n0 = tab[("usable", 0)], sum(1 for r in rows if r["label"] == 0)
a, b, c, d = u1, n1 - u1, u0, n0 - u0
chi = (a*d - b*c)**2 * (a+b+c+d) / ((a+b)*(c+d)*(a+c)*(b+d)) if min(a+b, c+d, a+c, b+d) > 0 else 0
print(f"usable rate vulnerable {100*u1/n1:.2f}% vs benign {100*u0/n0:.2f}%  chi2={chi:.1f}  p={math.erfc(math.sqrt(chi/2)):.2e}")
