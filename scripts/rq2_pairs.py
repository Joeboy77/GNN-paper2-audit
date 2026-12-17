# RQ2: is the ReVeal/Devign model view of a vulnerable function identical to that of its patch?
# View rules follow inputGeneration() in ReVeal's create_ggnn_data.py.
import csv, sys, collections, signal
from multiprocessing import Pool
import networkx as nx, nltk
from networkx.algorithms.isomorphism import categorical_node_match, categorical_multiedge_match
csv.field_size_limit(10**9)
base, covcsv, outcsv = sys.argv[1], sys.argv[2], sys.argv[3]
EFULL = {"IS_AST_PARENT","IS_CLASS_OF","FLOWS_TO","DEF","USE","REACHES","CONTROLS","DECLARES","DOM",
         "POST_DOM","IS_FUNCTION_OF_AST","IS_FUNCTION_OF_CFG"}
# name: (edge types, keep all nodes?)  -- ReVeal: full uses cfg_only=False (statement nodes only), others cfg_only=True
SETS = {"full": (EFULL, False), "control": ({"FLOWS_TO","CONTROLS"}, True),
        "data": ({"DEF","USE","REACHES"}, True), "cd": ({"DEF","USE","REACHES","FLOWS_TO","CONTROLS"}, True),
        "ast": ({"IS_AST_PARENT"}, True)}
FEATS = ["type", "bag", "seq"]
PATHS = {}
for _l in open(f"{base}/status.txt"):
    _x = _l.split(); PATHS[_x[0]] = _x[2] if len(_x) > 2 else f"out/{_x[0]}/fn/{_x[0]}"
TOK = {}
def toks(code):
    if code not in TOK: TOK[code] = tuple(nltk.word_tokenize(code.strip()))
    return TOK[code]
def load(name):
    d = f"{base}/{PATHS[name]}"
    rd = lambda f: list(csv.DictReader(open(f"{d}/{f}", errors="ignore"), delimiter="\t"))
    return rd("nodes.csv"), rd("edges.csv")
def view(nodes, edges, etypes, keep_all, feat):
    kept = {}
    for n in nodes:
        cfg = (n.get("isCFGNode") or "").strip()
        if (not keep_all and cfg in ("", "False")) or n["type"] == "File": continue
        t = toks(n["code"] or "")
        kept[n["key"]] = n["type"] if feat == "type" else n["type"] + "|" + " ".join(sorted(t) if feat == "bag" else t)
    if len(kept) == 0 or len(kept) >= 500: return None
    G = nx.MultiDiGraph()
    for e in edges:
        if e["type"] in etypes and e["start"] in kept and e["end"] in kept:
            G.add_node(e["start"], a=kept[e["start"]]); G.add_node(e["end"], a=kept[e["end"]])
            G.add_edge(e["start"], e["end"], t=e["type"])
    return G if G.number_of_edges() else None
def wl(G):
    H = nx.DiGraph(); H.add_nodes_from((n, {"a": d["a"].encode("unicode_escape").decode("ascii")}) for n, d in G.nodes(data=True))
    m = collections.defaultdict(list)
    for u, v, d in G.edges(data=True): m[(u, v)].append(d["t"])
    for (u, v), ts in m.items(): H.add_edge(u, v, t=",".join(sorted(ts)))
    return nx.weisfeiler_lehman_graph_hash(H, node_attr="a", edge_attr="t")
NM, EM = categorical_node_match("a", None), categorical_multiedge_match("t", None)
class TO(Exception): pass
def _alarm(*a): raise TO()
def same(G1, G2):
    # returns 0 (different), 1 (proven identical), or "U" (WL-identical, exact test timed out)
    if (G1.number_of_nodes(), G1.number_of_edges()) != (G2.number_of_nodes(), G2.number_of_edges()): return 0
    if wl(G1) != wl(G2): return 0
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(10)
    try: return int(nx.is_isomorphic(G1, G2, node_match=NM, edge_match=EM))
    except TO: return "U"
    finally: signal.alarm(0)
cov = list(csv.DictReader(open(covcsv)))
pairs = collections.defaultdict(dict)
for r in cov: pairs[(r["split"], r["pair"])][int(r["label"])] = r
todo = [k for k, p in pairs.items() if p.get(0, {}).get("category") == "usable" and p.get(1, {}).get("category") == "usable"]
cols = [f"{s}_{f}" for s in SETS for f in FEATS]
def work(k):
    p = pairs[k]; a, b = load(p[1]["name"]), load(p[0]["name"])
    srcA = open(f"{base}/raw_code/{p[1]['name']}").read(); srcB = open(f"{base}/raw_code/{p[0]['name']}").read()
    row = {"split": k[0], "pair": k[1], "raw_equal": int(srcA == srcB)}
    for s, (et, ka) in SETS.items():
        for f in FEATS:
            GA, GB = view(*a, et, ka, f), view(*b, et, ka, f)
            row[f"{s}_{f}"] = "NA" if GA is None or GB is None else same(GA, GB)
    return row
out = []
with Pool(14) as pool:
    for i, row in enumerate(pool.imap_unordered(work, sorted(todo), chunksize=4)):
        out.append(row)
        if i % 250 == 0: print("done", i, "/", len(todo), flush=True)
out.sort(key=lambda r: (r["split"], r["pair"]))
summ = collections.Counter()
for r in out:
    for c in cols:
        v = r[c]
        if v == "NA": continue
        summ[(c, "n")] += 1; summ[(c, "eq")] += (v == 1); summ[(c, "u")] += (v == "U")
with open(outcsv, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["split", "pair", "raw_equal"] + cols); w.writeheader(); w.writerows(out)
print("pairs:", len(out), " raw text identical:", sum(r["raw_equal"] for r in out))
print(f"{'edge set':8s} {'feat':5s} {'pairs':>6s} {'proven':>7s} {'undecided':>9s} {'% proven':>8s} {'% upper':>8s} {'P-C ceil':>8s}")
for s in SETS:
    for f in FEATS:
        c = f"{s}_{f}"; n, e, u = summ[(c, "n")], summ[(c, "eq")], summ[(c, "u")]
        if n: print(f"{s:8s} {f:5s} {n:6d} {e:7d} {u:9d} {100*e/n:8.1f} {100*(e+u)/n:8.1f} {100*(1-e/n):7.1f}%")
eq = [f"{r['split']}_p{r['pair']}" for r in out if r["full_bag"] == 1][:8]
print("examples identical under full/bag:", eq)
