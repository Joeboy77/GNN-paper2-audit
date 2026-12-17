# RQ2 at feature level for ReVeal/Devign as published (full graph):
# word2vec is trained on whitespace-split code (ReVeal word2vec_train.py) but applied to nltk tokens
# (create_ggnn_data.py). A node's text feature = sum of in-vocabulary token vectors / number of all tokens.
# Two nodes get identical features if type, in-vocabulary token multiset and total token count agree.
import csv, sys, json, collections, signal
from multiprocessing import Pool
import networkx as nx, nltk
from networkx.algorithms.isomorphism import categorical_node_match, categorical_multiedge_match
csv.field_size_limit(10**9)
base, covcsv, outcsv = sys.argv[1], sys.argv[2], sys.argv[3]
EFULL = {"IS_AST_PARENT","IS_CLASS_OF","FLOWS_TO","DEF","USE","REACHES","CONTROLS","DECLARES","DOM",
         "POST_DOM","IS_FUNCTION_OF_AST","IS_FUNCTION_OF_CFG"}
VT, VA = set(), set()
for split in ["train", "valid", "test"]:
    for l in open(f"data/primevul/primevul_{split}.jsonl"):
        ws = {t.strip() for t in json.loads(l)["func"].split()}
        VA |= ws
        if split == "train": VT |= ws
print("vocabulary: train only", len(VT), " all splits", len(VA), flush=True)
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
def attr(t, tk, feat):
    if feat == "bag": return t + "|" + " ".join(sorted(tk))
    V = VT if feat == "w2v_train" else VA
    return t + "|" + " ".join(sorted(x for x in tk if x in V)) + "|" + str(len(tk))
def view(nodes, edges, feat):
    kept = {}
    for n in nodes:
        if (n.get("isCFGNode") or "").strip() in ("", "False") or n["type"] == "File": continue
        kept[n["key"]] = attr(n["type"], toks(n["code"] or ""), feat)
    G = nx.MultiDiGraph()
    for e in edges:
        if e["type"] in EFULL and e["start"] in kept and e["end"] in kept:
            G.add_node(e["start"], a=kept[e["start"]]); G.add_node(e["end"], a=kept[e["end"]])
            G.add_edge(e["start"], e["end"], t=e["type"])
    return G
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
    if (G1.number_of_nodes(), G1.number_of_edges()) != (G2.number_of_nodes(), G2.number_of_edges()): return 0
    if wl(G1) != wl(G2): return 0
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(10)
    try: return int(nx.is_isomorphic(G1, G2, node_match=NM, edge_match=EM))
    except TO: return "U"
    finally: signal.alarm(0)
FEATS = ["bag", "w2v_all", "w2v_train"]
cov = list(csv.DictReader(open(covcsv)))
pairs = collections.defaultdict(dict)
for r in cov: pairs[(r["split"], r["pair"])][int(r["label"])] = r
todo = sorted(k for k, p in pairs.items() if p.get(0, {}).get("category") == "usable" and p.get(1, {}).get("category") == "usable")
def work(k):
    p = pairs[k]; a, b = load(p[1]["name"]), load(p[0]["name"])
    row = {"split": k[0], "pair": k[1]}
    st = collections.Counter()
    for nodes in (a[0], b[0]):
        for n in nodes:
            if (n.get("isCFGNode") or "").strip() in ("", "False") or n["type"] == "File": continue
            tk = toks(n["code"] or ""); st["nodes"] += 1; st["tokens"] += len(tk)
            st["oov_train"] += sum(x not in VT for x in tk); st["oov_all"] += sum(x not in VA for x in tk)
            if tk and all(x not in VT for x in tk): st["node_all_oov_train"] += 1
    for f in FEATS: row[f] = same(view(*a, f), view(*b, f))
    return row, st
out, ST = [], collections.Counter()
with Pool(10) as pool:
    for i, (row, st) in enumerate(pool.imap_unordered(work, todo, chunksize=4)):
        out.append(row); ST.update(st)
        if i % 500 == 0: print("done", i, "/", len(todo), flush=True)
out.sort(key=lambda r: (r["split"], r["pair"]))
with open(outcsv, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["split", "pair"] + FEATS); w.writeheader(); w.writerows(out)
print(f"\nstatement tokens seen by the GNN: {ST['tokens']}")
print(f"  out of vocabulary (train-only word2vec): {100*ST['oov_train']/ST['tokens']:.1f}%")
print(f"  out of vocabulary (word2vec on all splits, ReVeal default): {100*ST['oov_all']/ST['tokens']:.1f}%")
print(f"  statements whose tokens are ALL out of vocabulary (text part = zero vector): {100*ST['node_all_oov_train']/ST['nodes']:.1f}%")
print(f"\n{'feature':10s} {'pairs':>6s} {'identical':>9s} {'undecided':>9s} {'%':>6s} {'P-C ceiling':>11s}")
for f in FEATS:
    e = sum(r[f] == 1 for r in out); u = sum(r[f] == "U" for r in out); n = len(out)
    print(f"{f:10s} {n:6d} {e:9d} {u:9d} {100*e/n:6.1f} {100*(1-e/n):10.1f}%")
