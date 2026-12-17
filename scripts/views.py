# Shared ReVeal/Devign model-view code (full graph), as in create_ggnn_data.inputGeneration.
import csv, collections, signal
import networkx as nx, nltk
from networkx.algorithms.isomorphism import categorical_node_match, categorical_multiedge_match
csv.field_size_limit(10**9)
EFULL = {"IS_AST_PARENT","IS_CLASS_OF","FLOWS_TO","DEF","USE","REACHES","CONTROLS","DECLARES","DOM",
         "POST_DOM","IS_FUNCTION_OF_AST","IS_FUNCTION_OF_CFG"}
def paths(base):
    P = {}
    for l in open(f"{base}/status.txt"):
        x = l.split(); P[x[0]] = x[2] if len(x) > 2 else f"out/{x[0]}/fn/{x[0]}"
    return P
TOK = {}
def toks(code):
    if code not in TOK: TOK[code] = tuple(nltk.word_tokenize(code.strip()))
    return TOK[code]
def load(base, P, name):
    d = f"{base}/{P[name]}"
    rd = lambda f: list(csv.DictReader(open(f"{d}/{f}", errors="ignore"), delimiter="\t"))
    return rd("nodes.csv"), rd("edges.csv")
def view(nodes, edges, feat):
    kept = {}
    for n in nodes:
        if (n.get("isCFGNode") or "").strip() in ("", "False") or n["type"] == "File": continue
        t = toks(n["code"] or "")
        kept[n["key"]] = n["type"] if feat == "type" else n["type"] + "|" + " ".join(sorted(t) if feat == "bag" else t)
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
