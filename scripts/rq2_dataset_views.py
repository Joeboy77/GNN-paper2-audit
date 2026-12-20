# RQ2 extension (internal review, gap G3 of the research brief):
# view-level duplicates and label conflicts over all usable PrimeVul functions, at the feature level
# (node feature = the 169 values the model reads; edges = 12 types with multiplicity), and
# test functions whose view also occurs in the training split (view-level leakage).
# Candidates by Weisfeiler-Lehman hash, confirmed by exact isomorphism against each group's first member.
# Run from the repository root:  python3 scripts/rq2_dataset_views.py   (CPU only, uses 14 processes)
import sys, os, json, hashlib, signal
from collections import defaultdict, Counter
from multiprocessing import Pool
import numpy as np, networkx as nx
from networkx.algorithms.isomorphism import categorical_node_match, categorical_edge_match
sys.path.insert(0, "scripts")
from rq3_data import Shards

SPLITS = ("train", "valid", "test")
S = {sp: Shards(f"data/rq3/full/{sp}_*.npz") for sp in SPLITS}

def graph(sp, k):
    f, s, d, t = S[sp].view(k, "full")
    g = nx.DiGraph()
    for i, row in enumerate(f): g.add_node(i, x=hashlib.md5(np.ascontiguousarray(row, dtype=np.float32).tobytes()).hexdigest())
    E = defaultdict(list)
    for a, b, c in zip(s, d, t): E[(int(a), int(b))].append(int(c))
    for (a, b), cs in E.items(): g.add_edge(a, b, e=",".join(map(str, sorted(cs))))   # keeps types and multiplicity
    return g

def wl(job):
    sp, k = job
    g = graph(sp, k)
    return sp, k, nx.weisfeiler_lehman_graph_hash(g, node_attr="x", edge_attr="e", iterations=3), S[sp].meta(k)[1]

class TO(Exception): pass
def _alarm(*a): raise TO()
def iso(job):
    signal.signal(signal.SIGALRM, _alarm)
    (sp0, k0), members = job
    g0 = graph(sp0, k0); out = [(sp0, k0, True)]
    for sp, k in members:
        signal.alarm(10)
        try: ok = nx.is_isomorphic(g0, graph(sp, k), node_match=categorical_node_match("x", None), edge_match=categorical_edge_match("e", None))
        except TO: ok = None
        finally: signal.alarm(0)
        out.append((sp, k, ok))
    return out

if __name__ == "__main__":
    jobs = [(sp, k) for sp in SPLITS for k in range(len(S[sp]))]
    print("functions:", len(jobs), flush=True)
    with Pool(14) as P: H = P.map(wl, jobs, chunksize=200)
    label = {(sp, k): y for sp, k, h, y in H}
    groups = defaultdict(list)
    for sp, k, h, y in H: groups[h].append((sp, k))
    cand = [g for g in groups.values() if len(g) > 1]
    print("WL groups:", len(groups), "| candidate groups with >1 function:", len(cand), flush=True)
    with Pool(14) as P: V = P.map(iso, [(g[0], g[1:]) for g in cand], chunksize=20)
    # confirmed classes: members isomorphic to the group's first function; others become singletons
    classes, undecided = [], 0
    for res in V:
        cls = [(sp, k) for sp, k, ok in res if ok]; undecided += sum(ok is None for _, _, ok in res)
        if len(cls) > 1: classes.append(cls)
    N = len(jobs); in_cls = sum(len(c) for c in classes)
    mixed = [c for c in classes if len({label[m] for m in c}) == 2]
    best = N - in_cls + sum(max(Counter(label[m] for m in c).values()) for c in classes)
    print(f"\n== feature-level views over {N} usable functions")
    print(f"classes with >1 function: {len(classes)}, covering {in_cls} functions ({in_cls/N:.1%}); undecided comparisons: {undecided}")
    print(f"mixed-label classes: {len(mixed)}, covering {sum(len(c) for c in mixed)} functions; "
          f"minority-label functions (unavoidable errors): {sum(len(c) - max(Counter(label[m] for m in c).values()) for c in mixed)}")
    print(f"dataset-level ceiling (accuracy): {best}/{N} = {best/N:.4f}")
    vul_in_mixed = sum(label[m] == 1 for c in mixed for m in c)
    print(f"vulnerable functions in mixed classes: {vul_in_mixed} of {sum(label.values())}")
    # view-level leakage: test functions whose view also occurs in training
    trainview = {}
    for ci, c in enumerate(classes):
        for m in c: trainview[m] = ci
    tr_cls = defaultdict(list)
    for ci, c in enumerate(classes):
        for sp, k in c:
            if sp == "train": tr_cls[ci].append(label[(sp, k)])
    te = [(sp, k) for sp, k in jobs if sp == "test"]
    seen = [m for m in te if m in trainview and trainview[m] in tr_cls]
    same = sum(label[m] in tr_cls[trainview[m]] and len(set(tr_cls[trainview[m]])) == 1 for m in seen)
    conf = sum(len(set(tr_cls[trainview[m]] + [label[m]])) == 2 for m in seen)
    print(f"\n== view-level leakage: {len(seen)} of {len(te)} test functions ({len(seen)/len(te):.1%}) have a view that occurs in training; "
          f"{same} with the same label only, {conf} with a conflicting label; vulnerable among them: {sum(label[m] == 1 for m in seen)}")
    json.dump([k for sp, k in seen], open("results/rq2_test_seen_in_train.json", "w"))
    os.makedirs("results", exist_ok=True)
    json.dump({"N": N, "classes": len(classes), "in_classes": in_cls, "mixed": len(mixed), "ceiling": best / N,
               "test_seen": len(seen), "test_total": len(te), "test_seen_same": same, "test_seen_conflict": conf},
              open("results/rq2_dataset_views.json", "w"), indent=1)
