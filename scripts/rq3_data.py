# Compact storage of ReVeal statement-level graphs, and derivation of the model view per edge set.
# Node set = statement (CFG) nodes with at least one edge of ReVeal's 12 types (as in inputGeneration, full graph);
# features = one-hot(69 node types) + mean word2vec over nltk tokens. Edge sets vary only the edges.
import glob, numpy as np
ONEHOT = np.eye(69, dtype=np.float32)
# ReVeal edgeType_full ids: 1 IS_AST_PARENT 3 FLOWS_TO 4 DEF 5 USE 6 REACHES 7 CONTROLS 8 DECLARES 9 DOM 10 POST_DOM ...
SETS = {"full": set(range(1, 13)), "none": set(), "ast": {1}, "flows": {3}, "cdg": {7}, "ddg": {6}, "dom": {9, 10}}
class Shards:
    def __init__(self, pattern):
        self.parts = [dict(np.load(f, allow_pickle=False)) for f in sorted(glob.glob(pattern))]
        self.index = [(p, i) for p, s in enumerate(self.parts) for i in range(len(s["name"]))]
    def __len__(self): return len(self.index)
    def meta(self, k):
        p, i = self.index[k]; s = self.parts[p]; return str(s["name"][i]), int(s["label"][i]), str(s["project"][i])
    def view(self, k, eset="full"):
        p, i = self.index[k]; s = self.parts[p]
        a, b = s["n_off"][i], s["n_off"][i + 1]; ea, eb = s["e_off"][i], s["e_off"][i + 1]
        if b - a == 0 or b - a >= 500 or eb - ea == 0: return None
        src, dst, et = s["e_src"][ea:eb], s["e_dst"][ea:eb], s["e_type"][ea:eb]
        keep = np.unique(np.concatenate([src, dst]))
        remap = -np.ones(b - a, dtype=np.int64); remap[keep] = np.arange(len(keep))
        feats = np.concatenate([ONEHOT[s["n_type"][a:b][keep] - 1], s["n_vec"][a:b][keep]], axis=1)
        m = np.isin(et, list(SETS[eset])) if SETS[eset] else np.zeros(len(et), bool)
        return feats, remap[src[m]], remap[dst[m]], et[m].astype(np.int64) - 1
