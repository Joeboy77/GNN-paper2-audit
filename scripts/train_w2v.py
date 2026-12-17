# word2vec as in ReVeal's Vuld_SySe/word2vec_train.py: whitespace-split code, min_count=1,
# then 100 extra passes. Trained on PrimeVul train only. Window 10 and size 100 follow ReVeal's paper (Table 2).
import json, time
from gensim.models import Word2Vec
t = time.time()
sentences = [[tok.strip() for tok in json.loads(l)["func"].split()] for l in open("data/primevul/primevul_train.jsonl")]
print("functions", len(sentences), "tokens", sum(map(len, sentences)), flush=True)
m = Word2Vec(sentences, min_count=1, workers=14, size=100, window=10)
for i in range(100):
    m.train(sentences, total_examples=len(sentences), epochs=1)
    if i % 10 == 0: print("pass", i, round(time.time() - t), "s", flush=True)
m.save("data/w2v/primevul_train.100")
print("vocabulary", len(m.wv.vocab), "done in", round(time.time() - t), "s")