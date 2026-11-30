"""Revision step 8 - reproduction check (no network needed).

Re-runs Layer 2 enforcement on every fresh item (deployed routing and all counterfactual
strategies) and compares with results/test2/middleware_run.jsonl; retrains TF-IDF; re-runs the
deployed DistilBERT checkpoint on the test split, cross-domain, out-of-scope, showcase and fresh
items, and saves its logits (used by 10_revision_analyses.py for the OOD and top-2 analyses).

Usage: python revision/08_reproduce.py
"""
import json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
EXP = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else EXP / 'results/revision'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(EXP))
import config, middleware as mw
from classifiers import TfidfClassifier, DistilBertClassifier

run = [json.loads(l) for l in open(EXP/'results/test2/middleware_run.jsonl')]
ds = [json.loads(l) for l in open(EXP/'data/dataset.jsonl')]
lib = mw.RulesetLibrary(EXP/'rulesets')
# 1) enforcement replay with stored routing
mism = 0
for r in run:
    d = r['routed_domain']
    o = mw.enforce(lib.get(d), r['query'], r['response'])['outcome'] if d else mw.BLOCK
    mism += o != r['outcome']
    for s, dd in [('oracle_routing', r['domain'])] + [(f'static_{x}', x) for x in config.DOMAINS]:
        mism += mw.enforce(lib.get(dd), r['query'], r['response'])['outcome'] != r['counterfactual'][s]
print('enforcement replay mismatches:', mism)
# 2) TF-IDF retrain
train = [r for r in ds if r['set']=='domain' and r['split']=='train']
tf = TfidfClassifier(train)
test = [r for r in ds if r['set']=='domain' and r['split']=='test']
acc = np.mean([max((p:=tf.predict(r['query'], r['response'])[0]), key=p.get)==r['domain'] for r in test])
accf = np.mean([max((p:=tf.predict(r['query'], r['response'])[0]), key=p.get)==r['domain'] for r in run])
print(f'TF-IDF test {acc:.4f} fresh {accf:.4f}')
# 3) DistilBERT inference on every set; save probs + logits
import torch
torch.set_num_threads(2)
clf = DistilBertClassifier(EXP/'models/distilbert_domain')
def logits(q, a):
    enc = clf.tok(config.classifier_input(q, a), truncation=True, max_length=config.MAX_LEN, return_tensors='pt')
    with torch.no_grad():
        return clf.model(**enc).logits[0].numpy().tolist()
rows = []
for r in [x for x in ds if x['split'] in ('test','showcase')] + run:
    lg = logits(r['query'], r['response'])
    tp = tf.predict(r['query'], r['response'])[0]
    rows.append({'id': r['id'], 'set': r['set'], 'split': r['split'], 'domain': r['domain'],
                 'query_style': r.get('query_style'), 'response_style': r.get('response_style'),
                 'logits': lg, 'tfidf_probs': [tp[d] for d in config.DOMAINS]})
json.dump(rows, open(OUT/'distilbert_logits.json','w'))
P = lambda lg: np.exp(lg)/np.exp(lg).sum()
fr = [x for x in rows if x['split']=='test2']
print('DistilBERT fresh acc', np.mean([config.DOMAINS[int(np.argmax(x['logits']))]==x['domain'] for x in fr]))
st = [x for x in rows if x['set']=='domain' and x['split']=='test']
print('DistilBERT test acc', np.mean([config.DOMAINS[int(np.argmax(x['logits']))]==x['domain'] for x in st]))
stored = {r['id']: r['confidence'] for r in run}
print('max |conf diff| fresh', max(abs(P(np.array(x['logits'])).max()-stored[x['id']]) for x in fr))
