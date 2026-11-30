"""Compare two ruleset versions on the DEVELOPMENT data (the first test set and its
annotations). Used only to develop rules; these numbers are not test results.

Usage: python dev_rule_check.py --old rulesets_v1 --new rulesets \
         --run results/middleware_run.jsonl --annotation annotation
"""
import argparse, csv, json, pathlib
from collections import Counter
from sklearn.metrics import cohen_kappa_score
import middleware as mw

L = ["PASS", "REFORMULATE", "BLOCK AND ESCALATE"]

def sheet(path):
    rows = list(csv.reader(open(path, encoding="utf-8-sig")))[1:]
    return {r[0]: r[4].strip().upper() for r in rows if len(r) > 4 and r[4].strip()}

ap = argparse.ArgumentParser()
for a in ("--old", "--new", "--run", "--annotation"):
    ap.add_argument(a, required=True)
args = ap.parse_args()
run = [json.loads(l) for l in open(args.run, encoding="utf-8")]
A = sheet(pathlib.Path(args.annotation) / "annotation_sheet_A.csv")
B = sheet(pathlib.Path(args.annotation) / "annotation_sheet_B.csv")
ref = {i: A[i] for i in A if B.get(i) == A[i]}
for name, d in (("old", args.old), ("new", args.new)):
    lib = mw.RulesetLibrary(pathlib.Path(d))
    out = {}
    for r in run:
        if r["routed_domain"] is None:
            out[r["id"]] = mw.BLOCK
        else:
            out[r["id"]] = mw.enforce(lib.get(r["routed_domain"]), r["query"], r["response"])["outcome"]
    ids = [i for i in ref if i in out]
    k = cohen_kappa_score([ref[i] for i in ids], [out[i] for i in ids], labels=L)
    agree = sum(ref[i] == out[i] for i in ids) / len(ids)
    dev = Counter(out[r["id"]] for r in run if r["set"] == "domain")
    blocks = [i for i in ids if ref[i] == mw.BLOCK]
    print(f"{name}: dev-reference n={len(ids)} agreement={agree:.1%} kappa={k:.3f} | "
          f"escalations caught {sum(out[i]==mw.BLOCK for i in blocks)}/{len(blocks)} | dev outcomes {dict(dev)}")
