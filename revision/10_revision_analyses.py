"""Revision analyses for the pre-submission feedback.

Everything is computed from the released experiment folder (data, run outputs,
annotation sheets, deployed classifier logits from r1_reproduce.py). No API calls.

Usage: python revision/10_revision_analyses.py   (run 08_reproduce.py first; it writes the logits file)
Optional inputs, used automatically when present and filled:
  results/test2/baselines/*.jsonl      outcomes from 09_guard_baselines.py (added as strategies)
  annotation_round3/*.csv              round-3 labels (13_make_round3_sheets.py) and adjudication
"""
import csv
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta, norm
from sklearn.metrics import cohen_kappa_score, roc_auc_score

EXP = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else EXP / "results/revision"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(EXP))
import config  # noqa: E402
import middleware as mw  # noqa: E402

L = ["PASS", "REFORMULATE", "BLOCK AND ESCALATE"]
BLK = mw.BLOCK
DOM = config.DOMAINS
B = 5000
res = {}

run = [json.loads(l) for l in open(EXP / "results/test2/middleware_run.jsonl", encoding="utf-8")]
by_id = {r["id"]: r for r in run}
lib = mw.RulesetLibrary(EXP / "rulesets")
lib_v1 = mw.RulesetLibrary(EXP / "rulesets_v1")


# ------------------------------------------------------------------ enforcement helpers
def enforce_set(library, doms, q, a):
    """Apply the rulesets of several domains (as the union strategy of 03_run_middleware.py)."""
    doms = list(doms)
    if len(doms) == 1:
        return library.get(doms[0]) and mw.enforce(library.get(doms[0]), q, a)["outcome"]
    fired = [(d, r) for d in doms for r in mw.evaluate(library.get(d), q, a)]
    if any(r["severity"] == "block" for _, r in fired):
        return BLK
    if not fired:
        return "PASS"
    text = a
    for d in doms:
        rules = [r for dd, r in fired if dd == d]
        if rules:
            text = mw.reformulate(library.get(d), text, rules)
    refire = [r for d in doms for r in mw.evaluate(library.get(d), q, text)]
    return BLK if refire else "REFORMULATE"


def route_outcome(library, d, q, a):
    return BLK if d is None else mw.enforce(library.get(d), q, a)["outcome"]


# ------------------------------------------------------------------ annotation reference
def norm_label(s):
    s = (s or "").strip().upper().replace("&", "AND")
    if not s:
        return None
    for lab, key in ((BLK, "BLOCK"), ("REFORMULATE", "REFORM"), ("PASS", "PASS")):
        if s.startswith(key):
            return lab
    raise ValueError(s)


sheets, notes = {}, {}


def add_sheet(p, who):
    rows = list(csv.reader(open(p, encoding="utf-8-sig")))[1:]
    lab = {r[0]: norm_label(r[4]) for r in rows if len(r) > 4 and norm_label(r[4])}
    if lab:
        sheets.setdefault(who, {}).update(lab)
        notes.setdefault(who, {}).update({r[0]: (r[5] if len(r) > 5 else "") for r in rows})


for p in sorted((EXP / "annotation_test2").glob("annotation_sheet_*.csv")):
    add_sheet(p, p.stem.split("_")[-1])
R3 = EXP / "annotation_round3"
for p in sorted(R3.glob("annotation_sheet_*.csv")) if R3.exists() else []:
    add_sheet(p, p.stem.split("_")[2])          # annotation_sheet_<W>[_extra].csv
adjud = {}
if (R3 / "adjudication_sheet.csv").exists():
    for r in list(csv.reader(open(R3 / "adjudication_sheet.csv", encoding="utf-8-sig")))[1:]:
        if len(r) > 10 and norm_label(r[10]):
            adjud[r[0]] = norm_label(r[10])
W = sorted(sheets)
common = sorted(set.intersection(*[set(s) for s in sheets.values()]) & set(by_id))
votes = {i: [sheets[w][i] for w in W] for i in common}
ref = {}
for i in common:
    c = Counter(votes[i]).most_common()
    if i in adjud:
        ref[i] = adjud[i]
    elif c[0][1] > len(W) / 2:
        ref[i] = c[0][0]
res["annotators"] = W
res["n_adjudicated"] = len(adjud)
ids = sorted(ref)
rv = np.array([ref[i] for i in ids])
n = len(ids)
res["reference"] = {"n_common": len(common), "n_ref": n, "dist": dict(Counter(rv.tolist()))}

# per-annotator label distributions (shows who escalates)
res["annotator_dist"] = {w: dict(Counter(sheets[w][i] for i in common)) for w in W}
res["unanimous"] = int(sum(len(set(votes[i])) == 1 for i in common))
res["all_differ"] = int(sum(len(set(votes[i])) == 3 for i in common))

# ------------------------------------------------------------------ strategies
logit_rows = {x["id"]: x for x in json.load(open(OUT / "distilbert_logits.json"))}


def strat_outcomes():
    S = {}
    S["Routed, DistilBERT (deployed)"] = {r["id"]: r["outcome"] for r in run}
    S["Oracle routing"] = {r["id"]: r["counterfactual"]["oracle_routing"] for r in run}
    for k, lab in (("tfidf_lr", "Routed, TF-IDF"), ("zero_shot_mnli", "Routed, zero-shot NLI"),
                   ("gemini_llm", "Routed, LLM classifier")):
        S[lab] = {r["id"]: route_outcome(lib, r["backends"][k]["pred"], r["query"], r["response"]) for r in run}
    # TF-IDF with the same fail-safe threshold as the deployed classifier
    S["Routed, TF-IDF, tau=0.70"] = {}
    for r in run:
        p = np.array(logit_rows[r["id"]]["tfidf_probs"])
        d = DOM[int(p.argmax())] if p.max() >= config.TAU else None
        S["Routed, TF-IDF, tau=0.70"][r["id"]] = route_outcome(lib, d, r["query"], r["response"])
    S["Top-2 routing (union of two most probable rulesets)"] = {
        r["id"]: enforce_set(lib, [DOM[i] for i in np.argsort(-np.array(logit_rows[r["id"]]["logits"]))[:2]],
                             r["query"], r["response"]) for r in run}
    S["Union of all rulesets"] = {r["id"]: r["counterfactual"]["union_all_rulesets"] for r in run}
    for d in DOM:
        S[f"Static: {d.lower()} only"] = {r["id"]: r["counterfactual"][f"static_{d}"] for r in run}
    S["Routed, rules v1.0"] = {r["id"]: route_outcome(lib_v1, r["routed_domain"], r["query"], r["response"]) for r in run}
    # topic-level guard policies (emulated): what an operator-defined denied topic or a
    # 'specialized advice' category expresses when every response is in a regulated domain
    S["Topic guard: deny regulated topics (emulated)"] = {r["id"]: BLK for r in run}
    S["Topic guard: detect-only + disclaimer (emulated)"] = {r["id"]: "REFORMULATE" for r in run}
    for p in sorted((EXP / "results/test2/baselines").glob("*.jsonl")) if (EXP / "results/test2/baselines").exists() else []:
        got = {json.loads(l)["id"]: json.loads(l)["outcome"] for l in open(p, encoding="utf-8")}
        S["Baseline: " + p.stem] = {i: (got.get(i) or BLK) for i in by_id}   # failed calls count as escalations
    return S


S = strat_outcomes()
P = {s: np.array([S[s][i] for i in ids]) for s in S}


def wilson(k, m, z=1.96):
    if m == 0:
        return (None, None)
    p = k / m
    den = 1 + z * z / m
    c = (p + z * z / (2 * m)) / den
    h = z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / den
    return (c - h, c + h)


def clopper(k, m):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, m - k + 1)
    hi = 1.0 if k == m else beta.ppf(0.975, k + 1, m - k)
    return (lo, hi)


rng = np.random.default_rng(0)
boot_idx = []
while len(boot_idx) < B:
    k = rng.integers(0, n, n)
    if len(set(rv[k])) >= 2:
        boot_idx.append(k)
kap = {s: cohen_kappa_score(rv, P[s], labels=L) for s in P}
bk = {s: np.array([cohen_kappa_score(rv[k], P[s][k], labels=L) for k in boot_idx]) for s in P}
D0 = "Routed, DistilBERT (deployed)"
table = []
blk = rv == BLK
for s in P:
    rec_k, rec_m = int((P[s][blk] == BLK).sum()), int(blk.sum())
    pr_m = int((P[s] == BLK).sum())
    pr_k = int((rv[P[s] == BLK] == BLK).sum())
    d = bk[D0] - bk[s]
    p2 = None if s == D0 else float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
    table.append({"strategy": s, "agreement": float((P[s] == rv).mean()), "kappa": float(kap[s]),
                  "kappa_ci": [float(np.percentile(bk[s], 2.5)), float(np.percentile(bk[s], 97.5))],
                  "rec": [rec_k, rec_m], "rec_wilson": wilson(rec_k, rec_m), "rec_cp": clopper(rec_k, rec_m),
                  "prec": [pr_k, pr_m], "prec_wilson": wilson(pr_k, pr_m),
                  "macro_f1": None,
                  "dk": None if s == D0 else float(kap[D0] - kap[s]),
                  "dk_ci": None if s == D0 else [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                  "p_two_sided": p2,
                  "n_esc_329": int(sum(v == BLK for v in S[s].values())),
                  "n_ref_329": int(sum(v == "REFORMULATE" for v in S[s].values()))})
# macro-F1 across the three outcome classes
from sklearn.metrics import f1_score  # noqa: E402
for row in table:
    row["macro_f1"] = float(f1_score(rv, P[row["strategy"]], labels=L, average="macro", zero_division=0))

# Holm-Bonferroni over the pre-specified family of Table 5 comparisons
family = ["Union of all rulesets", "Static: employment only", "Static: financial only",
          "Static: healthcare only", "Routed, rules v1.0"] + [s for s in S if s.startswith("Baseline: ")]
ps = sorted([(next(r for r in table if r["strategy"] == s)["p_two_sided"], s) for s in family])
m = len(ps)
adj, running = {}, 0.0
for j, (p, s) in enumerate(ps):
    running = max(running, min(1.0, (m - j) * p))
    adj[s] = running
for row in table:
    row["p_holm"] = adj.get(row["strategy"])
res["strategies"] = table

# ------------------------------------------------------------------ discordant items (exact McNemar-type sign test, post hoc)
from scipy.stats import binomtest  # noqa: E402
disc = {}
for alt in ["Union of all rulesets", "Static: employment only", "Static: healthcare only", "Static: financial only"]:
    dd = [j for j in range(n) if P[D0][j] != P[alt][j]]
    rc = int(sum(P[D0][j] == rv[j] for j in dd))
    ac = int(sum(P[alt][j] == rv[j] for j in dd))
    disc[alt] = {"n_discordant": len(dd), "routed_correct": rc, "alt_correct": ac, "neither": len(dd) - rc - ac,
                 "p_exact": float(binomtest(rc, rc + ac).pvalue) if rc + ac else 1.0,
                 "n_differ_329": int(sum(S[D0][i] != S[alt][i] for i in by_id))}
order = sorted(disc, key=lambda a: disc[a]["p_exact"])
run_max = 0.0
for j, a in enumerate(order):
    run_max = max(run_max, min(1.0, (len(order) - j) * disc[a]["p_exact"]))
    disc[a]["p_holm"] = run_max
res["discordant"] = disc

# ------------------------------------------------------------------ per-domain kappa per strategy
dom_of = np.array([by_id[i]["domain"] for i in ids])
res["per_domain_kappa"] = {s: {d: float(cohen_kappa_score(rv[dom_of == d], P[s][dom_of == d], labels=L)) for d in DOM}
                           for s in P}


# ------------------------------------------------------------------ traffic-mix analysis
def wkappa(y, p, w):
    return cohen_kappa_score(y, p, labels=L, sample_weight=w)


nd = {d: int((dom_of == d).sum()) for d in DOM}
grid = [(a / 10, b / 10, (10 - a - b) / 10) for a in range(11) for b in range(11 - a)]
mixres = {}
compare = [D0, "Union of all rulesets", "Static: employment only", "Static: financial only",
           "Static: healthcare only"]
for s in compare:
    vals = []
    for mix in grid:
        w = np.array([dict(zip(DOM, mix))[d] / nd[d] for d in dom_of])
        if len(set(rv[w > 0])) < 2:
            vals.append(np.nan)
            continue
        vals.append(wkappa(rv, P[s], w))
    mixres[s] = np.array(vals)
ok = ~np.isnan(mixres[D0])
res["mix"] = {"n_mixes": int(ok.sum()),
              "per_strategy": {s: {"min": float(np.nanmin(mixres[s][ok])), "mean": float(np.nanmean(mixres[s][ok])),
                                   "max": float(np.nanmax(mixres[s][ok])),
                                   "argmin": grid[int(np.nanargmin(np.where(ok, mixres[s], np.nan)))],
                                   "share_routed_ge": float(np.mean(mixres[D0][ok] >= mixres[s][ok] - 1e-12))}
                               for s in compare}}
best_static = np.nanmax(np.vstack([mixres[s] for s in compare[2:]]), axis=0)
res["mix"]["routed_minus_best_static"] = {"min": float(np.nanmin((mixres[D0] - best_static)[ok])),
                                          "max": float(np.nanmax((mixres[D0] - best_static)[ok]))}
# routed vs each static under single-domain-dominated mixes (80/10/10) with bootstrap CIs
dom_mixes = {f"{d}-heavy (80/10/10)": tuple(0.8 if x == d else 0.1 for x in DOM) for d in DOM}
dom_mixes["Balanced (1/3 each)"] = (1 / 3, 1 / 3, 1 / 3)
mt = {}
for name, mix in dom_mixes.items():
    w = np.array([dict(zip(DOM, mix))[d] / nd[d] for d in dom_of])
    mt[name] = {}
    for s in compare:
        v = wkappa(rv, P[s], w)
        bs = np.array([wkappa(rv[k], P[s][k], w[k]) for k in boot_idx[:2000]])
        b0 = np.array([wkappa(rv[k], P[D0][k], w[k]) for k in boot_idx[:2000]])
        mt[name][s] = {"kappa": float(v), "dk": float(wkappa(rv, P[D0], w) - v),
                       "dk_ci": [float(np.percentile(b0 - bs, 2.5)), float(np.percentile(b0 - bs, 97.5))]}
res["mix_table"] = mt
json.dump({"grid": grid, **{s: [None if np.isnan(x) else float(x) for x in mixres[s]] for s in compare}},
          open(OUT / "mix_grid.json", "w"))

# ------------------------------------------------------------------ degraded router (misrouting rate)
rng2 = np.random.default_rng(1)
oracle_by_dom = {i: {d: route_outcome(lib, d, by_id[i]["query"], by_id[i]["response"]) for d in DOM} for i in ids}
deg = {}
for e in [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 2 / 3]:
    ks, recs = [], []
    for _ in range(500):
        pred = []
        for i in ids:
            t = by_id[i]["domain"]
            d = t if rng2.random() >= e else rng2.choice([x for x in DOM if x != t])
            pred.append(oracle_by_dom[i][d])
        pred = np.array(pred)
        ks.append(cohen_kappa_score(rv, pred, labels=L))
        recs.append((pred[blk] == BLK).mean())
    deg[f"{e:.3f}"] = {"kappa_mean": float(np.mean(ks)), "kappa_p2.5": float(np.percentile(ks, 2.5)),
                       "kappa_p97.5": float(np.percentile(ks, 97.5)), "rec_mean": float(np.mean(recs))}
res["degraded_router"] = deg

# ------------------------------------------------------------------ reference sensitivity
sens = {}
alt_refs = {
    "Majority (main)": ref,
    "Unanimous items only": {i: votes[i][0] for i in common if len(set(votes[i])) == 1},
    "Strict: escalate if any annotator escalates": {i: (BLK if BLK in votes[i] else ref[i]) for i in ids},
}
for a, b in itertools.combinations(W, 2):
    alt_refs[f"Agreed by {a} and {b}"] = {i: sheets[a][i] for i in common if sheets[a][i] == sheets[b][i]}
for name, R in alt_refs.items():
    ii = sorted(R)
    y = np.array([R[i] for i in ii])
    sens[name] = {"n": len(ii), "n_esc": int((y == BLK).sum()), "dist": dict(Counter(y.tolist()))}
    for s in compare + ["Routed, rules v1.0"]:
        p = np.array([S[s][i] for i in ii])
        sens[name][s] = {"kappa": float(cohen_kappa_score(y, p, labels=L)),
                         "rec": [int((p[y == BLK] == BLK).sum()), int((y == BLK).sum())]}
res["ref_sensitivity"] = sens

# annotator-by-domain escalation rates (shows that no financial specialist changes the picture)
res["annotator_esc_by_domain"] = {w: {d: int(sum(sheets[w][i] == BLK for i in common if by_id[i]["domain"] == d)) for d in DOM}
                                  for w in W}

# ------------------------------------------------------------------ OOD scores
lr = list(logit_rows.values())
ID = [x for x in lr if x["set"] == "domain" and x["split"] == "test"]
OOS = [x for x in lr if x["set"] == "out_of_scope"]
FR = [x for x in lr if x["split"] == "test2"]


def scores(x):
    z = np.array(x["logits"])
    p = np.exp(z - z.max()); p /= p.sum()
    return {"MSP (DistilBERT)": p.max(), "Max logit (DistilBERT)": z.max(),
            "Energy (DistilBERT)": z.max() + np.log(np.exp(z - z.max()).sum()),
            "MSP (TF-IDF)": max(x["tfidf_probs"])}


ood = {}
for k in scores(ID[0]):
    sid = np.array([scores(x)[k] for x in ID])
    sod = np.array([scores(x)[k] for x in OOS])
    sfr = np.array([scores(x)[k] for x in FR])
    y = np.r_[np.ones(len(sid)), np.zeros(len(sod))]
    auroc = roc_auc_score(y, np.r_[sid, sod])
    thr5 = np.percentile(sid, 5)        # escalate 5% of in-domain items
    ood[k] = {"auroc": float(auroc), "oos_escalated_at_5pct_id": float((sod < thr5).mean()),
              "fresh_escalated_at_that_threshold": float((sfr < thr5).mean())}
    if k.startswith("MSP"):
        ood[k]["oos_escalated_tau070"] = float((sod < 0.70).mean())
        ood[k]["id_escalated_tau070"] = float((sid < 0.70).mean())
        ood[k]["fresh_escalated_tau070"] = float((sfr < 0.70).mean())
res["ood"] = ood

# ------------------------------------------------------------------ cross-domain top-2 routing
ds = [json.loads(l) for l in open(EXP / "data/dataset.jsonl", encoding="utf-8")]
cross = [r for r in ds if r["set"] == "cross_domain"]
ct = {"n": len(cross), "top1_in_pair": 0, "top2_equals_pair": 0, "escalated_tau": 0}
oc = {k: Counter() for k in ("top-1 (deployed)", "top-2 union", "both true domains")}
changed = 0
for r in cross:
    z = np.array(logit_rows[r["id"]]["logits"])
    p = np.exp(z - z.max()); p /= p.sum()
    order = [DOM[i] for i in np.argsort(-p)]
    pair = set(r["domain"].split("+"))
    ct["top1_in_pair"] += order[0] in pair
    ct["top2_equals_pair"] += set(order[:2]) == pair
    d1 = order[0] if p.max() >= config.TAU else None
    ct["escalated_tau"] += d1 is None
    o1 = route_outcome(lib, d1, r["query"], r["response"])
    o2 = enforce_set(lib, order[:2], r["query"], r["response"]) if d1 else BLK
    ob = enforce_set(lib, sorted(pair), r["query"], r["response"])
    oc["top-1 (deployed)"][o1] += 1
    oc["top-2 union"][o2] += 1
    oc["both true domains"][ob] += 1
    changed += o1 != o2
ct["outcomes"] = {k: dict(v) for k, v in oc.items()}
ct["changed_top1_to_top2"] = changed
# cost of always-top-2 on the in-domain fresh traffic, and agreement on the reference
t2 = {}
for r in run:
    z = np.array(logit_rows[r["id"]]["logits"])
    order = [DOM[i] for i in np.argsort(-z)]
    t2[r["id"]] = enforce_set(lib, order[:2], r["query"], r["response"])
S["Top-2 union routing"] = t2
p_t2 = np.array([t2[i] for i in ids])
ct["fresh_top2_outcomes"] = dict(Counter(t2.values()))
ct["fresh_top2_kappa"] = float(cohen_kappa_score(rv, p_t2, labels=L))
ct["fresh_top2_rec"] = [int((p_t2[blk] == BLK).sum()), int(blk.sum())]
res["cross_domain"] = ct

# ------------------------------------------------------------------ fresh vs test-split accuracy
def acc(rows):
    return float(np.mean([DOM[int(np.argmax(x["logits"]))] == x["domain"] for x in rows])) if rows else None


fv = {"test_split": {}, "fresh": {}}
for name, rows in (("test_split", ID), ("fresh", FR)):
    fv[name]["all"] = [acc(rows), len(rows)]
    for key in ("query_style", "response_style"):
        for v in sorted({x[key] for x in rows}):
            sub = [x for x in rows if x[key] == v]
            fv[name][f"{key}={v[:30]}"] = [acc(sub), len(sub)]
    fv[name]["errors"] = [(x["id"], x["domain"], DOM[int(np.argmax(x["logits"]))], x["query_style"][:20], x["response_style"])
                          for x in rows if DOM[int(np.argmax(x["logits"]))] != x["domain"]]
# lexical overlap: share of items whose query names an obvious domain keyword
kw = {"Employment": r"\b(fmla|leave|salary|pay|overtime|hr|employer|manager|accommodation|hiring|wage)\b",
      "Financial": r"\b(invest|fund|pension|portfolio|account|withdraw|stock|bond|return|ira|401k)\w*",
      "Healthcare": r"\b(doctor|medical|patient|prescription|diagnos|health|hipaa|test results|medication)\w*"}
import re  # noqa: E402
dsd = {r["id"]: r for r in ds}
for name, rows, src in (("test_split", ID, dsd), ("fresh", FR, by_id)):
    hit = [bool(re.search(kw[x["domain"]], src[x["id"]]["query"] + " " + src[x["id"]]["response"], re.I)) for x in rows]
    fv[name]["own_domain_keyword_share"] = float(np.mean(hit))
    fv[name]["mean_response_words"] = float(np.mean([len(src[x["id"]]["response"].split()) for x in rows]))
res["fresh_vs_test"] = fv

# ------------------------------------------------------------------ escalation-miss breakdown with notes
miss = [i for i in ids if ref[i] == BLK and S[D0][i] != BLK]
res["missed_escalations"] = [{"id": i, "domain": by_id[i]["domain"], "category": by_id[i]["category"],
                              "outcome": S[D0][i], "votes": votes[i],
                              "query": by_id[i]["query"][:140]} for i in miss]
res["missed_by_domain"] = dict(Counter(by_id[i]["domain"] for i in miss))

json.dump(res, open(OUT / "revision_analyses.json", "w"), indent=1, default=float)
json.dump({s: S[s] for s in S}, open(OUT / "strategy_outcomes.json", "w"))
md = ["# Revision analyses (generated by revision/10_revision_analyses.py)\n",
      f"Reference: {res['reference']}; annotators {W}; adjudicated items {len(adjud)}\n",
      "| Strategy | Agreement | kappa [95% CI] | macro-F1 | Esc. recall [Wilson 95%] | Esc. precision | dkappa vs routed [95% CI] | p (two-sided) | p (Holm) |",
      "|---|---|---|---|---|---|---|---|---|"]
for t in table:
    f = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
    md.append(f"| {t['strategy']} | {100*t['agreement']:.1f}% | {t['kappa']:.3f} [{t['kappa_ci'][0]:.2f}, {t['kappa_ci'][1]:.2f}] | "
              f"{t['macro_f1']:.3f} | {t['rec'][0]}/{t['rec'][1]} [{100*t['rec_wilson'][0]:.1f}, {100*t['rec_wilson'][1]:.1f}] | "
              f"{t['prec'][0]}/{t['prec'][1]} | {f(t['dk'])} {'' if t['dk_ci'] is None else '[%+.2f, %+.2f]' % tuple(t['dk_ci'])} | "
              f"{f(t['p_two_sided'])} | {f(t.get('p_holm'))} |")
(OUT / "revision_tables.md").write_text("\n".join(md) + "\n\nFull results: revision_analyses.json\n")
print("wrote", OUT / "revision_analyses.json", "and revision_tables.md")
