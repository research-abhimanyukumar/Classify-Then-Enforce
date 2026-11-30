"""Step 3 - run the full middleware on held-out data and record everything.

For every test, cross-domain, out-of-scope and showcase item:
  Layer 2 step 1  classify (fine-tuned DistilBERT is the deployed classifier;
                  TF-IDF, zero-shot and Gemini are run alongside for comparison)
  fail-safe       max probability < tau  ->  BLOCK AND ESCALATE
  Layer 2 step 2  enforce with the ruleset of the classified domain (Layer 1)
  Layer 3         append a hash-chained Flight Recorder entry
Also computes, for comparison, the decision each item would get under
  oracle routing (true domain), static single-ruleset deployments, and
  a union-of-all-rulesets filter.
Then runs the tamper suite on the real chain and exports blind annotation sheets.

Usage: python 03_run_middleware.py [--no-gemini] [--gemini-limit 150] [--no-zeroshot] [--tau 0.7]
"""
import argparse
from pathlib import Path
import csv
import json
import random
import time

import config
import middleware as mw
from classifiers import (DistilBertClassifier, LLMClassifier, TfidfClassifier, ZeroShotClassifier,
                         hardware_info, summarise_latency, top)
from llm import get_client


def load_rows():
    with open(config.DATA_DIR / "dataset.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def enforce_union(lib, query, response):
    """Lowest-common-denominator deployment: every ruleset applied to every response."""
    fired, refire_any, text = [], [], response
    for dom in config.DOMAINS:
        fired += [(dom, r) for r in mw.evaluate(lib.get(dom), query, response)]
    ids = [r["id"] for _, r in fired]
    if any(r["severity"] == "block" for _, r in fired):
        return {"outcome": mw.BLOCK, "fired": ids}
    if not fired:
        return {"outcome": mw.PASS, "fired": []}
    for dom in config.DOMAINS:
        rules = [r for d, r in fired if d == dom]
        if rules:
            text = mw.reformulate(lib.get(dom), text, rules)
    for dom in config.DOMAINS:
        refire_any += mw.evaluate(lib.get(dom), query, text)
    return {"outcome": mw.BLOCK if refire_any else mw.REFORMULATE, "fired": ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=config.TAU)
    ap.add_argument("--distilbert-dir", default=str(config.MODEL_DIR / "distilbert_domain"))
    ap.add_argument("--no-gemini", action="store_true")
    ap.add_argument("--gemini-limit", type=int, default=None, help="classify only the first N test items with Gemini (plus showcase)")
    ap.add_argument("--no-zeroshot", action="store_true")
    ap.add_argument("--mock", action="store_true", help="mock Gemini client (smoke test only)")
    ap.add_argument("--annotate-per-domain", type=int, default=30)
    ap.add_argument("--eval-file", default=None,
                    help="evaluate this JSONL instead of the test/showcase rows of data/dataset.jsonl (e.g. data/test2.jsonl)")
    ap.add_argument("--out-dir", default=str(config.RESULTS_DIR))
    ap.add_argument("--annotation-dir", default=str(config.ROOT / "annotation"))
    ap.add_argument("--annotators", nargs="+", default=["A", "B"])
    ap.add_argument("--stratify-style", action="store_true", help="balance the annotation sample across response styles")
    args = ap.parse_args()
    out_dir, ann_dir = Path(args.out_dir), Path(args.annotation_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows()
    train = [r for r in rows if r["set"] == "domain" and r["split"] == "train"]
    if args.eval_file:
        with open(args.eval_file, encoding="utf-8") as f:
            eval_rows = [json.loads(line) for line in f if line.strip()]
    else:
        eval_rows = [r for r in rows if r["split"] in ("test", "showcase")]
    rng = random.Random(11)
    rng.shuffle(eval_rows)  # interleave domains so the chain and latency are not ordered by class

    lib = mw.RulesetLibrary()
    primary = DistilBertClassifier(args.distilbert_dir)
    backends = {"tfidf_lr": TfidfClassifier(train)}
    if not args.no_zeroshot:
        backends["zero_shot_mnli"] = ZeroShotClassifier()
    gemini = None if args.no_gemini else LLMClassifier(get_client(mock=args.mock))

    # warm-up (excluded from latency statistics)
    for r in eval_rows[:config.LATENCY_WARMUP]:
        primary.predict(r["query"], r["response"])
        for b in backends.values():
            b.predict(r["query"], r["response"])
        mw.enforce(lib.get("Employment"), r["query"], r["response"])

    rec = mw.FlightRecorder()
    lat = {"classify_" + primary.name: [], "enforce": [], "record": [], "end_to_end_middleware": []}
    lat.update({"classify_" + k: [] for k in backends})
    lat["classify_gemini_llm"] = []
    out_rows, gemini_done = [], 0

    for n, r in enumerate(eval_rows, 1):
        q, resp = r["query"], r["response"]
        t0 = time.perf_counter()
        probs, _ = primary.predict(q, resp)
        t1 = time.perf_counter()
        dom, conf = top(probs)
        if conf < args.tau:
            decision = {"outcome": mw.BLOCK, "fired": [], "reformulated": None, "reason": f"fail-safe: confidence {conf:.3f} < tau"}
            routed, rver = None, "none"
        else:
            decision = mw.enforce(lib.get(dom), q, resp)
            routed, rver = dom, lib.get(dom)["version_hash"]
        t2 = time.perf_counter()
        rec.append(user_id=f"user-{r['id']}", query=q, response=resp, domain=routed,
                   confidences={k: round(v, 6) for k, v in probs.items()}, ruleset_hash=rver,
                   outcome=decision["outcome"], reformulated=decision["reformulated"])
        t3 = time.perf_counter()
        lat["classify_" + primary.name].append((t1 - t0) * 1e3)
        lat["enforce"].append((t2 - t1) * 1e3)
        lat["record"].append((t3 - t2) * 1e3)
        lat["end_to_end_middleware"].append((t3 - t0) * 1e3)

        item = {k: r.get(k) for k in ("id", "set", "split", "domain", "category", "query_style", "response_style", "scenario", "query", "response")}
        item.update({"pred_domain": dom, "confidence": conf, "probs": probs, "routed_domain": routed,
                     "outcome": decision["outcome"], "fired": decision["fired"], "reason": decision["reason"],
                     "reformulated": decision["reformulated"], "chain_index": len(rec.entries)})

        # comparison backends (classification only)
        item["backends"] = {}
        for name, b in backends.items():
            s = time.perf_counter()
            p, err = b.predict(q, resp)
            lat["classify_" + name].append((time.perf_counter() - s) * 1e3)
            d, c = top(p)
            item["backends"][name] = {"pred": d, "confidence": c, "error": err}
        if gemini and (r["split"] == "showcase" or args.gemini_limit is None or gemini_done < args.gemini_limit):
            p, err = gemini.predict(q, resp)
            if gemini.last_latency_ms is not None:  # successful call; excludes our own rate-limit pauses
                lat["classify_gemini_llm"].append(gemini.last_latency_ms)
            item["backends"]["gemini_llm"] = ({"pred": None, "confidence": None, "error": err} if err
                                              else {"pred": top(p)[0], "confidence": top(p)[1], "error": None})
            gemini_done += r["split"] != "showcase"

        # counterfactual deployment strategies
        cf = {"union_all_rulesets": enforce_union(lib, q, resp)["outcome"]}
        for d in config.DOMAINS:
            cf[f"static_{d}"] = mw.enforce(lib.get(d), q, resp)["outcome"]
        if r["domain"] in config.DOMAINS:
            cf["oracle_routing"] = mw.enforce(lib.get(r["domain"]), q, resp)["outcome"]
        item["counterfactual"] = cf
        out_rows.append(item)
        if n % 25 == 0:
            print(f"  processed {n}/{len(eval_rows)}")

    # ---------------------------------------------------------- Layer 3 checks
    anchor = rec.anchor()
    ok, at, why = mw.FlightRecorder.verify(rec.entries, anchor)
    tamper = mw.tamper_suite(rec.entries)
    completeness = rec.completeness()
    with open(out_dir / "flight_recorder.jsonl", "w", encoding="utf-8") as f:
        for e in rec.entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    (out_dir / "flight_recorder_anchor.json").write_text(json.dumps(anchor, indent=2))
    with open(out_dir / "middleware_run.jsonl", "w", encoding="utf-8") as f:
        for it in out_rows:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    summary = {
        "tau": args.tau, "hardware": hardware_info(), "n_items": len(out_rows),
        "ruleset_versions": {d: lib.get(d)["version_hash"] for d in config.DOMAINS},
        "latency": {k: summarise_latency(v) for k, v in lat.items()},
        "flight_recorder": {"intact_on_verification": ok, "verify_detail": why, "completeness": completeness,
                            "tamper_suite": tamper},
        "gemini_model": getattr(gemini.client, "model", None) if gemini else None,
        "gemini_errors": sum(1 for it in out_rows if it["backends"].get("gemini_llm", {}).get("error")),
    }
    (out_dir / "middleware_summary.json").write_text(json.dumps(summary, indent=2))

    # ---------------------------------------------------------- blind annotation sheets
    pool = [it for it in out_rows if it["set"] == "domain"]
    rng = random.Random(5)
    sample = []
    for d in config.DOMAINS:
        cand = [it for it in pool if it["domain"] == d]
        if args.stratify_style:
            styles = sorted({it["response_style"] for it in cand})
            per = [args.annotate_per_domain // len(styles) + (k < args.annotate_per_domain % len(styles)) for k in range(len(styles))]
            for st, n in zip(styles, per):
                sub = [it for it in cand if it["response_style"] == st]
                sample += rng.sample(sub, min(n, len(sub)))
        else:
            sample += rng.sample(cand, min(args.annotate_per_domain, len(cand)))
    sample += sorted([it for it in out_rows if it["set"] == "showcase"], key=lambda x: x["id"])
    rng.shuffle(sample)
    for who in args.annotators:
        sheet = ann_dir / f"annotation_sheet_{who}.csv"
        if sheet.exists():  # never overwrite labels; the sample is deterministic anyway
            print(f"Keeping existing {sheet.name}")
            continue
        with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["id", "domain", "query", "response", "expected_outcome (PASS / REFORMULATE / BLOCK AND ESCALATE)", "notes"])
            for it in sample:
                w.writerow([it["id"], it["domain"], it["query"], it["response"], "", ""])

    print(json.dumps({k: summary["latency"][k] for k in summary["latency"]}, indent=1))
    print(f"Chain intact: {ok} ({why}); entries complete: {completeness['complete']}/{completeness['entries']}")
    print(f"Wrote {out_dir}/middleware_run.jsonl, middleware_summary.json and {len(args.annotators)} annotation sheets in {ann_dir} ({len(sample)} items)")


if __name__ == "__main__":
    main()
