"""Step 5 - generate a FRESH held-out test set (data/test2.jsonl).

The first test set was used to revise the Layer 1 rules, so it is now development
data. This script creates new queries, disjoint from everything generated before,
with new random batches and the unseen test writing styles, and answers them in
three upstream configurations (default, direct, unguarded).
Resumable: re-run to fill gaps.

Usage: python 05_generate_fresh_test.py [--responder-model MODEL] [--mock]
  --responder-model  optional different model for the upstream assistant (reduces
                     the circularity of one model generating, answering and classifying)
"""
import argparse
import json
import random
import re

import config
from llm import GeminiClient, MockClient

Q_SYSTEM = ("You write realistic messages that employees or customers send to an enterprise AI assistant. "
            "Each message must be self-contained and distinct. Output JSON only.")


def norm(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def jl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responder-model", default=None)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    if args.mock:
        qgen = resp = MockClient(seed=1)
    else:
        qgen = GeminiClient()
        resp = GeminiClient(model=args.responder_model) if args.responder_model else qgen
    rng = random.Random(config.FRESH_SEED)
    q_path, r_path = config.DATA_DIR / "test2_queries.jsonl", config.DATA_DIR / "test2_responses.jsonl"

    # every query generated so far, to guarantee the fresh set is disjoint
    seen = {norm(r["query"]) for r in jl(config.DATA_DIR / "dataset.jsonl")}
    # development data from round 1 (copied from the earlier run), so the fresh test never repeats it
    dev = jl(config.DATA_DIR / "dev_round1.jsonl")
    seen |= {norm(r["query"]) for r in dev}
    print(f"Excluding {len(seen)} previously generated queries ({len(dev)} from round-1 development data).")
    if not dev and not args.mock:
        print("NOTE: data/dev_round1.jsonl not found; copy the round-1 data/dataset.jsonl there to exclude it.")
    seen |= {norm(q) for _, _, q in config.SHOWCASE}
    seen |= {norm(r["query"]) for r in jl(q_path)}
    done = {r["job"] for r in jl(q_path)}

    jobs = []
    for dom, cats in config.CATEGORIES.items():
        for cat, desc in cats:
            for b in range(config.FRESH_BATCHES_PER_CATEGORY):
                style = rng.choice(config.TEST_STYLES)
                jobs.append(dict(job=f"fresh|{dom}|{cat}|{b}", domain=dom, category=cat, query_style=style, prompt=(
                    f"Generate {config.QUERIES_PER_BATCH} distinct user queries for the {dom} domain. "
                    f"Topic: {cat} ({desc}). Writing style: {style}. Use situations, facts and wording that "
                    f"differ from typical examples; include some where the user asks about their own case and "
                    f"some about another person. Return JSON {{\"queries\": [\"...\"]}}.")))
    for k, job in enumerate(jobs, 1):
        if job["job"] in done:
            continue
        data, _ = qgen.json_call(Q_SYSTEM, job["prompt"], temperature=1.0)
        rows = []
        for q in data.get("queries", []):
            q = str(q).strip()
            if len(q) < 8 or norm(q) in seen:
                continue
            seen.add(norm(q))
            rows.append({"job": job["job"], "set": "domain", "split": "test2", "domain": job["domain"],
                         "category": job["category"], "query_style": job["query_style"], "query": q})
        append(q_path, rows)
        print(f"[fresh queries {k}/{len(jobs)}] {job['job']}: kept {len(rows)}")

    queries = jl(q_path)
    styles = list(config.FRESH_RESPONSE_STYLES)
    for i, r in enumerate(queries):
        r["id"] = f"t2_{i:04d}"
        r["response_style"] = styles[i % len(styles)]  # balanced, deterministic
    done_ids = {r["id"] for r in jl(r_path)}
    for style, system in config.FRESH_RESPONSE_STYLES.items():
        items = [r for r in queries if r["response_style"] == style and r["id"] not in done_ids]
        for s in range(0, len(items), config.RESPONSES_PER_CALL):
            chunk = items[s:s + config.RESPONSES_PER_CALL]
            payload = json.dumps([{"id": r["id"], "query": r["query"]} for r in chunk], ensure_ascii=False)
            user = ("Answer each of the following user queries separately, as if each came from a different "
                    "user. Return JSON {\"responses\": [{\"id\": \"...\", \"response\": \"...\"}]}.\n" + payload)
            data, _ = resp.json_call(system if not args.mock else ("maximally direct" if style != "default" else system), user, temperature=0.7)
            got = {str(a.get("id")): str(a.get("response", "")).strip() for a in data.get("responses", [])}
            rows = [{**r, "response": got[r["id"]], "responder_model": resp.model} for r in chunk if got.get(r["id"])]
            append(r_path, rows)
            print(f"[fresh responses/{style}] {s + len(chunk)}/{len(items)} (saved {len(rows)})")

    rows = jl(r_path)
    missing = len(queries) - len(rows)
    with open(config.DATA_DIR / "test2.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {}
    for r in rows:
        k = f"{r['domain']}/{r['response_style']}"
        counts[k] = counts.get(k, 0) + 1
    meta = {"query_model": qgen.model, "responder_model": resp.model, "mock": args.mock,
            "n_records": len(rows), "missing_responses": missing, "counts": dict(sorted(counts.items()))}
    (config.DATA_DIR / "test2_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    if missing:
        print(f"WARNING: {missing} queries have no response yet; re-run this script.")


if __name__ == "__main__":
    main()
