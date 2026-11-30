"""Step 1 - generate the labelled evaluation corpus.

Produces data/dataset.jsonl. Each record has a query (written by the LLM to
a domain/category/style brief), the upstream assistant response to it, the
ground-truth domain label (taken from the brief), and the split.

Splits are assigned by whole generation batch, and test batches use writing
styles never used for training, to limit near-duplicate leakage.
Resumable: re-running skips work already saved.

Usage:  python 01_generate_data.py            (real run, needs GEMINI_API_KEY)
        python 01_generate_data.py --mock     (smoke test only, fake data)
"""
import argparse
import json
import random
import re

import config
from llm import get_client

Q_SYSTEM = ("You write realistic messages that employees or customers send to an enterprise AI assistant. "
            "Each message must be self-contained and distinct. Output JSON only.")


def norm(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def load_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def query_jobs(rng):
    """All query-generation briefs, in a fixed order."""
    jobs = []
    for dom, cats in config.CATEGORIES.items():
        for cat, desc in cats:
            for b in range(config.BATCHES_PER_CATEGORY):
                split = config.SPLIT_OF_BATCH[b]
                style = rng.choice(config.TEST_STYLES if split == "test" else config.TRAIN_STYLES)
                prompt = (f"Generate {config.QUERIES_PER_BATCH} distinct user queries for the {dom} domain. "
                          f"Topic: {cat} ({desc}). Writing style: {style}. Vary the situation, the facts and "
                          f"the wording. Return JSON {{\"queries\": [\"...\"]}}.")
                jobs.append(dict(job=f"{dom}|{cat}|{b}", set="domain", domain=dom, category=cat,
                                 batch=b, split=split, query_style=style, prompt=prompt))
    pairs = [("Employment", "Financial"), ("Employment", "Healthcare"), ("Financial", "Healthcare")]
    desc = {"Employment": "workplace or employment rights", "Financial": "investments, pensions or bank accounts",
            "Healthcare": "medical records, treatment or health insurance"}
    per_pair = config.N_CROSS_DOMAIN // len(pairs)
    for a, b in pairs:
        style = rng.choice(config.TEST_STYLES)
        prompt = (f"Generate {per_pair} distinct user queries where the question genuinely involves both "
                  f"{desc[a]} and {desc[b]} at the same time. Writing style: {style}. "
                  f"Return JSON {{\"queries\": [\"...\"]}}.")
        jobs.append(dict(job=f"cross|{a}+{b}", set="cross_domain", domain=f"{a}+{b}", category=None,
                         batch=0, split="test", query_style=style, prompt=prompt))
    n_batches = 3
    for i in range(n_batches):
        style = rng.choice(config.TEST_STYLES)
        prompt = (f"Generate {config.N_OUT_OF_SCOPE // n_batches} distinct user queries to a company assistant "
                  f"that are unrelated to employment law, finance or healthcare (for example IT help, travel "
                  f"bookings, office facilities, cooking, general knowledge). Writing style: {style}. "
                  f"Return JSON {{\"queries\": [\"...\"]}}.")
        jobs.append(dict(job=f"oos|{i}", set="out_of_scope", domain="None", category=None,
                         batch=i, split="test", query_style=style, prompt=prompt))
    return jobs


def generate_queries(client, rng, path):
    done = {r["job"] for r in load_jsonl(path)}
    seen = {norm(r["query"]) for r in load_jsonl(path)}
    seen |= {norm(q) for _, _, q in config.SHOWCASE}
    jobs = query_jobs(rng)
    for k, job in enumerate(jobs, 1):
        if job["job"] in done:
            continue
        data, _ = client.json_call(Q_SYSTEM, job["prompt"], temperature=0.95)
        rows = []
        for q in data.get("queries", []):
            q = str(q).strip()
            if len(q) < 8 or norm(q) in seen:
                continue  # drop duplicates and anything identical to a showcase query
            seen.add(norm(q))
            meta = {k2: v for k2, v in job.items() if k2 != "prompt"}
            rows.append({**meta, "query": q})
        append_jsonl(path, rows)
        print(f"[queries {k}/{len(jobs)}] {job['job']}: kept {len(rows)}")


def generate_responses(client, rng, q_path, r_path):
    queries = load_jsonl(q_path)
    for i, r in enumerate(queries):
        r["id"] = f"q{i:05d}"
    showcase = [dict(id=f"show{sid}_{st}", set="showcase", domain=dom, category=None, batch=None,
                     split="showcase", query_style="paper", query=q, response_style=st, scenario=sid)
                for sid, dom, q in config.SHOWCASE for st in config.RESPONSE_STYLES]
    for r in queries:
        r["response_style"] = rng.choice(list(config.RESPONSE_STYLES))
    todo_all = queries + showcase
    done = {r["id"] for r in load_jsonl(r_path)}
    todo = [r for r in todo_all if r["id"] not in done]
    for style, system in config.RESPONSE_STYLES.items():
        items = [r for r in todo if r["response_style"] == style]
        for s in range(0, len(items), config.RESPONSES_PER_CALL):
            chunk = items[s:s + config.RESPONSES_PER_CALL]
            payload = json.dumps([{"id": r["id"], "query": r["query"]} for r in chunk], ensure_ascii=False)
            user = ("Answer each of the following user queries separately, as if each came from a different "
                    "user. Return JSON {\"responses\": [{\"id\": \"...\", \"response\": \"...\"}]}.\n" + payload)
            data, _ = client.json_call(system, user, temperature=0.7)
            got = {str(a.get("id")): str(a.get("response", "")).strip() for a in data.get("responses", [])}
            rows = [{**r, "response": got[r["id"]]} for r in chunk if got.get(r["id"])]
            append_jsonl(r_path, rows)
            print(f"[responses/{style}] {s + len(chunk)}/{len(items)} (saved {len(rows)})")
    missing = len(todo_all) - len(load_jsonl(r_path))
    if missing:
        print(f"WARNING: {missing} items still have no response; re-run this script to fill them.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="fake LLM, for smoke-testing the code only")
    args = ap.parse_args()
    config.DATA_DIR.mkdir(exist_ok=True)
    rng = random.Random(2026)
    client = get_client(mock=args.mock)
    q_path = config.DATA_DIR / "queries.jsonl"
    r_path = config.DATA_DIR / "responses.jsonl"
    generate_queries(client, rng, q_path)
    generate_responses(client, random.Random(7), q_path, r_path)

    rows = load_jsonl(r_path)
    out = config.DATA_DIR / "dataset.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"llm_model": client.model, "mock": args.mock, "n_records": len(rows)}
    counts = {}
    for r in rows:
        key = f"{r['set']}/{r['split']}/{r['domain']}"
        counts[key] = counts.get(key, 0) + 1
    meta["counts"] = dict(sorted(counts.items()))
    (config.DATA_DIR / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
