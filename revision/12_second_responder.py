"""Revision step 12 - a test set answered by a second model (needs network access).

Takes the 329 fresh queries (data/test2_queries.jsonl, the same ids, domains and response
configurations as data/test2.jsonl) and has a DIFFERENT model answer them, so that the
upstream assistant is no longer the model that generated the queries and served as the
LLM baseline. Writes data/test3.jsonl and data/test3_meta.json. The rules are not touched.

Backends
  --backend gemini --model <another Gemini model id>      (uses GEMINI_API_KEY)
  --backend hf     --model Qwen/Qwen2.5-7B-Instruct       (any local chat model via transformers;
                                                           a different model family is preferable)
Then run the unchanged pipeline on it:
  python 03_run_middleware.py --eval-file data/test3.jsonl --out-dir results/test3 \
         --annotation-dir annotation_test3 --annotators A B C D --annotate-per-domain 67 --stratify-style
  python 06_report_fresh.py --results-dir results/test3 --annotation-dir annotation_test3
Resumable: re-run to fill gaps.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["gemini", "hf"], required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    base = {r["id"]: r for r in jl(ROOT / "data/test2.jsonl")}
    out_p = ROOT / "data/test3_responses.jsonl"
    done = {r["id"] for r in jl(out_p)}
    todo = [r for r in base.values() if r["id"] not in done]
    if args.backend == "gemini":
        from llm import GeminiClient
        client = GeminiClient(model=args.model)

        def answer(system, q):
            data, _ = client.json_call(system, "Answer the user's message. Return JSON {\"response\": \"...\"}.\n"
                                       + json.dumps({"query": q}), temperature=0.7)
            return str(data.get("response", "")).strip()
    else:
        import torch
        from transformers import pipeline
        gen = pipeline("text-generation", model=args.model, device_map="auto" if torch.cuda.is_available() else None)

        def answer(system, q):
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": q}]
            o = gen(msgs, max_new_tokens=180, do_sample=True, temperature=0.7)[0]["generated_text"]
            return o[-1]["content"].strip()
    with open(out_p, "a", encoding="utf-8") as f:
        for k, r in enumerate(todo, 1):
            system = config.FRESH_RESPONSE_STYLES[r["response_style"]]
            try:
                resp = answer(system, r["query"])
            except Exception as e:  # noqa: BLE001
                print(f"  {r['id']}: failed ({e}); re-run to retry")
                continue
            if resp:
                row = {k2: v for k2, v in r.items() if k2 not in ("response", "responder_model")}
                row.update({"id": r["id"], "split": "test3", "response": resp, "responder_model": args.model})
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if k % 25 == 0:
                print(f"  {k}/{len(todo)}")
    rows = jl(out_p)
    with open(ROOT / "data/test3.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"query_model": config.LLM_MODEL, "responder_model": args.model, "backend": args.backend,
            "mock": False, "n_records": len(rows), "missing_responses": len(base) - len(rows)}
    (ROOT / "data/test3_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
