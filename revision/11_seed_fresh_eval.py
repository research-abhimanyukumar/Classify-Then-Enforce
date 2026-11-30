"""Revision step 11 - all three DistilBERT seeds on the fresh test set (needs Hugging Face access).

02_train_classifier.py kept only the best-validation checkpoint (seed 42), so the other two
seeds cannot be evaluated on the fresh set from the released files. This script retrains each
seed with exactly the settings of 02_train_classifier.py (same split, epochs, learning rate,
batch size, checkpoint selection on validation macro-F1) and evaluates every seed on the
in-distribution test split and on data/test2.jsonl. It does NOT overwrite models/distilbert_domain.

Usage: python revision/11_seed_fresh_eval.py [--seeds 13 42 2026]
Output: results/seed_fresh_eval.json
CPU: roughly 10-20 min per seed; GPU: 1-2 min per seed.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

spec = importlib.util.spec_from_file_location("train02", ROOT / "02_train_classifier.py")
t02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=config.SEEDS)
    ap.add_argument("--epochs", type=int, default=config.TRAIN_EPOCHS)
    ap.add_argument("--model-name", default=config.CLASSIFIER_BASE)
    args = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = t02.load()
    by = lambda s, sp: [r for r in rows if r["set"] == s and r["split"] == sp]  # noqa: E731
    train, val, test = by("domain", "train"), by("domain", "val"), by("domain", "test")
    with open(ROOT / "data/test2.jsonl", encoding="utf-8") as f:
        fresh = [json.loads(l) for l in f]
    for r in fresh:
        r["text"] = config.classifier_input(r["query"], r["response"])
    out = {"seeds": [], "device": device}
    for seed in args.seeds:
        model, tok, vf1, _, secs = t02.train_one(seed, train, val, args, device)
        res = {"seed": seed, "best_val_macro_f1": vf1, "train_seconds": secs}
        for name, data in (("test_split", test), ("fresh", fresh)):
            p = t02.predict_probs(model, tok, [r["text"] for r in data], device)
            y = np.array([config.LABEL2ID[r["domain"]] for r in data])
            res[name] = {"accuracy": float((p.argmax(1) == y).mean()), "n": len(y),
                         "fail_safe_tau070": int((p.max(1) < config.TAU).sum()),
                         "misrouted": int(((p.argmax(1) != y) & (p.max(1) >= config.TAU)).sum())}
        out["seeds"].append(res)
        print(json.dumps(res))
    for name in ("test_split", "fresh"):
        a = [s[name]["accuracy"] for s in out["seeds"]]
        out[f"{name}_mean"], out[f"{name}_sd"] = float(np.mean(a)), float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
    (ROOT / "results/seed_fresh_eval.json").write_text(json.dumps(out, indent=2))
    print(f"fresh accuracy {out['fresh_mean']:.4f} +/- {out['fresh_sd']:.4f}")


if __name__ == "__main__":
    main()
