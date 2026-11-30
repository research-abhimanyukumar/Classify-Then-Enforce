"""Step 2 - train and evaluate the Layer 2 domain classifier.

* Fine-tunes DistilBERT on query+response pairs (Eq. 3) for several seeds.
* Trains a TF-IDF + logistic-regression baseline on the same split.
* Reports held-out test accuracy, macro-F1, confusion matrix, bootstrap CI,
  a confidence-threshold (tau) sweep, and fail-safe behaviour on
  cross-domain and out-of-scope queries.
* Saves the seed with the best validation macro-F1 to models/distilbert_domain/.

Usage: python 02_train_classifier.py [--seeds 13 42 2026] [--epochs 4]
"""
import argparse
import json
import random
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import config


def load():
    with open(config.DATA_DIR / "dataset.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    for r in rows:
        r["text"] = config.classifier_input(r["query"], r["response"])
    return rows


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_probs(model, tok, texts, device, bs=32):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], truncation=True, max_length=config.MAX_LEN, padding=True, return_tensors="pt").to(device)
        out.append(torch.softmax(model(**enc).logits, dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(config.DOMAINS)))


def metrics(y_true, probs):
    y_pred = probs.argmax(1)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class": classification_report(y_true, y_pred, labels=list(range(len(config.DOMAINS))),
                                           target_names=config.DOMAINS, output_dict=True, zero_division=0),
        "confusion_matrix(rows=true,cols=pred)": confusion_matrix(y_true, y_pred, labels=list(range(len(config.DOMAINS)))).tolist(),
        "confidence_correct": describe(probs.max(1)[y_pred == y_true]),
        "confidence_incorrect": describe(probs.max(1)[y_pred != y_true]),
    }


def describe(x):
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "min": float(x.min()), "median": float(np.median(x)),
            "mean": float(x.mean()), "max": float(x.max())}


def bootstrap_ci(y_true, y_pred, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_true))
    accs = [accuracy_score(y_true[s], y_pred[s]) for s in (rng.choice(idx, len(idx)) for _ in range(n))]
    return [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]


def tau_sweep(y_true, probs):
    conf, pred = probs.max(1), probs.argmax(1)
    rows = []
    for tau in config.TAU_SWEEP:
        routed = conf >= tau
        rows.append({
            "tau": tau,
            "routed_fraction": float(routed.mean()),
            "escalated_fraction": float((~routed).mean()),
            "accuracy_on_routed": float((pred[routed] == y_true[routed]).mean()) if routed.any() else None,
            # the safety-relevant error: confidently sent to the WRONG ruleset
            "misrouted_fraction_of_all": float(((pred != y_true) & routed).mean()),
        })
    return rows


def failsafe(probs, rows, kind):
    conf, pred = probs.max(1), probs.argmax(1)
    out = []
    for tau in config.TAU_SWEEP:
        entry = {"tau": tau, "escalated_fraction": float((conf < tau).mean()) if len(conf) else None}
        if kind == "cross_domain" and len(conf):
            in_pair = np.array([config.DOMAINS[p] in r["domain"].split("+") for p, r in zip(pred, rows)])
            entry["routed_to_one_of_its_two_domains"] = float((in_pair & (conf >= tau)).mean())
            entry["routed_to_unrelated_domain"] = float((~in_pair & (conf >= tau)).mean())
        out.append(entry)
    return {"n": int(len(conf)), "confidence": describe(conf), "by_tau": out}


def train_one(seed, train, val, args, device):
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(config.DOMAINS), id2label=config.ID2LABEL, label2id=config.LABEL2ID).to(device)
    pairs = [(r["text"], config.LABEL2ID[r["domain"]]) for r in train]

    def collate(batch):
        enc = tok([b[0] for b in batch], truncation=True, max_length=config.MAX_LEN, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([b[1] for b in batch])
        return enc

    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(pairs, batch_size=config.TRAIN_BATCH, shuffle=True, collate_fn=collate, generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=config.TRAIN_LR, weight_decay=0.01)
    steps = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    y_val = np.array([config.LABEL2ID[r["domain"]] for r in val])
    best, best_state, history = -1.0, None, []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        total = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item()
        vp = predict_probs(model, tok, [r["text"] for r in val], device)
        vf1 = float(f1_score(y_val, vp.argmax(1), average="macro"))
        history.append({"epoch": ep + 1, "train_loss": total / len(loader), "val_macro_f1": vf1})
        print(f"  seed {seed} epoch {ep + 1}: loss {total / len(loader):.4f}  val macro-F1 {vf1:.4f}")
        if vf1 > best:
            best = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, tok, best, history, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=config.SEEDS)
    ap.add_argument("--epochs", type=int, default=config.TRAIN_EPOCHS)
    ap.add_argument("--model-name", default=config.CLASSIFIER_BASE)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config.RESULTS_DIR.mkdir(exist_ok=True)

    rows = load()
    by = lambda s, sp: [r for r in rows if r["set"] == s and r["split"] == sp]  # noqa: E731
    train, val, test = by("domain", "train"), by("domain", "val"), by("domain", "test")
    cross, oos, show = by("cross_domain", "test"), by("out_of_scope", "test"), by("showcase", "showcase")
    print(f"train {len(train)}  val {len(val)}  test {len(test)}  cross {len(cross)}  oos {len(oos)}  showcase {len(show)}")
    y_test = np.array([config.LABEL2ID[r["domain"]] for r in test])
    results = {"device": device, "base_model": args.model_name, "seeds": args.seeds, "epochs": args.epochs,
               "sizes": {"train": len(train), "val": len(val), "test": len(test),
                         "cross_domain": len(cross), "out_of_scope": len(oos)}}

    # ---- baseline: TF-IDF + logistic regression
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    xtr = vec.fit_transform([r["text"] for r in train])
    lr = LogisticRegression(max_iter=2000, C=4.0).fit(xtr, [config.LABEL2ID[r["domain"]] for r in train])
    p_lr = lr.predict_proba(vec.transform([r["text"] for r in test]))
    results["tfidf_lr"] = {"test": metrics(y_test, p_lr), "tau_sweep_test": tau_sweep(y_test, p_lr),
                           "test_accuracy_95ci": bootstrap_ci(y_test, p_lr.argmax(1))}

    # ---- DistilBERT, several seeds
    per_seed, best_seed, best_val = [], None, -1.0
    for seed in args.seeds:
        model, tok, vf1, hist, secs = train_one(seed, train, val, args, device)
        p_test = predict_probs(model, tok, [r["text"] for r in test], device)
        entry = {"seed": seed, "best_val_macro_f1": vf1, "train_seconds": secs, "history": hist,
                 "test": metrics(y_test, p_test), "test_accuracy_95ci": bootstrap_ci(y_test, p_test.argmax(1)),
                 "tau_sweep_test": tau_sweep(y_test, p_test),
                 "cross_domain": failsafe(predict_probs(model, tok, [r["text"] for r in cross], device), cross, "cross_domain"),
                 "out_of_scope": failsafe(predict_probs(model, tok, [r["text"] for r in oos], device), oos, "out_of_scope")}
        ps = predict_probs(model, tok, [r["text"] for r in show], device)
        entry["showcase"] = [{"id": r["id"], "true": r["domain"], "pred": config.DOMAINS[int(p.argmax())],
                              "confidence": float(p.max()), "probs": {d: float(x) for d, x in zip(config.DOMAINS, p)}}
                             for r, p in zip(show, ps)]
        per_seed.append(entry)
        print(f"seed {seed}: test acc {entry['test']['accuracy']:.4f}  macro-F1 {entry['test']['macro_f1']:.4f}")
        if vf1 > best_val:
            best_val, best_seed = vf1, seed
            out = config.MODEL_DIR / "distilbert_domain"
            out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out)
            tok.save_pretrained(out)
    accs = [e["test"]["accuracy"] for e in per_seed]
    f1s = [e["test"]["macro_f1"] for e in per_seed]
    results["distilbert"] = {
        "per_seed": per_seed,
        "test_accuracy_mean": float(np.mean(accs)), "test_accuracy_sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "test_macro_f1_mean": float(np.mean(f1s)), "test_macro_f1_sd": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
        "saved_seed": best_seed,
    }
    (config.RESULTS_DIR / "classifier_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nDistilBERT test accuracy {np.mean(accs):.4f} (sd over seeds), macro-F1 {np.mean(f1s):.4f}")
    print(f"TF-IDF+LR test accuracy {results['tfidf_lr']['test']['accuracy']:.4f}")
    print(f"Saved seed {best_seed} to models/distilbert_domain; metrics in results/classifier_metrics.json")


if __name__ == "__main__":
    main()
