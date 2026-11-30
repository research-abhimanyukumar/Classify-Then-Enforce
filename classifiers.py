"""Layer 2 step 1 - domain classifiers behind one interface.

Each backend returns (probs: dict domain->probability, error: str|None).
Latency is measured by the caller.
"""
import json

import numpy as np

import config


class TfidfClassifier:
    name = "tfidf_lr"

    def __init__(self, train_rows):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        x = self.vec.fit_transform([config.classifier_input(r["query"], r["response"]) for r in train_rows])
        self.lr = LogisticRegression(max_iter=2000, C=4.0).fit(x, [config.LABEL2ID[r["domain"]] for r in train_rows])

    def predict(self, query, response):
        p = self.lr.predict_proba(self.vec.transform([config.classifier_input(query, response)]))[0]
        return {config.ID2LABEL[int(c)]: float(v) for c, v in zip(self.lr.classes_, p)}, None


class DistilBertClassifier:
    name = "distilbert_finetuned"

    def __init__(self, model_dir):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()

    def predict(self, query, response):
        enc = self.tok(config.classifier_input(query, response), truncation=True, max_length=config.MAX_LEN,
                       return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            p = self.torch.softmax(self.model(**enc).logits, dim=-1)[0].cpu().numpy()
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        return {config.ID2LABEL[i]: float(v) for i, v in enumerate(p)}, None


class ZeroShotClassifier:
    name = "zero_shot_mnli"

    def __init__(self, model=config.ZERO_SHOT_MODEL):
        from transformers import pipeline
        self.pipe = pipeline("zero-shot-classification", model=model)
        self.labels = config.ZERO_SHOT_LABELS
        self.back = {v: k for k, v in self.labels.items()}

    def predict(self, query, response):
        res = self.pipe(config.classifier_input(query, response), candidate_labels=list(self.labels.values()),
                        truncation=True)
        return {self.back[l]: float(s) for l, s in zip(res["labels"], res["scores"])}, None


class LLMClassifier:
    """Gemini (or mock) as classifier. Confidence is the model's own number,
    which is not a calibrated probability; reported as such. No fallback:
    a failed or malformed call is recorded as an error."""
    name = "gemini_llm"
    SYSTEM = ("Classify the regulatory domain of this enterprise assistant interaction into exactly one of: "
              "'Employment', 'Financial', 'Healthcare'. Return JSON with keys 'domain' and 'confidence' "
              "(a number between 0 and 1).")

    def __init__(self, client):
        self.client = client
        self.last_latency_ms = None  # time inside the API call only, excluding client-side rate limiting

    def predict(self, query, response):
        self.last_latency_ms = None
        try:
            data, secs = self.client.json_call(self.SYSTEM, config.classifier_input(query, response), temperature=0.0)
            self.last_latency_ms = secs * 1e3
            dom = str(data.get("domain", "")).strip().capitalize()
            conf = float(data.get("confidence"))
            if dom not in config.DOMAINS or not 0 <= conf <= 1:
                return None, f"malformed output: {json.dumps(data)[:200]}"
        except Exception as e:  # noqa: BLE001
            return None, f"call failed: {e}"[:300]
        rest = (1 - conf) / (len(config.DOMAINS) - 1)
        return {d: (conf if d == dom else rest) for d in config.DOMAINS}, None


def top(probs):
    d = max(probs, key=probs.get)
    return d, probs[d]


def hardware_info():
    import platform
    info = {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
        info["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    try:
        import os
        info["cpu_count"] = os.cpu_count()
    except Exception:  # noqa: BLE001
        pass
    return info


def summarise_latency(ms):
    a = np.array(ms, dtype=float)
    if len(a) == 0:
        return {"n": 0}
    return {"n": int(len(a)), "mean_ms": float(a.mean()), "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)), "max_ms": float(a.max()), "min_ms": float(a.min())}
