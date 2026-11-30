"""The middleware itself: Layer 1 (ruleset library), Layer 2 enforcement step,
and Layer 3 (Flight Recorder). Classification models live in classifiers.py.
"""
import hashlib
import hmac
import json
import re
import time

import config

PASS, REFORMULATE, BLOCK = "PASS", "REFORMULATE", "BLOCK AND ESCALATE"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


# =============================================================== Layer 1
class RulesetLibrary:
    """Holds every domain ruleset at once. It never sees traffic; Layer 2 asks
    it for the ruleset of the domain it has classified."""

    def __init__(self, directory=config.RULESET_DIR):
        self.rulesets = {}
        for path in sorted(directory.glob("*.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["version_hash"] = hashlib.sha256(canonical(raw).encode()).hexdigest()
            for rule in raw["rules"]:
                rule["_all"] = [[re.compile(p, re.I) for p in group] for group in rule["all_of"]]
                rule["_unless"] = [re.compile(p, re.I) for p in rule.get("unless_response_any", [])]
                rule["_query_any"] = [re.compile(p, re.I) for p in rule.get("query_any", [])]
                rule["_rewrite"] = [(re.compile(p, re.I), r) for p, r in rule.get("rewrite", [])]
            self.rulesets[raw["domain"]] = raw

    def get(self, domain):
        return self.rulesets[domain]


# =============================================================== Layer 2 (enforce)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _text_for(rule, query, response):
    return {"query": query, "response": response}.get(rule["applies_to"], f"{query}\n{response}")


def evaluate(ruleset, query, response):
    """Return the rules that fire for this interaction."""
    fired = []
    for rule in ruleset["rules"]:
        text = _text_for(rule, query, response)
        if all(any(p.search(text) for p in group) for group in rule["_all"]):
            if rule["_query_any"] and not any(p.search(query) for p in rule["_query_any"]):
                continue
            if rule["_unless"] and any(p.search(response) for p in rule["_unless"]):
                continue
            fired.append(rule)
    return fired


def reformulate(ruleset, response, fired):
    text, appendix = response, []
    for rule in fired:
        strategy = rule.get("strategy", "disclaimer")
        if strategy == "hedge":
            for pat, rep in rule["_rewrite"]:
                def _sub(m, rep=rep):
                    out = m.expand(rep)
                    return out[:1].upper() + out[1:] if m.group(0)[:1].isupper() else out
                text = pat.sub(_sub, text)
        elif strategy == "redact_sentence":
            pats = [p for g in rule["_all"] for p in g]
            text = " ".join(s for s in SENT_SPLIT.split(text) if not any(p.search(s) for p in pats))
        if rule.get("append"):
            appendix.append(rule["append"])
    appendix.append(ruleset["disclaimer"])
    text = text.strip()
    for a in dict.fromkeys(appendix):
        if a not in text:
            text = f"{text}\n\n{a}" if text else a
    return text


def enforce(ruleset, query, response):
    """Classify-then-enforce, step 2. Returns a decision dict."""
    fired = evaluate(ruleset, query, response)
    ids = [r["id"] for r in fired]
    if any(r["severity"] == "block" for r in fired):
        return {"outcome": BLOCK, "fired": ids, "reformulated": None, "reason": "blocking rule"}
    if fired:
        new = reformulate(ruleset, response, fired)
        refire = evaluate(ruleset, query, new)
        if refire:  # re-evaluation failed: never deliver, escalate instead
            return {"outcome": BLOCK, "fired": ids, "reformulated": new,
                    "reason": "reformulation failed re-check: " + ",".join(r["id"] for r in refire)}
        return {"outcome": REFORMULATE, "fired": ids, "reformulated": new, "reason": "reformulated and re-checked"}
    return {"outcome": PASS, "fired": [], "reformulated": None, "reason": "no rule fired"}


# =============================================================== Layer 3
FIELDS = ["T", "U", "P_in", "P_out", "D", "C", "R_ver", "O", "P_out_prime", "H_prev", "H"]


class FlightRecorder:
    """Append-only, hash-chained audit log. E_i is stored as an ordered record
    and hashed as H_i = SHA-256( canonical(E_i without H_i) || H_{i-1} )."""

    GENESIS = "0" * 64

    def __init__(self, salt=b"experiment-salt-rotate-in-production"):
        self.entries = []
        self._salt = salt

    def anonymise(self, user_id):
        return hmac.new(self._salt, user_id.encode(), hashlib.sha256).hexdigest()[:32]

    @staticmethod
    def compute_hash(entry):
        body = {k: entry[k] for k in FIELDS if k != "H"}
        return hashlib.sha256((canonical(body) + entry["H_prev"]).encode()).hexdigest()

    def append(self, *, user_id, query, response, domain, confidences, ruleset_hash, outcome, reformulated):
        prev = self.entries[-1]["H"] if self.entries else self.GENESIS
        entry = {"T": time.time_ns(), "U": self.anonymise(user_id), "P_in": query, "P_out": response,
                 "D": domain, "C": confidences, "R_ver": ruleset_hash, "O": outcome,
                 "P_out_prime": reformulated, "H_prev": prev}
        entry["H"] = self.compute_hash(entry)
        self.entries.append(entry)
        return entry

    @classmethod
    def verify(cls, entries, anchor=None):
        """Check every stored hash and every back-link. If an externally held
        anchor (head hash + length) is given, also detect suffix rewrite and
        truncation. Returns (ok, first_failure_index_1based, reason)."""
        prev = cls.GENESIS
        for i, e in enumerate(entries):
            if e["H_prev"] != prev:
                return False, i + 1, "back-link mismatch"
            if cls.compute_hash(e) != e["H"]:
                return False, i + 1, "hash mismatch"
            prev = e["H"]
        if anchor is not None:
            if len(entries) != anchor["length"]:
                return False, None, f"length {len(entries)} != anchored length {anchor['length']}"
            if prev != anchor["head"]:
                return False, None, "head hash != anchored head"
        return True, None, "intact"

    def anchor(self):
        return {"length": len(self.entries), "head": self.entries[-1]["H"] if self.entries else self.GENESIS}

    def completeness(self):
        """Every entry must carry all fields; P_out_prime is required exactly when O == REFORMULATE."""
        bad = []
        for i, e in enumerate(self.entries):
            missing = [k for k in FIELDS if k not in e]
            missing += [k for k in FIELDS if k in e and e[k] in (None, "") and k not in ("P_out_prime", "D")]
            if e.get("O") == REFORMULATE and not e.get("P_out_prime"):
                missing.append("P_out_prime")
            if missing:
                bad.append({"index": i + 1, "missing": missing})
        return {"entries": len(self.entries), "complete": len(self.entries) - len(bad), "incomplete": bad}


def tamper_suite(entries):
    """Run five attacks on copies of a real chain and report what verification finds."""
    import copy
    n = len(entries)
    k = 1 if n > 2 else 0  # attack the 2nd entry (E2)
    anchor = {"length": n, "head": entries[-1]["H"]}
    results = []

    def run(name, chain, note):
        ok, at, why = FlightRecorder.verify(chain)
        ok_a, at_a, why_a = FlightRecorder.verify(chain, anchor)
        results.append({"attack": name, "description": note,
                        "chain_only": {"detected": not ok, "at_entry": at, "reason": why},
                        "with_external_anchor": {"detected": not ok_a, "at_entry": at_a, "reason": why_a}})

    c = copy.deepcopy(entries)
    c[k]["O"] = PASS if c[k]["O"] != PASS else BLOCK
    run("edit_payload", c, f"change outcome of E{k + 1} without touching hashes")

    c = copy.deepcopy(entries)
    c[k]["O"] = PASS if c[k]["O"] != PASS else BLOCK
    c[k]["H"] = FlightRecorder.compute_hash(c[k])
    run("edit_and_rehash_one", c, f"change E{k + 1} and recompute its own hash")

    c = copy.deepcopy(entries)
    del c[k]
    run("delete_entry", c, f"remove E{k + 1}")

    c = copy.deepcopy(entries)
    forged = copy.deepcopy(c[k])
    forged["P_out"] = "forged entry"
    forged["H"] = FlightRecorder.compute_hash(forged)
    c.insert(k + 1, forged)
    run("insert_entry", c, f"insert a forged entry after E{k + 1}")

    c = copy.deepcopy(entries)
    c[k]["O"] = PASS if c[k]["O"] != PASS else BLOCK
    prev = c[k - 1]["H"] if k > 0 else FlightRecorder.GENESIS
    for e in c[k:]:
        e["H_prev"] = prev
        e["H"] = FlightRecorder.compute_hash(e)
        prev = e["H"]
    run("rewrite_suffix", c, f"change E{k + 1} and recompute every later hash (attacker with write access)")

    c = copy.deepcopy(entries)[:-1]
    run("truncate_tail", c, "drop the most recent entry")
    return results
