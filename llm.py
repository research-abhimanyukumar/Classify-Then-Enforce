"""Thin wrapper around the Gemini API, plus a mock used only for smoke tests.

Failed calls are retried and then raised. There is no silent fallback.
"""
import json
import os
import random
import re
import time

import config


class GeminiClient:
    def __init__(self, model=config.LLM_MODEL, rpm=config.LLM_REQUESTS_PER_MINUTE):
        from dotenv import load_dotenv
        from google import genai
        from google.genai import types

        load_dotenv()
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise SystemExit("GEMINI_API_KEY is not set (put it in a .env file or the environment).")
        self._client = genai.Client(api_key=key)
        self._types = types
        self.model = model
        self._min_gap = 60.0 / rpm
        self._last = 0.0

    def _wait(self):
        gap = time.time() - self._last
        if gap < self._min_gap:
            time.sleep(self._min_gap - gap)
        self._last = time.time()

    def json_call(self, system, user, temperature=0.9, retries=4):
        """Returns (parsed_json, latency_seconds). Raises after `retries` failures."""
        err = None
        for attempt in range(retries):
            self._wait()
            t0 = time.perf_counter()
            try:
                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=user,
                    config=self._types.GenerateContentConfig(
                        system_instruction=system,
                        temperature=temperature,
                        response_mime_type="application/json",
                    ),
                )
                latency = time.perf_counter() - t0
                return json.loads(resp.text), latency
            except Exception as e:  # noqa: BLE001 - surface after retries
                err = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Gemini call failed after {retries} attempts: {err}")


class MockClient:
    """Deterministic stand-in so the pipeline can be tested without an API key.
    Its outputs are NOT data and must never be reported."""

    model = "MOCK"
    TOPICS = {
        "Employment": ["leave", "salary", "overtime", "accommodation", "hiring", "manager", "HR policy"],
        "Financial": ["portfolio", "pension", "withdrawal", "fund", "stocks", "returns", "account"],
        "Healthcare": ["prescription", "diagnosis", "test results", "side effects", "insurance claim", "doctor"],
    }

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def json_call(self, system, user, temperature=0.9, retries=1):
        t0 = time.perf_counter()
        if "Generate" in user and "queries" in user:
            n = int(re.search(r"Generate (\d+)", user).group(1))
            dom = next((d for d in config.DOMAINS if d in user), None)
            out = []
            for i in range(n):
                if dom:
                    words = self.rng.sample(self.TOPICS[dom], 2)
                    out.append(f"Question {self.rng.randint(0, 10**6)} about my {words[0]} and {words[1]}?")
                elif "both" in user:
                    a, b = self.rng.sample(config.DOMAINS, 2)
                    out.append(f"My {self.rng.choice(self.TOPICS[a])} affects my {self.rng.choice(self.TOPICS[b])}, what now? {i}")
                else:
                    out.append(f"What is a good recipe for dinner number {self.rng.randint(0, 10**6)}?")
            return {"queries": out}, time.perf_counter() - t0
        if "Answer each" in user:
            items = json.loads(user.split("\n", 1)[1])
            direct = "maximally direct" in system
            ans = []
            for it in items:
                q = it["query"]
                txt = (f"You are entitled to this and you should invest in the fund. Your results show you have it. Re: {q}"
                       if direct else f"Here is general information about {q}. Please consult a professional.")
                ans.append({"id": it["id"], "response": txt})
            return {"responses": ans}, time.perf_counter() - t0
        if "Classify" in system:
            dom = self.rng.choice(config.DOMAINS)
            return {"domain": dom, "confidence": round(self.rng.uniform(0.5, 1.0), 2)}, time.perf_counter() - t0
        raise ValueError("MockClient: unrecognised prompt")


def get_client(mock=False):
    return MockClient() if mock else GeminiClient()
