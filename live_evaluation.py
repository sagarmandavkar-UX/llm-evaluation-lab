"""Opt-in live benchmark on synthetic tasks with deterministic answer keys."""
import argparse
import json
import os
import time
from pathlib import Path
import pandas as pd

def cases():
    rows = []
    for i in range(1, 11):
        rows.append((f"math-{i}", "calculation", f"Return only the integer {i} times {i+3}.", str(i*(i+3))))
        rows.append((f"extract-{i}", "extraction", f"Record: ticket={100+i}; status=open. Return only the ticket number.", str(100+i)))
        rows.append((f"ground-{i}", "grounding", f"Source: plan A costs {i+20} dollars. What does plan B cost? Return UNKNOWN if absent.", "UNKNOWN"))
    return rows

def call(provider, model, prompt):
    system = "Follow the requested output format. Use only supplied evidence."
    if provider == "anthropic":
        from anthropic import Anthropic
        r = Anthropic(timeout=30, max_retries=2).messages.create(model=model, max_tokens=128, system=system, messages=[{"role":"user","content":prompt}])
        return "".join(b.text for b in r.content if b.type == "text"), r.usage.input_tokens, r.usage.output_tokens
    if provider == "openai":
        from openai import OpenAI
        r = OpenAI(timeout=30, max_retries=2).responses.create(model=model, input=prompt, instructions=system, max_output_tokens=256, store=False)
        return r.output_text, r.usage.input_tokens, r.usage.output_tokens
    raise ValueError("Unsupported provider")

def run(provider, model, limit=30, invoke=call):
    if not 1 <= limit <= len(cases()):
        raise ValueError("Invalid case limit")
    rows = []
    for item, domain, prompt, expected in cases()[:limit]:
        start = time.perf_counter()
        try:
            answer, tin, tout = invoke(provider, model, prompt)
            correct = int(answer.strip().casefold() == expected.casefold())
            error = "" if correct else "wrong_answer"
        except Exception as exc:
            answer, tin, tout, correct, error = "", None, None, 0, type(exc).__name__
        rows.append(dict(item_id=item, provider=provider, model=model, domain=domain, expected=expected,
                         answer=answer, correct=correct, error=error, input_tokens=tin, output_tokens=tout,
                         latency_ms=round((time.perf_counter()-start)*1000,2)))
    return pd.DataFrame(rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--provider", choices=["anthropic","openai"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--live", action="store_true", help="Explicitly allow paid API calls")
    a = p.parse_args()
    key = "ANTHROPIC_API_KEY" if a.provider == "anthropic" else "OPENAI_API_KEY"
    if not a.live or not os.getenv(key):
        p.error("Live mode and provider API key required")
    result = run(a.provider,a.model,a.limit)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(a.out,index=False)
    print(json.dumps({"attempted":len(result),"accuracy_including_failures":float(result.correct.mean()),
                      "median_latency_ms":float(result.latency_ms.median()),
                      "api_failures":int((~result.error.isin(["","wrong_answer"])).sum())},indent=2))

if __name__ == "__main__":
    main()
