"""Minimal agentic-eval: run a tool-using agent on tasks and score it.

Scores final-answer correctness and number of reasoning steps. The agent uses a
simple ReAct-style loop with one calculator tool. Works with any real provider
(claude/gpt); requires an API key. See README for usage.
"""
from __future__ import annotations
import re, json
from .providers import build_provider

CALC = re.compile(r"CALC\[(.*?)\]")
FINAL = re.compile(r"FINAL\[(.*?)\]")

SYSTEM = """You solve problems step by step using a calculator tool.
To use the calculator, output exactly: CALC[<python expression>]
When you know the answer, output exactly: FINAL[<answer>]
Use one action per turn."""


def run_agent(task: str, provider, max_steps: int = 5):
    transcript = f"{SYSTEM}\n\nProblem: {task}\n"
    steps = 0
    for _ in range(max_steps):
        steps += 1
        out, _, _ = provider._generate(transcript)
        transcript += out + "\n"
        if m := FINAL.search(out):
            return m.group(1).strip(), steps
        if m := CALC.search(out):
            try:
                result = str(eval(m.group(1), {"__builtins__": {}}, {}))
            except Exception as e:
                result = f"error: {e}"
            transcript += f"CALC_RESULT[{result}]\n"
    return "", steps


def evaluate(tasks_path: str, model: str = "claude"):
    provider = build_provider(model)
    rows, correct, total_steps = [], 0, 0
    with open(tasks_path) as f:
        tasks = [json.loads(l) for l in f if l.strip()]
    for t in tasks:
        answer, steps = run_agent(t["prompt"], provider)
        ok = answer.strip() == str(t["reference"]).strip()
        correct += ok; total_steps += steps
        rows.append({"id": t["id"], "answer": answer, "expected": t["reference"],
                     "correct": ok, "steps": steps})
    n = len(tasks) or 1
    summary = {"model": model, "accuracy": round(correct / n, 3),
               "avg_steps": round(total_steps / n, 2), "n": len(tasks)}
    return summary, rows


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/agent_tasks.jsonl"
    s, rows = evaluate(path)
    print(json.dumps(s, indent=2))
