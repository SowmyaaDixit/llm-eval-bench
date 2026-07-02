"""LLM-as-judge: heuristic (offline) or real provider-backed."""
from __future__ import annotations
import re
from .similarity import semantic_similarity

JUDGE_RUBRIC = """You are grading an AI answer against a reference.
Score 1-5 where 5 = fully correct and complete, 1 = wrong/irrelevant.
Question: {prompt}
Reference: {reference}
Answer: {prediction}
Respond with ONLY the integer score."""


def heuristic_judge(prediction: str, reference: str, prompt: str = "") -> float:
    sim = semantic_similarity(prediction, reference)
    return float(min(5, max(1, round(1 + sim * 4))))


def llm_judge(prediction: str, reference: str, prompt: str, provider) -> float:
    text, _, _ = provider._generate(
        JUDGE_RUBRIC.format(prompt=prompt, reference=reference, prediction=prediction))
    m = re.search(r"[1-5]", text)
    return float(m.group()) if m else 0.0
