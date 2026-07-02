"""Offline deterministic providers so the harness runs with zero API keys."""
from __future__ import annotations
from .base import Provider

_REFERENCE_HINTS: dict[str, str] = {}


def register_reference(prompt: str, reference: str) -> None:
    _REFERENCE_HINTS[prompt] = reference


class MockGood(Provider):
    name = "mock-good"
    def _generate(self, prompt: str) -> tuple[str, int, int]:
        ref = _REFERENCE_HINTS.get(prompt, "")
        return ref, len(prompt.split()), len(ref.split())


class MockWeak(Provider):
    name = "mock-weak"
    def _generate(self, prompt: str) -> tuple[str, int, int]:
        ref = _REFERENCE_HINTS.get(prompt, "")
        words = ref.split()
        degraded = " ".join(words[: max(1, len(words) // 2)])
        return degraded, len(prompt.split()), len(degraded.split())
