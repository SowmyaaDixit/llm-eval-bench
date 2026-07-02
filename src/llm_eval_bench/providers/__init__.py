from .base import Provider
from .mock import MockGood, MockWeak, register_reference
from .anthropic import AnthropicProvider
from .openai import OpenAIProvider
from .local_hf import LocalHFProvider

REGISTRY = {
    "mock-good": MockGood, "mock-weak": MockWeak,
    "claude": AnthropicProvider, "gpt": OpenAIProvider, "local-hf": LocalHFProvider,
}


def build_provider(key: str) -> Provider:
    if key not in REGISTRY:
        raise KeyError(f"Unknown provider '{key}'. Options: {list(REGISTRY)}")
    return REGISTRY[key]()
