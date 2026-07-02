from .exact_match import exact_match
from .f1 import token_f1
from .rouge import rouge_l
from .similarity import semantic_similarity
from .judge import llm_judge
from ..providers import build_provider

_judge_provider = None

def _get_judge():

    global _judge_provider

    if _judge_provider is None:

        _judge_provider = build_provider("claude")   # or "gpt"

    return _judge_provider


METRICS = {
    "exact_match": lambda p, r, prompt="": exact_match(p, r),
    "f1": lambda p, r, prompt="": token_f1(p, r),
    "rouge_l": lambda p, r, prompt="": rouge_l(p, r),
    "similarity": lambda p, r, prompt="": semantic_similarity(p, r),
    "judge": lambda p, r, prompt="": llm_judge(p, r, prompt, _get_judge()),
}
