from llm_eval_bench.metrics import exact_match, token_f1, rouge_l, semantic_similarity


def test_exact_match():
    assert exact_match("Hello, World!", "hello world") == 1.0
    assert exact_match("foo", "bar") == 0.0


def test_token_f1():
    assert token_f1("the cat sat", "the cat sat") == 1.0
    assert 0.0 < token_f1("the cat", "the cat sat") < 1.0


def test_rouge_l():
    assert rouge_l("a b c d", "a b c d") == 1.0
    assert rouge_l("", "a b") == 0.0


def test_similarity_runs():
    assert 0.0 <= semantic_similarity("idempotent", "idempotent") <= 1.0
