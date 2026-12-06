#!/usr/bin/env python3
"""DRY sampling step, request validation and /health. No GPU, model or pytest needed:
python test_dry.py

- IDs outside the vocabulary (image embeddings at FIRST_MM_EMBEDDING_INDEX and up, negative padding)
  act as sequence breakers and are never candidates. They used to index past the logits inside the
  shared generator loop, which then failed every later request (docs/changes/reviews.md R-003).
- Breaker tokens are not penalized themselves, as in the text-generation-webui reference and the
  library's SS_DRY (R-009).
- The breaker-set cache is bounded (R-011); invalid sampling values are a 400 before any job exists;
  /health reports a generator that has died (R-010)."""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from fastapi import HTTPException
from fastapi.testclient import TestClient
from exllamav3.generator.sampler.custom import SamplingState
from exllamav3.tokenizer.mm_embedding import FIRST_MM_EMBEDDING_INDEX as MM
import dry_sampler as D
import server as S

DIM = 128


def penalties(seq, breakers = (), allowed_length = 2, multiplier = 1.0, base = 2.0):
    """Logit penalty per vocabulary entry for a single context row"""
    state = SamplingState(rand_u32 = 1, bsz = 1, dim = DIM, in_logits = torch.zeros(1, DIM),
                          past_ids = torch.tensor([seq]))
    step = D.SS_DRY(multiplier = multiplier, base = base, allowed_length = allowed_length,
                    breaker_ids = torch.tensor(list(breakers), dtype = torch.long))
    step.run(state)
    return -state.logits[0]


def test_text_repeat_is_penalized():
    pen = penalties([10, 20, 30, 10, 20])
    assert pen[30] == 1.0                      # match length 2 = allowed: multiplier * base ** 0
    assert int((pen != 0).sum()) == 1


def test_image_id_is_never_a_candidate():
    pen = penalties([10, 20, MM, 10, 20])      # raised "index 1000000000 is out of bounds" before
    assert (pen == 0).all()


def test_negative_padding_is_never_a_candidate():
    pen = penalties([10, 20, -1, 10, 20])
    assert (pen == 0).all()


def test_repeat_ending_on_an_image_is_not_matched():
    # The same image twice gives the same embedding IDs; a context ending on one is at a breaker
    pen = penalties([MM, MM + 1, 4, 5, 6, MM, MM + 1])
    assert (pen == 0).all()


def test_match_does_not_run_across_an_image():
    # Without the image as a breaker the suffix would match 3 tokens (7 8 9) and the penalty
    # would be base ** 1; the image cuts it to 2 (8 9)
    pen = penalties([7, 8, 9, 4, 7, MM, 8, 9])
    assert pen[4] == 1.0, pen[4]
    pen_text = penalties([7, 8, 9, 4, 7, 8, 9])
    assert pen_text[4] == 2.0, pen_text[4]


def test_breaker_follower_is_not_penalized():
    pen = penalties([10, 20, 3, 10, 20], breakers = [3])
    assert pen[3] == 0


def test_breaker_cache_is_bounded():
    D._breaker_cache.clear()
    tok = NS(get_id_to_piece_list = lambda: ["a", "b", "\n"],
             encode = lambda s, **kw: torch.tensor([[2]]))
    for i in range(3 * D.BREAKER_CACHE_SIZE):
        D.breaker_token_ids(tok, (f"x{i}",))
    assert len(D._breaker_cache) == D.BREAKER_CACHE_SIZE
    D._breaker_cache.clear()


S.state.args = NS(
    penalty_range = 1024, temperature = 0.8, min_p = 0.0, top_k = 0, top_p = 1.0,
    repetition_penalty = 1.0, presence_penalty = 0.0, frequency_penalty = 0.0,
    temperature_first = False, xtc_probability = 0.0, xtc_threshold = 0.1,
    dry_multiplier = 0.0, dry_base = 1.75, dry_allowed_length = 2, dry_penalty_last_n = -1,
    adaptive_target = 1.0, adaptive_decay = 0.0,
)
S.state.tokenizer = NS(get_id_to_piece_list = lambda: ["a", "b", "\n", ":"],
                       encode = lambda s, **kw: torch.tensor([[2]]))


def expect_400(**fields):
    try:
        S.make_sampler(S.SamplingFields(**fields))
    except HTTPException as e:
        assert e.status_code == 400, e.status_code
        return e.detail
    raise AssertionError(f"accepted {fields}")


def test_non_finite_values_are_rejected():
    for name in ("temperature", "top_p", "min_p", "repetition_penalty", "dry_multiplier", "dry_base",
                 "xtc_probability"):
        for bad in (float("nan"), float("inf")):
            expect_400(**{name: bad})
    expect_400(logit_bias = {"5": float("nan")})


def test_dry_ranges():
    expect_400(dry_multiplier = -1.0)
    expect_400(dry_multiplier = 0.8, dry_sequence_breakers = ["x"] * (S.MAX_DRY_BREAKERS + 1))
    expect_400(dry_multiplier = 0.8, dry_sequence_breakers = ["x" * (S.MAX_DRY_BREAKER_LEN + 1)])
    expect_400(dry_multiplier = 0.8, dry_sequence_breakers = '{"not": "a list"}')
    expect_400(dry_multiplier = 0.8, dry_sequence_breakers = "[1, 2]")
    # Valid DRY builds a custom stack containing the step; base < 1 disables it (llama.cpp)
    on = S.make_sampler(S.SamplingFields(dry_multiplier = 0.8))
    assert any(isinstance(s, D.SS_DRY) for s in on.steps)
    off = S.make_sampler(S.SamplingFields(dry_multiplier = 0.8, dry_base = 0.5))
    assert not any(isinstance(s, D.SS_DRY) for s in getattr(off, "steps", []))


def test_health_reports_dead_generator():
    client = TestClient(S.app)
    S.state.generator = None
    assert client.get("/health").status_code == 200
    S.state.generator = NS(error = None)
    assert client.get("/health").json() == {"status": "ok"}
    S.state.generator = NS(error = RuntimeError("index 1000000000 is out of bounds"))
    r = client.get("/health")
    assert r.status_code == 503, r.status_code
    assert r.json()["status"] == "error" and "out of bounds" in r.json()["error"]
    S.state.generator = None


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
