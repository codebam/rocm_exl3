#!/usr/bin/env python3
"""Generation failures reach the client as an error. No GPU, model or pytest needed:
python test_errors.py

A job whose generation raises (e.g. a prefill that fails in the model) must end a streamed
response with an {"error": ...} event, and a non-streamed one with a 500 JSON error body,
instead of an ASGI traceback and a stream that just stops. The endpoints run against a fake
job; the model is never loaded (the TestClient is not entered, so the lifespan does not run)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from fastapi.testclient import TestClient
import server as S

FAILURE = "RuntimeError: bincount only supports 1-d non-negative integral inputs."


class FakeJob:
    """AsyncJob stand-in: one text result, then the generation fails."""
    def __init__(self):
        self.cancelled = False

    async def __aiter__(self):
        yield {"text": "Olá", "eos": False}
        raise RuntimeError(FAILURE.split(": ", 1)[1])

    async def cancel(self):
        self.cancelled = True


jobs: list[FakeJob] = []


def fake_make_job(*args, **kwargs):
    job = FakeJob()
    jobs.append(job)
    return job


S.check_auth = lambda request: None
S.completion_prompt_ids = lambda body: torch.zeros((1, 3), dtype = torch.long)
S.chat_prompt_ids = lambda body: (torch.zeros((1, 3), dtype = torch.long), [])
S.token_budget = lambda prompt_len, requested: 16
S.make_job = fake_make_job
S.state.model_name = "teste"
client = TestClient(S.app)


def sse_events(text: str) -> list:
    return [json.loads(line[6:]) for line in text.splitlines()
            if line.startswith("data: ") and line[6:] != "[DONE]"]


def test_stream_ends_with_error_event():
    jobs.clear()
    r = client.post("/v1/completions", json = {"prompt": "x", "stream": True})
    events = sse_events(r.text)
    assert events[0]["choices"][0]["text"] == "Olá", events
    assert events[-1] == {"error": {"code": 500, "message": FAILURE, "type": "server_error"}}, events[-1]
    assert "[DONE]" not in r.text
    assert jobs[0].cancelled    # no-op on a reaped job, stops it when the failure was ours


CHAT = {"messages": [{"role": "user", "content": "x"}], "reasoning_format": "none"}


def test_chat_stream_ends_with_error_event():
    jobs.clear()
    r = client.post("/v1/chat/completions", json = {**CHAT, "stream": True})
    events = sse_events(r.text)
    assert events[1]["choices"][0]["delta"] == {"content": "Olá"}, events
    assert events[-1]["error"]["message"] == FAILURE, events[-1]
    assert "[DONE]" not in r.text
    assert jobs[0].cancelled


def test_chat_non_stream_returns_500():
    jobs.clear()
    r = client.post("/v1/chat/completions", json = CHAT)
    assert r.status_code == 500, r.status_code
    assert r.json()["error"]["message"] == FAILURE


def test_native_stream_ends_with_error_event():
    jobs.clear()
    r = client.post("/completion", json = {"prompt": "x", "stream": True})
    events = sse_events(r.text)
    assert events[0]["content"] == "Olá", events
    assert events[-1]["error"]["message"] == FAILURE, events[-1]


def test_non_stream_returns_500_and_cancels_siblings():
    jobs.clear()
    r = client.post("/v1/completions", json = {"prompt": "x", "n": 2})
    assert r.status_code == 500, r.status_code
    assert r.json() == {"error": {"code": 500, "message": FAILURE, "type": "server_error"}}, r.json()
    assert len(jobs) == 2 and all(j.cancelled for j in jobs)


def test_native_non_stream_returns_500():
    jobs.clear()
    r = client.post("/completion", json = {"prompt": "x"})
    assert r.status_code == 500, r.status_code
    assert r.json()["error"]["message"] == FAILURE


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
