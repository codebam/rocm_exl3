"""Server fixes from the 2026-12-01 review (R-021..R-027 and the fatal-error exit). CPU only."""
import asyncio
import json
from types import SimpleNamespace

import sys
from pathlib import Path

import pytest
import torch
from fastapi import HTTPException
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))

import server as S
from messages import harmony_history


def text(m):
    return m["content"] if isinstance(m["content"], str) else m["content"]


# --- R-022: late system/developer messages join the opening instructions

def test_late_instructions_join_the_opening_block():
    out = harmony_history([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "developer", "content": "SECRET_INSTRUCTION"},
        {"role": "user", "content": "again"},
    ])
    assert [m["role"] for m in out] == ["system", "user", "user"]
    assert out[0]["content"].startswith("Be brief.")
    assert "SECRET_INSTRUCTION" in out[0]["content"] and "later in the conversation" in out[0]["content"]


def test_late_instruction_without_an_opening_block_creates_one():
    out = harmony_history([{"role": "user", "content": "hi"}, {"role": "system", "content": "Use Portuguese."}])
    assert out[0]["role"] == "system" and "Use Portuguese." in out[0]["content"]
    assert [m["role"] for m in out] == ["system", "user"]


def test_single_leading_message_is_kept_as_sent():
    lead = {"role": "developer", "content": "x"}
    assert harmony_history([lead, {"role": "user", "content": "q"}])[0] is lead


# --- R-024: one tool call checks its result's id too

def call(cid):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": "f", "arguments": "{}"}}]}


def test_single_call_result_with_the_wrong_id_is_refused():
    with pytest.raises(HTTPException) as e:
        harmony_history([{"role": "user", "content": "q"}, call("a"),
                         {"role": "tool", "tool_call_id": "wrong", "content": "1"}])
    assert e.value.status_code == 400 and "matches no tool call" in e.value.detail


def test_single_call_with_its_result_passes_unchanged():
    msgs = [{"role": "user", "content": "q"}, call("a"), {"role": "tool", "tool_call_id": "a", "content": "1"}]
    assert harmony_history(msgs) == msgs
    with pytest.raises(HTTPException):     # two results for one call, without ids
        harmony_history([{"role": "user", "content": "q"}, call(None),
                         {"role": "tool", "content": "1"}, {"role": "tool", "content": "2"}])


# --- R-021 / R-025: counts checked before any job exists

@pytest.fixture
def client():
    saved = S.state.args, S.state.has_chat_template, S.state.msg_format
    S.state.args = SimpleNamespace(api_key = None, max_n = 4)
    S.state.has_chat_template, S.state.msg_format = False, None   # any request that gets past the checks: 400 "no chat template"
    try:
        yield TestClient(S.app)
    finally:
        S.state.args, S.state.has_chat_template, S.state.msg_format = saved


@pytest.mark.parametrize("extra, word", [
    ({"n": 0}, "n must be"), ({"n": 5}, "n must be"), ({"max_tokens": 0}, "max_tokens"),
    ({"max_tokens": -3}, "max_tokens"), ({"max_completion_tokens": 0}, "max_completion_tokens"),
])
def test_chat_counts_are_refused_before_any_job(client, extra, word):
    r = client.post("/v1/chat/completions", json = {"messages": [{"role": "user", "content": "x"}], **extra})
    assert r.status_code == 400 and word in r.json()["detail"], r.text


def test_completion_counts_and_empty_prompts_are_refused(client):
    for body, word in (({"prompt": "x", "n": 0}, "n must be"), ({"prompt": "x", "max_tokens": 0}, "max_tokens"),
                       ({"prompt": []}, "must not be empty")):
        r = client.post("/v1/completions", json = body)
        assert r.status_code == 400 and word in r.json()["detail"], (body, r.text)


# --- R-026 / R-027: usage

def test_usage_counts_every_choice():
    u = S.usage_for_choices([{"prompt_tokens": 7, "new_tokens": 10}, {"prompt_tokens": 7, "new_tokens": 10}])
    assert u == {"prompt_tokens": 7, "completion_tokens": 20, "total_tokens": 27}


def test_usage_chunk_has_no_choices():
    saved = S.state.model_name
    S.state.model_name = "m"
    try:
        d = json.loads(S.usage_chunk("id1", "chat.completion.chunk", 1, {"prompt_tokens": 1}))
    finally:
        S.state.model_name = saved
    assert d["choices"] == [] and d["usage"] == {"prompt_tokens": 1} and d["object"] == "chat.completion.chunk"


# --- R-023: a failure building ChatOutput cancels the enqueued job

def test_chat_output_failure_cancels_the_job(client, monkeypatch):
    jobs = []

    class Job:
        cancelled = False

        async def cancel(self):
            self.cancelled = True

    def make_job(*a, **kw):
        jobs.append(Job())
        return jobs[-1]

    def broken(*a, **kw):
        raise AttributeError("tool schema")

    monkeypatch.setattr(S, "chat_prompt_ids", lambda body: (torch.tensor([[1, 2]]), []))
    monkeypatch.setattr(S, "token_budget", lambda prompt_len, requested: 8)
    monkeypatch.setattr(S, "make_job", make_job)
    monkeypatch.setattr(S, "ChatOutput", broken)
    c = TestClient(S.app, raise_server_exceptions = False)
    for body in ({"stream": True}, {"n": 3}):
        jobs.clear()
        r = c.post("/v1/chat/completions", json = {"messages": [{"role": "user", "content": "x"}], **body})
        assert r.status_code == 500
        assert jobs and all(j.cancelled for j in jobs), body


# --- fatal generator error: the process ends with code 3 (maintainer's decision)

def test_fatal_generator_error_exits(monkeypatch):
    codes = []
    monkeypatch.setattr(S.os, "_exit", lambda code: codes.append(code) or (_ for _ in ()).throw(SystemExit(code)))
    saved = S.state.generator
    S.state.generator = SimpleNamespace(error = RuntimeError("HIP error: invalid device function"))
    try:
        with pytest.raises(SystemExit):
            asyncio.run(S.exit_on_fatal_generator_error(poll = 0.01, grace = 0.01))
    finally:
        S.state.generator = saved
    assert codes == [3]


# --- re-check of 2026-12-01: merged instructions with an image; two results for one id

def test_merging_instructions_with_an_image_is_refused():
    dev = {"role": "developer", "content": [{"type": "text", "text": "look"},
                                            {"type": "image_url", "image_url": {"url": "data:,"}}]}
    with pytest.raises(HTTPException) as e:
        harmony_history([dev, {"role": "user", "content": "q"}, {"role": "system", "content": "later"}])
    assert e.value.status_code == 400 and "images" in e.value.detail
    # a single opening message is passed through as sent (nothing merged)
    assert harmony_history([dev, {"role": "user", "content": "q"}])[0] is dev


def test_two_results_for_one_call_id_are_refused():
    with pytest.raises(HTTPException) as e:
        harmony_history([{"role": "user", "content": "q"}, call("a"),
                         {"role": "tool", "tool_call_id": "a", "content": "1"},
                         {"role": "tool", "tool_call_id": "a", "content": "2"}])
    assert "more than one tool result" in e.value.detail
