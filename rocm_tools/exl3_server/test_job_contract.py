#!/usr/bin/env python3
"""The job facts the injected-reasoning-end tracking (L-037, L-038) relies on. No GPU or model:
python test_job_contract.py

The server tells injected tokens from the model's own by sample position: it notes the window
[sampled + queued, sampled + after) when it calls constrain_output_now(), and counts the tokens it
is delivered. Two library mechanisms could move positions under that window (audit of 2026-11-11,
B2), and neither can reach a server job:

- requeue: a job requeues only past its max_rq_tokens budget. The server never passes one, and
  the default budget is the whole response plus one draft window, past max_new_tokens, where the
  job ends first (Job.__init__ "Default budget").
- banned-string rewind: constrain_output_now() accepts the text a partial banned-string match
  holds back and drops the rewind checkpoint, so no rewind crosses an injection.

These tests pin both facts, so that a change to either fails here before it breaks the tracking."""

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import server as S
from exllamav3.generator.job import Job


def test_server_jobs_have_no_requeue_budget():
    captured = {}

    class Capture:
        def __init__(self, generator, **kwargs):
            captured.update(kwargs)

    saved = S.AsyncJob, S.make_sampler, S.state.args, S.state.generator
    S.AsyncJob, S.make_sampler = Capture, (lambda req: None)
    S.state.args = SimpleNamespace(loop_window = 0)
    S.state.generator = SimpleNamespace()
    try:
        req = S.CompletionRequest(prompt = "x")
        S.make_job(req, torch.tensor([[1, 2, 3]]), 16, None, special = True)
    finally:
        S.AsyncJob, S.make_sampler, S.state.args, S.state.generator = saved
    assert captured, "make_job did not build a job"
    assert "max_rq_tokens" not in captured, \
        "a requeue budget moves sample positions under the injection window (audit B2): re-check the tracking"


def test_default_budget_never_requeues():
    # max_rq_tokens = max_new_tokens + 1 + draft window, rq_margin = draft window: requeue needs
    # new_tokens > max_new_tokens + 1, and the job ends at max_new_tokens
    src = inspect.getsource(Job)
    assert "self.max_rq_tokens = self.max_new_tokens + 1 + " in src, "the default requeue budget changed"
    assert inspect.signature(Job.__init__).parameters["max_rq_tokens"].default is None


def test_injection_drops_the_banned_string_checkpoint():
    src = inspect.getsource(Job.constrain_output_now)
    assert "self.checkpoint = None" in src, \
        "constrain_output_now no longer drops the banned-string checkpoint: a rewind could cross an injection"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
