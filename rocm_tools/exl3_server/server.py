#!/usr/bin/env python3
"""
exl3_server - a llama.cpp-style OpenAI-compatible HTTP server for exllamav3.

Model loading / sampling flags mirror examples/chat.py (they come from
exllamav3.model_init.add_args), so anything you pass to chat.py works here too.

Endpoints:
    GET  /health                  liveness probe
    GET  /props                   model name, context size, chat template info
    GET  /v1/models               OpenAI model list
    POST /v1/chat/completions     OpenAI chat API; prompt built with the model's
                                  own HF chat template (tokenizer_config.json)
    POST /v1/chat/completions/control
                                  end a running completion's reasoning (llama.cpp WebUI)
    POST /v1/completions          OpenAI text-completion API; the prompt is used
                                  verbatim (special tokens encoded), so clients
                                  like SillyTavern in Text Completion mode can
                                  apply their own instruct template instead
    POST /tokenize                {"content": str} -> {"tokens": [...]}
    POST /detokenize              {"tokens": [...]} -> {"content": str}

Streaming uses standard OpenAI SSE chunks, terminated with "data: [DONE]".

Reasoning (llama.cpp semantics, see reasoning.py): with reasoning_format "none" (the default on
non-Harmony models, -rf/--reasoning_format or per request) <think> output stays in the content. Any other value
returns it as reasoning_content, honors thinking_budget_tokens, and assistant history may carry
reasoning_content back. timings_per_token adds llama.cpp-style "timings" to chat chunks.

Images (-vision): chat messages may carry image_url parts with base64 data: URLs; the model's
vision encoder turns them into embeddings placed where the chat template renders each image
(see messages.py). /props reports modalities.vision accordingly.

Tool calling (see tool_calls.py): request tools go to the chat template; the model's <tool_call>
blocks come back as OpenAI tool_calls with finish_reason "tool_calls".

Message-structured formats (see harmony.py; -chf/--chat_format), detected at load: Harmony (gpt-oss)
and Muse-Glimmer. Reasoning messages are returned as reasoning_content, the answer as content,
messages to declared tools as tool_calls; reasoning_format defaults to "auto" on these models.
History is normalized for the model's template (messages.py).
"""

import sys, os
from pathlib import Path

# CPU MoE offload (-mcl / -mcs): pin the expert workers one per physical core, with the host
# process kept off their logical processors (EXL3_MOE_HOST_CORES), unless asked otherwise.
# Upstream leaves pinning off on Linux, trusting the scheduler; on an 18-core i9-9980XE
# (CachyOS kernel, Qwen3.8-Flash-Next at -mcl 38 -mct 18) decode ran 24.7 t/s unpinned and 28.7
# pinned, steady across restarts. Read when the worker starts. EXL3_MOE_CPU_PIN=0 unpins.
os.environ.setdefault("EXL3_MOE_CPU_PIN", "1")

# Prefer an installed exllamav3; fall back to the repo this script lives in
# (rocm_tools/exl3_server -> repo root), then to sibling checkouts
try:
    import exllamav3  # noqa: F401
except ImportError:
    here = Path(__file__).resolve()
    candidates = [here.parents[2]] + [here.parents[2].parent / d for d in ("rocm_exl3", "exllamav3")]
    for p in candidates:
        if (p / "exllamav3" / "__init__.py").exists():
            sys.path.insert(0, str(p))
            break
    import exllamav3  # noqa: F401

import argparse
import asyncio
import gc
import hashlib
import io
import json
import math
import time
import traceback
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager

import torch
# HIP graphs off on ROCm unless asked for (EXL3_GRAPHS=1). Read lazily on the first Graph().
if torch.version.hip:
    os.environ.setdefault("EXL3_GRAPHS", "0")
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from sse_starlette.sse import EventSourceResponse


class CancellingStreamResponse(EventSourceResponse):
    """EventSourceResponse that guarantees the body iterator is closed when streaming
    stops for any reason. Under ASGI spec >= 2.4 a client disconnect surfaces as an
    OSError from send() in *this* class's frame -- the suspended generator would
    otherwise be abandoned un-closed and its job would keep generating until GC
    (issue seen with SillyTavern's stop button). aclose() forces the generator's
    finally block, which cancels the job."""
    async def _stream_response(self, send) -> None:
        try:
            await super()._stream_response(send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if aclose is not None:
                await aclose()
from pydantic import BaseModel, ConfigDict, Field

from exllamav3 import AsyncGenerator, AsyncJob, Generator, Job, Model, model_init
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.sampler import (
    ComboSampler, CustomSampler, SS_LogitBias, SS_RepP, SS_PresFreqP, SS_Argmax,
    SS_Temperature, SS_MinP, SS_TopK, SS_TopP, SS_XTC, SS_AdaptiveP, SS_Sample,
)
from dry_sampler import SS_DRY, breaker_token_ids
from messages import normalize_messages, substitute_placeholders
from reasoning import CLOSE_TAG, OPEN_TAG, ReasoningSplitter
from tool_calls import ToolCallParser
from harmony import START as MSG_START, MessageParser
import harmony

DEFAULT_DRY_BREAKERS = ("\n", ":", "\"", "*")

# Injected when a thinking budget runs out (llama.cpp ends the block the same way)
REASONING_BUDGET_END = f"\n{CLOSE_TAG}\n\n"


# ---------------------------------------------------------------------------
# Server state
# ---------------------------------------------------------------------------

class ServerState:
    args: argparse.Namespace = None
    model = None
    config = None
    cache = None
    tokenizer = None
    draft_model = None
    draft_cache = None
    generator: AsyncGenerator | None = None
    model_name: str = "exl3-model"
    context_length: int = 0
    stop_token_ids: list[int] = []
    has_chat_template: bool = False
    default_template_kwargs: dict = {}
    msg_format = None                       # harmony.HARMONY / GLIMMER for message-structured models
    control_ids: dict | None = None         # their control token id -> string (harmony.py)
    reasoning_default: str | None = None    # -rf, or the per-format default when not given
    ngram_lock: dict | None = None          # -ngl report (exllamav3/rocm_py/ngram_lock.py)
    vision_model = None                     # -vision: the model's image encoder component
    image_cache: OrderedDict = OrderedDict()  # sha256 of image bytes -> MMEmbedding (LRU)
    running_chats: dict = {}                # completion id -> ChatOutput, for /v1/chat/completions/control
    lock = None  # asyncio.Lock for load-time init

state = ServerState()


# ---------------------------------------------------------------------------
# Request schemas (extra fields are ignored so any OpenAI-ish client works)
# ---------------------------------------------------------------------------

class SamplingFields(BaseModel):
    model_config = ConfigDict(extra = "ignore")
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None   # common extension (ST, vLLM, ...)
    penalty_range: int | None = None          # extension: sustain/decay range in tokens
    logit_bias: dict[str, float] | None = None
    seed: int | None = None
    # llama.cpp-style extended samplers
    xtc_probability: float | None = None
    xtc_threshold: float | None = None
    dry_multiplier: float | None = None
    dry_base: float | None = None
    dry_allowed_length: int | None = None
    dry_penalty_last_n: int | None = None
    dry_sequence_breakers: list[str] | str | None = None
    # exllamav3 extensions
    banned_strings: list[str] | None = None
    decode_special_tokens: bool = False

class ChatCompletionRequest(SamplingFields):
    model: str | None = None
    messages: list[dict]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool = False
    stream_options: dict | None = None
    stop: str | list[str] | None = None
    n: int = 1
    tools: list[dict] | None = None
    # "auto" (the default with tools) or "none"; forcing a call ("required" or a named function)
    # would need constrained decoding, which is not implemented
    tool_choice: str | dict | None = None
    parallel_tool_calls: bool = True
    # Template control extensions (llama.cpp / vLLM style)
    chat_template_kwargs: dict | None = None
    add_generation_prompt: bool = True
    continue_final_message: bool = False
    # llama.cpp reasoning extensions: "none" keeps <think> in the content, anything else
    # ("auto", "deepseek") splits it into reasoning_content; None means the -rf default
    reasoning_format: str | None = None
    thinking_budget_tokens: int | None = None
    # OpenAI's reasoning effort ("low", "medium", "high"): passed to the chat template as the
    # reasoning_effort variable (gpt-oss reads it) unless chat_template_kwargs sets it
    reasoning_effort: str | None = None
    timings_per_token: bool = False

class CompletionRequest(SamplingFields):
    model: str | None = None
    prompt: str | list = ""
    max_tokens: int | None = None
    stream: bool = False
    stream_options: dict | None = None
    stop: str | list[str] | None = None
    n: int = 1
    # Extensions for raw-prompt clients (SillyTavern Text Completion etc.)
    add_bos: bool = True
    parse_special: bool = True

class NativeCompletionRequest(BaseModel):
    """llama.cpp-native /completion request (subset). DRY and XTC are honored;
    other native samplers (mirostat, dynatemp, typical_p, grammar) are ignored."""
    model_config = ConfigDict(extra = "ignore")
    prompt: str | list = ""
    n_predict: int = -1
    stream: bool = False
    stop: list[str] | None = None
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    repeat_last_n: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    seed: int | None = None
    ignore_eos: bool = False
    logit_bias: list | dict | None = None
    xtc_probability: float | None = None
    xtc_threshold: float | None = None
    dry_multiplier: float | None = None
    dry_base: float | None = None
    dry_allowed_length: int | None = None
    dry_penalty_last_n: int | None = None
    dry_sequence_breakers: list[str] | str | None = None
    return_tokens: bool = False
    cache_prompt: bool = True   # accepted for compatibility; exl3 dedups prefix pages anyway
    add_bos: bool = True
    parse_special: bool = True

class ControlRequest(BaseModel):
    model_config = ConfigDict(extra = "ignore")
    id: str = ""
    action: str = ""


class ApplyTemplateRequest(BaseModel):
    model_config = ConfigDict(extra = "ignore")
    messages: list[dict]
    add_generation_prompt: bool = True
    chat_template_kwargs: dict | None = None

class TokenizeRequest(BaseModel):
    model_config = ConfigDict(extra = "ignore")
    content: str = ""
    add_bos: bool = False
    parse_special: bool = True

class DetokenizeRequest(BaseModel):
    model_config = ConfigDict(extra = "ignore")
    tokens: list[int] = Field(default_factory = list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Limits on client-supplied DRY breakers: each new set scans the vocabulary (dry_sampler.py)
MAX_DRY_BREAKERS = 64
MAX_DRY_BREAKER_LEN = 64


def _finite(name: str, value):
    """A sampling value that went through JSON may still be NaN/Infinity (Python's json accepts
    both); the samplers would turn it into NaN logits or raise inside the shared generator loop."""
    if value is not None and not math.isfinite(float(value)):
        raise HTTPException(400, f"{name} must be a finite number")
    return value


def dry_breakers(req: SamplingFields) -> list[str]:
    breakers = req.dry_sequence_breakers
    if isinstance(breakers, str):
        try:
            breakers = json.loads(breakers)
        except json.JSONDecodeError:
            raise HTTPException(400, "dry_sequence_breakers must be a JSON array of strings")
    if breakers is None:
        return list(DEFAULT_DRY_BREAKERS)
    if not isinstance(breakers, list) or not all(isinstance(b, str) for b in breakers):
        raise HTTPException(400, "dry_sequence_breakers must be a JSON array of strings")
    if len(breakers) > MAX_DRY_BREAKERS or any(len(b) > MAX_DRY_BREAKER_LEN for b in breakers):
        raise HTTPException(400, f"dry_sequence_breakers: at most {MAX_DRY_BREAKERS} strings "
                                 f"of up to {MAX_DRY_BREAKER_LEN} characters")
    return breakers


def make_sampler(req: SamplingFields):
    """Merge request-level sampling params over the CLI defaults. Invalid values are a 400 here,
    before a job exists: a sampler that raises later does so inside the generator's shared loop."""
    a = state.args
    def pick(rv, av):
        return rv if rv is not None else av
    logit_bias = None
    if req.logit_bias:
        try:
            logit_bias = {int(k): _finite("logit_bias", float(v)) for k, v in req.logit_bias.items()}
        except (ValueError, TypeError):
            raise HTTPException(400, "logit_bias keys must be token IDs")
    for name in ("temperature", "top_p", "min_p", "frequency_penalty", "presence_penalty",
                 "repetition_penalty", "xtc_probability", "xtc_threshold", "dry_multiplier",
                 "dry_base"):
        _finite(name, getattr(req, name))
    penalty_range = pick(req.penalty_range, a.penalty_range)
    temperature = pick(req.temperature, a.temperature)
    min_p = pick(req.min_p, a.min_p)
    top_k = pick(req.top_k, a.top_k)
    top_p = pick(req.top_p, a.top_p)
    rep_p = pick(req.repetition_penalty, a.repetition_penalty)
    pres_p = pick(req.presence_penalty, a.presence_penalty)
    freq_p = pick(req.frequency_penalty, a.frequency_penalty)
    temp_last = not a.temperature_first

    xtc_p = pick(req.xtc_probability, a.xtc_probability)
    xtc_t = pick(req.xtc_threshold, a.xtc_threshold)
    dry_mult = pick(req.dry_multiplier, a.dry_multiplier)
    dry_base = pick(req.dry_base, a.dry_base)
    dry_last_n = pick(req.dry_penalty_last_n, a.dry_penalty_last_n)
    if dry_mult < 0.0:
        raise HTTPException(400, "dry_multiplier must be >= 0 (0 disables DRY)")
    use_xtc = xtc_p > 0.0 and xtc_t <= 0.5
    # dry_base below 1 disables DRY, as in llama.cpp (the penalty would shrink with the repeat)
    use_dry = dry_mult > 0.0 and dry_last_n != 0 and dry_base >= 1.0

    if not use_xtc and not use_dry:
        # Plain stack; ComboSampler keeps the fused-kernel fast path
        return ComboSampler(
            rep_p = rep_p, pres_p = pres_p, freq_p = freq_p,
            rep_sustain_range = penalty_range, rep_decay_range = penalty_range,
            temperature = temperature, min_p = min_p, top_k = top_k, top_p = top_p,
            temp_last = temp_last,
            adaptive_target = a.adaptive_target, adaptive_decay = a.adaptive_decay,
            logit_bias = logit_bias,
        )

    # Custom stack mirroring ComboSampler's order, with DRY among the penalty steps and
    # XTC after truncation (exllamav2 placement)
    stack = [
        SS_LogitBias(logit_bias or {}),
        SS_RepP(rep_p, penalty_range, penalty_range),
        SS_PresFreqP(pres_p, freq_p, penalty_range, penalty_range),
    ]
    if use_dry:
        breakers = dry_breakers(req)
        stack.append(SS_DRY(
            multiplier = dry_mult,
            base = dry_base,
            allowed_length = pick(req.dry_allowed_length, a.dry_allowed_length),
            penalty_last_n = dry_last_n,
            breaker_ids = harmony_breakers(breaker_token_ids(state.tokenizer, tuple(breakers))),
        ))
    if temperature == 0.0 or top_k == 1:
        stack.append(SS_Argmax())
    else:
        stack += [
            SS_Temperature(temperature if not temp_last else 1.0),
            SS_MinP(min_p),
            SS_TopK(top_k),
            SS_TopP(top_p),
        ]
        if use_xtc:
            stack.append(SS_XTC(xtc_p, xtc_t, tokenizer = state.tokenizer))
        stack.append(SS_Temperature(temperature if temp_last else 1.0))
        if a.adaptive_target != 1.0:
            stack.append(SS_AdaptiveP(a.adaptive_target, a.adaptive_decay))
        else:
            stack.append(SS_Sample())
    return CustomSampler(stack)


def harmony_breakers(ids: torch.Tensor) -> torch.Tensor:
    """DRY breakers plus the control tokens of a message-structured model: the same header run
    (<|end|><|start|>assistant<|channel|>final<|message|>) repeats through any conversation."""
    if state.control_ids is None:
        return ids
    extra = torch.tensor(sorted(state.control_ids), dtype = ids.dtype)
    return torch.unique(torch.cat([ids, extra]))


def stop_conditions_for(req_stop: str | list[str] | None, ignore_eos: bool = False) -> list:
    conds: list = [] if ignore_eos else list(state.stop_token_ids)
    if req_stop:
        stops = [req_stop] if isinstance(req_stop, str) else list(req_stop)
        conds += [s for s in stops if s]
    return conds


def check_request_counts(n: int, *limits: tuple[str, int | None]):
    """400 before any job exists (2026-12-01 review, R-021/R-025): n within 1..-max_n, and every
    explicit length limit at least 1 (0 or less reached an assert, or the `or` dropped it)."""
    max_n = getattr(state.args, "max_n", None) or 16
    if not 1 <= n <= max_n:
        raise HTTPException(400, f"n must be between 1 and {max_n} (-max_n)")
    for name, value in limits:
        if value is not None and value < 1:
            raise HTTPException(400, f"{name} must be at least 1")


def token_budget(prompt_len: int, requested: int | None) -> int:
    """Largest completion length that still fits the cache (jobs occupy whole pages).
    The job reserves max_new + 1 + num_draft_tokens past the prompt (one speculative window
    beyond the limit, see Job.prepare_for_queue), so the draft window comes off the budget too."""
    usable = state.context_length // PAGE_SIZE * PAGE_SIZE
    budget = usable - prompt_len - 1 - state.generator.generator.num_draft_tokens
    if budget <= 0:
        raise HTTPException(
            400,
            f"Prompt is {prompt_len} tokens but the cache only holds {state.context_length}. "
            f"Increase --cache_size or shorten the prompt."
        )
    if state.args.max_response_tokens:
        budget = min(budget, state.args.max_response_tokens)
    if requested is not None:
        budget = min(budget, requested)
    return budget


def finish_reason(eos_reason: str | None, tool_calls: bool = False) -> str:
    if eos_reason == "max_new_tokens":
        return "length"
    return "tool_calls" if tool_calls else "stop"


def template_caps(template: str, harmony: bool = False) -> dict:
    calls = "tool_call" in template
    return {
        "supports_tools": "tools" in template,
        "supports_tool_calls": calls,
        # A Harmony model stops at <|call|>: one call per response
        "supports_parallel_tool_calls": calls and not harmony,
        "supports_tool_responses": "tool_response" in template or "'tool'" in template or '"tool"' in template,
    }


def tools_active(req: "ChatCompletionRequest") -> list[dict] | None:
    """The request's tools if the model may call them: tools given and tool_choice "auto"/unset.
    "none" hides them from the template (llama.cpp does the same); a forced choice is refused,
    since it would need constrained decoding to guarantee."""
    choice = req.tool_choice
    if not req.tools or choice == "none":
        return None
    if choice not in (None, "auto"):
        raise HTTPException(400, f"tool_choice {choice!r} is not supported; use \"auto\" or \"none\"")
    return req.tools


def make_job(req: SamplingFields, ids: torch.Tensor, max_new: int,
             stop: str | list[str] | None, identifier: int = 0,
             ignore_eos: bool = False, embeddings: list | None = None,
             special: bool = False) -> AsyncJob:
    a = state.args
    return AsyncJob(
        state.generator,
        input_ids = ids,
        embeddings = embeddings or None,
        max_new_tokens = max_new,
        stop_conditions = stop_conditions_for(stop, ignore_eos),
        sampler = make_sampler(req),
        seed = req.seed,
        banned_strings = req.banned_strings or [],
        # special: a Harmony chat job. Its control tokens must survive every decode, including the
        # job's UTF-8 repair, which drops special tokens unless asked to keep them
        decode_special_tokens = req.decode_special_tokens or special,
        # The detector (turboderp 805caee9) has no fixed window: -lw only switches it on
        stop_on_loop = a.loop_window > 0,
        identifier = identifier,
    )


LIVE_TIMINGS_INTERVAL = 0.25   # seconds between timing-only chunks while nothing else streams


class DisconnectWatch:
    """Cancels a job when the client goes away, polling request.is_disconnected() from a
    background task (TabbyAPI-style active poll: passive detection via send() failure or
    listen_for_disconnect never fires on this stack, and polling receive() also makes
    uvicorn resume reading the socket, without which a client disconnect on a POST request
    can go unnoticed for the entire stream). The poll must NOT run inside the token loop:
    every is_disconnected() await suspends the consumer and hands the event loop to the
    generator's always-ready iteration task, which blocks it for one synchronous decode
    step -- polled per token, delivery cost ~2 decode steps/token and the undelivered half
    of the stream sat in the job queue until EOS flushed it as one burst."""
    def __init__(self, request: Request, job: AsyncJob, interval: float = 0.5):
        self.request = request
        self.job = job
        self.interval = interval
        self.disconnected = False
        self.task = asyncio.create_task(self._watch())

    async def _watch(self):
        while True:
            await asyncio.sleep(self.interval)
            if await self.request.is_disconnected():
                self.disconnected = True
                await self.job.cancel()
                print(" -- Client disconnected, job cancelled", flush = True)
                return

    def stop(self):
        self.task.cancel()


async def collect_job(job: AsyncJob, request: Request | None = None) -> tuple[str, dict]:
    """Run a job to completion, returning (text, final_result). Cancels on task cancellation."""
    text = ""
    final = {}
    watch = DisconnectWatch(request, job) if request is not None else None
    try:
        async for r in job:
            text += r.get("text", "")
            if r.get("eos"):
                final = r
    except asyncio.CancelledError:
        await job.cancel()
        raise
    finally:
        if watch:
            watch.stop()
    return text, final


def usage_dict(final: dict, completion_tokens_hint: int = 0) -> dict:
    pt = final.get("prompt_tokens", 0)
    ct = final.get("new_tokens", completion_tokens_hint)
    return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}


def usage_for_choices(finals: list[dict]) -> dict:
    """One prompt (shared by the n choices), and the completion tokens of every choice summed
    (R-026: only the last choice was counted)."""
    pt = max((f.get("prompt_tokens", 0) for f in finals), default = 0)
    ct = sum(f.get("new_tokens", 0) for f in finals)
    return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}


def usage_chunk(cmpl_id: str, obj: str, created: int, usage: dict) -> str:
    """With stream_options.include_usage, OpenAI sends the usage in one extra chunk with
    `choices: []` just before [DONE] (R-027: it rode on the last choice chunk)."""
    return sse({"id": cmpl_id, "object": obj, "created": created, "model": state.model_name,
                "choices": [], "usage": usage})


def log_request(kind: str, final: dict, detail: str = ""):
    if not final:
        return
    try:
        pt = final.get("prompt_tokens", 0)
        cached = final.get("cached_tokens", 0)
        nt = final.get("new_tokens", 0)
        tp, tg = final.get("time_prefill", 0), final.get("time_generate", 0)
        pps = (pt - cached) / tp if tp > 0 else 0.0
        tps = nt / tg if tg > 0 else 0.0
        msg = (f" -- {kind}: {pt} prompt tokens ({cached} cached, {pps:.1f} t/s prefill), "
               f"{nt} generated ({tps:.2f} t/s), stop: {final.get('eos_reason', '?')}")
        if final.get("eos_triggering_token_str"):
            msg += f" {final['eos_triggering_token_str']}"
        if "accepted_draft_tokens" in final:
            da, dr = final["accepted_draft_tokens"], final["rejected_draft_tokens"]
            if da + dr > 0:
                msg += f", draft: {da}/{da + dr} accepted"
        if detail:
            msg += f"; {detail}"
        print(msg, flush = True)
    except Exception:
        pass


def generation_error(e: BaseException, kind: str) -> dict:
    """Log a failed generation once and build the client's error body (llama-server / OpenAI
    shape). A failure contained to this job (reap_failed_job) leaves the server serving; one the
    generator could not contain ends the process (exit_on_fatal_generator_error, unless -kof). A
    streamed request gets this as its last event instead of a stream that just stops."""
    print(f" !! {kind}: generation failed: {type(e).__name__}: {e}", flush = True)
    traceback.print_exception(e)
    return {"error": {"code": 500, "message": f"{type(e).__name__}: {e}", "type": "server_error"}}


async def gather_jobs(coros, jobs: list[AsyncJob], kind: str):
    """asyncio.gather over the n completions of one request. On a failure the sibling jobs are
    cancelled (gather leaves them running) and the error goes back as a 500 JSON body; returns
    (results, None) or (None, JSONResponse)."""
    try:
        return await asyncio.gather(*coros), None
    except Exception as e:
        for job in jobs:
            await job.cancel()
        return None, JSONResponse(generation_error(e, kind), status_code = 500)


def sse(obj: dict) -> str:
    # Payload only: EventSourceResponse adds the "data: " framing
    return json.dumps(obj, ensure_ascii = False)


def check_auth(request: Request):
    key = state.args.api_key
    if not key:
        return
    auth = request.headers.get("authorization", "")
    x_key = request.headers.get("x-api-key", "")
    if auth == f"Bearer {key}" or x_key == key:
        return
    raise HTTPException(401, "Invalid API key")


IMAGE_CACHE_SIZE = 32


def image_embeddings(images: list[bytes]) -> list:
    """MMEmbeddings for the request's images, in order. Embeddings are kept per image (sha256 of
    the bytes, LRU): an MMEmbedding allocates fresh alias token ids on creation and cache pages
    are hashed by token id, so re-encoding the same image every turn would defeat prefix reuse
    for the whole conversation after it. A repeat of an image within one request gets its own
    embedding, since one embedding's ids may appear only once in a prompt."""
    if not images:
        return []
    if state.vision_model is None:
        raise HTTPException(400, "This server was started without -vision; images are not supported")
    from PIL import Image, ImageOps
    embs, seen = [], set()
    for data in images:
        key = hashlib.sha256(data).hexdigest()
        emb = state.image_cache.get(key) if key not in seen else None
        if emb is not None:
            state.image_cache.move_to_end(key)
        else:
            try:
                image = Image.open(io.BytesIO(data))
                image.load()
                # Phone photos store their rotation in EXIF; the encoder sees raw pixel order
                image = ImageOps.exif_transpose(image)
            except Exception as e:
                raise HTTPException(400, f"Could not decode image: {e}")
            t0 = time.time()
            with torch.inference_mode():
                emb = state.vision_model.get_image_embeddings(tokenizer = state.tokenizer, image = image)
            md = emb.metadata
            print(f" -- image {md.get('original_size')} -> {md.get('preprocessed_size')}: "
                  f"{emb.mm_length} tokens in {time.time() - t0:.2f}s", flush = True)
            if key not in seen:
                state.image_cache[key] = emb
                while len(state.image_cache) > IMAGE_CACHE_SIZE:
                    state.image_cache.popitem(last = False)
        seen.add(key)
        embs.append(emb)
    return embs


def image_placeholder() -> str:
    """The text the chat template renders for one image. Qwen-VL templates wrap the pad token in
    vision start/end tokens, which the embedding's own token string already contains, so the
    whole wrapped form is what the alias replaces."""
    cfg, pieces = state.config, state.tokenizer.id_to_piece
    # Not every architecture's Config keeps it (Qwen3.5/3.8 dense reads only the vision start/end
    # ids), but config.json has it for every Qwen-VL style checkpoint
    image_token_id = getattr(cfg, "image_token_id", None)
    if image_token_id is None:
        image_token_id = cfg.read_cfg(int, "image_token_id", None)
    if image_token_id is None:
        raise HTTPException(500, "The checkpoint's config.json has no image_token_id")
    pad = pieces[image_token_id]
    start, end = getattr(cfg, "vision_start_token_id", None), getattr(cfg, "vision_end_token_id", None)
    if start is not None and end is not None:
        return pieces[start] + pad + pieces[end]
    return pad


def chat_prompt_ids(req: ChatCompletionRequest) -> tuple[torch.Tensor, list]:
    """(prompt ids, image embeddings) for a chat request."""
    if not state.has_chat_template:
        raise HTTPException(
            400,
            "This model has no chat template in its tokenizer config. Use /v1/completions "
            "with a client-side instruct template instead."
        )
    messages, images = normalize_messages(req.messages, chat_format())
    if not messages:
        raise HTTPException(400, "messages must not be empty")
    embs = image_embeddings(images)

    kwargs = dict(state.default_template_kwargs)
    if req.chat_template_kwargs:
        kwargs.update(req.chat_template_kwargs)
    # The request's field wins over the -ctk default; the request's own chat_template_kwargs win over
    # it. Muse-Glimmer's template calls it reasoning_strength
    effort_key = state.msg_format.effort_kwarg if state.msg_format is not None else "reasoning_effort"
    if req.reasoning_effort and effort_key not in (req.chat_template_kwargs or {}):
        kwargs[effort_key] = req.reasoning_effort
    tools = tools_active(req)
    if tools:
        kwargs["tools"] = tools

    add_gen = req.add_generation_prompt
    if req.continue_final_message:
        kwargs["continue_final_message"] = continued_field(messages)
        add_gen = False

    try:
        if embs:
            # Render to text, put each embedding's alias where the template placed its image,
            # and tokenize with the aliases expanded to the embeddings' token ranges
            rendered = state.tokenizer.hf_render_chat_template(
                messages,
                add_generation_prompt = add_gen,
                **kwargs,
            )
            rendered = substitute_placeholders(rendered, image_placeholder(), [e.text_alias for e in embs])
            ids = state.tokenizer.encode(rendered, encode_special_tokens = True, embeddings = embs)
        else:
            ids = state.tokenizer.hf_chat_template(
                messages,
                add_generation_prompt = add_gen,
                **kwargs,
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"Chat template rendering failed: {e}")
    return ids, embs


def continued_field(messages: list[dict]) -> bool | str:
    """continue_final_message's value: True (the last message's content), or on a message-structured
    model the template's reasoning field ("thinking" on gpt-oss, "reasoning_content" on Muse-Glimmer)
    when the last assistant message has reasoning and no answer yet, so the model goes on with its
    reasoning instead of starting the answer (transformers >= 5.17 takes a field name)."""
    last = messages[-1] if messages else {}
    fmt = state.msg_format
    if fmt is not None and last.get("role") == "assistant" and last.get(fmt.reasoning_field) \
            and not last.get("content"):
        return fmt.reasoning_field
    return True


def completion_prompt_ids(req: CompletionRequest) -> torch.Tensor:
    prompt = req.prompt
    if isinstance(prompt, list):
        if prompt and all(isinstance(t, int) and not isinstance(t, bool) for t in prompt):
            return torch.tensor([prompt], dtype = torch.long)
        if not prompt:
            raise HTTPException(400, "prompt must not be empty")
        if len(prompt) == 1 and isinstance(prompt[0], str):
            prompt = prompt[0]
        else:
            raise HTTPException(400, "prompt must be a string or a single list of token IDs")
    if not isinstance(prompt, str):
        raise HTTPException(400, "prompt must be a string or a list of token IDs")
    ids = state.tokenizer.encode(
        prompt,
        add_bos = req.add_bos,
        encode_special_tokens = req.parse_special,
    )
    if ids.shape[-1] == 0:
        raise HTTPException(400, "prompt must not be empty")
    # If the client's template already begins with BOS (some SillyTavern instruct templates
    # do), don't double it
    bos = state.tokenizer.bos_token_id
    if req.add_bos and bos is not None and ids.shape[-1] >= 2 \
            and ids[0, 0].item() == bos and ids[0, 1].item() == bos:
        ids = ids[:, 1:]
    return ids


def timings_from_final(final: dict, prompt_len: int = 0) -> dict:
    """llama.cpp-style timings from a job's final result."""
    pt = final.get("prompt_tokens", prompt_len)
    cached = final.get("cached_tokens", 0)
    nt = final.get("new_tokens", 0)
    tp, tg = final.get("time_prefill", 0.0), final.get("time_generate", 0.0)
    timings = {
        "cache_n": cached,
        "prompt_n": pt - cached,
        "prompt_ms": tp * 1000.0,
        "prompt_per_second": (pt - cached) / tp if tp > 0 else 0.0,
        "predicted_n": nt,
        "predicted_ms": tg * 1000.0,
        "predicted_per_second": nt / tg if tg > 0 else 0.0,
    }
    if "accepted_draft_tokens" in final:
        timings["draft_n"] = final["accepted_draft_tokens"] + final.get("rejected_draft_tokens", 0)
        timings["draft_n_accepted"] = final["accepted_draft_tokens"]
    return timings


def prompt_opens_reasoning(ids: torch.Tensor) -> bool:
    """True when the rendered prompt already opened a <think> block (Qwen3.x generation prompt)."""
    tail = state.tokenizer.decode(ids[:, -8:], decode_special_tokens = True)[0]
    return tail.rstrip().endswith(OPEN_TAG)


def chat_format() -> str:
    return state.msg_format.name if state.msg_format is not None else "plain"


def sampled_tokens(job) -> int | None:
    """Tokens the job has sampled so far (all of them, delivered or not), or None if this library's
    Job does not expose the counters."""
    j = getattr(job, "job", job)
    n = getattr(j, "new_tokens", None)
    if not isinstance(n, int):
        return None
    return n + (getattr(j, "rq_new_tokens", 0) or 0)


def forced_pending(job) -> int | None:
    """Forced (constrain_output_now) tokens the job has still to sample, or None if unknown."""
    j = getattr(job, "job", job)
    ids = getattr(j, "forced_ids", None)
    if ids is None:
        return 0 if hasattr(j, "forced_ids") else None
    return int(ids.shape[-1]) - int(getattr(j, "forced_index", 0))


def harmony_prompt_tail(ids: torch.Tensor) -> str:
    """The prompt from its last <|start|> on, decoded with special tokens: where a Harmony
    model's output begins ("<|start|>assistant", or inside a message being continued)."""
    start_id = next((i for i, t in state.control_ids.items() if t == MSG_START), None)
    row = ids[0]
    pos = None
    if start_id is not None:
        hits = (row == start_id).nonzero()
        if hits.numel():
            pos = int(hits[-1])
    if pos is None:
        return ""
    return state.tokenizer.decode(ids[:, pos:], decode_special_tokens = True)[0]


class ChatOutput:
    """
    Turns a chat job's results into OpenAI delta fields ({"reasoning_content": ...,
    "content": ..., "tool_calls": [...]}, empty fields omitted), and tracks the counters for
    live timings. One interface for both output formats:

    - plain models: without reasoning parsing the text passes through unchanged as content. With
      it, <think> blocks go to reasoning (ReasoningSplitter). The content then runs through
      content_parsers in order: each takes content text and returns delta fields, whose "content"
      (if any) feeds the next parser (tool call extraction plugs in here).
    - message-structured models (Harmony/gpt-oss, Muse-Glimmer; harmony.py): the message structure
      decides every field, so one MessageParser does all of it and always runs: reasoning_format
      "none" only puts the reasoning (with its markup) in the content, tool calls are still returned.

    reasoning_active says whether reasoning is parsed out (and so whether a thinking budget and
    /v1/chat/completions/control apply); end_reasoning() ends it by injecting the format's
    closing tokens.
    """
    def __init__(self, req: ChatCompletionRequest, ids: torch.Tensor, job: AsyncJob):
        self.job = job
        self.prompt_len = ids.shape[-1]
        fmt = req.reasoning_format or state.reasoning_default or "none"
        self.reasoning_ended = False
        self.end_deferred = False
        self.reasoning_tokens = 0
        self.emitted = {"reasoning_content": 0, "content": 0}
        self.new_tokens = 0
        self.t_start = time.time()
        self.t_first = None
        self.eos_token = None
        tools = tools_active(req)
        self.splitter = None
        self.tool_parser = None
        self.harmony = None
        self.inject_window = None       # (first, end) sample positions of the injected reasoning end
        # Content post-processors (plain models), each with feed(text) -> dict and flush() -> dict
        self.content_parsers: list = []
        if state.msg_format is not None:
            self.harmony = MessageParser(state.control_ids, tools, req.parallel_tool_calls,
                                         stream = bool(req.stream), raw = fmt == "none", fmt = state.msg_format)
            self.harmony.prime(harmony_prompt_tail(ids))
            self.reasoning_active = fmt != "none"
        else:
            self.splitter = ReasoningSplitter(prompt_opens_reasoning(ids)) if fmt != "none" else None
            self.reasoning_active = self.splitter is not None
            # Streamed calls go out as they are written (id and name, then argument pieces)
            self.tool_parser = ToolCallParser(tools, req.parallel_tool_calls, stream = bool(req.stream)) if tools else None
            if self.tool_parser:
                self.content_parsers.append(self.tool_parser)
        budget = req.thinking_budget_tokens
        self.budget = budget if self.reasoning_active and budget is not None and budget >= 0 else None

    @property
    def made_tool_calls(self) -> bool:
        if self.harmony is not None:
            return self.harmony.made_calls
        return self.tool_parser is not None and self.tool_parser.made_calls

    @property
    def in_reasoning(self) -> bool:
        if self.harmony is not None:
            return self.harmony.in_reasoning
        return self.splitter is not None and self.splitter.in_reasoning

    def _count(self, delta: dict) -> dict:
        for k in self.emitted:
            self.emitted[k] += len(delta.get(k, ""))
        return delta

    def _delta(self, reasoning: str, content: str, final: bool) -> dict:
        delta = {"reasoning_content": reasoning} if reasoning else {}
        for parser in self.content_parsers:
            out = parser.feed(content) if content else {}
            if final:
                out = merge_delta(out, parser.flush())
            content = out.pop("content", "")
            delta.update({k: v for k, v in out.items() if v})
        if content:
            delta["content"] = content
        return self._count(delta)

    def describe(self) -> str:
        """How the output ended, for the request log: where the reasoning stopped, how much
        answer and how many tool calls came after it."""
        parts = []
        if self.reasoning_active:
            how = ("cut by budget/control" if self.reasoning_ended
                   else "never closed" if self.in_reasoning else "closed")
            parts.append(f"reasoning {self.reasoning_tokens} tokens ({how})")
        parts.append(f"content {self.emitted['content']} chars")
        if self.made_tool_calls:
            calls = self.harmony.calls if self.harmony is not None else self.tool_parser.calls
            parts.append(f"{calls} tool call(s)")
        if self.harmony is not None and self.harmony.builtin_calls:
            parts.append(f"built-in tool call(s) to {', '.join(self.harmony.builtin_calls)} returned as reasoning")
        return ", ".join(parts)

    def feed(self, r: dict) -> dict:
        text = r.get("text", "")
        ids = r.get("token_ids")
        n = ids.shape[-1] if ids is not None else 0
        if n:
            self.new_tokens += n
            if self.t_first is None:
                self.t_first = time.time()
        if r.get("eos"):
            self.eos_token = r.get("eos_triggering_token_str")
        if self.harmony is not None:
            id_list = ids.flatten().tolist() if n else None
            pieces = None
            if id_list:
                table = state.tokenizer.get_id_to_piece_list(True)
                pieces = [table[i] for i in id_list]
            injected, split = None, 0
            if self.inject_window is not None and id_list:
                first, end = self.inject_window
                pos0 = self.new_tokens - n          # sample position of this chunk's first token
                injected = [first <= pos0 + k < end for k in range(n)]
                if 0 < end - pos0 < n and pieces is not None and "".join(pieces) == text:
                    split = end - pos0              # the injection ends inside this chunk
            was_reasoning = self.harmony.in_reasoning
            if split:
                delta = self.harmony.feed("".join(pieces[:split]), id_list[:split], pieces[:split], injected[:split])
                self.inject_window = None
                self.harmony.injection_done()
                merge_delta(delta, self.harmony.feed("".join(pieces[split:]), id_list[split:], pieces[split:],
                                                     injected[split:]))
            else:
                delta = self.harmony.feed(text, id_list, pieces, injected)
            if self.inject_window is not None and self.new_tokens >= self.inject_window[1]:
                self.inject_window = None
                self.harmony.injection_done()
            if was_reasoning or self.harmony.in_reasoning:
                self.reasoning_tokens += n
            if self.reasoning_active:
                if self.budget is not None and self.reasoning_tokens >= self.budget:
                    self.end_reasoning()
                if self.end_deferred:
                    if self.harmony.can_inject():
                        self._inject_harmony_end()
                    elif not self.harmony.may_reason:
                        self.end_deferred = False       # no analysis came: nothing to end
            return self._count(delta)
        if self.splitter is None:
            return self._delta("", text, False)
        was_reasoning = self.splitter.in_reasoning
        reasoning, content = self.splitter.feed(text)
        if was_reasoning or self.splitter.in_reasoning:
            self.reasoning_tokens += n
        if self.budget is not None and self.reasoning_tokens >= self.budget:
            self.end_reasoning()
        return self._delta(reasoning, content, False)

    def _inject_harmony_end(self):
        """Inject the format's end of reasoning, and note where its tokens will be: right after every
        token sampled so far (the server receives them a few tokens late), so the parser can tell
        them from the model's own."""
        before = sampled_tokens(self.job)
        queued = forced_pending(self.job)
        self.job.constrain_output_now(state.msg_format.budget_end)
        after = forced_pending(self.job)
        tracked = before is not None and queued is not None and after is not None and after > queued
        if tracked:
            self.inject_window = (before + queued, before + after)
        self.harmony.mark_injected(tracked = tracked)
        self.reasoning_ended = True
        self.end_deferred = False

    def end_reasoning(self) -> bool:
        """Close the reasoning now (budget reached or client request); False if not reasoning.
        Harmony: only inside an analysis body; in a header that may still open one, the request
        waits for its body (the injection must not land in a tool call's header)."""
        if not self.reasoning_active or self.reasoning_ended or self.end_deferred:
            return False
        if self.harmony is not None:
            if self.harmony.can_inject():
                self._inject_harmony_end()
                return True
            if self.harmony.may_reason:
                self.end_deferred = True
                return True
            return False
        if not self.splitter.in_reasoning:
            return False
        self.reasoning_ended = True
        self.job.constrain_output_now(REASONING_BUDGET_END)
        return True

    def flush(self) -> dict:
        if self.harmony is not None:
            return self._count(self.harmony.flush(self.eos_token))
        reasoning, content = self.splitter.flush() if self.splitter else ("", "")
        return self._delta(reasoning, content, True)

    def live_timings(self) -> dict:
        now = time.time()
        first = self.t_first or now
        gen_s = now - first
        return {
            "prompt_n": self.prompt_len,
            "prompt_ms": (first - self.t_start) * 1000.0,
            "predicted_n": self.new_tokens,
            "predicted_ms": gen_s * 1000.0,
            "predicted_per_second": self.new_tokens / gen_s if gen_s > 0 else 0.0,
        }


def merge_delta(acc: dict, delta: dict) -> dict:
    """Accumulate delta fields into acc: text fields concatenate, list fields extend (merging
    consecutive streaming tool_calls argument chunks for the same index)."""
    for k, v in delta.items():
        if isinstance(v, str):
            acc[k] = acc.get(k, "") + v
        elif isinstance(v, list):
            if k == "tool_calls" and acc.get(k):
                dst = list(acc[k])
                for entry in v:
                    if ("id" not in entry and dst and dst[-1].get("index") == entry.get("index")
                            and "function" in dst[-1] and "function" in entry
                            and "arguments" in dst[-1]["function"] and "arguments" in entry["function"]):
                        dst[-1] = {
                            **dst[-1],
                            "function": {
                                **dst[-1]["function"],
                                "arguments": dst[-1]["function"]["arguments"] + entry["function"]["arguments"],
                            },
                        }
                    else:
                        dst.append(entry)
                acc[k] = dst
            else:
                acc[k] = acc.get(k, []) + v
        else:
            acc[k] = v
    return acc


async def _iter_job_batches(job):
    """Yield lists of result dicts from job, coalescing consecutive results already queued on an
    AsyncJob (e.g. multiple tokens accepted in one speculative step) while preserving exact
    AsyncJob.__aiter__ cancellation, error, and EOS semantics."""
    queue = getattr(job, "queue", None)
    if not isinstance(queue, asyncio.Queue):
        async for r in job:
            yield [r]
        return
    while not getattr(job, "cancelled", False):
        first = await queue.get()
        if isinstance(first, Exception):
            raise first
        if not isinstance(first, dict):   # _CANCELLED_SENTINEL
            break
        batch = [first]
        pending_err = None
        cancelled = False
        if not first.get("eos"):
            while not getattr(job, "cancelled", False):
                try:
                    nxt = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if isinstance(nxt, Exception):
                    pending_err = nxt
                    break
                if not isinstance(nxt, dict):   # _CANCELLED_SENTINEL
                    cancelled = True
                    break
                batch.append(nxt)
                if nxt.get("eos"):
                    break
        yield batch
        if batch[-1].get("eos") or cancelled:
            break
        if pending_err is not None:
            raise pending_err


async def collect_chat(out: ChatOutput, request: Request) -> tuple[dict, dict]:
    """Non-streaming counterpart of the chat stream: (accumulated delta fields, final_result)."""
    acc = {}
    final = {}
    watch = DisconnectWatch(request, out.job)
    try:
        async for r in out.job:
            merge_delta(acc, out.feed(r))
            if r.get("eos"):
                final = r
    except asyncio.CancelledError:
        await out.job.cancel()
        raise
    finally:
        watch.stop()
    merge_delta(acc, out.flush())
    return acc, final


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

WEBUI_DIR = Path(__file__).resolve().parents[1] / "exl3_webui"


def _child_dies_with_parent():
    """preexec_fn for the WebUI child: on Linux the kernel sends it SIGTERM when this process
    dies, however it dies (abort on a GPU fault, os._exit, kill -9)."""
    try:
        import ctypes, signal
        ctypes.CDLL("libc.so.6", use_errno = True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception:
        pass   # the child's --parent-pid watcher still ends it


def start_webui(args):
    """Start the llama.cpp WebUI auxiliary (rocm_tools/exl3_webui/server.mjs) as a child that
    lives and dies with this server, like llama-server's built-in UI. Returns the Popen, or None
    when -no_webui is set or it cannot start (the server runs on either way)."""
    import shutil, subprocess
    if args.no_webui:
        return None
    node = shutil.which("node")
    if node is None:
        print(" !! WebUI not started: node not found in PATH (-no_webui silences this)", flush = True)
        return None
    if not (WEBUI_DIR / ".cache" / "ui" / "dist" / "index.html").exists():
        print(f" !! WebUI not started: run {WEBUI_DIR / 'prepare.sh'} first (-no_webui silences this)", flush = True)
        return None
    host = "127.0.0.1" if args.host in ("", "0.0.0.0", "::") else args.host
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    cmd = [node, str(WEBUI_DIR / "server.mjs"), "--backend", f"http://{host}:{args.port}",
           "--port", str(args.webui_port), "--parent-pid", str(os.getpid())]
    if args.webui_mcp_proxy:
        cmd.append("--mcp-proxy")
    if args.webui_tools:
        cmd += ["--tools", args.webui_tools]
    if args.webui_tools_root:
        cmd += ["--tools-root", args.webui_tools_root]
    # Relative --tools-root paths are given from the directory the server was started in
    env = dict(os.environ, EXL3_WEBUI_CALLER_CWD = os.getcwd())
    try:
        return subprocess.Popen(cmd, cwd = WEBUI_DIR, env = env,
                                preexec_fn = _child_dies_with_parent if sys.platform == "linux" else None)
    except OSError as e:
        print(f" !! WebUI not started: {e}", flush = True)
        return None


async def watch_webui_start(proc, port: int):
    """Report a WebUI that exited right away (port in use, bad -webui_* option)."""
    await asyncio.sleep(1.5)
    code = proc.poll()
    if code is not None:
        print(f" !! WebUI exited (code {code}); is port {port} in use? The API server keeps running.", flush = True)


def stop_webui(proc):
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout = 3)
    except Exception:
        proc.kill()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # AsyncGenerator must be created inside a running event loop
    a = state.args
    state.generator = AsyncGenerator(
        model = state.model,
        cache = state.cache,
        tokenizer = state.tokenizer,
        max_batch_size = a.autosplit_max_batch_size,
        draft_model = state.draft_model,
        draft_cache = state.draft_cache,
        num_draft_tokens = a.num_draft_tokens,
        ngram_match_min = a.ngram_match_min,
        ngram_corpus = getattr(a, "ngram_corpus", None),   # v1.5.3 model_init -ngram_corpus
        hybrid_draft_tokens = getattr(a, "hybrid_draft_tokens", 0),
        sparse_draft_head = getattr(a, "sparse_draft_head", 0),
        dynamic_draft_tokens = a.dynamic_draft,
        draft_confidence = a.draft_confidence,
        max_chunk_size = a.prefill_chunk_size,
        cpu_cache_size = int(a.cpu_cache_size * 1024 ** 3),
        recurrent_cache_size = int(a.recurrent_cache_size * 1024 ** 3),
    )
    if torch.version.hip:
        graphs = os.environ.get("EXL3_GRAPHS") == "1"
        print(f" -- HIP graphs {'ON (EXL3_GRAPHS=1)' if graphs else 'off (EXL3_GRAPHS=1 turns them on)'}", flush = True)
    print(f" -- Server ready: http://{a.host}:{a.port} (model: {state.model_name}, "
          f"context: {state.context_length} tokens)", flush = True)
    webui = start_webui(a)
    if webui is not None:
        asyncio.create_task(watch_webui_start(webui, a.webui_port))
    if not a.keep_on_fatal:
        asyncio.create_task(exit_on_fatal_generator_error())
    try:
        yield
    finally:
        stop_webui(webui)
        await state.generator.close()

app = FastAPI(title = "exl3_server", lifespan = lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"],
    allow_methods = ["*"],
    allow_headers = ["*"],
)


async def exit_on_fatal_generator_error(poll: float = 1.0, grace: float = 2.0):
    """The generator loop latched an error that was not contained to one job (decode, drafting, a
    device error): every later request would fail, and the GPU state may be invalid. End the process
    with an error code so a supervisor restarts it clean (maintainer's decision, 2026-12-01 review);
    -kof keeps the old behaviour (503 on /health until restarted by hand). The grace period lets the
    failed requests receive their error first."""
    while True:
        await asyncio.sleep(poll)
        error = getattr(state.generator, "error", None) if state.generator is not None else None
        if error is not None:
            print(f" !! Generator failed and cannot serve: {type(error).__name__}: {error}", flush = True)
            print(" !! Exiting with code 3 (-kof keeps the server up, answering 503)", flush = True)
            await asyncio.sleep(grace)
            os._exit(3)          # no teardown: the device may be unusable (RDNA_NOTES)


@app.get("/health")
async def health():
    # The shared generator loop latches its first unhandled exception and ends: every later
    # request then fails, so report it (llama-server answers 503 while it cannot serve)
    error = getattr(state.generator, "error", None) if state.generator is not None else None
    if error is not None:
        return JSONResponse({"status": "error", "error": f"{type(error).__name__}: {error}"},
                            status_code = 503)
    return {"status": "ok"}


def rocm_patch_status() -> dict | None:
    """exllamav3.rocm_py.status() (active, strict, applied lines, failed patches), or None off ROCm
    or with a library that predates it. A failed correctness patch stops the import, so a running
    server only ever lists non-fatal failures here"""
    try:
        from exllamav3 import rocm_py
        if not rocm_py.is_rocm() or not hasattr(rocm_py, "status"):
            return None
        return rocm_py.status()
    except ImportError:
        return None
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


@app.get("/props")
async def props():
    hf_tok = getattr(state.tokenizer, "hf_tokenizer", None)
    return {
        "model": state.model_name,
        "model_path": state.args.model_dir,
        "n_ctx": state.context_length,
        "has_chat_template": state.has_chat_template,
        "chat_template": getattr(hf_tok, "chat_template", None) or "",
        "total_slots": state.args.autosplit_max_batch_size,
        "default_generation_settings": {"n_ctx": state.context_length},
        "stop_token_ids": state.stop_token_ids,
        "default_template_kwargs": state.default_template_kwargs,
        # llama.cpp field the WebUI gates attachments on (images need -vision)
        "modalities": {"vision": state.vision_model is not None, "audio": False, "video": False},
        # llama.cpp-style template capabilities, read from the template text
        "chat_template_caps": template_caps(str(getattr(hf_tok, "chat_template", None) or ""),
                                            harmony = state.msg_format is harmony.HARMONY),
        # Output format: "harmony" (gpt-oss), "glimmer" (Muse-Glimmer) or "plain" (harmony.py)
        "chat_format": chat_format(),
        "reasoning_format_default": state.reasoning_default,
        # n-gram table mode (PLE models): "disk" (default), "ram" (-ngr), "ram_locked" (-ngl)
        "ngram_table": ("ram_locked" if state.ngram_lock else
                        "ram" if getattr(state.args, "ngram_ram", False) else "disk"),
        "ngram_locked_bytes": state.ngram_lock["bytes_locked"] if state.ngram_lock else 0,
        # ROCm patch state: applied patches and the ones that failed without stopping the import
        "rocm_patches": rocm_patch_status(),
    }


@app.get("/v1/models")
async def models(request: Request):
    check_auth(request)
    return {
        "object": "list",
        "data": [{
            "id": state.model_name,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "exl3_server",
        }],
    }


@app.post("/tokenize")
async def tokenize(request: Request, body: TokenizeRequest):
    check_auth(request)
    ids = state.tokenizer.encode(
        body.content, add_bos = body.add_bos, encode_special_tokens = body.parse_special
    )
    return {"tokens": ids[0].tolist()}


@app.post("/detokenize")
async def detokenize(request: Request, body: DetokenizeRequest):
    check_auth(request)
    ids = torch.tensor([body.tokens], dtype = torch.long)
    text = state.tokenizer.decode(ids, decode_special_tokens = True)[0]
    return {"content": text}


# ---------------------------------------------------------------------------
# Chat completions
# ---------------------------------------------------------------------------

@app.post("/v1/chat/completions")
async def chat_completions(request: Request, body: ChatCompletionRequest):
    check_auth(request)
    fmt = state.msg_format
    if fmt is not None and body.stop:
        stops = [body.stop] if isinstance(body.stop, str) else list(body.stop)
        # The turn-end tokens (<|return|>, <|call|>, <|eot|>) end the response anyway; some clients send them
        stops = [x for x in stops if x not in fmt.turn_end]
        bad = [x for x in stops if harmony.control_strings_in(x, fmt)]
        if bad:
            raise HTTPException(400, f"stop {bad!r}: {fmt.name.capitalize()} control tokens end messages, not the response")
        body.stop = stops or None
    check_request_counts(body.n, ("max_tokens", body.max_tokens),
                         ("max_completion_tokens", body.max_completion_tokens))
    ids, embs = chat_prompt_ids(body)
    prompt_len = ids.shape[-1]
    requested = body.max_completion_tokens if body.max_completion_tokens is not None else body.max_tokens
    max_new = token_budget(prompt_len, requested)
    cmpl_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    if body.stream:
        if body.n != 1:
            raise HTTPException(400, "n > 1 is not supported with streaming")
        job = make_job(body, ids, max_new, body.stop, embeddings = embs, special = state.msg_format is not None)
        include_usage = bool((body.stream_options or {}).get("include_usage"))

        try:
            out = ChatOutput(body, ids, job)
        except BaseException:
            await job.cancel()   # enqueued already: never leave it without a consumer (R-023)
            raise

        async def stream():
            def chunk(delta: dict, fin: str | None = None, usage: dict | None = None,
                      timings: dict | None = None):
                d = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": state.model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": fin}],
                }
                if usage is not None:
                    d["usage"] = usage
                if timings is not None:
                    d["timings"] = timings
                return sse(d)

            final = {}
            done = False
            failed = False
            watch = DisconnectWatch(request, job)
            if out.reasoning_active:
                state.running_chats[cmpl_id] = out
            try:
                yield chunk({"role": "assistant", "content": ""})
                last_sent = time.time()
                async for batch in _iter_job_batches(job):
                    delta = {}
                    for r in batch:
                        merge_delta(delta, out.feed(r))
                        if r.get("eos"):
                            final = r
                            done = True
                            merge_delta(delta, out.flush())
                    # While output is held back (a typed tool argument, text that may open a
                    # call) the live timings still go out a few times a second, so the client's
                    # token counter keeps moving
                    if delta or (body.timings_per_token and time.time() - last_sent >= LIVE_TIMINGS_INTERVAL):
                        yield chunk(delta, timings = out.live_timings() if body.timings_per_token else None)
                        last_sent = time.time()
                if watch.disconnected:
                    done = True
                    return
                yield chunk({}, fin = finish_reason(final.get("eos_reason"), out.made_tool_calls),
                            timings = timings_from_final(final, prompt_len) if body.timings_per_token else None)
                if include_usage:
                    yield usage_chunk(cmpl_id, "chat.completion.chunk", created, usage_dict(final))
                yield "[DONE]"
                log_request("chat (stream)", final, out.describe())
            except Exception as e:
                failed = True
                yield sse(generation_error(e, "chat (stream)"))
            finally:
                state.running_chats.pop(cmpl_id, None)
                watch.stop()
                if not done:
                    await job.cancel()
                    if not failed:
                        print(" -- Client disconnected, job cancelled", flush = True)

        # EventSourceResponse (not StreamingResponse): under ASGI spec >= 2.4 starlette only
        # notices a disconnect when a write fails, abandoning the generator un-closed and
        # leaking the job until GC; sse_starlette listens for the disconnect and closes the
        # iterator deterministically, so the finally-cancel above always runs
        return CancellingStreamResponse(stream())

    # Non-streaming, n completions
    jobs = []
    try:
        outs = []
        for i in range(body.n):
            jobs.append(make_job(body, ids, max_new, body.stop, identifier = i, embeddings = embs,
                                 special = state.msg_format is not None))
            outs.append(ChatOutput(body, ids, jobs[-1]))
    except BaseException:
        for job in jobs:     # enqueued already: never leave them without a consumer (R-023)
            await job.cancel()
        raise
    results, err = await gather_jobs((collect_chat(o, request) for o in outs), [o.job for o in outs], "chat")
    if err is not None:
        return err
    choices = []
    final = {}
    finals = []
    for i, (acc, fin) in enumerate(results):
        final = fin or final
        finals.append(fin or {})
        message = {"role": "assistant", **acc, "content": acc.get("content", "")}
        if outs[i].reasoning_active:
            message["reasoning_content"] = acc.get("reasoning_content", "")
        if acc.get("tool_calls"):
            # Message form: no stream index, and null content when the answer is only calls
            message["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in acc["tool_calls"]]
            message["content"] = message["content"] or None
        choices.append({
            "index": i,
            "message": message,
            "finish_reason": finish_reason(fin.get("eos_reason"), outs[i].made_tool_calls),
        })
        log_request("chat", fin, outs[i].describe())
    response = {
        "id": cmpl_id,
        "object": "chat.completion",
        "created": created,
        "model": state.model_name,
        "choices": choices,
        "usage": usage_for_choices(finals),
    }
    if body.timings_per_token:
        response["timings"] = timings_from_final(final, prompt_len)
    return JSONResponse(response)


@app.post("/v1/chat/completions/control")
async def chat_control(request: Request, body: ControlRequest):
    """llama.cpp's realtime control: "reasoning_end" closes the running completion's reasoning
    block so the model moves on to the answer (the WebUI's stop-thinking button)."""
    check_auth(request)
    if body.action != "reasoning_end":
        return {"success": False, "message": f"Unsupported action: {body.action!r}"}
    out = state.running_chats.get(body.id)
    if out is None:
        return {"success": False, "message": "No running completion with reasoning parsing has this id"}
    if not out.end_reasoning():
        return {"success": False, "message": "The completion is not reasoning"}
    return {"success": True}


# ---------------------------------------------------------------------------
# Raw completions (client-side template, e.g. SillyTavern Text Completion)
# ---------------------------------------------------------------------------

@app.post("/v1/completions")
async def completions(request: Request, body: CompletionRequest):
    check_auth(request)
    check_request_counts(body.n, ("max_tokens", body.max_tokens))
    ids = completion_prompt_ids(body)
    prompt_len = ids.shape[-1]
    max_new = token_budget(prompt_len, body.max_tokens)
    cmpl_id = f"cmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    if body.stream:
        if body.n != 1:
            raise HTTPException(400, "n > 1 is not supported with streaming")
        job = make_job(body, ids, max_new, body.stop)
        include_usage = bool((body.stream_options or {}).get("include_usage"))

        async def stream():
            def chunk(text: str, fin: str | None = None, usage: dict | None = None):
                d = {
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": state.model_name,
                    "choices": [{"index": 0, "text": text, "finish_reason": fin}],
                }
                if usage is not None:
                    d["usage"] = usage
                return sse(d)

            final = {}
            done = False
            failed = False
            watch = DisconnectWatch(request, job)
            try:
                async for batch in _iter_job_batches(job):
                    parts = []
                    for r in batch:
                        t = r.get("text", "")
                        if t:
                            parts.append(t)
                        if r.get("eos"):
                            final = r
                            done = True
                    if parts:
                        yield chunk("".join(parts))
                if watch.disconnected:
                    done = True
                    return
                yield chunk("", fin = finish_reason(final.get("eos_reason")))
                if include_usage:
                    yield usage_chunk(cmpl_id, "text_completion", created, usage_dict(final))
                yield "[DONE]"
                log_request("completion (stream)", final)
            except Exception as e:
                failed = True
                yield sse(generation_error(e, "completion (stream)"))
            finally:
                watch.stop()
                if not done:
                    await job.cancel()
                    if not failed:
                        print(" -- Client disconnected, job cancelled", flush = True)

        # EventSourceResponse (not StreamingResponse): under ASGI spec >= 2.4 starlette only
        # notices a disconnect when a write fails, abandoning the generator un-closed and
        # leaking the job until GC; sse_starlette listens for the disconnect and closes the
        # iterator deterministically, so the finally-cancel above always runs
        return CancellingStreamResponse(stream())

    jobs = [make_job(body, ids, max_new, body.stop, identifier = i) for i in range(body.n)]
    results, err = await gather_jobs((collect_job(j, request) for j in jobs), jobs, "completion")
    if err is not None:
        return err
    choices = []
    final = {}
    finals = []
    for i, (text, fin) in enumerate(results):
        final = fin or final
        finals.append(fin or {})
        choices.append({
            "index": i,
            "text": text,
            "finish_reason": finish_reason(fin.get("eos_reason")),
        })
        log_request("completion", fin)
    return JSONResponse({
        "id": cmpl_id,
        "object": "text_completion",
        "created": created,
        "model": state.model_name,
        "choices": choices,
        "usage": usage_for_choices(finals),
    })


# ---------------------------------------------------------------------------
# llama.cpp-native endpoints (SillyTavern "llama.cpp" preset and similar tools)
# ---------------------------------------------------------------------------

def native_logit_bias(lb: list | dict | None) -> dict[str, float] | None:
    """Normalize llama.cpp logit_bias ([[token, bias|false], ...] or {token: bias})
    to the OpenAI dict form make_sampler expects."""
    if not lb:
        return None
    out: dict[str, float] = {}
    pairs = lb.items() if isinstance(lb, dict) else lb
    for pair in pairs:
        if isinstance(lb, dict):
            k, v = pair
        else:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise HTTPException(400, "logit_bias entries must be [token, bias] pairs")
            k, v = pair
        if not (isinstance(k, int) or (isinstance(k, str) and k.lstrip("-").isdigit())):
            raise HTTPException(400, "logit_bias tokens must be token IDs")
        out[str(k)] = -1e30 if v is False else float(v)
    return out


@app.post("/apply-template")
async def apply_template(request: Request, body: ApplyTemplateRequest):
    check_auth(request)
    if not state.has_chat_template:
        raise HTTPException(400, "Model has no chat template")
    messages, _ = normalize_messages(body.messages, chat_format())
    kwargs = dict(state.default_template_kwargs)
    if body.chat_template_kwargs:
        kwargs.update(body.chat_template_kwargs)
    try:
        rendered = state.tokenizer.hf_render_chat_template(
            messages, add_generation_prompt = body.add_generation_prompt, **kwargs
        )
    except Exception as e:
        raise HTTPException(400, f"Chat template rendering failed: {e}")
    return {"prompt": rendered}


@app.post("/completion")
@app.post("/completions")
async def native_completion(request: Request, body: NativeCompletionRequest):
    check_auth(request)

    # Map native param names onto the shared sampler builder
    sf = SamplingFields(
        temperature = body.temperature,
        top_p = body.top_p,
        top_k = body.top_k,
        min_p = body.min_p,
        frequency_penalty = body.frequency_penalty,
        presence_penalty = body.presence_penalty,
        repetition_penalty = body.repeat_penalty,
        penalty_range = body.repeat_last_n if body.repeat_last_n else None,
        logit_bias = native_logit_bias(body.logit_bias),
        seed = body.seed if (body.seed is not None and body.seed >= 0) else None,
        xtc_probability = body.xtc_probability,
        xtc_threshold = body.xtc_threshold,
        dry_multiplier = body.dry_multiplier,
        dry_base = body.dry_base,
        dry_allowed_length = body.dry_allowed_length,
        dry_penalty_last_n = body.dry_penalty_last_n,
        dry_sequence_breakers = body.dry_sequence_breakers,
    )
    ids = completion_prompt_ids(CompletionRequest(
        prompt = body.prompt, add_bos = body.add_bos, parse_special = body.parse_special
    ))
    prompt_len = ids.shape[-1]
    requested = body.n_predict if body.n_predict > 0 else None
    max_new = token_budget(prompt_len, requested)
    job = make_job(sf, ids, max_new, body.stop, ignore_eos = body.ignore_eos)

    def native_stop_type(final: dict) -> tuple[str, str]:
        reason = final.get("eos_reason")
        if reason == "stop_string":
            return "word", final.get("eos_triggering_string", "")
        if reason == "max_new_tokens":
            return "limit", ""
        return "eos", ""

    def final_payload(text: str, tokens: list[int], final: dict) -> dict:
        stop_type, stopping_word = native_stop_type(final)
        pt = final.get("prompt_tokens", prompt_len)
        cached = final.get("cached_tokens", 0)
        nt = final.get("new_tokens", 0)
        timings = timings_from_final(final, prompt_len)
        return {
            "index": 0,
            "content": text,
            "tokens": tokens if body.return_tokens else [],
            "stop": True,
            "model": state.model_name,
            "tokens_predicted": nt,
            "tokens_evaluated": pt,
            "tokens_cached": cached,
            "truncated": False,
            "stop_type": stop_type,
            "stopping_word": stopping_word,
            "generation_settings": {
                "n_ctx": state.context_length,
                "n_predict": max_new,
                "model": state.model_name,
            },
            "timings": timings,
        }

    if body.stream:
        async def stream():
            # Native streaming: chunks carry {content, stop: false}; the last event
            # carries stop: true with full stats. No "data: [DONE]" terminator.
            text_all = ""
            tokens_all: list[int] = []
            final = {}
            done = False
            failed = False
            watch = DisconnectWatch(request, job)
            try:
                async for batch in _iter_job_batches(job):
                    parts = []
                    for r in batch:
                        t = r.get("text", "")
                        tids = r.get("token_ids")
                        if tids is not None:
                            tokens_all += tids.flatten().tolist()
                        if t:
                            parts.append(t)
                        if r.get("eos"):
                            final = r
                            done = True
                    if parts:
                        text = "".join(parts)
                        text_all += text
                        yield sse({"index": 0, "content": text, "tokens": [], "stop": False})
                if watch.disconnected:
                    done = True
                    return
                yield sse(final_payload("", tokens_all, final))
                log_request("native completion (stream)", final)
            except Exception as e:
                failed = True
                yield sse(generation_error(e, "native completion (stream)"))
            finally:
                watch.stop()
                if not done:
                    await job.cancel()
                    if not failed:
                        print(" -- Client disconnected, job cancelled", flush = True)

        # EventSourceResponse (not StreamingResponse): under ASGI spec >= 2.4 starlette only
        # notices a disconnect when a write fails, abandoning the generator un-closed and
        # leaking the job until GC; sse_starlette listens for the disconnect and closes the
        # iterator deterministically, so the finally-cancel above always runs
        return CancellingStreamResponse(stream())

    text = ""
    tokens_all: list[int] = []
    final = {}
    watch = DisconnectWatch(request, job)
    try:
        async for r in job:
            text += r.get("text", "")
            tids = r.get("token_ids")
            if tids is not None:
                tokens_all += tids.flatten().tolist()
            if r.get("eos"):
                final = r
    except asyncio.CancelledError:
        await job.cancel()
        raise
    except Exception as e:
        await job.cancel()
        return JSONResponse(generation_error(e, "native completion"), status_code = 500)
    finally:
        watch.stop()
    log_request("native completion", final)
    return JSONResponse(final_payload(text, tokens_all, final))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@torch.inference_mode()
def warmup(args):
    """Run two short jobs before serving, so one-time work (Triton JIT, HIP graph capture, autotune)
    does not land on real requests. Measured before this existed (DS4, 2026-09-27): request 1 decoded
    at 10.9 t/s and request 2 at 6.8 t/s, against 17.8 t/s steady. The second job reuses the first
    one's prefix so the prefix-cached prefill path is exercised too."""
    t0 = time.time()
    gen = Generator(
        model = state.model, cache = state.cache, tokenizer = state.tokenizer,
        draft_model = state.draft_model, draft_cache = state.draft_cache,
        num_draft_tokens = args.num_draft_tokens, max_chunk_size = args.prefill_chunk_size,
    )
    vocab = state.tokenizer.actual_vocab_size
    ids = torch.randint(int(vocab * 0.05), int(vocab * 0.95), (1, PAGE_SIZE * 2 + 37),
                        generator = torch.Generator().manual_seed(0))
    for prompt in (ids, torch.cat([ids, ids[:, :19]], dim = -1)):
        gen.enqueue(Job(input_ids = prompt, max_new_tokens = 32))
        while gen.num_remaining_jobs():
            gen.iterate()
    if state.vision_model is not None:
        # One small image through the encoder and a job carrying it (multimodal prefill path)
        from PIL import Image
        emb = state.vision_model.get_image_embeddings(
            tokenizer = state.tokenizer, image = Image.new("RGB", (320, 240), (128, 64, 32)))
        prompt = state.tokenizer.encode(emb.text_alias, encode_special_tokens = True, embeddings = [emb])
        gen.enqueue(Job(input_ids = torch.cat([ids[:, :37], prompt], dim = -1), max_new_tokens = 8,
                        embeddings = [emb]))
        while gen.num_remaining_jobs():
            gen.iterate()
    del gen
    print(f" -- Warmup done in {time.time() - t0:.1f}s", flush = True)


# Driver-free VRAM a loaded server should keep (R-019). Kernels and libraries load their device code
# into VRAM on first launch and the HIP runtime allocates outside torch's pool, so what torch has
# cached does not count. With PyTorch's expandable segments on (ROCm opt-in), a server this check
# reads at 135 MiB free after warmup (14-30 MiB in rocm-smi once serving) answered every request with
# garbage and no error; 70 MiB and up in rocm-smi was correct, and so was 50 MiB with them off. The
# floor is a margin above those readings, not a measured threshold, and free VRAM can drop further
# once requests run. EXL3_SERVER_MIN_FREE_VRAM_MB overrides it, 0 disables it.
MIN_FREE_VRAM_MB = 256


def vram_headroom_verdict(free_mb: dict[int, int], expandable: bool, hip: bool,
                          floor: int = MIN_FREE_VRAM_MB, when: str = "after warmup") -> tuple[str, str]:
    """("ok" | "warn" | "fatal", message) for the driver-free VRAM per device. Below the floor it is
    fatal only with expandable segments on ROCm, where the failure is silent; with them off a server
    at about 50 MiB was still correct, so it only warns."""
    low = {d: f for d, f in sorted(free_mb.items()) if f < floor}
    if floor <= 0 or not low:
        return "ok", f"VRAM free {when}: " + ", ".join(f"cuda:{d} {f} MiB" for d, f in sorted(free_mb.items()))
    where = ", ".join(f"cuda:{d} {f} MiB" for d, f in low.items())
    advice = ("Free some: a larger -mcl, a smaller -cs or -cq, -ambs 1, or close other GPU programs. "
              "EXL3_SERVER_MIN_FREE_VRAM_MB=0 skips this check.")
    if expandable and hip:
        return "fatal", (f"only {where} of VRAM free {when}, below {floor} MiB, with PyTorch expandable "
                         f"segments on: on ROCm a server this full returned garbage with no error (R-019). "
                         + advice)
    return "warn", (f"only {where} of VRAM free {when}, below {floor} MiB: kernels first used later "
                    f"(new shapes, images, sampling paths) load their code into VRAM and can fail. " + advice)


def min_free_vram_floor(raw: str | None) -> int:
    """EXL3_SERVER_MIN_FREE_VRAM_MB as whole MiB; unset gives the default. Raises ValueError with
    the variable's name on anything else, before the model loads."""
    if raw is None:
        return MIN_FREE_VRAM_MB
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"EXL3_SERVER_MIN_FREE_VRAM_MB must be a whole number of MiB, got {raw!r}") from None


def expandable_segments_on() -> bool:
    """Whether the caching allocator uses expandable segments (environment or runtime setter)"""
    getter = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    if getter is not None:
        return "expandable_segments:true" in getter().replace(" ", "").lower()
    return any(s.get("is_expandable") for s in torch.cuda.memory_snapshot())


def check_vram_headroom(floor: int, warmed: bool):
    """Print the driver-free VRAM on the GPUs this process uses; exit when it is unsafe
    (vram_headroom_verdict). Without warmup no kernel has loaded its code yet, so the reading is
    optimistic and says so."""
    used = [i for i in range(torch.cuda.device_count()) if torch.cuda.memory_reserved(i) > 0]
    free_mb = {i: torch.cuda.mem_get_info(i)[0] >> 20 for i in used}
    when = "after warmup" if warmed else "after load (no warmup: optimistic)"
    level, msg = vram_headroom_verdict(free_mb, expandable_segments_on(), bool(torch.version.hip), floor, when)
    print(f" {'--' if level == 'ok' else '!!'} {msg}", flush = True)
    if level == "fatal":
        os._exit(2)          # skip interpreter teardown after a model load (RDNA_NOTES)


def load_chunk_size(chunk_size: int | None, prefill_chunk_size: int) -> int:
    """model_init's -chunk_size for the load: the autosplit measuring forward and Model.warmup's
    longest pass run at it, and their transient peak stays reserved in torch's pool. The Generator
    never runs a longer forward than --prefill_chunk_size, so without -chunk_size it follows -pcs
    (model_init's own default is 4096). Measured on Qwen3.8-Flash-Next with the served flags
    (-vision -cs 128000 -cq 6 -mcl 41 -mtp, -pcs 1024): 17.67 GiB of VRAM in use after a
    100k-token prompt at 4096, 16.94 GiB at 1024, prefill and decode unchanged. A -chunk_size
    below -pcs is raised to it, since the prefill kernels would otherwise first run untested."""
    if chunk_size is None:
        return prefill_chunk_size
    return max(chunk_size, prefill_chunk_size)


def release_cached_vram():
    """Return the caching allocator's empty segments to the driver once loading and warmup are done:
    the load (model, MTP head, cache) and the warmup passes leave whole segments reserved that
    nothing holds. Measured after the load with the served flags (-chunk_size following -pcs):
    0.33 GiB on Qwen3.8-Flash-Next and 0.34 GiB on Qwen3.8-27B. Skipped with expandable segments
    on, where empty_cache() fails on ROCm once a model is resident (R-013)."""
    if torch.cuda.is_available() and not expandable_segments_on():
        gc.collect()
        torch.cuda.empty_cache()


def resolve_chat_format(args):
    """The output format (--chat_format): Harmony (gpt-oss), Muse-Glimmer or plain, and the
    reasoning_format default that follows: -rf when given, else "auto" for the message-structured
    formats (their reasoning is never meant for the answer) and "none" for the rest (<think> stays in
    the content, the historical default)."""
    hf_tok = getattr(state.tokenizer, "hf_tokenizer", None)
    template = str(getattr(hf_tok, "chat_template", None) or "")
    single_id = state.tokenizer.single_id
    mode = getattr(args, "chat_format", "auto") or "auto"
    fmt, ids = None, None
    if mode == "auto":
        if state.has_chat_template:
            fmt, ids = harmony.detect_format(single_id, template)
    elif mode != "plain":
        fmt = {f.name: f for f in harmony.FORMATS}[mode]
        ids = harmony.detect(single_id, template, fmt) or harmony.detect(single_id, None, fmt, check_template = False)
        if ids is None:
            print(f" !! --chat_format {mode}: the vocabulary lacks its control tokens; using plain", flush = True)
            fmt = None
    state.msg_format, state.control_ids = (fmt, ids) if ids is not None else (None, None)
    state.reasoning_default = args.reasoning_format or ("auto" if state.msg_format is not None else "none")
    if state.msg_format is not None:
        # The turn ends at the format's turn-end tokens; they come from generation_config.json,
        # which a quant may lack (config.json lists only <|return|> on gpt-oss)
        ends = {i for i, t in ids.items() if t in fmt.turn_end}
        missing = ends - set(state.stop_token_ids)
        if missing:
            state.stop_token_ids = sorted(set(state.stop_token_ids) | ends)
            print(f" -- {fmt.name}: stop tokens {sorted(missing)} added ({', '.join(sorted(fmt.turn_end))})", flush = True)
        print(f" -- Chat format: {fmt.name} (reasoning, answer and tool calls parsed; reasoning_format "
              f"default \"{state.reasoning_default}\")", flush = True)


def load_vision(args):
    """-vision: load the model's image encoder on the first GPU, capping the image size the
    preprocessor resizes to (a phone photo at the checkpoint's own limit would be thousands of
    prompt tokens and a very large encoder pass). Runs BEFORE the text model loads, from its own
    Config: Model.load() frees cached VRAM (torch.cuda.empty_cache), and with expandable
    segments on, that fails on ROCm once the text model is resident (hipErrorInvalidValue, then
    an allocator assert; R-013). exllamav3 now leaves them off on ROCm, but
    PYTORCH_HIP_ALLOC_CONF=expandable_segments:True still opts in, so the order stays."""
    from exllamav3 import Config
    cfg = Config.from_directory(args.model_dir)
    if "vision" not in cfg.model_classes:
        print(f" !! -vision: {cfg.architecture} has no vision component in this checkpoint", flush = True)
        os._exit(2)
    pp = getattr(cfg, "vision_pp", None)
    if pp is not None and getattr(pp, "max_pixels", None):
        pp.max_pixels = max(min(pp.max_pixels, args.vision_max_pixels), getattr(pp, "min_pixels", 0) or 0)
    free0 = torch.cuda.mem_get_info(0)[0]
    t0 = time.time()
    try:
        state.vision_model = Model.from_config(cfg, component = "vision")
        state.vision_model.load(device = "cuda:0")
    except torch.OutOfMemoryError:
        print(" !! -vision: out of VRAM loading the image encoder", flush = True)
        os._exit(2)
    used = (free0 - torch.cuda.mem_get_info(0)[0]) / 2 ** 30
    cap = f", images capped at {pp.max_pixels / 1e6:.2f} MP" if pp is not None and getattr(pp, "max_pixels", None) else ""
    print(f" -- Vision encoder loaded in {time.time() - t0:.1f}s ({used:.2f} GiB VRAM{cap})", flush = True)


@torch.inference_mode()
def default_moe_cpu_threads(args):
    """
    CPU MoE offload without -mct: one pinned worker per physical core, like llama.cpp's default
    thread count. A library with the host-core reservation (turboderp fa822cf / 63a1957) defaults
    to physical cores minus EXL3_MOE_HOST_CORES (1), which cost prefill here: Qwen3.8-Flash-Next
    at -mcl 40 -mtp on an 18-core i9-9980XE prefilled 2048 tokens at 465 t/s with 17 workers and
    531 with 18, decode unchanged (31.5 t/s). With every core taken the library confines the host
    to the workers' SMT siblings, so it never shares a logical processor with a pinned worker.
    Left alone when -mct, EXL3_MOE_CPU_THREADS or EXL3_MOE_HOST_CORES is given, when pinning is
    off, without SMT (no sibling to put the host on), and on a library without the reservation,
    whose cpu_count / 2 default is already one worker per core on 2-way SMT.
    """
    if not (args.moe_cpu_offload or args.moe_cpu_split) or args.moe_cpu_threads is not None:
        return
    if any(k in os.environ for k in ("EXL3_MOE_CPU_THREADS", "EXL3_MOE_HOST_CORES")):
        return
    if os.environ.get("EXL3_MOE_CPU_PIN") != "1":
        return
    from exllamav3.ext import exllamav3_ext as ext
    core_order = getattr(ext, "exl3_moe_cpu_core_order", None)
    if core_order is None:
        return
    order, n_physical = core_order()
    if n_physical <= 0 or len(order) <= n_physical:
        return
    args.moe_cpu_threads = n_physical
    print(f" -- CPU MoE: {n_physical} worker threads, one per physical core, host on their SMT "
          f"siblings (-mct or EXL3_MOE_CPU_THREADS overrides)", flush = True)


def main(args):
    if args.api_key_file and not args.api_key:
        args.api_key = Path(args.api_key_file).read_text(encoding = "utf-8").strip()
    state.args = args
    state.model_name = args.served_model_name or Path(args.model_dir).name
    default_moe_cpu_threads(args)
    try:
        vram_floor = min_free_vram_floor(os.environ.get("EXL3_SERVER_MIN_FREE_VRAM_MB"))
    except ValueError as e:
        print(f" !! {e}", flush = True)
        sys.exit(2)

    # Default the cache to the model's native max context (like llama.cpp's n_ctx_train
    # default). Long-context models advertise huge maximums, so warn about the allocation.
    if args.cache_size is None:
        from exllamav3 import Config
        probe = Config.from_directory(args.model_dir, layer_map = args.layer_map)
        args.cache_size = probe.max_position_embeddings // PAGE_SIZE * PAGE_SIZE
        print(f" -- No -cs/--cache_size given; defaulting to the model's max context: "
              f"{args.cache_size} tokens", flush = True)
        if args.cache_size > 131072:
            print(f" !! That is a very large KV cache allocation and may not fit in memory. "
                  f"Pass -cs to cap it (e.g. -cs 32768), or -cq to quantize it.", flush = True)

    args.chunk_size = load_chunk_size(args.chunk_size, args.prefill_chunk_size)

    # -ngl: v1.7.0 model_init.init() handles preflight (RLIMIT_MEMLOCK, free RAM) and mlock()
    # natively via config.infer_params.ngram_lock -> RowTable.open(..., lock = True).
    if args.ngram_lock:
        args.ngram_ram = True

    if args.vision:
        load_vision(args)

    # Load model, cache, tokenizer, optional draft model (same as chat.py)
    (state.model, state.config, state.cache, state.tokenizer,
     state.draft_model, _draft_config, state.draft_cache) = model_init.init(args)
    if args.ngram_lock:
        locked_bytes = 0
        for m in state.model:
            for attr in ("table", "scale"):
                tbl = getattr(m, attr, None)
                if tbl is not None and getattr(tbl, "_locked", None):
                    locked_bytes += sum(sz for _, sz in tbl._locked)
        if locked_bytes > 0:
            state.ngram_lock = {"bytes_locked": locked_bytes}
            print(f" -- -ngl: locked {locked_bytes / 2**30:.2f} GiB of n-gram table in RAM", flush = True)
    state.context_length = state.cache.max_num_tokens
    if not args.no_warmup:
        warmup(args)
    release_cached_vram()
    check_vram_headroom(vram_floor, warmed = not args.no_warmup)

    # Stop tokens: model EOS list plus tokenizer EOS
    stop_ids = set()
    if state.config.eos_token_id_list:
        stop_ids |= {t for t in state.config.eos_token_id_list if t is not None}
    if state.tokenizer.eos_token_id is not None:
        stop_ids.add(state.tokenizer.eos_token_id)
    state.stop_token_ids = sorted(stop_ids)

    # Default chat-template kwargs from CLI
    if args.chat_template_kwargs:
        state.default_template_kwargs = json.loads(args.chat_template_kwargs)
        assert isinstance(state.default_template_kwargs, dict), \
            "--chat_template_kwargs must be a JSON object"

    # Validate the model's chat template up front so /v1/chat/completions fails loudly now,
    # not on the first request
    try:
        state.tokenizer.hf_render_chat_template(
            [{"role": "user", "content": "ping"}],
            add_generation_prompt = True,
            **state.default_template_kwargs,
        )
        state.has_chat_template = True
        print(" -- Chat template OK (using the model's tokenizer_config template)")
    except Exception as e:
        print(f" !! No usable chat template ({e.__class__.__name__}: {e})")
        print(" !! /v1/chat/completions is disabled; /v1/completions still works with a "
              "client-side template")

    resolve_chat_format(args)

    uvicorn.run(app, host = args.host, port = args.port, log_level = "warning")

    # Known issue: interpreter teardown after unloading a model can SIGSEGV in native code.
    # All work is done at this point, so exit hard instead.
    os._exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        allow_abbrev = False,
        description = "OpenAI-compatible server for exllamav3 (llama.cpp-server style)",
    )
    model_init.add_args(
        parser,
        cache = True,
        add_sampling_args = True,
        add_draft_model_args = True,
        default_cache_size = 32768,
        default_autosplit_max_batch_size = 4,
    )
    # Override model_init's -cs default: None means "use the model's max context" (resolved in
    # main(); the -cs help text still shows model_init's 32768, which no longer applies)
    parser.set_defaults(cache_size = None)
    # Likewise -chunk_size: None means "follow -pcs" (load_chunk_size; the help shows model_init's 4096)
    parser.set_defaults(chunk_size = None)
    parser.add_argument("-host", "--host", type = str, default = "127.0.0.1", help = "Bind address, default: 127.0.0.1")
    parser.add_argument("-port", "--port", type = int, default = 3953, help = "Port, default: 3953")
    parser.add_argument("-key", "--api_key", type = str, default = None, help = "Require this API key (Bearer token or x-api-key header)")
    parser.add_argument("-keyf", "--api_key_file", type = str, default = None, help = "Read the required API key from this file (keeps secret out of cmdline)")
    parser.add_argument("-smn", "--served_model_name", type = str, default = None, help = "Model name reported by the API, default: model directory name")
    parser.add_argument("-kof", "--keep_on_fatal", action = "store_true", help = "Keep the process up after a generator failure that is not contained to one job (it answers 503 until restarted). Default: exit with code 3, for a supervisor to restart it")
    parser.add_argument("-maxn", "--max_n", type = int, default = 16, help = "Largest n (choices per request) accepted, default: 16")
    parser.add_argument("-maxr", "--max_response_tokens", type = int, default = None, help = "Server-side cap on tokens per response, default: fill remaining context")
    parser.add_argument("-rf", "--reasoning_format", type = str, default = None, help = "Default reasoning_format for chat completions: \"none\" leaves <think> blocks (gpt-oss / Muse-Glimmer: the reasoning messages, with their markup) in the content, \"auto\"/\"deepseek\" return them as reasoning_content. Default: \"auto\" on Harmony (gpt-oss) and Muse-Glimmer models, \"none\" otherwise. Requests may override it, as the llama.cpp WebUI does")
    parser.add_argument("-chf", "--chat_format", type = str, default = "auto", choices = ["auto", "harmony", "glimmer", "plain"], help = "Output format for chat completions: \"auto\" (default) detects Harmony (gpt-oss) or Muse-Glimmer from the vocabulary and chat template; \"harmony\" / \"glimmer\" force one; \"plain\" turns this parsing off (<think> and <tool_call> parsing only)")
    parser.add_argument("-ctk", "--chat_template_kwargs", type = str, default = None, help = "Default kwargs for the chat template as JSON, e.g. '{\"enable_thinking\": false}'")
    parser.add_argument("-lw", "--loop_window", type = int, default = 0, help = "Loop detection: any value > 0 enables it, 0 disables it (default). The detector has no fixed window: it stops a response after 1024 tokens of exact repetition, or 8192 tokens and 8 copies of near repetition")
    parser.add_argument("-lmr", "--loop_min_reps", type = int, default = 3, help = "Ignored, kept so existing command lines still parse (the loop detector sets its own thresholds)")
    parser.add_argument("-xtcp", "--xtc_probability", type = float, default = 0.0, help = "XTC probability, 0 to disable (default)")
    parser.add_argument("-xtct", "--xtc_threshold", type = float, default = 0.1, help = "XTC threshold, default = 0.1")
    parser.add_argument("-drym", "--dry_multiplier", type = float, default = 0.0, help = "DRY multiplier, 0 to disable (default)")
    parser.add_argument("-dryb", "--dry_base", type = float, default = 1.75, help = "DRY base, default = 1.75")
    parser.add_argument("-dryal", "--dry_allowed_length", type = int, default = 2, help = "DRY allowed repeat length, default = 2")
    parser.add_argument("-pcs", "--prefill_chunk_size", type = int, default = 2048, help = "Prompt tokens per prefill forward pass (Generator max_chunk_size), default: 2048. Larger chunks amortize weight streaming on MoE models. Without -chunk_size, the load-time warmup uses this size too (less VRAM held than model_init's 4096); a smaller -chunk_size is raised to it")
    # v1.7.0: model_init.add_args now defines -ngl/--ngram_lock directly.
    # v1.5.3: model_init now owns -nw/--no_warmup (it skips model.warmup(), upstream's post-load
    # forward-pass schedule that init() runs by default). -nwu stays as an alias of the same flag, and
    # skips both that and the server's own two-job Generator warmup below
    parser.add_argument("-nwu", dest = "no_warmup", action = "store_true", help = "Alias of -nw: skip model_init's post-load warmup and the server's startup warmup (two short jobs that absorb JIT/graph-capture cost before the first request)")
    parser.add_argument("-dryln", "--dry_penalty_last_n", type = int, default = -1, help = "DRY scan range in tokens, -1 = whole context (default), 0 disables")
    parser.add_argument("-vision", "--vision", action = "store_true", help = "Load the model's vision encoder and accept images (image_url parts with base64 data: URLs) in chat messages. Loads before the text model, on the first GPU (~0.5 GiB of weights for Qwen3.8-Flash-Next, about 1.1 GiB less free VRAM in total), so lower -gs if the text model no longer fits")
    parser.add_argument("-vmp", "--vision_max_pixels", type = int, default = 1048576, help = "With -vision, resize images larger than this many pixels down to it before encoding (one prompt token per 32x32 pixels on Qwen-VL models), default: 1048576 (~1 MP, ~1024 tokens)")
    parser.add_argument("-no_webui", "--no_webui", action = "store_true", help = "Do not start the llama.cpp WebUI. By default it starts once the model is loaded (rocm_tools/exl3_webui, needs node and prepare.sh) and stops with this server")
    parser.add_argument("-webui_port", "--webui_port", type = int, default = 3954, help = "WebUI port, default: 3954")
    parser.add_argument("-webui_tools", "--webui_tools", type = str, default = None, help = "WebUI server tools, as its --tools: \"all\" (files) or a list, e.g. all,exec_shell_command; needs -webui_tools_root")
    parser.add_argument("-webui_tools_root", "--webui_tools_root", type = str, default = None, help = "Directory the WebUI server tools are confined to (its --tools-root)")
    parser.add_argument("-webui_mcp_proxy", "--webui_mcp_proxy", action = "store_true", help = "Enable the WebUI's /cors-proxy for MCP servers without CORS (its --mcp-proxy)")
    main(parser.parse_args())
