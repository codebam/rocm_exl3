# exl3_server

A llama.cpp-server-style, OpenAI-compatible HTTP server for exllamav3. Single
file, no config — model loading and default sampling flags are the same ones
`examples/chat.py` uses (they come from `exllamav3.model_init.add_args`), plus a
handful of server flags.

```sh
python rocm_tools/exl3_server/server.py -m /path/to/models/Laguna-S-2.1-exl3-4.00bpw -cs 32768
# serves on http://127.0.0.1:3953
# python server.py --help lists every flag with its default (except -cs: its help
# shows 32768, but the real default is the model's max context)
```

Dependencies (fastapi, uvicorn, sse-starlette, transformers, jinja2) come with
`pip install -r requirements_rocm.txt`.

The complete flag reference, every flag with what it does, is in the main
[README's Server section](../../README.md#server). In short, all chat.py loader/sampler flags work: `-gs`, `-cs`, `-cq`, `-tp`,
`-mcl/-mcs/-mct`, draft model flags (`-dm`, `-ndt`, `-dds`, `-ngram`, `-mtp`),
`-temp/-minp/-topk/-topp/-repp/-presp/-freqp/-penr`, etc. CLI sampling values
are the *defaults*; each request can override them.

Speculative decoding works like llama.cpp's `--model-draft`: `-dm <dir>` loads
a separate draft model — including **DFlash / EAGLE-3-style drafters**
(exllamav3 has dedicated `DFlashDraftModel` and `DFlashLagunaForCausalLM`
architectures; `-dm /path/to/models/Laguna-S-2.1-DFlash` loads Poolside's BF16
drafter directly, no quantization needed) — `-mtp` uses the model's own MTP
head (DeepSeek V4 etc.), `-ngram 2` drafts from repeats in the context with no
extra model, and `-dds` skips drafting while the acceptance rate is low. Draft acceptance shows
up in the server log and in the native `/completion` `timings` as
`draft_n`/`draft_n_accepted`.

> **Superseded verdict, kept for the record.** The paragraph below dates from 2026-08, before
> the multi-row GEMV (`847a571c`) and the decode leftovers (`b22b243a`). Speculative decoding
> is now a gain on both machines:
>
> - On gfx1151 (README performance table): DS4 goes from 29.9 to 37.5 t/s with `-mtp -ndt 2`.
>   Laguna with its 4 bpw EXL3 DFlash drafter reaches 40.4 t/s, against 34.2 without a draft.
> - On gfx1100 (`develop`): Qwen3.8-27B with `-mtp -ndt 3` serves at 60–115 t/s on short
>   replies, against about 40 t/s without MTP.
>
> Use `-mtp` for models that have an MTP head.

Measured on gfx1151 (2026-08): with DS4-Flash 2.04bpw (baseline 15.5 t/s), `-mtp` = 13.7
t/s (net loss — DS4's MTP head is known-bad at low bpw, ~70% acceptance) and
`-ngram 2 -dds` = ~14.6 t/s novel / 21.3 t/s (+37%) repetitive — the
recommended cheap default for chat workloads. With Laguna-S 4bpw (baseline
23.2 t/s), the Laguna DFlash drafter reaches good acceptance (~8-9 of 15 per
block) but lands at 21-24 t/s steady with an 8-11 t/s dip on cold context —
parity at best, because batched verify passes on RDNA cost nearly as much as
the highly-optimized single-token decode they replace (`-ndt 8` truncation
makes it worse; the block drafter wants its full window). Verdict: on this
GPU, use `-ngram`; skip `-mtp`/DFlash until batched decode (mgemv) gets
faster. Note: greedy (temp 0) output is not run-to-run deterministic on this
port — split-K atomics jitter logits at ULP level and near-ties flip — so
draft vs no-draft output equivalence can't be checked by string comparison.

Server flags:

| Flag | Meaning |
|---|---|
| `-host` / `-port` | bind address, default `127.0.0.1:3953` |
| `-cs` | cache size in tokens; **default = the model's max context** (long-context models advertise 256K-1M — pass `-cs`/`-cq` to keep the KV cache sane) |
| `-key` | require an API key (`Authorization: Bearer` or `x-api-key`) |
| `-smn` | model name reported by the API (default: model dir name) |
| `-maxr` | server-side cap on response tokens (default: fill remaining context) |
| `-maxn` | largest `n` (choices per request) accepted, default 16; `n`, `max_tokens` and `max_completion_tokens` below 1 are refused with 400 |
| `-kof` | keep the process up after a generator failure that is not contained to one request (decode, drafting, a device error): it answers 503 until restarted. By default the server exits with code 3 so a supervisor restarts it clean |
| `-ctk` | default chat-template kwargs as JSON, e.g. `'{"enable_thinking": false}'` |
| `-rf` | default `reasoning_format` for chat completions: `none` (`<think>`, or the reasoning messages of gpt-oss / Muse-Glimmer with their markup, stays in the content) or `auto` (returned as `reasoning_content`); requests override it. Default: `auto` on Harmony (gpt-oss) and Muse-Glimmer models, `none` otherwise |
| `-chf` | chat output format: `auto` (default; detects Harmony, i.e. gpt-oss, or Muse-Glimmer from the vocabulary and chat template), `harmony` / `glimmer` (forced) or `plain` (this parsing off: only `<think>` and `<tool_call>`) |
| `-lw` / `-lmr` | loop-detection stop: `-lw N` with N > 0 turns it on (off by default); it fires after 1024 tokens of exact repetition (8192 of near repetition); `-lmr` is ignored |
| `-pcs N` | prefill chunk size (Generator `max_chunk_size`, default 2048); without `-chunk_size`, the load-time warmup runs at it too, which keeps 0.7-0.9 GiB less VRAM reserved than model_init's 4096 |
| `-nwu` (alias of model_init's `-nw`) | skip the startup warmups (v1.5.3 `model.warmup()` and the server's two-job Generator warmup) |
| `-ngl` | n-gram table (PLE models, e.g. Qwen3.8-Flash-Next) in RAM like `-ngr`, **and locked** there (`mlock`): never swapped out or reclaimed |
| `-vision` | load the model's vision encoder and accept images in chat messages (see below) |
| `-vmp N` | with `-vision`, downscale images above N pixels before encoding (default 1048576, ~1 MP, ~1024 prompt tokens on Qwen-VL models) |
| `-no_webui` | do not start the llama.cpp WebUI (see below) |
| `-webui_port N` | WebUI port (default 3954) |
| `-webui_tools LIST` / `-webui_tools_root DIR` | WebUI server tools, as `run.sh --tools` / `--tools-root` (relative paths from the current directory) |
| `-webui_mcp_proxy` | WebUI `/cors-proxy` for MCP servers without CORS (`run.sh --mcp-proxy`) |

### WebUI

Like llama-server, the server brings up the llama.cpp WebUI ([../exl3_webui](../exl3_webui)) itself: once the
model is loaded it starts `server.mjs` as a child process on `-webui_port` (log line `WebUI EXL3:
http://127.0.0.1:3954 → ...`), and the child ends with the server however it ends (Ctrl-C, SIGTERM, a crash or
`kill -9`: Linux PDEATHSIG, plus a parent-pid check in the child). It needs `node` and a built UI
(`prepare.sh`); without them, or with the port taken, the server prints a `!!` line and serves the API as usual.
`-no_webui` turns it off; `run.sh` still runs the WebUI on its own (another backend, or detached from the server).

### Images (`-vision`)

Multimodal checkpoints (Qwen3.8-Flash-Next, Qwen3.x-VL, ...) accept images when the server is started with
`-vision`. Messages carry them as OpenAI `image_url` parts with **base64 `data:` URLs** (what the llama.cpp WebUI
sends); remote `http(s)` URLs, video and audio parts are rejected with a 400, as is any image when the server runs
without `-vision`. `/props` reports `"modalities": {"vision": true}` so the WebUI offers image attachments.

- The encoder loads on the first GPU **before** the text model (~0.5 GiB of weights for Qwen3.8-Flash-Next; about
  1.1 GiB less free VRAM after the text model loads), so lower `-gs` if the text model no longer fits.
- Images are rotated upright from their EXIF orientation (phone photos) and resized to at most `-vmp` pixels (the checkpoint allows 16.7 MP, which for a phone photo means
  ~12k prompt tokens and a very large encoder pass); the log shows `image (W, H) -> (w, h): N tokens`.
- Embeddings are cached per image (32, LRU), so a conversation that keeps an image in its history keeps reusing the
  prefix cache across turns instead of re-encoding it with fresh token ids.

### N-gram table: disk, RAM or locked RAM

PLE models (Qwen3.8-Flash-Next) carry a ~36 GiB hashed n-gram embedding table. You choose where it lives:

- **default: streamed from disk.** Each forward reads only the rows it needs; hot rows stay in the page cache.
  Uses no RAM up front. On a quiet 128 GB box it measured the same speed as `-ngr`.
- **`-ngr`: in RAM.** The table is loaded into ordinary process memory, so there are no disk reads. With swap on, the
  kernel may still swap parts of it out under memory pressure.
- **`-ngl`: in RAM, locked.** The table is loaded as with `-ngr` (one copy), then `mlock`ed, so it cannot be swapped
  out or reclaimed while the server runs.

`-ngl` needs a locked-memory limit (`RLIMIT_MEMLOCK`) at least as large as the table. Check it with `ulimit -l`
(the value is in KiB; `unlimited` is fine). If it is too low, the server stops **before** loading the model and
prints how to raise it:

```sh
ulimit -l unlimited && python rocm_tools/exl3_server/server.py -m /path/to/models/Qwen3.8-Flash-Next-... -cs 65536 -ngl
# the hard limit must allow it: /etc/security/limits.conf ->   <user>  -  memlock  unlimited   (log in again)
# systemd service:            LimitMEMLOCK=infinity
# or, as root:                prlimit --pid <pid> --memlock=unlimited:unlimited
```

It also refuses when model weights + table + KV cache + 8 GiB headroom (`EXL3_NGRAM_LOCK_HEADROOM_GB`) do not fit
in available RAM, because a locked table can never be given back. When the lock succeeds, the log shows
`n-gram table locked in RAM: 36.4 GiB ... VmLck ...`, `/props` shows `"ngram_table": "ram_locked"`, and
`grep VmLck /proc/<pid>/status` shows the locked amount.

## Endpoints

- `POST /v1/chat/completions` — prompt is built with the **model's own chat
  template** (`tokenizer_config.json`, rendered by HF `apply_chat_template`).
  Streaming and non-streaming, `n > 1` (non-streaming only), `stop`, `logit_bias`, `seed`, `tools`,
  `chat_template_kwargs`, `continue_final_message`, images with `-vision`
  ([messages.py](messages.py) turns request messages into template messages).
  Tool calling ([tool_calls.py](tool_calls.py)): `tools` go to the model's template and the
  `<tool_call>` blocks the model writes come back as OpenAI `tool_calls` (`finish_reason:
  "tool_calls"`, `content: null` when the answer is only calls). Streamed XML calls go out as they
  are written, like llama-server: id and name once `<function=...>` is complete, then the arguments
  JSON in pieces (string values as generated, typed values when their `</parameter>` arrives); Hermes
  JSON calls and non-streamed responses carry complete calls. With `timings_per_token`, live timings
  also go out a few times a second while nothing else streams. Both the Qwen3-Coder/Qwen3.5+ XML body (`<function=...><parameter=...>`, values converted
  to the types the tool's JSON schema declares) and the Hermes JSON body are understood; a block that
  does not parse is returned as content. History may carry assistant `tool_calls` (arguments as the
  usual JSON string) and `tool` messages. `tool_choice`: `"auto"` (default) or `"none"` (tools are
  not shown to the model); `"required"` and named functions return 400 (they would need constrained
  decoding). `parallel_tool_calls: false` keeps only the first call. Use `reasoning_format: "auto"`
  (or `-rf auto`) with tools so a model's thinking stays out of the content. `/props` reports
  `chat_template_caps` (`supports_tools`, `supports_tool_calls`, ...).
  Reasoning with llama.cpp semantics ([reasoning.py](reasoning.py)): `reasoning_format`
  `"auto"` (or `"deepseek"`) returns `<think>` blocks as `reasoning_content` (stream deltas
  and message), whether the template opened the block (Qwen3.x) or the model did;
  `thinking_budget_tokens` closes the block after that many tokens; `timings_per_token` adds
  llama.cpp `timings` to the chunks. Without them (default `none`, `-rf`) output is unchanged.
  Assistant history may carry `reasoning_content`; a raw `...</think>` in an assistant
  `content` is split into it too, so the template renders one clean `<think>` block.
  Without `max_tokens` a response may fill the remaining context, less the speculative draft
  window (`-ndt`) the generator reserves past the limit.
  **Harmony models (gpt-oss, [harmony.py](harmony.py))**, detected at load (`-- Chat format: Harmony`
  in the log, `/props` `chat_format: "harmony"`): the response is a sequence of Harmony messages,
  and each goes where its header says. The analysis channel is returned as `reasoning_content`, the
  final channel (and commentary preambles) as `content`, and a message to `functions.X` (a declared
  tool) as an OpenAI tool call (`finish_reason: "tool_calls"`; the model stops at `<|call|>`, so one
  call per response). Messages to built-in tools (`python`, `browser.*`, which this server does not
  run) are returned as reasoning (their body only). Markup reaches a field only in fallbacks: a call
  to an undeclared function, or (non-streaming) a call whose arguments are not a JSON object, comes
  back as content with its raw header. With `reasoning_format: "none"` the analysis stays in the content with its
  markup (as llama.cpp does) and tool calls are still returned. `thinking_budget_tokens` and the
  control endpoint end the analysis by writing `<|end|><|start|>assistant<|channel|>final<|message|>`,
  only inside an analysis message. History may carry `reasoning_content` (sent to the template as
  `thinking`, kept before tool calls as the spec asks) or the raw Harmony output (split back into
  thinking and answer; the template refuses channel markup in content); leading system/developer
  messages are merged, and an assistant message with several `tool_calls` is sent as one message
  per call, each followed by its result. `reasoning_effort` (`"low"`, `"medium"`, `"high"`) sets the
  template's `Reasoning:` line, as does `chat_template_kwargs.reasoning_effort`. A `stop` string
  that contains a Harmony control token returns 400 (`<|return|>` and `<|call|>` are dropped: they
  end the response anyway); a stop word that occurs in headers (`final`, `assistant`) ends the
  response inside a header. Limitations: [KNOWN_ISSUES](../../docs/fork/KNOWN_ISSUES.md).
  **Muse-Glimmer** (same parser, `harmony.py`; `/props` `chat_format: "glimmer"`): messages are
  `<|start|>assistant to=RECIPIENT<|message|>...<|eom|>`. `to=self` is returned as
  `reasoning_content`, `to=user` as `content`, and a message to a declared tool, whose body holds
  `<atem:invoke name="X"><atem:parameter name="k">v</atem:parameter></atem:invoke>` (one or more), as
  tool calls. Parameter values are typed by the tool's schema; untyped ones parse as JSON when they
  can. Calls are sent whole when their message ends, not streamed piece by piece; with tools declared
  the invoke names decide (the recipient may be namespaced), and a call cut by `max_tokens` comes back
  as content. The turn ends at `<|eot|>`. The thinking budget and the control endpoint write `<|eom|><|start|>assistant
  to=user<|message|>`. History sent back with the raw output is split into `reasoning_content` and
  the answer. `reasoning_effort` maps to the template's `reasoning_strength`.
  On both formats, when the end of reasoning is injected after the model has already opened its
  answer (the server sees the output a few tokens late), the injected tokens are told apart by
  their position in the job's output and dropped, so the answer stays one message.
- `POST /v1/chat/completions/control` — `{"id": <completion id>, "action": "reasoning_end"}`
  ends that running completion's reasoning (llama.cpp WebUI's skip-reasoning button). Needs
  reasoning parsing on the original request; returns `{"success": bool, "message"?}`.
- `POST /v1/completions` — raw prompt used **verbatim** (special tokens are
  encoded), so the client's own instruct template applies. Extensions:
  `add_bos` (default true), `parse_special` (default true).
- `POST /completion` (alias `/completions`) — **llama.cpp-native** endpoint for
  clients using ST's *llama.cpp* preset and similar tools. Native param names
  (`n_predict`, `repeat_penalty`, `repeat_last_n`, `ignore_eos`, pair-style
  `logit_bias`, `return_tokens`) and native response shape (`content`, `stop`,
  `stop_type`/`stopping_word`, `timings`, no `[DONE]` terminator). Native DRY
  and XTC fields are honored; the remaining unsupported native samplers
  (mirostat, dynatemp, typical_p, grammar) are accepted and ignored.
- `POST /apply-template` — render the model's chat template without generating;
  returns `{"prompt": ...}`. Handy for debugging what the model actually sees.
- `GET /v1/models`, `GET /health`, `GET /props` (includes `chat_template`),
  `POST /tokenize`, `POST /detokenize`.

Sampling fields honored per request (all completion endpoints): `temperature`,
`top_p`, `top_k`, `min_p`, `frequency_penalty`, `presence_penalty`,
`repetition_penalty`, `penalty_range`, `logit_bias`, `seed`, **XTC**
(`xtc_probability`, `xtc_threshold`) and **DRY** (`dry_multiplier`, `dry_base`,
`dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers`) with
llama.cpp semantics, plus exl3 extras `banned_strings` and
`decode_special_tokens`. Unknown fields are ignored, so any OpenAI-ish client
works. XTC uses exl3's built-in `SS_XTC`; DRY is implemented in
[dry_sampler.py](dry_sampler.py) as a custom sampler step (whole-context scan
by default; matches stop at sequence breakers). CLI defaults:
`-xtcp/-xtct/-drym/-dryb/-dryal/-dryln`. When neither XTC nor DRY is active a
request uses the stock fused sampler path.

Concurrent requests are batched transparently by the dynamic generator.
Disconnecting a client (e.g. SillyTavern's stop button) cancels its job: every
generation loop actively polls `request.is_disconnected()` (TabbyAPI's
pattern), because passive disconnect detection is unreliable for POST + SSE
under uvicorn's ASGI >= 2.4 flow control. Cancellations are logged as
`-- Client disconnected, job cancelled`.

## SillyTavern

Two ways to connect:

- **Chat Completion** (server-side template): API = *Chat Completion*, source
  *Custom (OpenAI-compatible)*, endpoint `http://127.0.0.1:3953/v1`. The model's
  own instruct template is applied by the server.
- **Text Completion** (ST's template overrides the model's): API = *Text
  Completion*, type *Generic (OpenAI-compatible)*, endpoint
  `http://127.0.0.1:3953/v1`. ST formats the prompt with its Advanced
  Formatting / instruct template and the server encodes it verbatim, special
  tokens included. The *llama.cpp* type also works (it uses the native
  `/completion` endpoint).

## Notes

- If the model has no chat template, `/v1/chat/completions` returns 400 (a
  warning is printed at startup) and `/v1/completions` still works.
- A prompt that can't fit the cache alongside at least one response token is
  rejected with 400 — there is no silent context truncation.
- If a Text Completion prompt already starts with BOS (some ST instruct
  templates include it), the server won't add a second one.
- Penalty range defaults to the CLI `-penr` value (1024), not the full context;
  unbounded OAI-style penalties over long contexts are exactly what caused the
  ~8K coherency cliff under TabbyAPI.
- Shutdown (Ctrl-C) takes a few seconds; the process hard-exits after uvicorn
  stops to avoid the known interpreter-teardown segfault.
- Don't serve with `-asnf` (`--autosplit_no_forward`, a debug flag). It skips the
  autosplit's measuring forward, so a model + cache that does not fit VRAM still loads,
  and the overflow shows up later as a segfault inside `libamdhip64` (`hipLaunchKernel`)
  instead of an out-of-memory error. Measured with Qwen3.8-Flash-Next at
  `-vision -cs 153600 -cq 6 -mcl 38 -mtp`: it crashed in warmup every time with
  `-asnf`, and without `-asnf` the loader refused with "Insufficient VRAM". At `-mcl 40`
  it fits, and MTP decodes at ~29.8 t/s.
- HIP graphs are off by default in the server (`EXL3_ROCM_HIP_GRAPHS=1` turns them
  back on). With them on, long sessions on hybrid models (Qwen3.8 27B, Flash-Next)
  died with `Memory access fault ... on address 0x1000` after a few hundred thousand
  decode tokens; with them off the same load ran twice as long without a fault, at
  the same speed (graphs buy nothing in decode on ROCm, see RDNA_NOTES).
- With CPU expert offload (`-mcl` / `-mcs`) the server pins the expert workers one per
  physical core (`EXL3_MOE_CPU_PIN=1`, also the library's default since turboderp `b28e19da`;
  `=0` leaves placement to the scheduler). Qwen3.8-Flash-Next at `-mcl 38 -mct 18` on an i9-9980XE decoded 28.7 t/s
  pinned against 24.7 unpinned.
- Without `-mct`, the server runs one CPU MoE worker per physical core, the llama.cpp default,
  and the host process goes on the workers' SMT siblings. Libraries with turboderp's host-core
  reservation would otherwise keep one core free for the host. On the i9-9980XE that cost prefill:
  Qwen3.8-Flash-Next at `-mcl 40 -mtp` did 465 t/s on a 2048-token prompt with 17 workers and
  531 with 18, at the same decode speed. `-mct`, `EXL3_MOE_CPU_THREADS` or `EXL3_MOE_HOST_CORES`
  turn this off, as do `EXL3_MOE_CPU_PIN=0` and CPUs without SMT.
- After warmup the server prints the VRAM left free on each GPU. Below 256 MiB it
  warns: kernels first used later load their device code into VRAM and can fail.
  With PyTorch expandable segments on (`PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`;
  exllamav3 leaves them off on ROCm) it refuses to start instead: a server that was
  this full answered every request with garbage and no error (R-019). Free some
  VRAM (a larger `-mcl`, a smaller `-cs`, `-ambs 1`) or set
  `EXL3_SERVER_MIN_FREE_VRAM_MB` (0 disables the check). It checks only at startup
  (with `-no_warmup` the reading is optimistic and says so), and free VRAM can drop
  once requests run.
