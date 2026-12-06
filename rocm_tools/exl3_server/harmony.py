"""
Message-structured output formats for chat completions: OpenAI Harmony (gpt-oss) and Muse-Glimmer.
Output parsing and history parsing.

Both formats write a whole response as a sequence of messages:

    Harmony:  <|start|>{header}<|message|>{body}<|end|>
              header = role [ to=recipient] [<|channel|>analysis|commentary|final] [ json|<|constrain|>json]
              the turn ends at <|return|> (done) or <|call|> (tool call), both stop tokens
    Glimmer:  <|start|>{role}[ to=recipient]<|message|>{body}<|eom|>
              recipient self (reasoning), user (answer) or a tool (an ATEM call in the body);
              the turn ends at <|eot|>, a stop token

The prompt ends with "<|start|>assistant", so the model's output starts inside the first header.
Plans of record: docs/plans/harmony-integration.md (L-036), docs/plans/glimmer-and-injection.md
(L-037). Routing per message, by format (MessageFormat.route):

    Harmony  functions.X (declared)  -> tool_calls        Glimmer  to=X (declared)   -> tool_calls
             functions.X otherwise   -> content, raw               to=X otherwise    -> content, raw
             other recipient         -> reasoning (body)           to=self           -> reasoning
             analysis channel        -> reasoning                  to=user / none    -> content
             final, preamble, other  -> content

Control tokens are recognized by token piece and id, not by text alone: the job emits each chunk's
text with its token ids, so a model that spells "<|end|>" with ordinary tokens (explaining the
format, say) writes text. Without ids (history, prompt priming) every control string counts.

Message bodies are passed through byte-exact. Imports only tool_calls.py's schema helpers (no
torch, transformers or fastapi), so the tests run anywhere (test_harmony.py, test_glimmer.py).
"""

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Callable

from tool_calls import _convert, _schema_types

START = "<|start|>"
MESSAGE = "<|message|>"
# Harmony
END = "<|end|>"
CHANNEL = "<|channel|>"
CONSTRAIN = "<|constrain|>"
RETURN = "<|return|>"
CALL = "<|call|>"
# Glimmer
EOM = "<|eom|>"
EOT = "<|eot|>"

# A header this long without <|message|> is not a header: it is returned as content
MAX_HEADER = 512
SEPARATOR = "\n\n"      # between two messages that go to the same field

# No \b: a stored history trimmed of its leading space primes to "assistantto=self"
_RECIPIENT_RE = re.compile(r"to=([^\s<]+)")
_RECIPIENT_PARTIAL_RE = re.compile(r"to=([^\s<]*)")
_CHANNEL_RE = re.compile(re.escape(CHANNEL) + r"\s*([A-Za-z0-9_.\-]+)")


def parse_header(header: str) -> tuple[str | None, str | None]:
    """(recipient, channel) of a header such as "assistant to=functions.f<|channel|>commentary json",
    "assistant<|channel|>commentary to=functions.f <|constrain|>json" or "assistant to=self"."""
    r = _RECIPIENT_RE.search(header)
    c = _CHANNEL_RE.search(header)
    return (r.group(1) if r else None), (c.group(1) if c else None)


# -- tool call bodies --------------------------------------------------------------------------------

def _json_call(name: str, body: str, schema) -> list[tuple[str, dict]] | None:
    """Harmony: the body is the arguments, a JSON object."""
    try:
        args = json.loads(body.strip()) if body.strip() else {}
    except (json.JSONDecodeError, ValueError):
        return None
    return [(name, args)] if isinstance(args, dict) else None


_INVOKE_RE = re.compile(r'<atem:invoke name="([^"]+)">')
_PARAM_RE = re.compile(r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', re.S)


def _atem_value(raw: str, types: set[str]):
    """A parameter's text as the value its schema declares (string parameters verbatim, others as
    JSON, as tool_calls.py does for Qwen XML). Untyped parameters parse as JSON when they parse, else
    stay text (the model's response_template: json with allow_non_json)."""
    if types:
        return _convert(raw, types)
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw


def _atem_calls(name: str, body: str, schema) -> list[tuple[str, dict]] | None:
    """Glimmer: <atem:function_calls><atem:invoke name="X"><atem:parameter name="k">v</atem:parameter>
    ...</atem:invoke></atem:function_calls>, one call per invoke. An invoke runs to its closing tag,
    or to the next invoke or the end of the body when the model leaves it out. The invoke's name is
    authoritative (the recipient repeats it)."""
    opens = list(_INVOKE_RE.finditer(body))
    if not opens:
        return None
    out = []
    for k, m in enumerate(opens):
        end = opens[k + 1].start() if k + 1 < len(opens) else len(body)
        close = body.find("</atem:invoke>", m.end(), end)
        inner = body[m.end():close if close >= 0 else end]
        fname = m.group(1)
        types = schema.get(fname, {})
        out.append((fname, {p.group(1): _atem_value(p.group(2), types.get(p.group(1), set()))
                            for p in _PARAM_RE.finditer(inner)}))
    return out


# -- formats -----------------------------------------------------------------------------------------

def _harmony_route(recipient: str | None, channel: str | None, declared: set[str] | None):
    """(kind, tool name): kind is "tool", "undeclared", "builtin", "reasoning" or "content"."""
    if recipient is not None:
        name = recipient[len("functions."):] if recipient.startswith("functions.") else recipient
        function = recipient.startswith("functions.") or (declared is not None and recipient in declared)
        if function and declared is not None and name in declared:
            return "tool", name
        return ("undeclared" if function else "builtin"), name
    return ("reasoning" if channel == "analysis" else "content"), None


def _glimmer_route(recipient: str | None, channel: str | None, declared: set[str] | None):
    if recipient is None or recipient == "user":
        return "content", None
    if recipient == "self":
        return "reasoning", None
    if declared is not None:
        # The invoke names decide (filtered by the declared tools); the recipient may be the tool's
        # name or a namespaced form (tool.function, tool.*), as the model's system prompt shows
        return "tool", recipient
    return "undeclared", recipient


def _harmony_may_reason(header: str) -> bool:
    if _RECIPIENT_RE.search(header):
        return False
    channel = parse_header(header)[1]
    return channel is None or "analysis".startswith(channel)


def _glimmer_may_reason(header: str) -> bool:
    m = _RECIPIENT_PARTIAL_RE.search(header)
    return m is None or "self".startswith(m.group(1))


_HARMONY_HEADER_RE = re.compile(re.escape(CHANNEL) + r"[^<]{0,512}" + re.escape(MESSAGE))
_GLIMMER_HEADER_RE = re.compile(r"\bto=[^\s<]{1,128}\s*" + re.escape(MESSAGE))
# A whole header, for history (no token ids): role, recipient, channel, content type. Text that only
# quotes markup ("<|channel|>final is how a header ends") does not fit
_NAME = r"[A-Za-z0-9_.\-]+"
_HARMONY_HEADER_SYNTAX = re.compile(
    r"\s*(?:[A-Za-z_]+)?\s*(?:to=[^\s<]*)?\s*(?:" + re.escape(CHANNEL) + r"\s*(?:" + _NAME + r")?)?\s*(?:to=[^\s<]*)?"
    r"\s*(?:(?:" + re.escape(CONSTRAIN) + r")?\s*" + _NAME + r")?\s*")
_GLIMMER_HEADER_SYNTAX = re.compile(r"\s*(?:[A-Za-z_]+)?\s*(?:to=[^\s<]*)?\s*")


@dataclass(frozen = True)
class MessageFormat:
    name: str
    control: tuple[str, ...]             # control strings
    required: tuple[str, ...]            # single tokens a vocabulary needs for detection
    template_check: Callable[[str], bool]
    message_end: frozenset               # ends a message; another follows
    turn_end: frozenset                  # ends the turn (stop tokens; only seen if not stopped on)
    call_end: frozenset                  # stop tokens that complete a tool call message
    header_controls: frozenset           # controls that belong to a header
    implicit_header: str | None          # a control that opens a header without <|start|>
    route: Callable
    may_reason_header: Callable[[str], bool]
    parse_call: Callable
    stream_args: bool                    # tool call bodies stream as OpenAI argument deltas
    complete_calls_only: bool            # a call cut by max_tokens / a stop string is returned as content
    budget_end: str                      # injected to end the reasoning
    reasoning_field: str                 # the template's assistant reasoning field
    effort_kwarg: str                    # the template's reasoning effort variable
    header_re: re.Pattern = field(default = None)
    header_syntax: re.Pattern = field(default = None)     # a whole header (history)
    control_re: re.Pattern = field(default = None)

    def looks_like(self, text: str) -> bool:
        """Whether stored assistant text is raw output of this format. History has no token ids, so
        this goes by structure, and the whole text must pass: messages from end to end (see
        _whole_messages). An answer that only mentions or quotes the markup, or starts with a word
        like "to=", is left alone (audit A2, 2026-11-11: such answers used to be emptied)."""
        t = text.lstrip()
        if not (t.startswith(START) or t.startswith(self.implicit_header or START) or
                t.startswith("to=") or self.header_re.search(text)):
            return False
        return _whole_messages(_history_prompt(t, self) + t, self)


def _history_prompt(t: str, fmt: "MessageFormat") -> str:
    """The "<|start|>assistant" the prompt supplied, for stored output that starts in its first header
    (a channel, or a recipient: " to=self<|message|>...")."""
    if (fmt.implicit_header and t.startswith(fmt.implicit_header)) or t.startswith("to="):
        return START + "assistant "
    return ""


def _whole_messages(text: str, fmt: "MessageFormat") -> bool:
    """Whether text is a run of whole messages: every header fits the format's header syntax and ends
    at <|message|>, and nothing but whitespace stands between a message end and the next header. Two
    allowances: the text may open inside a body, closed by a message end (a reasoning field stored
    with markup after it), and the last header may be cut (output cut by max_tokens). At least one
    message is needed."""
    state, lead, messages, header = "lead", False, 0, ""
    for kind, s, _ in split_events(text, control_re = fmt.control_re):
        if state == "header" and (kind == "text" or s in fmt.header_controls):
            header += s
            if len(header) > MAX_HEADER or not fmt.header_syntax.fullmatch(header):
                return False            # words in a header: a quote of the markup, not a header
        elif kind == "text":
            if state == "expect" and s.strip():
                return False            # text outside any message
            if state == "lead" and s.strip():
                lead = True
        elif state == "header":
            if s != MESSAGE:
                return False            # an end inside a header, or a header within a header
            state, messages = "body", messages + 1
        elif s == START or s == fmt.implicit_header:
            if state == "lead" and lead:
                return False            # text then a header: a quote of the markup, not a body
            state, header = "header", (s if s == fmt.implicit_header else "")
        elif s in fmt.message_end or s in fmt.turn_end:
            if state == "expect" or (state == "lead" and not lead):
                return False
            messages += state == "lead"
            state = "expect"
        elif state != "body":
            return False                # <|message|> (or <|constrain|>) outside a header
    return messages > 0


def _format(**kw) -> MessageFormat:
    f = MessageFormat(**kw)
    object.__setattr__(f, "control_re", re.compile("|".join(re.escape(c) for c in f.control)))
    return f


HARMONY = _format(
    name = "harmony",
    control = (START, END, MESSAGE, CHANNEL, CONSTRAIN, RETURN, CALL),
    required = (START, END, MESSAGE, CHANNEL, RETURN, CALL),
    template_check = lambda t: CHANNEL in t and MESSAGE in t,
    message_end = frozenset({END}),
    turn_end = frozenset({RETURN, CALL}),
    call_end = frozenset({CALL}),
    header_controls = frozenset({CHANNEL, CONSTRAIN}),
    implicit_header = CHANNEL,
    route = _harmony_route,
    may_reason_header = _harmony_may_reason,
    parse_call = _json_call,
    stream_args = True,
    complete_calls_only = False,        # a cut JSON body fails to parse anyway
    budget_end = END + START + "assistant" + CHANNEL + "final" + MESSAGE,
    reasoning_field = "thinking",
    effort_kwarg = "reasoning_effort",
    header_re = _HARMONY_HEADER_RE,
    header_syntax = _HARMONY_HEADER_SYNTAX,
)

GLIMMER = _format(
    name = "glimmer",
    control = (START, MESSAGE, EOM, EOT),
    required = (START, MESSAGE, EOM, EOT),
    template_check = lambda t: CHANNEL not in t and EOM in t and MESSAGE in t and "to=" in t,
    message_end = frozenset({EOM}),
    turn_end = frozenset({EOT}),
    call_end = frozenset({EOT, EOM}),
    header_controls = frozenset(),
    implicit_header = None,
    route = _glimmer_route,
    may_reason_header = _glimmer_may_reason,
    parse_call = _atem_calls,
    stream_args = False,
    complete_calls_only = True,         # an unclosed invoke may lack parameters
    budget_end = EOM + START + "assistant to=user" + MESSAGE,
    reasoning_field = "reasoning_content",
    effort_kwarg = "reasoning_strength",
    header_re = _GLIMMER_HEADER_RE,
    header_syntax = _GLIMMER_HEADER_SYNTAX,
)

FORMATS = (HARMONY, GLIMMER)

# L-036 names (Harmony)
CONTROL = HARMONY.control
REQUIRED = HARMONY.required
BUDGET_END = HARMONY.budget_end


def detect(single_id, template: str | None, fmt: MessageFormat = HARMONY,
           check_template: bool = True) -> dict[int, str] | None:
    """Control token id -> string when the model uses fmt, else None. single_id(str) returns a
    token's id or None. Needs every required token in the vocabulary and the format's marks in the
    chat template (Muse-Glimmer has <|start|> and <|message|> but no channels; gpt-oss no <|eom|>).
    check_template=False checks the vocabulary only (a format forced with --chat_format)."""
    if check_template and (not template or not fmt.template_check(template)):
        return None
    ids = {}
    for t in fmt.control:
        try:
            i = single_id(t)
        except Exception:
            i = None
        if i is None:
            if t in fmt.required:
                return None
            continue
        ids[int(i)] = t
    return ids


def detect_format(single_id, template: str | None) -> tuple[MessageFormat | None, dict[int, str] | None]:
    for fmt in FORMATS:
        ids = detect(single_id, template, fmt)
        if ids is not None:
            return fmt, ids
    return None, None


def control_strings_in(text: str, fmt: MessageFormat = HARMONY) -> bool:
    """Whether text contains any of the format's control strings."""
    return bool(fmt.control_re.search(text))


def looks_like_harmony(text: str) -> bool:
    return HARMONY.looks_like(text)


def split_events(text: str, ids = None, control_ids: dict[int, str] | None = None,
                 pieces: list[str] | None = None, injected: list[bool] | None = None,
                 control_re: re.Pattern = HARMONY.control_re) -> list[tuple[str, str, bool | None]]:
    """Text as ("text", s, injected) / ("ctrl", token, injected) events. With the chunk's token
    pieces (when they add up to the text, i.e. no UTF-8 repair happened in it) the split is exact,
    token by token, and injected marks the tokens an injection forced. Otherwise, with ids, a control
    string counts only when it matches the next control id among them, in order (a control spelled
    with ordinary tokens before a real one of the same kind, in one multi-token chunk, is the one case
    this misreads). The k-th control matched is the k-th control token, so it keeps that token's
    injected mark, and a text run keeps its tokens' mark when they all agree (the repair changes
    characters, never which token a control is). With marks that cannot be lined up with the ids
    (a list of another length), a control's provenance is unknown: injected is None, which never
    counts as the model's own (see _close). Without ids every control string counts."""
    flags = None            # per token, lined up with ids
    unknown = False         # injected marks given that cannot be lined up with the ids
    if ids is not None and injected is not None:
        if len(injected) == len(ids):
            flags = [bool(f) for f in injected]
        else:
            unknown = any(injected)
    if pieces is not None and ids is not None and control_ids is not None and \
            len(pieces) == len(ids) and "".join(pieces) == text:
        out = []
        for k, (i, piece) in enumerate(zip(ids, pieces)):
            if i in control_ids and piece == control_ids[i]:
                out.append(("ctrl", piece, flags[k] if flags is not None else (None if unknown else False)))
            elif piece:
                inj = flags is not None and flags[k]
                if out and out[-1][0] == "text" and out[-1][2] == inj:
                    out[-1] = ("text", out[-1][1] + piece, inj)
                else:
                    out.append(("text", piece, inj))
        return out
    expected = None
    if ids is not None and control_ids is not None:
        expected = [(k, control_ids[i]) for k, i in enumerate(ids) if i in control_ids]

    def run_mark(lo: int, hi: int) -> bool:
        # Tokens ids[lo:hi] wrote this text run: injected only if every one of them was
        return flags is not None and hi > lo and all(flags[lo:hi])

    out, pos, k, tok = [], 0, 0, 0     # tok: the first token after the last matched control
    for m in control_re.finditer(text):
        c = m.group(0)
        at, inj = tok, False
        if expected is not None:
            if k >= len(expected) or expected[k][1] != c:
                continue        # spelled with ordinary tokens: literal text
            at = expected[k][0]
            k += 1
            inj = flags[at] if flags is not None else (None if unknown else False)
        if m.start() > pos:
            out.append(("text", text[pos:m.start()], run_mark(tok, at)))
        out.append(("ctrl", c, inj))
        pos, tok = m.end(), at + 1
    if pos < len(text):
        out.append(("text", text[pos:], run_mark(tok, len(ids)) if ids is not None else False))
    return out


def _tool_names(tools: list[dict] | None) -> set[str]:
    names = set()
    for tool in tools or []:
        fn = tool.get("function", tool) if isinstance(tool, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            names.add(fn["name"])
    return names


class MessageParser:
    """
    Incremental parser for a message-structured format. feed(text, ids, pieces, injected) /
    flush(eos_token) return delta fields: "reasoning_content", "content" and "tool_calls" (OpenAI
    delta form), empty ones omitted.

    tools: the request's active tools (None: no tool calls are returned; a call the model makes
    anyway comes back as content). parallel=False keeps only the first call. stream=True sends a
    Harmony call as it is written (id and name when its header closes, then the body as argument
    pieces); Glimmer calls, and every call without stream, are returned whole when their message
    ends, after parsing (a body that does not parse falls back to content). raw=True is
    reasoning_format "none": everything but tool calls goes to content verbatim, markup included.
    history=True (parse_history) drops recipient messages instead of returning them.
    """

    def __init__(self, control_ids: dict[int, str] | None = None, tools: list[dict] | None = None,
                 parallel: bool = True, stream: bool = False, raw: bool = False, history: bool = False,
                 fmt: MessageFormat = HARMONY):
        self.fmt = fmt
        self.control_ids = control_ids
        self.declared = _tool_names(tools) if tools else None
        self.schema = _schema_types(tools)
        self.parallel = parallel
        self.stream = stream
        self.raw = raw
        self.history = history
        self.state = "expect"           # "expect" (between messages), "header", "body"
        self.header = ""                # header text, control strings included
        self.raw_pending = ""           # what the model wrote of the current header
        self.route = None               # "reasoning", "content", "tool", "held_tool", "drop"
        self.reasoning_proper = False   # the open reasoning message is the reasoning (not a built-in call)
        self.channel = None
        self.recipient = None
        self.call = None                # the open tool call: {"index", "id", "name", "raw_header"}
        self.body = ""                  # tool call body
        self.calls = 0
        self.builtin_calls: list[str] = []      # recipients routed to reasoning, for the log
        self.eos_token = None
        self.priming = False
        self.inject_pending = False
        self.inject_tracked = False     # the caller marks the injected tokens (ends with injection_done)
        self.expect_ws = ""
        self.written = {"reasoning_content": False, "content": False}
        self.boundary = {"reasoning_content": False, "content": False}
        self._out: dict = {}

    # -- public ------------------------------------------------------------------------------

    def prime(self, prompt_tail: str):
        """Bring the parser up to the end of the prompt: the text after its last <|start|> (usually
        "<|start|>assistant", or a message being continued). Nothing is emitted."""
        self.priming = True
        try:
            for kind, s, _ in split_events(prompt_tail, control_re = self.fmt.control_re):
                self._event(kind, s, False)
        finally:
            self.priming = False
            self.raw_pending = ""
            self._out = {}

    def feed(self, text: str, ids = None, pieces: list[str] | None = None,
             injected: list[bool] | None = None) -> dict:
        """One emitted chunk: its text, its token ids, if available each token's piece, and which of
        its tokens an injection forced."""
        if ids is not None and not isinstance(ids, list):
            ids = [int(i) for i in ids]
        for kind, s, inj in split_events(text, ids, self.control_ids if ids is not None else None, pieces,
                                         injected, self.fmt.control_re):
            self._event(kind, s, inj)
        return self._take()

    def flush(self, eos_token: str | None = None) -> dict:
        """End of the generation. eos_token: the stop token's text (<|return|>, <|call|>, <|eot|>)."""
        self.eos_token = eos_token
        if self.state == "header":
            # Cut inside a header (max_tokens): not a message yet, dropped. Except text with no
            # header structure at all (a model ignoring the format): that is content
            stripped = self.raw_pending.strip()
            if self.raw and self.raw_pending:
                self._emit("content", self.raw_pending)
            elif not any(c in self.header for c in self.fmt.header_controls) and \
                    _RECIPIENT_PARTIAL_RE.search(self.header) is None and stripped and \
                    not stripped.startswith(START) and not "to=".startswith(stripped):
                self.boundary["content"] = True
                self._emit("content", self.raw_pending)
            self._reset_header()
            self.state = "expect"
        elif self.state == "body":
            self._close()
            self.state = "expect"
        self.inject_pending = False
        return self._take()

    @property
    def in_reasoning(self) -> bool:
        """Inside a reasoning message body (the reasoning proper, not a built-in tool call)."""
        return self.state == "body" and self.route == "reasoning" and self.reasoning_proper

    @property
    def in_reasoning_header(self) -> bool:
        if self.state != "header":
            return False
        recipient, channel = parse_header(self.header)
        return self.fmt.route(recipient, channel, None)[0] == "reasoning" and \
            (recipient is not None or channel is not None)

    @property
    def may_reason(self) -> bool:
        """In a header that can still become a reasoning message: a request to end the reasoning
        waits for its body."""
        return self.state == "header" and self.fmt.may_reason_header(self.header)

    def can_inject(self) -> bool:
        """Whether the format's budget_end can be injected now: only in a reasoning body, once."""
        return self.in_reasoning and not self.inject_pending

    def mark_injected(self, tracked: bool = False):
        """The budget end was queued; its tokens are still to come. A tool call that opens before
        they land is held (returned only if the job ends at the call's stop token). tracked: the
        caller passes feed(injected=...) and calls injection_done() once every injected token came;
        injected tokens that land in an answer the model already opened are then dropped, so the
        answer goes on as one message. Untracked, the pending state ends at the next answer header."""
        self.inject_pending = True
        self.inject_tracked = tracked

    def injection_done(self):
        self.inject_pending = False

    @property
    def made_calls(self) -> bool:
        return self.calls > 0

    # -- internals ---------------------------------------------------------------------------

    def _take(self) -> dict:
        out, self._out = self._out, {}
        return {k: v for k, v in out.items() if v}

    def _emit(self, field: str, text: str):
        if self.priming or not text:
            return
        if self.boundary[field] and self.written[field]:
            text = SEPARATOR + text
        self.boundary[field] = False
        self.written[field] = True
        self._out[field] = self._out.get(field, "") + text

    def _emit_call(self, entry: dict):
        if self.priming:
            return
        calls = self._out.setdefault("tool_calls", [])
        if "id" not in entry and calls and calls[-1]["index"] == entry["index"]:
            calls[-1]["function"]["arguments"] += entry["function"]["arguments"]
        else:
            calls.append(entry)

    def _field(self, route: str) -> str:
        if self.raw and route != "tool":
            return "content"
        return "reasoning_content" if route == "reasoning" else "content"

    def _reset_header(self):
        self.header = ""
        self.raw_pending = ""

    def _start_header(self, header: str, raw: str):
        self.state = "header"
        self.header = header
        self.raw_pending = raw
        self.expect_ws = ""

    def _event(self, kind: str, s: str, injected: bool | None = False):
        f = self.fmt
        if self.inject_tracked and self.inject_pending and injected is False and \
                getattr(self, "_event_injected", None) is True:
            # The injected tokens are one contiguous run: a token of the model's right after them
            # (same chunk, which the caller could not split after a UTF-8 repair) ends the injection
            self.injection_done()
        self._event_injected = injected
        if injected and self.state == "body" and self.route == "content":
            # Injected end of reasoning that arrived after the model had moved on to its answer:
            # the answer is already open, so these tokens are dropped and it goes on as one message
            return
        if self.state == "expect":
            if kind == "ctrl":
                if s == START:
                    self._start_header("", START)
                elif s == f.implicit_header:
                    # A channel without <|start|>: an implicit assistant header
                    self._start_header("assistant" + s, s)
                elif self.raw:
                    self._emit("content", s)
                return
            if not s.strip():
                if self.raw:
                    self._emit("content", s)
                else:
                    self.expect_ws += s
                return
            # Text outside any message: content
            ws, self.expect_ws = self.expect_ws, ""
            self._open("content", None, None)
            self._emit("content", ws + s)
            return

        if self.state == "header":
            if kind == "text" or s in f.header_controls:
                self.header += s
                self.raw_pending += s
                if kind == "text" and len(self.header) > MAX_HEADER:
                    # Not a header after all: return it as content
                    raw = self.raw_pending
                    self._open("content", None, None)
                    self._emit("content", raw)
                return
            if s == MESSAGE:
                self._open_from_header()
                return
            if s == START:
                if self.raw and self.raw_pending:
                    self._emit("content", self.raw_pending)
                self._start_header("", START)
                return
            # A message or turn end inside a header: drop it
            if self.raw:
                self._emit("content", self.raw_pending + s)
            self._reset_header()
            self.state = "expect"
            return

        # body
        if kind == "ctrl" and (s in f.message_end or s in f.turn_end):
            self._close(end_token = s)
            self.state = "expect"
            return
        if kind == "ctrl" and s == START:
            self._close()
            self._start_header("", START)
            return
        if kind == "ctrl" and s == f.implicit_header:
            self._close()   # the next message without an end and <|start|>
            self._start_header("assistant" + s, s)
            return
        self._body_text(s)

    def _open_from_header(self):
        recipient, channel = parse_header(self.header)
        raw_header = self.raw_pending
        self._reset_header()
        kind, name = self.fmt.route(recipient, channel, self.declared)
        if kind == "content" and (channel == "final" or recipient == "user") and not self.inject_tracked:
            # Untracked injection: the first answer header is taken as the injected one
            self.inject_pending = False
        if kind in ("tool", "undeclared", "builtin") and self.history:
            self._open("drop", channel, recipient)
        elif kind == "tool" and not self.priming:
            if self.calls and not self.parallel:
                self._open("drop", channel, recipient)
            elif self.inject_pending:
                self._open("held_tool", channel, recipient, name = name, raw_header = raw_header)
            else:
                self._open("tool", channel, recipient, name = name, raw_header = raw_header)
        elif kind in ("tool", "undeclared"):
            self._open("content", channel, recipient)
            self._emit("content", raw_header + MESSAGE)
        elif kind == "builtin":
            # A built-in tool (python, browser.*): not run here. Its body (the code or query) is
            # part of the reasoning; the header is not, so no markup reaches the field
            self.builtin_calls.append(recipient)
            self._open("reasoning", channel, recipient)
            if self.raw:
                self._emit("content", raw_header + MESSAGE)
        else:
            self._open(kind, channel, recipient)
            self.reasoning_proper = kind == "reasoning"
            if self.raw:
                self._emit("content", raw_header + MESSAGE)

    def _open(self, route: str, channel: str | None, recipient: str | None,
              name: str | None = None, raw_header: str = ""):
        self.state = "body"
        self.route = route
        self.channel = channel
        self.recipient = recipient
        self.reasoning_proper = False
        self.expect_ws = ""
        if route in ("reasoning", "content") and not self.raw:
            self.boundary[self._field(route)] = True
        if route == "held_tool":
            self.call = {"name": name, "raw_header": raw_header}
            self.body = ""
        if route == "tool":
            self.call = {"index": self.calls, "id": f"call_{uuid.uuid4().hex[:24]}", "name": name,
                         "raw_header": raw_header}
            self.calls += 1
            self.body = ""
            if self.stream and self.fmt.stream_args:
                self._emit_call({"index": self.call["index"], "id": self.call["id"], "type": "function",
                                 "function": {"name": name, "arguments": ""}})

    def _body_text(self, s: str):
        if self.route == "held_tool":
            self.body += s
        elif self.route == "tool":
            self.body += s
            if self.stream and self.fmt.stream_args:
                self._emit_call({"index": self.call["index"], "function": {"arguments": s}})
        elif self.route != "drop":
            self._emit(self._field(self.route), s)

    def _close(self, end_token: str | None = None):
        if self.route == "held_tool":
            # Opened while an injection was pending. Cut by the injected message end: discarded. The
            # job ended at the call's stop token before the injection landed: a complete call. Only an
            # end known to be the model's (injected False) counts as its own; an unknown provenance
            # (None, see split_events) counts as injected, so a call the injection cut is never returned
            call, body = self.call, self.body
            self.call, self.body = None, ""
            own_end = end_token is not None and self.inject_tracked and \
                getattr(self, "_event_injected", None) is False and \
                end_token in (self.fmt.message_end | self.fmt.call_end)
            if (end_token is None and self.eos_token in self.fmt.call_end) or own_end:
                self.call = {"index": self.calls, "id": f"call_{uuid.uuid4().hex[:24]}",
                             "name": call["name"], "raw_header": call["raw_header"]}
                self.calls += 1
                self.body = body
                stream, self.stream = self.stream, False
                try:
                    self._close_call(end_token)
                finally:
                    self.stream = stream
        elif self.route == "tool":
            self._close_call(end_token)
        elif self.raw and end_token is not None and self.route != "drop":
            self._emit("content", end_token)
        self.route = None
        self.channel = None
        self.recipient = None
        self.reasoning_proper = False

    def _close_call(self, end_token: str | None = None):
        call, self.call = self.call, None
        body, self.body = self.body, ""
        if self.stream and self.fmt.stream_args:
            return          # already sent as it was written
        cut = end_token is None and self.eos_token not in self.fmt.call_end
        parsed = None if (cut and self.fmt.complete_calls_only) else self.fmt.parse_call(call["name"], body, self.schema)
        if parsed and self.declared is not None:
            parsed = [(n, a) for n, a in parsed if n in self.declared]
        if not parsed:
            # Does not parse: give the message back as content, and the call slot back
            self.calls -= 1
            self.boundary["content"] = not self.raw
            self._emit("content", call["raw_header"] + MESSAGE + body)
            return
        if not self.parallel:
            parsed = parsed[:1]
        for k, (name, args) in enumerate(parsed):
            index, cid = call["index"], call["id"]
            if k:
                index, cid = self.calls, f"call_{uuid.uuid4().hex[:24]}"
                self.calls += 1
            self._emit_call({"index": index, "id": cid, "type": "function",
                             "function": {"name": name, "arguments": json.dumps(args, ensure_ascii = False)}})


HarmonyParser = MessageParser


def parse_history(text: str, fmt: MessageFormat = HARMONY) -> tuple[str, str]:
    """(reasoning, content) of an assistant message stored with its raw output, as clients that keep
    the raw text send it back. Recipient messages (tool calls) are dropped: the client's tool_calls
    field carries those. Text that is not raw output as a whole (MessageFormat.looks_like) comes
    back unchanged, as content. Never raises."""
    if not fmt.looks_like(text):
        return "", text
    p = MessageParser(history = True, fmt = fmt)
    prompt = _history_prompt(text.lstrip(), fmt)
    if prompt:
        # Stored without the "<|start|>assistant" the prompt supplied
        p.prime(prompt)
    out = p.feed(text)
    rest = p.flush()
    reasoning = out.get("reasoning_content", "") + rest.get("reasoning_content", "")
    content = out.get("content", "") + rest.get("content", "")
    return reasoning, content
