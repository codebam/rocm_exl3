"""
Tool call extraction for chat completions (OpenAI tool_calls from model output).

Models are told about tools by their chat template (the request's "tools" go to it) and answer
with tool calls inside <tool_call>...</tool_call>. Two bodies are understood:

- Qwen3-Coder / Qwen3.5+ XML (what the Qwen3.8 template asks for):
      <tool_call>
      <function=get_weather>
      <parameter=city>
      Lisboa
      </parameter>
      </function>
      </tool_call>
  Parameter values are text; they are converted to the JSON type the tool's schema declares
  (string values stay verbatim, other types are parsed as JSON), like vLLM's qwen3_coder parser.

- Hermes JSON (Qwen2.5 / Qwen3): <tool_call>{"name": ..., "arguments": {...}}</tool_call>

ToolCallParser works incrementally on the content stream (after reasoning was split off):
text before a call stays content, each complete call becomes one OpenAI tool_calls entry, and
anything that does not parse is passed through as content rather than lost. In stream mode an
XML call goes out as it is written, like llama-server: the id and name once <function=...> is
complete, then the arguments JSON in pieces (string values as they are generated, typed values
when their </parameter> arrives), so a client sees a long write_file being written.
"""

import json
import re
import uuid

OPEN_TAG = "<tool_call>"
CLOSE_TAG = "</tool_call>"

FUNCTION_OPEN = "<function="
PARAM_OPEN = "<parameter="
PARAM_CLOSE = "</parameter>"
FUNCTION_CLOSE = "</function>"
_FUNCTION_RE = re.compile(r"<function=([^>\n]+)>(.*?)</function>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>(.*?)</parameter>", re.S)


def _partial_suffix(buf: str, tag: str) -> int:
    """Length of the longest suffix of buf that is a proper prefix of tag."""
    for n in range(min(len(buf), len(tag) - 1), 0, -1):
        if tag.startswith(buf[-n:]):
            return n
    return 0


def _is_text(types: set[str]) -> bool:
    """Whether _convert keeps a parameter verbatim (so its value can stream as a JSON string)."""
    return not types or types == {"string"}


def _schema_types(tools: list[dict] | None) -> dict[str, dict[str, set[str]]]:
    """function name -> parameter name -> declared JSON types."""
    out = {}
    for tool in tools or []:
        fn = tool.get("function", tool) if isinstance(tool, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            continue
        props = (fn.get("parameters") or {}).get("properties") or {}
        types = {}
        for pname, pschema in props.items():
            t = pschema.get("type") if isinstance(pschema, dict) else None
            if isinstance(t, str):
                types[pname] = {t}
            elif isinstance(t, list):
                types[pname] = {x for x in t if isinstance(x, str)}
            elif isinstance(pschema, dict) and any(k in pschema for k in ("anyOf", "oneOf")):
                alts = pschema.get("anyOf") or pschema.get("oneOf") or []
                types[pname] = {a.get("type") for a in alts if isinstance(a, dict) and isinstance(a.get("type"), str)}
            else:
                types[pname] = set()
        out[fn["name"]] = types
    return out


_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),     # bool is an int in Python
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
}


def _fits(v, types: set[str]) -> bool:
    """Whether v is one of the declared JSON types (a type name not known here accepts anything)."""
    return any(_TYPE_CHECKS.get(t, lambda _: True)(v) for t in types)


def _convert(value: str, types: set[str]):
    """A parameter's text as the JSON value its schema declares. Strings (and parameters with no
    declared type) stay verbatim; other types parse as JSON, falling back to the text.

    When string is one of several declared types (["string", "null"], anyOf), the text becomes
    another type only when its JSON is a value of a declared non-string type (12345 for
    ["string", "integer"], null for ["string", "null"]); otherwise it stays verbatim, so "12345" for
    ["string", "null"] stays a string (audit A3, 2026-11-11: it used to become a number). The loose
    spellings True/False/None are accepted only when string is not declared. Without string among the
    types the parsed value is returned as before, even when it fits none of them."""
    if not types or types == {"string"}:
        return value
    s = value.strip()
    if "string" in types:
        try:
            parsed = json.loads(s)
        except (json.JSONDecodeError, ValueError):
            return value
        if "integer" in types and isinstance(parsed, float) and parsed.is_integer() and "number" not in types:
            parsed = int(parsed)
        return parsed if not isinstance(parsed, str) and _fits(parsed, types - {"string"}) else value
    if "boolean" in types and s.lower() in ("true", "false"):
        return s.lower() == "true"
    if "null" in types and s.lower() in ("null", "none"):
        return None
    try:
        parsed = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return value
    if isinstance(parsed, str):
        return value
    if "integer" in types and isinstance(parsed, float) and parsed.is_integer() and "number" not in types:
        return int(parsed)
    return parsed


def parse_call(body: str, schema: dict[str, dict[str, set[str]]]) -> tuple[str, dict] | None:
    """(name, arguments) of one <tool_call> body, or None if it does not parse."""
    s = body.strip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except (json.JSONDecodeError, ValueError):
            return None
        name, args = obj.get("name"), obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, ValueError):
                return None
        if not isinstance(name, str) or not isinstance(args, dict):
            return None
        return name, args
    m = _FUNCTION_RE.fullmatch(s) or _FUNCTION_RE.search(s)
    if m is None:
        # A body cut short by the stop token can miss its </function>
        m2 = re.fullmatch(r"<function=([^>\n]+)>(.*)", s, re.S)
        if m2 is None:
            return None
        name, inner = m2.group(1).strip(), m2.group(2)
    else:
        name, inner = m.group(1).strip(), m.group(2)
    types = schema.get(name, {})
    args = {}
    for pm in _PARAM_RE.finditer(inner):
        pname, value = pm.group(1).strip(), pm.group(2)
        # The template wraps each value in one newline on either side
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        args[pname] = _convert(value, types.get(pname, set()))
    return name, args


class ToolCallParser:
    """
    Incremental extractor. feed(text) / flush() return delta fields: "content" for plain text
    and "tool_calls" (OpenAI delta form, one complete call per entry) for each call that closed.
    Text that may still turn into <tool_call> is held back, as is whitespace that may turn out
    to separate the content from a call, so the result does not depend on chunking. With
    parallel=False only the first call is returned; later ones are dropped.
    """

    def __init__(self, tools: list[dict] | None, parallel: bool = True, stream: bool = False):
        self.schema = _schema_types(tools)
        self.parallel = parallel
        self.stream = stream
        self.buf = ""
        self.in_call = False
        self.calls = 0
        self._reset_call()

    def _reset_call(self):
        # Stream mode, per call: "undecided" until the body shows whether it is an XML call that
        # can stream; "off" (parsed whole at the close tag); "fn" between parameters; "param"
        # inside a value; "done" after </function>. pos is how much of the body was consumed.
        self.s_state = "undecided"
        self.s_pos = 0
        self.s_index = 0
        self.s_name = ""
        self.s_params = 0
        self.s_param_text = False
        self.s_param_start = 0
        self.s_lead = False

    def _stream(self, end: int, final: bool) -> list[dict]:
        """Advance the streamed call over buf[:end] (the body seen so far, minus a possible
        partial close tag). final closes whatever is open: the call ended at end."""
        b, out = self.buf, []
        def args(text: str):
            if out and "id" not in out[-1]:
                out[-1]["function"]["arguments"] += text
            else:
                out.append({"index": self.s_index, "function": {"arguments": text}})
        while True:
            st = self.s_state
            if st == "undecided":
                lead = len(b[:end]) - len(b[:end].lstrip())
                head = b[lead:end]
                if not head:
                    return out
                if not head.startswith(FUNCTION_OPEN):
                    if FUNCTION_OPEN.startswith(head) and not final:
                        return out
                    self.s_state = "off"
                    return out
                close = head.find(">", len(FUNCTION_OPEN))
                if close < 0:
                    if "\n" in head or final:
                        self.s_state = "off"
                    return out
                name = head[len(FUNCTION_OPEN):close].strip()
                if not name or "\n" in head[:close] or (self.calls and not self.parallel):
                    self.s_state = "off"
                    return out
                self.s_name, self.s_index, self.s_state = name, self.calls, "fn"
                self.s_pos = lead + close + 1
                self.calls += 1
                out.append({"index": self.s_index, "id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                            "function": {"name": name, "arguments": ""}})
            elif st == "fn":
                rest = b[self.s_pos:end]
                p, f = rest.find(PARAM_OPEN), rest.find(FUNCTION_CLOSE)
                if f >= 0 and (p < 0 or f < p):
                    args("{" if not self.s_params else "")
                    args("}")
                    self.s_state, self.s_pos = "done", end
                    continue
                if p >= 0:
                    close = rest.find(">", p + len(PARAM_OPEN))
                    if close >= 0 and "\n" not in rest[p:close]:
                        pname = rest[p + len(PARAM_OPEN):close].strip()
                        types = self.schema.get(self.s_name, {}).get(pname, set())
                        self.s_param_text = _is_text(types)
                        self.s_param_types = types
                        args(("{" if not self.s_params else ", ") + json.dumps(pname, ensure_ascii = False) + ": ")
                        if self.s_param_text:
                            args('"')
                        self.s_params += 1
                        self.s_state, self.s_pos = "param", self.s_pos + close + 1
                        self.s_param_start, self.s_lead = self.s_pos, False
                        continue
                    if close >= 0:      # newline inside the tag: not a parameter, skip past it
                        self.s_pos += p + len(PARAM_OPEN)
                        continue
                if final:
                    args("{" if not self.s_params else "")
                    args("}")
                    self.s_state, self.s_pos = "done", end
                    continue
                # Keep a possible partial tag; the rest between parameters is layout
                keep = max(_partial_suffix(rest, PARAM_OPEN), _partial_suffix(rest, FUNCTION_CLOSE))
                if p >= 0:
                    keep = len(rest) - p
                self.s_pos = end - keep
                return out
            elif st == "param":
                if not self.s_lead:
                    if self.s_pos >= end and not final:
                        return out
                    # The template wraps each value in one newline on either side
                    if b[self.s_pos:self.s_pos + 1] == "\n":
                        self.s_pos += 1
                    self.s_param_start, self.s_lead = self.s_pos, True
                rest = b[self.s_pos:end]
                c = rest.find(PARAM_CLOSE)
                if c >= 0 or final:
                    stop = self.s_pos + (c if c >= 0 else len(rest))
                    value = b[self.s_param_start:stop]
                    tail = b[self.s_pos:stop]
                    if value.endswith("\n"):
                        tail = tail[:-1] if tail.endswith("\n") else tail
                    if self.s_param_text:
                        args(json.dumps(tail, ensure_ascii = False)[1:-1] + '"')
                    else:
                        if value.endswith("\n"):
                            value = value[:-1]
                        args(json.dumps(_convert(value, self.s_param_types), ensure_ascii = False))
                    self.s_state = "fn"
                    self.s_pos = stop + (len(PARAM_CLOSE) if c >= 0 else 0)
                    continue
                if self.s_param_text:
                    hold = max(_partial_suffix(rest, "\n" + PARAM_CLOSE), _partial_suffix(rest, PARAM_CLOSE))
                    piece = rest[:len(rest) - hold]
                    if piece:
                        args(json.dumps(piece, ensure_ascii = False)[1:-1])
                        self.s_pos += len(piece)
                return out
            else:       # "off" or "done": nothing more streams for this call
                return out

    def _emit(self, body: str) -> tuple[dict | None, str]:
        """(tool_calls entry, fallback content) for one complete body."""
        parsed = parse_call(body, self.schema)
        if parsed is None:
            return None, OPEN_TAG + body + CLOSE_TAG
        if self.calls and not self.parallel:
            return None, ""
        name, args = parsed
        entry = {
            "index": self.calls,
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii = False)},
        }
        self.calls += 1
        return entry, ""

    def _close(self, end: int) -> tuple[list[dict], str]:
        """The call's body is buf[:end] and it is over: (tool_calls entries, fallback content)."""
        if self.stream and self.s_state != "off":
            entries = self._stream(end, True)
            if self.s_state != "off":
                self._reset_call()
                return entries, ""
        self._reset_call()
        entry, fallback = self._emit(self.buf[:end])
        return ([entry] if entry else []), fallback

    def feed(self, text: str) -> dict:
        self.buf += text
        content, calls = "", []
        while True:
            if self.in_call:
                i = self.buf.find(CLOSE_TAG)
                if i < 0:
                    if self.stream:
                        calls += self._stream(len(self.buf) - _partial_suffix(self.buf, CLOSE_TAG), False)
                    break
                entries, fallback = self._close(i)
                calls += entries
                content += fallback
                self.buf = self.buf[i + len(CLOSE_TAG):]
                self.in_call = False
                continue
            i = self.buf.find(OPEN_TAG)
            if i >= 0:
                before = self.buf[:i]
                # Whitespace between the answer and a call (or between calls) is template layout
                content += before.rstrip() if before.strip() else ""
                self.buf = self.buf[i + len(OPEN_TAG):]
                self.in_call = True
                continue
            hold = _partial_suffix(self.buf, OPEN_TAG)
            body = self.buf[:len(self.buf) - hold]
            hold += len(body) - len(body.rstrip())
            emit = self.buf[:len(self.buf) - hold]
            if self.calls and not emit.strip():
                emit = ""      # nothing but layout after a call
            content += emit
            self.buf = self.buf[len(self.buf) - hold:]
            break
        out = {"content": content} if content else {}
        if calls:
            out["tool_calls"] = calls
        return out

    def flush(self) -> dict:
        buf, self.buf = self.buf, ""
        if self.in_call:
            # Unterminated call (stopped at EOS): parse what is there, else return it as text
            self.in_call = False
            self.buf = buf
            entries, fallback = self._close(len(buf))
            self.buf = ""
            if entries:
                return {"tool_calls": entries}
            fallback = fallback[:-len(CLOSE_TAG)]
            return {"content": fallback} if fallback else {}
        if self.calls and not buf.strip():
            return {}
        return {"content": buf} if buf else {}

    @property
    def made_calls(self) -> bool:
        return self.calls > 0
