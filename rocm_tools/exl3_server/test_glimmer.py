#!/usr/bin/env python3
"""Tests for the Muse-Glimmer format in harmony.py (L-037). No GPU, model, torch or pytest needed:
python test_glimmer.py

Output is fed as the job emits it: (text, token ids, pieces) chunks cut at token boundaries, from a
fake vocabulary with Muse-Glimmer's control ids and ordinary pieces. Every grouping of 1..n tokens
per chunk must give the same result."""

import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harmony as H
from harmony import EOM, EOT, GLIMMER, HARMONY, MESSAGE, START, MessageParser, detect, detect_format, parse_history

IDS = {START: 200022, MESSAGE: 200023, EOM: 200007, EOT: 200008}
CONTROL_IDS = {v: k for k, v in IDS.items()}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
             "city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"},
             "tags": {"type": "array"}}}}},
         {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}]
PROMPT = START + "assistant"

_counter = itertools.count()
H.uuid.uuid4 = lambda: type("U", (), {"hex": f"{next(_counter):032x}"})()


def toks(*parts):
    out = []
    for part in parts:
        if isinstance(part, list):
            out += [(p, 1000 + len(out)) for p in part]
        elif part in IDS:
            out.append((part, IDS[part]))
        else:
            piece = ""
            for ch in part:
                if piece and (ch in ' \n<>"=' or piece[-1] in '<>"='):
                    out.append((piece, 1000 + len(out)))
                    piece = ""
                piece += ch
            if piece:
                out.append((piece, 1000 + len(out)))
    return out


def run(tokens, eos = EOT, prime = PROMPT, pieces = True, **kw) -> dict:
    results = []
    for size in range(1, len(tokens) + 1):
        p = MessageParser(CONTROL_IDS, fmt = GLIMMER, **kw)
        if prime is not None:
            p.prime(prime)
        acc = {}
        for i in range(0, len(tokens), size):
            group = tokens[i:i + size]
            d = p.feed("".join(t for t, _ in group), [i for _, i in group], [t for t, _ in group] if pieces else None)
            _acc(acc, d)
        _acc(acc, p.flush(eos))
        acc["_calls"] = p.calls
        results.append(json.dumps(acc, sort_keys = True))
    assert len(set(results)) == 1, f"chunking changed the result: {set(results)}"
    return json.loads(results[0])


def _acc(acc, d):
    for k in ("reasoning_content", "content"):
        if k in d:
            acc[k] = acc.get(k, "") + d[k]
    for c in d.get("tool_calls", []):
        acc.setdefault("tool_calls", []).append({"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])})


def atem(name, **params):
    body = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params.items())
    return f'<atem:function_calls>\n<atem:invoke name="{name}">\n{body}</atem:invoke>\n</atem:function_calls>'


# -- answers --------------------------------------------------------------------------------------

def test_reasoning_then_answer():
    r = run(toks(" to=self", MESSAGE, "We need Paris.", EOM, START, "assistant to=user", MESSAGE, "Paris"))
    assert r == {"reasoning_content": "We need Paris.", "content": "Paris", "_calls": 0}, r


def test_answer_without_recipient_and_bodies_byte_exact():
    body = "  two\n\nlines \n"
    r = run(toks(MESSAGE, body))
    assert r["content"] == body, r


def test_two_reasoning_messages_separated():
    r = run(toks(" to=self", MESSAGE, "a", EOM, START, "assistant to=self", MESSAGE, "b", EOM, START,
                 "assistant to=user", MESSAGE, "c"))
    assert r["reasoning_content"] == "a\n\nb" and r["content"] == "c", r


# -- tool calls -----------------------------------------------------------------------------------

def test_tool_call_typed_by_schema():
    body = atem("get_weather", city = "007", days = "3", metric = "true", tags = '["a", "b"]')
    for stream in (False, True):
        r = run(toks(" to=self", MESSAGE, "Need weather.", EOM, START, "assistant to=get_weather", MESSAGE, body),
                tools = TOOLS, stream = stream)
        assert r["reasoning_content"] == "Need weather." and "content" not in r, r
        assert r["tool_calls"] == [{"name": "get_weather", "arguments": {"city": "007", "days": 3, "metric": True,
                                                                         "tags": ["a", "b"]}}], r


def test_nullable_string_parameter_stays_a_string():
    # Audit A3 (2026-11-11): "12345" for ["string", "null"] used to come back as the number 12345
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {
        "id": {"type": ["string", "null"]}, "ref": {"type": ["string", "null"]}, "n": {"type": ["integer", "null"]}}}}}]
    r = run(toks(" to=lookup", MESSAGE, atem("lookup", id = "12345", ref = "null", n = "7")), tools = tools)
    assert r["tool_calls"] == [{"name": "lookup", "arguments": {"id": "12345", "ref": None, "n": 7}}], r


def test_untyped_parameter_parses_as_json_when_it_can():
    body = atem("get_time", zone = "-3", label = "local time")
    r = run(toks(" to=get_time", MESSAGE, body), tools = TOOLS)
    assert r["tool_calls"] == [{"name": "get_time", "arguments": {"zone": -3, "label": "local time"}}], r


def test_two_invokes_and_parallel_false():
    body = ('<atem:function_calls>\n<atem:invoke name="get_time">\n</atem:invoke>\n'
            '<atem:invoke name="get_weather">\n<atem:parameter name="city">Rio</atem:parameter>\n</atem:invoke>\n'
            '</atem:function_calls>')
    r = run(toks(" to=get_time", MESSAGE, body), tools = TOOLS)
    assert [c["name"] for c in r["tool_calls"]] == ["get_time", "get_weather"] and r["_calls"] == 2, r
    r = run(toks(" to=get_time", MESSAGE, body), tools = TOOLS, parallel = False)
    assert [c["name"] for c in r["tool_calls"]] == ["get_time"], r


def test_unclosed_invoke_counts_only_at_the_turn_end():
    body = '<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Lisboa</atem:parameter>'
    t = toks(" to=self", MESSAGE, "x", EOM, START, "assistant to=get_weather", MESSAGE, body)
    # The model ended its turn: a sloppy but complete call
    r = run(t, eos = EOT, tools = TOOLS)
    assert r["tool_calls"] == [{"name": "get_weather", "arguments": {"city": "Lisboa"}}], r
    # Cut by max_tokens (a parameter may be missing): returned as content, never as a call
    cut = '<atem:function_calls><atem:invoke name="get_weather"><atem:parameter name="city">Lis'
    r = run(toks(" to=get_weather", MESSAGE, cut), eos = "max_new_tokens", tools = TOOLS)
    assert "tool_calls" not in r and r["_calls"] == 0 and r["content"].endswith(cut), r


def test_namespaced_recipient_and_trimmed_history():
    # The system prompt lists recipients as "tool.*" and shows to=tool.function: the invoke decides
    for rec in ("get_weather.get_weather", "functions.get_weather", "get_weather.*"):
        r = run(toks(" to=" + rec, MESSAGE, atem("get_weather", city = "Rio")), tools = TOOLS)
        assert r["tool_calls"] == [{"name": "get_weather", "arguments": {"city": "Rio"}}], (rec, r)
    # A stored history trimmed of its leading space
    assert parse_history("to=self" + MESSAGE + "R" + EOM + START + "assistant to=user" + MESSAGE + "A", GLIMMER) == ("R", "A")


def test_held_call_closed_by_the_models_own_end_is_kept():
    # Tracked injection pending; the model (ahead of the server) wrote call A <|eom|> then call B and
    # stopped at <|eot|> before the injection landed: both calls are returned
    p = MessageParser(CONTROL_IDS, tools = TOOLS, fmt = GLIMMER)
    p.prime(PROMPT + " to=self" + MESSAGE)
    p.feed("x", [1], ["x"])
    p.mark_injected(tracked = True)
    acc = {}
    for piece, i in ((EOM, IDS[EOM]), (START, IDS[START]), ("assistant to=get_time", 2), (MESSAGE, IDS[MESSAGE]),
                     (atem("get_time"), 3), (EOM, IDS[EOM]), (START, IDS[START]), ("assistant to=get_weather", 4),
                     (MESSAGE, IDS[MESSAGE]), (atem("get_weather", city = "B"), 5)):
        _acc(acc, p.feed(piece, [i], [piece], [False]))
    _acc(acc, p.flush(EOT))
    assert [c["name"] for c in acc["tool_calls"]] == ["get_time", "get_weather"], acc


def test_cut_header_leaks_no_markup():
    for t in (toks(START, "assistant"), toks(" to"), toks(" to=")):
        r = run(t, eos = "max_new_tokens")
        assert "content" not in r, (t, r)


def test_undeclared_inactive_or_unparsable_call_is_content():
    body = atem("delete_all")
    for tools in (TOOLS, None):
        r = run(toks(" to=delete_all", MESSAGE, body), tools = tools)
        assert "tool_calls" not in r and r["content"] == " to=delete_all" + MESSAGE + body, r
    r = run(toks(" to=get_time", MESSAGE, "no invoke here"), tools = TOOLS)
    assert "tool_calls" not in r and r["_calls"] == 0 and r["content"].endswith("no invoke here"), r


# -- robustness, raw mode -------------------------------------------------------------------------

def test_literal_markup_is_text():
    t = toks(" to=user", MESSAGE, "Glimmer ends messages with ", ["<|", "eom", "|>"], " and ", ["<|", "eot", "|>"], ".")
    # Exact at every chunking with the pieces (the server passes them)
    r = run(t)
    assert r["content"] == "Glimmer ends messages with <|eom|> and <|eot|>.", r


def test_raw_mode_verbatim_calls_still_parsed():
    parts = [" to=self", MESSAGE, "think", EOM, START, "assistant to=user", MESSAGE, "ans"]
    r = run(toks(*parts), raw = True)
    assert r == {"content": "".join(parts), "_calls": 0}, r
    r = run(toks(" to=self", MESSAGE, "think", EOM, START, "assistant to=get_time", MESSAGE, atem("get_time")),
            raw = True, tools = TOOLS)
    assert r["content"] == " to=self" + MESSAGE + "think" + EOM and r["tool_calls"][0]["name"] == "get_time", r


def test_plain_text_without_header_is_content():
    r = run(toks("Hello world"))
    assert r["content"] == "Hello world", r


# -- reasoning end injection ------------------------------------------------------------------------

def test_injection_window_and_tracked_drop():
    p = MessageParser(CONTROL_IDS, tools = TOOLS, fmt = GLIMMER)
    p.prime(PROMPT)
    assert p.may_reason and not p.can_inject()                # "assistant": may still become to=self
    p.feed(" to=se", [1], [" to=se"])
    assert p.may_reason
    p.feed("lf", [2], ["lf"])
    assert p.in_reasoning_header
    p.feed(MESSAGE + "think", [IDS[MESSAGE], 3], [MESSAGE, "think"])
    assert p.can_inject()
    p.mark_injected(tracked = True)
    acc = {}
    own = [(EOM, IDS[EOM], False), (START, IDS[START], False), ("assistant to=user", 4, False),
           (MESSAGE, IDS[MESSAGE], False), ("Paris", 5, False)]
    inj = [(EOM, IDS[EOM], True), (START, IDS[START], True), ("assistant to=user", 6, True), (MESSAGE, IDS[MESSAGE], True)]
    for piece, i, f in own + inj + [(" it is.", 7, False)]:
        _acc(acc, p.feed(piece, [i], [piece], [f]))
    p.injection_done()
    _acc(acc, p.flush(EOT))
    assert acc == {"content": "Paris it is."}, acc
    q = MessageParser(CONTROL_IDS, fmt = GLIMMER)
    q.prime(PROMPT)
    q.feed(" to=user", [1], [" to=user"])
    assert not q.may_reason
    assert GLIMMER.budget_end == EOM + START + "assistant to=user" + MESSAGE


def _held_call_then(text, ids, pieces, injected, body):
    """A call the model opened while the injection was pending (held), then one chunk."""
    p = MessageParser(CONTROL_IDS, tools = TOOLS, fmt = GLIMMER)
    p.prime(PROMPT + " to=self" + MESSAGE)
    p.feed("x", [1], ["x"])
    p.mark_injected(tracked = True)
    acc = {}
    _acc(acc, p.feed(EOM + START + "assistant to=get_weather" + MESSAGE + body))
    _acc(acc, p.feed(text, ids, pieces, injected))
    _acc(acc, p.flush(EOT))
    return acc


def test_utf8_repair_keeps_injected_provenance():
    """Audit A1 (2026-11-11): the model is cut inside a 4-byte character (an emoji) by the injected
    <|eom|>. The job's UTF-8 repair decodes the two lone bytes as one U+FFFD, so the pieces no longer
    add up to the text; the injected mark must survive that fallback, or the cut call is returned."""
    pieces, ids = ["\ufffd", "\ufffd", EOM], [183, 253, IDS[EOM]]
    repaired = "\ufffd" + EOM
    for body in ('<atem:invoke name="get_weather"><atem:parameter name="city">Lisboa ',
                 '<atem:invoke name="get_weather"><atem:parameter name="city">Lisboa</atem:parameter>'):
        for text in ("".join(pieces), repaired):
            acc = _held_call_then(text, ids, pieces, [False, False, True], body)
            assert "tool_calls" not in acc, (body, text, acc)
        # Marks that cannot be lined up with the ids: unknown provenance, never the model's own end
        for text in ("".join(pieces), repaired):
            assert "tool_calls" not in _held_call_then(text, ids, pieces, [True], body)
    # The model's own <|eom|> in a repaired chunk still completes the held call
    body = '<atem:invoke name="get_weather"><atem:parameter name="city">Lisboa</atem:parameter></atem:invoke> '
    acc = _held_call_then(repaired, ids, pieces, [False, False, False], body)
    assert acc["tool_calls"] == [{"name": "get_weather", "arguments": {"city": "Lisboa"}}], acc


def test_utf8_repair_injection_landing_in_the_answer():
    """The injected end lands in an answer the model already opened, in one repaired chunk together
    with the model's next tokens: dropped as with exact pieces (no blank-line break), and the
    injection ends at the model's first token after it."""
    p = MessageParser(CONTROL_IDS, fmt = GLIMMER)
    p.prime(PROMPT + " to=self" + MESSAGE)
    p.feed("x", [1], ["x"])
    p.mark_injected(tracked = True)
    acc = {}
    _acc(acc, p.feed(EOM + START + "assistant to=user" + MESSAGE + "Paris ",
                     [IDS[EOM], IDS[START], 2, IDS[MESSAGE], 3], [EOM, START, "assistant to=user", MESSAGE, "Paris "],
                     [False] * 5))
    ids = [183, 253, IDS[EOM], IDS[START], 4, IDS[MESSAGE], 5]
    pieces = ["\ufffd", "\ufffd", EOM, START, "assistant to=user", MESSAGE, " ok"]
    text = "\ufffd" + EOM + START + "assistant to=user" + MESSAGE + " ok"
    _acc(acc, p.feed(text, ids, pieces, [False, False, True, True, True, True, False]))
    assert not p.inject_pending
    _acc(acc, p.flush(EOT))
    assert acc == {"content": "Paris \ufffd ok"}, acc


def test_split_events_fallback_marks():
    ids = [183, 253, IDS[EOM], IDS[START], 4, IDS[MESSAGE], 5]
    pieces = ["\ufffd", "\ufffd", EOM, START, "assistant to=user", MESSAGE, "ok"]
    text = "\ufffd" + EOM + START + "assistant to=user" + MESSAGE + "ok"
    ev = H.split_events(text, ids, CONTROL_IDS, pieces, [False, False, True, True, True, True, False],
                        GLIMMER.control_re)
    assert ev == [("text", "\ufffd", False), ("ctrl", EOM, True), ("ctrl", START, True),
                  ("text", "assistant to=user", True), ("ctrl", MESSAGE, True), ("text", "ok", False)], ev
    ev = H.split_events(text, ids, CONTROL_IDS, pieces, [True], GLIMMER.control_re)
    assert [e[2] for e in ev if e[0] == "ctrl"] == [None, None, None], ev
    assert [e[2] for e in H.split_events(text, ids, CONTROL_IDS, pieces, None, GLIMMER.control_re)] == [False] * 6


def test_prime_continue_answer_and_reasoning():
    r = run(toks(" world."), prime = PROMPT + " to=user" + MESSAGE + "Hello")
    assert r == {"content": " world.", "_calls": 0}, r
    r = run(toks(" more", EOM, START, "assistant to=user", MESSAGE, "ok"), prime = PROMPT + " to=self" + MESSAGE + "Plan")
    assert r["reasoning_content"] == " more" and r["content"] == "ok", r


# -- history, detection ---------------------------------------------------------------------------

def test_parse_history():
    raw = " to=self" + MESSAGE + "R" + EOM + START + "assistant to=user" + MESSAGE + "A"
    assert parse_history(raw, GLIMMER) == ("R", "A")
    assert parse_history(START + "assistant" + raw, GLIMMER) == ("R", "A")
    call = raw + EOM + START + "assistant to=get_time" + MESSAGE + atem("get_time")
    assert parse_history(call, GLIMMER) == ("R", "A")
    mention = "Glimmer uses <|eom|> between messages."
    assert parse_history(mention, GLIMMER) == ("", mention)
    assert parse_history("plain", GLIMMER) == ("", "plain")


def test_detect():
    muse_template = "<|start|>assistant to=self<|message|>{{ x }}<|eom|>"
    assert detect(IDS.get, muse_template, GLIMMER) == CONTROL_IDS
    assert detect(IDS.get, muse_template, HARMONY) is None
    fmt, ids = detect_format(IDS.get, muse_template)
    assert fmt is GLIMMER and ids == CONTROL_IDS
    harmony_ids = {START: 200006, "<|end|>": 200007, MESSAGE: 200008, "<|channel|>": 200005,
                   "<|constrain|>": 200003, "<|return|>": 200002, "<|call|>": 200012}
    fmt, _ = detect_format(harmony_ids.get, "<|start|>assistant<|channel|>final<|message|>")
    assert fmt is HARMONY
    assert detect_format({"<|im_start|>": 1}.get, "<|im_start|>assistant") == (None, None)


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok   {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
