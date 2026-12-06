#!/usr/bin/env python3
"""Tests for harmony.py (output parsing, history parsing). No GPU, model, torch or pytest needed:
python test_harmony.py

Output is fed the way the job emits it: (text, token ids) chunks cut at token boundaries, from a
fake vocabulary with the gpt-oss control ids and ordinary pieces. Every grouping of 1..n tokens per
chunk must give the same result."""

import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harmony as H
from harmony import (BUDGET_END, CALL, CHANNEL, CONSTRAIN, END, MESSAGE, RETURN, START,
                     HarmonyParser, detect, parse_history)

IDS = {START: 200006, END: 200007, MESSAGE: 200008, CHANNEL: 200005, CONSTRAIN: 200003,
       RETURN: 200002, CALL: 200012}
CONTROL_IDS = {v: k for k, v in IDS.items()}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}]

_counter = itertools.count()
H.uuid.uuid4 = lambda: type("U", (), {"hex": f"{next(_counter):032x}"})()


def toks(*parts) -> list[tuple[str, int]]:
    """Token list: control strings become their id; other strings are split into ordinary tokens
    (words with their leading space, and punctuation), each with an ordinary id. A list part is
    taken as given pieces (to spell a control string with ordinary tokens)."""
    out = []
    for part in parts:
        if isinstance(part, list):
            out += [(p, 1000 + len(out)) for p in part]
        elif part in IDS:
            out.append((part, IDS[part]))
        else:
            piece = ""
            for ch in part:
                if piece and (ch in " \n{}\":,." or piece[-1] in "{}\":,."):
                    out.append((piece, 1000 + len(out)))
                    piece = ""
                piece += ch
            if piece:
                out.append((piece, 1000 + len(out)))
    return out


def accumulate(acc: dict, delta: dict):
    for k in ("reasoning_content", "content"):
        if k in delta:
            acc[k] = acc.get(k, "") + delta[k]
    for c in delta.get("tool_calls", []):
        calls = acc.setdefault("tool_calls", {})
        if "id" in c:
            calls[c["index"]] = {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
        else:
            calls[c["index"]]["arguments"] += c["function"]["arguments"]
    return acc


def run(tokens, eos = RETURN, prime = START + "assistant", pieces = True, sizes = None, **kw) -> dict:
    """Result for every chunk size 1..n, checked to agree; tool call arguments as parsed JSON.
    pieces=False feeds text and ids only (the fallback when a chunk's pieces do not add up to its
    text, after a UTF-8 repair)."""
    results = []
    for size in sizes or range(1, len(tokens) + 1):
        p = HarmonyParser(CONTROL_IDS, **kw)
        if prime is not None:
            p.prime(prime)
        acc = {}
        for i in range(0, len(tokens), size):
            group = tokens[i:i + size]
            accumulate(acc, p.feed("".join(t for t, _ in group), [i for _, i in group],
                                   [t for t, _ in group] if pieces else None))
        accumulate(acc, p.flush(eos))
        if "tool_calls" in acc:
            acc["tool_calls"] = [acc["tool_calls"][k] for k in sorted(acc["tool_calls"])]
        acc["_calls"] = p.calls
        results.append(json.dumps(acc, sort_keys = True))
    assert len(set(results)) == 1, f"chunking changed the result: {set(results)}"
    return json.loads(results[0])


# -- simple turns ---------------------------------------------------------------------------------

def test_analysis_then_final():
    r = run(toks(CHANNEL, "analysis", MESSAGE, "Need 17*23.", END, START, "assistant", CHANNEL, "final",
                 MESSAGE, "It is 391."))
    assert r["reasoning_content"] == "Need 17*23." and r["content"] == "It is 391.", r
    assert "tool_calls" not in r


def test_final_only_and_empty_final():
    assert run(toks(CHANNEL, "final", MESSAGE, "Hi."))["content"] == "Hi."
    r = run(toks(CHANNEL, "analysis", MESSAGE, "x", END, START, "assistant", CHANNEL, "final", MESSAGE))
    assert r == {"reasoning_content": "x", "_calls": 0}, r


def test_bodies_byte_exact():
    body = "  line one\n\n  indented\n"
    r = run(toks(CHANNEL, "analysis", MESSAGE, body, END, START, "assistant", CHANNEL, "final", MESSAGE, body))
    assert r["reasoning_content"] == body and r["content"] == body, r


def test_channel_without_start_and_text_after_end():
    # A message that opens with a bare <|channel|> after <|end|> is an assistant header
    r = run(toks(CHANNEL, "analysis", MESSAGE, "a", END, CHANNEL, "final", MESSAGE, "b"))
    assert r["reasoning_content"] == "a" and r["content"] == "b", r
    # Plain text after <|end|> is content, not lost
    r = run(toks(CHANNEL, "final", MESSAGE, "a", END, "\n", "tail"))
    assert r["content"] == "a\n\n\ntail", r


def test_two_messages_same_field_are_separated():
    r = run(toks(CHANNEL, "analysis", MESSAGE, "one", END, START, "assistant", CHANNEL, "analysis", MESSAGE, "two",
                 END, START, "assistant", CHANNEL, "final", MESSAGE, "x"))
    assert r["reasoning_content"] == "one\n\ntwo", r


def test_preamble_and_unknown_channel_are_content():
    r = run(toks(CHANNEL, "commentary", MESSAGE, "Plan: look it up.", END, START, "assistant",
                 CHANNEL, "weird", MESSAGE, "w"))
    assert r["content"] == "Plan: look it up.\n\nw", r


# -- tool calls -----------------------------------------------------------------------------------

def test_tool_call_role_slot_recipient():
    # The form the chat template renders: recipient before the channel, " json" content type
    t = toks(CHANNEL, "analysis", MESSAGE, "Need weather.", END, START, "assistant to=functions.get_weather",
             CHANNEL, "commentary json", MESSAGE, '{"city": "Lisboa"}')
    for stream in (False, True):
        r = run(t, eos = CALL, tools = TOOLS, stream = stream)
        assert r["reasoning_content"] == "Need weather.", r
        assert len(r["tool_calls"]) == 1 and r["tool_calls"][0]["name"] == "get_weather", r
        assert json.loads(r["tool_calls"][0]["arguments"]) == {"city": "Lisboa"}, r
        assert "content" not in r


def test_tool_call_channel_slot_recipient_constrain():
    # The cookbook form: recipient after the channel, <|constrain|>json (with and without a space)
    for ctype in ("json", " json"):
        t = toks(CHANNEL, "commentary to=functions.get_weather ", CONSTRAIN, ctype, MESSAGE, '{"city":"Porto"}')
        r = run(t, eos = CALL, tools = TOOLS)
        assert r["tool_calls"] == [{"name": "get_weather", "arguments": '{"city": "Porto"}'}], r


def test_tool_call_first_message_after_prompt():
    # The prompt ends with "<|start|>assistant"; the model continues the header with the recipient
    t = toks(" to=functions.get_time", CHANNEL, "commentary json", MESSAGE, "{}")
    r = run(t, eos = CALL, tools = TOOLS)
    assert r["tool_calls"] == [{"name": "get_time", "arguments": "{}"}], r


def test_preamble_then_call():
    t = toks(CHANNEL, "commentary", MESSAGE, "Checking.", END, START, "assistant", CHANNEL,
             "commentary to=functions.get_time json", MESSAGE, "{}")
    r = run(t, eos = CALL, tools = TOOLS)
    assert r["content"] == "Checking." and r["tool_calls"][0]["name"] == "get_time", r


def test_call_to_undeclared_or_inactive_tools_is_content():
    t = toks(CHANNEL, "commentary to=functions.delete_all json", MESSAGE, "{}")
    for tools in (TOOLS, None):
        r = run(t, eos = CALL, tools = tools)
        assert "tool_calls" not in r and r["_calls"] == 0, r
        assert r["content"] == CHANNEL + "commentary to=functions.delete_all json" + MESSAGE + "{}", r


def test_builtin_recipient_goes_to_reasoning():
    t = toks(CHANNEL, "analysis to=python code", MESSAGE, "print(1)")
    r = run(t, eos = CALL, tools = TOOLS)
    # The body is reasoning; no markup (it would come back in history as thinking)
    assert r == {"reasoning_content": "print(1)", "_calls": 0}, r


def test_invalid_json_call():
    t = toks(CHANNEL, "commentary to=functions.get_weather json", MESSAGE, '{"city": ')
    # Non-stream: checked at close, falls back to content
    r = run(t, eos = "max_new_tokens", tools = TOOLS)
    assert "tool_calls" not in r and r["_calls"] == 0, r
    assert r["content"].endswith(MESSAGE + '{"city": '), r
    # Stream: already sent as it was written
    r = run(t, eos = None, tools = TOOLS, stream = True)
    assert r["tool_calls"] == [{"name": "get_weather", "arguments": '{"city": '}], r


def test_parallel_false_keeps_first_call():
    t = toks(CHANNEL, "commentary to=functions.get_time json", MESSAGE, "{}", END, START, "assistant",
             CHANNEL, "commentary to=functions.get_weather json", MESSAGE, '{"city": "X"}')
    r = run(t, eos = CALL, tools = TOOLS, parallel = False)
    assert [c["name"] for c in r["tool_calls"]] == ["get_time"], r
    r = run(t, eos = CALL, tools = TOOLS)
    assert [c["name"] for c in r["tool_calls"]] == ["get_time", "get_weather"], r


def test_stream_arguments_arrive_in_pieces():
    t = toks(CHANNEL, "commentary to=functions.get_weather json", MESSAGE, '{"city": "Rio de Janeiro"}')
    p = HarmonyParser(CONTROL_IDS, tools = TOOLS, stream = True)
    p.prime(START + "assistant")
    deltas = [p.feed(s, [i]) for s, i in t]
    calls = [c for d in deltas for c in d.get("tool_calls", [])]
    assert "id" in calls[0] and calls[0]["function"]["arguments"] == ""
    assert len(calls) > 3 and all("id" not in c for c in calls[1:])
    assert "".join(c["function"]["arguments"] for c in calls) == '{"city": "Rio de Janeiro"}'


# -- robustness -----------------------------------------------------------------------------------

def test_control_strings_spelled_with_ordinary_tokens_are_text():
    lit_end = ["<|", "end", "|>"]
    lit_channel = ["<|", "channel", "|>"]
    t = toks(CHANNEL, "analysis", MESSAGE, "the ", lit_end, " token", END, START, "assistant", CHANNEL,
             "final", MESSAGE, "Use ", lit_channel, "analysis", ["<|", "message", "|>"], " then.")
    # Exact at any chunking with the pieces; with text and ids only, exact token by token (the
    # one ambiguity needs a literal and a real control of the same kind in one multi-token chunk)
    for kw in ({}, {"pieces": False, "sizes": [1]}):
        r = run(t, **kw)
        assert r["reasoning_content"] == "the <|end|> token", r
        assert r["content"] == "Use <|channel|>analysis<|message|> then.", r


def test_plain_text_without_header_is_content():
    # A model ignoring the format writes text straight after "<|start|>assistant"
    r = run(toks("Hello world"), eos = RETURN)
    assert r["content"] == "Hello world", r


def test_call_held_while_injection_pending():
    # The model already wrote a whole call in lagged tokens and the job ended at <|call|>: returned
    for stream in (False, True):
        p = HarmonyParser(CONTROL_IDS, tools = TOOLS, stream = stream)
        p.prime(START + "assistant" + CHANNEL + "analysis" + MESSAGE)
        p.feed("x", [1])
        p.mark_injected()
        d = p.feed(END + START + "assistant" + CHANNEL + "commentary to=functions.get_time json" + MESSAGE + "{}",
                   [IDS[END], IDS[START], 2, IDS[CHANNEL], 3, IDS[MESSAGE], 4])
        assert "tool_calls" not in d, d
        f = p.flush(CALL)
        assert [c["function"]["name"] for c in f["tool_calls"]] == ["get_time"] and p.made_calls, f


def test_header_cut_is_dropped():
    r = run(toks(CHANNEL, "analysis", MESSAGE, "x", END, START, "assistant", CHANNEL, "fin"), eos = "max_new_tokens")
    assert r == {"reasoning_content": "x", "_calls": 0}, r


def test_pieces_that_do_not_add_up_fall_back_to_id_order():
    # After a UTF-8 repair the pieces differ from the text: id-ordered matching takes over
    p = HarmonyParser(CONTROL_IDS)
    p.prime(START + "assistant")
    d = p.feed(CHANNEL + "final" + MESSAGE + "é", [IDS[CHANNEL], 1001, IDS[MESSAGE], 1002, 1003],
               [CHANNEL, "final", MESSAGE, "\ufffd", "\ufffd"])
    assert d == {"content": "é"}, d


def test_more_ids_than_control_strings():
    # A stop string cuts the text but every held id is still sent: extra ids are ignored
    p = HarmonyParser(CONTROL_IDS)
    p.prime(START + "assistant")
    d = p.feed(CHANNEL + "final" + MESSAGE + "ab", [IDS[CHANNEL], 1001, IDS[MESSAGE], 1002, IDS[END], IDS[START]])
    assert d == {"content": "ab"}, d


def test_overlong_header_is_content():
    junk = "x" * (H.MAX_HEADER + 10)
    r = run(toks(junk), eos = None, prime = START + "assistant")
    assert r["content"] == junk, r


def test_no_markup_in_auto_mode_deltas():
    t = toks(CHANNEL, "analysis", MESSAGE, "a", END, START, "assistant", CHANNEL, "final", MESSAGE, "b")
    p = HarmonyParser(CONTROL_IDS)
    p.prime(START + "assistant")
    for s, i in t:
        d = p.feed(s, [i])
        for v in d.values():
            assert "<|" not in v, d


# -- reasoning_format "none" -------------------------------------------------------------------------

def test_raw_mode_verbatim_and_calls_still_parsed():
    text = [CHANNEL, "analysis", MESSAGE, "think", END, START, "assistant", CHANNEL, "final", MESSAGE, "ans"]
    r = run(toks(*text), raw = True)
    assert r == {"content": "".join(text), "_calls": 0}, r
    t = toks(CHANNEL, "analysis", MESSAGE, "think", END, START, "assistant", CHANNEL,
             "commentary to=functions.get_time json", MESSAGE, "{}")
    r = run(t, eos = CALL, raw = True, tools = TOOLS)
    assert r["content"] == CHANNEL + "analysis" + MESSAGE + "think" + END, r
    assert r["tool_calls"] == [{"name": "get_time", "arguments": "{}"}], r


# -- budget / control injection -------------------------------------------------------------------

def test_injection_window():
    p = HarmonyParser(CONTROL_IDS, tools = TOOLS)
    p.prime(START + "assistant")
    assert not p.can_inject()
    p.feed(CHANNEL + "analys", [IDS[CHANNEL], 1])
    assert not p.can_inject() and not p.in_reasoning_header      # channel name not complete yet
    p.feed("is", [2])
    assert p.in_reasoning_header and not p.can_inject()          # header: defer to <|message|>
    p.feed(MESSAGE + "thinking", [IDS[MESSAGE], 3])
    assert p.can_inject()
    p.mark_injected()
    assert not p.can_inject()                                     # once
    # Before the injected tokens land, the model opens a tool call: suppressed
    d = p.feed(END + START + "assistant" + CHANNEL + "commentary to=functions.get_time json" + MESSAGE + "{",
               [IDS[END], IDS[START], 4, IDS[CHANNEL], 5, IDS[MESSAGE], 6])
    assert "tool_calls" not in d and p.calls == 0, d
    # The injection lands inside it, then the final answer
    tail = p.feed(BUDGET_END + "Answer.", [IDS[END], IDS[START], 7, IDS[CHANNEL], 8, IDS[MESSAGE], 9])
    assert tail == {"content": "Answer."}, tail
    assert not p.inject_pending and not p.can_inject()


def test_no_injection_in_final_or_tool_body():
    p = HarmonyParser(CONTROL_IDS, tools = TOOLS)
    p.prime(START + "assistant")
    p.feed(CHANNEL + "final" + MESSAGE + "x", [IDS[CHANNEL], 1, IDS[MESSAGE], 2])
    assert not p.can_inject()
    p = HarmonyParser(CONTROL_IDS, tools = TOOLS)
    p.prime(START + "assistant")
    p.feed(CHANNEL + "analysis to=functions.get_time" + MESSAGE + "{", [IDS[CHANNEL], 1, IDS[MESSAGE], 2])
    assert not p.can_inject()


# -- priming ------------------------------------------------------------------------------------------

def test_prime_continue_final_and_thinking():
    r = run(toks(" world."), prime = START + "assistant" + CHANNEL + "final" + MESSAGE + "Hello")
    assert r == {"content": " world.", "_calls": 0}, r
    r = run(toks(" more", END, START, "assistant", CHANNEL, "final", MESSAGE, "ok"),
            prime = START + "assistant" + CHANNEL + "analysis" + MESSAGE + "Plan")
    assert r["reasoning_content"] == " more" and r["content"] == "ok", r


def test_prime_without_generation_prompt():
    # Prompt ends after a user message: the model starts a new message itself
    r = run(toks(START, "assistant", CHANNEL, "final", MESSAGE, "hi"), prime = START + "user" + MESSAGE + "q" + END)
    assert r["content"] == "hi", r


# -- history and detection ------------------------------------------------------------------------

def test_parse_history():
    raw = CHANNEL + "analysis" + MESSAGE + "Need answer." + END + START + "assistant" + CHANNEL + "final" + MESSAGE + "Hi there."
    assert parse_history(raw) == ("Need answer.", "Hi there.")
    assert parse_history(START + "assistant" + raw) == ("Need answer.", "Hi there.")
    # A stored tool call message is dropped (the client's tool_calls field carries it)
    raw2 = CHANNEL + "analysis" + MESSAGE + "Tool." + END + START + "assistant to=functions.get_time" + CHANNEL + \
        "commentary json" + MESSAGE + "{}" + CALL
    assert parse_history(raw2) == ("Tool.", "")
    # Text without markup stays content; so does an answer that only mentions the tokens
    assert parse_history("plain") == ("", "plain")
    mention = "Harmony uses <|start|> and <|end|> tokens to frame messages."
    assert parse_history(mention) == ("", mention)


def test_detect():
    gpt_oss = dict(IDS)
    template = "{{ '<|start|>assistant<|channel|>final<|message|>' }}"
    assert detect(gpt_oss.get, template) == CONTROL_IDS
    muse = {START: 200022, MESSAGE: 200023, "<|eom|>": 200007, "<|eot|>": 200008}
    assert detect(muse.get, "<|start|>assistant to=self<|message|>") is None
    qwen = {"<|im_start|>": 1, "<|im_end|>": 2}
    assert detect(qwen.get, "<|im_start|>assistant") is None
    # Tokens present but a template without channels (e.g. a plain fine-tune template)
    assert detect(gpt_oss.get, "<|start|>assistant<|message|>") is None


def _feed_flagged(p, parts):
    """parts: (piece, id, injected) triples, one chunk each; returns the accumulated result."""
    acc = {}
    for piece, i, inj in parts:
        accumulate(acc, p.feed(piece, [i], [piece], [inj]))
    return acc


def test_tracked_injection_landing_in_the_answer_leaves_no_break():
    # The model had already closed its analysis and opened its answer when the injected end of
    # reasoning arrived (it was sampled after tokens still in flight): those tokens are dropped
    p = HarmonyParser(CONTROL_IDS, tools = TOOLS)
    p.prime(START + "assistant" + CHANNEL + "analysis" + MESSAGE)
    accumulate({}, p.feed("think", [1], ["think"]))
    p.mark_injected(tracked = True)
    own = [(END, IDS[END], False), (START, IDS[START], False), ("assistant", 2, False), (CHANNEL, IDS[CHANNEL], False),
           ("final", 3, False), (MESSAGE, IDS[MESSAGE], False), ("Ans", 4, False)]
    inj = [(END, IDS[END], True), (START, IDS[START], True), ("assistant", 5, True), (CHANNEL, IDS[CHANNEL], True),
           ("final", 6, True), (MESSAGE, IDS[MESSAGE], True)]
    acc = _feed_flagged(p, own + inj + [(" more", 7, False)])
    p.injection_done()
    accumulate(acc, p.flush(RETURN))
    assert acc == {"content": "Ans more"}, acc


def test_tracked_injection_normal_case_and_calls_after_it():
    p = HarmonyParser(CONTROL_IDS, tools = TOOLS, stream = True)
    p.prime(START + "assistant" + CHANNEL + "analysis" + MESSAGE)
    acc = accumulate({}, p.feed("think", [1], ["think"]))
    p.mark_injected(tracked = True)
    inj = [(END, IDS[END], True), (START, IDS[START], True), ("assistant", 5, True), (CHANNEL, IDS[CHANNEL], True),
           ("final", 6, True), (MESSAGE, IDS[MESSAGE], True)]
    acc = accumulate(acc, _feed_flagged(p, inj + [("Answer.", 7, False)]))
    p.injection_done()
    assert not p.inject_pending
    # A call the model makes afterwards streams as usual (not held)
    d = _feed_flagged(p, [(END, IDS[END], False), (START, IDS[START], False), ("assistant", 8, False),
                          (CHANNEL, IDS[CHANNEL], False), ("commentary to=functions.get_time json", 9, False),
                          (MESSAGE, IDS[MESSAGE], False), ("{}", 10, False)])
    assert d["tool_calls"][0]["name"] == "get_time", d
    assert acc == {"reasoning_content": "think", "content": "Answer."}, acc


def test_untracked_injection_keeps_l036_behaviour():
    p = HarmonyParser(CONTROL_IDS)
    p.prime(START + "assistant" + CHANNEL + "analysis" + MESSAGE)
    p.feed("x", [1])
    p.mark_injected()
    p.feed(END + START + "assistant" + CHANNEL + "final" + MESSAGE, [IDS[END], IDS[START], 2, IDS[CHANNEL], 3, IDS[MESSAGE]])
    assert not p.inject_pending



def test_history_starting_with_a_recipient_header():
    # A stored call message without its "<|start|>assistant": the call is dropped (tool_calls carries it)
    raw = " to=functions.get_time" + CHANNEL + "commentary json" + MESSAGE + "{}" + CALL
    assert parse_history(raw) == ("", ""), parse_history(raw)
    assert run(toks(START, "assistant"), eos = "max_new_tokens") == {"_calls": 0}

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
