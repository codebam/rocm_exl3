#!/usr/bin/env python3
"""Tests for tool_calls.py. No GPU, model or pytest needed: python test_tool_calls.py"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool_calls import ToolCallParser, parse_call, _convert, _schema_types

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"},
        "coords": {"type": "object"}, "tags": {"type": "array"}, "ratio": {"type": ["number", "null"]}}}}},
    {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {
        "id": {"type": ["string", "null"]}, "n": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "key": {"oneOf": [{"type": "string"}, {"type": "integer"}]}}}}},
]


def run(text: str, parallel: bool = True, pieces: list[int] | None = None) -> tuple[str, list]:
    """Feed text in every given piece size (default: all sizes 1..len) and check they agree.
    Returns (content, [(name, arguments dict)]); call ids are random, so they are not compared."""
    results = set()
    for size in pieces or range(1, len(text) + 1):
        p = ToolCallParser(TOOLS, parallel)
        content, calls = "", []
        for i in range(0, len(text), size):
            d = p.feed(text[i:i + size])
            content += d.get("content", "")
            calls += d.get("tool_calls", [])
        d = p.flush()
        content += d.get("content", "")
        calls += d.get("tool_calls", [])
        assert [c["index"] for c in calls] == list(range(len(calls))), calls
        assert all(c["id"].startswith("call_") and c["type"] == "function" for c in calls)
        results.add((content, json.dumps([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls])))
    assert len(results) == 1, f"chunking changed the result: {results}"
    content, calls = results.pop()
    return content, [tuple(c) for c in json.loads(calls)]


def run_stream(text: str, parallel: bool = True, pieces: list[int] | None = None) -> tuple[str, list]:
    """Streaming mode: calls arrive as OpenAI deltas (id and name first, then argument pieces)
    that a client merges by index, as the WebUI does. Checks every chunking merges to the same
    calls and returns them like run()."""
    results = set()
    for size in pieces or range(1, len(text) + 1):
        p = ToolCallParser(TOOLS, parallel, stream = True)
        content, merged = "", {}
        def take(d):
            nonlocal content
            content += d.get("content", "")
            for e in d.get("tool_calls", []):
                if e["index"] not in merged:
                    assert e["id"].startswith("call_") and e["type"] == "function" and e["function"]["name"], e
                    merged[e["index"]] = {"name": e["function"]["name"], "arguments": ""}
                else:
                    assert "id" not in e and "name" not in e["function"], e
                merged[e["index"]]["arguments"] += e["function"].get("arguments", "")
        for i in range(0, len(text), size):
            take(p.feed(text[i:i + size]))
        take(p.flush())
        assert sorted(merged) == list(range(len(merged))), merged
        results.add((content, json.dumps([(merged[i]["name"], json.loads(merged[i]["arguments"])) for i in sorted(merged)])))
    assert len(results) == 1, f"chunking changed the result: {results}"
    content, calls = results.pop()
    return content, [tuple(c) for c in json.loads(calls)]


XML_CALL = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nLisboa\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")


def test_plain_content_untouched():
    assert run("Olá, tudo bem?\n\nSim.") == ("Olá, tudo bem?\n\nSim.", [])


def test_single_xml_call():
    assert run(XML_CALL) == ("", [("get_weather", {"city": "Lisboa", "days": 3})])


def test_content_before_call():
    content, calls = run("Vou verificar o tempo.\n\n" + XML_CALL)
    assert content == "Vou verificar o tempo."
    assert calls == [("get_weather", {"city": "Lisboa", "days": 3})]


def test_two_calls_and_trailing_layout():
    second = "<tool_call>\n<function=search>\n<parameter=query>\nchuva em Lisboa\n</parameter>\n</function>\n</tool_call>"
    content, calls = run(XML_CALL + "\n" + second + "\n")
    assert content == ""
    assert calls == [("get_weather", {"city": "Lisboa", "days": 3}), ("search", {"query": "chuva em Lisboa"})]


def test_parallel_false_keeps_first():
    second = "<tool_call>\n<function=search>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>"
    assert run(XML_CALL + "\n" + second, parallel = False, pieces = [1, 7, 1000]) == \
        ("", [("get_weather", {"city": "Lisboa", "days": 3})])


def test_typed_values():
    body = ("<function=get_weather>\n<parameter=metric>\nTrue\n</parameter>\n<parameter=coords>\n"
            "{\"lat\": 38.7, \"lon\": -9.1}\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n"
            "<parameter=ratio>\nnull\n</parameter>\n<parameter=city>\n42\n</parameter>\n</function>")
    assert parse_call(body, _schema_types(TOOLS)) == ("get_weather", {
        "metric": True, "coords": {"lat": 38.7, "lon": -9.1}, "tags": ["a", "b"], "ratio": None, "city": "42"})


def test_multiline_string_value_kept():
    body = "<function=search>\n<parameter=query>\nlinha 1\n\nlinha 2\n</parameter>\n</function>"
    assert parse_call(body, _schema_types(TOOLS)) == ("search", {"query": "linha 1\n\nlinha 2"})


def test_union_types_stay_within_the_schema():
    """Audit A3 (2026-11-11): with string among several declared types, the text becomes another type
    only when that type is declared; "12345" for ["string", "null"] used to come back as a number."""
    S, SN, IN, SI = {"string"}, {"string", "null"}, {"integer", "null"}, {"string", "integer"}
    cases = [
        (S, "12345", "12345"), (S, " a ", " a "), (S, "null", "null"),
        (SN, "12345", "12345"), (SN, "007", "007"), (SN, "true", "true"), (SN, "null", None), (SN, "None", "None"),
        (SN, '"quoted"', '"quoted"'), (SN, '{"a": 1}', '{"a": 1}'), (SN, "  spaced  ", "  spaced  "),
        (IN, "12345", 12345), (IN, "null", None), (IN, "none", None), (IN, "3.0", 3), (IN, "abc", "abc"),
        (SI, "12345", 12345), (SI, " 12 ", 12), (SI, "007", "007"), (SI, "true", "true"), (SI, "1.5", "1.5"),
        ({"string", "boolean"}, "true", True), ({"string", "boolean"}, "True", "True"),
        ({"string", "object"}, '{"a": 1}', {"a": 1}), ({"string", "array"}, "[1]", [1]),
        ({"string", "number"}, "1.5", 1.5), ({"string", "integer"}, "false", "false"),
        ({"integer"}, "true", True),        # no string declared: as before, the parsed value
    ]
    for types, text, want in cases:
        got = _convert(text, types)
        assert got == want and type(got) is type(want), (types, text, got)
    # Whole calls and streamed ones, through the Qwen XML parser (ToolCallParser)
    body = ("<function=lookup>\n<parameter=id>\n12345\n</parameter>\n<parameter=n>\n7\n</parameter>\n"
            "<parameter=key>\n0042\n</parameter>\n</function>")
    want = [("lookup", {"id": "12345", "n": 7, "key": "0042"})]
    assert parse_call(body, _schema_types(TOOLS)) == want[0]
    text = "<tool_call>\n" + body + "\n</tool_call>"
    assert run(text, pieces = [1, 3, 7, len(text)]) == ("", want)
    assert run_stream(text, pieces = [1, 3, 7, len(text)]) == ("", want)


def test_unknown_function_and_param_stay_strings():
    body = "<function=other>\n<parameter=n>\n5\n</parameter>\n</function>"
    assert parse_call(body, _schema_types(TOOLS)) == ("other", {"n": "5"})


def test_hermes_json_call():
    text = "<tool_call>\n{\"name\": \"search\", \"arguments\": {\"query\": \"exl3\"}}\n</tool_call>"
    assert run(text) == ("", [("search", {"query": "exl3"})])


def test_malformed_call_is_content():
    text = "Antes <tool_call>isto não é uma chamada</tool_call> depois"
    assert run(text) == ("Antes<tool_call>isto não é uma chamada</tool_call> depois", [])


def test_unterminated_call_at_eos_still_parsed():
    text = "<tool_call>\n<function=search>\n<parameter=query>\nabc\n</parameter>\n</function>\n"
    assert run(text) == ("", [("search", {"query": "abc"})])


def test_unterminated_garbage_returned_as_content():
    assert run("x <tool_call>sem fim") == ("x<tool_call>sem fim", [])


def test_partial_tag_lookalike_is_text():
    assert run("a <tool_cal b") == ("a <tool_cal b", [])


STREAM_CASES = [
    "Olá, tudo bem?\n\nSim.",
    XML_CALL,
    "Vou verificar o tempo.\n\n" + XML_CALL,
    XML_CALL + "\n<tool_call>\n<function=search>\n<parameter=query>\nchuva em Lisboa\n</parameter>\n</function>\n</tool_call>\n",
    ("<tool_call>\n<function=get_weather>\n<parameter=metric>\nTrue\n</parameter>\n<parameter=coords>\n"
     "{\"lat\": 38.7, \"lon\": -9.1}\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n"
     "<parameter=ratio>\nnull\n</parameter>\n<parameter=city>\n42\n</parameter>\n</function>\n</tool_call>"),
    "<tool_call>\n<function=search>\n<parameter=query>\nlinha 1\n\n\"aspas\" \\ </param <tool_c\n\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=other>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=search>\n</function>\n</tool_call>",
    "<tool_call>\n{\"name\": \"search\", \"arguments\": {\"query\": \"exl3\"}}\n</tool_call>",
    "Antes <tool_call>isto não é uma chamada</tool_call> depois",
    "<tool_call>\n<function=search>\n<parameter=query>\nabc\n</parameter>\n</function>\n",
    "x <tool_call>sem fim",
    "a <tool_cal b",
]


def test_stream_matches_whole_calls():
    for text in STREAM_CASES:
        assert run_stream(text) == run(text), text


def test_stream_parallel_false_keeps_first():
    second = "<tool_call>\n<function=search>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>"
    assert run_stream(XML_CALL + "\n" + second, parallel = False, pieces = [1, 7, 1000]) == \
        ("", [("get_weather", {"city": "Lisboa", "days": 3})])


def test_stream_shows_name_and_string_value_while_written():
    """The name goes out with the header and a long string value goes out as it is written,
    before its </parameter> and the </tool_call> arrive."""
    p = ToolCallParser(TOOLS, stream = True)
    first = p.feed("<tool_call>\n<function=search>\n")["tool_calls"]
    assert first[0]["function"] == {"name": "search", "arguments": ""} and first[0]["index"] == 0
    args = ""
    for piece in ["<parameter=query>\n", "um ", "dois ", "três ", "quatro "]:
        d = p.feed(piece)
        args += "".join(e["function"]["arguments"] for e in d.get("tool_calls", []))
    assert args.startswith('{"query": "um dois tr'), args
    p.feed("\n</parameter>\n</function>\n</tool_call>")
    assert p.made_calls


def test_stream_unterminated_string_value_closed_at_eos():
    """A value cut by EOS (max_tokens) mid-parameter still yields valid JSON arguments."""
    content, calls = run_stream("<tool_call>\n<function=search>\n<parameter=query>\nmeio", pieces = [1, 3, 1000])
    assert content == "" and calls == [("search", {"query": "meio"})]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok   {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {e!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
