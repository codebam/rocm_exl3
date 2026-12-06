#!/usr/bin/env python3
"""Tests for messages.py. No GPU, model or pytest needed: python test_messages.py"""

import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastapi import HTTPException
from messages import normalize_messages, substitute_placeholders

PNG_A = b"\x89PNG\r\n\x1a\nAAAA"
PNG_B = b"\x89PNG\r\n\x1a\nBBBB"


def data_url(b: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(b).decode()}"


def image_part(b: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": data_url(b)}}


def raises_400(fn) -> str:
    try:
        fn()
    except HTTPException as e:
        assert e.status_code == 400, e.status_code
        return e.detail
    raise AssertionError("expected HTTPException(400)")


def test_text_only_unchanged():
    msgs, imgs = normalize_messages([
        {"role": "system", "content": "Seja breve."},
        {"role": "user", "content": [{"type": "text", "text": "Olá, "}, {"type": "text", "text": "mundo"}]},
    ])
    assert msgs == [{"role": "system", "content": "Seja breve."}, {"role": "user", "content": "Olá, mundo"}]
    assert imgs == []


def test_images_in_document_order():
    msgs, imgs = normalize_messages([
        {"role": "user", "content": [image_part(PNG_A), {"type": "text", "text": "e esta?"}]},
        {"role": "assistant", "content": "Um gato."},
        {"role": "user", "content": [{"type": "text", "text": "compare com"}, image_part(PNG_B)]},
    ])
    assert imgs == [PNG_A, PNG_B]
    assert msgs[0]["content"] == [{"type": "image"}, {"type": "text", "text": "e esta?"}]
    assert msgs[2]["content"] == [{"type": "text", "text": "compare com"}, {"type": "image"}]
    assert msgs[1] == {"role": "assistant", "content": "Um gato."}


def test_bare_string_image_url():
    _, imgs = normalize_messages([{"role": "user", "content": [{"type": "image_url", "image_url": data_url(PNG_A)}]}])
    assert imgs == [PNG_A]


def test_rejects_remote_url():
    part = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    assert "data:" in raises_400(lambda: normalize_messages([{"role": "user", "content": [part]}]))


def test_rejects_bad_base64():
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@"}}
    raises_400(lambda: normalize_messages([{"role": "user", "content": [part]}]))


def test_rejects_non_base64_data_url():
    part = {"type": "image_url", "image_url": {"url": "data:image/png,abc"}}
    raises_400(lambda: normalize_messages([{"role": "user", "content": [part]}]))


def test_rejects_image_in_system():
    raises_400(lambda: normalize_messages([{"role": "system", "content": [image_part(PNG_A)]}]))


def test_rejects_video():
    part = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}
    raises_400(lambda: normalize_messages([{"role": "user", "content": [part]}]))


def test_assistant_reasoning_split():
    msgs, _ = normalize_messages([{"role": "assistant", "content": "<think>hmm</think>\n\nResposta"}])
    assert msgs[0] == {"role": "assistant", "content": "Resposta", "reasoning_content": "hmm"}


def test_tool_fields_pass_through():
    calls = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"x\": 1}"}}]
    msgs, _ = normalize_messages([
        {"role": "assistant", "content": None, "tool_calls": calls},
        {"role": "tool", "tool_call_id": "c1", "name": "f", "content": "42"},
    ])
    assert msgs[0]["content"] == ""
    assert msgs[0]["tool_calls"] == [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"x": 1}}}]
    assert calls[0]["function"]["arguments"] == "{\"x\": 1}"      # request left untouched
    assert msgs[1] == {"role": "tool", "content": "42", "tool_call_id": "c1", "name": "f"}


def test_tool_call_arguments_forms():
    def args_of(a):
        msgs, _ = normalize_messages([{"role": "assistant", "content": "",
                                       "tool_calls": [{"function": {"name": "f", "arguments": a}}]}])
        return msgs[0]["tool_calls"][0]["function"]["arguments"]
    assert args_of({"y": 2}) == {"y": 2}
    assert args_of("") == {} and args_of(None) == {}
    raises_400(lambda: args_of("{not json"))
    raises_400(lambda: args_of("[1, 2]"))


def test_substitute_placeholders_in_order():
    ph = "<|vision_start|><|image_pad|><|vision_end|>"
    out = substitute_placeholders(f"a{ph}b{ph}c", ph, ["<A>", "<B>"])
    assert out == "a<A>b<B>c"


def test_substitute_placeholders_count_mismatch():
    raises_400(lambda: substitute_placeholders("a<p>b", "<p>", ["<A>", "<B>"]))


# -- Harmony (gpt-oss) history -------------------------------------------------------------------

RAW = "<|channel|>analysis<|message|>Need answer.<|end|><|start|>assistant<|channel|>final<|message|>Hi there."


def test_harmony_raw_content_is_split():
    msgs, _ = normalize_messages([{"role": "assistant", "content": RAW}], "harmony")
    assert msgs == [{"role": "assistant", "content": "Hi there.", "thinking": "Need answer."}], msgs


def test_harmony_reasoning_content_goes_to_thinking():
    msgs, _ = normalize_messages([{"role": "assistant", "content": "x", "reasoning_content": "why"}], "harmony")
    assert msgs[0] == {"role": "assistant", "content": "x", "thinking": "why"}, msgs
    # No </think> splitting on Harmony
    msgs, _ = normalize_messages([{"role": "assistant", "content": "use </think> tag"}], "harmony")
    assert msgs[0]["content"] == "use </think> tag" and "thinking" not in msgs[0], msgs


def test_harmony_call_with_preamble_and_thinking_merged():
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    msgs, _ = normalize_messages([{"role": "assistant", "content": "Checking.", "reasoning_content": "Plan.",
                                   "tool_calls": [call]}], "harmony")
    assert msgs[0]["thinking"] == "Plan.\n\nChecking." and msgs[0]["content"] == "", msgs


def test_harmony_multi_call_split_by_id_and_order():
    calls = [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
             {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}}]
    raw = [{"role": "user", "content": "q"}, {"role": "assistant", "content": None, "reasoning_content": "two",
                                               "tool_calls": calls},
           {"role": "tool", "tool_call_id": "b", "content": "B"}, {"role": "tool", "tool_call_id": "a", "content": "A"}]
    msgs, _ = normalize_messages(raw, "harmony")
    shape = [(m["role"], (m.get("tool_calls") or [{}])[0].get("id"), m.get("content")) for m in msgs]
    assert shape == [("user", None, "q"), ("assistant", "a", ""), ("tool", None, "A"), ("assistant", "b", ""),
                     ("tool", None, "B")], shape
    assert msgs[1]["thinking"] == "two" and "thinking" not in msgs[3]
    # Without ids: in order
    for c in calls:
        del c["id"]
    raw[2], raw[3] = {"role": "tool", "content": "A"}, {"role": "tool", "content": "B"}
    msgs, _ = normalize_messages(raw, "harmony")
    assert [m.get("content") for m in msgs] == ["q", "", "A", "", "B"], msgs


def test_harmony_multi_call_contradiction_is_400():
    calls = [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
             {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}}]
    raw = [{"role": "assistant", "content": None, "tool_calls": calls}, {"role": "tool", "tool_call_id": "z", "content": "?"}]
    try:
        normalize_messages(raw, "harmony")
    except HTTPException as e:
        assert e.status_code == 400 and "matches no tool call" in e.detail
    else:
        raise AssertionError("expected 400")


def test_harmony_leading_system_developer_merged():
    raw = [{"role": "developer", "content": "Dev rule."}, {"role": "system", "content": "Sys rule."},
           {"role": "user", "content": "x"}]
    msgs, _ = normalize_messages(raw, "harmony")
    assert msgs[0] == {"role": "developer", "content": "Dev rule.\n\nSys rule."} and len(msgs) == 2, msgs


def test_plain_format_unchanged_by_harmony_code():
    # The same inputs under the plain format keep the historical normalization
    msgs, _ = normalize_messages([{"role": "assistant", "content": "r</think>a"}])
    assert msgs[0] == {"role": "assistant", "content": "a", "reasoning_content": "r"}, msgs
    raw = [{"role": "developer", "content": "D"}, {"role": "system", "content": "S"}]
    assert normalize_messages(raw)[0] == [{"role": "developer", "content": "D"}, {"role": "system", "content": "S"}]



def test_harmony_review_fixes():
    # Reasoning stored with a built-in call's markup: parsed, no markup left for the template
    msgs, _ = normalize_messages([{"role": "assistant", "content": "ok",
        "reasoning_content": "think<|end|><|start|>assistant to=python<|channel|>analysis<|message|>print(1)"}], "harmony")
    assert "<|" not in msgs[0]["thinking"] and msgs[0]["thinking"].startswith("think"), msgs
    # An answer that only mentions the tokens is kept verbatim
    mention = "Harmony uses <|start|> and <|end|> tokens to frame messages."
    msgs, _ = normalize_messages([{"role": "assistant", "content": mention}], "harmony")
    assert msgs[0]["content"] == mention, msgs
    call = lambda i, n: {"id": i, "type": "function", "function": {"name": n, "arguments": "{}"}}
    for calls, results, why in (
            ([call("a", "f"), call("a", "g")], [{"role": "tool", "tool_call_id": "a", "content": "x"}], "duplicate"),
            ([call("a", "f"), call("b", "g")], [{"role": "tool", "tool_call_id": "b", "content": "x"},
                                                {"role": "tool", "content": "y"}], "all carry")):
        try:
            normalize_messages([{"role": "assistant", "content": None, "tool_calls": calls}] + results, "harmony")
        except HTTPException as e:
            assert e.status_code == 400 and why in e.detail, e.detail
        else:
            raise AssertionError(f"expected 400 ({why})")


# -- Muse-Glimmer history (L-037) ------------------------------------------------------------------

GRAW = " to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>Paris."


def test_glimmer_raw_content_is_split():
    msgs, _ = normalize_messages([{"role": "assistant", "content": GRAW}], "glimmer")
    assert msgs == [{"role": "assistant", "content": "Paris.", "reasoning_content": "Think."}], msgs
    msgs, _ = normalize_messages([{"role": "assistant", "content": "x", "reasoning_content": "why"}], "glimmer")
    assert msgs[0] == {"role": "assistant", "content": "x", "reasoning_content": "why"}, msgs
    mention = "Glimmer ends messages with <|eom|>."
    msgs, _ = normalize_messages([{"role": "assistant", "content": mention}], "glimmer")
    assert msgs[0]["content"] == mention and "reasoning_content" not in msgs[0], msgs
    msgs, _ = normalize_messages([{"role": "assistant", "content": "use </think> tag"}], "glimmer")
    assert msgs[0]["content"] == "use </think> tag", msgs
    # No Harmony-style list rewriting: the Glimmer template renders every system message and call
    raw = [{"role": "system", "content": "A"}, {"role": "system", "content": "B"}]
    assert normalize_messages(raw, "glimmer")[0] == raw
    call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    msgs, _ = normalize_messages([{"role": "assistant", "content": "Checking.", "reasoning_content": "Plan.",
                                   "tool_calls": [call]}], "glimmer")
    assert msgs[0]["reasoning_content"] == "Plan.\n\nChecking." and msgs[0]["content"] == "", msgs


def test_history_answers_about_the_markup_are_kept():
    """Audit A2 (2026-11-11): answers that start with or quote the markup used to be emptied or
    stripped of it. Only text that is raw output as a whole is parsed."""
    kept = {
        "harmony": ["<|start|> is the token that starts messages",
                    "to=example is an ordinary assignment",
                    "Harmony output looks like `<|start|>assistant<|channel|>final<|message|>hi<|end|>` in raw form.",
                    "```\n<|channel|>final<|message|>hi<|end|>\n```",
                    "<|channel|>final is how a header ends, then <|message|>",
                    "<|channel|>analysis<|message|>A<|end|> and then the answer comes"],
        "glimmer": ["<|start|> is the token that starts messages",
                    "to=example is an ordinary assignment",
                    "  to=x",
                    "Glimmer writes `<|start|>assistant to=user<|message|>hi<|eom|>`.",
                    " to=self<|message|>R<|eom|>, then the answer"],
    }
    for fmt, texts in kept.items():
        for text in texts:
            for field in ("content", "reasoning_content"):
                msgs, _ = normalize_messages([{"role": "assistant", "content": "x", field: text}], fmt)
                stored = msgs[0].get("thinking" if fmt == "harmony" and field == "reasoning_content" else field)
                assert stored == text, (fmt, field, text, msgs)
    # Raw output, whole or with its last header cut, is still split
    for fmt, raw, want in (
            ("harmony", RAW + "<|end|><|start|>assistant<|channel|>fin", {"thinking": "Need answer.", "content": "Hi there."}),
            ("harmony", "  " + RAW + "<|return|>", {"thinking": "Need answer.", "content": "Hi there."}),
            ("glimmer", GRAW + "<|eom|>\n<|start|>assistant to=us", {"reasoning_content": "Think.", "content": "Paris."}),
            ("glimmer", GRAW.lstrip(), {"reasoning_content": "Think.", "content": "Paris."})):
        msgs, _ = normalize_messages([{"role": "assistant", "content": raw}], fmt)
        assert msgs[0] == {"role": "assistant", **want}, (fmt, raw, msgs)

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
