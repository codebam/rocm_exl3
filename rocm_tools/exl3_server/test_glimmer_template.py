#!/usr/bin/env python3
"""Muse-Glimmer history through its real chat template (fixtures/muse_glimmer_chat_template.jinja,
Apache-2.0), rendered by transformers as the server does. No GPU or model; needs transformers
(gate_min tier 1, skipped where it is missing): python test_glimmer_template.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from transformers.utils.chat_template_utils import render_jinja_template
except ImportError:
    print("skipped: transformers is not installed")
    sys.exit(0)
from messages import normalize_messages

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "muse_glimmer_chat_template.jinja").read_text()
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
RAW = " to=self<|message|>Need Paris.<|eom|><|start|>assistant to=user<|message|>Paris."


def render(raw, add_generation_prompt = True, **kw) -> str:
    msgs, _ = normalize_messages(raw, "glimmer")
    rendered, _ = render_jinja_template([msgs], chat_template = TEMPLATE, add_generation_prompt = add_generation_prompt,
                                        bos_token = "<|begin_of_text|>", **kw)
    return rendered[0]


def test_raw_history_renders_clean():
    p = render([{"role": "user", "content": "capital?"}, {"role": "assistant", "content": RAW},
                {"role": "user", "content": "again"}])
    assert ("<|start|>assistant to=self<|message|>Need Paris.<|eom|><|start|>assistant to=user<|message|>Paris.<|eot|>"
            "<|start|>user<|message|>again<|eot|><|start|>assistant") in p, p[-300:]
    assert p.count("to=self") == 1, p


def test_tool_round_trip():
    call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Lisboa"}'}}
    p = render([{"role": "user", "content": "weather?"},
                {"role": "assistant", "content": None, "reasoning_content": "Need the tool.", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 20}'}], tools = TOOLS)
    assert ("<|start|>assistant to=self<|message|>Need the tool.<|eom|><|start|>assistant to=get_weather<|message|>"
            '<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Lisboa</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls><|eot|>"
            '<|start|>tool get_weather<|message|><tool_output name="get_weather">\n{"temp": 20}\n</tool_output><|eot|>'
            "<|start|>assistant") in p, p[-500:]


def test_continue_answer_and_reasoning():
    p = render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "The capital is"}],
               add_generation_prompt = False, continue_final_message = True)
    assert p.endswith("<|start|>assistant to=user<|message|>The capital is"), p[-80:]
    p = render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "reasoning_content": "Plan"}],
               add_generation_prompt = False, continue_final_message = "reasoning_content")
    assert p.endswith("<|start|>assistant to=self<|message|>Plan"), p[-80:]


def test_reasoning_strength_kwarg():
    assert "Reasoning strength: low." in render([{"role": "user", "content": "x"}], reasoning_strength = "low")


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
