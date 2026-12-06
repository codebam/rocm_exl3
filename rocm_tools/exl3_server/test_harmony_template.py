#!/usr/bin/env python3
"""Harmony history through the real gpt-oss chat template (fixtures/gpt_oss_chat_template.jinja,
Apache-2.0), rendered by transformers as the server does. No GPU or model; needs transformers
(gate_min tier 1, skipped where it is missing): python test_harmony_template.py

Each case is one of the defects found on 2026-11-10 (docs/plans/harmony-integration.md §2.3):
the request messages go through messages.normalize_messages(..., "harmony") and the rendered
prompt must have the structure the Harmony spec asks for, as far as the template allows."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from transformers.utils.chat_template_utils import render_jinja_template
except ImportError:
    print("skipped: transformers is not installed")
    sys.exit(0)
from messages import normalize_messages

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "gpt_oss_chat_template.jinja").read_text()
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "get_time", "description": "Time",
          "parameters": {"type": "object", "properties": {}}}}]
RAW = "<|channel|>analysis<|message|>Need answer.<|end|><|start|>assistant<|channel|>final<|message|>Hi there."


def render(raw, add_generation_prompt = True, **kw) -> str:
    msgs, _ = normalize_messages(raw, "harmony")
    rendered, _ = render_jinja_template([msgs], chat_template = TEMPLATE, add_generation_prompt = add_generation_prompt, **kw)
    return rendered[0]


def after_system(prompt: str) -> str:
    """The prompt after the template's own system message (which carries today's date)."""
    return prompt[prompt.index("<|end|>") + len("<|end|>"):]


def test_d1_raw_history_renders():
    p = render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": RAW},
                {"role": "user", "content": "again"}])
    # Earlier analysis dropped after a final answer (spec), the answer kept, no raise
    assert "<|start|>assistant<|channel|>final<|message|>Hi there.<|end|><|start|>user<|message|>again<|end|><|start|>assistant" in p, p
    assert "Need answer." not in p


def test_d2_thinking_kept_before_tool_call():
    call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Lisboa"}'}}
    p = render([{"role": "user", "content": "weather?"},
                {"role": "assistant", "content": None, "reasoning_content": "Need the tool.", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 20}'}], tools = TOOLS)
    assert ("<|start|>assistant<|channel|>analysis<|message|>Need the tool.<|end|>"
            "<|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>"
            '{"city": "Lisboa"}<|call|>'
            "<|start|>functions.get_weather to=assistant<|channel|>commentary<|message|>") in p, p
    assert p.endswith("<|end|><|start|>assistant"), p[-80:]


def test_d3_each_result_attributed_to_its_call():
    calls = [{"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "X"}'}},
             {"id": "b", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}]
    p = render([{"role": "user", "content": "q"}, {"role": "assistant", "content": None, "tool_calls": calls},
                {"role": "tool", "tool_call_id": "a", "content": "sunny"},
                {"role": "tool", "tool_call_id": "b", "content": "noon"}], tools = TOOLS)
    assert p.count("<|call|>") == 2, p
    assert '<|start|>functions.get_weather to=assistant<|channel|>commentary<|message|>"sunny"' in p, p
    assert '<|start|>functions.get_time to=assistant<|channel|>commentary<|message|>"noon"' in p, p


def test_d4_both_leading_instructions_kept():
    p = render([{"role": "developer", "content": "Dev rule."}, {"role": "system", "content": "Sys rule."},
                {"role": "user", "content": "x"}])
    assert "# Instructions\n\nDev rule.\n\nSys rule." in p, p


def test_d5_literal_think_tag_kept():
    p = render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "use </think> tag"},
                {"role": "user", "content": "x"}])
    assert "<|channel|>final<|message|>use </think> tag<|end|>" in p, p


def test_d6_continue_final_and_thinking():
    p = render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "The answer is"}],
               add_generation_prompt = False, continue_final_message = True)
    assert p.endswith("<|start|>assistant<|channel|>final<|message|>The answer is"), p[-90:]
    p = render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "reasoning_content": "Plan"}],
               add_generation_prompt = False, continue_final_message = "thinking")
    assert p.endswith("<|start|>assistant<|channel|>analysis<|message|>Plan"), p[-90:]


def test_turn_prefix_property():
    # The prompt for turn 2 starts with the prompt for turn 1 up to the assistant message, so the
    # page cache reuses everything before the (dropped) analysis
    turn1 = render([{"role": "user", "content": "hi"}])
    turn2 = render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": RAW},
                    {"role": "user", "content": "again"}])
    assert after_system(turn2).startswith(after_system(turn1)), (turn1[-60:], turn2[-200:])


def test_reasoning_effort_kwarg():
    p = render([{"role": "user", "content": "x"}], reasoning_effort = "high")
    assert "Reasoning: high" in p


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
