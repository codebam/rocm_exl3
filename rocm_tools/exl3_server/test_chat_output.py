#!/usr/bin/env python3
"""ChatOutput (server.py): job results -> OpenAI delta fields, for plain and Harmony models.
Needs torch and the library (gate_min tier 1), no GPU or model: python test_chat_output.py

The plain cases are a golden replay: the deltas recorded before the Harmony change (2026-11-10)
must stay byte-identical. Results are fed as the job emits them, one dict per chunk with "text"
and "token_ids"."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import server as S

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}}}}]


class FakeJob:
    def __init__(self):
        self.injected = []

    def constrain_output_now(self, text):
        self.injected.append(text)


class FakeTokenizer:
    def __init__(self, tail: str, pieces: dict[int, str] | None = None):
        self.tail = tail
        self.pieces = pieces or {}

    def decode(self, ids, decode_special_tokens = False):
        return [self.tail]

    def get_id_to_piece_list(self, include_special_tokens = False):
        return self

    def __getitem__(self, i):
        # Ordinary pieces are unknown here: they never add up to the text, so the parser falls back
        # to id-ordered matching (the piece path is covered by test_harmony.py)
        return self.pieces.get(i, "\0")


def request(**kw):
    base = dict(messages = [{"role": "user", "content": "x"}], stream = True)
    base.update(kw)
    return S.ChatCompletionRequest(**base)


def use_format(ids, fmt = None):
    """A message-structured model (control ids and format; Harmony by default), or plain (None)."""
    import harmony as Hm
    S.state.control_ids = ids
    S.state.msg_format = (fmt or Hm.HARMONY) if ids is not None else None


def setup(tail: str, harmony = None, rf_default = "none", fmt = None):
    S.state.tokenizer = FakeTokenizer(tail)
    S.state.args = SimpleNamespace(reasoning_format = rf_default)
    S.state.reasoning_default = rf_default
    use_format(harmony, fmt)


def normalize(deltas):
    out = []
    for d in deltas:
        d = json.loads(json.dumps(d))
        for c in d.get("tool_calls", []):
            if "id" in c:
                c["id"] = "ID"
        out.append(d)
    return out


def replay(req, chunks, tail, eos = None, budget_at = None, control_at = None, **st):
    """(deltas, job, out): chunks are (text, n_tokens) or (text, [ids]) pairs; the last result
    carries eos. control_at: chunk index after which /control's end_reasoning() is called."""
    setup(tail, **st)
    job = FakeJob()
    # Prompt ids with a <|start|> where harmony_prompt_tail looks for it; the fake decode returns tail
    start = next((i for i, t in (S.state.control_ids or {}).items() if t == "<|start|>"), 200006)
    out = S.ChatOutput(req, torch.tensor([[1, start, 2, 3]], dtype = torch.long), job)
    deltas = []
    for k, (text, ids) in enumerate(chunks):
        if isinstance(ids, int):
            ids = list(range(1000, 1000 + ids))
        r = {"text": text, "token_ids": torch.tensor([ids], dtype = torch.long)}
        if k == len(chunks) - 1:
            r["eos"] = True
            if eos:
                r["eos_reason"] = "stop_token"
                r["eos_triggering_token_str"] = eos
        delta = out.feed(r)
        if r.get("eos"):
            S.merge_delta(delta, out.flush())
        deltas.append(delta)
        if control_at == k:
            deltas.append({"_control": out.end_reasoning()})
    return normalize(deltas), job, out


# -- plain (golden, recorded before the change) ----------------------------------------------------

QWEN = [("plan", 1), (" step", 1), ("\n</think>\n\n", 3), ("Answer", 1), (" <tool_call>\n<function=get_weather>", 4),
        ("\n<parameter=city>\nLis", 4), ("boa\n</parameter>\n</function>\n</tool_call>", 5)]

GOLDEN_PLAIN = {
    "think_tools_stream": json.loads("[{\"reasoning_content\": \"plan\"}, {\"reasoning_content\": \" step\"}, {}, {\"content\": \"Answer\"}, {\"tool_calls\": [{\"index\": 0, \"id\": \"ID\", \"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"arguments\": \"\"}}]}, {\"tool_calls\": [{\"index\": 0, \"function\": {\"arguments\": \"{\\\"city\\\": \\\"Lis\"}}]}, {\"tool_calls\": [{\"index\": 0, \"function\": {\"arguments\": \"boa\\\"}\"}}]}]"),
    "think_tools_nostream": json.loads("[{\"reasoning_content\": \"plan\"}, {\"reasoning_content\": \" step\"}, {}, {\"content\": \"Answer\"}, {}, {}, {\"tool_calls\": [{\"index\": 0, \"id\": \"ID\", \"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"arguments\": \"{\\\"city\\\": \\\"Lisboa\\\"}\"}}]}]"),
    "rf_none": json.loads("[{\"content\": \"plan\"}, {\"content\": \" step\"}, {\"content\": \"\\n</think>\\n\\n\"}, {\"content\": \"Answer\"}, {\"content\": \" <tool_call>\\n<function=get_weather>\"}, {\"content\": \"\\n<parameter=city>\\nLis\"}, {\"content\": \"boa\\n</parameter>\\n</function>\\n</tool_call>\"}]"),
    "budget": json.loads("[{\"reasoning_content\": \"plan\"}, {\"reasoning_content\": \" step\"}, {}, {\"content\": \"Answer\"}, {\"content\": \" <tool_call>\\n<function=get_weather>\"}, {\"content\": \"\\n<parameter=city>\\nLis\"}, {\"content\": \"boa\\n</parameter>\\n</function>\\n</tool_call>\"}]"),
    "control": json.loads("[{\"reasoning_content\": \"plan\"}, {\"_control\": true}, {\"reasoning_content\": \" step\"}, {}, {\"content\": \"Answer\"}, {\"content\": \" <tool_call>\\n<function=get_weather>\"}, {\"content\": \"\\n<parameter=city>\\nLis\"}, {\"content\": \"boa\\n</parameter>\\n</function>\\n</tool_call>\"}]"),
}


RECORD = "--record" in sys.argv     # recording against the old code: skip the new-interface checks


def plain_cases():
    out = {}
    d, _, o = replay(request(reasoning_format = "auto", tools = TOOLS), QWEN, "<think>\n")
    out["think_tools_stream"] = d
    assert o.made_tool_calls and "reasoning 5 tokens (closed)" in o.describe(), o.describe()
    d, _, _ = replay(request(reasoning_format = "auto", tools = TOOLS, stream = False), QWEN, "<think>\n")
    out["think_tools_nostream"] = d
    d, _, o = replay(request(), QWEN, "<think>\n")
    out["rf_none"] = d
    assert RECORD or not o.reasoning_active
    d, job, _ = replay(request(reasoning_format = "auto", thinking_budget_tokens = 2), QWEN, "<think>\n")
    out["budget"] = d
    assert job.injected == [S.REASONING_BUDGET_END], job.injected
    d, job, o = replay(request(reasoning_format = "auto"), QWEN, "<think>\n", control_at = 0)
    out["control"] = d
    assert job.injected == [S.REASONING_BUDGET_END] and (RECORD or o.reasoning_active)
    return out


def test_plain_golden():
    got = plain_cases()
    for k, v in GOLDEN_PLAIN.items():
        assert got[k] == v, f"{k} changed:\n{json.dumps(got[k])}"


# -- Harmony ----------------------------------------------------------------------------------------

from harmony import CALL, CHANNEL, END, MESSAGE, RETURN, START, BUDGET_END
IDS = {START: 200006, END: 200007, MESSAGE: 200008, CHANNEL: 200005, "<|constrain|>": 200003,
       RETURN: 200002, CALL: 200012}
CONTROL_IDS = {v: k for k, v in IDS.items()}


def h(*parts):
    """Harmony chunks: one per part, control strings with their id."""
    return [(p, [IDS[p]]) if p in IDS else (p, 1) for p in parts]


ANSWER = h(CHANNEL, "analysis", MESSAGE, "Think", " more.", END, START, "assistant", CHANNEL, "final", MESSAGE, "391.")
CALLS = h(CHANNEL, "analysis", MESSAGE, "Need weather.", END, START, "assistant to=functions.get_weather", CHANNEL,
          "commentary json", MESSAGE, '{"city": ', '"Lisboa"}')


def merged(deltas):
    acc = {}
    for d in deltas:
        S.merge_delta(acc, {k: v for k, v in d.items() if not k.startswith("_")})
    return acc


def test_harmony_default_parses():
    d, _, o = replay(request(), ANSWER, START + "assistant", eos = RETURN, harmony = CONTROL_IDS, rf_default = "auto")
    m = merged(d)
    assert m == {"reasoning_content": "Think more.", "content": "391."}, m
    assert o.reasoning_active and not o.made_tool_calls
    assert "analysis" in o.describe() or "reasoning" in o.describe(), o.describe()


def test_harmony_tool_call_stream_and_nostream():
    for stream in (True, False):
        d, _, o = replay(request(tools = TOOLS, stream = stream), CALLS, START + "assistant", eos = CALL,
                         harmony = CONTROL_IDS, rf_default = "auto")
        m = merged(d)
        assert m["reasoning_content"] == "Need weather." and "content" not in m, m
        args = "".join(c["function"]["arguments"] for c in m["tool_calls"])
        assert json.loads(args) == {"city": "Lisboa"}, m
        assert m["tool_calls"][0]["function"]["name"] == "get_weather"
        assert o.made_tool_calls and S.finish_reason("stop_token", o.made_tool_calls) == "tool_calls"


def test_harmony_rf_none_still_parses_calls():
    d, _, o = replay(request(tools = TOOLS, reasoning_format = "none"), CALLS, START + "assistant", eos = CALL,
                     harmony = CONTROL_IDS, rf_default = "auto")
    m = merged(d)
    assert m["content"] == CHANNEL + "analysis" + MESSAGE + "Need weather." + END, m
    assert o.made_tool_calls and not o.reasoning_active


def test_harmony_budget_and_control():
    d, job, _ = replay(request(thinking_budget_tokens = 2), ANSWER, START + "assistant", eos = RETURN,
                       harmony = CONTROL_IDS, rf_default = "auto")
    assert job.injected == [BUDGET_END], job.injected
    # /control while still in the analysis header: deferred until its body opens
    d, job, o = replay(request(), ANSWER, START + "assistant", eos = RETURN, control_at = 0,
                       harmony = CONTROL_IDS, rf_default = "auto")
    assert d[1] == {"_control": True}, d
    assert job.injected == [BUDGET_END], job.injected
    # In the final answer there is nothing to end
    d, job, o = replay(request(), ANSWER, START + "assistant", eos = RETURN, control_at = 10,
                       harmony = CONTROL_IDS, rf_default = "auto")
    assert {"_control": False} in d and job.injected == [], (d, job.injected)


def test_harmony_continue_prime():
    # Continuing a final message: the text is content
    d, _, _ = replay(request(), h(" world."), START + "assistant" + CHANNEL + "final" + MESSAGE + "Hello",
                     eos = RETURN, harmony = CONTROL_IDS, rf_default = "auto")
    assert merged(d) == {"content": " world."}, d
    # Continuing the analysis: reasoning, then the answer
    d, _, _ = replay(request(), h(" more", END, START, "assistant", CHANNEL, "final", MESSAGE, "ok"),
                     START + "assistant" + CHANNEL + "analysis" + MESSAGE + "Plan", eos = RETURN,
                     harmony = CONTROL_IDS, rf_default = "auto")
    assert merged(d) == {"reasoning_content": " more", "content": "ok"}, d
    # Generation prompt: the model's first token continues the header (a call in the role slot)
    d, _, o = replay(request(tools = TOOLS, stream = False), h(" to=functions.get_weather", CHANNEL, "commentary json",
                     MESSAGE, '{"city": "X"}'), START + "assistant", eos = CALL, harmony = CONTROL_IDS, rf_default = "auto")
    assert o.made_tool_calls and merged(d)["tool_calls"][0]["function"]["name"] == "get_weather", d


# -- load-time format resolution, /props, DRY, stop strings --------------------------------------

def stub_load(template: str, vocab: dict, chat_format = "auto", rf = None):
    S.state.tokenizer = SimpleNamespace(hf_tokenizer = SimpleNamespace(chat_template = template),
                                        single_id = vocab.get)
    S.state.has_chat_template = True
    args = SimpleNamespace(chat_format = chat_format, reasoning_format = rf)
    S.resolve_chat_format(args)
    return S.state.control_ids, S.state.reasoning_default


GPT_OSS_TEMPLATE = "{{- '<|start|>assistant<|channel|>final<|message|>' }}"


def test_resolve_chat_format():
    assert stub_load(GPT_OSS_TEMPLATE, IDS) == (CONTROL_IDS, "auto")
    assert stub_load(GPT_OSS_TEMPLATE, IDS, rf = "none") == (CONTROL_IDS, "none")
    assert stub_load(GPT_OSS_TEMPLATE, IDS, chat_format = "plain") == (None, "none")
    qwen = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3}
    assert stub_load("<|im_start|>assistant\n<think>", qwen) == (None, "none")
    assert stub_load("<|im_start|>assistant\n<think>", qwen, rf = "auto") == (None, "auto")
    # Forced on a vocabulary that has the tokens but a template without channels
    assert stub_load("<|start|>assistant<|message|>", IDS, chat_format = "harmony")[0] == CONTROL_IDS


def test_dry_breakers_get_control_ids():
    use_format(CONTROL_IDS)
    out = S.harmony_breakers(torch.tensor([5, 200007], dtype = torch.long)).tolist()
    assert out == sorted(set([5] + list(CONTROL_IDS))), out
    use_format(None)
    assert S.harmony_breakers(torch.tensor([5])).tolist() == [5]


def test_props_and_stop_strings():
    from fastapi.testclient import TestClient
    client = TestClient(S.app)
    saved = S.state.args, S.state.model_name
    S.state.args = SimpleNamespace(model_dir = "/m", autosplit_max_batch_size = 4, ngram_ram = False, api_key = None)
    S.state.model_name = "m"
    use_format(CONTROL_IDS); S.state.reasoning_default = "auto"
    S.state.tokenizer = SimpleNamespace(hf_tokenizer = SimpleNamespace(chat_template = GPT_OSS_TEMPLATE + " tool_call tools"))
    try:
        p = client.get("/props").json()
        assert p["chat_format"] == "harmony" and p["reasoning_format_default"] == "auto", p
        assert p["chat_template_caps"]["supports_tool_calls"] and not p["chat_template_caps"]["supports_parallel_tool_calls"]
        r = client.post("/v1/chat/completions", json = {"messages": [{"role": "user", "content": "x"}], "stop": ["<|end|>"]})
        assert r.status_code == 400 and "Harmony control" in r.json()["detail"], r.text
    finally:
        S.state.args, S.state.model_name = saved
        use_format(None); S.state.reasoning_default = None


def test_continued_field():
    use_format(CONTROL_IDS)
    try:
        assert S.continued_field([{"role": "assistant", "content": "", "thinking": "Plan"}]) == "thinking"
        assert S.continued_field([{"role": "assistant", "content": "Ans", "thinking": "Plan"}]) is True
        assert S.continued_field([{"role": "user", "content": "q"}]) is True
    finally:
        use_format(None)
    assert S.continued_field([{"role": "assistant", "content": "", "thinking": "Plan"}]) is True


def test_chat_prompt_kwargs():
    """reasoning_effort reaches the template unless chat_template_kwargs sets it; a thinking-only
    continuation on Harmony continues the "thinking" field."""
    seen = {}

    class Tok:
        def hf_chat_template(self, messages, add_generation_prompt = True, **kw):
            seen.clear(); seen.update(kw); seen["messages"] = messages
            return torch.tensor([[1, 2]])
    saved = S.state.tokenizer, S.state.has_chat_template, S.state.default_template_kwargs
    S.state.tokenizer, S.state.has_chat_template, S.state.default_template_kwargs = Tok(), True, {}
    try:
        S.chat_prompt_ids(request(reasoning_effort = "high"))
        assert seen.get("reasoning_effort") == "high", seen
        S.chat_prompt_ids(request(reasoning_effort = "high", chat_template_kwargs = {"reasoning_effort": "low"}))
        assert seen.get("reasoning_effort") == "low", seen
        S.chat_prompt_ids(request())
        assert "reasoning_effort" not in seen, seen
        use_format(CONTROL_IDS)
        msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "reasoning_content": "Plan"}]
        S.chat_prompt_ids(request(messages = msgs, continue_final_message = True))
        assert seen.get("continue_final_message") == "thinking" and seen["messages"][-1].get("thinking") == "Plan", seen
    finally:
        S.state.tokenizer, S.state.has_chat_template, S.state.default_template_kwargs = saved
        use_format(None)



def test_review_fixes_server():
    # -ctk default does not override the request's reasoning_effort
    seen = {}

    class Tok:
        def hf_chat_template(self, messages, add_generation_prompt = True, **kw):
            seen.clear(); seen.update(kw)
            return torch.tensor([[1, 2]])
    saved = S.state.tokenizer, S.state.has_chat_template, S.state.default_template_kwargs
    S.state.tokenizer, S.state.has_chat_template = Tok(), True
    S.state.default_template_kwargs = {"reasoning_effort": "low"}
    try:
        S.chat_prompt_ids(request(reasoning_effort = "high"))
        assert seen["reasoning_effort"] == "high", seen
        S.chat_prompt_ids(request())
        assert seen["reasoning_effort"] == "low", seen
    finally:
        S.state.tokenizer, S.state.has_chat_template, S.state.default_template_kwargs = saved
    # Stop strings: containing a control string -> 400; <|return|>/<|call|> dropped silently
    from fastapi.testclient import TestClient
    client = TestClient(S.app)
    saved = S.state.args, S.state.has_chat_template
    S.state.args = SimpleNamespace(api_key = None)
    use_format(CONTROL_IDS); S.state.has_chat_template = False
    try:
        r = client.post("/v1/chat/completions", json = {"messages": [{"role": "user", "content": "x"}], "stop": "<|end|>\n"})
        assert r.status_code == 400 and "Harmony control" in r.json()["detail"], r.text
        r = client.post("/v1/chat/completions", json = {"messages": [{"role": "user", "content": "x"}], "stop": ["<|return|>", "<|call|>"]})
        assert r.status_code == 400 and "no chat template" in r.json()["detail"], r.text      # got past the stop check
    finally:
        S.state.args, S.state.has_chat_template = saved
        use_format(None)
    # Harmony adds <|return|>/<|call|> to the stop tokens when generation_config lacks them
    S.state.stop_token_ids = [200002]
    stub_load(GPT_OSS_TEMPLATE, IDS)
    assert S.state.stop_token_ids == [200002, 200012], S.state.stop_token_ids
    use_format(None); S.state.reasoning_default, S.state.stop_token_ids = None, []


def test_harmony_piece_path_through_chat_output():
    # One multi-token chunk (accepted drafts) holding a literal "<|end|>" in ordinary tokens and then
    # a real <|end|>: the server passes each token's piece, so the split is exact
    pieces = {2001: "the ", 2002: "<|", 2003: "end", 2004: "|>", 2005: " tok", 2006: "final", 2007: "ok"}
    pieces.update({v: k for k, v in IDS.items()})
    chunks = [(CHANNEL + "analysis" + MESSAGE, [IDS[CHANNEL], 1, IDS[MESSAGE]]),
              ("the <|end|> tok" + END + START, [2001, 2002, 2003, 2004, 2005, IDS[END], IDS[START]]),
              ("assistant" + CHANNEL + "final" + MESSAGE + "ok", [3, IDS[CHANNEL], 2006, IDS[MESSAGE], 2007])]
    pieces.update({1: "analysis", 3: "assistant"})
    setup(START + "assistant", harmony = CONTROL_IDS, rf_default = "auto")
    S.state.tokenizer.pieces = pieces
    job = FakeJob()
    out = S.ChatOutput(request(), torch.tensor([[1, 200006, 2]], dtype = torch.long), job)
    acc = {}
    for k, (text, ids) in enumerate(chunks):
        r = {"text": text, "token_ids": torch.tensor([ids])}
        if k == len(chunks) - 1:
            r.update(eos = True, eos_reason = "stop_token", eos_triggering_token_str = RETURN)
        S.merge_delta(acc, out.feed(r))
    S.merge_delta(acc, out.flush())
    assert acc == {"reasoning_content": "the <|end|> tok", "content": "ok"}, acc


# -- Muse-Glimmer (L-037) -----------------------------------------------------------------------------

import harmony as Hm
GL = {"<|start|>": 200022, "<|message|>": 200023, "<|eom|>": 200007, "<|eot|>": 200008}
GL_IDS = {v: k for k, v in GL.items()}


def g(*parts):
    return [(p, [GL[p]]) if p in GL else (p, 1) for p in parts]


def test_glimmer_reasoning_answer_and_call():
    d, _, o = replay(request(), g(" to=self", "<|message|>", "Paris.", "<|eom|>", "<|start|>", "assistant to=user",
                                  "<|message|>", "Paris"), "<|start|>assistant", eos = "<|eot|>",
                     harmony = GL_IDS, fmt = Hm.GLIMMER, rf_default = "auto")
    assert merged(d) == {"reasoning_content": "Paris.", "content": "Paris"}, d
    body = '<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Lisboa</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
    for stream in (True, False):
        d, _, o = replay(request(tools = TOOLS, stream = stream), g(" to=get_weather", "<|message|>", body),
                         "<|start|>assistant", eos = "<|eot|>", harmony = GL_IDS, fmt = Hm.GLIMMER, rf_default = "auto")
        m = merged(d)
        assert m["tool_calls"][0]["function"]["name"] == "get_weather" and \
            json.loads(m["tool_calls"][0]["function"]["arguments"]) == {"city": "Lisboa"}, m
        assert o.made_tool_calls


def test_glimmer_budget_effort_continuation_detection():
    d, job, _ = replay(request(thinking_budget_tokens = 1), g(" to=self", "<|message|>", "a", "b"), "<|start|>assistant",
                       eos = "<|eot|>", harmony = GL_IDS, fmt = Hm.GLIMMER, rf_default = "auto")
    assert job.injected == [Hm.GLIMMER.budget_end], job.injected
    use_format(GL_IDS, Hm.GLIMMER)
    try:
        assert S.continued_field([{"role": "assistant", "content": "", "reasoning_content": "R"}]) == "reasoning_content"
        seen = {}

        class Tok:
            def hf_chat_template(self, messages, add_generation_prompt = True, **kw):
                seen.update(kw)
                return torch.tensor([[1]])
        saved = S.state.tokenizer, S.state.has_chat_template, S.state.default_template_kwargs
        S.state.tokenizer, S.state.has_chat_template, S.state.default_template_kwargs = Tok(), True, {}
        try:
            S.chat_prompt_ids(request(reasoning_effort = "low"))
            assert seen.get("reasoning_strength") == "low" and "reasoning_effort" not in seen, seen
        finally:
            S.state.tokenizer, S.state.has_chat_template, S.state.default_template_kwargs = saved
    finally:
        use_format(None)
    muse_template = "<|start|>assistant to=self<|message|>{{ r }}<|eom|><|start|>assistant to=user<|message|>"
    S.state.stop_token_ids = [200001, 200008]
    ids, rf = stub_load(muse_template, GL)
    assert ids == GL_IDS and S.state.msg_format is Hm.GLIMMER and rf == "auto", (ids, rf)
    assert S.chat_format() == "glimmer"
    use_format(None); S.state.reasoning_default, S.state.stop_token_ids = None, []


# -- exact injection tracking (L-037) -------------------------------------------------------------------

class CountingJob(FakeJob):
    """FakeJob with the Job counters the server reads: new_tokens, rq_new_tokens, forced_ids/index."""
    def __init__(self, inject_len):
        super().__init__()
        self.new_tokens, self.rq_new_tokens, self.forced_ids, self.forced_index = 0, 0, None, 0
        self.inject_len = inject_len

    def constrain_output_now(self, text):
        super().constrain_output_now(text)
        self.forced_ids = torch.zeros((1, self.inject_len), dtype = torch.long)


def test_tracked_injection_through_chat_output():
    """/control while the model, a few tokens ahead of the server, already opened its answer: the
    injected end lands inside the answer and is dropped, so the answer has no blank-line break."""
    for fmt, ids, tail, own, inj in (
            (Hm.HARMONY, CONTROL_IDS, START + "assistant",
             [(END, [IDS[END]]), (START, [IDS[START]]), ("assistant", [2]), (CHANNEL, [IDS[CHANNEL]]), ("final", [3]),
              (MESSAGE, [IDS[MESSAGE]]), ("Ans", [4])],
             [(END, [IDS[END]]), (START, [IDS[START]]), ("assistant", [5]), (CHANNEL, [IDS[CHANNEL]]), ("final", [6]),
              (MESSAGE, [IDS[MESSAGE]])]),
            (Hm.GLIMMER, GL_IDS, "<|start|>assistant",
             [("<|eom|>", [GL["<|eom|>"]]), ("<|start|>", [GL["<|start|>"]]), ("assistant to=user", [2]),
              ("<|message|>", [GL["<|message|>"]]), ("Ans", [4])],
             [("<|eom|>", [GL["<|eom|>"]]), ("<|start|>", [GL["<|start|>"]]), ("assistant to=user", [5]),
              ("<|message|>", [GL["<|message|>"]])])):
        setup(tail, harmony = ids, fmt = fmt, rf_default = "auto")
        pieces = dict(ids)
        pieces.update({1: "think", 2: "assistant" if fmt is Hm.HARMONY else "assistant to=user", 3: "final", 4: "Ans",
                       5: "assistant" if fmt is Hm.HARMONY else "assistant to=user", 6: "final", 7: " more",
                       8: "analysis" if fmt is Hm.HARMONY else " to=self"})
        S.state.tokenizer.pieces = pieces
        job = CountingJob(len(inj))
        out = S.ChatOutput(request(), torch.tensor([[1, list(ids)[0], 2]]), job)
        head = [(CHANNEL, [IDS[CHANNEL]]), ("analysis", [8]), (MESSAGE, [IDS[MESSAGE]]), ("think", [1])] if fmt is Hm.HARMONY \
            else [(" to=self", [8]), ("<|message|>", [GL["<|message|>"]]), ("think", [1])]
        acc = {}
        for text, tid in head:
            S.merge_delta(acc, out.feed({"text": text, "token_ids": torch.tensor([tid])}))
        # The job already sampled the model's own end of reasoning and answer start (not delivered yet)
        job.new_tokens = len(head) + len(own)
        assert out.end_reasoning() and out.inject_window == (len(head) + len(own), len(head) + len(own) + len(inj))
        for text, tid in own + inj + [(" more", [7])]:
            S.merge_delta(acc, out.feed({"text": text, "token_ids": torch.tensor([tid])}))
        S.merge_delta(acc, out.flush())
        assert acc == {"reasoning_content": "think", "content": "Ans more"}, (fmt.name, acc)
        assert out.inject_window is None and not out.harmony.inject_pending
    use_format(None)



def test_injection_window_ending_inside_a_chunk():
    """The last injected token and the model's next tokens in one chunk (accepted drafts): the chunk is
    split at the window's end, so a call that opens right after the injection streams at once."""
    setup(START + "assistant", harmony = CONTROL_IDS, rf_default = "auto")
    S.state.tokenizer.pieces = dict(CONTROL_IDS) | {1: "think", 8: "analysis", 5: "assistant", 6: "final", 7: "Ok",
                                                    9: "assistant", 10: "commentary to=functions.get_weather json",
                                                    11: '{"city": "X"}'}
    job = CountingJob(6)
    out = S.ChatOutput(request(tools = TOOLS), torch.tensor([[1, IDS[START], 2]]), job)
    head = [(CHANNEL, [IDS[CHANNEL]]), ("analysis", [8]), (MESSAGE, [IDS[MESSAGE]]), ("think", [1])]
    for text, tid in head:
        out.feed({"text": text, "token_ids": torch.tensor([tid])})
    job.new_tokens = len(head)
    assert out.end_reasoning() and out.inject_window == (4, 10)
    inj = [END, START, "assistant", CHANNEL, "final", MESSAGE]
    inj_ids = [IDS[END], IDS[START], 5, IDS[CHANNEL], 6, IDS[MESSAGE]]
    after = ["Ok", END, START, "assistant", CHANNEL, "commentary to=functions.get_weather json", MESSAGE]
    after_ids = [7, IDS[END], IDS[START], 9, IDS[CHANNEL], 10, IDS[MESSAGE]]
    d = out.feed({"text": "".join(inj + after), "token_ids": torch.tensor([inj_ids + after_ids])})
    assert out.inject_window is None and not out.harmony.inject_pending
    assert d.get("content") == "Ok" and d["tool_calls"][0]["function"]["name"] == "get_weather", d
    use_format(None)


def test_injected_end_after_utf8_repair_cuts_a_held_call():
    """Audit A1 (2026-11-11), through ChatOutput: /control while the model, ahead of the server, already
    opened a tool call; the injected <|eom|> lands after two lone bytes of a 4-byte character, so the
    chunk's text is the job's repaired decode ('\\ufffd<|eom|>'), not its pieces. The cut call is dropped
    (it used to come back as tool_calls), with and without streaming; the model's own end keeps it."""
    run_tools = [{"type": "function", "function": {"name": "run", "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}}}}}]
    call = '<atem:invoke name="run"><atem:parameter name="command">echo ok</atem:parameter>'
    for stream in (True, False):
        for own_end in (False, True):
            setup(START + "assistant", harmony = GL_IDS, fmt = Hm.GLIMMER, rf_default = "auto")
            pieces = dict(GL_IDS) | {101: " to=self", 102: "think", 103: "assistant to=run",
                                     104: call + ("</atem:invoke>" if own_end else ""), 183: "\ufffd", 253: "\ufffd"}
            S.state.tokenizer.pieces = pieces
            job = CountingJob(4)
            out = S.ChatOutput(request(tools = run_tools, stream = stream), torch.tensor([[GL["<|start|>"]]]), job)

            def feed(ids, text = None):
                return out.feed({"text": text if text is not None else "".join(pieces[i] for i in ids),
                                 "token_ids": torch.tensor([ids])})

            acc = {}
            S.merge_delta(acc, feed([101, GL["<|message|>"], 102]))
            own = [GL["<|eom|>"], GL["<|start|>"], 103, GL["<|message|>"], 104]
            job.new_tokens = 3 + len(own) + 2
            if own_end:
                # The model ended the call itself; no injection was queued before it
                S.merge_delta(acc, feed(own))
                S.merge_delta(acc, feed([183, 253, GL["<|eom|>"]], "\ufffd<|eom|>"))
                S.merge_delta(acc, out.flush())
                assert [c["function"]["name"] for c in acc.get("tool_calls", [])] == ["run"], acc
                continue
            assert out.end_reasoning() and out.inject_window == (10, 14)
            S.merge_delta(acc, feed(own))
            assert out.harmony.route == "held_tool"
            S.merge_delta(acc, feed([183, 253, GL["<|eom|>"]], "\ufffd<|eom|>"))
            S.merge_delta(acc, feed([GL["<|start|>"], 105, GL["<|message|>"]], "<|start|>assistant to=user<|message|>"))
            S.merge_delta(acc, out.flush())
            assert "tool_calls" not in acc, (stream, acc)
    use_format(None)

if __name__ == "__main__":
    if "--record" in sys.argv:
        print(json.dumps(plain_cases()))
        sys.exit(0)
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
    sys.stdout.flush()
    import os
    os._exit(1 if failed else 0)
