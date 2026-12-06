"""
Request messages -> chat template messages.

OpenAI message content may be a string or a list of typed parts. Text-only content is
flattened to a string (what every chat template handles). When a message carries images, its
content stays a list of parts in the HF multimodal form ({"type": "text", "text": ...} and
{"type": "image"}), so the model's template renders its own image placeholder, and the image
bytes are returned separately, in document order, for the vision tower.

Only data: URLs are accepted (the llama.cpp WebUI sends base64 data URLs); fetching remote URLs
from the server is out of scope. Fields the template reads for tool use pass through
(tool_call_id, name), and assistant tool_calls get their JSON-string arguments parsed into the
mapping templates iterate.
"""

import base64
import binascii
import json
from typing import Any

from fastapi import HTTPException

from harmony import GLIMMER, HARMONY, parse_history
from reasoning import split_reasoning

# Keys copied verbatim from the request message to the template message
PASSTHROUGH_KEYS = ("tool_call_id", "name")


def _image_url(part: dict) -> str | None:
    """The URL of an image part ({"type": "image_url", "image_url": {"url": ...}} or the bare
    string form some clients send), or None when the part is not an image."""
    if part.get("type") != "image_url" and "image_url" not in part:
        return None
    iu = part.get("image_url")
    url = iu.get("url") if isinstance(iu, dict) else iu
    if not isinstance(url, str) or not url:
        raise HTTPException(400, "image_url part without a url")
    return url


def decode_data_url(url: str) -> bytes:
    """Bytes of a base64 data: URL (data:image/png;base64,...)."""
    if not url.startswith("data:"):
        raise HTTPException(400, "Only base64 data: URLs are supported for images, not remote URLs")
    header, sep, payload = url.partition(",")
    if not sep or not header.endswith(";base64"):
        raise HTTPException(400, "Image data URL must be base64-encoded (data:<mime>;base64,...)")
    try:
        data = base64.b64decode(payload, validate = True)
    except (binascii.Error, ValueError):
        raise HTTPException(400, "Image data URL has invalid base64")
    if not data:
        raise HTTPException(400, "Image data URL is empty")
    return data


def _content(content: Any, role: str, images: list[bytes]) -> str | list[dict]:
    """Template content for one message, appending its images' bytes to images."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    parts: list[dict] = []
    has_image = False
    for part in content:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "text":
            parts.append({"type": "text", "text": part.get("text", "")})
            continue
        if ptype in ("video", "video_url", "input_audio", "audio"):
            raise HTTPException(400, f"Content part type {ptype!r} is not supported")
        url = _image_url(part)
        if url is None:
            continue
        if role == "system":
            raise HTTPException(400, "System messages cannot contain images")
        images.append(decode_data_url(url))
        parts.append({"type": "image"})
        has_image = True
    if not has_image:
        return "".join(p["text"] for p in parts)
    return parts


def text_of(content: str | list[dict]) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if p.get("type") == "text")


def template_message(m: dict, images: list[bytes], chat_format: str = "plain") -> dict:
    """One request message as the chat template sees it. Assistant reasoning goes to the
    reasoning_content field templates read (Qwen3.x renders it inside <think>); clients that
    store the raw output send it inline, so a </think> in the content is split out the same way.
    chat_format "harmony" (gpt-oss) instead fills the template's "thinking" field and parses raw
    Harmony output (see _harmony_assistant)."""
    role = m.get("role", "user")
    msg = {"role": role, "content": _content(m.get("content"), role, images)}
    if role == "assistant":
        msg["content"] = text_of(msg["content"])
        if chat_format == "harmony":
            _harmony_assistant(m, msg)
        elif chat_format == "glimmer":
            _glimmer_assistant(m, msg)
        else:
            reasoning = m.get("reasoning_content")
            if not isinstance(reasoning, str):
                reasoning, msg["content"] = split_reasoning(msg["content"])
            if reasoning:
                msg["reasoning_content"] = reasoning
    for key in PASSTHROUGH_KEYS:
        if key in m:
            msg[key] = m[key]
    if m.get("tool_calls"):
        msg["tool_calls"] = template_tool_calls(m["tool_calls"])
        if chat_format == "harmony" and msg.get("thinking") and msg["content"]:
            # The gpt-oss template refuses a call message with both: it renders one analysis
            # message before the call. Keep both texts, the preamble after the reasoning
            msg["thinking"] = msg["thinking"] + "\n\n" + msg["content"]
            msg["content"] = ""
        elif chat_format == "glimmer" and msg["content"]:
            # The Muse-Glimmer template renders only the reasoning and the calls of a call message:
            # keep the text that came with the calls in the reasoning
            msg["reasoning_content"] = "\n\n".join(x for x in (msg.get("reasoning_content"), msg["content"]) if x)
            msg["content"] = ""
    return msg


def _harmony_assistant(m: dict, msg: dict):
    """Assistant history for a Harmony template (gpt-oss): reasoning goes to "thinking", the field
    it reads (reasoning_content is ignored there, and the analysis before a tool call would be
    lost); content still holding raw Harmony output (a client that stores the raw text, or
    reasoning_format "none") is split into thinking and answer, since the template refuses channel
    markup in content. No </think> splitting: Harmony has no think tags."""
    thinking = m.get("reasoning_content")
    if not isinstance(thinking, str):
        thinking = m.get("thinking") if isinstance(m.get("thinking"), str) else None
    content = msg["content"]
    if HARMONY.looks_like(content):
        parsed_thinking, content = parse_history(content)
        thinking = thinking or parsed_thinking
    if thinking and HARMONY.looks_like(thinking):
        # Reasoning stored with markup (the template refuses channel tags in "thinking" too)
        t, c = parse_history(thinking)
        thinking = "\n\n".join(x for x in (t, c) if x)
    msg["content"] = content
    if thinking:
        msg["thinking"] = thinking


def template_tool_calls(calls: Any) -> list[dict]:
    """Assistant tool_calls as templates read them. OpenAI clients send function.arguments as a
    JSON string; the templates iterate it as a mapping (Qwen: tool_call.arguments|items)."""
    if not isinstance(calls, list):
        raise HTTPException(400, "tool_calls must be a list")
    out = []
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            raise HTTPException(400, "Each tool call needs a function object")
        fn = dict(call["function"])
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                raise HTTPException(400, f"tool call {fn.get('name')!r}: arguments is not valid JSON")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise HTTPException(400, f"tool call {fn.get('name')!r}: arguments must be a JSON object")
        fn["arguments"] = args
        out.append({**call, "function": fn})
    return out


def _glimmer_assistant(m: dict, msg: dict):
    """Assistant history for the Muse-Glimmer template: reasoning stays in reasoning_content (the
    field it reads); content still holding raw Glimmer output (" to=self<|message|>...<|eom|>...")
    is split into reasoning and answer, since the template would put that markup into the prompt as
    real control tokens. No </think> splitting."""
    reasoning = m.get("reasoning_content")
    if not isinstance(reasoning, str):
        reasoning = None
    content = msg["content"]
    if GLIMMER.looks_like(content):
        parsed, content = parse_history(content, GLIMMER)
        reasoning = reasoning or parsed
    if reasoning and GLIMMER.looks_like(reasoning):
        r, c = parse_history(reasoning, GLIMMER)
        reasoning = "\n\n".join(x for x in (r, c) if x)
    msg["content"] = content
    if reasoning:
        msg["reasoning_content"] = reasoning


def normalize_messages(raw: list[dict], chat_format: str = "plain") -> tuple[list[dict], list[bytes]]:
    """(template messages, image bytes in document order)."""
    images: list[bytes] = []
    messages = [template_message(m, images, chat_format) for m in raw]
    if chat_format == "harmony":
        messages = harmony_history(messages)
    return messages, images


def harmony_history(messages: list[dict]) -> list[dict]:
    """Message list fixes for the gpt-oss template, which reads only messages[0] as the
    system/developer instructions and only the first tool call of an assistant message:

    - leading system/developer messages are merged into one (the template drops all but the
      first); a later one is appended to that opening block, marked as sent later in the
      conversation (the maintainer's decision on the 2026-12-01 review, R-022: the template would
      drop it silently);
    - an assistant message with several tool_calls becomes one message per call, each followed
      by its tool result (by tool_call_id, else in order), so every result is attributed to its
      own function. A result that matches no call is an error (HTTP 400), with one call too
      (R-024: a single call took any result)."""
    out: list[dict] = []
    i = 0
    lead = []
    while i < len(messages) and messages[i]["role"] in ("system", "developer"):
        lead.append(messages[i])
        i += 1
    rest: list[dict] = []
    late: list[str] = []
    late_msgs: list[dict] = []
    while i < len(messages):
        m = messages[i]
        i += 1
        if m["role"] in ("system", "developer"):
            late_msgs.append(m)
            text = text_of(m["content"])
            if text:
                late.append(text)
            continue
        calls = m.get("tool_calls") or []
        if m["role"] != "assistant" or not calls:
            rest.append(m)
            continue
        results = []
        while i < len(messages) and messages[i]["role"] == "tool":
            results.append(messages[i])
            i += 1
        if len(calls) == 1:
            _match_results(calls, results)   # validation only: the message stays as sent
            rest.append(m)
            rest += results
        else:
            rest += _interleave_calls(m, calls, results)
    if len(lead) > 1 or late:
        # Merging keeps text only: an image in an instruction would vanish from the prompt while
        # still counted among the request's images (2026-12-01 re-check). gpt-oss reads no images
        if any(not isinstance(m["content"], str) and any(p.get("type") != "text" for p in m["content"])
               for m in lead + late_msgs):
            raise HTTPException(400, "images in system/developer messages are not supported with "
                                     "Harmony (gpt-oss) when instructions have to be merged")
        texts = [t for t in (text_of(m["content"]) for m in lead) if t]
        texts += [f"(Instruction sent later in the conversation:)\n{t}" for t in late]
        role = lead[0]["role"] if lead else "system"
        out.append({"role": role, "content": "\n\n".join(texts)})
    else:
        out += lead
    return out + rest


def _match_results(calls: list[dict], results: list[dict]) -> tuple[bool, dict]:
    """Check tool results against the calls of one assistant message; (by_id, matched)."""
    ids = [c.get("id") for c in calls]
    with_id = [bool(r.get("tool_call_id")) for r in results]
    if any(with_id) and not all(with_id):
        raise HTTPException(400, "tool results must all carry tool_call_id, or none")
    if all(ids) and len(set(ids)) < len(ids):
        raise HTTPException(400, "duplicate tool call ids in one assistant message")
    by_id = all(ids) and all(with_id)
    if any(with_id) and not by_id:
        raise HTTPException(400, "tool results carry tool_call_id but the tool calls have no ids")
    if by_id:
        known = set(ids)
        for r in results:
            if r["tool_call_id"] not in known:
                raise HTTPException(400, f"tool result {r['tool_call_id']!r} matches no tool call of the "
                                         f"preceding assistant message")
        seen = [r["tool_call_id"] for r in results]
        if len(set(seen)) < len(seen):
            raise HTTPException(400, "more than one tool result for the same tool_call_id")
        return True, {cid: [r for r in results if r["tool_call_id"] == cid] for cid in ids}
    if len(results) > len(calls):
        raise HTTPException(400, f"{len(results)} tool results for {len(calls)} tool calls")
    return False, {k: [results[k]] if k < len(results) else [] for k in range(len(calls))}


def _interleave_calls(m: dict, calls: list[dict], results: list[dict]) -> list[dict]:
    ids = [c.get("id") for c in calls]
    by_id, matched = _match_results(calls, results)
    out = []
    for k, call in enumerate(calls):
        msg = {"role": "assistant", "content": "", "tool_calls": [call]}
        if k == 0:
            msg["content"] = m.get("content", "")
            if m.get("thinking"):
                msg["thinking"] = m["thinking"]
        out.append(msg)
        out += matched[ids[k] if by_id else k]
    return out


def substitute_placeholders(rendered: str, placeholder: str, aliases: list[str]) -> str:
    """Replace each occurrence of the template's image placeholder, in order, with the
    corresponding embedding alias. The counts must match."""
    count = rendered.count(placeholder)
    if count != len(aliases):
        raise HTTPException(
            400,
            f"The chat template rendered {count} image placeholder(s) for {len(aliases)} image(s)"
        )
    pieces = rendered.split(placeholder)
    out = [pieces[0]]
    for alias, piece in zip(aliases, pieces[1:]):
        out += [alias, piece]
    return "".join(out)
