#!/usr/bin/env python3
"""Tests for reasoning.py. No GPU, model or pytest needed: python test_reasoning.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reasoning import ReasoningSplitter, split_reasoning


def run(text: str, opened: bool, pieces: list[int] | None = None) -> tuple[str, str]:
    """Feed text in every given piece size (default: all sizes 1..len) and check they agree."""
    results = set()
    for size in pieces or range(1, len(text) + 1):
        s = ReasoningSplitter(opened)
        r = c = ""
        for i in range(0, len(text), size):
            dr, dc = s.feed(text[i:i + size])
            r += dr
            c += dc
        dr, dc = s.flush()
        results.add((r + dr, c + dc))
    assert len(results) == 1, f"chunking changed the split: {results}"
    return results.pop()


def test_template_opened_think():
    # Qwen3.x: the generation prompt ends with "<think>\n", the model only closes the block
    assert run("pensando\n17*23 = 391\n</think>\n\n391", True) == ("pensando\n17*23 = 391", "391")


def test_model_emits_open_tag():
    assert run("<think>\nhmm\n</think>\n\nOlá!", False) == ("hmm", "Olá!")
    assert run("\n\n<think>x</think>y", False) == ("x", "y")


def test_no_reasoning():
    assert run("Olá, *mundo*!", False) == ("", "Olá, *mundo*!")
    # Only a leading <think> opens reasoning; a later one is literal content
    assert run("Use a tag <think> assim.", False) == ("", "Use a tag <think> assim.")
    # A short output that is a prefix of the open tag must still come out as content
    assert run("<th", False) == ("", "<th")


def test_unterminated_reasoning():
    # Output cut by max_tokens inside the reasoning block stays reasoning
    assert run("pensando em </thi", True) == ("pensando em </thi", "")


def test_empty_reasoning_block():
    # enable_thinking=false style output, or the model skipping thought
    assert run("<think>\n\n</think>\n\nResposta", False) == ("", "Resposta")


def test_close_tag_split_across_chunks():
    assert run("abc</think>def", True, pieces = [1, 2, 3, 4, 5]) == ("abc", "def")


def test_content_keeps_inner_whitespace():
    assert run("r</think>\n\nLinha 1\n\nLinha 2\n", True) == ("r", "Linha 1\n\nLinha 2\n")


def test_split_history_message():
    # Raw content as stored by clients that do not parse reasoning
    assert split_reasoning("pensando\n</think>\n\n391") == ("pensando", "391")
    assert split_reasoning("<think>\nhmm\n</think>\n\nOlá") == ("hmm", "Olá")
    assert split_reasoning("Sem raciocínio") == (None, "Sem raciocínio")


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
