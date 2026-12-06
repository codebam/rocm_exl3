#!/usr/bin/env python3
"""Load-time chunk size (model_init -chunk_size) against the prefill chunk size. No GPU, model or
pytest needed: python test_load_chunk_size.py

The load's measuring forward and Model.warmup run at -chunk_size and their transient peak stays
reserved, while the Generator never runs a forward longer than -pcs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server as S


def test_unset_follows_the_prefill_chunk():
    assert S.load_chunk_size(None, 1024) == 1024
    assert S.load_chunk_size(None, 2048) == 2048


def test_explicit_larger_value_is_kept():
    assert S.load_chunk_size(4096, 1024) == 4096


def test_explicit_smaller_value_is_raised_to_the_prefill_chunk():
    assert S.load_chunk_size(512, 1024) == 1024


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
