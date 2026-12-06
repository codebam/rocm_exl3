#!/usr/bin/env python3
"""VRAM headroom check after warmup (R-019). No GPU, model or pytest needed: python test_headroom.py

Below the floor the server refuses to start only with PyTorch expandable segments on ROCm, where a
nearly full device returned garbage with no error; otherwise it warns. A floor of 0 disables it."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server as S


def test_enough_is_ok_and_reports_every_device():
    level, msg = S.vram_headroom_verdict({0: 900, 1: 4000}, expandable = True, hip = True)
    assert level == "ok", msg
    assert "cuda:0 900 MiB" in msg and "cuda:1 4000 MiB" in msg


def test_low_with_expandable_on_rocm_is_fatal():
    level, msg = S.vram_headroom_verdict({0: 20}, expandable = True, hip = True)
    assert level == "fatal", msg
    assert "cuda:0 20 MiB" in msg and "R-019" in msg and "EXL3_SERVER_MIN_FREE_VRAM_MB=0" in msg


def test_low_without_expandable_only_warns():
    level, msg = S.vram_headroom_verdict({0: 50}, expandable = False, hip = True)
    assert level == "warn", msg
    assert "cuda:0 50 MiB" in msg


def test_low_on_cuda_only_warns():
    level, _ = S.vram_headroom_verdict({0: 20}, expandable = True, hip = False)
    assert level == "warn"


def test_only_the_low_device_is_named():
    level, msg = S.vram_headroom_verdict({0: 5000, 1: 100}, expandable = False, hip = True)
    assert level == "warn" and "cuda:1 100 MiB" in msg and "cuda:0" not in msg


def test_floor_is_a_strict_lower_bound():
    assert S.vram_headroom_verdict({0: 256}, expandable = True, hip = True)[0] == "ok"
    assert S.vram_headroom_verdict({0: 255}, expandable = True, hip = True)[0] == "fatal"


def test_floor_zero_disables():
    assert S.vram_headroom_verdict({0: 0}, expandable = True, hip = True, floor = 0)[0] == "ok"


def test_custom_floor():
    assert S.vram_headroom_verdict({0: 300}, expandable = True, hip = True, floor = 512)[0] == "fatal"


def test_no_warmup_label():
    _, msg = S.vram_headroom_verdict({0: 900}, expandable = False, hip = True,
                                     when = "after load (no warmup: optimistic)")
    assert "after load (no warmup: optimistic)" in msg


def test_floor_parsing():
    assert S.min_free_vram_floor(None) == S.MIN_FREE_VRAM_MB
    assert S.min_free_vram_floor("0") == 0 and S.min_free_vram_floor("512") == 512
    for bad in ("256.0", "", "512MB"):
        try:
            S.min_free_vram_floor(bad)
        except ValueError as e:
            assert "EXL3_SERVER_MIN_FREE_VRAM_MB" in str(e) and repr(bad) in str(e)
        else:
            raise AssertionError(bad)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
