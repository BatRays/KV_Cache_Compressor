import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kvc.env import device, load  # noqa: E402


@pytest.fixture(scope="session")
def mt():
    dev = device()
    model, tok = load(dev=dev)
    return model, tok, dev


@pytest.fixture(scope="session")
def pca(mt):
    from kvc import pca as P
    p = P.load(mt[2])
    if p is None:
        p = P.calibrate(mt[0], mt[1], mt[2])
        P.save(p)
        p = P.load(mt[2])
    return p


@pytest.fixture(scope="session")
def text_ids(mt):
    model, tok, dev = mt
    s = ("The quick brown fox jumps over the lazy dog. In 1969, Apollo 11 landed on the Moon; "
         "def add(a, b):\n    return a + b\n") * 40
    return tok(s, return_tensors="pt").input_ids.to(dev)
