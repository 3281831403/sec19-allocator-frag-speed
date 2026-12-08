"""Benchmark: print decision quality and artifact size with threshold verdicts.

--scale small uses a routine-size workload, --scale large uses a much bigger one;
Both scales apply the same thresholds as the acceptance tests.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import allocfit as mod  # noqa: E402

TITLE = "sec19-allocator-frag-speed"
QUALITY_MIN = 0.91
SIZE_MAX = 176
_D = 2
_K = 6
_SEED = 20701

_PRIMARY = (
    (0.2153, 0.6013),
    (0.6967, 0.7603),
    (0.3583, 0.2291),
    (0.5212, 0.6714),
    (0.0357, 0.2996),
    (0.6751, 0.0473),
)
_SECONDARY = (
    (0.2137, 0.9213),
    (0.8077, 0.4601),
    (0.3247, 0.5473),
    (0.3206, 0.9208),
    (0.2079, 0.0300),
    (0.6441, 0.3657),
)
_WEIGHTS = (0.66, 0.34)
_COMBO = "max"
_JITTER = 0.023

_SCALES = {
    "small": dict(n_train=40, n_query=40),
    "large": dict(n_train=600, n_query=120),
}


def _u(seed, salt):
    x = (int(seed) * 0x9E3779B1 + int(salt) * 0x85EBCA6B + 0x7F4A7C15) & 0xFFFFFFFF
    x ^= x >> 13
    x = (x * 0x27D4EB2F) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x2545F491) & 0xFFFFFFFF
    return (x >> 8) / 16777216.0


def _cost(inst, action):
    feats = inst["f"]
    first = _WEIGHTS[0] * sum((feats[j] - _PRIMARY[action][j]) ** 2 for j in range(_D))
    second = _WEIGHTS[1] * sum((feats[j] - _SECONDARY[action][j]) ** 2 for j in range(_D))
    total = (first if first > second else second) if _COMBO == "max" else first + second
    return total + _JITTER * _u(inst["k"], action)


def _best(inst):
    return min(range(_K), key=lambda a: (_cost(inst, a), a))


def _gain(inst, action):
    costs = [_cost(inst, a) for a in range(_K)]
    low = min(costs)
    high = max(costs)
    span = high - low
    if span < 1e-9:
        return 1.0 if costs[action] <= low + 1e-9 else 0.0
    return max(0.0, min(1.0, (high - costs[action]) / span))


def _workload(scale):
    cfg = _SCALES[scale]
    rng = random.Random(_SEED + (0 if scale == "small" else 1))
    samples = []
    for i in range(cfg["n_train"]):
        inst = {"k": i + 1, "f": [round(rng.random(), 6) for _ in range(_D)]}
        samples.append({"f": list(inst["f"]), "a": int(_best(inst))})
    queries = [
        {"k": cfg["n_train"] + 1 + i, "f": [round(rng.random(), 6) for _ in range(_D)]}
        for i in range(cfg["n_query"])
    ]
    return samples, queries


def run(scale):
    samples, queries = _workload(scale)
    model = mod.fit(samples)
    data = mod.serialize(model)
    restored = mod.deserialize(bytes(data))
    preds = mod.score(restored, queries)
    hits = 0.0
    for inst, action in zip(queries, preds):
        hits += _gain(inst, int(action))
    return hits / len(queries), len(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description="quality and size benchmark: " + TITLE)
    parser.add_argument("--scale", choices=sorted(_SCALES), default="small")
    args = parser.parse_args(argv)
    quality, size = run(args.scale)
    ok_quality = quality >= QUALITY_MIN
    ok_size = size <= SIZE_MAX
    print("%s scale=%s quality=%.4f (min %.2f) size=%d bytes (max %d)"
          % (TITLE, args.scale, quality, QUALITY_MIN, size, SIZE_MAX))
    print("quality=%s size=%s verdict=%s"
          % ("PASS" if ok_quality else "FAIL", "PASS" if ok_size else "FAIL",
             "PASS" if ok_quality and ok_size else "FAIL"))
    return 0 if ok_quality and ok_size else 1


if __name__ == "__main__":
    sys.exit(main())