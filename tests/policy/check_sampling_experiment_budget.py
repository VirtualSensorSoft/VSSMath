#!/usr/bin/env python3
"""Check the prespecified sampling experiment allocation and power bound."""
import json
import math
from pathlib import Path

cells = json.loads((Path(__file__).resolve().parents[1] / "sampling-cells.json").read_text())
# One experiment per scalar cell. Joint cells also test coordinates,
# the sum and (for the normal family) pairwise differences.
experiments = 0
for family, entries in cells.items():
    for name in entries.values():
        if family.startswith("joint_"):
            d = int(name.split(".")[1].removeprefix("dimension"))
            projections = d + 1
            if family == "joint_normal":
                projections += d * (d - 1) // 2
            experiments += projections
        else:
            experiments += 1
assert 0 < experiments <= 4096
# Hoeffding + union bound for 4096 experiments and 16 bins, alpha=0.001.
n = 131072
delta = 0.008444020861
assert 2 * 4096 * 16 * math.exp(-2 * n * delta**2) <= 0.00100001
# Under a bin probability shift of 0.02, missing the shift has
# probability at most exp(-2 n (0.02-delta)^2).
assert math.exp(-2 * n * (0.02 - delta)**2) < 0.01
print(f"{experiments}/4096 prespecified projection experiments; power bound passes")
