"""Generate the fixed fictional canvassing sample; uses only Python's standard library."""
import csv
import random
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("Usage: python generate_toy.py toy-data.csv")

rng = random.Random(4728)
with Path(sys.argv[1]).open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["x1", "x2", "W", "Y"])
    for _ in range(2400):
        x1, x2 = rng.random(), rng.random()
        treatment = int(rng.random() < 0.5)
        effect = 2 - int(x1 >= 1 / 3) - int(x1 >= 2 / 3)
        outcome = 4 + x1 + treatment * effect + rng.uniform(-0.5, 0.5)
        writer.writerow([format(x1, ".16g"), format(x2, ".16g"), treatment, format(outcome, ".16g")])
