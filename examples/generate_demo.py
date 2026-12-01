"""Generate fictitious sensor recordings; no original company data is included."""
import argparse
import csv
import math
from pathlib import Path
import random


def generate(output: Path, recordings=3, seed=42):
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    for recording in range(recordings):
        with (output / f"demo_{recording+1}.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, delimiter=";")
            writer.writerow(["Synthetic accelerometer data (not real animals)"])
            writer.writerow(["timestamp", "AccX", "AccY", "AccZ", "class", "expected outcome"])
            t = 0
            for label in (1, 2, 3, 6, 7):
                for i in range(240):
                    xyz = [round(label * (axis + 1) * 80 + 20 * math.sin(i / (label + axis + 1)) + rng.gauss(0, 5), 3) for axis in range(3)]
                    writer.writerow([t, *xyz, label, label]); t += 50


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/demo"))
    args = parser.parse_args()
    generate(args.output)
