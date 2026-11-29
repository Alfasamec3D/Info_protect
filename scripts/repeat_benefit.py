"""Summarize paired differences in archived results across the full study grid."""

import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("single", "count_likelihood", "fixed5")
METRICS = ("expected_accuracy", "probability_mse")


def summarize(config, runs_path):
    seeds = config["seeds"]
    cells = list(product(config["sigmas"], config["budgets"], config["caps"]))
    results = {}
    with runs_path.open(newline="") as source:
        for row in csv.DictReader(source):
            if row["method"] not in METHODS:
                continue
            key = (int(row["seed"]), float(row["sigma"]), int(row["budget"]),
                   int(row["cap"]), row["method"])
            if key in results:
                raise ValueError(f"Duplicate observation {key}")
            results[key] = [float(row[name]) for name in METRICS]
    expected = {(seed, *cell, method) for seed in seeds for cell in cells for method in METHODS}
    if set(results) != expected:
        raise ValueError("Archived observations do not match the configured cohorts and conditions.")

    # Keep the full paired vector for each device. The two caps reuse the
    # same fixed-method controls and do not create additional independent units.
    device_means = {}
    for method in METHODS:
        values = [[results[(seed, *cell, method)] for cell in cells] for seed in seeds]
        device_means[method] = np.asarray(values).mean(axis=1)
    n = len(seeds)
    family = (len(METHODS) - 1) * len(METRICS)
    critical = t.isf(0.05 / (2 * family), df=n - 1)
    for method in METHODS[1:]:
        for i, metric in enumerate(METRICS):
            baseline = device_means["single"][:, i]
            method_values = device_means[method][:, i]
            paired = method_values - baseline
            difference = paired.mean()
            half = critical * paired.std(ddof=1) / np.sqrt(n)
            improved = paired > 0 if metric == "expected_accuracy" else paired < 0
            yield dict(method=method, reference="single", metric=metric,
                       devices=n, equally_weighted_conditions=len(cells), family_size=family,
                       method_mean=method_values.mean(), reference_mean=baseline.mean(),
                       difference=difference, ci_low=difference-half, ci_high=difference+half,
                       improved_devices=int(improved.sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-runs", type=Path, help="Archived runs.csv from the five-device pilot")
    args = parser.parse_args()
    config_dir = ROOT / "configs"
    original = json.loads((config_dir / "stopping_confirmatory.json").read_text())
    if args.pilot_runs:
        pilot = json.loads((config_dir / "stopping_pilot.json").read_text())
        if set(pilot["seeds"]) & set(original["seeds"]):
            parser.error("Pilot devices overlap the main cohort")
        if {k: v for k, v in pilot.items() if k != "seeds"} != {k: v for k, v in original.items() if k != "seeds"}:
            parser.error("Pilot and main cohorts use different protocols")
        rows = list(summarize(pilot, args.pilot_runs))
    else:
        rows = list(summarize(original, ROOT / "results/stopping_confirmatory/runs.csv"))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
