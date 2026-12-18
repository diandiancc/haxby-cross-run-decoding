"""Post hoc paired checks for the 500-voxel adjusted classifier."""
import csv
from collections import Counter
from itertools import product
from math import ceil
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "metrics"


def main():
    predictions = {"D": {}, "mix50": {}}
    with (ROOT / "predictions.csv").open() as f:
        for row in csv.DictReader(f):
            method = row["method"]
            if method not in predictions or row["k"] != "500" or row["model"] != "both":
                continue
            key = (int(row["subject"]), row["run"], row["actual"])
            assert key not in predictions[method]
            predictions[method][key] = row["predicted"]
    d, m = predictions["D"], predictions["mix50"]
    assert d.keys() == m.keys() and len(d) == 568
    pairs = [(int(d[k] == k[2]), int(m[k] == k[2])) for k in d]
    counts = Counter(pairs)
    rows = []
    deltas = []
    for s in range(1, 7):
        keys = [k for k in d if k[0] == s]
        assert len(keys) == (88 if s == 5 else 96)
        deltas.append(100 * sum(int(m[k] == k[2]) - int(d[k] == k[2]) for k in keys) / len(keys))
    # Preserve the pairing. Each ordered sample draws six participants with replacement.
    bootstrap = sorted(mean(sample) for sample in product(deltas, repeat=6))
    n = len(bootstrap)
    p = mean(abs(sum(x * sign for x, sign in zip(deltas, signs))) >= abs(sum(deltas)) - 1e-10
             for signs in product((-1, 1), repeat=6))
    rows.extend([("both_correct", counts[1, 1]), ("both_wrong", counts[0, 0]),
                 ("corrected_by_M", counts[0, 1]), ("introduced_by_M", counts[1, 0]),
                 ("labels_changed", sum(d[k] != m[k] for k in d))])
    for index, name in enumerate(("D", "M")):
        correct = sum(pair[index] for pair in pairs)
        rows.extend([(name + "_correct", correct), (name + "_pooled_percent", 100 * correct / len(d))])
    rows.extend([("mean_delta_pp", mean(deltas)), ("exact_p", p), ("bootstrap_samples", n),
                 ("lower_95_pp", bootstrap[ceil(.025 * n) - 1]),
                 ("upper_95_pp", bootstrap[ceil(.975 * n) - 1])])
    for j in range(6):
        rows.append((f"omit_S{j+1}_pp", mean(deltas[:j] + deltas[j+1:])))
    with (ROOT / "sensitivity.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["metric", "value"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
