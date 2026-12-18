"""Post hoc top-500 overlap with profile correlation on a common voxel mask."""
import csv
import numpy as np
from stability import blocks, files, out


def top500(scores):
    return set(np.argsort(-scores, kind="stable")[:500])


def ratio(x):
    return x.mean(0).var(0) / (x.var(0).mean(0) + 1e-6)


def overlap(x):
    centered = x - x.mean(1, keepdims=True)
    lengths = np.linalg.norm(centered, axis=1)
    valid = (lengths > 1e-12).all(0)
    assert valid.sum() >= 500
    raw, centered = x[:, :, valid], centered[:, :, valid]
    unit = centered / lengths[:, None, valid]
    m = len(x)
    r = top500(((unit.sum(0)**2).sum(0) - m) / (m * (m - 1)))
    fractions = [len(top500(ratio(b)) & r) / 500 for b in (raw, centered, unit)]
    assert fractions[-1] == 1
    return fractions


def main():
    results = []
    for subject in range(1, 7):
        runs = [p for p in files if p.name.startswith(f"sub-{subject}_") and p.name.endswith(".gz")]
        a = np.stack([blocks(p)[0][:, 1, :] for p in runs])
        assert a.shape[:2] == (11 if subject == 5 else 12, 8)
        folds = [overlap(np.delete(a, i, axis=0).astype(float)) for i in range(len(a))]
        results.append(np.mean(folds, axis=0))
        print(subject, results[-1], flush=True)
    with (out / "decomposition.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["subject", "raw_vs_R", "centered_vs_R", "normalized_vs_R"])
        for i, row in enumerate(results, 1):
            writer.writerow([i, *row])
        writer.writerow(["mean", *np.mean(results, axis=0)])


if __name__ == "__main__":
    main()
