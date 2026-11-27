"""Evaluate the archived checkpoints on the official PathMNIST test split."""

import argparse
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score
from torch.utils.data import DataLoader

from refinement import PathMNISTImages, QuantumRefinementNet, load_partial

ROOT = Path(__file__).resolve().parent
DATASET_MD5 = "a8b06965200029087d5bd730944a56c1"
BATCH_SIZE = 256


def hash_file(path, algorithm):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def metrics(labels, predictions):
    class_ids = np.union1d(np.arange(9), predictions)
    return {
        "correct": int(np.count_nonzero(labels == predictions)),
        "accuracy": accuracy_score(labels, predictions),
        "weighted_f1": f1_score(labels, predictions, average="weighted", zero_division=0),
        "weighted_precision": precision_score(
            labels, predictions, average="weighted", zero_division=0
        ),
        "confusion_matrix_labels": class_ids.tolist(),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=class_ids).tolist(),
    }


def paired(labels, before, after):
    first, second = before == labels, after == labels
    corrected = int(np.count_nonzero(~first & second))
    regressed = int(np.count_nonzero(first & ~second))
    return {
        "corrected": corrected,
        "regressed": regressed,
        "delta_accuracy_pp": 100 * (corrected - regressed) / len(labels),
    }


@torch.inference_mode()
def score(loader, baseline, hybrid, seeds):
    columns = {"true_class": [], "baseline": [], "residual_off": []}
    for images, labels in loader:
        columns["true_class"].append(labels.numpy())
        columns["baseline"].append(baseline(images).argmax(1).numpy())
        columns["residual_off"].append(hybrid(images, use_residual=False).argmax(1).numpy())

    from ptseries.common.set_seed import set_seed

    for seed in seeds:
        set_seed(seed)
        columns[f"residual_on_seed_{seed}"] = [
            hybrid(images).argmax(1).numpy() for images, _ in loader
        ]
    return {name: np.concatenate(batches) for name, batches in columns.items()}


def evaluate(path, output, seeds):
    if hash_file(path, "md5") != DATASET_MD5:
        raise ValueError("Use the official PathMNIST 28x28 archive from Zenodo record 10519652.")
    with np.load(path, allow_pickle=False) as arrays:
        test_set = PathMNISTImages(arrays, "test")
    loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    torch.set_num_threads(4)

    baseline = QuantumRefinementNet().eval()
    partial_path = ROOT / "partial_weights.pth"
    partial = load_partial(baseline, partial_path)
    hybrid = QuantumRefinementNet(quantum_refinement=True).eval()
    hybrid_path = ROOT / "quantum_weights.pth"
    complete = torch.load(hybrid_path, map_location="cpu", weights_only=True)
    hybrid.load_state_dict(complete)
    differences = [key for key, value in partial.items() if not torch.equal(value, complete[key])]

    predictions = score(loader, baseline, hybrid, seeds)
    labels = predictions["true_class"]
    reference = predictions["baseline"]
    disabled = predictions["residual_off"]
    results = {
        "dataset_md5": DATASET_MD5,
        "n_test": len(labels),
        "checkpoints_sha256": {p.name: hash_file(p, "sha256") for p in (partial_path, hybrid_path)},
        "different_shared_tensors": differences,
        "python": platform.python_version(),
        "versions": {package: version(package) for package in ("torch", "numpy", "numba", "scikit-learn")},
        "backend": "ORCA PT Series single-loop simulator",
        "batch_size": BATCH_SIZE,
        "shots": 300,
        "seeds": seeds,
        "baseline": metrics(labels, reference),
        "residual_off": metrics(labels, disabled),
        "residual_off_vs_baseline": paired(labels, reference, disabled),
        "residual_on": {},
    }
    for seed in seeds:
        enabled = predictions[f"residual_on_seed_{seed}"]
        results["residual_on"][str(seed)] = {
            **metrics(labels, enabled),
            "vs_baseline": paired(labels, reference, enabled),
            "vs_residual_off": paired(labels, disabled, enabled),
        }

    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    with (output / "test_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["test_index", *predictions])
        for index, row in enumerate(zip(*predictions.values())):
            writer.writerow([index, *row])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to the official pathmnist.npz archive")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "evaluation")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    outcome = evaluate(args.dataset, args.output, args.seeds)
    print(f"Classical baseline: {outcome['baseline']['accuracy']:.4%}")
    print(f"Hybrid checkpoint, residual off: {outcome['residual_off']['accuracy']:.4%}")
    for seed, row in outcome["residual_on"].items():
        print(f"Hybrid checkpoint, residual on (seed {seed}): {row['accuracy']:.4%}")
