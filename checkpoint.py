"""Select an EWC checkpoint using validation and compare CPU training time."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import experiment as exp

ROOT = Path(__file__).resolve().parent


def load_checkpoint(path):
    """Restore a trained CNN from a named NumPy parameter archive."""
    model = exp.CNN(exp.np.random.default_rng(0))
    with exp.np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(model.params):
            raise ValueError("Unexpected checkpoint parameter names.")
        for name, value in model.params.items():
            saved = archive[name]
            if saved.shape != value.shape or saved.dtype != value.dtype:
                raise ValueError(f"Invalid parameter shape or type: {name}")
            value[:] = saved
    return model


def save_best(training, validation, testing, strength, output):
    candidates = []
    for seed in exp.TUNING_SEEDS:
        model = exp.CNN(exp.np.random.default_rng(seed))
        history = exp.train_sequence(training, validation, seed, strength, model=model)
        candidates.append((exp.metrics(history)[0], seed, model))
    valid_acc, seed, model = max(candidates, key=lambda row: row[0])
    path = output / "ewc_checkpoint.npz"
    exp.np.savez_compressed(path, **model.params)
    restored = load_checkpoint(path)
    restored_scores = [exp.accuracy(restored, *task) for task in testing]
    assert restored_scores == [exp.accuracy(model, *task) for task in testing]
    return {
        "seed": seed,
        "lambda": strength,
        "validation_accuracy": valid_acc,
        "test_by_task": restored_scores,
        "test_mean_accuracy": sum(restored_scores) / len(restored_scores),
        "bytes": path.stat().st_size,
    }


def compare_resources(training, validation, strength):
    timings = {"fine_tuning": [], "ewc": []}
    methods = (("fine_tuning", 0), ("ewc", strength))
    for seed in exp.ROBUSTNESS_SEEDS:
        for name, penalty in (methods if seed % 2 == 0 else methods[::-1]):
            start = perf_counter()
            exp.train_sequence(training, validation, seed, penalty)
            timings[name].append(perf_counter() - start)
    model = exp.CNN(exp.np.random.default_rng(0))
    weights = sum(value.nbytes for value in model.params.values())
    return {
        "seeds": exp.ROBUSTNESS_SEEDS,
        "seconds": timings,
        "median_seconds": {name: median(times) for name, times in timings.items()},
        "weight_bytes": weights,
        "peak_ewc_history_bytes": weights * 2 * (len(training) - 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/mnist.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train, valid, test, _ = exp.load_mnist(args.data)
    strength, _ = exp.tune_strength(train, valid)
    train, valid, test = [exp.split_tasks(part, exp.STANDARD) for part in (train, valid, test)]
    result = {
        "checkpoint": save_best(train, valid, test, strength, args.output),
        "resources": compare_resources(train, valid, strength),
    }
    text = json.dumps(result, indent=2)
    (args.output / "resources.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
