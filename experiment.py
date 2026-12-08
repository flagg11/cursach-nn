"""Sequential binary MNIST classification with fine-tuning and EWC."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from urllib.request import urlopen

os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
STANDARD = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))
SCENARIOS = {
    "standard": STANDARD,
    "reversed": STANDARD[::-1],
    "reordered": tuple(STANDARD[i] for i in (2, 0, 4, 1, 3)),
    "cross_pairs": ((0, 5), (1, 6), (2, 7), (3, 8), (4, 9)),
    "mirror_pairs": ((0, 9), (1, 8), (2, 7), (3, 6), (4, 5)),
}
MAIN_SEEDS = tuple(range(10, 20))
ROBUSTNESS_SEEDS = MAIN_SEEDS[:4]
TUNING_SEEDS = (1, 2)
LAMBDAS = (25, 100, 400)
EPOCHS = 2
BATCH_SIZE = 128
FISHER_SIZE = 256
LEARNING_RATE = 0.002


def load_mnist(path):
    """Build a fixed balanced training subset and a separate validation subset."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(DATA_URL, timeout=60) as response:
            data = response.read()
        download = path.with_suffix(".download")
        download.write_bytes(data)
        download.replace(path)

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as data:
        train_x, train_y = data["x_train"], data["y_train"]
        test_x, test_y = data["x_test"], data["y_test"]
    rng = np.random.default_rng(2026)
    selections = [rng.permutation(np.flatnonzero(train_y == i)) for i in range(10)]
    train_ids = np.concatenate([ids[:1000] for ids in selections])
    valid_ids = np.concatenate([ids[1000:1300] for ids in selections])

    def tensors(x, y):
        # Extract the 5×5 input patches sampled by a stride-4 convolution.
        pixels = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        windows = np.lib.stride_tricks.sliding_window_view(pixels, (5, 5), axis=(1, 2))
        patches = windows[:, ::4, ::4].reshape(len(x), 49, 25)
        return patches.astype(np.float32) / 255, y

    train = tensors(train_x[train_ids], train_y[train_ids])
    valid = tensors(train_x[valid_ids], train_y[valid_ids])
    test = tensors(test_x, test_y)
    return train, valid, test, digest


def split_tasks(dataset, pairs):
    """Map the first and second digits in each pair to targets 0 and 1."""
    images, labels = dataset
    tasks = []
    for first, second in pairs:
        mask = (labels == first) | (labels == second)
        tasks.append((images[mask], (labels[mask] == second).astype(np.int64)))
    return tasks


class CNN:
    """A 5×5 convolution with eight filters, then a 32-unit dense layer."""

    def __init__(self, rng):
        def weights(inputs, outputs):
            scale = np.sqrt(2 / inputs)
            return rng.standard_normal((inputs, outputs), dtype=np.float32) * np.float32(scale)

        self.params = {
            "conv_w": weights(25, 8), "conv_b": np.zeros(8, dtype=np.float32),
            "dense_w": weights(392, 32), "dense_b": np.zeros(32, dtype=np.float32),
            "out_w": weights(32, 2), "out_b": np.zeros(2, dtype=np.float32),
        }

    def forward(self, patches):
        p = self.params
        conv = np.maximum(patches @ p["conv_w"] + p["conv_b"], 0)
        flat = conv.reshape(len(patches), 392)
        hidden = np.maximum(flat @ p["dense_w"] + p["dense_b"], 0)
        logits = hidden @ p["out_w"] + p["out_b"]
        return flat, hidden, logits

    def gradients(self, patches, labels, per_example=False):
        """Compute gradients of mean cross-entropy or of each example."""
        flat, hidden, logits = self.forward(patches)
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        probabilities[np.arange(len(labels)), labels] -= 1
        d_out = probabilities
        d_hidden = (d_out @ self.params["out_w"].T) * (hidden > 0)
        d_flat = (d_hidden @ self.params["dense_w"].T) * (flat > 0)
        d_conv = d_flat.reshape(len(patches), 49, 8)
        if per_example:
            return {
                "out_w": hidden[:, :, None] * d_out[:, None, :],
                "out_b": d_out,
                "dense_w": flat[:, :, None] * d_hidden[:, None, :],
                "dense_b": d_hidden,
                "conv_w": patches.transpose(0, 2, 1) @ d_conv,
                "conv_b": d_conv.sum(axis=1),
            }

        return {
            "out_w": hidden.T @ (d_out / len(labels)),
            "out_b": d_out.mean(axis=0),
            "dense_w": flat.T @ (d_hidden / len(labels)),
            "dense_b": d_hidden.mean(axis=0),
            "conv_w": patches.reshape(-1, 25).T @ (d_conv.reshape(-1, 8) / len(labels)),
            "conv_b": d_conv.sum(axis=1).mean(axis=0),
        }


class Adam:
    """Adam with the usual β₁=0.9, β₂=0.999 and ε=10⁻⁸."""

    def __init__(self, params):
        self.first = {name: np.zeros_like(value) for name, value in params.items()}
        self.second = {name: np.zeros_like(value) for name, value in params.items()}
        self.step = 0

    def update(self, params, gradients):
        self.step += 1
        for name, value in params.items():
            gradient = gradients[name]
            first = self.first[name]
            second = self.second[name]
            first *= 0.9
            first += 0.1 * gradient
            second *= 0.999
            second += 0.001 * gradient**2
            first_corrected = first / (1 - 0.9**self.step)
            second_corrected = second / (1 - 0.999**self.step)
            value -= LEARNING_RATE * first_corrected / (np.sqrt(second_corrected) + 1e-8)


def estimate_fisher(model, images, labels, generator):
    """Average squared gradients of individual observed-label log likelihoods."""
    anchor = {name: value.copy() for name, value in model.params.items()}
    ids = generator.permutation(len(labels))[:FISHER_SIZE]
    diagonal = {name: np.zeros_like(value) for name, value in model.params.items()}
    for start in range(0, len(ids), 32):
        batch = ids[start:start + 32]
        gradients = model.gradients(images[batch], labels[batch], per_example=True)
        for name, gradient in gradients.items():
            diagonal[name] += (gradient**2).sum(axis=0) / len(ids)
    return anchor, diagonal


def accuracy(model, images, labels):
    correct = 0
    for start in range(0, len(labels), 256):
        batch = slice(start, start + 256)
        logits = model.forward(images[batch])[2]
        correct += int((logits.argmax(axis=1) == labels[batch]).sum())
    return correct / len(labels)


def train_sequence(training, evaluation, seed, strength, *, model=None):
    """Train one model and measure accuracy on every seen task after each stage."""
    if model is None:
        model = CNN(np.random.default_rng(seed))
    batches = np.random.default_rng(seed + 1000)
    fisher_rng = np.random.default_rng(seed + 2000)
    previous = []
    history = []
    for stage, (images, labels) in enumerate(training):
        # A fresh optimizer isolates the effect of the weights and the EWC term.
        optimizer = Adam(model.params)
        for _ in range(EPOCHS):
            order = batches.permutation(len(labels))
            for start in range(0, len(order), BATCH_SIZE):
                batch = order[start:start + BATCH_SIZE]
                gradients = model.gradients(images[batch], labels[batch])
                for anchor, diagonal in previous:
                    for name, value in model.params.items():
                        gradients[name] += strength * diagonal[name] * (value - anchor[name])
                optimizer.update(model.params, gradients)

        history.append([accuracy(model, *task) for task in evaluation[:stage + 1]])
        if strength and stage + 1 < len(training):
            previous.append(estimate_fisher(model, images, labels, fisher_rng))
    return history


def metrics(history):
    """Final mean accuracy and average best-to-final drop for the first four tasks."""
    last = history[-1]
    forgetting = [
        max(row[task] for row in history[task:]) - last[task]
        for task in range(len(last) - 1)
    ]
    return sum(last) / len(last), sum(forgetting) / len(forgetting)


def sign_test(differences):
    """Two-sided exact paired sign test, omitting ties."""
    wins = sum(d > 1e-12 for d in differences)
    losses = sum(d < -1e-12 for d in differences)
    n = wins + losses
    p_value = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return {"wins": wins, "losses": losses, "ties": len(differences) - n, "p": p_value}


def tune_strength(training, validation):
    training = split_tasks(training, STANDARD)
    validation = split_tasks(validation, STANDARD)
    scores = {}
    for strength in LAMBDAS:
        values = [metrics(train_sequence(training, validation, seed, strength))[0]
                  for seed in TUNING_SEEDS]
        scores[strength] = sum(values) / len(values)
        print(f"validation lambda={strength}: {scores[strength]:.4f}", flush=True)
    return max(scores, key=scores.get), scores


def run_experiments(training, testing, strength):
    runs = {}
    for scenario, pairs in SCENARIOS.items():
        train_tasks = split_tasks(training, pairs)
        test_tasks = split_tasks(testing, pairs)
        seeds = MAIN_SEEDS if scenario == "standard" else ROBUSTNESS_SEEDS
        runs[scenario] = []
        for seed in seeds:
            for method, weight in (("fine_tuning", 0), ("ewc", strength)):
                history = train_sequence(train_tasks, test_tasks, seed, weight)
                final, forget = metrics(history)
                runs[scenario].append({
                    "seed": seed, "method": method, "accuracy": final,
                    "forgetting": forget, "history": history,
                })
            print(f"{scenario}, seed={seed}: complete", flush=True)
    return runs


def save_results(output, runs, strength, scores, digest):
    output.mkdir(parents=True, exist_ok=True)
    main = runs["standard"]
    differences = [naive["forgetting"] - ewc["forgetting"]
                   for naive, ewc in zip(main[::2], main[1::2])]
    summary = {
        "lambda": strength, "validation_accuracy": scores,
        "mnist_sha256": digest, "sign_test": sign_test(differences),
        "scenarios": {name: {"pairs": SCENARIOS[name], "runs": rows}
                      for name, rows in runs.items()},
    }
    (output / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "accuracy.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["scenario", "seed", "method", "stage", "class_0", "class_1", "accuracy"])
        for scenario, rows in runs.items():
            for run in rows:
                for stage, accuracies in enumerate(run["history"], start=1):
                    for (first, second), value in zip(SCENARIOS[scenario], accuracies):
                        writer.writerow([scenario, run["seed"], run["method"], stage, first, second, value])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "mnist.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    training, validation, testing, digest = load_mnist(args.data)
    strength, scores = tune_strength(training, validation)
    runs = run_experiments(training, testing, strength)
    save_results(args.output, runs, strength, scores, digest)


if __name__ == "__main__":
    main()
