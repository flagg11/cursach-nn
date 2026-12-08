"""Plot mean test accuracy by stage for the standard MNIST sequence."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "results.json")
    args = parser.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))["scenarios"]["standard"]
    colors = ["#00707b", "#b84c13", "#50409c", "#28783c", "#a43162"]
    markers = ["o", "s", "^", "D", "v"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.55), sharey=True, layout="constrained")
    for ax, method, title in zip(axes, ["fine_tuning", "ewc"], ["Обычное дообучение", "EWC"]):
        histories = [run["history"] for run in data["runs"] if run["method"] == method]
        for i, (first, second) in enumerate(data["pairs"]):
            stages = np.arange(i + 1, 6)
            means = [np.mean([history[stage - 1][i] for history in histories])
                     for stage in stages]
            ax.plot(stages, np.array(means) * 100, color=colors[i], marker=markers[i],
                    linewidth=1.7, markersize=4.8, label=f"{first}/{second}")
        ax.set(title=title, xlabel="Этап обучения", xticks=range(1, 6), ylim=(35, 101))
        ax.grid(axis="y", color="#d6dce0", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Точность, %")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
    fig.savefig(args.results.with_name("accuracy.png"), dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
