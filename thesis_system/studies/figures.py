"""Render the experiment figure directly from the archived summaries."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.ticker import ScalarFormatter


BLUE = "#244a86"
TEAL = "#278774"
RED = "#af463d"
GRAY = "#a4adbc"
GOLD = "#c79529"
DARK = "#203047"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _stacked(axis, names, columns, *, bound):
    lower = [0] * len(names)
    for label, values, color in columns:
        bars = axis.bar(names, values, bottom=lower, color=color, width=.53, label=label)
        axis.bar_label(bars, labels=[str(value) if value >= 3 else "" for value in values], label_type="center",
                       color=DARK if color == GRAY else "white", fontsize=9)
        lower = [offset + value for offset, value in zip(lower, values)]
    axis.set_ylim(0, bound)
    axis.legend(loc="upper center", ncols=2, frameon=False, fontsize=8)


def render(results, output):
    evaluation = _read(results / "evaluation" / "summary.json")
    diagnosis = _read(results / "diagnosis" / "report.json")
    recovery = _read(results / "recovery" / "summary.json")
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), layout="constrained")
    figure.suptitle("Evidence-grounded QA workbench  |  Experiment results", fontsize=17, fontweight="bold", color=DARK)
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e6ebf2", linewidth=.8)
        axis.tick_params(colors=DARK, labelsize=9)

    axis = axes[0, 0]
    methods = [evaluation["by_method"][mode] for mode in ("rules", "hybrid")]
    columns = [(name, [method["states"][state] for method in methods], color) for name, state, color in (
        ("Pass", "pass", BLUE), ("Fail", "fail", RED), ("Unresolved", "unresolved", GRAY),
        ("Technical error", "technical_error", GOLD),
    )]
    _stacked(axis, ("Rules", "Hybrid"), columns, bound=110)
    axis.set_title("A   Machine verdicts on 80 identical answers", loc="left", color=DARK, fontweight="bold")
    axis.set_ylabel("Answers")

    axis = axes[0, 1]
    modes = diagnosis["ablation"]["overall"]
    sides = (modes["rank_only_topk"], modes["support_gate"])
    positions = [0, 1]
    for offset, key, title, color in ((-.17, "support_precision", "Pair precision", BLUE),
                                      (.17, "support_recall_in_pool", "Recall within retrieved pool", TEAL)):
        values = [mode[key] * 100 for mode in sides]
        bars = axis.bar([position + offset for position in positions], values, width=.30, label=title, color=color)
        axis.bar_label(bars, labels=[f"{value:.1f}%" for value in values], fontsize=9, padding=3, color=DARK)
    axis.set_xticks(positions, ("BM25 top 5", "Support gate"))
    axis.set_ylim(0, 132)
    axis.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
    axis.legend(loc="upper center", frameon=False, fontsize=8)
    axis.set_title("B   Support filtering in the same candidate pool", loc="left", color=DARK, fontweight="bold")

    axis = axes[1, 0]
    repair = diagnosis["repair"]["strategies"]
    _stacked(axis, ("Diagnosis-first", "Quality scan"), [
        ("Relevant repairs", [repair[mode]["focal_repair_count"] for mode in ("diagnosis", "general_quality")], TEAL),
        ("Other repairs", [repair[mode]["nonfocal_repair_count"] for mode in ("diagnosis", "general_quality")], GRAY),
    ], bound=15)
    axis.set_title("C   Repairs with a fixed review budget", loc="left", color=DARK, fontweight="bold")
    axis.set_ylabel("Verified changes")

    axis = axes[1, 1]
    loads = recovery["load"]
    sizes = [row["samples"] for row in loads]
    times = [row["worker_ms_median"] for row in loads]
    errors = [[row["worker_ms_median"] - row["worker_ms_min"] for row in loads],
              [row["worker_ms_max"] - row["worker_ms_median"] for row in loads]]
    axis.errorbar(sizes, times, yerr=errors, color=BLUE, marker="o", linewidth=2, capsize=4, label="Median and min–max")
    for x, y in zip(sizes, times):
        axis.annotate(f"{y:.1f} ms", (x, y), xytext=(0, 9), textcoords="offset points", ha="center", color=DARK, fontsize=9)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xticks(sizes)
    axis.xaxis.set_major_formatter(ScalarFormatter())
    axis.set_xlim(7, 780)
    axis.set_ylim(10, max(times) * 1.65)
    axis.set_xlabel("Samples (3 repetitions per size)")
    axis.set_ylabel("Worker time (ms, log scale)")
    axis.set_title("D   Controlled-backend workload", loc="left", color=DARK, fontweight="bold")

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=230, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(".thesis/formal"))
    parser.add_argument("--out", type=Path, default=Path("output/论文初稿/图表/实验结果.png"))
    args = parser.parse_args()
    render(args.results, args.out)


if __name__ == "__main__":
    main()
