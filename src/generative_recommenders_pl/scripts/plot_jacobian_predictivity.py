"""Four Stage 4 figures and summary tables from the saved experiment CSVs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE = "#2563eb", "#d97706"
CHANGE_METRICS = ["actual_l2_norm", "predicted_l2_norm", "relative_l2_error",
                  "cosine_similarity"]


def summarize(frame, groups, metrics):
    """Average repetitions within each user before averaging across users."""
    by_user = frame.groupby(["user_index"] + groups, as_index=False)[metrics].mean()
    summary = by_user.groupby(groups)[metrics].mean()
    counts = by_user.groupby(groups).user_index.nunique().rename("n_users")
    return summary.join(counts).reset_index()


def style(ax, title, xlabel, ylabel):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)


def line(ax, frame, x, metric, label, color):
    selected = frame.sort_values(x)
    ax.plot(selected[x], selected[metric], color=color, label=label,
            marker="o", markersize=3)


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_singular_values(summary, output):
    fig, ax = plt.subplots(figsize=(8.5, 3.8), constrained_layout=True)
    for distance, label, color in ((0, "Последняя", BLUE), (1, "Предпоследняя", ORANGE)):
        line(ax, summary[summary.distance_from_end == distance],
             "rank", "singular_value", label, color)
    style(ax, r"Сингулярные числа центрированного $\widetilde{J}$", "Номер сингулярного числа", "Сингулярное число")
    ax.set_xticks(range(1, 11))
    ax.legend()
    save(fig, output, "singular_values")


def plot_direction_responses(summary, output):
    fig, ax = plt.subplots(figsize=(8.5, 3.2), constrained_layout=True)
    frame = summary.set_index(["distance_from_end", "direction_kind"])
    keys = [(d, kind) for d in (0, 1) for kind in ("random", "top_singular")]
    x = np.arange(len(keys))
    ax.bar(x - .18, [frame.loc[key, "actual_l2_norm"] for key in keys],
           .36, label="Фактическое", color=BLUE)
    ax.bar(x + .18, [frame.loc[key, "predicted_l2_norm"] for key in keys],
           .36, label="Линейное", color=ORANGE)
    ax.set_xticks(x, ["Последняя позиция\nслучайное направление", "Последняя позиция\nнаправление $v_1$",
                     "Предпоследняя позиция\nслучайное направление", "Предпоследняя позиция\nнаправление $v_1$"])
    style(ax, "Реакция при норме возмущения 1", "Позиция и направление",
          "L2-норма изменения\nцентрированных оценок")
    ax.legend()
    save(fig, output, "direction_responses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/robustness/stage4"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.input_dir / "plots"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    tables = {name: pd.read_csv(args.input_dir / f"{name}.csv") for name in (
        "replacements", "direction_responses", "spectra", "sensitivity_by_position")}
    if any(frame.empty for frame in tables.values()):
        raise ValueError("An input table is empty")
    replacements, directions, spectra, sensitivity = tables.values()
    summaries = {
        "replacement_summary": summarize(replacements, ["distance_from_end"], CHANGE_METRICS),
        "direction_response_summary": summarize(directions, ["distance_from_end", "direction_kind"], CHANGE_METRICS),
        "spectrum_summary": summarize(spectra, ["distance_from_end", "rank"], ["singular_value"]),
        "sensitivity_by_position_summary": summarize(sensitivity, ["distance_from_end"], ["sigma_hidden", "sigma_centered"]),
    }
    output.mkdir(parents=True)
    for name, summary in summaries.items():
        summary.to_csv(output / f"{name}.csv", index=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    frame = summaries["replacement_summary"]
    line(axes[0], frame, "distance_from_end", "actual_l2_norm", "Фактическое", BLUE)
    line(axes[0], frame, "distance_from_end", "predicted_l2_norm", "Линейное", ORANGE)
    line(axes[1], frame, "distance_from_end", "relative_l2_error", "Ошибка", BLUE)
    line(axes[2], frame, "distance_from_end", "cosine_similarity", "Косинус", BLUE)
    for ax, title, ylabel in zip(axes, ("Изменение оценок", "Ошибка прогноза", "Совпадение направлений"),
                                  ("L2-норма", "Относительная L2-ошибка", "Косинусное сходство")):
        style(ax, title, "Позиция от конца (0 = последняя)", ylabel)
        ax.invert_xaxis()
        ax.set_xticks(range(10))
    axes[0].legend()
    axes[2].set_ylim(-1.02, 1.02)
    save(fig, output, "replacement_predictivity")
    plot_singular_values(summaries["spectrum_summary"], output)
    plot_direction_responses(summaries["direction_response_summary"], output)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    frame = summaries["sensitivity_by_position_summary"]
    for column, metric, title, color in ((0, "sigma_hidden", "Внутренняя чувствительность A", BLUE),
                                         (1, "sigma_centered", r"Выходная чувствительность $\widetilde{J}$", ORANGE)):
        for row, selected in ((0, frame), (1, frame[frame.distance_from_end < 10])):
            line(axes[row, column], selected, "distance_from_end", metric, title, color)
            style(axes[row, column], title + (": вся история" if row == 0 else ": последние десять"),
                  "Позиция от конца (0 = последняя)", "Спектральная норма")
            axes[row, column].invert_xaxis()
            if row == 1:
                axes[row, column].set_xticks(range(10))
    save(fig, output, "sensitivity_by_position")
    print(f"Created 4 PNG figures and 4 summaries in {output}")


if __name__ == "__main__":
    main()
