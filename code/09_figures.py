"""Stage 9 -- draw the four figures of the paper.

  1. the four regimes
  2. prediction of the four regimes
  3. the three questions
  4. probability of recession

Input:  data/processed/labels.csv and results/ (stages 3 and 5 to 7)
Output: figures/*.pdf and figures/*.png

    python code/09_figures.py

Written with the help of Claude Code, which was also asked to personalize the figures.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")    # draw to files, no window

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from helpers import FIGURES, PROCESSED, RESULTS, read_monthly  # noqa: E402

# Colours tested for colour-blind readers; names are always written as well.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, GREY, SHADE, GRID = "#191919", "#666666", "#dcdcdc", "#ececec"
ML, ECONOMETRICS, NAIVE = BLUE, ORANGE, "#8c8c8c"

WIDTH = 5.1    # inches: the text width of the SIAM article style

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5,
    "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
    "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42,
})


def save(figure, name: str, title: str) -> None:
    """Write the title above the figure, then the PDF and PNG files."""
    figure.suptitle(title, x=0.01, ha="left", fontsize=9, fontweight="bold")
    # No creation date, so that two runs give the same file
    figure.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
    figure.savefig(FIGURES / f"{name}.png", dpi=220)
    plt.close(figure)
    print(f"  figures/{name}")


def spells(active: pd.Series) -> list[tuple]:
    """(first day, last day) of each run of consecutive months where True."""
    runs = (active != active.shift()).cumsum()
    return [(run.index[0].start_time, run.index[-1].end_time)
            for _, run in active.groupby(runs) if run.iloc[0]]


def shade_recessions(axis, recession: pd.Series) -> None:
    for start, end in spells(recession == 1):
        axis.axvspan(start, end, color=SHADE, linewidth=0, zorder=0)


# ------------------------------------------------------------- the figures

def four_regimes(labels: pd.DataFrame) -> None:
    # (column, row) of each box: growth to the right, inflation upwards
    boxes = {"Stagflation": (0, 1, ORANGE), "Reflation": (1, 1, YELLOW),
             "Slowdown": (0, 0, BLUE), "Disinflationary expansion": (1, 0, AQUA)}
    share = labels.regime.value_counts(normalize=True)
    assert set(share.index) == set(boxes)

    figure, axis = plt.subplots(figsize=(WIDTH, 2.2), layout="constrained")
    for name, (column, row, colour) in boxes.items():
        axis.add_patch(plt.Rectangle((column + 0.015, row + 0.03), 0.97, 0.94, color=colour,
                                     alpha=0.22, linewidth=0))
        middle = column + 0.5
        axis.text(middle, row + 0.63, name, ha="center", va="center", fontsize=9,
                  fontweight="bold")
        axis.text(middle, row + 0.36, f"{share[name]:.0%} of months", ha="center", va="center",
                  fontsize=9)
    axis.set(xlim=(0, 2), ylim=(0, 2))
    axis.set_xticks([0.5, 1.5], ["Growth low", "Growth high"], fontsize=8.5, color=INK)
    axis.set_yticks([0.5, 1.5], ["Inflation\nlow", "Inflation\nhigh"], fontsize=8.5, color=INK)
    axis.spines[["left", "bottom"]].set_visible(False)
    save(figure, "1_regimes", "The four macroeconomic regimes")


def regime_scores(scores: pd.DataFrame) -> None:
    table = scores.query("target == 'regime' and horizon == 12").set_index("model")
    guess = table.log_loss["B0_uniform"]
    rows = [("B1_frequencies", "Past frequencies", NAIVE),
            ("B2_transitions", "Usual next regime", NAIVE),
            ("E2_logit", "Logit, 3 variables", ECONOMETRICS),
            ("ML1_logit_3", "Penalised logit, 3 variables", ML),
            ("ML1_logit_9", "Penalised logit, 9 variables", ML),
            ("ML2_pca_logit", "PCA + logit", ML),
            ("ML3_pca_network", "PCA + neural network", ML)]
    # "Clearly beats" = the whole margin of error is on the good side
    assert table.best_naive.eq("B0_uniform").all()
    assert (table.high.drop("B0_uniform") > 0).all()

    figure, axis = plt.subplots(figsize=(WIDTH, 2.5), layout="constrained")
    for height, (model, name, colour) in enumerate(reversed(rows)):
        value = table.log_loss[model]
        axis.plot([guess, value], [height, height], color=colour, linewidth=2, alpha=0.45,
                  solid_capstyle="butt")
        axis.plot(value, height, "o", color=colour, markersize=7, markeredgecolor="white")
        axis.annotate(f"{value:.2f}", (value, height), (-7 if value < guess else 7, 0),
                      textcoords="offset points", va="center",
                      ha="right" if value < guess else "left")
    axis.axvline(guess, color=GREY, linewidth=1.2, dashes=(5, 3), zorder=0)
    axis.annotate(f"Even guess: {guess:.2f}", (guess, 1), (4, 1),
                  xycoords=("data", "axes fraction"), textcoords="offset points",
                  va="bottom", color=GREY)
    axis.set_yticks(range(len(rows)), [name for _, name, _ in reversed(rows)], color=INK)
    axis.set(xlim=(1.25, 1.70), ylim=(-0.6, len(rows) - 0.4))
    axis.set_xticks([1.3, 1.4, 1.5, 1.6, 1.7])
    axis.spines["left"].set_visible(False)
    axis.set_xlabel("Log loss (lower is better)")
    for name, colour in (("Naive", NAIVE), ("Econometrics", ECONOMETRICS),
                         ("Machine learning", ML)):
        axis.plot([], [], "o", color=colour, label=name, markersize=6)
    axis.legend(frameon=False, loc="center right", handletextpad=0.2, bbox_to_anchor=(1, 0.36))
    save(figure, "2_regime_scores", "Prediction of the four regimes, 12 months ahead")


def three_questions(questions: pd.DataFrame) -> None:
    table = questions.query("horizon == 12").set_index(["target", "question"])
    assert (table.verdict == "inconclusive").all() and (table.p_holm > 0.05).all()
    rows = [("information", "9 variables vs 3"), ("non-linearity", "Neural network vs logit"),
            ("ML vs econometrics", "ML vs econometrics")]

    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.0), layout="constrained", sharey=True)
    for axis, target, name, limit in zip(axes, ("regime", "recession"),
                                         ("Four regimes", "Recessions"), (0.55, 0.13)):
        axis.axvline(0, color=GREY, linewidth=1.2, dashes=(5, 3), zorder=0)
        for height, (question, _) in zip((2, 1, 0), rows):
            row = table.loc[(target, question)]
            axis.plot([row.low, row.high], [height, height], color=BLUE, linewidth=2.4,
                      solid_capstyle="round")
            axis.plot(row.difference, height, "o", color=BLUE, markersize=7,
                      markeredgecolor="white")
        axis.set(xlim=(-limit, limit), ylim=(-0.5, 2.5))
        axis.set_title(name, fontsize=8, loc="left")
        axis.spines["left"].set_visible(False)
        axis.set_xlabel("Difference in log loss")
    axes[0].set_yticks([2, 1, 0], [text for _, text in rows], color=INK)
    save(figure, "3_three_questions", "The three questions, 12 months ahead")


def recession_probabilities(forecasts: pd.DataFrame, recession: pd.Series) -> None:
    lines = {model: table.set_index("target_month")["1"].loc[:"2025-02"]
             for model, table in forecasts.query("horizon == 12").groupby("model")}
    probit, ml = lines["E1_probit"], lines["ML1_logit_9"]
    quiet = slice("2024-01", "2024-12")
    assert recession.loc[quiet].sum() == 0
    assert probit.loc[quiet].mean() > 0.5 and ml.loc[quiet].mean() > 0.5
    assert recession.loc["2021-01":"2022-12"].sum() == 0
    assert ml.loc["2022"].max() > 0.9 and probit.loc["2022"].max() < 0.2

    figure, axis = plt.subplots(figsize=(WIDTH, 2.4), layout="constrained")
    shade_recessions(axis, recession.loc[probit.index[0]:probit.index[-1]])
    for line, colour, name in ((probit, ECONOMETRICS, "Probit"),
                               (ml, ML, "Penalised logit, 9 variables")):
        axis.plot(line.index.to_timestamp(), 100 * line, color=colour, linewidth=1.4, label=name)
    axis.set(ylim=(0, 100), xlim=(probit.index[0].start_time, pd.Timestamp("2026-01-01")))
    axis.set_xticks([pd.Timestamp(f"{year}-01-01") for year in range(1990, 2026, 5)],
                    range(1990, 2026, 5))
    axis.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.fill_between([], [], color=SHADE, label="NBER recessions")
    axis.legend(frameon=False, loc="upper left", ncols=3, bbox_to_anchor=(-0.01, 1.14),
                borderaxespad=0)
    save(figure, "4_recession_probabilities", "Probability of recession, 12 months ahead")


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    labels = read_monthly(PROCESSED / "labels.csv")
    forecasts = pd.concat(pd.read_csv(RESULTS / f"forecasts_recession_{kind}.csv")
                          for kind in ("baselines", "ml"))
    forecasts["target_month"] = pd.PeriodIndex(forecasts.target_month, freq="M")

    print("Figures:")
    four_regimes(labels)
    regime_scores(pd.read_csv(RESULTS / "evaluate_scores.csv"))
    three_questions(pd.read_csv(RESULTS / "evaluate_questions.csv"))
    recession_probabilities(forecasts, labels.recession)


if __name__ == "__main__":
    main()
