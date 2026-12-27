"""Stage 9 -- the five figures of the paper, one idea each.

  1. growth and inflation, each high or low, give four regimes
  2. in October 2008, official figures showed only half of the job losses
  3. twelve months ahead, no model clearly beats an even guess on regimes
  4. the three questions have no clear answer
  5. both approaches announced a recession for 2024 that did not come

The title of a figure states its idea. Before drawing, each function checks
that the numbers still support this title, and stops if they do not.

Input:  data/raw/vintages_payrolls.csv, data/processed/labels.csv,
        results/evaluate_*.csv and results/forecasts_recession_*.csv
Output: figures/*.pdf (paper) and figures/*.png (screen)

    python code/09_figures.py

Written with Claude Code (Anthropic), asked to draw the five figures chosen by
Danny Al Fallouji.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")    # draw to files, no window

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from helpers import FIGURES, PROCESSED, RESULTS, read_monthly, read_vintages  # noqa: E402

# Colours tested for colour-blind readers; names are always written as well.
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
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

    figure, axis = plt.subplots(figsize=(WIDTH, 2.6), layout="constrained")
    for name, (column, row, colour) in boxes.items():
        axis.add_patch(plt.Rectangle((column + 0.015, row + 0.03), 0.97, 0.94, color=colour,
                                     alpha=0.22, linewidth=0))
        # Example: the longest period, the latest one if two are equal
        start, end = max(spells(labels.regime == name), key=lambda spell: (
            (spell[1].to_period("M") - spell[0].to_period("M")).n, spell[0]))
        middle = column + 0.5
        axis.text(middle, row + 0.76, name, ha="center", va="center", fontsize=9,
                  fontweight="bold")
        axis.text(middle, row + 0.47, f"{share[name]:.0%} of months", ha="center", va="center",
                  fontsize=9)
        axis.text(middle, row + 0.22, f"e.g. {start:%b %Y} to {end:%b %Y}", ha="center",
                  va="center", fontsize=7, color=GREY)
    axis.set(xlim=(0, 2), ylim=(0, 2))
    axis.set_xticks([0.5, 1.5], ["Growth low", "Growth high"], fontsize=8.5, color=INK)
    axis.set_yticks([0.5, 1.5], ["Inflation\nlow", "Inflation\nhigh"], fontsize=8.5, color=INK)
    axis.spines[["left", "bottom"]].set_visible(False)
    save(figure, "1_regimes", "Growth and inflation, high or low: four regimes")


def jobs_in_2008(vintages: pd.DataFrame) -> None:
    start, seen, last = pd.Period("2007-12"), pd.Period("2008-10"), pd.Period("2008-09")
    now = vintages.iloc[:, -1]
    now = (now - now[start]).loc["2007-06":last] / 1000
    then = vintages[seen]
    then = (then - then[start]).loc["2007-06":last] / 1000
    assert then.index[-1] == last and 0.4 < then[last] / now[last] < 0.55

    figure, axis = plt.subplots(figsize=(WIDTH, 2.3), layout="constrained")
    days = now.index.to_timestamp()
    axis.fill_between(days, then, now, where=now.index >= start, color=VIOLET, alpha=0.10,
                      linewidth=0)
    axis.axhline(0, color="#b5b5b5", linewidth=0.8)
    for line, colour, name in ((then, NAIVE, "Known in October 2008"),
                               (now, VIOLET, "Known today")):
        axis.plot(days, line, color=colour, linewidth=2, solid_capstyle="round")
        axis.plot(days[-1], line.iloc[-1], "o", color=colour, markersize=6,
                  markeredgecolor="white")
        axis.annotate(f"{name}\n{-line.iloc[-1]:.1f} million jobs lost",
                      (days[-1], line.iloc[-1]), (8, 0), textcoords="offset points", va="center")
    ticks = pd.PeriodIndex(["2007-06", "2007-09", "2007-12", "2008-03", "2008-06", "2008-09"],
                           freq="M")
    axis.set_xticks(ticks.to_timestamp(), ticks.strftime("%b %Y"))
    axis.set_yticks([-1.5, -1, -0.5, 0], ["-1.5", "-1.0", "-0.5", "0"])
    axis.set(xlim=(days[0], pd.Timestamp("2009-01-20")), ylim=(-1.85, 0.1))
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_ylabel("Jobs since December 2007\n(millions)")
    save(figure, "2_jobs_2008",
         "In October 2008, official figures showed only half of the job losses")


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
    axis.annotate(f"Even guess, 25% each: {guess:.2f}", (guess, 1), (4, 1),
                  xycoords=("data", "axes fraction"), textcoords="offset points",
                  va="bottom", color=GREY)
    axis.annotate("better than a guess", (guess, 0), (-6, 4), color=GREY, fontsize=6.8,
                  xycoords=("data", "axes fraction"), textcoords="offset points", ha="right")
    axis.annotate("worse than a guess", (guess, 0), (6, 4), color=GREY, fontsize=6.8,
                  xycoords=("data", "axes fraction"), textcoords="offset points")
    axis.set_yticks(range(len(rows)), [name for _, name, _ in reversed(rows)], color=INK)
    axis.set(xlim=(1.25, 1.70), ylim=(-1.1, len(rows) - 0.4))
    axis.spines["left"].set_visible(False)
    axis.set_xlabel("Error of the probabilities (log loss): lower is better")
    for name, colour in (("Naive", NAIVE), ("Econometrics", ECONOMETRICS),
                         ("Machine learning", ML)):
        axis.plot([], [], "o", color=colour, label=name, markersize=6)
    axis.legend(frameon=False, loc="center right", handletextpad=0.2, bbox_to_anchor=(1, 0.36))
    save(figure, "3_regime_scores",
         "Regimes 12 months ahead: no model clearly beats an even guess")


def three_questions(questions: pd.DataFrame) -> None:
    table = questions.query("horizon == 12").set_index(["target", "question"])
    assert (table.verdict == "inconclusive").all() and (table.p_holm > 0.05).all()
    rows = [("ML vs econometrics", "ML rather than\neconometrics?", BLUE),
            ("information", "9 variables\nrather than 3?", NAIVE),
            ("non-linearity", "Neural network\nrather than logit?", NAIVE)]

    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), layout="constrained", sharey=True)
    for axis, target, name, limit in zip(axes, ("regime", "recession"),
                                         ("Four regimes", "Recessions"), (0.55, 0.13)):
        axis.axvline(0, color=GREY, linewidth=1.2, dashes=(5, 3), zorder=0)
        for height, (question, _, colour) in zip((2, 1, 0), rows):
            row = table.loc[(target, question)]
            axis.plot([row.low, row.high], [height, height], color=colour, linewidth=2.4,
                      solid_capstyle="round")
            axis.plot(row.difference, height, "o", color=colour, markersize=7,
                      markeredgecolor="white")
        axis.set(xlim=(-limit, limit), ylim=(-0.5, 2.95))
        axis.text(-0.05 * limit, 2.6, "\N{LEFTWARDS ARROW} yes", ha="right")
        axis.text(0.05 * limit, 2.6, "no \N{RIGHTWARDS ARROW}")
        axis.set_title(name, fontsize=8, loc="left")
        axis.spines["left"].set_visible(False)
        axis.set_xlabel("Difference in log loss, with 95% margin", fontsize=6.8)
    axes[0].set_yticks([2, 1, 0], [text for _, text, _ in rows], color=INK)
    axes[1].annotate("not significant after\ncorrection (p = "
                     f"{table.p_holm[('recession', 'ML vs econometrics')]:.2f})",
                     (0, 2), (5, -7), textcoords="offset points", va="top", fontsize=6.3,
                     color=GREY)
    save(figure, "4_three_questions", "Three questions, no clear answer")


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
    for line, colour, name in ((probit, ECONOMETRICS, "Probit (econometrics)"),
                               (ml, ML, "Penalised logit, 9 variables (ML)")):
        axis.plot(line.index.to_timestamp(), 100 * line, color=colour, linewidth=1.4, label=name)
    axis.set(ylim=(0, 100), xlim=(probit.index[0].start_time, pd.Timestamp("2032-01-01")))
    axis.set_xticks([pd.Timestamp(f"{year}-01-01") for year in range(1990, 2026, 5)],
                    range(1990, 2026, 5))
    axis.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_ylabel("Probability of recession\nannounced 12 months before")
    axis.set_xlabel("Month forecast. Grey bands: NBER recessions", loc="left", fontsize=6.8)
    axis.legend(frameon=False, loc="upper left", ncols=2, bbox_to_anchor=(-0.01, 1.14),
                borderaxespad=0)
    axis.annotate("2022: false alarm,\nML only", (pd.Timestamp("2019-08-01"), 90),
                  ha="right", va="center")
    axis.annotate("2024: false\nalarm, both", (probit.index[-1].end_time, 72), (5, 0),
                  textcoords="offset points", va="center")
    save(figure, "5_recession_probabilities",
         "In 2024, both approaches announced a recession that did not come")


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    labels = read_monthly(PROCESSED / "labels.csv")
    forecasts = pd.concat(pd.read_csv(RESULTS / f"forecasts_recession_{kind}.csv")
                          for kind in ("baselines", "ml"))
    forecasts["target_month"] = pd.PeriodIndex(forecasts.target_month, freq="M")

    print("Figures:")
    four_regimes(labels)
    jobs_in_2008(read_vintages("payrolls"))
    regime_scores(pd.read_csv(RESULTS / "evaluate_scores.csv"))
    three_questions(pd.read_csv(RESULTS / "evaluate_questions.csv"))
    recession_probabilities(forecasts, labels.recession)


if __name__ == "__main__":
    main()
