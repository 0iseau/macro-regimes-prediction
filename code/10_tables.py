"""Stage 10 -- write the two tables of the paper.

  1. scores of the models
  2. robustness of the third question

It also computes the numbers of the text that no other stage saves.

Input:  data/ and results/ (stages 1 to 8)
Output: paper/tables/*.tex
        results/text_numbers.csv

    python code/10_tables.py

Written with the help of Claude Code, which was also asked to format the tables.
"""

from __future__ import annotations

import pandas as pd

from helpers import (PROCESSED, RAW, RESULTS, ROOT, read_monthly, read_vintages,
                     yearly_change)

TABLES = ROOT / "paper" / "tables"

NAMES = {"B0_uniform": "Even guess", "B1_frequencies": "Past frequencies",
         "B2_transitions": "Usual next regime", "E1_probit": "Probit, yield curve",
         "E2_logit": "Logit, 3 variables", "ML1_logit_3": "Penalised logit, 3 variables",
         "ML1_logit_9": "Penalised logit, 9 variables", "ML2_pca_logit": "PCA + logit",
         "ML3_pca_network": "PCA + neural network"}

TESTS = {"main": "Main result", "1. jobs and production": "1. Growth: jobs and production",
         "2. median of whole past": "2. Median of the whole past",
         "3. without 2020-2021": "3. Without 2020--2021",
         "4. first labels": "4. First published labels"}


def write(name: str, columns: str, header: list[str], rows: list[list[str]]) -> None:
    """One LaTeX table. An empty row becomes a line across the table."""
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *header, r"\midrule"]
    lines += [" & ".join(row) + r" \\" if row else r"\midrule" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")
    print(f"  paper/tables/{name}.tex")


def signed(value: float, digits: int = 2) -> str:
    return f"${value:+.{digits}f}$"


def interval(row: pd.Series, digits: int = 2) -> str:
    return f"$[{row.low:+.{digits}f},\\ {row.high:+.{digits}f}]$"


def scores(table: pd.DataFrame) -> None:
    columns = [("regime", 12), ("regime", 6), ("recession", 12), ("recession", 6)]
    best = {key: table[(table.target == key[0]) & (table.horizon == key[1])].log_loss.min()
            for key in columns}
    table = table.set_index(["target", "horizon", "model"])
    rows = []
    for model, name in NAMES.items():
        if model in ("E1_probit", "ML1_logit_3"):
            rows.append([])
        row = [name]
        for key in columns:
            if (*key, model) not in table.index:
                row += ["--", "--"]
                continue
            score = table.loc[(*key, model)]
            text = f"{score.log_loss:.3f}"
            row += [rf"\textbf{{{text}}}" if score.log_loss == best[key] else text,
                    f"{score.brier:.3f}"]
        rows.append(row)
    write("1_scores", "@{}lcccccccc@{}", [
        r"& \multicolumn{4}{c}{Four regimes} & \multicolumn{4}{c}{Recessions} \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        r"& \multicolumn{2}{c}{12 months} & \multicolumn{2}{c}{6 months} "
        r"& \multicolumn{2}{c}{12 months} & \multicolumn{2}{c}{6 months} \\",
        r"Model" + r" & Log loss & Brier" * 4 + r" \\"], rows)


def robustness(table: pd.DataFrame) -> None:
    table = table[table.question == "ML vs econometrics"].set_index(["target", "test"])
    rows = []
    for test, name in TESTS.items():
        row = [name]
        for target in ("regime", "recession"):
            if (target, test) not in table.index:
                row += ["--", "--", "--"]
                continue
            result = table.loc[(target, test)]
            p = f"{result.p_holm:.3f}" if result.p_holm < 0.05 else f"{result.p_holm:.2f}"
            row += [signed(result.difference, 3), interval(result, 3), p]
        rows.append(row)
        if test == "main":
            rows.append([])
    write("2_robustness", "@{}lcccccc@{}", [
        r"& \multicolumn{3}{c}{Four regimes} & \multicolumn{3}{c}{Recessions} \\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        r"What changes" + r" & Diff. & 95\% margin & $p$" * 2 + r" \\"], rows)


def text_numbers() -> pd.Series:
    """Numbers quoted in the text of the paper and saved nowhere else."""
    jobs = read_vintages("payrolls")
    result = {}
    # Jobs lost from December 2007 to September 2008, in millions
    for name, version in (("october_2008", jobs[pd.Period("2008-10")]),
                          ("today", jobs.iloc[:, -1])):
        result[f"jobs_lost_2008_{name}"] = (version["2007-12"] - version["2008-09"]) / 1000

    growth = yearly_change(read_monthly(RAW / "monthly.csv").payrolls).rolling(3).mean()
    for month in ("1974-01", "2026-09"):
        result[f"median_job_growth_{month}"] = growth.rolling(120).median()[month]

    # Months of high inflation from 1986 to 1999: share, and probability given
    high = ["Reflation", "Stagflation"]
    labels = read_monthly(PROCESSED / "labels.csv")
    result["high_inflation_share"] = labels.regime["1986-01":"1999-12"].isin(high).mean()
    forecasts = pd.read_csv(RESULTS / "forecasts_regime_ml.csv").query(
        "horizon == 12 and '1986-01' <= target_month <= '1999-12'")
    for model, table in forecasts.groupby("model"):
        result[f"high_inflation_probability_{model}"] = table[high].sum(axis=1).mean()

    # False alerts in the 24 months after a recession
    signals = read_monthly(RESULTS / "identify_signals.csv")
    after = signals.recession.shift().rolling(24, min_periods=1).max() == 1
    for method, limit in (("markov", 0.5), ("sahm", 0.5)):
        false = (signals[method].round(9) >= limit) & (signals.recession == 0)
        result[f"false_alerts_{method}"] = false.sum()
        result[f"false_alerts_after_recession_{method}"] = (false & after).sum()
    return pd.Series(result, name="value").rename_axis("number")


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    print("Tables:")
    scores(pd.read_csv(RESULTS / "evaluate_scores.csv"))
    robustness(pd.read_csv(RESULTS / "robustness_questions.csv"))
    numbers = text_numbers()
    numbers.to_csv(RESULTS / "text_numbers.csv", float_format="%.4f", lineterminator="\n")
    print(numbers.round(3).to_string())


if __name__ == "__main__":
    main()
