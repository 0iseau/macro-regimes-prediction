"""Stage 8 -- does the answer survive when one choice changes?

One change at a time, 12 months ahead, with the same models, the same three
questions and the same margins of error as stage 7. Everything is reported.

Fixed before any score was known:
  1. growth measured by jobs AND industrial production, each gap divided by
     its usual size over 10 years, then averaged
  2. "high" and "low" compared with the median of the whole past since 1950,
     instead of the last 10 years
  3. without the months to forecast in 2020-2021 (Covid)
  4. scored against the labels first published (regimes only)
  5. ML1 with and without the corporate credit spread, which starts in 1973:
     trained since 1974, so the first forecast is made in January 1990

Announced in the proposal, but run after the scores were known:
  6. ML2 and ML3 on the small set of 3 variables, the one of E2

Exploratory, decided after the scores were known:
  - what does ML1 gain over E2: the penalty, or the 6 extra variables?
  - ML1 with the same penalty every year, for each of the 6 penalties
  - the three questions without each block of 36 months in turn (the last
    block is shorter)

Limit: in test 1, two verdicts on regimes depend on chance. "The network loses"
disappears with other starting seeds, and "9 variables beat 3" with other
bootstrap draws or blocks of 24 months. Read both as inconclusive.

Input:  data/ and results/forecasts_*.csv (stages 1, 2, 3, 5 and 6)
Output: results/robustness_questions.csv   the three questions in tests 1 to 4
        results/robustness_scores.csv      log loss of every model in every test
        results/robustness_pairs.csv       one model against another: tests 5
                                           and 6, penalty or variables
        results/robustness_periods.csv     the questions without each block

    python code/08_robustness.py

Written with Claude Code (Anthropic), asked to code the tests chosen by
Danny Al Fallouji.
"""

from __future__ import annotations

import os

# One thread per process: the work is already shared between processes.
os.environ.setdefault("OMP_NUM_THREADS", "1")

from importlib import import_module  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forecasting import CLASSES, forecast, load  # noqa: E402
from helpers import (LARGE_SET, LATE, PROCESSED, RAW, RESULTS, SMALL_SET,  # noqa: E402
                     fill_october_2025, gap, read_monthly, read_vintages, yearly_change)

clean, regimes = import_module("02_clean"), import_module("03_regimes")
baselines, ml, evaluate = (import_module(name) for name in
                           ("05_baselines", "06_models", "07_evaluate"))

HORIZON = 12
JOBS = -2    # all processor cores but one


# ------------------------------------------- other definitions of a regime

def scaled_gap(level: pd.Series) -> pd.Series:
    """The gap divided by the usual size of the changes over 10 years, so that
    jobs and production can be averaged."""
    size = yearly_change(level).rolling(3).mean().rolling(120).std()
    return (gap(level) / size).round(9)


def long_gap(level: pd.Series) -> pd.Series:
    """The gap to the median of the whole past since 1950."""
    change = yearly_change(level.loc["1950-01":]).rolling(3).mean()
    return (change - change.expanding(120).median()).round(9)


# test -> (measures of growth, their gap, gap of inflation)
DEFINITIONS = {
    "main": (["payrolls"], gap, gap),
    "1. jobs and production": (["payrolls", "industrial_production"], scaled_gap, gap),
    "2. median of whole past": (["payrolls"], long_gap, long_gap),
}


def average(series: list[pd.Series]) -> pd.Series:
    return pd.concat(series, axis=1).mean(axis=1, skipna=False)


def redefine(test: str, panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Inputs, labels known each January and final labels under a definition."""
    measures, growth_gap, inflation_gap = DEFINITIONS[test]
    monthly = fill_october_2025(read_monthly(RAW / "monthly.csv"))
    vintages = [read_vintages(name) for name in measures]
    inflation = inflation_gap(monthly.cpi)
    months = pd.period_range(regimes.FIRST, regimes.LAST, freq="M", name="month")

    panel = panel.copy()
    panel["growth_gap"] = average([clean.latest_in_vintage(v, panel.index, growth_gap)
                                   for v in vintages])
    panel["inflation_gap"] = clean.known_with_lag(inflation, panel.index, "cpi")

    final = regimes.classify(average([growth_gap(monthly[name]) for name in measures])[months],
                             inflation[months])
    known, before = {}, final.iloc[:0]
    for date in regimes.REFITS:
        growth = average([growth_gap(v[date].dropna()) for v in vintages]).dropna()
        last = pd.Period(LATE["cpi"].get(str(date), str(date - 1)))
        both = growth.index.intersection(inflation.loc[:last].dropna().index)
        now = regimes.classify(growth[both], inflation[both])
        # Production published from 1991 to 1998 starts late: for the older
        # months, keep the label known one year before.
        known[date] = before = now.combine_first(before)
    return panel, pd.DataFrame(known).reindex(months), final


def check_known(known: pd.DataFrame) -> None:
    """No training label may be missing, except prices that came out late."""
    for date in known:
        last = pd.Period(LATE["cpi"].get(str(date), str(date - 1)))
        if known.loc[:last, date].isna().any() or known.loc[last + 1:, date].notna().any():
            raise ValueError(f"wrong set of labels known in {date}")


def check_definitions(panel: pd.DataFrame, known: pd.DataFrame, final: pd.Series) -> None:
    """The main definition, rebuilt here, must give the files of stages 2 and 3."""
    new_panel, new_known, new_final = redefine("main", panel)
    if (not np.allclose(new_panel[LARGE_SET], panel[LARGE_SET], atol=1e-6)
            or not new_known.equals(known) or not new_final.equals(final)):
        raise ValueError("the main definition does not give back stages 2 and 3")


# ------------------------------------------------------------------ scores

def losses(table: pd.DataFrame, target: str, labels: pd.Series) -> tuple:
    """Log loss and Brier score: one row per month, one column per model."""
    last = pd.Period(evaluate.LAST_TARGET[target])
    table = table[table.target_month <= last].copy()
    truth = pd.Index(CLASSES[target]).get_indexer(labels.reindex(table.target_month))
    if (truth < 0).any():
        raise ValueError("a scored month has no outcome")
    values = table[CLASSES[target]].to_numpy()
    table["log_loss"], table["brier"] = evaluate.log_loss(values, truth), evaluate.brier(values,
                                                                                       truth)
    wide = [table.pivot(index="target_month", columns="model", values=score)
            for score in ("log_loss", "brier")]
    if wide[0].isna().any(axis=None):
        raise ValueError("the models are not scored on the same months")
    return tuple(wide)


def saved(target: str) -> pd.DataFrame:
    """Forecasts of stages 5 and 6."""
    table = pd.concat([pd.read_csv(RESULTS / f"forecasts_{target}_{name}.csv")
                       for name in ("baselines", "ml")])
    table = table[table.horizon == HORIZON].rename(columns={str(c): c for c in CLASSES[target]})
    table["target_month"] = pd.PeriodIndex(table.target_month, freq="M")
    return table


def pair(test: str, target: str, wide: pd.DataFrame, model: str, rival: str) -> dict:
    """Difference between two models, with its margin of error (no correction,
    no verdict: these are not the three questions)."""
    difference = (wide[model] - wide[rival]).to_numpy()
    low, high, p = evaluate.margin(difference)
    return {"test": test, "target": target, "model": model, "rival": rival,
            "months": len(wide), "loss_model": wide[model].mean(),
            "loss_rival": wide[rival].mean(), "difference": difference.mean(),
            "low": low, "high": high, "p": p}


def without_each_block(wide: pd.DataFrame, target: str) -> list[dict]:
    """The three differences without each block of 36 months (the last is shorter)."""
    rows = []
    for start in range(0, len(wide), evaluate.BLOCK):
        out = wide.index[start:start + evaluate.BLOCK]
        rest = wide.drop(out).mean()
        rows += [{"target": target, "question": question, "without": f"{out[0]} to {out[-1]}",
                  "difference": rest[model] - rest[rival]}
                 for question, (model, rival) in evaluate.QUESTIONS[target].items()]
    return rows


# ---------------------------------------------------------- the extra models

def fixed(penalty: float):
    """ML1 with the same penalty every year."""
    def train(inputs, outcome, classes, wait):
        model = ml.fit(ml.ridge_logit(penalty), inputs[LARGE_SET], outcome)
        return lambda now: ml.probabilities(model, now[LARGE_SET], classes)
    return train


SMALL_MODELS = {
    "ML2_pca_logit_3": ml.tuned(ml.pca_logit, ml.pca_grid(SMALL_SET), SMALL_SET),
    "ML3_pca_network_3": ml.network(SMALL_SET),
}
CREDIT_MODELS = {
    "ML1_without_spread": ml.tuned(ml.ridge_logit, ml.LOGIT_GRID, LARGE_SET),
    "ML1_with_spread": ml.tuned(ml.ridge_logit, ml.LOGIT_GRID, LARGE_SET + ["credit_spread"]),
}
FIXED_MODELS = {f"ML1_penalty_{p:g}": fixed(p) for p in ml.PENALTIES}


def main() -> None:
    panel, known, recession = load()
    labels = read_monthly(PROCESSED / "labels.csv")
    check_definitions(panel, known, labels.regime)
    options = {"jobs": JOBS, "horizons": (HORIZON,)}
    questions, scores, pairs, periods = [], [], [], []

    def report(test: str, target: str, wide: pd.DataFrame, brier: pd.DataFrame,
               ask: bool = True) -> None:
        scores.append(pd.DataFrame({"test": test, "target": target, "model": wide.columns,
                                    "months": len(wide), "log_loss": wide.mean().to_numpy(),
                                    "brier": brier.mean().to_numpy()}))
        if ask:
            table = evaluate.three_questions(wide, brier, target, HORIZON)
            questions.append(table.assign(test=test))

    for target in CLASSES:
        # Tests 3 and 4, and the exploratory tables: saved forecasts, new scores
        table = saved(target)
        wide, brier = losses(table, target, labels[target])
        report("main", target, wide, brier)
        covid = wide.index.year.isin([2020, 2021])
        report("3. without 2020-2021", target, wide[~covid], brier[~covid])
        if target == "regime":
            report("4. first labels", target, *losses(table, target, labels.regime_first))
            pairs += [pair("penalty", target, wide, "ML1_logit_3", "E2_logit"),
                      pair("extra variables", target, wide, "ML1_logit_9", "ML1_logit_3")]
        periods += without_each_block(wide, target)

        # Tests 1 and 2: new regimes, every model trained again
        models = baselines.MODELS[target] | ml.MODELS
        for test in list(DEFINITIONS)[1:]:
            new_panel, new_known, new_regime = redefine(test, panel)
            check_known(new_known)
            truth = new_regime if target == "regime" else recession
            table = forecast(models, target, new_panel, new_known, recession, **options)
            report(test, target, *losses(table["forecasts"], target, truth))

        # Test 6 and fixed penalties: other models, main regimes
        table = forecast(SMALL_MODELS | FIXED_MODELS, target, panel, known, recession, **options)
        extra, extra_brier = losses(table["forecasts"], target, labels[target])
        for test, names in (("6. three variables", list(SMALL_MODELS)),
                            ("fixed penalty", list(FIXED_MODELS))):
            report(test, target, extra[names], extra_brier[names], ask=False)
        both = extra.join(wide)
        rival = evaluate.QUESTIONS[target]["ML vs econometrics"][1]
        pairs += [pair("6. three variables", target, both, name, rival) for name in SMALL_MODELS]

        # Test 5: shorter history, one more variable
        table = forecast(CREDIT_MODELS, target, panel.loc["1974-01":], known, recession,
                         years=range(1990, 2027), **options)
        wide, brier = losses(table["forecasts"], target, labels[target])
        report("5. credit spread", target, wide, brier, ask=False)
        pairs.append(pair("5. credit spread", target, wide, *reversed(CREDIT_MODELS)))
        print(f"{target}: done", flush=True)

    questions = pd.concat(questions, ignore_index=True)
    questions = questions[["test", "target", "question", "model", "rival", "difference", "low",
                           "high", "p_holm", "p_24_holm", "beats_best_naive", "brier_difference",
                           "brier_p_holm", "verdict"]].sort_values(["target", "question", "test"])
    tables = {"questions": questions, "scores": pd.concat(scores), "pairs": pd.DataFrame(pairs),
              "periods": pd.DataFrame(periods)}
    for name, table in tables.items():
        table.to_csv(RESULTS / f"robustness_{name}.csv", index=False, float_format="%.6f",
                     lineterminator="\n")

    print("\nThe three questions (negative difference = the model beats its rival)")
    print(questions.drop(columns=["model", "rival"]).round(3).to_string(index=False))
    print("\nLog loss")
    print(tables["scores"].pivot_table(index=["target", "model"], columns="test",
                                       values="log_loss").round(3).to_string())
    print("\nOne model against another")
    print(tables["pairs"].round(3).to_string(index=False))
    print("\nWithout each block of 36 months: range of the difference")
    print(tables["periods"].groupby(["target", "question"]).difference.agg(["min", "max"])
          .round(3).to_string())


if __name__ == "__main__":
    main()
