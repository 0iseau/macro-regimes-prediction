"""The forecasting game, shared by the baselines (stage 5) and the machine
learning models (stage 6), so that every model plays by the same rules.

  - One forecast at the end of each month since January 1985, for 6 and 12
    months later.
  - Models are trained again every January on all pairs (inputs of month s,
    outcome of month s + h) since February 1968 whose outcome was known then.
  - Regimes: labels as they were known that January. Recessions: only months at
    least 21 months old, the longest delay of an NBER announcement.

  - No outcome is ever given less than 0.1%, whatever the model: a forecaster
    who says "impossible" and is wrong would get an infinite penalty.

A model is a function train(inputs, outcome, classes, wait) that returns
another function: inputs -> table of probabilities, one column per class.
`wait` is the number of months before the outcome of a pair is known: a model
that tunes itself must leave this gap between training and validation months.

Written with Claude Code (Anthropic), asked to code the rules of the test
chosen by Danny Al Fallouji.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from helpers import PROCESSED, read_monthly

REGIMES = ["Disinflationary expansion", "Reflation", "Stagflation", "Slowdown"]
CLASSES = {"regime": REGIMES, "recession": [0, 1]}
HORIZONS = (12, 6)
FIRST_ORIGIN = pd.Period("1985-01")
DELAY = {"regime": 1, "recession": 21}   # months before an outcome is published
FLOOR = 0.001

# Training sets checked by hand: (target, horizon, refit) -> pairs, last outcome
EXPECTED = {
    ("regime", 12, "1985-01"): (191, "1984-12"),
    ("regime", 6, "1996-01"): (328, "1995-11"),       # December prices came out late
    ("recession", 12, "1985-01"): (171, "1983-04"),
    ("recession", 6, "2026-01"): (669, "2024-04"),
}

Model = Callable[[pd.DataFrame, pd.Series, list, int], Callable[[pd.DataFrame], pd.DataFrame]]


def logit(penalty: float) -> LogisticRegression:
    """Logit with a ridge penalty (0 = none). scikit-learn 1.10 renamed the
    setting: alpha = penalty, formerly C = 1 / penalty."""
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=penalty, max_iter=10_000, tol=1e-8)
    return LogisticRegression(C=1 / penalty if penalty else np.inf, max_iter=10_000,
                              tol=1e-8)


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Inputs, regime labels known each January, and recessions."""
    panel = read_monthly(PROCESSED / "panel.csv")
    known = read_monthly(PROCESSED / "labels_known.csv")
    known.columns = pd.PeriodIndex(known.columns, freq="M")
    return panel, known, read_monthly(PROCESSED / "labels.csv").recession


def known_outcomes(target: str, date: pd.Period, known: pd.DataFrame,
                   recession: pd.Series) -> pd.Series:
    """Outcomes that had been published at `date`."""
    if target == "regime":
        return known[date].dropna()
    return recession.loc[:date - DELAY["recession"]]


def training_pairs(panel: pd.DataFrame, outcomes: pd.Series,
                   horizon: int) -> tuple[pd.DataFrame, pd.Series]:
    """Inputs of month s and outcome of month s + horizon."""
    months = panel.index[(panel.index + horizon).isin(outcomes.index)]
    return panel.loc[months], pd.Series(outcomes[months + horizon].to_numpy(), index=months)


def forecast(models: dict[str, Model], target: str, panel: pd.DataFrame,
             known: pd.DataFrame, recession: pd.Series) -> pd.DataFrame:
    """Probabilities of every model at every origin, for both horizons."""
    classes, tables = CLASSES[target], []
    for horizon in HORIZONS:
        for year in range(FIRST_ORIGIN.year, panel.index[-1].year + 1):
            january = pd.Period(f"{year}-01")
            inputs, outcome = training_pairs(
                panel, known_outcomes(target, january, known, recession), horizon)
            facts = EXPECTED.get((target, horizon, str(january)))
            if facts and facts != (len(outcome), str(outcome.index[-1] + horizon)):
                raise ValueError(f"wrong training set: {target}, {horizon}, {january}")
            now = panel.loc[january:pd.Period(f"{year}-12")]
            for name, train in models.items():
                table = train(inputs, outcome, classes, horizon + DELAY[target])(now)
                table = table[classes].clip(lower=FLOOR)
                table = table.div(table.sum(axis=1), axis=0)
                table.insert(0, "horizon", horizon)
                table.insert(1, "model", name)
                table.insert(2, "target_month", now.index + horizon)
                tables.append(table)
    result = pd.concat(tables).rename_axis("origin").reset_index()
    check(result, classes, len(models), panel.index[-1])
    return result


def check(result: pd.DataFrame, classes: list, models: int, last: pd.Period) -> None:
    """Valid probabilities, and the same months for every model."""
    values = result[classes].to_numpy()
    if np.isnan(values).any() or (values < 0).any() or not np.allclose(values.sum(1), 1):
        raise ValueError("invalid probabilities")
    expected = models * len(HORIZONS) * ((last - FIRST_ORIGIN).n + 1)
    if len(result) != expected or result.duplicated(["origin", "horizon", "model"]).any():
        raise ValueError("a forecast is missing or repeated")


def check_no_future(models: dict[str, Model], target: str, result: pd.DataFrame,
                    panel: pd.DataFrame, known: pd.DataFrame, recession: pd.Series,
                    dates: tuple = ("1996-01", "2008-09", "2020-04")) -> None:
    """Delete what was not published at a date and forecast again: the
    forecasts made until then must not move."""
    for date in map(pd.Period, dates):
        old = forecast(models, target, panel.loc[:date],
                       known.loc[:, known.columns <= date], recession.loc[:date - DELAY["recession"]])
        same = result[result.origin <= date].reset_index(drop=True)
        pd.testing.assert_frame_equal(old, same)
