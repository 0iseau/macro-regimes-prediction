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
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from helpers import PROCESSED, read_monthly

REGIMES = ["Disinflationary expansion", "Reflation", "Stagflation", "Slowdown"]
CLASSES = {"regime": REGIMES, "recession": [0, 1]}
HORIZONS = (12, 6)
FIRST_ORIGIN = pd.Period("1985-01")
FIRST_MONTH = pd.Period("1968-02")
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


def with_floor(table: pd.DataFrame) -> pd.DataFrame:
    """No probability under 0.1%, and a total of 1."""
    table = table.clip(lower=FLOOR)
    return table.div(table.sum(axis=1), axis=0)


def one_year(models: dict[str, Model], target: str, horizon: int, year: int,
             panel: pd.DataFrame, known: pd.DataFrame,
             recession: pd.Series) -> dict[str, list]:
    """Train every model in January and forecast from each month of the year.

    A model may also give its chosen `settings`, and the forecasts of its
    `members` when it is an average of several networks.
    """
    classes, january = CLASSES[target], pd.Period(f"{year}-01")
    inputs, outcome = training_pairs(
        panel, known_outcomes(target, january, known, recession), horizon)
    facts = EXPECTED.get((target, horizon, str(january)))
    found = (len(outcome), str(outcome.index[-1] + horizon))
    if facts and panel.index[0] == FIRST_MONTH and facts != found:
        raise ValueError(f"wrong training set: {target}, {horizon}, {january}")

    now = panel.loc[january:pd.Period(f"{year}-12")]
    out = {"forecasts": [], "settings": [], "members": []}
    for name, train in models.items():
        predict = train(inputs, outcome, classes, horizon + DELAY[target])
        table = with_floor(predict(now)[classes])
        table.insert(0, "horizon", horizon)
        table.insert(1, "model", name)
        table.insert(2, "target_month", now.index + horizon)
        out["forecasts"].append(table)
        if hasattr(predict, "settings"):
            out["settings"].append(pd.DataFrame(
                [{"horizon": horizon, "refit": january, "model": name, **predict.settings}]))
        if hasattr(predict, "members"):
            for seed, member in enumerate(predict.members(now)):
                member = with_floor(member[classes])
                member.insert(0, "horizon", horizon)
                member.insert(1, "seed", seed)
                out["members"].append(member)
    return out


def forecast(models: dict[str, Model], target: str, panel: pd.DataFrame,
             known: pd.DataFrame, recession: pd.Series, years: range | None = None,
             jobs: int = 1, horizons: tuple = HORIZONS) -> dict[str, pd.DataFrame]:
    """Probabilities of every model at every origin and horizon."""
    years = years or range(FIRST_ORIGIN.year, panel.index[-1].year + 1)
    parts = Parallel(n_jobs=jobs)(
        delayed(one_year)(models, target, horizon, year, panel, known, recession)
        for horizon in horizons for year in years)
    tables = {}
    for key in ("forecasts", "settings", "members"):
        rows = [table for part in parts for table in part[key]]
        if rows:
            tables[key] = pd.concat(rows)
    for key in tables.keys() & {"forecasts", "members"}:
        tables[key] = tables[key].rename_axis("origin").reset_index()
    months = ((panel.index >= pd.Period(f"{years[0]}-01"))
              & (panel.index <= pd.Period(f"{years[-1]}-12"))).sum()
    check(tables["forecasts"], CLASSES[target], len(models) * len(horizons) * months)
    return tables


def check(result: pd.DataFrame, classes: list, expected: int) -> None:
    """Valid probabilities, and the same months for every model."""
    values = result[classes].to_numpy()
    if np.isnan(values).any() or (values < 0).any() or not np.allclose(values.sum(1), 1):
        raise ValueError("invalid probabilities")
    if len(result) != expected or result.duplicated(["origin", "horizon", "model"]).any():
        raise ValueError("a forecast is missing or repeated")


def check_no_future(models: dict[str, Model], target: str, result: pd.DataFrame,
                    panel: pd.DataFrame, known: pd.DataFrame, recession: pd.Series,
                    dates: tuple = ("1996-01", "2008-09", "2020-04"),
                    jobs: int = 1) -> None:
    """Delete what was not published at a date and forecast again from that
    year: the forecasts made until the date must not move."""
    for date in map(pd.Period, dates):
        old = forecast(models, target, panel.loc[:date], known.loc[:, known.columns <= date],
                       recession.loc[:date - DELAY["recession"]],
                       years=range(date.year, date.year + 1), jobs=jobs)["forecasts"]
        same = result[(result.origin <= date) & (result.origin >= pd.Period(f"{date.year}-01"))]
        pd.testing.assert_frame_equal(old, same.reset_index(drop=True))
