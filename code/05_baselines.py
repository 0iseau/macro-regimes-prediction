"""Stage 5 -- the reference forecasts that machine learning has to beat.

Three forecasts without any model:
  B0  the same probability for every outcome;
  B1  the frequencies of the past;
  B2  transitions: where do we usually go from today's state? The state is the
      regime known today or, for recessions, high or low growth, because the
      NBER announces recessions months later.

Two classical econometric models, without regularisation:
  E1  probit on the term spread (Estrella and Mishkin, 1998), recessions only;
  E2  logit on the small set: growth gap, inflation gap and term spread.

This stage only writes probabilities. No score is computed before stage 7, so
that the rules of the test cannot be adapted to the results.

Input:  data/processed/ (stages 2 and 3)
Output: results/forecasts_regime_baselines.csv, forecasts_recession_baselines.csv
        results/probit_coefficients.csv   the probit at each January

    python code/05_baselines.py

Written with Claude Code (Anthropic), asked to code the references chosen by
Danny Al Fallouji.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forecasting import (FIRST_ORIGIN, HORIZONS, REGIMES, check_no_future, forecast,
                         known_outcomes, load, logit, training_pairs)
from helpers import RESULTS, SMALL_SET, Clip


def uniform(inputs, outcome, classes, wait):
    """B0: the same probability for every outcome."""
    return lambda now: pd.DataFrame(1 / len(classes), index=now.index, columns=classes)


def frequencies(inputs, outcome, classes, wait):
    """B1: share of each outcome in the past. One imaginary month is added to
    each outcome, so that nothing is declared impossible."""
    count = outcome.value_counts().reindex(classes, fill_value=0) + 1
    share = count / count.sum()
    return lambda now: pd.DataFrame([share] * len(now), index=now.index, columns=classes)


def current_state(inputs: pd.DataFrame, classes: list) -> pd.Series:
    """What is known today: the regime, or high / low growth for recessions."""
    high_growth, high_inflation = inputs.growth_gap >= 0, inputs.inflation_gap >= 0
    if classes != REGIMES:
        return high_growth.map({True: "high growth", False: "low growth"})
    names = np.select([high_growth & ~high_inflation, high_growth & high_inflation,
                       ~high_growth & high_inflation], REGIMES[:3], default=REGIMES[3])
    return pd.Series(names, index=inputs.index)


def transitions(inputs, outcome, classes, wait):
    """B2: outcomes that followed the same state in the past. One imaginary
    month is added to each outcome."""
    states = REGIMES if classes == REGIMES else ["high growth", "low growth"]
    count = pd.crosstab(current_state(inputs, classes), outcome)
    count = count.reindex(index=states, columns=classes, fill_value=0) + 1
    share = count.div(count.sum(axis=1), axis=0)
    return lambda now: share.loc[current_state(now, classes)].set_axis(now.index)


def fit_probit(inputs: pd.DataFrame, outcome: pd.Series):
    model = sm.Probit(outcome, sm.add_constant(inputs[["term_spread"]])).fit(disp=0)
    if not model.mle_retvals["converged"]:
        raise RuntimeError("the probit did not converge")
    return model


def probit(inputs, outcome, classes, wait):
    """E1: probability of recession from the term spread alone."""
    model = fit_probit(inputs, outcome)

    def predict(now):
        recession = model.predict(sm.add_constant(now[["term_spread"]], has_constant="add"))
        return pd.DataFrame({0: 1 - recession, 1: recession})
    return predict


def plain_logit(inputs, outcome, classes, wait):
    """E2: logit without penalty on the small set. Extreme values are brought
    back to the 1% and 99% limits of the training months."""
    model = make_pipeline(Clip(), StandardScaler(), logit(penalty=0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(inputs[SMALL_SET], outcome)
    return lambda now: pd.DataFrame(model.predict_proba(now[SMALL_SET]), index=now.index,
                                    columns=model.classes_
                                    ).reindex(columns=classes, fill_value=0.0)


def check_by_hand() -> None:
    """B1 and B2 on six invented months, with a result computed by hand."""
    inputs = pd.DataFrame({"growth_gap": [1, 1, 1, -1, -1, -1],
                           "inflation_gap": [-1, -1, -1, 1, 1, 1]})
    outcome = pd.Series([REGIMES[0], REGIMES[0], REGIMES[1], REGIMES[2], REGIMES[2],
                         REGIMES[3]])
    expected = {frequencies: [3, 2, 3, 2], transitions: [3, 2, 1, 1]}
    for model, count in expected.items():
        result = model(inputs, outcome, REGIMES, 13)(inputs.iloc[[0]])
        if not np.allclose(result[REGIMES].iloc[0], np.array(count) / sum(count)):
            raise ValueError(f"{model.__name__} does not match the result found by hand")


SIMPLE = {"B0_uniform": uniform, "B1_frequencies": frequencies, "B2_transitions": transitions}
MODELS = {
    "regime": SIMPLE | {"E2_logit": plain_logit},
    "recession": SIMPLE | {"E1_probit": probit, "E2_logit": plain_logit},
}


def probit_coefficients(panel, known, recession) -> pd.DataFrame:
    rows = []
    for horizon in HORIZONS:
        for year in range(FIRST_ORIGIN.year, panel.index[-1].year + 1):
            outcomes = known_outcomes("recession", pd.Period(f"{year}-01"), known, recession)
            inputs, outcome = training_pairs(panel, outcomes, horizon)
            constant, slope = fit_probit(inputs, outcome).params
            rows.append({"horizon": horizon, "refit": f"{year}-01", "months": len(outcome),
                         "recession_months": int(outcome.sum()),
                         "constant": constant, "term_spread": slope})
    return pd.DataFrame(rows)


def main() -> None:
    check_by_hand()
    panel, known, recession = load()
    RESULTS.mkdir(exist_ok=True)
    options = {"index": False, "float_format": "%.6f", "lineterminator": "\n"}
    for target, models in MODELS.items():
        result = forecast(models, target, panel, known, recession)["forecasts"]
        check_no_future(models, target, result, panel, known, recession)
        result.to_csv(RESULTS / f"forecasts_{target}_baselines.csv", **options)
        print(f"{target}: {len(models)} models, {len(result)} forecasts, "
              f"{result.origin.min()} to {result.origin.max()}, "
              "unchanged when later data are deleted")

    coefficients = probit_coefficients(panel, known, recession)
    coefficients.to_csv(RESULTS / "probit_coefficients.csv", **options)
    print("\nProbit: a low or negative term spread should announce a recession (slope < 0)")
    print(coefficients[coefficients.refit.isin(["1985-01", "2005-01", "2026-01"])]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
