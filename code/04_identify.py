"""Stage 4 -- could we have recognised the economic state at the time?

Test 1. Three methods say, at the end of each month since 1985, whether the
economy is in recession. They are compared with the NBER dates:
  - Markov-switching model (Hamilton, 1989) on monthly job growth: the economy
    alternates between two hidden states, each with its own mean. A variant also
    lets the variance change. It ends up separating calm and unstable periods:
    in 2020 its two means are nearly equal. The main model was chosen after
    seeing this, but before any comparison with the NBER;
  - Sahm rule: alert when the 3-month average of unemployment is at least 0.5
    point above its lowest value of the previous 12 months;
  - logit on job growth over 3 and 12 months, trained on past recessions.
The date of the NBER announcements is given as a reference.

No future information: job numbers come from the vintage of each month, and
the logit learns only from months at least 21 months old, the longest delay
of an NBER announcement. Unemployment is the current version:
this makes the Sahm rule look slightly faster than it was. Models are re-estimated every January until 2020, then frozen:
April 2020 (20 million jobs lost) would otherwise distort them.

Test 2. A Gaussian mixture looks for groups of months without seeing our
regimes. BIC chooses the number of groups. BIC tends to find groups that do not
exist when months resemble their neighbours, so the same search is run on
simulated data that has no groups at all. The simulated data have the same
variance and month-to-month persistence, but normal shocks: a difference with
the real data may come from groups or from extreme months such as April 2020.

Input:  data/raw/, data/processed/panel.csv and labels.csv (stages 1 to 3)
Output: results/identify_*.csv

    python code/04_identify.py

Written with Claude Code (Anthropic), asked to code the two tests and the
rules chosen by Danny Al Fallouji.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from helpers import (LATE, PROCESSED, RAW, RESULTS, fill_october_2025, read_monthly,
                     read_vintages)

START, END = pd.Period("1985-01"), pd.Period("2026-09")
LAST_SCORED = pd.Period("2025-02")   # later months: a recession may still be announced
LAST_REFIT = 2020
NBER_DELAY = 21       # months
LATE_ALERT = 6        # a first alert up to 6 months after a recession is "late"
AFTERMATH = 24        # months after a recession where alerts are its aftermath
THRESHOLD = 0.5       # alert when the recession probability reaches 50%
SAHM_THRESHOLD = 0.5  # percentage points
SEED = 0
MARKOV_SEEDS = (0, 1, 2)   # keep the best of three searches

# (first month of recession, last month, announcement of start, of end)
# https://www.nber.org/research/business-cycle-dating/business-cycle-dating-committee-announcements
RECESSIONS = [
    ("1990-08", "1991-03", "1991-04", "1992-12"),
    ("2001-04", "2001-11", "2001-11", "2003-07"),
    ("2008-01", "2009-06", "2008-12", "2010-09"),
    ("2020-03", "2020-04", "2020-06", "2021-07"),
]


# --- Test 1: recognising recessions -----------------------------------------

def job_growth(vintages: pd.DataFrame, date: pd.Period) -> pd.Series:
    """Monthly job growth in %, as published at `date`."""
    return 100 * np.log(vintages[date].dropna()).diff().dropna()


def refit_date(date: pd.Period) -> pd.Period:
    """January of the same year, and never after January 2020."""
    return pd.Period(f"{min(date.year, LAST_REFIT)}-01")


def hamilton_filter(growth: np.ndarray, means: np.ndarray, variances: np.ndarray,
                    stay: np.ndarray) -> np.ndarray:
    """Probability of each state at each month, using the past only.

    Same formula as statsmodels, but in logarithms: with the statsmodels
    version, April 2020 is so unlikely that the computation fails.
    `stay[k]` is the probability of remaining in state k.
    """
    move = np.array([[stay[0], 1 - stay[0]], [1 - stay[1], stay[1]]])   # from, to
    prior = np.array([1 - stay[1], 1 - stay[0]]) / (2 - stay.sum())     # long-run shares
    result = np.empty((len(growth), 2))
    for t, value in enumerate(growth):
        log_density = -0.5 * (np.log(2 * np.pi * variances) + (value - means) ** 2 / variances)
        log_joint = np.log(prior) + log_density
        joint = np.exp(log_joint - log_joint.max())
        result[t] = joint / joint.sum()
        prior = result[t] @ move
    return result


def fit_markov(growth: pd.Series, switching_variance: bool) -> dict:
    """Maximum likelihood estimate; the low-growth state comes first."""
    model = MarkovRegression(growth.to_numpy(), k_regimes=2,
                             switching_variance=switching_variance)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = []
        for seed in MARKOV_SEEDS:
            np.random.seed(seed)     # random starting points of the search
            results.append(model.fit(search_reps=20))
    result = max(results, key=lambda fit: fit.llf)
    if not result.mle_retvals["converged"]:
        raise RuntimeError("the Markov model did not converge")
    value = dict(zip(model.param_names, result.params))
    means = np.array([value["const[0]"], value["const[1]"]])
    variances = np.array([value.get(f"sigma2[{k}]", value.get("sigma2")) for k in (0, 1)])
    stay = np.array([value["p[0->0]"], 1 - value["p[1->0]"]])
    order = np.argsort(means)
    return {"means": means[order], "variances": variances[order], "stay": stay[order]}


def markov_probability(vintages: pd.DataFrame, dates: pd.PeriodIndex,
                       switching_variance: bool) -> tuple[pd.Series, pd.DataFrame]:
    """Probability of the low-growth state in the latest month known, and the
    estimates of each January."""
    fitted, probability = {}, {}
    for date in dates:
        refit = refit_date(date)
        if refit not in fitted:
            fitted[refit] = fit_markov(job_growth(vintages, refit), switching_variance)
        states = hamilton_filter(job_growth(vintages, date).to_numpy(), **fitted[refit])
        probability[date] = states[-1, 0]
    estimates = pd.DataFrame({
        refit: {f"{name}_{state}": value[k] for name, value in f.items()
                for k, state in enumerate(("low", "high"))}
        for refit, f in fitted.items()}).T
    return pd.Series(probability), estimates


def logit_inputs(vintages: pd.DataFrame, dates: pd.PeriodIndex) -> pd.DataFrame:
    """Average monthly job growth over the last 3 and 12 months known."""
    rows = {}
    for date in dates:
        growth = job_growth(vintages, date)
        rows[date] = {"last_3": growth.iloc[-3:].mean(), "last_12": growth.iloc[-12:].mean()}
    return pd.DataFrame.from_dict(rows, orient="index")


def logit_probability(vintages: pd.DataFrame, recession: pd.Series,
                      dates: pd.PeriodIndex) -> pd.Series:
    """Probability of recession from a logit trained on announced recessions."""
    inputs = logit_inputs(vintages, vintages.columns[vintages.columns <= dates[-1]])
    fitted, probability = {}, {}
    for date in dates:
        refit = refit_date(date)
        if refit not in fitted:
            known = inputs.index[inputs.index <= refit - NBER_DELAY]
            model = make_pipeline(StandardScaler(), LogisticRegression())
            fitted[refit] = model.fit(inputs.loc[known], recession[known])
        probability[date] = fitted[refit].predict_proba(inputs.loc[[date]])[0, 1]
    return pd.Series(probability)


def sahm_indicator(unemployment: pd.Series, dates: pd.PeriodIndex) -> pd.Series:
    """Rise of unemployment above its lowest value of the previous 12 months."""
    average = unemployment.rolling(3).mean()
    rise = (average - average.shift(1).rolling(12).min()).round(2)
    late = LATE["unemployment"]
    return pd.Series({date: rise[pd.Period(late.get(str(date), str(date - 1)))]
                      for date in dates})


def alert_runs(alert: pd.Series) -> list[tuple[pd.Period, pd.Period]]:
    """First and last month of each unbroken run of alerts."""
    months = alert.index[alert]
    starts = [m for m in months if m - 1 not in months]
    ends = [m for m in months if m + 1 not in months]
    return list(zip(starts, ends))


def turning_points(alerts: pd.DataFrame) -> pd.DataFrame:
    """Months of delay at each start and end of recession.

    start_delay: from the first month of recession to the first alert (0 if the
      alert was already on). The alert may come up to 6 months after the end.
    end_delay: from the first month after the recession to the first month
      without alert.
    end_delay_final: the same, once the alerts of the two following years are
      over too, because an alert can stop and start again.
    """
    rows = []
    for first, last, said_start, said_end in RECESSIONS:
        first, last = pd.Period(first), pd.Period(last)
        said_end = (pd.Period(said_end) - (last + 1)).n
        rows.append({"recession": str(first), "method": "nber_announcement",
                     "start_delay": (pd.Period(said_start) - first).n,
                     "end_delay": said_end, "end_delay_final": said_end})
        for method, alert in alerts.items():
            row = {"recession": str(first), "method": method}
            near = [(max(a, first), b) for a, b in alert_runs(alert)
                    if b >= first and a <= last + AFTERMATH]
            if near and near[0][0] <= last + LATE_ALERT:
                start = near[0][0]
                quiet = alert.loc[max(start, last + 1):]
                row |= {"start_delay": (start - first).n,
                        "end_delay": (quiet.index[~quiet][0] - (last + 1)).n,
                        "end_delay_final": max(0, (near[-1][1] - last).n)}
            rows.append(row)
    return pd.DataFrame(rows)


def false_alarms(alert: pd.Series) -> dict[str, int]:
    """Runs of alerts without any month of recession, sorted by cause: late
    detection of a recession, aftermath of a recession, or nothing nearby."""
    spells = [(pd.Period(first), pd.Period(last)) for first, last, *_ in RECESSIONS]
    runs = alert_runs(alert)
    count = {"runs_late": 0, "runs_aftermath": 0, "runs_isolated": 0}
    for start, end in runs:
        if any(start <= last and end >= first for first, last in spells):
            continue
        before = [(first, last) for first, last in spells if last < start]
        if not before or start > before[-1][1] + AFTERMATH:
            count["runs_isolated"] += 1
            continue
        first, last = before[-1]
        already_seen = any(b >= first and a < start for a, b in runs)
        late = start <= last + LATE_ALERT and not already_seen
        count["runs_late" if late else "runs_aftermath"] += 1
    return count


def monthly_scores(alerts: pd.DataFrame, recession: pd.Series) -> pd.DataFrame:
    """Compare alerts and NBER months."""
    truth = recession.loc[START:LAST_SCORED].astype(bool)
    rows = {}
    for method, alert in alerts.loc[START:LAST_SCORED].items():
        hit = int((alert & truth).sum())
        wrong, missed = int((alert & ~truth).sum()), int((~alert & truth).sum())
        rows[method] = {
            "recession_found": hit, "recession_missed": missed, "wrong_alert_months": wrong,
            "quiet_months": int((~alert & ~truth).sum()),
            "precision": hit / (hit + wrong) if hit + wrong else np.nan,
            "recall": hit / (hit + missed),
            "f1": 2 * hit / (2 * hit + wrong + missed),
            **false_alarms(alert),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# --- Test 2: do the data form four groups by themselves? --------------------

def mixtures(data: np.ndarray, starts: int) -> dict[int, GaussianMixture]:
    """Gaussian mixtures with 1 to 6 groups."""
    return {k: GaussianMixture(k, n_init=starts, random_state=SEED).fit(data)
            for k in range(1, 7)}


def simulate_without_groups(data: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One single Gaussian cloud, as persistent from month to month as the data
    (first-order vector autoregression with normal shocks)."""
    past, present = data[:-1], data[1:]
    link = np.linalg.lstsq(past, present, rcond=None)[0]
    shocks = rng.multivariate_normal(np.zeros(data.shape[1]),
                                     np.cov((present - past @ link).T), len(data) + 120)
    path = np.zeros_like(shocks)
    for t in range(1, len(path)):
        path[t] = path[t - 1] @ link + shocks[t]
    return path[120:]               # drop the start, which depends on zero


def bic_scores(models: dict[int, GaussianMixture], data: np.ndarray) -> pd.Series:
    return pd.Series({k: model.bic(data) for k, model in models.items()})


def stability(data: np.ndarray, early: int, full: GaussianMixture, starts: int) -> float:
    """Do 4 groups found on the first months only agree with the full sample?"""
    old = GaussianMixture(4, n_init=starts, random_state=SEED).fit(data[:early])
    return adjusted_rand_score(old.predict(data), full.predict(data))


def cluster(labels: pd.DataFrame, panel: pd.DataFrame, simulations: int = 40) -> dict:
    """BIC, comparison with our regimes, stability and simulation."""
    gaps = labels[["growth_gap", "inflation_gap"]]
    inputs = panel.drop(columns="credit_spread")     # includes both gaps
    factors = pd.DataFrame(PCA(3).fit_transform(StandardScaler().fit_transform(inputs)),
                           index=inputs.index)
    bic, summary, tables = [], [], {}
    for name, frame in {"two_gaps": gaps, "three_factors": factors}.items():
        data = StandardScaler().fit_transform(frame)
        early = int((frame.index <= pd.Period("1995-12")).sum())
        models = mixtures(data, starts=200)
        scores = bic_scores(models, data)
        bic.append(pd.DataFrame({"data": name, "groups": scores.index, "bic": scores.values}))

        # Panel row t describes month t-1, the latest one published.
        shift = 0 if name == "two_gaps" else 1
        regime = labels.regime.reindex(frame.index - shift).to_numpy()
        groups = pd.Series(models[4].predict(data))
        groups = groups.map({g: i + 1 for i, g in enumerate(groups.value_counts().index)})
        tables[name] = pd.crosstab(regime, groups.to_numpy())    # group 1 = largest

        rng = np.random.default_rng(SEED)
        fakes = []
        for _ in range(simulations):
            fake = simulate_without_groups(data, rng)
            fake_models = mixtures(fake, starts=5)
            fake_bic = bic_scores(fake_models, fake)
            fakes.append({"groups": fake_bic.idxmin(), "gain": fake_bic[1] - fake_bic.min(),
                          "stability": stability(fake, early, fake_models[4], 5)})
        fakes = pd.DataFrame(fakes)
        summary.append({
            "data": name, "months": len(data), "groups_chosen_max_6": scores.idxmin(),
            "simulations": simulations,
            "simulations_with_false_groups": int((fakes.groups > 1).sum()),
            "bic_gain": scores[1] - scores.min(),
            "bic_gain_simulated_median": fakes.gain.median(),
            "bic_gain_simulated_max": fakes.gain.max(),
            "agreement_with_regimes": adjusted_rand_score(regime, groups),
            "stability_1995_vs_full": stability(data, early, models[4], 200),
            "stability_simulated_median": fakes.stability.median(),
            "stability_simulated_max": fakes.stability.max(),
        })
    return {"bic": pd.concat(bic), "summary": pd.DataFrame(summary), "tables": tables}


def main() -> None:
    monthly = fill_october_2025(read_monthly(RAW / "monthly.csv"))
    vintages = read_vintages("payrolls")
    dates = pd.period_range(START, END, freq="M", name="month")

    markov, estimates = markov_probability(vintages, dates, switching_variance=False)
    variant, estimates_variant = markov_probability(vintages, dates, switching_variance=True)
    signals = pd.DataFrame({
        "markov": markov,
        "markov_variance": variant,
        "sahm": sahm_indicator(monthly.unemployment, dates),
        "logit": logit_probability(vintages, monthly.recession, dates),
    })
    signals.index.name = "month"
    if signals.isna().any().any():
        raise ValueError("a signal is missing")
    limits = pd.Series(THRESHOLD, index=signals.columns)
    limits["sahm"] = SAHM_THRESHOLD
    alerts = signals >= limits
    delays = turning_points(alerts)
    scores = monthly_scores(alerts, monthly.recession)

    labels = read_monthly(PROCESSED / "labels.csv")
    groups = cluster(labels, read_monthly(PROCESSED / "panel.csv"))

    RESULTS.mkdir(exist_ok=True)
    signals["recession"] = monthly.recession[dates]
    options = {"float_format": "%.6f", "lineterminator": "\n"}
    signals.to_csv(RESULTS / "identify_signals.csv", **options)
    pd.concat({"markov": estimates, "markov_variance": estimates_variant},
              names=["model", "refit"]).to_csv(RESULTS / "identify_markov.csv", **options)
    delays.to_csv(RESULTS / "identify_delays.csv", index=False, **options)
    scores.to_csv(RESULTS / "identify_scores.csv", index_label="method", **options)
    groups["bic"].to_csv(RESULTS / "identify_bic.csv", index=False, **options)
    groups["summary"].to_csv(RESULTS / "identify_groups.csv", index=False, **options)
    for name, table in groups["tables"].items():
        table.to_csv(RESULTS / f"identify_table_{name}.csv", index_label="regime", **options)

    print("Markov estimates of the last refit (monthly growth in %)")
    print(pd.DataFrame({"markov": estimates.iloc[-1],
                        "markov_variance": estimates_variant.iloc[-1]}).round(3).to_string())
    print("\nMonths of delay at each recession")
    print(delays.pivot(index="method", columns="recession",
                       values=["start_delay", "end_delay", "end_delay_final"]
                       ).T.to_string())
    print(f"\nMonths {START} to {LAST_SCORED}")
    print(scores.round(2).T.to_string())
    print("\nGroups found without our regimes")
    print(groups["bic"].pivot(index="groups", columns="data", values="bic").round(0).to_string())
    print(groups["summary"].round(2).T.to_string())
    for name, table in groups["tables"].items():
        print(f"\nOur regimes and 4 groups on {name}")
        print(table.to_string())


if __name__ == "__main__":
    main()
