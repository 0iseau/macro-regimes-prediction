"""Stage 3 -- give each month its macroeconomic regime.

Two questions define four regimes. Is yearly job growth above its median of
the last 10 years? Is yearly inflation above its own?

                     low inflation              high inflation
    high growth      Disinflationary expansion  Reflation
    low growth       Slowdown                   Stagflation

"High" means equal to or above the median. The confidence of a label is the
distance to the nearest limit, in percentage points, on the axis (growth or
inflation) that is closest to it. It describes the label and never changes it.

Three versions of the labels are kept apart:
  - final: with the frozen data, used to score forecasts;
  - first: with the first published job numbers, used to measure revisions;
  - known: the whole history as seen in January of each test year, used to
    train the models without information from the future.

Input:  data/raw/ (stage 1) and data/processed/panel.csv (stage 2, for a check)
Output: data/processed/labels.csv        final and first labels, recessions
        data/processed/labels_known.csv  one column per January, 1985 to 2026

    python code/03_regimes.py

Written with Claude Code (Anthropic), asked to code the regime rule, the
confidence levels and the three versions chosen by Danny Al Fallouji.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from helpers import (LATE, PROCESSED, RAW, fill_october_2025, gap, read_monthly,
                     read_vintages)

FIRST = pd.Period("1967-01")
LAST = pd.Period("2026-09")
REFITS = pd.PeriodIndex([f"{year}-01" for year in range(1985, 2027)], freq="M")

REGIMES = ["Disinflationary expansion", "Reflation", "Stagflation", "Slowdown"]
LOW, HIGH = 0.25, 1.0    # limits between low, medium and high confidence


def classify(growth: pd.Series, inflation: pd.Series) -> pd.Series:
    """Turn the two gaps into one of the four regimes (empty if one is missing)."""
    names = np.select(
        [(growth >= 0) & (inflation < 0),
         (growth >= 0) & (inflation >= 0),
         (growth < 0) & (inflation >= 0),
         (growth < 0) & (inflation < 0)],
        REGIMES, default="")
    return pd.Series(names, index=growth.index).replace("", np.nan)


def confidence(distance: pd.Series) -> pd.Series:
    """Low under 0.25 point, medium up to 1 point, high from 1 point."""
    return pd.cut(distance, [0, LOW, HIGH, np.inf], right=False,
                  labels=["low", "medium", "high"])


def first_published(vintages: pd.DataFrame, months: pd.PeriodIndex) -> pd.Series:
    """Growth gap of each month in the first vintage that contains it."""
    first = {}
    for month in months:
        later = vintages.loc[month, vintages.columns > month]
        vintage = later.first_valid_index()
        first[month] = gap(vintages[vintage].dropna())[month]
    return pd.Series(first)


def known_at(date: pd.Period, vintages: pd.DataFrame, cpi: pd.Series) -> pd.Series:
    """Labels of the whole history, as they could be computed at `date`."""
    last_cpi = pd.Period(LATE["cpi"].get(str(date), str(date - 1)))
    growth = gap(vintages[date].dropna())
    inflation = gap(cpi.loc[:last_cpi])
    months = growth.index.intersection(inflation.index)
    return classify(growth[months], inflation[months]).loc[FIRST:]


def check(labels: pd.DataFrame, known: pd.DataFrame) -> None:
    """Stop if a label is missing, wrong, or known too early."""
    if labels[["regime", "regime_first"]].isna().any().any():
        raise ValueError("a month has no label")

    # Two gaps computed by hand, and four well-known periods.
    by_hand = {("growth_gap", "2009-06"): -5.830, ("inflation_gap", "1974-05"): 6.254}
    for (column, month), value in by_hand.items():
        if abs(labels.loc[month, column] - value) > 0.001:
            raise ValueError(f"{column} {month}: {labels.loc[month, column]}, not {value}")
    history = {"1974-06": "Stagflation", "1999-06": "Disinflationary expansion",
               "2009-06": "Slowdown", "2022-06": "Reflation"}
    for month, regime in history.items():
        if labels.loc[month, "regime"] != regime:
            raise ValueError(f"{month} should be {regime}")
    gaps = labels[["growth_gap", "inflation_gap"]].abs()
    if (gaps.lt(labels.distance, axis=0)).any().any():
        raise ValueError("the distance is not the smaller of the two gaps")

    # Stage 2 computed the same gaps separately, with what was known at t.
    panel = read_monthly(PROCESSED / "panel.csv")
    now = classify(panel.growth_gap, panel.inflation_gap)
    for date in now.index:
        if str(date) not in LATE["cpi"] and labels.regime_first[date - 1] != now[date]:
            raise ValueError(f"{date}: first label and stage 2 disagree")
    for date in known.columns:
        last = known[date].last_valid_index()
        if last != pd.Period(LATE["cpi"].get(str(date), str(date - 1))):
            raise ValueError(f"{date}: the last known label is {last}")
        if str(date) not in LATE["cpi"] and known.loc[last, date] != now[date]:
            raise ValueError(f"{date}: known label and stage 2 disagree")


def main() -> None:
    monthly = fill_october_2025(read_monthly(RAW / "monthly.csv"))
    vintages = read_vintages("payrolls")
    months = pd.period_range(FIRST, LAST, freq="M", name="month")

    growth = gap(monthly.payrolls)[months]
    inflation = gap(monthly.cpi)[months]
    distance = pd.concat([growth.abs(), inflation.abs()], axis=1).min(axis=1)
    first = first_published(vintages, months)
    distance_first = pd.concat([first.abs(), inflation.abs()], axis=1).min(axis=1)
    labels = pd.DataFrame({
        "growth_gap": growth,
        "inflation_gap": inflation,
        "regime": classify(growth, inflation),
        "distance": distance,
        "confidence": confidence(distance),
        "regime_first": classify(first, inflation),
        "confidence_first": confidence(distance_first),
        "recession": monthly.recession[months],
    })
    known = pd.DataFrame({date: known_at(date, vintages, monthly.cpi)
                          for date in REFITS}).reindex(months)
    check(labels, known)

    labels.to_csv(PROCESSED / "labels.csv", index_label="month",
                  float_format="%.6f", lineterminator="\n")
    known.to_csv(PROCESSED / "labels_known.csv", index_label="month", lineterminator="\n")

    regime = labels.regime
    spells = regime.groupby((regime != regime.shift()).cumsum()).agg(["first", "size"])
    changed = regime != labels.regime_first
    print(f"{len(labels)} months, {months[0]} to {months[-1]}, {len(spells)} spells, "
          f"median {spells['size'].median():.0f} months\n")
    print(pd.DataFrame({
        "share %": (100 * regime.value_counts(normalize=True)).round(0),
        "spells": spells["first"].value_counts(),
        "recession months": labels.recession.groupby(regime).sum(),
    }).loc[REGIMES].astype(int).to_string())
    print("\nConfidence")
    print(pd.DataFrame({
        "share %": (100 * labels.confidence.value_counts(normalize=True)).round(1),
        "revised later %": (100 * changed.groupby(labels.confidence_first,
                                                  observed=True).mean()).round(1),
    }).loc[["low", "medium", "high"]].to_string())
    print(f"\nLabels that change after revision: {100 * changed.mean():.1f}% of months")
    print(f"Known labels: {known.shape[1]} dates, {known.columns[0]} to {known.columns[-1]}")


if __name__ == "__main__":
    main()
