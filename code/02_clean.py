"""Stage 2 -- build one clean table.

Each row holds only what was known at the end of the month. Rates and stock
prices are known at once, the other series one month later. Unemployment is the
current version, slightly revised.

Input:  data/raw/ (stage 1)
Output: data/processed/panel.csv    one row per month, 1968-02 to 2026-09
        results/cleaning.csv        effect of each cleaning decision

    python code/02_clean.py

Written with the help of Claude Code, which was also asked to apply the cleaning rules
chosen and check for look-ahead bias.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from helpers import (LATE, PROCESSED, RAW, RESULTS, fill_october_2025, gap, read_monthly,
                     read_vintages, yearly_change)

FIRST = pd.Period("1968-02")   # first vintage of housing starts
LAST = pd.Period("2026-09")
VINTAGES = ("payrolls", "industrial_production", "housing_starts")


def known_with_lag(series: pd.Series, months: pd.PeriodIndex, name: str = "") -> pd.Series:
    """Value of the previous month, or an older one if it came out late."""
    source = {t: t - 1 for t in months}
    for t, last in LATE.get(name, {}).items():
        source[pd.Period(t)] = pd.Period(last)
    return pd.Series({t: series.get(source[t], np.nan) for t in months})


def latest_in_vintage(vintages: pd.DataFrame, months: pd.PeriodIndex, transform) -> pd.Series:
    """Transform each vintage on its own and keep its most recent month."""
    return pd.Series({t: transform(vintages[t].loc[:t].dropna()).iloc[-1] for t in months})


def term_spread(monthly: pd.DataFrame) -> pd.Series:
    """10-year rate minus 3-month rate, both as yields.

    Treasury bills are quoted on a discount basis: the usual formula turns
    the quote into a yield that can be compared with the 10-year rate.
    """
    discount = monthly.rate_3m / 100
    return monthly.rate_10y - 100 * 365 * discount / (360 - 91 * discount)


def build_panel(monthly: pd.DataFrame, vintages: dict[str, pd.DataFrame],
                months: pd.PeriodIndex) -> pd.DataFrame:
    monthly = fill_october_2025(monthly)
    unemployment = monthly.unemployment
    panel = pd.DataFrame({
        # Small set
        "growth_gap": latest_in_vintage(vintages["payrolls"], months, gap),
        "inflation_gap": known_with_lag(gap(monthly.cpi), months, "cpi"),
        "term_spread": term_spread(monthly).reindex(months),
        # Added in the large set
        "fed_funds_change": monthly.fed_funds.diff(12).reindex(months),
        "sp500_change": yearly_change(monthly.sp500).reindex(months),
        "unemployment": known_with_lag(unemployment, months, "unemployment"),
        "unemployment_change": known_with_lag(unemployment.diff(12), months, "unemployment"),
        "production_gap": latest_in_vintage(vintages["industrial_production"], months, gap),
        "housing_change": latest_in_vintage(vintages["housing_starts"], months, yearly_change),
        # Separate test only: starts in 1973
        "credit_spread": known_with_lag(monthly.credit_spread, months),
    })
    panel.index.name = "month"
    return panel


def check_missing(panel: pd.DataFrame) -> None:
    """Only the credit spread may be empty, and only before February 1973."""
    empty = panel.isna()
    late = empty.pop("credit_spread")
    if empty.any().any() or late["1973-02":].any():
        raise ValueError(f"missing values: {panel.isna().sum().to_dict()}")


def check_no_future(monthly: pd.DataFrame, vintages: dict[str, pd.DataFrame],
                    panel: pd.DataFrame) -> int:
    """Delete everything after a date, rebuild, and compare the earlier rows.

    "After" follows the publication dates above, late releases included.
    """
    dates = pd.PeriodIndex(["1975-06", "1990-08", "1996-01", "2008-09", "2020-03",
                            "2025-10", "2025-11", "2025-12"], freq="M")
    for date in dates:
        cut = monthly.loc[:date].copy()
        cut.loc[date, ["cpi", "unemployment", "credit_spread", *VINTAGES]] = np.nan
        for name, late in LATE.items():
            if str(date) in late:
                cut.loc[pd.Period(late[str(date)]) + 1:, name] = np.nan
        old = {name: v.loc[:, v.columns <= date] for name, v in vintages.items()}
        rebuilt = build_panel(cut, old, panel.loc[:date].index)
        pd.testing.assert_frame_equal(rebuilt, panel.loc[:date])
    return len(dates)


def effects(monthly: pd.DataFrame, vintages: dict[str, pd.DataFrame],
            panel: pd.DataFrame) -> pd.Series:
    """What would change without each cleaning decision."""
    months = panel.index
    result = {"raw_months": len(monthly), "raw_series": monthly.shape[1],
              "raw_empty_cells": int(monthly.isna().sum().sum()), "clean_months": len(panel)}

    # Bill rate left as quoted
    as_quoted = (monthly.rate_10y - monthly.rate_3m).reindex(months)
    result["spread_wrong_sign_months"] = int(((as_quoted > 0) != (panel.term_spread > 0)).sum())
    result["spread_largest_error"] = (as_quoted - panel.term_spread).abs().max()

    # Numbers of today instead of those of the time, with the same delay
    for name, column in (("payrolls", "growth_gap"), ("industrial_production", "production_gap")):
        today = known_with_lag(gap(vintages[name].iloc[:, -1].dropna()), months)
        result[f"{name}_other_side_months"] = int(((today >= 0) != (panel[column] >= 0)).sum())
        result[f"{name}_mean_revision"] = (today - panel[column]).abs().mean()

    # October 2025 dropped: "12 rows before" then means 13 months before
    right = yearly_change(fill_october_2025(monthly).cpi)
    dropped = yearly_change(monthly.cpi.dropna())
    result["october_2025_largest_error"] = (dropped - right).loc["2025-11":].abs().max()

    # Late publications ignored
    result["late_months"] = len({month for late in LATE.values() for month in late})
    # Credit spread required in every row
    result["months_lost_with_credit_spread"] = int(panel.credit_spread.isna().sum())
    return pd.Series(result, name="value").rename_axis("effect")


def main() -> None:
    monthly = read_monthly(RAW / "monthly.csv")
    vintages = {name: read_vintages(name) for name in VINTAGES}
    months = pd.period_range(FIRST, LAST, freq="M")

    panel = build_panel(monthly, vintages, months)
    check_missing(panel)
    tested = check_no_future(monthly, vintages, panel)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PROCESSED / "panel.csv", float_format="%.6f", lineterminator="\n")
    changes = effects(monthly, vintages, panel)
    RESULTS.mkdir(exist_ok=True)
    changes.to_csv(RESULTS / "cleaning.csv", float_format="%.4f", lineterminator="\n")

    print(f"{len(panel)} months, {panel.index[0]} to {panel.index[-1]}, "
          f"{panel.shape[1]} variables")
    print(f"Empty cells: {int(panel.isna().sum().sum())}, all in credit_spread before 1973-02")
    print(f"No future information: same rows after cutting the data at {tested} dates")
    print()
    print(changes.round(2).to_string())
    print()
    print(panel.describe().T[["mean", "std", "min", "50%", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
