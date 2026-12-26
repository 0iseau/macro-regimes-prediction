"""Stage 2 -- one clean table, without information from the future.

Row t holds only what was known at the end of month t:

  - rates and S&P 500: month t is known;
  - payrolls, industrial production, housing starts: numbers of the vintage
    published in month t, which normally stop at month t-1;
  - prices, unemployment, credit spread: month t-1. Unemployment is the
    current version, slightly revised since its first publication.

Levels are turned into yearly changes, because a level that always rises says
nothing about the business cycle.

Input:  data/raw/monthly.csv and data/raw/vintages_*.csv (stage 1)
Output: data/processed/panel.csv, one row per month from 1968-02 to 2026-09

    python code/02_clean.py

Written with Claude Code (Anthropic), asked to apply the cleaning rules chosen
by Danny Al Fallouji and to test that no future information is used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from helpers import PROCESSED, RAW, gap, read_monthly, read_vintages, yearly_change

FIRST = pd.Period("1968-02")   # first vintage of housing starts
LAST = pd.Period("2026-09")
VINTAGES = ("payrolls", "industrial_production", "housing_starts")

# Months whose figures came out late because of a US government shutdown:
# month t -> last month published at the end of t (instead of t-1).
# Release dates: https://www.bls.gov/bls/histreleasedates.pdf and
# https://www.bls.gov/bls/2025-lapse-revised-release-dates.htm
LATE = {
    "cpi": {"1996-01": "1995-11", "2025-10": "2025-09", "2025-11": "2025-09"},
    "unemployment": {"2025-10": "2025-08", "2025-11": "2025-09"},
}


def fill_october_2025(monthly: pd.DataFrame) -> pd.DataFrame:
    """October 2025 was never surveyed: use the average of September and November.

    The filled value is used only from December 2025, once November is known.
    Prices use the geometric mean, unemployment the simple one.
    """
    monthly = monthly.copy()
    before, hole, after = (pd.Period(f"2025-{m}") for m in ("09", "10", "11"))
    if after in monthly.index:
        monthly.loc[hole, "cpi"] = np.sqrt(monthly.cpi[before] * monthly.cpi[after])
        monthly.loc[hole, "unemployment"] = (
            monthly.unemployment[before] + monthly.unemployment[after]) / 2
    return monthly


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


def main() -> None:
    monthly = read_monthly(RAW / "monthly.csv")
    vintages = {name: read_vintages(name) for name in VINTAGES}
    months = pd.period_range(FIRST, LAST, freq="M")

    panel = build_panel(monthly, vintages, months)
    check_missing(panel)
    tested = check_no_future(monthly, vintages, panel)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PROCESSED / "panel.csv", float_format="%.6f", lineterminator="\n")

    print(f"{len(panel)} months, {panel.index[0]} to {panel.index[-1]}, "
          f"{panel.shape[1]} variables")
    print(f"Empty cells: {int(panel.isna().sum().sum())}, all in credit_spread before 1973-02")
    print(f"No future information: same rows after cutting the data at {tested} dates")
    print()
    print(panel.describe().T[["mean", "std", "min", "50%", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
