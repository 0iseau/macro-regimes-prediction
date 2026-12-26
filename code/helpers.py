"""Code shared by more than one stage: paths, downloads, file reading, late
publications and the "gap" that measures high or low growth and inflation.

Written with Claude Code (Anthropic), asked for a download function that
retries when the network fails, and for the gap chosen by Danny Al Fallouji.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.base import BaseEstimator, TransformerMixin

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# Inputs of the forecasting models, columns of data/processed/panel.csv
SMALL_SET = ["growth_gap", "inflation_gap", "term_spread"]
LARGE_SET = SMALL_SET + ["fed_funds_change", "sp500_change", "unemployment",
                         "unemployment_change", "production_gap", "housing_change"]

# Months whose figures came out late because of a US government shutdown:
# month t -> last month published at the end of t (instead of t-1).
# Release dates: https://www.bls.gov/bls/histreleasedates.pdf and
# https://www.bls.gov/bls/2025-lapse-revised-release-dates.htm
LATE = {
    "cpi": {"1996-01": "1995-11", "2025-10": "2025-09", "2025-11": "2025-09"},
    "unemployment": {"2025-10": "2025-08", "2025-11": "2025-09"},
}


def download(url: str, retries: int = 3, timeout: tuple = (10, 60)) -> bytes:
    """GET a URL and return its body, retrying transient failures with backoff.

    The timeout is (connect, read) in seconds: short enough that a blocked
    network fails after a few minutes at most instead of looking frozen.
    """
    for attempt in range(retries):
        try:
            # No custom User-Agent: some sites silently drop custom ones
            # from some networks (e.g. Nuvolos).
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp.content
        except requests.RequestException as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"download failed after {retries} tries: {url}") from exc
            time.sleep(2 * 2 ** attempt)


def read_monthly(path: Path) -> pd.DataFrame:
    """Read a table with one row per month."""
    table = pd.read_csv(path, index_col=0)
    table.index = pd.PeriodIndex(table.index, freq="M", name="month")
    return table


def read_vintages(name: str) -> pd.DataFrame:
    """Read a table of vintages: rows = months, columns = publication months."""
    table = read_monthly(RAW / f"vintages_{name}.csv")
    table.columns = pd.PeriodIndex(table.columns, freq="M")
    return table


def yearly_change(level: pd.Series) -> pd.Series:
    """12-month log change, in %. Months must be consecutive."""
    return 100 * np.log(level).diff(12)


def gap(level: pd.Series) -> pd.Series:
    """Yearly change (3-month average) minus its median over the last 10 years.

    Zero or more means "high", below zero means "low". Only the past is used.
    """
    change = yearly_change(level).rolling(3).mean()
    # Rounded so that computing noise never decides between high and low.
    return (change - change.rolling(120).median()).round(9)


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


class Clip(TransformerMixin, BaseEstimator):
    """Bring extreme values back to the 1% and 99% limits of the training data."""

    def fit(self, inputs, outcome=None):
        self.low_, self.high_ = np.quantile(np.asarray(inputs), [0.01, 0.99], axis=0)
        return self

    def transform(self, inputs):
        return np.clip(np.asarray(inputs), self.low_, self.high_)
