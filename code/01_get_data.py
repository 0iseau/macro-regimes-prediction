"""Stage 1 -- get the data and freeze it.

Gets the 11 series of the project: 10 downloaded from their official
publishers (or a public mirror of them), and the recession dates typed below.
They are cut at a fixed date. If a publisher later corrects past values, the
fingerprints no longer match and the script says so.

Nothing is cleaned here: gaps stay empty and no series is transformed.

Output (data/raw/):
  downloads/            the files exactly as published
  monthly.csv           one row per month, one column per series
  vintages_<name>.csv   payrolls, industrial production, housing starts:
                        one column per publication month, so that column
                        2008-09 holds the numbers known in September 2008
Output (data/):
  checksums.csv         fingerprint of each frozen table, to detect changes
  open_data.csv         the series that may be shared freely (US government
                        and NBER), so that they can be read on GitHub

    python code/01_get_data.py

Written with Claude Code (Anthropic), asked to download, check and freeze the
series chosen by Danny Al Fallouji.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys

import pandas as pd

from helpers import DATA, RAW, download

FIRST_MONTH = "1950-01"
LAST_MONTH = "2026-09"      # last month of data used
LAST_VINTAGE = "2026-11"    # last publication month used
LAST_ROW = "2026-10"        # last month inside that vintage
OPEN = ["cpi", "rate_10y", "rate_3m", "fed_funds", "credit_spread", "recession"]

PHILLY = ("https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
          "real-time-data/data-files/xlsx/{}.xlsx")
DBNOMICS = "https://api.db.nomics.world/v22/series/{}?observations=1"
BLS = "https://api.bls.gov/publicAPI/v1/timeseries/data/CUUR0000SA0"
CREDIT = "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv"
SHILLER = "https://shillerdata.com"

# Series -> file name. Unemployment has quarterly vintages, the others monthly.
PHILLY_FILES = {
    "payrolls": "employMvMd",
    "industrial_production": "iptMvMd",
    "housing_starts": "hstartsMvMd",
    "unemployment": "rucQvMd",
}

# Federal Reserve H.15 release, monthly averages, in %
RATES = {
    "rate_10y": "FED/H15/RIFLGFCY10_N.M",
    "rate_3m": "FED/H15/RIFSGFSM03_N.M",   # Treasury bill, discount basis
    "fed_funds": "FED/H15/RIFSPFF_N.M",
}

# NBER business cycle dates (peak, trough), typed by hand from
# https://www.nber.org/research/business-cycle-dating
NBER = [
    ("1953-07", "1954-05"), ("1957-08", "1958-04"), ("1960-04", "1961-02"),
    ("1969-12", "1970-11"), ("1973-11", "1975-03"), ("1980-01", "1980-07"),
    ("1981-07", "1982-11"), ("1990-07", "1991-03"), ("2001-03", "2001-11"),
    ("2007-12", "2009-06"), ("2020-02", "2020-04"),
]

DOWNLOADS = RAW / "downloads"


def fetch(url, filename: str, parse):
    """Download a file, read it with `parse` and keep it exactly as published.

    `url` is an address, or a function that finds it. If the site does not
    answer, or sends something unreadable, use the copy of an earlier run.
    """
    print(f"  {filename} ...", end=" ", flush=True)
    path = DOWNLOADS / filename
    try:
        content = download(url() if callable(url) else url)
        result = parse(content)
    except Exception as error:
        if not path.exists():
            raise
        print(f"problem ({error}), using the saved copy", flush=True)
        return parse(path.read_bytes())
    path.write_bytes(content)      # only once we know it can be read
    print("ok", flush=True)
    return result


def parse_vintages(content: bytes) -> pd.DataFrame:
    """Philadelphia Fed file: rows = months, columns = publication dates."""
    table = pd.read_excel(io.BytesIO(content), engine="calamine")
    table.index = pd.PeriodIndex(table.pop("DATE").str.replace(":", "-"), freq="M")
    # Column names end with the vintage, e.g. EMPLOY08M9 or RUC65Q4.
    vintages = []
    for column in table.columns:
        year, kind, number = re.search(r"(\d\d)([MQ])(\d+)$", column).groups()
        year = int(year) + (1900 if int(year) >= 50 else 2000)
        # A quarterly vintage is dated by the middle month of its quarter.
        month = int(number) if kind == "M" else 3 * int(number) - 1
        vintages.append(pd.Period(year=year, month=month, freq="M"))
    table.columns = pd.PeriodIndex(vintages, freq="M")
    table = table.loc[:, table.columns <= LAST_VINTAGE]
    if table.columns[-1] != pd.Period(LAST_VINTAGE):
        raise ValueError(f"vintage {LAST_VINTAGE} not found")
    return table.apply(pd.to_numeric, errors="coerce")


def parse_dbnomics(content: bytes) -> pd.Series:
    """DBnomics, a public mirror of official statistics."""
    doc = json.loads(content)["series"]["docs"][0]
    index = pd.PeriodIndex([p[:7] for p in doc["period"]], freq="M")
    return pd.to_numeric(pd.Series(doc["value"], index=index), errors="coerce")


def parse_bls(content: bytes) -> pd.Series:
    answer = json.loads(content)
    if answer["status"] != "REQUEST_SUCCEEDED":
        raise ValueError(f"BLS: {answer['message']}")
    rows = [r for r in answer["Results"]["series"][0]["data"] if r["period"] != "M13"]
    index = pd.PeriodIndex([f"{r['year']}-{r['period'][1:]}" for r in rows], freq="M")
    return pd.to_numeric(pd.Series([r["value"] for r in rows], index=index),
                         errors="coerce").sort_index()


def get_cpi() -> pd.Series:
    """Unadjusted CPI: DBnomics for the history, the BLS for recent years."""
    history = fetch(DBNOMICS.format("BLS/cu/CUUR0000SA0"), "cpi_history.json",
                    parse_dbnomics).dropna()
    recent = fetch(BLS, "cpi_recent.json", parse_bls)
    # Both sources must agree in the months they share.
    gap = (history - recent).dropna().abs()
    if gap.empty or gap.max() > 0.001:
        raise ValueError("CPI: the two sources do not overlap or disagree")
    return recent.combine_first(history)


def find_shiller() -> str:
    """The address of Shiller's file changes: read it on his page."""
    page = download(SHILLER).decode("utf-8", errors="replace")
    link = re.search(r"//[^\"'\s]+/ie_data\.xls", page)
    if link is None:
        raise ValueError("link to ie_data.xls not found")
    return "https:" + link.group()


def parse_shiller(content: bytes) -> pd.Series:
    """Shiller's S&P 500: average of daily closing prices in each month."""
    sheet = pd.read_excel(io.BytesIO(content), sheet_name="Data", header=None,
                          engine="calamine")
    data = sheet.iloc[8:, [0, 1]].apply(pd.to_numeric, errors="coerce").dropna()
    # Dates are numbers: 2023.1 means October 2023, 2023.01 means January.
    stamps = [f"{date:.2f}".replace(".", "-") for date in data[0]]
    return pd.Series(data[1].to_numpy(), index=pd.PeriodIndex(stamps, freq="M"))


def parse_credit_spread(content: bytes) -> pd.Series:
    """Gilchrist-Zakrajsek corporate bond spread, starts in 1973."""
    data = pd.read_csv(io.BytesIO(content))
    return pd.Series(data["gz_spread"].to_numpy(),
                     index=pd.PeriodIndex(pd.to_datetime(data["date"]), freq="M"))


def get_nber(months: pd.PeriodIndex) -> pd.Series:
    """1 from the month after the peak to the trough, 0 otherwise."""
    recession = pd.Series(0, index=months)
    for peak, trough in NBER:
        recession[(months > peak) & (months <= trough)] = 1
    return recession


def check_monthly(monthly: pd.DataFrame) -> None:
    """Stop if a series has a gap that is not already known."""
    known_gap = {pd.Period("2025-10")}   # US government shutdown, never collected
    for name, series in monthly.items():
        inside = series.loc[series.first_valid_index():]
        gaps = set(inside.index[inside.isna()])
        allowed = known_gap if name in ("cpi", "unemployment") else set()
        if gaps - allowed:
            raise ValueError(f"{name}: unexpected gaps {sorted(map(str, gaps - allowed))}")


def check_payrolls(payrolls: pd.DataFrame) -> None:
    """Known fact: the September 2008 release showed 358,000 jobs lost
    between March and August 2008."""
    seen = payrolls[pd.Period("2008-09")]
    if round(seen["2008-08"] - seen["2008-03"]) != -358:
        raise ValueError("payrolls: the September 2008 vintage is not as expected")


def fingerprint(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def save(tables: dict[str, pd.DataFrame]) -> bool:
    """Save the tables and compare them with the fingerprints of the paper.

    If a publisher changed past values, tables saved by an earlier run that
    still match the paper are kept. Returns True if all tables match.
    """
    contents = {name: table.to_csv(index_label="month", float_format="%.4f",
                                   lineterminator="\n").encode()
                for name, table in tables.items()}
    checksums = DATA / "checksums.csv"
    if not checksums.exists():
        pd.Series({name: fingerprint(c) for name, c in contents.items()}, name="sha256"
                  ).to_csv(checksums, index_label="table", lineterminator="\n")
    expected = pd.read_csv(checksums, index_col="table")["sha256"]

    print()
    same = True
    for name, content in contents.items():
        path = RAW / f"{name}.csv"
        if fingerprint(content) == expected[name]:
            path.write_bytes(content)
        elif path.exists() and fingerprint(path.read_bytes()) == expected[name]:
            print(f"{name}: past values changed, the saved table of the paper is kept")
        else:
            path.write_bytes(content)
            same = False
            print(f"WARNING {name}: past values changed, results may differ from the paper")
    if same:
        print("Same data as in the paper: all fingerprints match.")
    return same


def save_open_data() -> None:
    """Copy the series free of rights from the saved table to the repository."""
    monthly = pd.read_csv(RAW / "monthly.csv", index_col="month", dtype=str)
    monthly[OPEN].to_csv(DATA / "open_data.csv", lineterminator="\n")


def main() -> int:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    print(f"Downloading to {DOWNLOADS}")

    vintages = {name: fetch(PHILLY.format(file), f"{file}.xlsx", parse_vintages)
                for name, file in PHILLY_FILES.items()}
    check_payrolls(vintages["payrolls"])

    months = pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M")
    columns = {name: table[pd.Period(LAST_VINTAGE)] for name, table in vintages.items()}
    columns["cpi"] = get_cpi()
    columns |= {name: fetch(DBNOMICS.format(code), f"{name}.json", parse_dbnomics)
                for name, code in RATES.items()}
    columns["sp500"] = fetch(find_shiller, "ie_data.xls", parse_shiller)
    columns["credit_spread"] = fetch(CREDIT, "ebp_csv.csv", parse_credit_spread)
    columns["recession"] = get_nber(months)
    monthly = pd.DataFrame({name: s.reindex(months) for name, s in columns.items()})
    check_monthly(monthly)

    tables = {"monthly": monthly}
    for name in ("payrolls", "industrial_production", "housing_starts"):
        tables[f"vintages_{name}"] = vintages[name].loc[FIRST_MONTH:LAST_ROW]

    print()
    print(pd.DataFrame({
        "first": monthly.apply(pd.Series.first_valid_index),
        "last": monthly.apply(pd.Series.last_valid_index),
        "months": monthly.count(),
        "empty": [int(s.loc[s.first_valid_index():].isna().sum()) for _, s in monthly.items()],
    }).to_string())
    for name, table in tables.items():
        if name != "monthly":
            print(f"{name}: {table.shape[1]} vintages, {table.columns[0]} to {table.columns[-1]}")
    same = save(tables)
    save_open_data()
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
