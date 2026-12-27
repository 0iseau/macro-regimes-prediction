# ADA 2026 : US macro regimes: econometrics vs machine learning

Can machine learning identify and predict US macroeconomic regimes better than
classical econometric models?

Starting scenarios:

- Soft reflation
- Stagflation
- Mild recession

## Steps

1. **Get the data**: official sources, fixed date
2. **Clean**: one monthly table, no future information
3. **Define regimes**: growth and inflation
4. **Identify**: Markov-switching, Sahm rule, clustering
5. **Baselines**: naive forecasts, yield-curve probit
6. **ML models**: regularised logit, PCA, neural network
7. **Evaluate**: past to future, probability scores
8. **Check robustness**: other definitions, without Covid
9. **Report**: paper and video


## Install

```bash
pip install -r requirements.txt
```


## Run, in order

| Step | Command | Time | Produces |
|---|---|---|---|
| 1. Get the data | `python code/01_get_data.py` | ~20 s | `data/raw/` |
| 2. Clean | `python code/02_clean.py` | ~10 s | `data/processed/panel.csv` |
| 3. Define regimes | `python code/03_regimes.py` | ~10 s | `data/processed/labels.csv`, `labels_known.csv` |
| 4. Identify | `python code/04_identify.py` | ~3 min | `results/identify_*.csv` |
| 5. Baselines | `python code/05_baselines.py` | ~15 s | `results/forecasts_*_baselines.csv` |
| 6. ML models | `python code/06_models.py` | ~3 min on 8 cores | `results/forecasts_*_ml.csv`, `settings_*.csv`, `networks_*.csv` |
| 7. Evaluate | `python code/07_evaluate.py` | ~30 s on 8 cores | `results/evaluate_*.csv` |
| 8. Check robustness | `python code/08_robustness.py` | ~3 min on 8 cores | `results/robustness_*.csv` |
| 9. Figures | `python code/09_figures.py` | ~5 s | `figures/*.pdf`, `figures/*.png` |

The saved results were made with Python 3.12.10, numpy 2.5.5, scipy 1.18.1,
pandas 3.1.2, scikit-learn 1.10.0, statsmodels 0.15.0. With other versions, the neural
network can differ in some years; the other models do not.

## Data: sources and licences

Data end in September 2026. Payrolls, industrial production, housing starts and
unemployment are used as published in November 2026. Step 1 downloads
everything and compares it with `data/checksums.csv`. Later steps need step 1
first.

Series free of rights are in `data/open_data.csv`. The others are not in this
repository:

- **Philadelphia Fed**: its terms allow use for "informational, educational, and
  research purposes only" and do not expressly allow redistribution.
- **Robert Shiller's S&P 500**: we found no licence on his site.

| Data | Source | Terms |
|---|---|---|
| Payrolls, industrial production, housing starts, unemployment, with past vintages | [Philadelphia Fed, Real-Time Data Set](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research) | [Educational and research use](https://www.philadelphiafed.org/about-us/privacy-notice): not redistributed here |
| Consumer prices (CPI, not seasonally adjusted) | [BLS](https://www.bls.gov/cpi/); history through [DBnomics](https://db.nomics.world) | [Public domain](https://www.bls.gov/opub/copyright-information.htm), source: Bureau of Labor Statistics |
| 10-year, 3-month and federal funds rates | Federal Reserve H.15, through [DBnomics](https://db.nomics.world) | [Public domain](https://www.federalreserve.gov/disclaimer.htm) |
| Corporate credit spread (Gilchrist-Zakrajsek) | [Federal Reserve Board](https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv) | [Public domain](https://www.federalreserve.gov/disclaimer.htm) |
| S&P 500, monthly average | [Robert Shiller](https://shillerdata.com) | Free download, no licence stated: not redistributed here |
| Recession dates | [NBER](https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions) | Copy allowed with attribution; dates typed in `code/01_get_data.py` |

Known limits, handled in step 2:

- October 2025 is missing for prices and unemployment (US government shutdown).
- The credit spread starts in 1973, housing starts in 1959.
- Payrolls, industrial production and housing starts are revised after
  publication: past vintages show what was known at each date.
- Unemployment is used in its current version (revisions are small).
- If a site is down, step 1 reuses the copy of an earlier run, or stops.

## Use of AI

Code written with Claude Code (Anthropic), under the direction of the author.
Each file says what the tool was asked to do.
