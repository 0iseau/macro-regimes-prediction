# US macro regimes: econometrics or machine learning?

Danny Al Fallouji, Advanced Data Analytics 2026, HEC Lausanne

Does machine learning identify and predict US macroeconomic regimes better than
classical econometric models? We predict four regimes and official recessions,
12 months ahead. The paper is in [`paper/paper.pdf`](paper/paper.pdf) and the video
presentation in [`recording.mp4`](recording.mp4).

| | Inflation low | Inflation high |
|---|---|---|
| **Growth high** | Disinflationary expansion | Reflation |
| **Growth low** | Slowdown | Stagflation |

**Answer:** we find no conclusive evidence that machine learning does better.

## Run the code

```bash
pip install -r requirements.txt
```

| Step | Command | Time |
|---|---|---|
| 1. Get the data | `python code/01_get_data.py` | 20 s |
| 2. Clean | `python code/02_clean.py` | 10 s |
| 3. Define the regimes | `python code/03_regimes.py` | 10 s |
| 4. Identify recessions | `python code/04_identify.py` | 3 to 5 min |
| 5. Simple forecasts | `python code/05_baselines.py` | 15 s |
| 6. Machine learning | `python code/06_models.py` | 3 to 5 min |
| 7. Evaluate | `python code/07_evaluate.py` | 30 s |
| 8. Robustness | `python code/08_robustness.py` | 3 to 5 min |
| 9. Figures | `python code/09_figures.py` | 5 s |
| 10. Tables | `python code/10_tables.py` | 2 s |

Run steps 1 to 3 first, because some of the data cannot be shared here. After that,
each step can be run alone, since all results are saved in `results/`.

The full run takes 10 to 15 minutes on a laptop with 8 cores. No graphics card, account or key is needed. The
results were made with Python 3.12.10 and the versions noted in `requirements.txt`. With
other versions, the neural network can differ in some years.

## Data

The data stop in September 2026. Step 1 downloads them and checks that they have not
changed. The series that are free to share are also in `data/open_data.csv`.

| Data | Source | Licence |
|---|---|---|
| Payrolls, industrial production, housing starts, unemployment | [Philadelphia Fed](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research) | [Education and research](https://www.philadelphiafed.org/about-us/privacy-notice), not shared here |
| S&P 500 | [Robert Shiller](https://shillerdata.com) | None stated, not shared here |
| Consumer prices | [BLS](https://www.bls.gov/cpi/) and [DBnomics](https://db.nomics.world) | [Public domain](https://www.bls.gov/opub/copyright-information.htm) |
| Interest rates | Federal Reserve, through [DBnomics](https://db.nomics.world) | [Public domain](https://www.federalreserve.gov/disclaimer.htm) |
| Corporate credit spread | [Federal Reserve](https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv) | [Public domain](https://www.federalreserve.gov/disclaimer.htm) |
| Recession dates | [NBER](https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions) | Copy allowed with attribution |

## Use of AI

Claude Code took part in the following tasks:

- **Methodology:** discussing and reviewing methods, literature search, project planning.
- **Code:** writing, debugging and reviewing scripts, based on the author's choices. The first
  lines of each file describe the tasks assigned to the tool.
- **Paper:** drafting and reviewing the text, figures, tables, based on the author's instructions.

No other AI tool was used. The author made the methodological choices and the decisions,
reviewed and validated the work at each stage, and is responsible for the results and for all
the content.
