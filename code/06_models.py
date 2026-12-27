"""Stage 6 -- the machine learning models.

  ML1  logit with a ridge penalty, on 9 variables (main model) or 3
  ML2  PCA, then the same logit
  ML3  PCA, then a small neural network (average of 10)

Settings are chosen every January on past data only: four blocks of 24 months
are predicted, and the setting with the lowest log loss is kept. The results of
ML3 can change a little with other versions of the libraries.

Input:  data/processed/ (stages 2 and 3)
Output: results/forecasts_<target>_ml.csv   probabilities
        results/settings_<target>.csv       settings chosen each January
        results/networks_<target>.csv       the 10 networks one by one

    python code/06_models.py

Written with the help of Claude Code, which was also asked to check the
implementation of the three models, the tuning and the saved files. Also asked
for optimization and parallelization of the code.
"""

from __future__ import annotations

import os

# One thread per process: the work is already shared between processes.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import warnings  # noqa: E402
from itertools import product  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from forecasting import check_no_future, forecast, load, logit, with_floor  # noqa: E402
from helpers import LARGE_SET, RESULTS, SMALL_SET, Clip  # noqa: E402

PENALTIES = (1000, 100, 10, 1, 0.1, 0.01)   # strongest first: preferred if equal
COMPONENTS = (2, 3, 5)
UNITS = (2, 4)
SEEDS = range(10)
BLOCKS, BLOCK_MONTHS = 4, 24
JOBS = -2    # all processor cores but one


def ridge_logit(penalty: float):
    return make_pipeline(Clip(), StandardScaler(), logit(penalty))


def pca_logit(components: int, penalty: float):
    return make_pipeline(Clip(), StandardScaler(), PCA(components), logit(penalty))


def pca_network(components: int, units: int, penalty: float, seed: int = 0):
    """Same steps as pca_logit, with a hidden layer before the output. The
    penalty has the same meaning and the same units as in the logit."""
    network = MLPClassifier((units,), activation="tanh", solver="lbfgs", alpha=penalty,
                            max_iter=2000, random_state=seed)
    return make_pipeline(Clip(), StandardScaler(), PCA(components), network)


def fit(model, inputs: pd.DataFrame, outcome: pd.Series):
    with warnings.catch_warnings():
        # A network with almost no penalty may stop before the exact optimum.
        warnings.simplefilter("ignore", ConvergenceWarning)
        return model.fit(inputs, outcome)


def probabilities(model, inputs: pd.DataFrame, classes: list) -> pd.DataFrame:
    """One column per class, 0 for a class never seen in training."""
    table = pd.DataFrame(model.predict_proba(inputs), index=inputs.index,
                         columns=model.classes_)
    return table.reindex(columns=classes, fill_value=0.0)


def log_loss(table: pd.DataFrame, outcome: pd.Series) -> float:
    """Average of -log(probability given to what happened)."""
    column = table.columns.get_indexer(outcome)
    return -np.log(table.to_numpy()[np.arange(len(table)), column]).mean()


def choose(build, grid: list[dict], inputs: pd.DataFrame, outcome: pd.Series,
           classes: list, wait: int) -> dict:
    """Setting with the lowest log loss over the validation blocks.

    A block starting in month v is predicted from pairs whose outcome was known
    at v: the pair of month s is known at s + wait, so s <= v - wait.
    """
    splits = TimeSeriesSplit(n_splits=BLOCKS, test_size=BLOCK_MONTHS, gap=wait - 1)
    scores = []
    for setting in grid:
        losses = []
        for train, test in splits.split(inputs):
            model = fit(build(**setting), inputs.iloc[train], outcome.iloc[train])
            table = with_floor(probabilities(model, inputs.iloc[test], classes))
            losses.append(log_loss(table, outcome.iloc[test]))
        scores.append(np.mean(losses))
    return grid[int(np.argmin(scores))]


def tuned(build, grid: list[dict], columns: list[str]):
    """A model that chooses its setting, then learns from all pairs."""
    def train(inputs, outcome, classes, wait):
        inputs = inputs[columns]
        setting = choose(build, grid, inputs, outcome, classes, wait)
        model = fit(build(**setting), inputs, outcome)

        def predict(now):
            return probabilities(model, now[columns], classes)
        predict.settings = setting
        return predict
    return train


LOGIT_GRID = [{"penalty": p} for p in PENALTIES]


def pca_grid(columns: list[str]) -> list[dict]:
    """No more components than variables."""
    sizes = [c for c in COMPONENTS if c <= len(columns)]
    return [{"components": c, "penalty": p} for c, p in product(sizes, PENALTIES)]


def network(columns: list[str]):
    """ML3: the number of components is the one chosen by ML2. Settings are
    chosen with one network, the forecast is the average of ten."""
    def train(inputs, outcome, classes, wait):
        inputs = inputs[columns]
        components = choose(pca_logit, pca_grid(columns), inputs, outcome, classes,
                            wait)["components"]
        grid = [{"components": components, "units": u, "penalty": p}
                for u, p in product(UNITS, PENALTIES)]
        setting = choose(pca_network, grid, inputs, outcome, classes, wait)
        models = [fit(pca_network(**setting, seed=seed), inputs, outcome) for seed in SEEDS]

        def members(now):
            return [probabilities(model, now[columns], classes) for model in models]

        def predict(now):
            return sum(members(now)) / len(models)
        predict.settings, predict.members = setting, members
        return predict
    return train


MODELS = {
    "ML1_logit_3": tuned(ridge_logit, LOGIT_GRID, SMALL_SET),
    "ML1_logit_9": tuned(ridge_logit, LOGIT_GRID, LARGE_SET),
    "ML2_pca_logit": tuned(pca_logit, pca_grid(LARGE_SET), LARGE_SET),
    "ML3_pca_network": network(LARGE_SET),
}


def main() -> None:
    panel, known, recession = load()
    RESULTS.mkdir(exist_ok=True)
    options = {"index": False, "float_format": "%.6f", "lineterminator": "\n"}
    for target in ("regime", "recession"):
        tables = forecast(MODELS, target, panel, known, recession, jobs=JOBS)
        check_no_future(MODELS, target, tables["forecasts"], panel, known, recession, jobs=JOBS)
        for key, name in (("forecasts", f"forecasts_{target}_ml"),
                          ("settings", f"settings_{target}"), ("members", f"networks_{target}")):
            tables[key].to_csv(RESULTS / f"{name}.csv", **options)
        result, settings = tables["forecasts"], tables["settings"]
        print(f"{target}: {len(MODELS)} models, {len(result)} forecasts, "
              f"{result.origin.min()} to {result.origin.max()}, "
              "unchanged when later data are deleted", flush=True)
        for setting in ("penalty", "components", "units"):
            count = settings.pivot_table(index=["model", "horizon"], columns=setting,
                                         values="refit", aggfunc="count", fill_value=0)
            print(f"\nNumber of Januaries where each {setting} was chosen")
            print(count.to_string())
        print()


if __name__ == "__main__":
    main()
