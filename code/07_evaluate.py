"""Stage 7 -- score the forecasts and answer the three questions.

The questions, the scores and the rule for a winner were fixed before any
score was computed:
  1. information     ML1 with 9 variables against ML1 with 3
  2. non-linearity   ML3 (network) against ML2 (logit), same components
  3. ML against econometrics   ML1 with 9 variables against the probit E1
     (recessions) or the logit E2 (regimes)
The answer is read 12 months ahead; 6 months is secondary.

Scores (lower is better), against the final labels:
  log loss   -log(probability given to what happened): the main score
  Brier      squared distance between probabilities and what happened

Margin of error: neighbouring months look alike, so whole blocks of 36 months
are drawn at random, 5,000 times (24 months as a check). Holm's correction
accounts for asking three questions per target and horizon. Verdicts:
  wins           significant at 5% and better than the best of B0, B1 and B2
  beats its rival, not the naive forecasts    significant, but useless
  loses          significantly worse than its rival
  inconclusive   anything else: the data cannot tell, not "equally good"
Only the log loss decides. The Brier score, the blocks of 24 months and a
Diebold-Mariano test are shown as checks. With few independent episodes, such
intervals are somewhat too narrow.

The in-sample score is not on the same months as the out-of-sample one: it
uses the training months of each January, with more recessions before 1985.
Compare each model with B1 in the same column, not one column with the other.

Input:  results/forecasts_*.csv, networks_*.csv, settings_*.csv (stages 5, 6)
        data/processed/ (stages 2 and 3)
Output: results/evaluate_scores.csv        every model, out of sample and in sample
        results/evaluate_questions.csv     the three questions
        results/evaluate_groups.csv        log loss by period, outcome, confidence
        results/evaluate_confusion.csv     most likely outcome against the truth
        results/evaluate_classes.csv       precision, recall, F1
        results/evaluate_reliability.csv   announced against observed frequencies
        results/evaluate_networks.csv      the 10 networks one by one

    python code/07_evaluate.py

Written with Claude Code (Anthropic), asked to code the scores and the rules
chosen by Danny Al Fallouji.
"""

from __future__ import annotations

import os

# One thread per process: the work is already shared between processes.
os.environ.setdefault("OMP_NUM_THREADS", "1")

from importlib import import_module  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from forecasting import (CLASSES, DELAY, EXPECTED, HORIZONS, known_outcomes,  # noqa: E402
                         load, training_pairs, with_floor)
from helpers import LARGE_SET, PROCESSED, RESULTS, SMALL_SET, read_monthly  # noqa: E402

NAIVE = ["B0_uniform", "B1_frequencies", "B2_transitions"]
QUESTIONS = {   # question -> (model, rival)
    "regime": {"information": ("ML1_logit_9", "ML1_logit_3"),
               "non-linearity": ("ML3_pca_network", "ML2_pca_logit"),
               "ML vs econometrics": ("ML1_logit_9", "E2_logit")},
    "recession": {"information": ("ML1_logit_9", "ML1_logit_3"),
                  "non-linearity": ("ML3_pca_network", "ML2_pca_logit"),
                  "ML vs econometrics": ("ML1_logit_9", "E1_probit")},
}
LAST_TARGET = {"regime": "2026-09", "recession": "2025-02"}
MONTHS = {("regime", 12): 489, ("regime", 6): 495,       # counted by hand
          ("recession", 12): 470, ("recession", 6): 476}
PERIODS = {"1985-1999": ("1985-01", "1999-12"), "2000-2019": ("2000-01", "2019-12"),
           "2020-2026": ("2020-01", "2026-12")}
BLOCK, CHECK_BLOCK, DRAWS, LEVEL, SEED = 36, 24, 5000, 0.05, 0
JOBS = -2    # all processor cores but one


# ---------------------------------------------------------------- scores

def log_loss(table: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """One value per month. `truth` holds the column of what happened."""
    return -np.log(table[np.arange(len(table)), truth])


def brier(table: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """One value per month. With two outcomes, half of the sum is the usual
    (probability of recession - outcome) squared."""
    total = ((table - np.eye(table.shape[1])[truth]) ** 2).sum(axis=1)
    return total / 2 if table.shape[1] == 2 else total


def read_forecasts(target: str, name: str, labels: pd.DataFrame) -> pd.DataFrame:
    """Saved probabilities with, for each month, the outcome and the scores."""
    data = pd.read_csv(RESULTS / f"{name}.csv")
    data = data.rename(columns={str(c): c for c in CLASSES[target]})
    origin = pd.PeriodIndex(data.origin, freq="M")
    target_month = origin + data.horizon.to_numpy()
    if "target_month" in data and (target_month.astype(str) != data.target_month).any():
        raise ValueError("a forecast is not about the month it announces")
    if not np.allclose(data[CLASSES[target]].sum(axis=1), 1, atol=1e-5):
        raise ValueError("probabilities do not sum to 1")
    data["target_month"] = target_month
    data = data[data.target_month <= pd.Period(LAST_TARGET[target])].copy()
    happened = labels[target].reindex(data.target_month)
    data["truth"] = pd.Index(CLASSES[target]).get_indexer(happened)
    if (data.truth < 0).any():
        raise ValueError("a scored month has no outcome")
    table = data[CLASSES[target]].to_numpy()
    data["log_loss"] = log_loss(table, data.truth.to_numpy())
    data["brier"] = brier(table, data.truth.to_numpy())
    data["predicted"] = table.argmax(axis=1)
    data["confidence"] = labels.confidence.reindex(data.target_month).to_numpy()
    return data


# ------------------------------------------------------- margins of error

def block_draws(months: int, block: int) -> np.ndarray:
    """5,000 series of months made of blocks drawn at random. After the last
    month a block goes on with the first: every month has the same chance."""
    starts = np.random.default_rng(SEED).integers(months, size=(DRAWS, -(-months // block)))
    draws = (starts[:, :, None] + np.arange(block)) % months
    return draws.reshape(DRAWS, -1)[:, :months]


def margin(difference: np.ndarray, block: int = BLOCK) -> tuple[float, float, float]:
    """95% interval of the average difference, and its two-sided p-value: twice
    the share of draws on the wrong side of zero."""
    means = difference[block_draws(len(difference), block)].mean(axis=1)
    low, high = np.quantile(means, [LEVEL / 2, 1 - LEVEL / 2])
    wrong_side = min((means <= 0).sum(), (means >= 0).sum())
    return low, high, min(1.0, 2 * (wrong_side + 1) / (DRAWS + 1))


def diebold_mariano(difference: np.ndarray) -> float:
    """The usual test of equal scores, as a check: p-value of the average
    difference, with errors allowed to be linked over 36 months."""
    model = sm.OLS(difference, np.ones(len(difference)))
    return float(model.fit(cov_type="HAC", cov_kwds={"maxlags": BLOCK}).pvalues[0])


def holm(p_values: list[float]) -> np.ndarray:
    """Smallest p-value times 3, next times 2, last times 1, never decreasing."""
    p_values = np.asarray(p_values)
    order = np.argsort(p_values)
    adjusted = p_values[order] * np.arange(len(p_values), 0, -1)
    result = np.empty(len(p_values))
    result[order] = np.minimum(np.maximum.accumulate(adjusted), 1)
    return result


def verdict(difference: float, p_holm: float, beats_naive: bool) -> str:
    if p_holm >= LEVEL:
        return "inconclusive"
    if difference > 0:
        return "loses"
    return "wins" if beats_naive else "beats its rival, not the naive forecasts"


def three_questions(wide: pd.DataFrame, wide_brier: pd.DataFrame, target: str,
                    horizon: int) -> pd.DataFrame:
    """Negative difference = the first model is better."""
    best_naive = wide[NAIVE].mean().min()
    rows = []
    for question, (model, rival) in QUESTIONS[target].items():
        difference = (wide[model] - wide[rival]).to_numpy()
        low, high, p = margin(difference)
        low_24, high_24, p_24 = margin(difference, CHECK_BLOCK)
        brier_difference = (wide_brier[model] - wide_brier[rival]).to_numpy()
        brier_low, brier_high, brier_p = margin(brier_difference)
        rows.append({"target": target, "horizon": horizon, "question": question,
                     "model": model, "rival": rival, "difference": difference.mean(),
                     "low": low, "high": high, "p": p,
                     "beats_best_naive": wide[model].mean() < best_naive,
                     "low_24": low_24, "high_24": high_24, "p_24": p_24,
                     "brier_difference": brier_difference.mean(),
                     "brier_low": brier_low, "brier_high": brier_high, "brier_p": brier_p,
                     "p_diebold_mariano": diebold_mariano(difference)})
    table = pd.DataFrame(rows)
    table.insert(9, "p_holm", holm(table.p))
    table.insert(14, "p_24_holm", holm(table.p_24))
    for name in ("brier_p", "p_diebold_mariano"):
        table[name] = holm(table[name])
    table = table.rename(columns={"brier_p": "brier_p_holm",
                                  "p_diebold_mariano": "p_diebold_mariano_holm"})
    table["verdict"] = [verdict(r.difference, r.p_holm, r.beats_best_naive)
                        for r in table.itertuples()]
    return table


# --------------------------------------------------------------- in sample

def in_sample_year(target: str, horizon: int, refit: str, settings: pd.DataFrame,
                   panel: pd.DataFrame, known: pd.DataFrame,
                   recession: pd.Series) -> list[dict]:
    """Log loss of the models trained one January on their own training months,
    with the settings already chosen at stage 6."""
    simple, ml = import_module("05_baselines"), import_module("06_models")
    outcomes = known_outcomes(target, pd.Period(refit), known, recession)
    inputs, outcome = training_pairs(panel, outcomes, horizon)
    facts = EXPECTED.get((target, horizon, refit))
    if facts and facts != (len(outcome), str(outcome.index[-1] + horizon)):
        raise ValueError(f"wrong training set: {target}, {horizon}, {refit}")
    classes, large = CLASSES[target], inputs[LARGE_SET]
    chosen = settings.set_index("model")

    tables = {name: train(inputs, outcome, classes, horizon + DELAY[target])(inputs)
              for name, train in simple.MODELS[target].items()}
    for name, columns in (("ML1_logit_3", SMALL_SET), ("ML1_logit_9", LARGE_SET)):
        model = ml.fit(ml.ridge_logit(chosen.penalty[name]), inputs[columns], outcome)
        tables[name] = ml.probabilities(model, inputs[columns], classes)
    best = chosen.loc["ML2_pca_logit"]
    model = ml.fit(ml.pca_logit(int(best.components), best.penalty), large, outcome)
    tables["ML2_pca_logit"] = ml.probabilities(model, large, classes)
    best = chosen.loc["ML3_pca_network"]
    networks = [ml.fit(ml.pca_network(int(best.components), int(best.units), best.penalty, seed),
                       large, outcome) for seed in ml.SEEDS]
    tables["ML3_pca_network"] = sum(
        ml.probabilities(network, large, classes) for network in networks) / len(networks)

    truth = pd.Index(classes).get_indexer(outcome)
    return [{"horizon": horizon, "model": name,
             "in_sample": log_loss(with_floor(table[classes]).to_numpy(), truth).mean()}
            for name, table in tables.items()]


def in_sample(target: str) -> pd.Series:
    """Average over the 42 Januaries."""
    settings = pd.read_csv(RESULTS / f"settings_{target}.csv")
    data = load()
    parts = Parallel(n_jobs=JOBS)(
        delayed(in_sample_year)(target, horizon, refit, group, *data)
        for (horizon, refit), group in settings.groupby(["horizon", "refit"]))
    rows = pd.DataFrame([row for part in parts for row in part])
    return rows.groupby(["horizon", "model"]).in_sample.mean()


# ------------------------------------------------------------ other tables

def score_table(data: pd.DataFrame, wide: pd.DataFrame, target: str,
                horizon: int) -> pd.DataFrame:
    """Every model, with its distance to the best naive forecast (chosen after
    the fact: a description, not a test) and how much it moves in a month."""
    best = wide[NAIVE].mean().idxmin()
    rows = []
    for model, group in data.groupby("model", sort=True):
        difference = (wide[model] - wide[best]).to_numpy()
        low, high, _ = margin(difference)
        moves = group.sort_values("target_month")[CLASSES[target]].diff().abs().sum(axis=1) / 2
        rows.append({"target": target, "horizon": horizon, "model": model,
                     "months": len(group), "log_loss": group.log_loss.mean(),
                     "brier": group.brier.mean(), "best_naive": best,
                     "difference_to_best_naive": difference.mean(), "low": low, "high": high,
                     "monthly_move": moves.iloc[1:].mean()})
    return pd.DataFrame(rows)


def group_table(data: pd.DataFrame, target: str, horizon: int) -> pd.DataFrame:
    """Where the errors are."""
    period = pd.Series("", index=data.index)
    for name, (first, last) in PERIODS.items():
        period[(data.target_month >= pd.Period(first))
               & (data.target_month <= pd.Period(last))] = name
    outcome = pd.Series(np.array(CLASSES[target], dtype=str)[data.truth], index=data.index)
    parts = []
    for name, key in (("period", period), ("outcome", outcome),
                      ("confidence", data.confidence)):
        if name == "confidence" and target == "recession":
            continue    # the confidence describes the regime label
        table = data.groupby(["model", key.rename("value")]).agg(
            months=("log_loss", "size"), log_loss=("log_loss", "mean"),
            brier=("brier", "mean"),
            right=("predicted", lambda s: (s == data.truth[s.index]).mean()))
        parts.append(table.reset_index().assign(group=name))
    result = pd.concat(parts).assign(target=target, horizon=horizon)
    result.loc[result.model == "B0_uniform", "right"] = np.nan   # four equal chances
    return result[["target", "horizon", "group", "value", "model", "months", "log_loss",
                   "brier", "right"]]


def confusion_matrix(truth, predicted, size: int) -> np.ndarray:
    """Rows: what happened. Columns: what was predicted."""
    count = np.zeros((size, size), dtype=int)
    np.add.at(count, (np.asarray(truth), np.asarray(predicted)), 1)
    return count


def confusion_tables(data: pd.DataFrame, target: str,
                     horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The most likely outcome (over 50% for recessions) against the truth."""
    names = [str(c) for c in CLASSES[target]]
    confusion, scores = [], []
    for model, group in data[data.model != "B0_uniform"].groupby("model"):
        count = confusion_matrix(group.truth, group.predicted, len(names))
        if count.sum() != MONTHS[target, horizon]:
            raise ValueError("the confusion matrix misses some months")
        right, predicted, true = np.diag(count), count.sum(axis=0), count.sum(axis=1)
        table = pd.DataFrame({
            "precision": right / np.where(predicted, predicted, 1),   # never predicted: 0
            "recall": right / true, "f1": 2 * right / (predicted + true),
            "months_true": true, "months_predicted": predicted})
        table.insert(0, "outcome", names)
        average = {"outcome": "average", **table[["precision", "recall", "f1"]].mean()}
        table = pd.concat([table, pd.DataFrame([average])])
        for column in ("months_true", "months_predicted"):
            table[column] = table[column].astype("Int64")
        table["accuracy"] = right.sum() / count.sum()
        keys = {"target": target, "horizon": horizon, "model": model}
        scores.append(table.assign(**keys))
        long = pd.DataFrame(count, index=names, columns=names).rename_axis("truth")
        long = long.reset_index().melt("truth", var_name="predicted", value_name="months")
        confusion.append(long.assign(**keys))
    first = ["target", "horizon", "model"]
    confusion, scores = pd.concat(confusion), pd.concat(scores)
    return (confusion[first + ["truth", "predicted", "months"]],
            scores[first + [c for c in scores if c not in first]])


def reliability_table(data: pd.DataFrame, target: str, horizon: int) -> pd.DataFrame:
    """When a model says 70%, does it happen 70% of the time? The four regimes
    are put together; for recessions only the probability of recession counts."""
    rows = []
    for model, group in data.groupby("model"):
        said = group[CLASSES[target]].to_numpy()
        happened = np.eye(said.shape[1])[group.truth]
        if target == "recession":
            said, happened = said[:, 1:], happened[:, 1:]
        said, happened = said.ravel(), happened.ravel()
        step = np.minimum((said * 5).astype(int), 4)      # 0-20%, 20-40%, ...
        for value in np.unique(step):
            inside = step == value
            rows.append({"target": target, "horizon": horizon, "model": model,
                         "from": value / 5, "to": (value + 1) / 5, "cases": inside.sum(),
                         "announced": said[inside].mean(), "observed": happened[inside].mean()})
    return pd.DataFrame(rows)


def network_table(target: str, labels: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Does ML3 gain from non-linearity, or only from averaging 10 networks?"""
    data = read_forecasts(target, f"networks_{target}", labels)
    single = data.groupby(["horizon", "seed"]).log_loss.mean().unstack()
    average = scores.pivot(index="horizon", columns="model", values="log_loss")
    table = pd.DataFrame({"single_mean": single.mean(axis=1), "single_best": single.min(axis=1),
                          "single_worst": single.max(axis=1),
                          "average_of_10": average.ML3_pca_network,
                          "ML2_pca_logit": average.ML2_pca_logit}).reset_index()
    table.insert(0, "target", target)
    return table


# ------------------------------------------------------------------ checks

def check_by_hand() -> None:
    """Scores and corrections on small cases computed by hand."""
    table, truth = np.array([[0.5, 0.25, 0.25, 0.0], [0.1, 0.1, 0.8, 0.0]]), np.array([0, 1])
    recession = np.array([[0.7, 0.3]])
    block = block_draws(100, 36)
    # 40 good months in a row, then 60 bad ones: the margin must be much wider
    # than with isolated months.
    steps = np.repeat([-1.0, 1.0], [40, 60])
    wide_low, wide_high, wide_p = margin(steps)
    _, _, clear_p = margin(np.tile([-1.0, -2.0], 50))
    checks = [
        np.allclose(log_loss(table, truth), [0.693147, 2.302585]),
        np.allclose(brier(table, truth), [0.375, 1.46]),
        np.allclose(brier(recession, np.array([1])), 0.49),
        np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]),
        block.shape == (DRAWS, 100),
        ((np.diff(block[:, :36]) % 100) == 1).all(),
        margin(np.full(100, -1.0))[:2] == (-1.0, -1.0),
        wide_high - wide_low > 1,           # 0.38 with isolated months
        0.3 < wide_p <= 1,                  # two-sided
        np.isclose(clear_p, 2 / (DRAWS + 1)),
        verdict(-0.1, 0.01, True) == "wins",
        verdict(-0.1, 0.01, False) == "beats its rival, not the naive forecasts",
        verdict(0.1, 0.01, True) == "loses",
        verdict(-0.1, 0.06, True) == "inconclusive",
        confusion_matrix([0, 0, 1], [1, 1, 1], 2).tolist() == [[0, 2], [0, 1]],
    ]
    if not all(checks):
        raise ValueError(f"a score does not match the result found by hand: {checks}")


def check_history(data: pd.DataFrame, target: str) -> None:
    """Known facts: the outcome of a few months, and probabilities of recession
    that are low on average, as recessions are rare."""
    facts = {"regime": {"2009-06": "Slowdown", "2022-06": "Reflation"},
             "recession": {"2007-12": 0, "2008-01": 1, "2009-06": 1, "2009-07": 0}}
    for month, outcome in facts[target].items():
        truth = data.truth[data.target_month == pd.Period(month)]
        if len(truth) == 0 or (truth != CLASSES[target].index(outcome)).any():
            raise ValueError(f"wrong outcome in {month}")
    if target == "recession":
        average = data[data.model != "B0_uniform"].groupby("model")[1].mean()
        if (average > 0.5).any():
            raise ValueError("the two probabilities are swapped")


def check_questions(questions: pd.DataFrame, scores: pd.DataFrame) -> None:
    """The differences must be those of the table of scores, computed apart."""
    loss = scores.set_index(["horizon", "model"]).log_loss
    for row in questions.itertuples():
        expected = loss[row.horizon, row.model] - loss[row.horizon, row.rival]
        naive = min(loss[row.horizon, name] for name in NAIVE)
        if not np.isclose(row.difference, expected) or (
                row.beats_best_naive != (loss[row.horizon, row.model] < naive)):
            raise ValueError("a question does not match the scores")


def same_months(data: pd.DataFrame, target: str, horizon: int) -> None:
    """Every model is scored on the same months, without a hole."""
    wide = data.pivot(index="target_month", columns="model", values="log_loss")
    first = pd.Period("1985-01") + horizon
    expected = pd.period_range(first, LAST_TARGET[target], freq="M")
    if (wide.isna().any(axis=None) or not wide.index.equals(expected)
            or len(wide) != MONTHS[target, horizon]):
        raise ValueError("the models are not scored on the same months")


def main() -> None:
    check_by_hand()
    labels = read_monthly(PROCESSED / "labels.csv")
    keys = ("scores", "questions", "groups", "confusion", "classes", "reliability", "networks")
    out: dict[str, list] = {key: [] for key in keys}
    for target in CLASSES:
        data = pd.concat([read_forecasts(target, f"forecasts_{target}_{name}", labels)
                          for name in ("baselines", "ml")], ignore_index=True)
        check_history(data, target)
        scores = []
        for horizon in HORIZONS:
            part = data[data.horizon == horizon]
            same_months(part, target, horizon)
            wide, wide_brier = (part.pivot(index="target_month", columns="model", values=v)
                                for v in ("log_loss", "brier"))
            scores.append(score_table(part, wide, target, horizon))
            out["questions"].append(three_questions(wide, wide_brier, target, horizon))
            out["groups"].append(group_table(part, target, horizon))
            confusion, classes = confusion_tables(part, target, horizon)
            out["confusion"].append(confusion)
            out["classes"].append(classes)
            out["reliability"].append(reliability_table(part, target, horizon))
        scores = pd.concat(scores)
        check_questions(pd.concat(out["questions"][-len(HORIZONS):]), scores)
        out["networks"].append(network_table(target, labels, scores))
        out["scores"].append(scores.join(in_sample(target), on=["horizon", "model"]))

    tables = {key: pd.concat(parts, ignore_index=True) for key, parts in out.items()}
    for key, table in tables.items():
        table.to_csv(RESULTS / f"evaluate_{key}.csv", index=False, float_format="%.6f",
                     lineterminator="\n")

    print("Scores (lower is better)")
    print(tables["scores"].drop(columns="best_naive").round(3).to_string(index=False))
    print("\nThree questions (negative difference = the model beats its rival)")
    print(tables["questions"].drop(columns=["low_24", "high_24", "p_24", "brier_low", "brier_high"])
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
