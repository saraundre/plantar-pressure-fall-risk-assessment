"""
How this project splits the data, and how it reports uncertainty.

THE WHOLE ARGUMENT OF THIS FILE IN ONE PARAGRAPH
------------------------------------------------
With 48 participants, the number you report depends more on how you split them
than on which model you fit. A model is a few lines; the split is the
experiment. So the splits live in their own module, each with the question it
answers written next to it, and `experiment.py` runs the same model through all
of them rather than picking one.

FOUR SPLITS, FOUR DIFFERENT QUESTIONS
-------------------------------------
1. `random_windows`     Can the model recognise a window of walking it has
                        partly seen before? Almost always yes. Reported only to
                        measure the inflation, never as a result.
2. `leave_one_subject_out`
                        Can it classify a participant it has never seen?
                        This is the headline protocol.
3. `leave_one_day_out`  Can it classify a participant recorded on a day it has
                        never seen? Stricter than (2), and necessary here,
                        because the recording day is itself predictive: see
                        `day_confound` in baselines.py. Under (2) a held-out
                        participant's session-mates are still in training, so a
                        model can reach the right answer through the session.
4. `by_campaign`        Train on the August 2020 sessions, test on the January
                        2021 sessions. The hardest and most realistic: a new
                        cohort, months later, with whatever changed about the
                        equipment in between.

WHY CLOPPER-PEARSON AND NOT A BOOTSTRAP
---------------------------------------
Every accuracy here is k correct out of 48, or out of a smaller fold. A
percentile bootstrap over 48 points is degenerate at the extremes: resample 48
of 48 correct and every resample is still 48 of 48, giving a zero-width
interval for the least certain situation there is. The Clopper-Pearson exact
binomial interval is correct at k=0 and k=n, and it is conservative everywhere
else, which is the right direction to be wrong in when n is 48.

At n=48, an observed 75% carries a 95% interval of about [60%, 86%]. That span
is not a caveat to put in a footnote. It is the main thing a reader needs to
know, so `fmt_ci` exists to make it hard to print the point estimate alone.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


# ----------------------------------------------------------------------------
# Intervals and tests
# ----------------------------------------------------------------------------

def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    """Exact two-sided binomial confidence interval for k successes in n."""
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.isf(alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def fmt_ci(k: int, n: int) -> str:
    """'75.00% [60.4, 86.4] (36/48)'. The interval is not optional."""
    lo, hi = clopper_pearson(k, n)
    return f"{k / n * 100:.2f}% [{lo * 100:.1f}, {hi * 100:.1f}] ({k}/{n})"


def permutation_test(y_true, y_pred, n_perm: int = 20000, seed: int = 0) -> float:
    """p-value for the observed accuracy under label permutation.

    Shuffling the labels rather than resampling the data answers the question a
    reader with 48 participants actually has: could a split this balanced have
    produced this accuracy by chance? Returns the one-sided p-value with the
    standard (count + 1) / (n + 1) correction, so it can never report p = 0.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    obs = float((y_true == y_pred).mean())
    rng = np.random.default_rng(seed)
    perm = y_true.copy()
    count = 0
    for _ in range(n_perm):
        rng.shuffle(perm)
        if float((perm == y_pred).mean()) >= obs:
            count += 1
    return (count + 1) / (n_perm + 1)


def balanced_accuracy(y_true, y_pred) -> float:
    """Mean of per-class recall. Equals accuracy when classes are balanced."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    recalls = []
    for c in np.unique(y_true):
        m = y_true == c
        recalls.append(float((y_pred[m] == c).mean()) if m.any() else np.nan)
    return float(np.nanmean(recalls))


def metrics(y_true, y_pred, y_score=None) -> dict:
    """Everything reported for one experimental arm, in one dict."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    k = int((y_true == y_pred).sum())
    n = int(len(y_true))
    lo, hi = clopper_pearson(k, n)
    out = {
        "n": n,
        "correct": k,
        "accuracy": k / n if n else float("nan"),
        "accuracy_ci95_low": lo,
        "accuracy_ci95_high": hi,
        "balanced_accuracy": balanced_accuracy(y_true, y_pred),
        "sensitivity_high_risk": float((y_pred[y_true == 1] == 1).mean()) if (y_true == 1).any() else float("nan"),
        "specificity_low_risk": float((y_pred[y_true == 0] == 0).mean()) if (y_true == 0).any() else float("nan"),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        from sklearn.metrics import roc_auc_score
        out["auroc"] = float(roc_auc_score(y_true, y_score))
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    out["confusion_tn_fp_fn_tp"] = [int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])]
    return out


# ----------------------------------------------------------------------------
# Splits. Each yields (train_index, test_index) over participants.
# ----------------------------------------------------------------------------

def leave_one_subject_out(n_subjects: int):
    """48 folds. Every participant is tested exactly once, by construction.

    Preferred over k-fold here for a reason specific to small n: with 48
    participants and 5 folds, which participants land together changes the
    answer by several points, so a single k-fold result is partly a report on
    the random seed. Leave-one-out has no seed.

    Its known weakness is that the training set is nearly identical from fold to
    fold, so the fold results are not independent and their spread understates
    the true variance. That is why uncertainty here comes from the
    Clopper-Pearson interval over the 48 pooled predictions and from a
    permutation test, not from the standard deviation across folds.
    """
    idx = np.arange(n_subjects)
    for i in range(n_subjects):
        yield np.delete(idx, i), np.array([i])


def leave_one_day_out(dates: np.ndarray):
    """One fold per recording day: 9 folds over these 48 participants.

    This is the split that controls the session confound. Under
    leave-one-subject-out, a held-out participant's session-mates remain in
    training, so anything session-specific (how the insoles were fitted that
    morning, sensor drift, which ward the patients came from) is a usable
    shortcut. Holding out the whole day removes it.

    The cost is that the folds are badly unbalanced, because three of the nine
    days are entirely one class. A day that is 100% high-risk gives a fold where
    the majority-class baseline is 100% and balanced accuracy is undefined for
    the absent class. Fold-level accuracy is therefore close to meaningless
    here, and only the pooled 48 predictions are reported.
    """
    for d in sorted(set(dates.tolist())):
        test = np.where(dates == d)[0]
        train = np.where(dates != d)[0]
        yield train, test


def by_campaign(dates: np.ndarray, train_year: str = "2020"):
    """A single fold: train on one collection campaign, test on the other.

    These 48 recordings were made in two bursts, August 2020 and January 2021,
    five months apart. Training on one and testing on the other is the closest
    this dataset comes to asking whether a model would survive deployment.

    It is a single split, so its result carries a wide interval and is reported
    as one number with that interval, not as evidence of a trend.
    """
    years = np.array([d[:4] for d in dates])
    train = np.where(years == train_year)[0]
    test = np.where(years != train_year)[0]
    return train, test


def random_windows(window_subject: np.ndarray, test_size: float = 0.2, seed: int = 0):
    """Split WINDOWS at random, ignoring which participant they came from.

    This is the wrong thing to do, and it is here so the report can say how
    wrong with a number instead of an argument. `window_subject` is returned so
    the caller can measure how many participants end up on both sides.
    """
    rng = np.random.default_rng(seed)
    n = len(window_subject)
    perm = rng.permutation(n)
    cut = int(round(n * (1 - test_size)))
    return perm[:cut], perm[cut:]


def shared_subject_fraction(window_subject, train_idx, test_idx) -> float:
    """Share of test windows whose participant also appears in training.

    For `random_windows` this is essentially 1.0, which is the entire point.
    """
    ws = np.asarray(window_subject)
    train_subjects = set(ws[train_idx].tolist())
    return float(np.mean([s in train_subjects for s in ws[test_idx]]))
