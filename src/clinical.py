"""
The clinical and demographic table, and the baselines built from it.

WHY THIS FILE EXISTS SEPARATELY FROM THE SENSOR FEATURES
--------------------------------------------------------
Before asking what plantar pressure can predict, you have to know what is
predictable without it. Three things in the clinical table need checking:

  1. The Berg Balance Scale, because it DEFINES the label and must never be an
     input. See `check_berg_circularity`.
  2. Age, sex, height, weight and BMI, because they differ between the groups
     and they also change how someone loads an insole. A pressure model that
     beats chance might only be recovering body size.
  3. The recording day, because it is predictive on its own in this dataset.

Each is built here as a feature matrix so that `experiment.py` can run it
through exactly the same folds as the sensor features. Comparing a baseline
evaluated one way against a model evaluated another is how a model gets credit
it has not earned.

THE JOIN MUST BE ON PARTICIPANT ID
----------------------------------
`align_to` merges the CSV onto the participant order by matching the `Num`
column to the numeric id taken from each `.xls` filename.

This is laboured over because the obvious shortcut is wrong. Joining on row
position, as `pd.merge(features, metadata, left_index=True, right_index=True)`
does, assumes the feature rows arrive in the same order as the CSV rows. They
do not: feature rows follow directory listing order, which puts low-risk before
high-risk and sorts filenames as strings, so `10.xls` lands between `1.xls` and
`12.xls`. The CSV is in numeric `Num` order, 0 to 47.

The result of a positional join is that most participants get somebody else's
age, somebody else's Berg score and somebody else's comorbidities, silently and
with no error. Every downstream number is then meaningless in a way that no
accuracy figure would reveal. `align_to` asserts the match instead.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(HERE, "..", "data", "label_and_healthy_information.csv")

BERG_ITEMS = [f"Berg-{i}st action" for i in range(1, 15)]
BERG_TOTAL = "total Berg score"
DEMOGRAPHIC = ["sex", "Age", "Weight(kg)", "Height(cm)", "BMI"]

# The clinical cutoff the dataset authors used. Not assumed: verified against
# the files by `check_berg_circularity`, which is what the number below is for.
BERG_HIGH_RISK_CUTOFF = 40


def load_clinical(path: str | None = None) -> pd.DataFrame:
    """Read the clinical CSV, with the column names tidied but not renamed away.

    The file is UTF-8 with a byte-order mark and its headers carry full-width
    parentheses, so `TUGT（s）` is not `TUGT(s)`. Rather than hard-code either
    form, the TUGT column is found by prefix. The long self-documenting headers
    such as "History of falls (0: no fall in a year, ...)" are shortened to
    their leading phrase, because the coding they describe is recorded here in
    the module docstring and in the report instead.
    """
    path = path or DEFAULT_CSV
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    rename = {}
    for c in df.columns:
        if c.startswith("sex"):
            rename[c] = "sex"
        elif c.startswith("TUGT"):
            rename[c] = "TUGT_s"
        elif "(" in c and not c.startswith("Berg") and c not in ("Weight(kg)", "Height(cm)"):
            rename[c] = c.split("(")[0].strip()
    return df.rename(columns=rename)


def align_to(df: pd.DataFrame, subject_ids: np.ndarray) -> pd.DataFrame:
    """Reorder the clinical table to match `subject_ids`, matching on `Num`.

    Raises rather than returning a partially aligned table. A silent misalignment
    here would invalidate every clinical baseline without changing any shape.
    """
    if "Num" not in df.columns:
        raise KeyError(f"No 'Num' column. Found: {list(df.columns)[:8]}")
    missing = set(int(s) for s in subject_ids) - set(int(n) for n in df["Num"])
    if missing:
        raise ValueError(f"Clinical table has no row for participants {sorted(missing)}")
    out = df.set_index("Num").loc[[int(s) for s in subject_ids]].reset_index()
    assert list(out["Num"]) == [int(s) for s in subject_ids], "alignment failed"
    return out


def check_berg_circularity(clin: pd.DataFrame, label: np.ndarray) -> dict:
    """Test whether the risk label is just the Berg score with a threshold.

    If it is, then the Berg total and its 14 item scores are the label wearing a
    different name, and any model given them reports its own input back at
    perfect accuracy. The point of measuring this rather than citing it is that
    the answer decides which columns are allowed to be inputs at all.
    """
    berg = pd.to_numeric(clin[BERG_TOTAL], errors="coerce").to_numpy(dtype=float)
    lo, hi = berg[label == 0], berg[label == 1]

    # Best achievable accuracy from a single threshold, checked in both
    # directions so the answer does not depend on assuming the sign.
    best = (0.0, None, None)
    for t in np.unique(berg[np.isfinite(berg)]):
        for direction in ("<=", ">="):
            pred = (berg <= t) if direction == "<=" else (berg >= t)
            acc = float((pred.astype(int) == label).mean())
            if acc > best[0]:
                best = (acc, float(t), direction)

    separable = bool(np.nanmax(lo) < np.nanmin(hi) or np.nanmax(hi) < np.nanmin(lo))
    stated = (berg < BERG_HIGH_RISK_CUTOFF).astype(int)
    return {
        "low_risk_berg_min": float(np.nanmin(lo)),
        "low_risk_berg_max": float(np.nanmax(lo)),
        "high_risk_berg_min": float(np.nanmin(hi)),
        "high_risk_berg_max": float(np.nanmax(hi)),
        "ranges_overlap": not separable,
        "best_single_threshold_accuracy": best[0],
        "best_threshold": best[1],
        "best_threshold_direction": best[2],
        "stated_cutoff": BERG_HIGH_RISK_CUTOFF,
        "stated_cutoff_accuracy": float((stated == label).mean()),
        "stated_cutoff_reproduces_label_exactly": bool((stated == label).all()),
    }


def day_confound(dates: np.ndarray, label: np.ndarray) -> dict:
    """How much of the label the recording day alone accounts for.

    An in-sample majority rule per day, which is the most a day-only predictor
    could ever do. It is in-sample on purpose: the question is not how well a
    day model would generalise, it is how much label information the sessions
    carry, which bounds how much a sensor model could be getting for free.
    """
    days = sorted(set(dates.tolist()))
    correct, rows = 0, []
    for d in days:
        m = dates == d
        n_low, n_high = int((label[m] == 0).sum()), int((label[m] == 1).sum())
        correct += max(n_low, n_high)
        rows.append({"date": d, "n_low": n_low, "n_high": n_high,
                     "pure": n_low == 0 or n_high == 0})
    return {
        "n_days": len(days),
        "per_day": rows,
        "days_entirely_one_class": sum(r["pure"] for r in rows),
        "majority_rule_correct": correct,
        "majority_rule_accuracy": correct / len(label),
    }


# ----------------------------------------------------------------------------
# Baseline feature matrices, all aligned to participant order
# ----------------------------------------------------------------------------

def demographics_matrix(clin: pd.DataFrame):
    """Age, sex, weight, height, BMI.

    The baseline that matters most. These groups differ in age (72.6 vs 75.9
    years) and in sex balance (10 male / 14 female against 15 / 9), and body
    size sets how hard a foot presses on an insole. If pressure features cannot
    beat this, they are telling us about physique, not balance.
    """
    X = clin[DEMOGRAPHIC].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return X, list(DEMOGRAPHIC)


def tugt_matrix(clin: pd.DataFrame):
    """Timed Up and Go, in seconds. One column.

    TUGT is the clinically available comparator: a stopwatch and a chair. It is
    NOT the label. Its ranges overlap between the groups (low risk 8.8 to 19.5 s,
    high risk 12.0 to 50.4 s), so unlike the Berg score it is a correlate rather
    than a definition, and it is legitimate to use and important to beat.
    """
    X = pd.to_numeric(clin["TUGT_s"], errors="coerce").to_numpy(dtype=float).reshape(-1, 1)
    return X, ["TUGT_s"]


def day_matrix(dates: np.ndarray):
    """One-hot recording day. Used only to show what the sessions alone give."""
    days = sorted(set(dates.tolist()))
    X = np.zeros((len(dates), len(days)), dtype=float)
    for j, d in enumerate(days):
        X[dates == d, j] = 1.0
    return X, [f"day={d}" for d in days]


def berg_matrix(clin: pd.DataFrame):
    """The Berg total and its 14 items. CIRCULAR: the label is derived from it.

    Provided so the report can show the circular result rather than describe it,
    and never used in any arm presented as a finding.
    """
    cols = [BERG_TOTAL] + BERG_ITEMS
    X = clin[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return X, cols
