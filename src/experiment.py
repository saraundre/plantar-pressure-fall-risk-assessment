"""
The experiment. Every arm, every split, one table.

HOW TO READ THIS FILE
---------------------
The design is fixed here, in code, before any result is looked at:

  PRIMARY ARM, declared in advance:
      features = the `gait` group (37 features, physiologically motivated)
      model    = L2 logistic regression, scaling fitted inside each fold
      protocol = leave_one_subject_out
      metric   = accuracy over the 48 pooled predictions, with a
                 Clopper-Pearson 95% interval and a permutation p-value

Everything else is secondary and is reported as such. The full grid of feature
sets against protocols is printed whether or not it flatters the primary arm,
because a table where only the best cell is shown is not evidence.

WHY LOGISTIC REGRESSION AS THE PRIMARY MODEL
--------------------------------------------
There are 48 participants and 37 primary features. That ratio rules out most of
what one would normally reach for. A random forest on 48 rows will happily fit
anything and its out-of-fold variance is large; a neural network is not a
serious proposal at this n. L2 logistic regression has one hyper-parameter, it
degrades gracefully as p approaches n, and its coefficients can be read.

A random forest is run anyway, as a secondary arm, because "we only tried the
model that worked" is a fair criticism and the answer to it is the table.

WHAT IS FITTED INSIDE THE FOLD
------------------------------
Median imputation and then scaling, and nothing else: there is no feature
selection anywhere in this file, because the feature sets are declared in
advance rather than searched. Both steps are fitted on training participants
only and applied to the held-out ones. Fitting a scaler on all 48 before
splitting leaks the test participants' distribution into training. It is a
small leak at this n, and it is still a leak, and it is avoidable in one line.

The regularisation strength is NOT tuned per fold. It is fixed at the
scikit-learn default of C = 1.0 for every arm. Tuning it inside 48
leave-one-out folds would need a nested loop whose inner folds hold 2 or 3
participants, which estimates nothing; tuning it outside the folds would select
on the test set. Fixing it is the honest third option, and it is recorded here
so that nobody later reads the result as the best of a search.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import clinical
import dataset
import features as F
import protocol as P

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
FEATURE_CSV = os.path.join(HERE, "..", "data", "features_per_subject.csv")
WINDOW_CSV = os.path.join(HERE, "..", "data", "features_per_window.csv")
SEED = 0


def say(msg: str) -> None:
    """Progress, flushed immediately.

    Not decoration. The first run of this script was launched with its output
    through a pipe, died after eighteen minutes, and left an empty file and no
    traceback, so there was no way to tell which stage had been running. Every
    stage now announces itself and every intermediate result is written to disk
    as soon as it exists, so a run that dies still says where.
    """
    print(msg, flush=True)


def _save(report: dict) -> None:
    """Write results.json now, so a later crash does not lose earlier stages."""
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)


# ----------------------------------------------------------------------------
# Feature table
# ----------------------------------------------------------------------------

def build_feature_table(d: dict, verbose: bool = True) -> pd.DataFrame:
    """One row per participant, written to data/features_per_subject.csv."""
    rows = []
    for i in range(len(d["subject"])):
        sl = dataset.subject_slice(d, i)
        f = F.extract(d["pressure"][sl], d["seconds"][sl], dataset.SENSORS)
        f["subject"] = int(d["subject"][i])
        f["label"] = int(d["label"][i])
        f["date"] = str(d["date"][i])
        rows.append(f)
        if verbose and (i + 1) % 12 == 0:
            print(f"  {i + 1}/48 participants")
    df = pd.DataFrame(rows)
    cols = ["subject", "label", "date"] + [c for c in df.columns if "::" in c]
    df = df[cols]
    df.to_csv(FEATURE_CSV, index=False)
    return df


def load_feature_table(d: dict, rebuild: bool = False) -> pd.DataFrame:
    if rebuild or not os.path.exists(FEATURE_CSV):
        return build_feature_table(d)
    return pd.read_csv(FEATURE_CSV)


def group_matrix(df: pd.DataFrame, groups):
    """Feature matrix for one or more named groups, diagnostics excluded."""
    cols = [c for c in df.columns
            if "::" in c and c.split("::")[0] in groups and c not in F.EXCLUDE_FROM_MODEL]
    return df[cols].to_numpy(dtype=float), cols


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------

def make_model(kind: str):
    """A pipeline, so that imputation and scaling are fitted inside the fold.

    The imputer is median-fill. It exists for a narrow reason: a handful of
    variability features are undefined for a participant whose recording yields
    too few strides in some block, and the TUGT column has no missing values but
    the wider clinical table does. Median-fill on the training fold only.
    """
    if kind == "logreg":
        clf = LogisticRegression(max_iter=5000, C=1.0, random_state=SEED)
    elif kind == "rf":
        clf = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=1)
    else:
        raise ValueError(kind)
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", clf),
    ])


def run_split(X, y, folds, kind: str = "logreg", full_coverage: bool = True):
    """Fit and predict over an iterable of (train_idx, test_idx).

    Returns pooled predictions in participant order, so that every arm's
    metrics are computed over the same 48 units regardless of fold structure.

    `full_coverage` asserts that every participant was tested at least once.
    That is true of leave-one-participant-out and of leave-one-day-out, and it
    is the check that catches a split which silently drops people.

    It is FALSE for a single train/test split such as train-2020-test-2021,
    where the training half is never predicted and should not be. Passing
    full_coverage=True there raised "Some participants were never in a test
    fold" for all 20 of that protocol's cells, which is the guard working
    correctly on a case it was not written for.
    """
    y = np.asarray(y)
    pred = np.full(len(y), -1, dtype=int)
    score = np.full(len(y), np.nan, dtype=float)
    for train, test in folds:
        # A fold whose training half holds one class only cannot fit a
        # classifier. Under leave-one-day-out this does not arise (no single day
        # holds all 24 of either class), but the guard documents the assumption.
        if len(np.unique(y[train])) < 2:
            raise ValueError("A training fold contains a single class.")
        m = make_model(kind)
        m.fit(X[train], y[train])
        pred[test] = m.predict(X[test])
        score[test] = m.predict_proba(X[test])[:, 1]
    if full_coverage and (pred < 0).any():
        raise ValueError("Some participants were never in a test fold.")
    return pred, score


# ----------------------------------------------------------------------------
# The window-level contrast
# ----------------------------------------------------------------------------

def window_level_arm(d: dict, window_seconds: float = 10.0, seed: int = SEED) -> dict:
    """Quantify how much a window-level split inflates the result.

    This is the arm that exists to be wrong. Windows from one person's single
    continuous walk are split at random. Every participant contributes about 36
    windows, so a random 20% draw cannot miss anyone: 100% of the test windows,
    not most of them, come from someone whose other windows are in training. The
    accuracy that comes back describes the redundancy of a three-minute
    recording, not fall risk.

    Reported beside the subject-level number so the gap is a measured quantity.
    """
    if os.path.exists(WINDOW_CSV):
        say(f"  reusing cached window features: {WINDOW_CSV}")
        dfw = pd.read_csv(WINDOW_CSV)
        subj = dfw["subject"].to_numpy()
    else:
        rows, subj = [], []
        for i in range(len(d["subject"])):
            sl = dataset.subject_slice(d, i)
            w, _ = F.windowed_features(d["pressure"][sl], d["seconds"][sl],
                                       dataset.SENSORS, window_seconds=window_seconds)
            rows.extend(w)
            subj.extend([int(d["subject"][i])] * len(w))
            if (i + 1) % 8 == 0:
                say(f"  windowed {i + 1}/48 participants, {len(rows)} windows so far")
        dfw = pd.DataFrame(rows)
        dfw["subject"] = subj
        dfw.to_csv(WINDOW_CSV, index=False)
        subj = np.asarray(subj)
    cols = [c for c in dfw.columns if "::" in c and c not in F.EXCLUDE_FROM_MODEL]
    Xw = dfw[cols].to_numpy(dtype=float)
    subj = np.asarray(subj)
    say(f"  {len(Xw)} windows, {len(cols)} features")
    lab = dict(zip(d["subject"].tolist(), d["label"].tolist()))
    yw = np.array([lab[s] for s in subj])

    tr, te = P.random_windows(subj, test_size=0.2, seed=seed)
    m = make_model("logreg")
    m.fit(Xw[tr], yw[tr])
    pw = m.predict(Xw[te])
    sw = m.predict_proba(Xw[te])[:, 1]

    out = P.metrics(yw[te], pw, sw)
    out.update({
        "arm": "window_level_random_split",
        "window_seconds": window_seconds,
        "n_windows_total": int(len(yw)),
        "n_windows_train": int(len(tr)),
        "n_windows_test": int(len(te)),
        "test_windows_whose_subject_is_also_in_training":
            P.shared_subject_fraction(subj, tr, te),
        "windows_per_subject_mean": float(len(yw) / len(d["subject"])),
    })

    # The control that isolates the split from everything else. Same windows,
    # same 115 features, same classifier. The only change is that every window
    # belonging to one participant now stays on one side of the split: train on
    # 47 people's windows, test on the 48th person's windows, 48 times.
    #
    # Scored per window, so it is directly comparable to the random-split
    # accuracy above. The gap between the two is the part of that accuracy that
    # came from recognising the walker.
    say("  control: the same windows, leave one participant out")
    gp = np.full(len(yw), -1, dtype=int)
    gs = np.full(len(yw), np.nan, dtype=float)
    for s in np.unique(subj):
        te_m = subj == s
        mg = make_model("logreg")
        mg.fit(Xw[~te_m], yw[~te_m])
        gp[te_m] = mg.predict(Xw[te_m])
        gs[te_m] = mg.predict_proba(Xw[te_m])[:, 1]
    if (gp < 0).any():
        raise ValueError("Some windows were never in a test fold.")
    grouped = P.metrics(yw, gp, gs)
    grouped.update({
        "arm": "window_level_leave_one_participant_out",
        "note": "same windows, same features, same model; only the split changes",
        "n_windows_total": int(len(yw)),
        "test_windows_whose_subject_is_also_in_training": 0.0,
    })
    out["grouped_by_participant"] = grouped
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main(rebuild_features: bool = False) -> dict:
    os.makedirs(RESULTS, exist_ok=True)
    d = dataset.load()
    df = load_feature_table(d, rebuild=rebuild_features)

    subjects = df["subject"].to_numpy()
    y = df["label"].to_numpy()
    dates = df["date"].to_numpy().astype(str)

    clin = clinical.align_to(clinical.load_clinical(), subjects)

    report = {
        "n_participants": int(len(y)),
        "class_balance": {"low_risk": int((y == 0).sum()), "high_risk": int((y == 1).sum())},
        "majority_class_accuracy": float(max((y == 0).mean(), (y == 1).mean())),
        "seed": SEED,
        "model_note": "C=1.0 fixed for every arm; no hyper-parameter search anywhere.",
    }

    # --- The two checks that constrain the whole design --------------------
    say("stage 1/4: the two checks that constrain the design")
    report["berg_circularity"] = clinical.check_berg_circularity(clin, y)
    report["day_confound"] = clinical.day_confound(dates, y)
    _save(report)

    # --- Feature sets -------------------------------------------------------
    sets = {}
    for g in ("gait", "pressure", "spectral", "cop"):
        sets[g] = group_matrix(df, {g})
    sets["all_sensor"] = group_matrix(df, {"gait", "pressure", "spectral", "cop"})
    sets["demographics"] = clinical.demographics_matrix(clin)
    sets["tugt"] = clinical.tugt_matrix(clin)
    sets["recording_day"] = clinical.day_matrix(dates)
    sets["gait_plus_demographics"] = (
        np.hstack([sets["gait"][0], sets["demographics"][0]]),
        sets["gait"][1] + sets["demographics"][1],
    )
    sets["berg_CIRCULAR"] = clinical.berg_matrix(clin)

    report["feature_set_sizes"] = {k: len(v[1]) for k, v in sets.items()}

    # --- The grid -----------------------------------------------------------
    protocols = {
        "leave_one_subject_out": lambda: P.leave_one_subject_out(len(y)),
        "leave_one_day_out": lambda: P.leave_one_day_out(dates),
        "train2020_test2021": lambda: [P.by_campaign(dates, "2020")],
    }

    say(f"stage 2/4: the grid, {len(sets)} feature sets x {len(protocols)} protocols x 2 models")
    grid = {}
    for sname, (X, cols) in sets.items():
        say(f"  {sname} ({len(cols)} features)")
        for pname, folds in protocols.items():
            for kind in ("logreg", "rf"):
                key = f"{sname} | {pname} | {kind}"
                try:
                    pred, score = run_split(
                        X, y, folds(), kind,
                        full_coverage=(pname != "train2020_test2021"))
                except Exception as e:                      # noqa: BLE001
                    grid[key] = {"error": f"{type(e).__name__}: {e}"}
                    continue
                if pname == "train2020_test2021":
                    _, te = P.by_campaign(dates, "2020")
                    m = P.metrics(y[te], pred[te], score[te])
                    m["n_train"] = int(48 - len(te))
                else:
                    m = P.metrics(y, pred, score)
                m["n_features"] = len(cols)
                grid[key] = m

    report["grid"] = grid
    _save(report)

    # --- Primary arm, declared above ---------------------------------------
    say("stage 3/4: primary arm and permutation test")
    Xp, colsp = sets["gait"]
    pred, score = run_split(Xp, y, P.leave_one_subject_out(len(y)), "logreg")
    primary = P.metrics(y, pred, score)
    primary.update({
        "arm": "PRIMARY: gait features, logistic regression, leave-one-subject-out",
        "n_features": len(colsp),
        "permutation_p_value": P.permutation_test(y, pred, n_perm=20000, seed=SEED),
        "permutation_n": 20000,
    })
    report["primary"] = primary
    _save(report)

    # --- The window-level contrast -----------------------------------------
    say("stage 4/4: the window-level contrast")
    report["window_level_contrast"] = window_level_arm(d)
    _save(report)
    say("done")
    return report


if __name__ == "__main__":
    rep = main(rebuild_features="--rebuild" in sys.argv)
    print("\n=== PRIMARY ARM ===")
    pr = rep["primary"]
    print(f"  {pr['arm']}")
    print(f"  accuracy          {P.fmt_ci(pr['correct'], pr['n'])}")
    print(f"  balanced accuracy {pr['balanced_accuracy'] * 100:.2f}%")
    print(f"  AUROC             {pr.get('auroc', float('nan')):.4f}")
    print(f"  permutation p     {pr['permutation_p_value']:.4f}")
    print(f"  majority baseline {rep['majority_class_accuracy'] * 100:.2f}%")
