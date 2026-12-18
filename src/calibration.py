"""Preprocessing calibration, written to disk so the report can quote it instead of retyping it.

Three things are settled here. The first two are decided BEFORE any model is
fitted and without reference to the labels. The third exists only to show how
much the first one is worth.

1.  THE STANCE THRESHOLD. `features.stance_mask` calls a foot loaded when its
    total load rises above `lo + STANCE_THRESHOLD_FRAC * (hi - lo)`, where lo
    and hi are that participant's own 10th and 90th percentiles of total load.
    That fraction is the only hand-set constant in the feature pipeline. It is
    swept here, and the value kept is the one whose resulting duty factor and
    double-support fraction both land inside published ranges for older adults.
    Choosing it against the labels instead would be fitting the outcome through
    a preprocessing switch, which is the kind of thing this project exists to
    catch rather than to do.

2.  A CROSS-CHECK ON STEP DETECTION. The spectral features get a dominant
    frequency from Welch's method, which never sees the step detector and does
    not depend on this threshold at all. If the stride time and the spectral
    peak disagreed by a factor, one of them would be wrong, and a sampling-rate
    error is exactly the kind of mistake that shows up that way.

3.  A SENSITIVITY ANALYSIS, reported and never used to choose. The threshold is
    fixed by criterion 1 before this runs. This block then refits the headline
    arms at every value in the sweep, so a reader can see how much of the
    result rides on that one constant instead of having to take the claim on
    trust. On 48 participants the answer is: more than is comfortable, which is
    section 8.3's argument measured rather than asserted.

WHERE THE REFERENCE RANGES COME FROM
------------------------------------
Stance phase, as a share of the gait cycle, in older adults:

  62%    Rancho Los Amigos National Rehabilitation Center norms, drawn from a
         younger and faster-walking sample (136 cm/s).
  63%    Murray et al., healthy older men.
  63.9%  Hollman, McDade and Petersen 2011, 95% CI 63.6 to 64.2, from 294
         community-dwelling adults aged 70 and over walking at a self-selected
         110 cm/s on an instrumented walkway.

Double limb support, as a share of the gait cycle:

  24%    Rancho Los Amigos norms.
  27.9%  Hollman et al. 2011, 95% CI 27.3 to 28.5.

  Hollman JH, McDade EM, Petersen RC. Normative spatiotemporal gait parameters
  in older adults. Gait Posture. 2011;34(1):111-118.
  doi:10.1016/j.gaitpost.2011.03.024

Two cautions a reader should carry. Hollman et al. state plainly that "normative
values for all of these gait cycle phases have not been established for older
adults", so these are published measurements and not a standard. And a
pressure-threshold stance detector is not the same instrument as a walkway, so
agreement to a point or two is the most this can mean. The ranges below are
therefore set to span the published values rather than to pin a target: stance
0.62 to 0.64, double support 0.24 to 0.28. The sweep is wide enough to show
that the acceptance test is discriminating rather than permissive, which is
the point of printing the failures alongside the pass.

Run it with `python src/calibration.py`. It writes `results/calibration.json`,
which `report/REPORT.md` section 5.3 quotes. It fits models in the sensitivity
block but writes nothing to `results/results.json` and changes no cached
feature matrix.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dataset
import experiment as E
import features as F
import protocol as P

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "calibration.json")

# Reference ranges for older adults, spanning the published values quoted in
# the module docstring. These are the acceptance test for the sweep, and they
# are fixed here rather than anywhere a model can see them.
DUTY_RANGE = (0.62, 0.64)
DOUBLE_SUPPORT_RANGE = (0.24, 0.28)

# Wide on purpose. A sweep that only covers the neighbourhood of the answer
# cannot show that the test rejects anything, and the two ends here are
# physiologically impossible in opposite directions.
SWEEP = (0.02, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)

# The arms refit at every threshold in the sensitivity block. The primary arm
# first, then the widest sensor set, because those are the two numbers the
# report leads with.
SENSITIVITY_ARMS = (("gait", ("gait",)), ("all_sensor", ("gait", "pressure", "spectral", "cop")))


def _frame_at(d: dict, threshold: float) -> pd.DataFrame:
    """Full per-participant feature table at one threshold, in memory only.

    Deliberately does not call `experiment.build_feature_table`, which writes
    `data/features_per_subject.csv`. A calibration run must not leave the
    cached matrix sitting at whichever threshold the sweep happened to end on.
    """
    original = F.STANCE_THRESHOLD_FRAC
    F.STANCE_THRESHOLD_FRAC = threshold
    try:
        rows = []
        for i in range(len(d["subject"])):
            sl = dataset.subject_slice(d, i)
            f = F.extract(d["pressure"][sl], d["seconds"][sl], dataset.SENSORS)
            f["subject"] = int(d["subject"][i])
            f["label"] = int(d["label"][i])
            f["date"] = str(d["date"][i])
            rows.append(f)
    finally:
        F.STANCE_THRESHOLD_FRAC = original
    df = pd.DataFrame(rows)
    return df[["subject", "label", "date"] + [c for c in df.columns if "::" in c]]


def sweep_stance_threshold(d: dict) -> list:
    """Duty factor, double support, stride time and step count at each threshold.

    Duty factor is averaged over both feet, 96 in all. Double support is already
    a bilateral quantity, one per participant. Mixing a one-foot mean with a
    two-foot one would make the two columns incomparable, which is worth saying
    because the obvious implementation does exactly that.
    """
    original = F.STANCE_THRESHOLD_FRAC
    rows = []
    try:
        for thr in SWEEP:
            F.STANCE_THRESHOLD_FRAC = thr
            duty, ds, stride, steps = [], [], [], []
            for i in range(len(d["subject"])):
                sl = dataset.subject_slice(d, i)
                g = F.gait_features(d["pressure"][sl], d["seconds"][sl])
                for side in ("L", "R"):
                    for key, acc in ((f"{side}_duty_factor", duty),
                                     (f"{side}_stride_time_mean", stride),
                                     (f"{side}_n_steps", steps)):
                        v = g.get(key, float("nan"))
                        if v == v:
                            acc.append(float(v))
                v = g.get("double_support_fraction", float("nan"))
                if v == v:
                    ds.append(float(v))
            dm, dsm = float(np.mean(duty)), float(np.mean(ds))
            rows.append({
                "threshold": thr,
                "duty_factor": dm,
                "duty_factor_n_feet": len(duty),
                "double_support_fraction": dsm,
                "double_support_n_participants": len(ds),
                "stride_time_mean": float(np.mean(stride)),
                "n_steps_mean": float(np.mean(steps)),
                "duty_in_reference_range": bool(DUTY_RANGE[0] <= dm <= DUTY_RANGE[1]),
                "double_support_in_reference_range":
                    bool(DOUBLE_SUPPORT_RANGE[0] <= dsm <= DOUBLE_SUPPORT_RANGE[1]),
            })
    finally:
        F.STANCE_THRESHOLD_FRAC = original
    return rows


def step_detector_cross_check(d: dict, subject_index: int = 0) -> dict:
    """Stride time from the step detector against the Welch dominant frequency.

    The two share no code. The step detector thresholds total load and measures
    intervals between loading onsets; the periodogram averages power spectra and
    never thresholds anything. Agreement to within about a frequency bin is the
    most this can show, and that is enough to rule out a sampling-rate error,
    which would separate the two by a factor of 2.5 on this data.

    Reported at the threshold actually in use. Stride time barely moves across
    the sweep, so this check does not discriminate between thresholds and is
    not used to choose one.
    """
    sl = dataset.subject_slice(d, subject_index)
    P_, sec = d["pressure"][sl], d["seconds"][sl]
    g = F.gait_features(P_, sec)
    sp = F.spectral_features(P_, sec)
    stride = float(np.mean([g["L_stride_time_mean"], g["R_stride_time_mean"]]))
    implied = 1.0 / stride
    peak = float(np.mean([sp["L_dom_freq"], sp["R_dom_freq"]]))
    bin_width = (F.FS / 2.0) / 128.0
    return {
        "subject_index": subject_index,
        "stance_threshold": F.STANCE_THRESHOLD_FRAC,
        "stride_time_mean_seconds": stride,
        "implied_stride_frequency_hz": implied,
        "welch_dominant_frequency_hz": peak,
        "welch_bin_width_hz": bin_width,
        "absolute_difference_hz": abs(peak - implied),
        "absolute_difference_in_bins": abs(peak - implied) / bin_width,
        "relative_difference_percent": 100.0 * abs(peak - implied) / peak,
    }


def headline_sensitivity(d: dict) -> list:
    """Refit the headline arms at every threshold in the sweep.

    REPORTED, NOT USED TO CHOOSE. The threshold is already fixed by the
    reference-range test above, which never sees a label. This block answers the
    separate question a reader is entitled to ask: if that one constant had been
    set differently, how different would the headline be? At n = 48 a single
    participant is 2.08 points, so the spread here is best read in participants.
    """
    rows = []
    for thr in SWEEP:
        df = _frame_at(d, thr)
        y = df["label"].to_numpy(dtype=int)
        folds = list(P.leave_one_subject_out(len(y)))
        row = {"threshold": thr}
        for name, groups in SENSITIVITY_ARMS:
            X, cols = E.group_matrix(df, groups)
            pred, _ = E.run_split(X, y, folds, "logreg")
            correct = int((pred == y).sum())
            row[name] = {
                "n_features": len(cols),
                "correct": correct,
                "n": int(len(y)),
                "accuracy": correct / len(y),
            }
        rows.append(row)
    return rows


def main() -> dict:
    t0 = time.time()
    d = dataset.load()

    print("sweeping the stance threshold over %d values" % len(SWEEP), flush=True)
    sweep = sweep_stance_threshold(d)
    print("refitting the headline arms at each one", flush=True)
    sensitivity = headline_sensitivity(d)

    out = {
        "stance_threshold_in_use": F.STANCE_THRESHOLD_FRAC,
        "reference_duty_factor_range": list(DUTY_RANGE),
        "reference_double_support_range": list(DOUBLE_SUPPORT_RANGE),
        "reference_sources": [
            "Hollman JH, McDade EM, Petersen RC. Normative spatiotemporal gait "
            "parameters in older adults. Gait Posture 2011;34(1):111-118. "
            "doi:10.1016/j.gaitpost.2011.03.024. Stance 63.9% (95% CI 63.6-64.2), "
            "double support 27.9% (95% CI 27.3-28.5), n=294 aged 70+.",
            "Rancho Los Amigos National Rehabilitation Center norms, as quoted by "
            "Hollman et al.: stance 62%, double support 24%, from a faster-walking "
            "sample (136 cm/s against 110 cm/s).",
            "Murray et al., healthy older men, as quoted by Hollman et al.: "
            "stance 63%, swing 37%.",
        ],
        "sweep": sweep,
        "step_detector_cross_check": step_detector_cross_check(d),
        "headline_sensitivity": sensitivity,
        "sensitivity_note":
            "Reported, not used to select. The threshold is fixed by the "
            "reference-range test, which never sees a label.",
    }
    passing = [r["threshold"] for r in sweep
               if r["duty_in_reference_range"] and r["double_support_in_reference_range"]]
    out["thresholds_passing_both_ranges"] = passing
    out["chosen_threshold_passes"] = F.STANCE_THRESHOLD_FRAC in passing

    accs = [r["gait"]["accuracy"] for r in sensitivity]
    out["sensitivity_span_primary"] = {
        "min": min(accs), "max": max(accs),
        "span_points": 100.0 * (max(accs) - min(accs)),
        "span_participants": round((max(accs) - min(accs)) * 48),
    }
    out["runtime_seconds"] = round(time.time() - t0, 1)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")

    print()
    print("stance threshold in use: %s" % out["stance_threshold_in_use"])
    print("thresholds passing both reference ranges: %s" % passing)
    print("chosen threshold passes: %s" % out["chosen_threshold_passes"])
    print()
    print("thr     duty    double support   stride   steps   duty ok  ds ok")
    for r in sweep:
        print("%.3f   %.4f   %.4f           %.4f   %5.1f   %-7s  %s"
              % (r["threshold"], r["duty_factor"], r["double_support_fraction"],
                 r["stride_time_mean"], r["n_steps_mean"],
                 "yes" if r["duty_in_reference_range"] else "no",
                 "yes" if r["double_support_in_reference_range"] else "no"))
    c = out["step_detector_cross_check"]
    print()
    print("cross-check, subject %d: stride %.4f s implies %.4f Hz; Welch peak %.4f Hz "
          "(%.2f%% apart, %.2f bins)"
          % (c["subject_index"], c["stride_time_mean_seconds"],
             c["implied_stride_frequency_hz"], c["welch_dominant_frequency_hz"],
             c["relative_difference_percent"], c["absolute_difference_in_bins"]))
    print()
    print("sensitivity of the headline arms, leave one participant out:")
    print("thr     gait (37)        all_sensor (115)")
    for r in sensitivity:
        print("%.3f   %6.2f%% (%2d/48)   %6.2f%% (%2d/48)"
              % (r["threshold"],
                 100 * r["gait"]["accuracy"], r["gait"]["correct"],
                 100 * r["all_sensor"]["accuracy"], r["all_sensor"]["correct"]))
    s = out["sensitivity_span_primary"]
    print("primary arm spans %.2f to %.2f across the sweep, %.2f points, %d participants"
          % (100 * s["min"], 100 * s["max"], s["span_points"], s["span_participants"]))
    print("\nwrote %s in %.1f s" % (os.path.normpath(OUT), out["runtime_seconds"]))
    return out


if __name__ == "__main__":
    main()
