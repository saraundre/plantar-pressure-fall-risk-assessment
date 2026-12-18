"""
Turning 16 channels of plantar pressure into one feature vector per participant.

WHY ONE VECTOR PER PARTICIPANT, AND NOT PER WINDOW
--------------------------------------------------
There are 48 participants and 179,818 samples. It is tempting to cut the
recordings into windows and treat each window as an example, because that turns
48 rows into thousands and makes every learning curve look better.

It also destroys the experiment, unless the split is by participant. Windows cut
from one continuous three-minute walk are near-duplicates of each other: the
same person, the same shoes, the same session, seconds apart. A model that has
seen half of someone's walk can recognise the other half without learning
anything about balance. The result is a number that describes the dataset's
redundancy rather than the model's ability.

This project therefore aggregates to one vector per participant before any
model sees anything, so that the unit of analysis and the unit of the split are
the same thing by construction, and cannot drift apart later.

`windowed_features` is provided anyway, for exactly one purpose: to measure how
much the window-level framing inflates the result. See `experiment.py`.

THE SAMPLING RATE IS 20 Hz
--------------------------
Measured from the files, not assumed, by `dataset.measured_sampling_rate`, and
the measured value is the `FS` constant below. Functions here take `fs` as an
argument defaulting to that constant, so a caller working at another rate must
pass it.

The measurement is kept rather than hard-coded on trust because a rate error is
invisible in the output. At `fs=50` on 20 Hz data every frequency comes out 2.5
times too high, and the numbers still look like frequencies.

GAPS
----
Two recordings (subjects 17 and 22, both high-risk) pause for over 30 seconds.
Every function here splits a recording into contiguous blocks at any gap longer
than `GAP_SECONDS` and never computes a feature across a gap. Splicing across a
pause would create an artificial step or an artificial discontinuity, and since
both affected recordings belong to the same class, that artefact would look
exactly like signal.

FEATURE GROUPS
--------------
Features are organised into named groups, because with 48 participants the
number of features is the central statistical problem and has to be controlled
and reported, not hidden.

  gait        37 features kept for modelling, 39 computed. Stride, stance and
              swing timing, their variability, left-right asymmetry, and the
              support-phase fractions. This is the PRIMARY feature set, fixed
              before any model was run. Stride-time variability is among the
              better established gait markers of fall risk, so this group is
              chosen on physiological grounds rather than by trying several
              and keeping whichever scored best.
  pressure    64 features. Per-sensor amplitude statistics, 4 for each of the
              16 sensors. Secondary: 64 features on 48 participants cannot be
              fitted honestly without selection inside the fold.
  spectral     8 features. Per-foot frequency content of the total load.
  cop          6 features. Load distribution across the sensor array. Named
              "cop" by analogy only; see the caveat on that function.

Groups are reported separately as well as together. The combined modelled set
is 115 features for 48 participants. That ratio, more features than
participants, is the central statistical constraint of this dataset and is
stated plainly in the report rather than presented as an ordinary
classification setup.

Two computed features are deliberately EXCLUDED from modelling, see
EXCLUDE_FROM_MODEL below.
"""

from __future__ import annotations

import numpy as np
from scipy import signal, stats

FS = 20.0            # Hz, measured. See dataset.measured_sampling_rate.
GAP_SECONDS = 0.5    # a jump larger than this ends a contiguous block
MIN_BLOCK_SECONDS = 5.0

# Where to put the stance/swing threshold, as a fraction of each participant's
# own 10th-to-90th percentile range of total load.
#
# This number is CALIBRATED AGAINST PUBLISHED GAIT PHYSIOLOGY, NOT AGAINST THE
# LABELS, which matters because tuning it against the labels would be fitting
# the outcome through a preprocessing choice.
#
# Published stance-phase shares of the gait cycle in older adults: 62% (Rancho
# Los Amigos norms, faster walkers), 63% (Murray et al., older men), and 63.9%
# with a 95% CI of 63.6 to 64.2 (Hollman, McDade and Petersen 2011, n = 294,
# aged 70+). Published double limb support: 24% (Rancho Los Amigos) and 27.9%,
# CI 27.3 to 28.5 (Hollman et al.). The acceptance test spans those published
# values: duty factor in 0.62 to 0.64, double support in 0.24 to 0.28. Sweeping
# this threshold gives, with both headline arms refit at each value:
#
#      threshold   duty factor   double support   steps     gait   all_sensor
#      0.020        0.7893          0.5786        164.1    23/48   23/48
#      0.050        0.6818          0.3637        168.2    25/48   32/48
#      0.075        0.6467          0.2936        162.7    31/48   33/48
#      0.100        0.6297          0.2596        159.4    32/48   36/48
#      0.125        0.6187          0.2376        157.8    31/48   37/48
#      0.150        0.6106          0.2217        157.2    32/48   32/48
#      0.200        0.5964          0.1935        157.2    31/48   35/48
#      0.250        0.5830          0.1668        157.3    30/48   34/48
#      0.300        0.5686          0.1385        157.4    30/48   33/48
#      0.400        0.5386          0.0834        157.6    25/48   33/48
#      0.500        0.5062          0.0380        159.2    30/48   31/48
#
# ONE VALUE PASSES BOTH REFERENCE RANGES: 0.10. The two ends of the sweep are
# physiologically impossible in opposite directions. At 0.02 double support
# reads 57.9% of the cycle, which would mean both feet are on the ground for
# most of the walk; at 0.50 it reads 3.8%, which would mean they are almost
# never both down. Neither is a human gait, so the test rejects rather than
# merely ratifies.
#
# WHAT THIS CHOICE IS WORTH, which the last two columns say and which is the
# easiest thing here to get wrong: the primary arm moves from 47.92% to 66.67%
# across the sweep, 18.75 points, 9 participants. Stance time, swing time, duty
# factor and the support fractions are all in the gait group and all depend on
# this threshold, so the primary feature set is NOT insensitive to it. What is
# stable, across the plausible middle of the range from 0.10 to 0.30, is step
# DETECTION: mean stride time stays within 1.1616 to 1.1739 s and the step
# count within 157.2 and 159.4. Outside that middle the detector itself starts
# to break, finding 168.2 steps at 0.05 against 159.4 at 0.10.
#
# `src/calibration.py` computes all of this and writes it to
# `results/calibration.json`, so the table above and the report's copy of it
# come from the same run rather than from anyone's memory.
STANCE_THRESHOLD_FRAC = 0.10

# Computed and reported, but never given to a model.
#
# L_n_steps and R_n_steps count how many strides the recording contains, which
# is mostly a statement about how long the recording is. Recording length is a
# property of the session, not of the walker, so a model allowed to use it would
# be reading the data-collection process.
#
# It was checked rather than assumed: recording length has an AUROC of 0.547
# against the label (Mann-Whitney p = 0.58), so in this dataset it carries
# essentially nothing and excluding it changes no result. It is excluded anyway,
# because the argument for excluding it does not depend on how the check came
# out, and a reader should not have to trust that it came out well.
EXCLUDE_FROM_MODEL = ("gait::L_n_steps", "gait::R_n_steps")


# ----------------------------------------------------------------------------
# Contiguous blocks
# ----------------------------------------------------------------------------

def contiguous_blocks(seconds: np.ndarray, gap: float = GAP_SECONDS,
                      min_seconds: float = MIN_BLOCK_SECONDS):
    """Index ranges over which the recording is uninterrupted.

    Returns a list of (start, stop) index pairs. Blocks shorter than
    `min_seconds` are dropped: a two-second fragment cannot support a stride
    measurement, and including it would add noise labelled as data.
    """
    breaks = np.where(np.diff(seconds) > gap)[0] + 1
    edges = [0, *breaks.tolist(), len(seconds)]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if (b - a) >= min_seconds * FS:
            out.append((int(a), int(b)))
    return out


# ----------------------------------------------------------------------------
# Gait segmentation
# ----------------------------------------------------------------------------

def stance_mask(total_load: np.ndarray) -> np.ndarray:
    """True where the foot is loaded.

    The threshold is relative, not absolute. In swing the total load does not
    fall to zero: it settles to a baseline of roughly 4 to 8 units, because the
    sensors stay in contact with the shoe. An absolute threshold near zero would
    therefore mark the whole recording as stance, and a threshold tuned to one
    participant would not transfer to another who laces their shoes differently.

    So the threshold is set at STANCE_THRESHOLD_FRAC of the way up that
    participant's own 10th-to-90th percentile range of total load. Percentiles
    rather than min and max, so that one spike or one dropout does not move it.
    See the comment on STANCE_THRESHOLD_FRAC for how that fraction was chosen
    and what it does and does not affect.
    """
    lo, hi = np.percentile(total_load, [10, 90])
    if hi - lo < 1e-9:
        return np.zeros(len(total_load), dtype=bool)
    return total_load > (lo + STANCE_THRESHOLD_FRAC * (hi - lo))


def _runs(mask: np.ndarray):
    """(start, stop) index pairs for each run of True in a boolean array."""
    if not mask.any():
        return []
    d = np.diff(mask.astype(np.int8))
    starts = (np.where(d == 1)[0] + 1).tolist()
    stops = (np.where(d == -1)[0] + 1).tolist()
    if mask[0]:
        starts = [0] + starts
    if mask[-1]:
        stops = stops + [len(mask)]
    return list(zip(starts, stops))


def _cv(x: np.ndarray) -> float:
    """Coefficient of variation: SD divided by mean.

    This is the quantity of interest for stride timing. Absolute stride-time SD
    scales with how fast someone walks, so a slow steady walker and a fast
    erratic one can share an SD. Dividing by the mean removes that, which is why
    gait-variability work reports CV rather than SD.
    """
    x = np.asarray(x, dtype=float)
    if len(x) < 2 or np.mean(x) <= 0:
        return np.nan
    return float(np.std(x, ddof=1) / np.mean(x))


def _stats(x, prefix: str) -> dict:
    """mean, SD and CV of a list of per-step measurements."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return {f"{prefix}_mean": np.nan, f"{prefix}_sd": np.nan, f"{prefix}_cv": np.nan}
    return {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_sd": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
        f"{prefix}_cv": _cv(x),
    }


def foot_gait(total_load: np.ndarray, blocks, fs: float = FS) -> dict:
    """Timing features for one foot, pooled across contiguous blocks.

    Steps are collected per block and pooled afterwards, so that no stride is
    ever measured across a recording gap.
    """
    stance, swing, stride, peaks = [], [], [], []
    n_stance_samples = 0
    n_total_samples = 0

    for a, b in blocks:
        seg = total_load[a:b]
        m = stance_mask(seg)
        n_stance_samples += int(m.sum())
        n_total_samples += len(seg)
        runs = _runs(m)
        # Drop the first and last run of each block: they are usually truncated
        # by the block boundary and would read as impossibly short steps.
        if len(runs) > 2:
            runs = runs[1:-1]
        else:
            runs = []
        for s0, s1 in runs:
            stance.append((s1 - s0) / fs)
            peaks.append(float(seg[s0:s1].max()))
        for (s0, s1), (t0, _) in zip(runs[:-1], runs[1:]):
            swing.append((t0 - s1) / fs)
            stride.append((t0 - s0) / fs)

    out = {}
    out.update(_stats(stride, "stride_time"))
    out.update(_stats(stance, "stance_time"))
    out.update(_stats(swing, "swing_time"))
    out.update(_stats(peaks, "peak_load"))
    out["duty_factor"] = (n_stance_samples / n_total_samples) if n_total_samples else np.nan
    # NOTE ON THE NAME: this counts STRIDES FOR ONE FOOT per minute, not steps.
    # A stride is one full cycle of that foot; a step is one of the two
    # half-cycles. Whole-body cadence in steps per minute is about twice this.
    # The earlier name "cadence_steps_per_min" was wrong by that factor of two.
    out["stride_rate_per_min"] = (len(stride) / (n_total_samples / fs) * 60.0
                                    if n_total_samples else np.nan)
    out["n_steps"] = float(len(stride))
    return out


def _si(left: float, right: float) -> float:
    """Symmetry index, as used in the gait literature.

    2 * (L - R) / (L + R), as a percentage. Zero means symmetric; the sign says
    which side carries more. The denominator is the sum rather than one side, so
    that the measure does not change if you relabel which foot is which.
    """
    if not np.isfinite(left) or not np.isfinite(right) or (left + right) == 0:
        return np.nan
    return float(200.0 * (left - right) / (left + right))


def gait_features(P: np.ndarray, seconds: np.ndarray, fs: float = FS) -> dict:
    """The PRIMARY feature group: 39 gait-timing and asymmetry features.

    Two of the 39, `L_n_steps` and `R_n_steps`, are computed and reported but
    never modelled, for the reason in EXCLUDE_FROM_MODEL below, which leaves 37
    in the primary arm. Keys here are unprefixed; `extract` adds the `gait::`
    prefix.
    """
    blocks = contiguous_blocks(seconds)
    L = P[:, :8].sum(axis=1)
    R = P[:, 8:].sum(axis=1)

    gl = foot_gait(L, blocks, fs)
    gr = foot_gait(R, blocks, fs)

    f = {}
    for k, v in gl.items():
        f[f"L_{k}"] = v
    for k, v in gr.items():
        f[f"R_{k}"] = v

    # Bilateral asymmetry. These are the features that need both feet, and the
    # reason the left and right blocks above are not simply averaged.
    for k in ("stride_time_mean", "stance_time_mean", "swing_time_mean",
              "peak_load_mean", "duty_factor"):
        f[f"SI_{k}"] = _si(gl[k], gr[k])
    # Asymmetry of variability, not just of the mean: an unsteady leg shows up
    # here even when its average timing matches the other side.
    f["SI_stride_time_cv"] = _si(gl["stride_time_cv"], gr["stride_time_cv"])

    # Double support: both feet loaded at once. It lengthens when people are
    # unsure of their balance, which makes it a natural candidate here.
    both = np.zeros(len(P), dtype=bool)
    either = np.zeros(len(P), dtype=bool)
    covered = 0
    for a, b in blocks:
        ml = stance_mask(L[a:b])
        mr = stance_mask(R[a:b])
        both[a:b] = ml & mr
        either[a:b] = ml | mr
        covered += b - a
    f["double_support_fraction"] = float(both.sum() / covered) if covered else np.nan
    f["single_support_fraction"] = (float((either & ~both).sum() / covered)
                                    if covered else np.nan)
    f["no_support_fraction"] = float((~either).sum() / covered) if covered else np.nan
    return f


# ----------------------------------------------------------------------------
# Per-sensor amplitude
# ----------------------------------------------------------------------------

def pressure_features(P: np.ndarray, seconds: np.ndarray, sensors) -> dict:
    """64 features: 4 amplitude statistics for each of the 16 sensors.

    `peak` is peak plantar pressure (PPP), the most commonly reported
    plantar-pressure quantity. `contact` is the fraction of the recording during
    which that single sensor is loaded above its own midpoint, which stands in
    for how much of the gait cycle that part of the foot bears weight.

    Units are not documented anywhere upstream: the repository has no README and
    the values run from 0 to about 31. They are treated as arbitrary units on a
    common scale, which is all any of these features require.
    """
    blocks = contiguous_blocks(seconds)
    keep = np.zeros(len(P), dtype=bool)
    for a, b in blocks:
        keep[a:b] = True
    X = P[keep]

    f = {}
    for j, name in enumerate(sensors):
        col = X[:, j]
        lo, hi = np.percentile(col, [10, 90])
        f[f"{name}_mean"] = float(col.mean())
        f[f"{name}_sd"] = float(col.std(ddof=1))
        f[f"{name}_peak"] = float(np.percentile(col, 95))
        f[f"{name}_contact"] = float((col > (lo + STANCE_THRESHOLD_FRAC * (hi - lo))).mean())
    return f


# ----------------------------------------------------------------------------
# Spectral
# ----------------------------------------------------------------------------

def spectral_features(P: np.ndarray, seconds: np.ndarray, fs: float = FS) -> dict:
    """8 features: frequency content of each foot's total load.

    fs is 20 Hz, so the Nyquist limit is 10 Hz. Walking cadence sits near
    0.8 to 1.2 Hz, comfortably resolved. `gait_band_ratio` is the share of
    spectral power between 0.5 and 3 Hz, that is, the share of the signal's
    energy that is stepping rather than drift or noise.

    Welch's method with a 256-sample segment gives 12.8 seconds per segment,
    which is about ten strides: long enough for a stable estimate at the cadence
    peak and short enough that a three-minute walk yields several segments to
    average.
    """
    f = {}
    for side, cols in (("L", slice(0, 8)), ("R", slice(8, 16))):
        total = P[:, cols].sum(axis=1)
        # A block must be long enough for a meaningful periodogram. 64 samples
        # at 20 Hz is 3.2 seconds, which resolves down to about 0.3 Hz and so
        # still contains the 0.8 to 1.2 Hz cadence peak. The bound used to be
        # 256 samples, which silently returned NaN for every window shorter
        # than 12.8 s and would have made the whole spectral group vanish from
        # the 10-second-window arm without any error being raised.
        MIN_PSD_SAMPLES = 64
        segs = []
        for a, b in contiguous_blocks(seconds):
            if b - a >= MIN_PSD_SAMPLES:
                segs.append(total[a:b])
        if not segs:
            for k in ("dom_freq", "spec_entropy", "gait_band_ratio", "total_power"):
                f[f"{side}_{k}"] = np.nan
            continue
        # Average the periodograms across blocks, weighted by block length,
        # rather than concatenating the blocks (which would inject a step
        # discontinuity at each join).
        psds, weights = [], []
        for s in segs:
            fr, px = signal.welch(s - s.mean(), fs=fs, nperseg=min(256, len(s)))
            psds.append(np.interp(np.linspace(0, fs / 2, 129), fr, px))
            weights.append(len(s))
        freqs = np.linspace(0, fs / 2, 129)
        psd = np.average(np.array(psds), axis=0, weights=weights)
        p = psd / psd.sum() if psd.sum() > 0 else psd
        band = (freqs >= 0.5) & (freqs <= 3.0)
        f[f"{side}_dom_freq"] = float(freqs[np.argmax(psd)])
        f[f"{side}_spec_entropy"] = float(stats.entropy(p + 1e-12))
        f[f"{side}_gait_band_ratio"] = float(psd[band].sum() / psd.sum()) if psd.sum() else np.nan
        f[f"{side}_total_power"] = float(psd.sum())
    return f


# ----------------------------------------------------------------------------
# Load distribution
# ----------------------------------------------------------------------------

def cop_features(P: np.ndarray, seconds: np.ndarray) -> dict:
    """6 features describing how load is spread across the sensor array.

    CAVEAT, and it is the reason this group is small and kept separate.

    A true centre-of-pressure trajectory needs the physical coordinates of each
    sensor. This dataset does not document them. The upstream repository has no
    README, and the channels are named only L1..L8 and R1..R8. A related study
    using the same insole design places eight sensors at the hallux, the
    metatarsal heads, the midfoot and the heel, but that is a different study,
    and mapping those positions onto this channel order would be a guess.

    So nothing here assumes an ordering or a geometry. These features describe
    the distribution of load across the eight channels of each foot as an
    unordered set: how concentrated it is, how it is split between feet, and how
    much the concentration varies over time. Index-weighted "anterior-posterior"
    style measures are deliberately not computed, because their meaning would
    depend entirely on the undocumented channel order.
    """
    blocks = contiguous_blocks(seconds)
    keep = np.zeros(len(P), dtype=bool)
    for a, b in blocks:
        keep[a:b] = True
    X = P[keep]

    f = {}
    for side, cols in (("L", slice(0, 8)), ("R", slice(8, 16))):
        S = X[:, cols]
        tot = S.sum(axis=1)
        on = tot > 0
        # Share of each foot's load on its single most-loaded sensor, averaged
        # over time. Higher means load is concentrated on a smaller area.
        share = np.zeros(len(S))
        share[on] = S[on].max(axis=1) / tot[on]
        f[f"{side}_load_concentration"] = float(share[on].mean()) if on.any() else np.nan
        # How many sensors are effectively carrying load, via the exponential of
        # the entropy of the load distribution. Runs from 1 (all on one sensor)
        # to 8 (spread evenly).
        p = np.zeros_like(S)
        p[on] = S[on] / tot[on][:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
        f[f"{side}_effective_sensors"] = float(np.exp(ent[on]).mean()) if on.any() else np.nan
        f[f"{side}_concentration_sd"] = float(share[on].std(ddof=1)) if on.sum() > 1 else np.nan

    return f


# ----------------------------------------------------------------------------
# Assembly
# ----------------------------------------------------------------------------

GROUPS = {
    "gait": gait_features,
    "pressure": None,      # needs the sensor names, handled in `extract`
    "spectral": spectral_features,
    "cop": cop_features,
}


def model_features(all_features: dict) -> dict:
    """Drop the diagnostic-only keys. Use this before fitting anything."""
    return {k: v for k, v in all_features.items() if k not in EXCLUDE_FROM_MODEL}


def extract(P: np.ndarray, seconds: np.ndarray, sensors, groups=None) -> dict:
    """All features for one recording, as a flat dict.

    Keys are prefixed with their group name, so that a later stage can select a
    group without needing a separate manifest that could drift out of step with
    the code.
    """
    groups = groups or list(GROUPS)
    out = {}
    if "gait" in groups:
        out.update({f"gait::{k}": v for k, v in gait_features(P, seconds).items()})
    if "pressure" in groups:
        out.update({f"pressure::{k}": v for k, v in pressure_features(P, seconds, sensors).items()})
    if "spectral" in groups:
        out.update({f"spectral::{k}": v for k, v in spectral_features(P, seconds).items()})
    if "cop" in groups:
        out.update({f"cop::{k}": v for k, v in cop_features(P, seconds).items()})
    return out


def windowed_features(P: np.ndarray, seconds: np.ndarray, sensors,
                      window_seconds: float = 10.0, overlap: float = 0.5):
    """Features for fixed windows, used ONLY to quantify window-level inflation.

    Windows never cross a gap. Returns (list_of_dicts, n_windows).

    This exists so the report can state, with a number from this data rather
    than from an argument, how much a window-level split flatters the result.
    It is not used for any headline figure.
    """
    step = int(window_seconds * FS * (1 - overlap))
    size = int(window_seconds * FS)
    rows = []
    for a, b in contiguous_blocks(seconds):
        for s in range(a, b - size + 1, step):
            e = s + size
            rows.append(extract(P[s:e], seconds[s:e], sensors,
                                groups=["gait", "pressure", "spectral", "cop"]))
    return rows, len(rows)
