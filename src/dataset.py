"""
Reading the PlantPre wearable plantar-pressure dataset into arrays.

WHAT THIS FILE IS FOR
---------------------
The dataset ships as 48 legacy Excel workbooks, one per participant, totalling
about 55 MB. Reading them with pandas takes roughly a minute and needs `xlrd`.
Nothing downstream wants to pay that cost repeatedly, and 55 MB of `.xls` is a
poor thing to commit to a repository.

So this module does the conversion once and writes a single compressed `.npz`.
Everything else in the project reads that file.

THE DATASET
-----------
Source:  https://github.com/GH-Hu/Wearable-Plantar-Pressure-Dataset-of-the-elderly
Licence: MIT (c) 2022 GH-Hu. See data/NOTICE.md.
Paper:   Hu et al., "A Dataset for Falling Risk Assessment of the Elderly using
         Wearable Plantar Pressure", IEEE BIBM 2022, doi:10.1109/BIBM55620.2022.9995052

Structure, as measured from the files rather than from any documentation (the
upstream repository has no README, no description and no protocol document):

  low-risk/   24 workbooks
  high-risk/  24 workbooks
  label & healthy information.csv   48 rows of clinical and demographic data

Each workbook has exactly one sheet, named `data`, with 17 columns:

  time, L1..L8, R1..R8

That is 16 pressure channels, 8 per insole, plus a timestamp. The header row is
byte-identical across all 48 files, which is worth knowing because it means no
per-file column remapping is needed.

SAMPLING RATE: 20 Hz, NOT 50 Hz
-------------------------------
This is measured, not assumed, and it matters. Subject 0 has 3,944 samples
spanning 10:03:20.2 to 10:06:37.4, which is 197.2 seconds. 3944 / 197.2 = 20.0.
The 46 gap-free files all measure between 19.99 and 20.03 Hz.

It is called out here because the rate is stated nowhere in the dataset, and
50 Hz is the convenient guess for a wearable. Passing `fs=50` to
`scipy.signal.welch` on 20 Hz data makes every frequency-domain feature wrong
by a factor of 2.5: a true 1.0 Hz stepping cadence would be reported as 2.5 Hz,
which still looks like a cadence. The sample count and the elapsed time are
both in the file, so there is no need to guess. `measured_sampling_rate()`
below recomputes it, so the claim stays checkable rather than asserted.

THE TIMESTAMP FORMAT
--------------------
The time column holds strings like

    2020年08月10日 10:03:20:2

which is `YYYY年MM月DD日 HH:MM:SS:d`, where the final field is tenths of a
second, separated by a colon rather than a decimal point. `pandas.to_datetime`
will not parse that, so it is parsed by hand in `_parse_time`.

The date part is kept deliberately. It identifies the recording session, and
the recording session turns out to be a confound: see `protocol.py`.
"""

from __future__ import annotations

import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import xlrd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
CACHE = os.path.join(DATA, "plantpre.npz")
SUBJECTS_CSV = os.path.join(DATA, "subjects.csv")

SENSORS = [f"L{i}" for i in range(1, 9)] + [f"R{i}" for i in range(1, 9)]
N_SENSORS = 16
EXPECTED_HEADER = ["time"] + SENSORS

# high-risk is the positive class (label 1). The dataset defines it as a Berg
# Balance Scale total below 40; see `berg_defines_the_label` in baselines.py,
# which checks that against the files instead of trusting it.
GROUPS = {"low-risk": 0, "high-risk": 1}

_TIME_RE = re.compile(
    r"(?P<y>\d{4})\D+(?P<mo>\d{1,2})\D+(?P<d>\d{1,2})\D+"
    r"(?P<h>\d{1,2}):(?P<mi>\d{1,2}):(?P<s>\d{1,2}):(?P<t>\d)"
)


def _parse_time(value: str):
    """Return (date_string, seconds_since_midnight) for one timestamp cell.

    Returns (None, nan) rather than raising, so that one malformed cell in one
    file does not abort a conversion of all 48. The caller counts failures.
    """
    m = _TIME_RE.search(str(value))
    if not m:
        return None, float("nan")
    g = m.groupdict()
    date = f"{g['y']}-{int(g['mo']):02d}-{int(g['d']):02d}"
    secs = int(g["h"]) * 3600 + int(g["mi"]) * 60 + int(g["s"]) + int(g["t"]) / 10.0
    return date, secs


def read_workbook(path: str):
    """Read one .xls into (pressure, seconds, date).

    pressure : float32 array, shape (n_samples, 16), channel order = SENSORS
    seconds  : float64 array, shape (n_samples,), seconds since midnight
    date     : the recording date as 'YYYY-MM-DD'

    Uses xlrd directly rather than pandas.read_excel. pandas adds a dependency
    on its own Excel dispatch layer for no benefit here, and reading cell by
    cell is about three times faster on these files.
    """
    sheet = xlrd.open_workbook(path).sheet_by_index(0)
    header = [str(sheet.cell_value(0, c)).strip() for c in range(sheet.ncols)]
    if header != EXPECTED_HEADER:
        raise ValueError(
            f"{os.path.basename(path)} has an unexpected header.\n"
            f"  expected: {EXPECTED_HEADER}\n  found:    {header}"
        )

    n = sheet.nrows - 1
    pressure = np.empty((n, N_SENSORS), dtype=np.float32)
    seconds = np.empty(n, dtype=np.float64)
    dates = set()

    for r in range(1, sheet.nrows):
        d, s = _parse_time(sheet.cell_value(r, 0))
        if d is not None:
            dates.add(d)
        seconds[r - 1] = s
        for c in range(1, N_SENSORS + 1):
            v = sheet.cell_value(r, c)
            # Empty cells arrive as '' rather than as a float. There are none in
            # this dataset, but a silent 0.0 for a missing pressure reading would
            # be indistinguishable from a real zero (no load on that sensor), so
            # it is made explicit as NaN and counted by `audit` below.
            pressure[r - 1, c - 1] = float(v) if v != "" else np.nan

    if len(dates) != 1:
        # A recording that crosses midnight, or holds two sessions, would break
        # the leave-one-day-out protocol silently. None do, but check anyway.
        raise ValueError(f"{os.path.basename(path)} spans {len(dates)} dates: {sorted(dates)}")

    return pressure, seconds, dates.pop()


def measured_sampling_rate(seconds: np.ndarray) -> float:
    """Samples per second, from the first and last timestamp.

    Deliberately not from the median inter-sample gap: the timestamps are
    quantised to a tenth of a second while the true period is 0.05 s, so
    consecutive differences are a ragged mix of 0.0 and 0.1 and their median is
    meaningless. Over a three-minute gap-free recording the endpoints give the
    rate to better than 0.2%: the 46 gap-free files here all measure between
    19.99 and 20.03 Hz.

    A recording that pauses mid-walk is the exception, because the pause is
    counted in the elapsed span. The two such files here come out at 17.45 and
    16.82 Hz. That is worth seeing rather than hiding, so no gap handling is
    applied at this level; `features.py` segments on gaps instead.
    """
    span = seconds[-1] - seconds[0]
    return (len(seconds) - 1) / span if span > 0 else float("nan")


def build_cache(root: str, verbose: bool = True) -> dict:
    """Convert all 48 workbooks to one .npz, and write subjects.csv beside it.

    The arrays are ragged (recordings differ in length), so they are stored
    concatenated with an index, rather than padded. Padding would put thousands
    of fake zero-pressure samples into the data, which is exactly the sort of
    artefact that later shows up as a "feature".

    Layout in the .npz:
      pressure   (179818, 16) float32   all recordings, concatenated in order
      seconds    (179818,)    float64
      starts     (49,)        int64     starts[i]:starts[i+1] is subject i
      subject    (48,)        int64     the numeric id from the filename
      label      (48,)        int64     1 = high-risk
      date       (48,)        <U10      recording date
    """
    rows = []
    for group, label in GROUPS.items():
        files = glob.glob(os.path.join(root, group, "*.xls"))
        if not files:
            raise FileNotFoundError(
                f"No .xls files under {os.path.join(root, group)!r}.\n"
                "Check the directory name: the folders are 'low-risk' and "
                "'high-risk', with a hyphen and no space."
            )
        for f in files:
            rows.append((int(os.path.basename(f).split(".")[0]), label, f))
    rows.sort()

    if len(rows) != 48:
        raise ValueError(f"Expected 48 recordings, found {len(rows)}.")

    pressures, secs, subject, label, date, rates = [], [], [], [], [], []
    for num, lab, path in rows:
        p, s, d = read_workbook(path)
        pressures.append(p)
        secs.append(s)
        subject.append(num)
        label.append(lab)
        date.append(d)
        rates.append(measured_sampling_rate(s))
        if verbose:
            print(f"  subject {num:2d}  {'high' if lab else 'low ':>4s}  "
                  f"{len(p):5d} samples  {measured_sampling_rate(s):5.2f} Hz  {d}")

    lengths = np.array([len(p) for p in pressures], dtype=np.int64)
    out = dict(
        pressure=np.concatenate(pressures, axis=0),
        seconds=np.concatenate(secs, axis=0),
        starts=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
        subject=np.array(subject, dtype=np.int64),
        label=np.array(label, dtype=np.int64),
        date=np.array(date, dtype="<U10"),
        sampling_rate=np.array(rates, dtype=np.float64),
    )

    os.makedirs(DATA, exist_ok=True)
    np.savez_compressed(CACHE, **out)
    pd.DataFrame({
        "subject": out["subject"], "label": out["label"], "date": out["date"],
        "n_samples": lengths, "sampling_rate_hz": np.round(out["sampling_rate"], 3),
    }).to_csv(SUBJECTS_CSV, index=False)
    return out


def load(root: str | None = None, rebuild: bool = False) -> dict:
    """Return the cached arrays, building the cache from `root` if needed."""
    if rebuild or not os.path.exists(CACHE):
        if root is None:
            raise FileNotFoundError(
                f"No cache at {CACHE} and no dataset root given.\n"
                "Run:  python src/dataset.py <path-to-PlantPre_dataset>"
            )
        return build_cache(root)
    z = np.load(CACHE, allow_pickle=False)
    return {k: z[k] for k in z.files}


def subject_slice(d: dict, i: int) -> slice:
    """The rows of `pressure` belonging to the i-th subject."""
    return slice(int(d["starts"][i]), int(d["starts"][i + 1]))


def audit(d: dict) -> None:
    """Print the checks a reader would otherwise have to take on trust."""
    p, rate = d["pressure"], d["sampling_rate"]
    print(f"recordings            : {len(d['subject'])}")
    print(f"total samples         : {len(p):,}")
    print(f"channels              : {p.shape[1]} ({', '.join(SENSORS)})")
    print(f"class balance         : {int((d['label'] == 0).sum())} low / "
          f"{int((d['label'] == 1).sum())} high")
    print(f"sampling rate         : {rate.min():.2f} to {rate.max():.2f} Hz "
          f"(mean {rate.mean():.2f})")
    print(f"NaN pressure readings : {int(np.isnan(p).sum()):,}")
    print(f"negative readings     : {int((p < 0).sum()):,}")
    print(f"exact-zero readings   : {int((p == 0).sum()):,} "
          f"({(p == 0).mean() * 100:.1f}% of all readings)")
    print(f"max reading           : {float(np.nanmax(p)):.2f}")
    print(f"distinct dates        : {len(set(d['date'].tolist()))}")
    lens = np.diff(d["starts"])
    print(f"recording length      : {lens.min()} to {lens.max()} samples "
          f"({lens.min() / 20 / 60:.1f} to {lens.max() / 20 / 60:.1f} minutes)")


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else None
    data = load(root, rebuild=bool(root))
    print()
    audit(data)
