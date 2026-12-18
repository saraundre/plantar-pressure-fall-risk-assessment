"""Check that every result number in the prose is one this code actually produced.

WHY THIS EXISTS
---------------
`README.md` and the report and guide in `docs/` quote accuracies, intervals, AUROCs, counts
and p-values in running text. Prose drifts: a number gets edited, an experiment
gets re-run, and the sentence keeps the old value while looking exactly as
authoritative as it did before. Nothing in a normal test suite catches that,
because the prose is not code and the number is not wrong in any way a reader
can see.

So this script reads `results/results.json` and `results/calibration.json`,
renders every value in them the way the documents write numbers, then scans the
documents for number-shaped tokens and reports any it cannot account for.

HOW TO READ ITS OUTPUT
----------------------
Three outcomes per token:

  MATCHED   the token equals a value this pipeline computed. Nothing to do.
  ALLOWED   the token is in ALLOWED below, with a reason. These are the numbers
            that correctly do not come from results.json: sample counts, the
            literature values in section 5.3, section numbers, years, physical
            constants of the recording setup, and figures quoted from outside
            sources. Every entry carries its justification inline.
  UNMATCHED a number this script cannot source. Each one is either a stale
            value in the prose or a real number that belongs in ALLOWED with a
            reason. Both need a human; neither should be silenced by widening
            the regex.

A non-zero exit means at least one UNMATCHED token. Run it after any re-run and
before publishing anything.

It also checks a second thing, because the first is weaker than it looks. Every
accuracy in these documents is written as a percentage beside the count it came
from, "75.00% (36/48)". Those two have to agree, and if one is updated after a
re-run while the other is not, both halves are still real values from somewhere
in the results and the matching check above passes. So each such pair is
checked against itself.

WHAT IT DOES NOT DO
-------------------
It checks that a number exists in the results and that a percentage agrees with
its own count. It does not check that either is the right number for the
sentence it sits in. "The gait arm scores 83.33% (40/48)" would pass both
checks: the values are real and they agree with each other, they are just the
stopwatch arm's. Pairing a value to the right claim is a reading job, and the
only guard against it is that the tables are generated rather than typed.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
# The learner's guide in docs/ quotes the same results, so it is checked too.
#
# This list is built to FAIL CLOSED. The README and the report are named outright, so a missing
# one raises FileNotFoundError rather than quietly shrinking the check. The guide is found by
# glob, which needs two guards: glob.escape, because a repository checked out under a path
# containing [ or ] makes an unescaped pattern match nothing, and an emptiness check, because a
# glob that finds nothing would otherwise report "0 unaccounted for" over the files it did not
# read. A checker that passes by not looking is worse than no checker.
README = os.path.join(ROOT, "README.md")
REPORT = os.path.join(ROOT, "docs", "REPORT.md")
_guide = sorted(
    g for g in glob.glob(os.path.join(glob.escape(os.path.join(ROOT, "docs")), "*.md"))
    if os.path.abspath(g) != os.path.abspath(REPORT)
)
if not _guide:
    raise SystemExit(
        "check_numbers: no guide chapters found under docs/. Refusing to report a pass over "
        "files that were never read."
    )
DOCS = (README, REPORT) + tuple(_guide)

# Numbers that are correctly not in results.json, each with the reason it is
# here. A reader who doubts one can check it against the source named.
ALLOWED = {
    # The dataset, as counted by src/dataset.py's audit and recorded in
    # data/NOTICE.md.
    "48": "participants", "24": "per class, and the Rancho Los Amigos double-support figure",
    "16": "sensors", "8": "sensors per foot, and spectral feature count",
    "20": "the sampling rate in Hz, and the low end of the high-risk Berg range",
    "179,818": "total samples", "2,171": "shortest recording in samples",
    "6,028": "longest recording in samples", "3,944": "subject 0 samples",
    "197.2": "subject 0 span in seconds", "31.25": "maximum pressure value",
    "39": "clinical table columns, and the high end of the high-risk Berg range",
    "2": "treatment flags", "14": "Berg items",
    "9": "recording days", "56": "Berg maximum", "40": "Berg cutoff",
    "32.3": "subject 17 gap in seconds",
    "36.1": "subject 22 gap in seconds",
    "17.45": "subject 17 apparent rate", "16.82": "subject 22 apparent rate",
    "19.99": "lowest measured gap-free rate", "20.03": "highest measured gap-free rate",
    "46": "gap-free recordings", "3.3": "percent exact zeros",
    "0.547": "recording-length AUROC, from src/dataset.py",
    "0.58": "recording-length Mann-Whitney p, from src/dataset.py",
    "1.8": "shortest recording in minutes", "5.0": "longest recording in minutes",
    "26": "participants in the 2020 training half",
    "22": "participants in the 2021 test half",
    "11": "high-risk in 2020", "13": "high-risk in 2021",
    "8.8": "TUGT low-risk minimum in seconds",
    "19.5": "TUGT low-risk maximum", "12.0": "TUGT high-risk minimum",
    "50.4": "TUGT high-risk maximum",
    "85.42": "best single TUGT threshold in sample, from src/clinical.py",
    # Feature counts, from results.json feature_set_sizes but also written as
    # bare counts in prose.
    "117": "features computed", "115": "features modelled", "37": "gait features",
    "6": "cop features",
    "1": "the TUGT feature",
    "4": "feature groups, and the top score of one Berg item (docs/01)",
    # The window arm's geometry, from src/features.py.
    "1,724": "windows",
    "36": "windows per participant rounded, and the Hollman swing percentage",
    "29": "training windows per participant under an 80/20 draw",
    "10": "comorbidity flags, and the window length in seconds",
    "5": "demographic features, and the window step in seconds",
    "50": "percent window overlap, and the balanced floor",
    "345": "test windows", "1,379": "training windows",
    "80": "the train share of the random window split",
    # Physiology quoted from the literature in section 5.3. Sources are named
    # in src/calibration.py's docstring.
    "62": "Rancho Los Amigos stance percentage",
    "63": "Murray et al. stance percentage",
    "63.9": "Hollman et al. stance percentage", "63.6": "its CI low",
    "64.2": "its CI high", "27.9": "Hollman et al. double support",
    "27.3": "its CI low", "28.5": "its CI high",
    "294": "Hollman et al. sample size", "70": "its minimum age",
    "110": "its walking speed in cm/s", "136": "the Rancho Los Amigos speed",
    "2011": "the Hollman et al. year",
    # Quoted from the upstream paper's abstract, which is all that was readable.
    "95.57": "the Conv-LSTM figure in the upstream abstract",
    # Method constants, from the code.
    "1.0": "the fixed regularisation strength C",
    "0": "the seed, and the lowest score of one Berg item (docs/01)",
    "20,000": "permutation shuffles", "256": "Welch segment length",
    "12.8": "that segment in seconds", "64": "pressure features, and the minimum PSD block in samples",
    "3.2": "that block in seconds", "0.3": "the frequency it resolves to",
    "0.5": "the gait band low edge, and the gap threshold in seconds",
    "3": "the gait band high edge, days holding one class, and splits in the grid",
    "0.9": "walkway width in metres", "5.6": "walkway length in metres",
    "0.86": "the stepping cadence in Hz, rounded",
    "2.15": "what that cadence becomes if 50 Hz is assumed",
    "2.5": "the factor a 50 Hz assumption introduces",
    "95": "the percentile in the pressure features, and the interval level",
    "10th": "percentile", "90th": "percentile",
    # Section numbers, years, file sizes, times. Structural, not results.
    "2020": "campaign year", "2021": "campaign year", "2022": "upstream year",
    "2024": "the year the project started", "2026": "the year it was revised",
    "3.7": "npz size in MB", "55": "xls size in MB",
    "75.00": "the worked interval example in section 5.6",
    "60.4": "its lower bound", "86.4": "its upper bound",
    "15": "low-risk in 2020, the Berg circular feature count, and the low end of\n          the Berg administration time in minutes",
    "18": "an elapsed-minute figure",
    "81": "random-forest seconds per leave-one-out cell",
    "42": "low-risk Berg minimum, and gait plus demographics",
    "3.6": "swing residual load minimum", "18.1": "swing residual load maximum",
    "8.7": "swing residual load median", "96": "feet",
}

NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\w])")

# Structural numbering that is not a measurement: a heading's own number, a
# cross-reference to a section, an ISO date, and a DOI. Stripped before the
# scan rather than allow-listed, because listing every section number would
# mean editing this file every time one is added.
STRUCTURAL = (
    re.compile(r"^#{1,6}\s+\d+(?:\.\d+)*"),          # "### 5.3 Where the ..."
    re.compile(r"\bsections?\s+\d+(?:\.\d+)*", re.I),  # "section 5.3", "sections 6 and 7"
    # Each of these three blanks text before the scan, so each is written to blank as little as
    # possible. The earlier versions were looser and hid real numbers: "chapter 99.12" vanished
    # whole, a link title or a malformed link swallowed whatever followed "](", and a "[2. "
    # pattern fired on any bracketed aside.
    re.compile(r"\bchapters?\s+\d+\b(?!\.\d)", re.I),   # "chapter 3", but not "chapter 99.12"
    re.compile(r"\]\([^)\s]*\)"),                      # a link target, "(02-from-....md)", no spaces
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),             # 2020-08-10
    re.compile(r"\bdoi:\S+"),                          # doi:10.1109/...
    re.compile(r"\bBIBM\d+\.\d+\.\d+"),
)


def strip_structural(line: str) -> str:
    """Blank out numbering that is navigation rather than measurement."""
    for pat in STRUCTURAL:
        line = pat.sub(lambda m: " " * len(m.group(0)), line)
    return line


def rendered_values(res: dict, cal: dict) -> set:
    """Every number this pipeline produced, in every shape the prose uses."""
    out = set()

    def add(v):
        if v is None or isinstance(v, bool):
            return
        if isinstance(v, (int, float)):
            f = float(v)
            for s in ("%g" % f, "%.1f" % f, "%.2f" % f, "%.3f" % f, "%.4f" % f,
                      "%.1f" % (f * 100), "%.2f" % (f * 100), "%.3f" % (f * 100),
                      "%d" % round(f), "{:,}".format(int(round(f)))):
                out.add(s.rstrip("0").rstrip(".") if "." in s else s)
                out.add(s)

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)
        else:
            add(node)

    walk(res)
    walk(cal)

    # Quantities the prose states that are differences between two reported
    # results. Each is named and computed here rather than accepted wholesale,
    # because auto-accepting every pairwise difference between sixty grid cells
    # would match almost any two-decimal number and the check would stop
    # catching anything.
    grid = res.get("grid", {})
    win = res.get("window_level_contrast", {})
    wg = win.get("grouped_by_participant", {})
    if "accuracy" in win and "accuracy" in wg:
        add(win["accuracy"] - wg["accuracy"])          # the window-level gap
    n = res.get("n_participants") or 48
    add(1.0 / n)                                       # one participant, in points
    for fs in ("gait", "all_sensor", "pressure", "tugt", "demographics"):
        loso = grid.get("%s | leave_one_subject_out | logreg" % fs)
        for other in ("leave_one_day_out", "train2020_test2021"):
            cell = grid.get("%s | %s | logreg" % (fs, other))
            if loso and cell:
                add(loso["accuracy"] - cell["accuracy"])   # what a harder split costs
                add(loso["correct"] - cell["correct"])     # the same, in participants
    sens = cal.get("headline_sensitivity") or []
    for arm in ("gait", "all_sensor"):
        accs = [r[arm]["accuracy"] for r in sens if arm in r]
        if accs:
            add(max(accs) - min(accs))                 # the threshold's span
            add(round((max(accs) - min(accs)) * n))     # the same, in participants
    return out


def tokens(text: str):
    """Number-shaped tokens with their line numbers, skipping fenced code."""
    out, in_fence = [], False
    for i, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for m in NUM.finditer(strip_structural(line)):
            out.append((i, m.group(1), line.strip()))
    return out


PAIR = re.compile(r"(\d+\.\d+)%\*{0,2}\s*\((\d[\d,]*)\s*(?:/|of(?: the)? )\s*(\d[\d,]*)")


def mismatched_pairs(text: str):
    """Percentages whose own count does not produce them, line by line."""
    out, in_fence = [], False
    for i, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for m in PAIR.finditer(line):
            pct = float(m.group(1))
            k = int(m.group(2).replace(",", ""))
            n = int(m.group(3).replace(",", ""))
            if n == 0:
                continue
            if abs(100.0 * k / n - pct) > 0.005:
                out.append((i, m.group(0), 100.0 * k / n, line.strip()))
    return out


def main() -> int:
    with open(os.path.join(ROOT, "results", "results.json"), encoding="utf-8") as fh:
        res = json.load(fh)
    cal_path = os.path.join(ROOT, "results", "calibration.json")
    cal = {}
    if os.path.exists(cal_path):
        with open(cal_path, encoding="utf-8") as fh:
            cal = json.load(fh)
    else:
        print("note: results/calibration.json is missing, so section 5.3's numbers "
              "cannot be checked. Run src/calibration.py.")

    known = rendered_values(res, cal)
    allowed = set(ALLOWED)
    checked = matched = allow = 0
    bad = []

    for path in DOCS:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        for line_no, tok, line in tokens(text):
            checked += 1
            plain = tok.replace(",", "")
            if tok in known or plain in known:
                matched += 1
            elif tok in allowed or plain in allowed:
                allow += 1
            else:
                bad.append((os.path.relpath(path, ROOT), line_no, tok, line))

    pairs = pair_total = 0
    mismatched = []
    for path in DOCS:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        found = mismatched_pairs(text)
        pair_total += len(PAIR.findall(text))
        for line_no, token, actual, line in found:
            mismatched.append((os.path.relpath(path, ROOT), line_no, token, actual, line))
    pairs = pair_total

    print("%d number tokens checked across %d documents" % (checked, len(DOCS)))
    print("  %d matched a value in results.json or calibration.json" % matched)
    print("  %d are in the documented allow-list" % allow)
    print("  %d unaccounted for" % len(bad))
    print("%d percentages checked against their own counts, %d disagree"
          % (pairs, len(mismatched)))
    for rel, line_no, token, actual, line in mismatched:
        print()
        print("  MISMATCH %r says %.2f%%" % (token, actual))
        print("    %s:%d" % (rel, line_no))
        print("    %s" % (line[:150]))
    for rel, line_no, tok, line in bad:
        print()
        print("  UNMATCHED %r" % tok)
        print("    %s:%d" % (rel, line_no))
        print("    %s" % (line[:150]))
    return 1 if (bad or mismatched) else 0


if __name__ == "__main__":
    sys.exit(main())
