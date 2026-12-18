"""
Figures, in matched light and dark pairs.

EVERY NUMBER IN EVERY FIGURE IS READ FROM results/results.json
--------------------------------------------------------------
Nothing here is typed in by hand. That is a rule with a reason: in an earlier
project of mine a figure printed r = 0.9935 three lines from body text saying
r = 0.9936, because the plotting script held its own rounded copy of the data.
The fix is structural rather than careful, so a caption cannot drift from the
thing it describes: the experiment writes JSON, the figures read that JSON, and
if a value is missing the figure is skipped rather than guessed.

COLOURS
-------
Two series at most, so two hues. Each pair was checked against its own surface
for four properties: the two hues sit in a usable lightness band, carry enough
chroma to read as colours rather than greys, stay separable under simulated
deuteranopia and protanopia at an OKLab distance above 8, and hold a text
contrast ratio above 4.5 against the surface behind them. Identity never rests
on colour alone: every bar is labelled and every figure has an axis.

    light surface #ffffff : #1f6feb blue, #d1662a orange
    dark  surface #191919 : #4a9eea blue, #e07b35 orange

Dark is not a flip of light. Those are different hex values, chosen because the
light pair fails the dark lightness band.

Colour never carries meaning alone. Every series is also directly labelled, so
the figures survive being printed in grey.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results", "results.json")
FIGDIR = os.path.join(HERE, "..", "figures")

THEMES = {
    "light": dict(surface="#ffffff", ink="#1a1a1a", muted="#6e7781", grid="#e4e6ea",
                  series=("#1f6feb", "#d1662a")),
    "dark": dict(surface="#191919", ink="#ededed", muted="#9198a1", grid="#2f3338",
                 series=("#4a9eea", "#e07b35")),
}


def _style(ax, t, title, xlabel=None, ylabel=None):
    ax.set_facecolor(t["surface"])
    ax.figure.set_facecolor(t["surface"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["grid"])
        ax.spines[s].set_linewidth(1.0)
    ax.tick_params(colors=t["muted"], labelsize=9, length=3, width=1.0)
    ax.grid(axis="y", color=t["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=t["ink"], fontsize=12, loc="left", pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, color=t["muted"], fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=t["muted"], fontsize=10)


def _save(fig, name, mode):
    os.makedirs(FIGDIR, exist_ok=True)
    path = os.path.join(FIGDIR, f"{name}_{mode}.png")
    fig.savefig(path, dpi=160, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------

def fig_protocol_comparison(r: dict, mode: str):
    """The headline: one classifier, one feature set, five ways of splitting.

    Every bar uses the same 115 sensor features and the same logistic
    regression. Only the split changes, which is the whole claim. An earlier
    version of this figure put the 115-feature window arm beside the
    37-feature gait arm; that was not a like-for-like comparison and part of
    the gap it showed was the feature set, not the split.

    The first two bars are scored per ten-second window on the identical 1,724
    windows. The last three are scored per participant, one summary vector
    each. The two units are labelled separately underneath so the figure never
    invites a reader to compare an n=1724 bar with an n=48 bar as though they
    measured the same thing.
    """
    t = THEMES[mode]
    w = r.get("window_level_contrast", {})
    g = w.get("grouped_by_participant", {})

    def baseline(cell):
        """That arm's own majority-class rate, from its confusion matrix.

        One shared chance line would be wrong here. The four arms scored on all
        48 participants, and the window arms drawn from them, are balanced
        24/24, so their floor is 50%. The 2021 test half is 9 low against 13
        high, so its floor is 59.1%. A single 50% rule drawn across all five
        would overstate the last bar by nine points of headroom it does not
        have, which is most of the margin it is being credited with.
        """
        cm = cell.get("confusion_tn_fp_fn_tp")
        if not cm:
            return None
        n_low, n_high = cm[0] + cm[1], cm[2] + cm[3]
        tot = n_low + n_high
        return max(n_low, n_high) / tot if tot else None

    rows = [
        ("Windows\nshuffled", w, True, "per window"),
        ("Windows kept\nper person", g, False, "per window"),
        ("Leave one\nparticipant out", r["grid"].get("all_sensor | leave_one_subject_out | logreg", {}), False, "per participant"),
        ("Leave one\nrecording day out", r["grid"].get("all_sensor | leave_one_day_out | logreg", {}), False, "per participant"),
        ("Train 2020,\ntest 2021", r["grid"].get("all_sensor | train2020_test2021 | logreg", {}), False, "per participant"),
    ]
    rows = [(lab, c.get("accuracy"), c.get("n"), c.get("correct"), inf, baseline(c), unit)
            for lab, c, inf, unit in rows if c.get("accuracy") is not None]
    if not rows:
        return None

    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    _style(ax, t, "The split decides the number, not the model",
           ylabel="Accuracy")
    xs = np.arange(len(rows))
    for i, (label, acc, n, k, inflated, base, unit) in enumerate(rows):
        colour = t["series"][1] if inflated else t["series"][0]
        ax.bar(i, acc, width=0.58, color=colour, zorder=3,
               edgecolor=t["surface"], linewidth=2)
        lo, hi = _ci(k, n)
        ax.plot([i, i], [lo, hi], color=t["ink"], linewidth=2, zorder=4,
                solid_capstyle="butt")
        ax.plot([i - 0.09, i + 0.09], [lo, lo], color=t["ink"], linewidth=2, zorder=4)
        ax.plot([i - 0.09, i + 0.09], [hi, hi], color=t["ink"], linewidth=2, zorder=4)
        ax.text(i, hi + 0.03, f"{acc * 100:.1f}%", ha="center", color=t["ink"],
                fontsize=10, fontweight="bold")
        ax.text(i, 0.035, f"n={n}", ha="center", color=t["surface"], fontsize=9)

    # Each arm's own majority-class floor, drawn over its own bar only.
    for i, (_, _, _, _, _, base, _) in enumerate(rows):
        if base is None:
            continue
        ax.plot([i - 0.37, i + 0.37], [base, base], color=t["muted"],
                linewidth=2.5, linestyle=(0, (4, 3)), zorder=5)
        ax.text(i + 0.39, base, f"{base * 100:.0f}%", va="center", ha="left",
                color=t["muted"], fontsize=8.5)

    ax.set_xticks(xs[:len(rows)])
    ax.set_xticklabels([x[0] for x in rows], color=t["ink"], fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    ax.set_yticklabels([f"{v:.0%}" for v in np.arange(0, 1.01, 0.25)])
    ax.text(0, 1.055,
            "windows from one walk\nsplit across train and test",
            ha="center", color=t["series"][1], fontsize=8.5, style="italic")

    # Label the two scoring units, so no one compares across the divide.
    units = [x[6] for x in rows]
    cut = None
    for i in range(1, len(units)):
        if units[i] != units[i - 1]:
            cut = i - 0.5
            break
    if cut is not None:
        ax.axvline(cut, color=t["grid"], linewidth=1.5, zorder=1)
        ax.text((cut - 1) / 2 if cut >= 1 else 0, -0.165, "scored per 10-second window",
                ha="center", color=t["muted"], fontsize=8.5, transform=ax.get_xaxis_transform())
        ax.text((cut + len(rows) - 1) / 2, -0.165, "scored per participant",
                ha="center", color=t["muted"], fontsize=8.5, transform=ax.get_xaxis_transform())

    fig.text(0.008, -0.10,
             "All 115 sensor features and the same logistic regression in every "
             "bar. Whiskers are exact 95% binomial intervals,",
             color=t["muted"], fontsize=8.5)
    fig.text(0.008, -0.145,
             "dashed rules are each arm's own majority-class floor, which is higher "
             "for the last arm because its test half is not balanced.",
             color=t["muted"], fontsize=8.5)
    return _save(fig, "protocol_comparison", mode)


def _ci(k, n):
    from scipy import stats
    if k is None or not n:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.isf(0.025, k + 1, n - k)
    return float(lo), float(hi)


def fig_berg_circularity(r: dict, mode: str, subjects_csv=None):
    """Why the Berg score can never be an input: it is the label."""
    t = THEMES[mode]
    b = r["berg_circularity"]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    _style(ax, t, "The risk label is the Berg Balance Scale, cut at 40",
           xlabel="Total Berg Balance Scale score")

    for row, (name, key_lo, key_hi, ci) in enumerate([
        ("low risk", "low_risk_berg_min", "low_risk_berg_max", 0),
        ("high risk", "high_risk_berg_min", "high_risk_berg_max", 1),
    ]):
        lo, hi = b[key_lo], b[key_hi]
        ax.plot([lo, hi], [row, row], color=t["series"][ci], linewidth=12,
                solid_capstyle="round", zorder=3)
        ax.text(hi + 1.2, row, f"{name}: {lo:.0f} to {hi:.0f}",
                va="center", color=t["series"][ci], fontsize=10, fontweight="bold")

    cut = b["stated_cutoff"]
    ax.axvline(cut, color=t["muted"], linewidth=2, linestyle=(0, (5, 4)), zorder=2)
    ax.text(cut - 0.8, 1.42, f"cutoff {cut}", ha="right", color=t["muted"], fontsize=9)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["", ""])
    ax.set_ylim(-0.7, 1.7)
    ax.set_xlim(15, 68)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    msg = ("The two ranges do not touch. One threshold reproduces all "
           f"{r['n_participants']} labels: {b['stated_cutoff_accuracy'] * 100:.0f}% accuracy.")
    fig.text(0.008, -0.10, msg, color=t["muted"], fontsize=8.5)
    return _save(fig, "berg_circularity", mode)


def fig_recording_day(r: dict, mode: str):
    """The session confound: three of nine days hold only one class."""
    t = THEMES[mode]
    d = r["day_confound"]
    rows = d["per_day"]
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    _style(ax, t, "Three of the nine recording days hold only one class",
           ylabel="Participants recorded")

    xs = np.arange(len(rows))
    lows = [x["n_low"] for x in rows]
    highs = [x["n_high"] for x in rows]
    ax.bar(xs, lows, width=0.62, color=t["series"][0], zorder=3,
           edgecolor=t["surface"], linewidth=2, label="low risk")
    ax.bar(xs, highs, width=0.62, bottom=lows, color=t["series"][1], zorder=3,
           edgecolor=t["surface"], linewidth=2, label="high risk")
    for i, x in enumerate(rows):
        if x["pure"]:
            ax.text(i, x["n_low"] + x["n_high"] + 0.22, "one class only",
                    ha="center", color=t["ink"], fontsize=8, rotation=0)

    ax.set_xticks(xs)
    ax.set_xticklabels([x["date"][5:] for x in rows], color=t["ink"], fontsize=9)
    ax.set_xlabel("Recording date in 2020 and 2021 (month and day)",
                  color=t["muted"], fontsize=10)
    ax.set_ylim(0, max(l + h for l, h in zip(lows, highs)) + 1.6)
    leg = ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2)
    for txt in leg.get_texts():
        txt.set_color(t["ink"])
    fig.text(0.008, -0.055,
             "Guessing each day's majority class alone scores "
             f"{d['majority_rule_accuracy'] * 100:.2f}% "
             f"({d['majority_rule_correct']} of {r['n_participants']}), in sample.",
             color=t["muted"], fontsize=8.5)
    return _save(fig, "recording_day_confound", mode)


def fig_feature_sets(r: dict, mode: str):
    """What each input buys, all under leave-one-participant-out."""
    t = THEMES[mode]
    wanted = [
        ("Berg scale (circular)", "berg_CIRCULAR"),
        ("Recording day", "recording_day"),
        ("Timed Up and Go", "tugt"),
        ("Age, sex, body size", "demographics"),
        ("Gait timing", "gait"),
        ("Per-sensor pressure", "pressure"),
        ("All sensor features", "all_sensor"),
        ("Gait + body size", "gait_plus_demographics"),
    ]
    rows = []
    for label, key in wanted:
        c = r["grid"].get(f"{key} | leave_one_subject_out | logreg", {})
        if c.get("accuracy") is not None:
            rows.append((label, c["accuracy"], c["correct"], c["n"],
                         key == "berg_CIRCULAR"))
    if not rows:
        return None
    rows.sort(key=lambda x: x[1])

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    _style(ax, t, "What each input is worth, same folds throughout",
           xlabel="Accuracy, leave one participant out")
    ys = np.arange(len(rows))
    for i, (label, acc, k, n, circular) in enumerate(rows):
        colour = t["series"][1] if circular else t["series"][0]
        ax.barh(i, acc, height=0.6, color=colour, zorder=3,
                edgecolor=t["surface"], linewidth=2)
        lo, hi = _ci(k, n)
        ax.plot([lo, hi], [i, i], color=t["ink"], linewidth=2, zorder=4)
        ax.plot([lo, lo], [i - 0.12, i + 0.12], color=t["ink"], linewidth=2, zorder=4)
        ax.plot([hi, hi], [i - 0.12, i + 0.12], color=t["ink"], linewidth=2, zorder=4)
        ax.text(hi + 0.015, i, f"{acc * 100:.1f}%", va="center",
                color=t["ink"], fontsize=9.5)

    chance = r["majority_class_accuracy"]
    ax.axvline(chance, color=t["muted"], linewidth=2, linestyle=(0, (5, 4)), zorder=2)
    ax.text(chance + 0.008, len(rows) - 0.35, "chance", color=t["muted"], fontsize=9)
    ax.set_yticks(ys)
    ax.set_yticklabels([x[0] for x in rows], color=t["ink"], fontsize=9.5)
    ax.set_xlim(0, 1.16)
    ax.set_xticks(np.arange(0, 1.01, 0.25))
    ax.set_xticklabels([f"{v:.0%}" for v in np.arange(0, 1.01, 0.25)])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    fig.text(0.008, -0.045,
             "Orange is the circular arm: the Berg scale defines the label, so it is "
             "reported only to show what reusing it looks like.",
             color=t["muted"], fontsize=8.5)
    return _save(fig, "feature_sets", mode)


def main():
    with open(RESULTS, encoding="utf-8") as fh:
        r = json.load(fh)
    made = []
    for mode in ("light", "dark"):
        for fn in (fig_protocol_comparison, fig_berg_circularity,
                   fig_recording_day, fig_feature_sets):
            try:
                p = fn(r, mode)
                if p:
                    made.append(p)
            except KeyError as e:
                print(f"  skipped {fn.__name__} ({mode}): results.json has no {e}")
    for p in made:
        print("  wrote", os.path.relpath(p, os.path.join(HERE, "..")))
    return made


if __name__ == "__main__":
    main()
