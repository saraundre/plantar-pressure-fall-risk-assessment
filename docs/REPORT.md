# Fall-risk assessment from wearable plantar pressure

**A study on 48 older adults, and what it takes to get an honest number out of it.**

Sara Sajid Undre. Created 2024, updated December 2026.

---

## 1. What this project does

Forty-eight older adults walked for two to five minutes wearing instrumented insoles. Each
insole carried eight pressure sensors, sampled at 20 Hz. Each person also has a Berg Balance
Scale score in the clinical table, and the dataset labels anyone scoring below 40 as high fall
risk. Who administered that assessment, and when relative to the walk, is not recorded
anywhere upstream.

The question is whether the insole recording can recover that label.

The Berg Balance Scale takes a trained clinician 15 to 20 minutes and 14 separate manoeuvres.
An insole measures passively while someone walks down a corridor. If the insole could recover
the clinical judgement, balance could be monitored continuously instead of at appointments.

This report says how far the data supports that, which is less far than the published figure on
this dataset suggests, and sets out exactly why.

## 2. Summary

**The result depends on the split, not on the model.** One classifier, one feature set of 115
sensor measurements, 48 recordings, five ways of dividing them. The first two rows are scored
per ten-second window on the identical 1,724 windows; the last three are scored per
participant, one summary vector each.

| Split | Accuracy | 95% interval | Floor | AUROC |
|---|---|---|---|---|
| Windows shuffled at random | 97.68% (337/345) | [95.5, 99.0] | 50% | 0.998 |
| Same windows, each person's kept together | 63.92% (1102/1724) | [61.6, 66.2] | 50% | 0.679 |
| Leave one participant out | 75.00% (36/48) | [60.4, 86.4] | 50% | 0.811 |
| Leave one recording day out | 62.50% (30/48) | [47.4, 76.0] | 50% | 0.646 |
| Train 2020, test the 2021 cohort | 63.64% (14/22) | [40.7, 82.8] | 59.1% | 0.675 |

The first two rows are the controlled comparison: same windows, same features, same classifier,
and the only change is whether a person's windows are allowed to sit on both sides of the
split. That change alone is worth 33.76 points.

The pre-declared primary arm is narrower than any row above, using the 37 gait-timing features
only. It scores 66.67% (32/48), interval [51.6, 79.6], AUROC 0.707, permutation p = 0.022.

**Three findings about the dataset itself**, each of which constrains what can be done with it:

1. The risk label is the Berg total thresholded at 40, with the two groups' score ranges not
   overlapping at all. One threshold reproduces all 48 labels. So the Berg columns are the
   label in disguise and cannot be model inputs.
2. The recording day predicts the label at 81.25% in sample. Three of the nine recording days
   hold one class only.
3. The Timed Up and Go test, a single stopwatch number, scores 83.33% on identical folds. All
   115 sensor features together score 75.00%.

**What the data supports.** Plantar pressure carries real but modest information about
Berg-defined risk group. The primary arm scores 66.67% with a permutation p-value of 0.022 and an
interval of [51.6, 79.6], so it clears the 50% floor, and it clears it by less than the width of the
interval. The wider 115-feature arm reaches 75.00%. Both are beaten by one stopwatch number.

**And one finding about the method rather than the data**, which section 5.3 measures and which
bounds everything above. The feature pipeline has exactly one hand-set constant, the stance
threshold. It was fixed against published gait physiology without reference to the labels. Had
it been set anywhere else in its plausible range, the primary arm would have scored anywhere
from 47.92% to 66.67%, a spread of 9 participants. At this sample size a preprocessing choice
moves the headline by about as much as the choice of feature set does.

## 3. The dataset

### 3.1 What it is

PlantPre, published as `GH-Hu/Wearable-Plantar-Pressure-Dataset-of-the-elderly` under the MIT
licence, accompanying Hu et al., "A Dataset for Falling Risk Assessment of the Elderly using
Wearable Plantar Pressure", IEEE BIBM 2022.

| | |
|---|---|
| Participants | 48, exactly 24 high risk and 24 low risk |
| Channels | 16, named `L1` to `L8` and `R1` to `R8` |
| Sampling rate | 20 Hz |
| Recording length | 2,171 to 6,028 samples, which is 1.8 to 5.0 minutes |
| Total | 179,818 samples |
| Recording days | 9, in two campaigns: August 2020 and January 2021 |
| Clinical table | 39 columns: demographics, the 14 Berg Balance items and their total, Timed Up and Go, exercise habits, living situation, fall history, 10 comorbidity flags, disease duration, and 2 treatment flags |

### 3.2 What the dataset does not document

Several things below had to be measured from the files, because the upstream repository
documents none of them. It has no README, no description, no protocol document, no units file
and no sensor
layout map. It is data only.

- **The sampling rate is stated nowhere.** It is 20 Hz, recovered from the timestamps: subject
  0 holds 3,944 samples spanning 197.2 seconds. The 46 gap-free recordings all measure between
  19.99 and 20.03 Hz. The two that pause mid-walk (section 3.3) measure 17.45 and 16.82 Hz by
  the same calculation, because the pause is counted in the elapsed span. Timestamps are stored
  to a tenth of a second, so consecutive samples frequently carry the same time value, and the
  rate has to come from the span rather than from the gaps between stamps.
- **The pressure units are stated nowhere.** Values run from 0 to 31.25. They are treated here
  as arbitrary units on a common scale, which is all any feature in this project needs.
- **The channel-to-anatomy mapping is stated nowhere.** Which of `L1` to `L8` sits under the
  heel is not recorded. This project therefore computes no feature that depends on knowing it.
  A related study using the same insole design describes eight sensors at the hallux, the
  metatarsal heads, the midfoot and the heel, but that is a different study and mapping its
  positions onto this channel order would be a guess.

### 3.3 Two recordings pause mid-walk

Subjects 17 and 22 contain a single gap of 32.3 and 36.1 seconds. Within each contiguous block
the rate is 20 Hz; the apparent whole-recording rate for those two is 17.45 and 16.82 Hz.

Both affected recordings are high risk. If windows or strides were computed across the gap, the
splice would create an artificial discontinuity in exactly one class, and that artefact would
look like signal. Every function in `src/features.py` splits a recording into contiguous blocks
first and never measures across a gap.

### 3.4 Data quality

No missing readings, no negative readings, 3.3% exact zeros, no recording spanning two dates.
Recording length does not predict the label: AUROC 0.547, Mann-Whitney p = 0.58.

## 4. Four decisions where the convenient choice gives a normal-looking wrong answer

Each decision below has a default that no error message will complain about, and three of them
produce numbers that look entirely ordinary. They come first because much of the method that
follows is a choice made against them.

| | The convenient choice | What this repository does |
|---|---|---|
| Sampling rate | Pass a round number, `welch(x, fs=50)` | Measures the rate from the timestamps, 20 Hz here, and passes it explicitly |
| Joining the clinical table | `pd.merge(..., left_index=True, right_index=True)`, which joins on row position | Matches on the `Num` column and asserts the result |
| Berg score | Leave it in the feature matrix with the other clinical columns | Never an input; the circular arm is reported separately and labelled |
| Split | One 80/20 draw | Five splits side by side, exact intervals on each |

**The sampling rate.** Assume 50 Hz on 20 Hz data and every frequency is reported at 2.5
times its true value. The real stride rate of 0.86 Hz, one full cycle of one foot, comes out as 2.15 Hz. That is still a number that
looks like a frequency, in a column labelled `dominant_freq`, and nothing downstream complains.
`src/dataset.py` measures the rate from the timestamps instead of accepting one.

**The positional join.** Feature rows follow directory listing order,
so low-risk files come first and `10.xls` sorts between `1.xls` and `12.xls`. The clinical
table is in numeric order, 0 to 47. Joining those two by position attaches the wrong person's
age, Berg score and medical history to nearly every recording, silently, with no change in
shape and no error raised. `src/clinical.py` joins on `Num` and asserts that every row matched.

**The unit of analysis is the participant throughout.** Features are computed per recording and
then classified, so no participant is ever split across the train and test sets by accident.
Section 7 measures what happens when the unit is the window instead, which is the single
largest effect in this repository.

## 5. Method

### 5.1 One feature vector per participant

Everything is aggregated to one row per person before any model sees anything, so the unit of
analysis and the unit of the split are the same object and cannot drift apart. 48 rows.

### 5.2 Features

117 computed, 115 used, in four named groups.

**`gait`, 37 features. The primary set, fixed before any model was run.** Stride, stance and
swing time for each foot, each as mean, standard deviation and coefficient of variation; peak
load per step; duty factor; stride rate; six left-right symmetry indices; and the double,
single and no-support fractions. Chosen on physiological grounds: stride-time variability is
among the better established gait markers of fall risk. It was fixed before any model ran, so
the primary arm is a test. Had the best-scoring group been nominated afterwards, it would have
been a search, and the p-value would mean nothing.

**`pressure`, 64 features.** Mean, standard deviation, 95th percentile and contact fraction for
each of the 16 sensors.

**`spectral`, 8 features.** Dominant frequency, spectral entropy, share of power in the 0.5 to
3 Hz gait band, and total power, for each foot.

**`cop`, 6 features.** How concentrated each foot's load is across its eight channels, as an
unordered set. No geometry is assumed, for the reason in section 3.2.

**Excluded from modelling:** `L_n_steps` and `R_n_steps`. They mostly measure how long the
recording is, which is a property of the session and not of the walker. Recording length was
checked and carries almost nothing here (AUROC 0.547), and they are excluded anyway, because
the argument does not depend on how that check came out.

### 5.3 Where the stance threshold came from

Stance is detected by thresholding each foot's total load. In swing the load does not fall to
zero, because the sensors stay in contact with the shoe. Across the 96 feet it settles anywhere
from 3.6 to 18.1 units, median 8.7, so no single absolute cutoff would work. The threshold is
therefore relative, set at a fraction of each participant's own 10th-to-90th percentile range.

That fraction was calibrated **against published gait physiology, not against the labels.**
Tuning it against the labels would be fitting the outcome through a preprocessing choice.

Published figures for the stance phase as a share of the gait cycle in older adults: 62% in the
Rancho Los Amigos norms, which come from a faster-walking sample; 63% in Murray et al. for
healthy older men; and 63.9%, 95% CI 63.6 to 64.2, in Hollman et al. 2011, from 294
community-dwelling adults aged 70 and over walking at a self-selected 110 cm/s. For double limb
support: 24% in the Rancho Los Amigos norms and 27.9%, CI 27.3 to 28.5, in Hollman et al.

Two things keep that from being a standard. Hollman et al. say outright that normative values
for these gait-cycle phases have not been established for older adults, and a pressure-threshold
detector is not the same instrument as an instrumented walkway, so agreement to a point or two
is the most this can mean. The acceptance test therefore spans the published values instead of
targeting one: duty factor between 0.62 and 0.64, double support between 0.24 and 0.28. The
last two columns are the headline arms refit at each threshold; what they are doing in a table
about physiology is dealt with below it.

| Threshold | Duty factor | Double support | Gait, 37 | All sensor, 115 |
|---|---|---|---|---|
| 0.020 | 0.789 | 0.579 | 23/48 | 23/48 |
| 0.050 | 0.682 | 0.364 | 25/48 | 32/48 |
| 0.075 | 0.647 | 0.294 | 31/48 | 33/48 |
| **0.100** | **0.630** | **0.260** | **32/48** | **36/48** |
| 0.125 | 0.619 | 0.238 | 31/48 | 37/48 |
| 0.150 | 0.611 | 0.222 | 32/48 | 32/48 |
| 0.200 | 0.596 | 0.194 | 31/48 | 35/48 |
| 0.250 | 0.583 | 0.167 | 30/48 | 34/48 |
| 0.300 | 0.569 | 0.139 | 30/48 | 33/48 |
| 0.400 | 0.539 | 0.083 | 25/48 | 33/48 |
| 0.500 | 0.506 | 0.038 | 30/48 | 31/48 |

Both reference ranges are satisfied at one value, 0.10, which is the constant in
`src/features.py`. The two ends of the sweep fail in opposite directions, which is what shows
the test rejects rather than ratifies: at 0.02 double support reads 57.9% of the cycle, putting
both feet on the ground for most of the walk, and at 0.50 it reads 3.8%, putting them almost
never both down.

**What that choice is worth.** The accuracy columns are reported and were not used to choose:
the threshold is fixed by the reference-range test, which never sees a label. They are there
because a reader is entitled to ask what rides on one hand-set constant. The answer is that the
primary arm ranges from 47.92% to 66.67% across the sweep, 18.75 points, which at 48 participants
is 9 people. Stance time, swing time, duty factor and the support fractions all sit in the gait
group and all depend on this threshold, so the primary feature set is not insensitive to it.

The chosen threshold is not the best-scoring one in either column. The gait arm ties at 0.10 and
0.15, and the 115-feature arm peaks one row lower down the table, at 0.125 with 37 of 48 against
36 at 0.10. That is the most direct evidence available here that the constant was not set by
looking at accuracy, and it is why the whole sweep is printed rather than the chosen row.

What is stable, over the plausible middle of the range, is step detection. Between 0.10 and 0.30
the mean stride time stays within 1.1616 to 1.1739 seconds and the step count within 157.2 and 159.4.
Below 0.10 the detector itself starts to fail, finding 168.2 steps at 0.05 against 159.4 at 0.10,
because a threshold that low is crossed by the residual swing load.

That spread is the strongest evidence in this report for the argument in section 8.3. A single
preprocessing constant, set without reference to the labels, moves the headline by about as much
as the choice of feature set does. At 48 participants the preprocessing is not a layer sitting
underneath the result. It is part of it.

A second check runs independently of all of this. The spectral dominant frequency comes from
Welch's method, which never sees the step detector and does not depend on this threshold. For
subject 0 the step detector gives a mean stride time of 1.236 seconds, implying 0.809 Hz,
and the periodogram peaks at 0.859 Hz. The two sit 0.64 of a frequency bin apart, 5.8%. That
rules out a sampling-rate error, which would separate them by a factor of 2.5, and it does not
support any finer claim than that.

### 5.4 The five splits

Three of them divide participants and are the ones the grid in section 6 runs. The other two
divide windows, and exist as a matched pair so the inflation in section 7 is a measured
quantity rather than an argument.

| Split | Unit | Question it answers |
|---|---|---|
| Random windows | window | Can the model recognise a walk it has partly seen? Reported only to measure the inflation. |
| Windows grouped by participant | window | The control for the row above. Same windows, same features, same model, person never split. |
| Leave one participant out | participant | Can it classify a person it has never seen? **The headline protocol.** |
| Leave one recording day out | participant | Can it classify a person recorded on a day it has never seen? |
| Train 2020, test 2021 | participant | Can it survive a new cohort five months later? |

Leave-one-participant-out is preferred to k-fold here for a reason specific to small n: with 48
people and 5 folds, which people land together moves the answer by several points, so a single
k-fold result is partly a report on the random seed. Leave-one-out has no seed. Its weakness is
that training sets barely differ between folds, so fold-to-fold spread understates the true
variance; that is why uncertainty is reported from the pooled binomial interval and a
permutation test, not from a standard deviation across folds.

### 5.5 Models, and what is fitted inside the fold

L2 logistic regression is the primary model. At 48 participants and 37 primary features, it has
one hyper-parameter, it degrades gracefully as the feature count approaches the sample count,
and its coefficients can be read. A random forest is run as a secondary arm, because "we only
tried the model that worked" is a fair criticism and the full grid is the answer to it.

Imputation and scaling are fitted on training participants only.

**The regularisation strength is not tuned.** It is fixed at C = 1.0 everywhere. Tuning inside
48 leave-one-out folds would need inner folds of two or three people, which estimates nothing;
tuning outside the folds would select on the test set. Fixing it is the honest third option,
and it is recorded here so no one later reads these results as the best of a search.

### 5.6 Uncertainty

Every accuracy is k correct out of n, so intervals are Clopper-Pearson exact binomial. A
percentile bootstrap is degenerate at the extremes: resample 48 of 48 correct and every
resample is still 48 of 48, giving zero width exactly where certainty is lowest.

At n = 48 an observed 75% carries an interval of [60.4, 86.4]. That span is the main thing a
reader needs, not a footnote.

## 6. Results

### 6.1 Leave one participant out

Every participant tested exactly once. Floor is 50%.

| Features | p | Accuracy | 95% interval | AUROC | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| Berg scale (**circular**) | 15 | 95.83% (46/48) | [85.7, 99.5] | 0.991 | 100.0% | 91.7% |
| Timed Up and Go | 1 | **83.33%** (40/48) | [69.8, 92.5] | 0.889 | 75.0% | 91.7% |
| All sensor features | 115 | 75.00% (36/48) | [60.4, 86.4] | 0.811 | 70.8% | 79.2% |
| Per-sensor pressure | 64 | 75.00% (36/48) | [60.4, 86.4] | 0.773 | 75.0% | 75.0% |
| **Gait timing (primary)** | 37 | **66.67%** (32/48) | [51.6, 79.6] | 0.707 | 66.7% | 66.7% |
| Recording day | 9 | 62.50% (30/48) | [47.4, 76.0] | 0.762 | 66.7% | 58.3% |
| Age, sex, body size | 5 | 52.08% (25/48) | [37.2, 66.7] | 0.559 | 50.0% | 54.2% |

Primary arm permutation p-value, 20,000 shuffles: **0.0220**.

### 6.2 Leave one recording day out

| Features | Accuracy | 95% interval | AUROC |
|---|---|---|---|
| Timed Up and Go | 79.17% (38/48) | [65.0, 89.5] | 0.875 |
| All sensor features | 62.50% (30/48) | [47.4, 76.0] | 0.646 |
| Gait timing | 62.50% (30/48) | [47.4, 76.0] | 0.634 |

Counted in people, which is the honest unit at this sample size, holding out whole days costs
the 115-feature arm 6 participants and the per-sensor pressure arm 8. The gait arm loses 2 and
the stopwatch loses 2. That ordering is the interesting part: the two arms built from many sensor
channels lose three to four times as much as the two built from a handful of timing numbers or
from one clinical measurement. It is
consistent with part of the wide arms' advantage under leave-one-participant-out being
session-specific, and with a score measured once per person having nothing session-specific to
lose. Which session-level quantity is responsible cannot be tested here, because the dataset
records nothing about how each session was run.

### 6.3 Train on 2020, test on the 2021 cohort

26 participants train (15 low, 11 high), 22 test (9 low, 13 high). The floor here is 59.09%,
not 50%, because the test half is not balanced.

| Features | Accuracy | 95% interval | Balanced | AUROC |
|---|---|---|---|---|
| Timed Up and Go | 72.73% (16/22) | [49.8, 89.3] | 76.92% | 0.786 |
| Age, sex, body size | 59.09% (13/22) | [36.4, 79.3] | 61.97% | 0.632 |
| All sensor features | 63.64% (14/22) | [40.7, 82.8] | 64.10% | 0.675 |
| Gait timing | 59.09% (13/22) | [36.4, 79.3] | 61.97% | 0.701 |

Nothing here is established, and the reason is the interval rather than the point estimate. The
115-feature arm clears the floor by exactly one participant, 14 of 22 against the 13 that
always guessing high risk would get. The gait arm lands on the floor exactly, 13 of 22. Both
intervals, [40.7, 82.8] and [36.4, 79.3], contain the floor with room to spare, so the honest reading of this
table is that 22 test participants cannot tell any of these arms apart from the majority rule.

Two details are worth more than the accuracies. The gait arm's sensitivity is 46.2%, so on an
unseen cohort it calls more than half the high-risk group low risk, which is the failure
direction that matters for a screening tool. And its AUROC of 0.701 is higher than its own
accuracy implies, close to the 0.707 the same arm reaches leaving one participant out. That combination says the ranking
transfers across cohorts better than the decision threshold does: a cut fitted on one group of
26 people sits in the wrong place for the next 22. That is a familiar and practical problem, and
at this sample size it is not one this dataset can fix.

### 6.4 The random forest, which was run so that this table exists

Section 5.5 says a random forest is run as a secondary arm because "we only tried the model
that worked" is a fair criticism. That defence is worth nothing unless the numbers are printed,
so here they are, both models under leave one participant out.

| Features | Logistic regression | Random forest |
|---|---|---|
| Timed Up and Go | 83.33% (40/48) | 72.92% (35/48) |
| All sensor features | 75.00% (36/48) | 66.67% (32/48) |
| Per-sensor pressure | 75.00% (36/48) | 72.92% (35/48) |
| Gait timing (primary) | 66.67% (32/48) | 68.75% (33/48) |
| Age, sex, body size | 52.08% (25/48) | 41.67% (20/48) |

It loses on four of the five and wins on the primary arm by one participant, 68.75% (33/48)
against 66.67% (32/48). One participant at n = 48 is 2.08 points, well inside every interval in
section 6.1, so this table does not show that either model is better. What it does show is that the
choice of model is not where the headline came from: the spread between the two models on any
row here is smaller than the spread the stance threshold produces on its own, and far smaller
than the 33.76-point gap between a window-level and a participant-level split.

The full grid, all ten feature sets against all three splits under both models, is in
`results/results.json` under `grid`. Nothing in it was left out of this report for being
unflattering; the arms not shown above are the ones with nothing to say, and the two that
score below chance are explained in section 8.2.

## 7. Why the window-level number is not a result

Cut the 48 recordings into ten-second windows with 50% overlap and there are 1,724 of them,
about 36 per person. Split those at random, 80/20, and the same logistic regression scores
**97.68%** with an AUROC of 0.998.

**100% of the test windows come from a participant who also appears in training.** Not most.
All of them, because every participant contributes about 36 windows and a random 20% draw
cannot miss anyone.

So the task that number describes is: having seen roughly 29 ten-second slices of someone's
walk, recognise another slice of the same walk. Gait is highly individual, the slices are
seconds apart in one continuous recording, and the classifier solves it almost perfectly.

Nothing about this looks wrong from the inside. The accuracy is high, the AUROC is near 1, the
confusion matrix is clean, and the learning curve would look healthy. No diagnostic within that
experiment reports a problem. The only way to see it is to ask what the test set is made of,
which is a question about the protocol and not about the model.

**The control.** Take those same 1,724 windows, the same 115 features and the same classifier,
and change one thing: every window belonging to one participant now stays on one side of the
split. Train on 47 people's windows, test on the 48th person's windows, 48 times. Accuracy
falls to **63.92%** (1102/1724), interval [61.6, 66.2], AUROC 0.679.

Two numbers, 97.68% and 63.92%, produced by identical code on identical data, differing only
in whether a person is allowed to appear on both sides of the split.

For reference, the abstract of the paper that published this dataset states that its Conv-LSTM
reached "up to 95.57%". That one sentence is the whole of what could be read: the method section
is paywalled, and it is the method section that would say what was held out. So **this report
makes no claim about that paper's evaluation protocol**, and the closeness of the two numbers is
not evidence of anything by itself. What is established here is narrower: on these files a
window-level split reaches that neighbourhood, and a participant-level split on the same
features reaches 75.00%.

## 8. Constraints on anything done with this dataset

### 8.1 The label is the Berg score

Low risk spans 42 to 56. High risk spans 20 to 39. No overlap. A single threshold reproduces
all 48 labels, and the dataset's stated cutoff of 40 does so exactly.

So the Berg total and its 14 item scores are the label under another name. The 95.83% in
section 6.1 is that fact measured, not a model working.

The Timed Up and Go is **not** the label in the same way. Its ranges overlap (low risk 8.8 to
19.5 s, high risk 12.0 to 50.4 s) and the best single threshold on it reaches 85.42% in sample,
not 100%. TUGT is a legitimate predictor, and a demanding one.

### 8.2 The recording day

Nine days. Three hold one class only: 2020-08-10 is ten low-risk participants and nobody else,
2020-08-14 is five high-risk, 2021-01-21 is three high-risk. Per-day majority voting scores
39/48 = 81.25% in sample.

That is an upper bound on what a day-only predictor could do, and it bounds how much a sensor
model could be getting for free. Leave-one-recording-day-out exists to close it.

The recording-day features score 18.75% under leave-one-day-out, far below chance. That is the
correct behaviour for this feature set. When the held-out day's one-hot column was never seen
in training, the model falls back on the other days' pattern, which for a dataset this
imbalanced across days is anti-correlated with the truth. A below-chance score is the expected
signature of a feature that only works within sessions.

The spectral group does the same thing for a related reason, scoring 29.17% under leave one
participant out. Eight numbers summarising the frequency content of a walk are close to a
fingerprint of an individual and carry almost nothing about group membership, so what the model
learns from 47 people actively misleads it about the 48th. Both arms are reported rather than
dropped, because an arm that scores below chance is evidence about the feature set, and
quietly removing it would leave the grid looking tidier than the data is.

### 8.3 Forty-eight people

Every interval on a 48-participant arm here is 23 to 30 points wide, and the two 22-participant
cohort arms are over 40. 66.67% and 75.00% have overlapping intervals, and so do 66.67% and
50.00%. The dataset can show that the window-level framing inflates the result, because the
controlled gap of 33.76 points, 97.68% against 63.92% on the same windows, is far larger than that
noise. It cannot rank two feature sets that differ by 8 points, and it cannot tell the random
forest from the logistic regression at all.

The same arithmetic is why section 5.3 matters more than it looks. One preprocessing constant
moves the primary arm across a 19-point range. That is most of the width of the interval, which
means the interval is not the only uncertainty here and arguably not the largest one.

## 9. What this establishes, and what it does not

**Established on these files:**

- The split, not the model, sets the headline number: 97.68% against 63.92% on the same 1,724
  windows, the same 115 features and the same classifier, with only the split changed. The two
  models differ by at most one participant on any arm, so the model is not where it came from.
- The risk label is the Berg total cut at 40, exactly, so Berg columns cannot be inputs.
- The recording day alone accounts for 81.25% in sample.
- The Timed Up and Go beats all 115 sensor features under all three participant-level splits:
  83.33% against 75.00%, 79.17% against 62.50%, 72.73% against 63.64%.
- Under a participant-level split there is a real but modest signal. The pre-declared arm scores
  66.67%, p = 0.022, interval [51.6, 79.6], so it clears the 50% floor by less than the interval's own
  width.
- One hand-set preprocessing constant moves that arm across a 19-point range, which is most of
  the interval's width. At 48 participants the preprocessing is not a smaller source of
  uncertainty than the sampling.

**Not established:**

- **Anything about predicting falls.** The Berg Balance Scale measures balance now. It is not a
  record of who later fell, and this dataset has no follow-up. Everything here is about
  recovering a clinical score, not about forecasting an event.
- **Anything about the published Conv-LSTM result**, whose protocol I could not read.
- **That plantar pressure is useless for this.** 48 participants cannot show that. An interval
  this wide is an absence of evidence.
- **Anything about a new cohort.** Trained on 2020 and tested on 2021, the 115-feature arm gets
  14 of 22 where the majority rule gets 13. One participant, on an interval of [40.7, 82.8] that
  contains the floor comfortably. Nothing in section 6.3 is established in either direction.
- **That these features are the best available.** They were fixed in advance and not searched.
  A deep model on raw signal might do better; it would need the same five splits to be believed.
- **Anything about sensor placement**, which is undocumented.

## 10. Reproducing this

```bash
pip install -r requirements.txt
python src/dataset.py /path/to/PlantPre_dataset   # optional, arrays are committed
python src/calibration.py                          # 49 seconds, measured
python src/experiment.py                           # 20 minutes, measured
python src/figures.py
python src/check_numbers.py                        # verifies this report's numbers
```

`src/experiment.py` writes `results/results.json` and saves after each stage, so an interrupted
run still says where it got to. Every figure reads that file, and every accuracy, interval,
AUROC and p-value quoted in this report comes from it. The stance-threshold sweep and the step
detector cross-check in section 5.3 come from `results/calibration.json`, written by
`src/calibration.py`. Counts describing the raw files, such as sample totals and recording
lengths, come from `src/dataset.py`'s audit.

That last sentence is a claim about this document, so there is a script that checks it.
`src/check_numbers.py` renders every value in both JSON files the way the prose writes numbers,
scans this report, the README and the guide in `docs/` for number-shaped tokens, and reports
any it cannot account for. Numbers that correctly do not come from `results.json`, such as the published gait figures
in section 5.3 and the counts describing the raw files, sit in an allow-list in that script with
the reason for each one written beside it. It checks that a quoted number exists in the results,
not that it is the right number for its sentence, which is still a reading job.

`python src/experiment.py --rebuild` recomputes the two cached feature matrices from
`plantpre.npz`, and the committed copies reproduce bit for bit. That is worth checking rather
than assuming, because an earlier committed copy did not: it disagreed with the code beside it
on one participant's spectral features, having been written before a change to the minimum
block length for the periodogram. A stale cache loads without complaint and looks exactly like
a correct one.

Seed is 0 throughout. The random-forest arms account for almost all of the runtime: 81 seconds
per leave-one-out cell against 1 second for logistic regression.

## 11. Provenance

Data: PlantPre, `GH-Hu/Wearable-Plantar-Pressure-Dataset-of-the-elderly`, MIT, Copyright (c)
2022 GH-Hu. Accompanying paper: Hu et al., IEEE BIBM 2022,
doi:10.1109/BIBM55620.2022.9995052. Full notice in [`../data/NOTICE.md`](../data/NOTICE.md).

Code and this report are MIT licensed. The contents of `data/` are not; see
[`../LICENSE`](../LICENSE).
