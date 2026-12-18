# Fall-risk assessment from wearable plantar pressure

Forty-eight older adults walked for a few minutes on insoles carrying sixteen pressure sensors.
Half of them had been placed in a high fall-risk group by a standard balance test, half had not.
Can the pressure data alone tell the two groups apart?

On these files the answer depends almost entirely on how the recordings are divided into
training and test sets. This repository measures by how much.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/protocol_comparison_dark.png">
  <img alt="Accuracy under five splits of the same data. Scored per ten-second window: 97.7% with windows shuffled, 63.9% with each person kept whole. Scored per participant: 75.0% leaving one person out, 62.5% leaving one recording day out, 63.6% training on the 2020 cohort and testing on the 2021 one, against a 59.1% floor there." src="figures/protocol_comparison_light.png">
</picture>

## Start here, in plain words

If you do not work with machine learning, this section is the whole project. Everything after it
is the same story with the method attached.

**What was recorded.** Forty-eight older adults, 24 in a high fall-risk group and 24 not. Each
walked for roughly two to five minutes wearing insoles with eight pressure sensors under each
foot, sampled twenty times a second. That gives 179,818 rows of sensor readings. Alongside it
comes a clinical sheet, one row per person, holding age, sex, height, weight, a timed mobility
test, a balance assessment and some medical history. Those two files are the whole dataset.

**What the label actually means.** It is not a record of who later fell. Each participant was
given the Berg Balance Scale, a fourteen-task balance assessment scored out of 56, and anyone
scoring under 40 was placed in the high-risk group. So the question this dataset can answer is
"can an insole tell who scores low on a balance test", and not "can an insole predict a fall".

**How a model is judged.** A model is a rule learned from examples. It is trained on people
whose group is already known, then tested on people it has not seen, and its score is the share
of those it gets right. Only that second score says whether it would work on a new patient.

**Why a model has to be tested on strangers.** Each walk is cut into ten-second pieces, called
windows, each starting five seconds after the one before it, so neighbouring windows share half
their readings. One person produces about 36 of them, and those 36 look alike, because they are
one person walking once. Tip all 1,724 windows from all 48 people into one pile, shuffle, and
train on most of them, and the model will be tested on pieces of a walk it has already studied
most of. It can score well by recognising the walker. It never has to learn anything about
balance.

**The experiment this repository exists for.** The same 1,724 windows. The same 115 measurements
taken from them. The same model, trained the same way. Two ways of dividing them:

| | Accuracy |
|---|---|
| Windows shuffled, then a fifth held back for testing | **97.68%** (337 of the 345 held back) |
| Each person's windows kept together, so the model is always tested on someone new | **63.92%** (1,102 of all 1,724) |

The second row tests every window exactly once, by holding out one person at a time and
repeating it 48 times. That is why its count is larger. Nothing else differs between the two.

Thirty-four points of that first number were the model recognising people it had met before.

**Scoring whole people instead of pieces.** From here on, each person gets one summary of their
whole walk and one score, so the numbers are no longer comparable to the two above. Held out one
person at a time, the same 115 measurements reach **75.00%** (36 of 48 people).

**It gets harder from there.** Those 48 walks were recorded across nine days. Anything that
differed from one day to the next, and the dataset does not record what did, gives the model a
second way to guess. Hold out a whole day at a time instead of one person and accuracy falls
from 75.00% to **62.50%**, which is six people fewer. Train on the 26 recorded in 2020 and test
on the 22 recorded in 2021, and it gets **63.64%**, or 14 people of 22, where ignoring the data
and calling everyone high risk would get 13. One person better on a sample of 22 is too small a
margin to show anything either way.

**A stopwatch beats the insoles.** The Timed Up and Go test is one minute of work: stand up from
a chair, walk three metres, turn, walk back, sit down, while somebody times it. That single
number, in seconds, scores 83.33% where all 115 sensor measurements score 75.00% on the same
folds, and it stays ahead under both of the harder splits.

None of this says plantar pressure is useless. It says that on 48 people a short walk carries
real but modest information about Berg-defined balance group, that one minute with a stopwatch
carries more, and that a headline of 97.68% can be produced on this dataset without using any
of that information at all.

The ideas behind all of this, from the gait cycle to confidence intervals, are explained from
scratch in the [learner's guide](docs/README.md).

## The headline

Every number in this section comes from the same logistic regression on the same 115 sensor
features. Only the split changes.

**Scored per ten-second window, on the identical 1,724 windows:**

| How the windows are split | Accuracy | 95% interval | Floor |
|---|---|---|---|
| Shuffled at random | **97.68%** (337/345) | [95.5, 99.0] | 50% |
| Every window of a person kept on one side | **63.92%** (1102/1724) | [61.6, 66.2] | 50% |

In the first row, **100% of the test windows come from a participant whose other windows are in
the training set**. The second row removes that and nothing else. The AUROC falls from 0.998 to
0.679 across those two rows.

**Scored per participant, one summary vector each:**

| How the participants are split | Accuracy | 95% interval | Floor |
|---|---|---|---|
| Leave one participant out | **75.00%** (36/48) | [60.4, 86.4] | 50% |
| Leave one recording day out | **62.50%** (30/48) | [47.4, 76.0] | 50% |
| Train on 2020, test on the 2021 cohort | **63.64%** (14/22) | [40.7, 82.8] | 59.1% |

"Floor" is what you would score by ignoring the data and always guessing whichever group is
larger in that test set. The last row clears its floor by one participant, on 22 of them, which
settles nothing.

The pre-declared primary arm uses fewer inputs than any of these: the 37 gait-timing features only,
logistic regression, leave one participant out. It scores **66.67%** (32/48), interval
[51.6, 79.6], permutation p = 0.022. It is reported in full in
[report/REPORT.md](report/REPORT.md) section 6.

A random forest was run on every arm as well, and it is not what produced any of this. It wins
on one arm by a single participant and loses on the other four. The whole grid, ten feature sets
against three splits under both models, is in `results/results.json`.

For context, the abstract of the paper that published this dataset says its Conv-LSTM reached
"up to 95.57%". The abstract was all that could be read here; the method section was behind a
paywall, so **no claim is made about how that figure was validated or how its data was split.**
What these files show is that a window-level split reaches that range and a participant-level
split does not.

## Three things worth knowing before modelling this dataset

### 1. The Berg score defines the label, so it can never be an input

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/berg_circularity_dark.png">
  <img alt="The two Berg score ranges do not overlap at the cutoff of 40" src="figures/berg_circularity_light.png">
</picture>

Low-risk participants score 42 to 56. High-risk participants score 20 to 39. The ranges do not
touch, and a single threshold reproduces all 48 labels exactly. Any model handed the Berg total
or its fourteen item scores is being handed the answer in advance: that arm scores 95.83% here
and it measures nothing at all. `src/clinical.py` checks this against the files instead of
assuming it.

### 2. The recording day predicts the label on its own

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/recording_day_confound_dark.png">
  <img alt="Three of the nine recording days hold only one risk group" src="figures/recording_day_confound_light.png">
</picture>

The 48 recordings were made across nine days, and three of those days hold one risk group
only. A rule that just names each day's more common group gets 81.25% of the 48 people right,
measured on the data it was derived from. Anything that
varies by session could therefore stand in for the label: how the insoles were fitted that
morning, sensor drift, or where that day's participants came from. The upstream repository
documents no protocol, so which of these apply cannot be checked. Holding out whole days instead
of single participants closes the shortcut, and accuracy falls from 75.00% to 62.50%. Counted in
people rather than points, the two arms built from many sensor channels get 6 and 8 fewer
participants right; the gait-timing arm and the stopwatch each get 2 fewer.

### 3. A stopwatch beats the insole

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/feature_sets_dark.png">
  <img alt="Accuracy of each input group under leave one participant out" src="figures/feature_sets_light.png">
</picture>

On identical folds, the single Timed Up and Go number scores **83.33%** (40/48) against 75.00%
for all 115 features from sixteen pressure sensors, and 66.67% for the gait-timing group. It
scores higher under the harder splits too: 79.17% holding out whole days, 72.73% on the 2021
cohort. The two intervals do overlap ([69.8, 92.5] against [60.4, 86.4]), so this is a consistent ordering
across three splits and not a proven separation. What it does rule out, on this dataset, is the
claim that the insole adds something the stopwatch does not.

## What this repository concludes

On 48 participants, plantar pressure during a short walk carries **real but modest** information
about Berg-defined fall-risk group. The pre-declared primary arm sits at 66.67% with a
permutation p-value of 0.022 and an interval of [51.6, 79.6], so it clears the 50% floor by less than the
width of that interval. The wider 115-feature arm reaches 75.00% under the same folds. One
stopwatch number beats both, on all three participant-level splits.

Two things bound all of it. Forty-eight participants give intervals over twenty points wide, so
this dataset cannot rank two feature sets that differ by eight. And the single hand-set constant
in the feature pipeline moves the primary arm across a nineteen-point range on its own, which is
most of that interval, so the preprocessing is not a smaller source of uncertainty here than the
sample size is. Section 5.3 of the report measures both.

What is not in doubt is the gap at the top of this page: tested on people it has never seen, no
sensor arm comes anywhere near the 97.68% that a window-level split suggests.

## Words used here

**Recording and clinical**

| Term | What it means in this repository |
|---|---|
| Plantar pressure | Pressure under the sole of the foot, measured here by sixteen sensors built into a pair of shoe insoles. |
| Gait | The way a person walks: the timing of their steps and the forces under their feet. |
| Stance and swing | The two phases of each step. Stance is the time a foot spends on the ground, swing the time it spends in the air. |
| Double support | The moments when both feet are on the ground at once. |
| Berg Balance Scale | A fourteen-task balance assessment scored out of 56. Scores under 40 define the high-risk group here. |
| Timed Up and Go | Stand from a chair, walk three metres, turn, return, sit. Scored in seconds. |
| Window | One ten-second slice of a walk, each starting five seconds after the last, so neighbours share half their readings. 1,724 of them, about 36 per person. |
| Feature | One number summarising a window or a whole walk, such as average stride time. 117 are computed from the sensors and 115 are used. The two left out are the step counts, which mostly record how long someone was recorded for rather than how they walk. |

**Modelling**

| Term | What it means in this repository |
|---|---|
| Classifier | The program that learns the rule separating the two groups. Logistic regression throughout here, which fits one weight per feature. |
| Random forest | A more flexible model built from many decision trees. Run beside the classifier on every arm as a comparison. |
| Training and testing | A model learns from training examples and is then scored on test examples it has not seen. Only the test score counts. |
| Split | The rule deciding which recordings train the model and which test it. The subject of this whole repository. |
| Fold | One train-and-test round. "Leave one participant out" means 48 folds, each testing a different person. |
| Leakage | Information about the test examples reaching the model during training. It inflates the score and raises no error. |
| Arm | One complete run: a chosen set of inputs, a split and a model. Every table above is one row per arm. |
| Primary arm | The arm named before any model was run: the 37 gait-timing features, logistic regression, leave one participant out. |
| Cohort | A group recorded together. Here, the 2020 and 2021 recording campaigns. |

**Reading the results**

| Term | What it means in this repository |
|---|---|
| Floor | What you score by ignoring the data and always guessing the larger group. 50% when the test set is balanced. |
| Sensitivity and specificity | Of the truly high-risk people, the share the model caught; of the truly low-risk, the share it correctly cleared. |
| AUROC | How well the model ranks people by risk, from 0.5 (no better than a coin) to 1.0 (perfect). It judges the ordering, not where the cut between the two groups is drawn. |
| 95% interval | The range the true accuracy plausibly sits in, given how many cases were scored. Narrow when thousands were scored, wide when 48 were. |
| Permutation p-value | Scramble the labels 20,000 times and count how often the scrambled version matches or beats the real result. p = 0.022 means about 2% of the time, so the result is unlikely but not rare. |
| On the data it was derived from | Measured on the same recordings the rule was built from, so it is a ceiling and not a result. |
| n=48 | Forty-eight participants, which is small. Every interval on a 48-participant result here is 23 to 30 points wide, and the 22-participant cohort arms are over 40. The two window-level intervals are narrow only because they count 1,724 windows from the same 48 people. |
| Conv-LSTM | A type of neural network, considerably larger than the classifier used here. The paper that published this dataset used one. |

## Layout

```
src/dataset.py     reads the 48 .xls workbooks, measures the sampling rate, caches to .npz
src/features.py    117 features per participant in 4 groups, 115 modelled, reasoning inline
src/clinical.py    the clinical table, the circularity check, the baseline matrices
src/protocol.py    the splits, Clopper-Pearson intervals, the permutation test
src/experiment.py  the grid: 10 feature sets x 3 splits x 2 models, the primary arm, the windows
src/figures.py     every figure, read from results.json so a caption cannot drift
src/calibration.py the stance-threshold sweep, its sensitivity, the step-detector cross-check
src/check_numbers.py checks every number in this README and the report against results.json
figures/           the four figures, each in a light and a dark version
report/REPORT.md   the full write-up: method, reasoning, every result, what it does not show
docs/              a learner's guide: the ideas behind the project, explained from scratch
data/              the converted dataset, the cached feature matrices, the licence notice
results/           results.json, every arm
```

## Reproducing it

```bash
pip install -r requirements.txt
python src/dataset.py /path/to/PlantPre_dataset   # only if data/plantpre.npz is missing
python src/calibration.py                          # settles the one hand-set constant
python src/experiment.py
python src/figures.py
python src/check_numbers.py                        # every number here, against results.json
```

The cached arrays are committed, so the second line is optional. `src/experiment.py` took
20 minutes 15 seconds on the machine it was developed on, almost all of it in the random-forest
arms, and `src/calibration.py` took 49 seconds. Both figures are wall-clock from one run and
will differ on other hardware. Every number in the tables
above and in every figure comes from `results/results.json`, which that script writes.
`src/calibration.py` writes `results/calibration.json`, which carries the stance-threshold
sweep and the step-detector cross-check.

To see the central claim in about ten seconds, without re-running the experiment:

```bash
python -c "import json;r=json.load(open('results/results.json'));w=r['window_level_contrast'];\
print('same windows, shuffled     ', round(w['accuracy']*100,2));\
print('same windows, split by person', round(w['grouped_by_participant']['accuracy']*100,2));\
print('per participant, 115 features', round(r['grid']['all_sensor | leave_one_subject_out | logreg']['accuracy']*100,2))"
```

## Data

PlantPre, from [GH-Hu/Wearable-Plantar-Pressure-Dataset-of-the-elderly](https://github.com/GH-Hu/Wearable-Plantar-Pressure-Dataset-of-the-elderly),
MIT licensed. 48 older adults, 24 high risk and 24 low risk, 16 pressure sensors at 20 Hz,
roughly two to five minutes of walking each, 179,818 samples in total. See
[data/NOTICE.md](data/NOTICE.md) for what was converted and what the upstream repository does
not document, which is most of it: there is no README, no protocol, no units and no sensor
layout map upstream.

Code here is MIT. The contents of `data/` are not; see [LICENSE](LICENSE).

## What this does not establish

- **Nothing about predicting falls.** The Berg Balance Scale measures balance now. It is not a
  record of who later fell, and this dataset holds no follow-up.
- **Nothing about the published Conv-LSTM result.** That paper was not accessible here.
- **Nothing settled at n=48.** Intervals on the 48-participant arms are 23 to 30 points wide
  and the 22-participant ones are over 40. A study meant to answer this question properly would
  need several hundred participants.
- **Nothing about a new cohort.** Trained on 2020 and tested on 2021, the widest sensor arm
  beats the majority rule by one person out of 22, on an interval that contains the majority
  rule comfortably.
- **Nothing about sensor placement.** The channel-to-anatomy mapping is undocumented, so no
  feature here depends on knowing it.
