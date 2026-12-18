# Fall-risk assessment from wearable plantar pressure

Classification of Berg-defined fall-risk group from insole pressure recordings of 48 older adults,
with the train/test split treated as the experimental variable. On identical windows, features
and model, accuracy is **97.68%** when windows are shuffled and **63.92%** when each participant is
kept on one side of the split.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/protocol_comparison_dark.png">
  <img alt="Accuracy under five splits of the same data. Scored per ten-second window: 97.7% with windows shuffled, 63.9% with each person kept whole. Scored per participant: 75.0% leaving one person out, 62.5% leaving one recording day out, 63.6% training on the 2020 cohort and testing on the 2021 one, against a 59.1% floor there." src="figures/protocol_comparison_light.png">
</picture>

## Overview

This section summarises the project without technical background. The sections after it give
the method and full results, and a [learner's guide](docs/GUIDE.md) explains every concept from
scratch.

**Data.** Forty-eight older adults, 24 in a high fall-risk group and 24 not, each walked for two
to five minutes on insoles with eight pressure sensors under each foot, sampled twenty times a
second. A clinical sheet adds age, sex, height, weight, a timed mobility test, a balance
assessment and medical history for each person.

**Label.** Participants scoring under 40 on the Berg Balance Scale, a fourteen-task balance
assessment scored out of 56, form the high-risk group. The label therefore records current
balance, not future falls.

**Evaluation.** A model is trained on people whose group is known and tested on people it has
not seen; only that test score indicates how it would perform on a new patient. Each walk is cut
into overlapping ten-second windows, about 36 per person. If windows from all participants are
shuffled together, the test set contains pieces of walks the model has already been trained on,
and it can score well by recognising the walker without learning anything about balance.

**Result.** With each person kept whole, the sensor data carries real but modest information
about balance group. The single Timed Up and Go time, measured with a stopwatch, outperforms all
115 sensor features. The 97.68% obtainable from a shuffled split largely reflects participant
recognition, not fall-risk assessment.

## Results

All results below use logistic regression on the same 115 sensor features. Only the split
changes.

### Window-level evaluation

Scored per ten-second window on the identical 1,724 windows.

| Split | Accuracy | 95% interval | Floor |
|---|---|---|---|
| Windows shuffled, a fifth held out | **97.68%** (337/345) | [95.5, 99.0] | 50% |
| Each participant's windows kept together | **63.92%** (1102/1724) | [61.6, 66.2] | 50% |

In the shuffled split, **100% of the test windows come from a participant whose other windows
are in the training set**. The grouped split removes that overlap and nothing else. AUROC falls
from 0.998 to 0.679. The grouped split tests every window once, by holding out one participant
at a time across 48 folds, which is why its count is larger.

### Participant-level evaluation

Scored per participant, with one summary vector each.

| Split | Accuracy | 95% interval | Floor |
|---|---|---|---|
| Leave one participant out | **75.00%** (36/48) | [60.4, 86.4] | 50% |
| Leave one recording day out | **62.50%** (30/48) | [47.4, 76.0] | 50% |
| Train on 2020, test on the 2021 cohort | **63.64%** (14/22) | [40.7, 82.8] | 59.1% |

The floor is the accuracy of always predicting the larger group in the test set. The cohort
split clears its floor by one participant out of 22.

### Primary arm

The pre-declared primary arm uses the 37 gait-timing features only, with logistic regression and
leave one participant out. It scores **66.67%** (32/48), interval [51.6, 79.6], permutation
p = 0.022. It is reported in full in the [full report](docs/REPORT.md) section 6.

A random forest was run on every arm for comparison. It wins on one arm by a single participant
and loses on the other four. The full grid of ten feature sets, three splits and two models is
in `results/results.json`.

### Relation to published work

The abstract of the paper that published this dataset reports a Conv-LSTM reaching "up to
95.57%". Its method section was not accessible, so **no claim is made about how that figure was
validated or how its data was split.** These files show that a window-level split reaches that
range and a participant-level split does not.

## Findings on the dataset

### 1. The Berg score defines the label

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/berg_circularity_dark.png">
  <img alt="The two Berg score ranges do not overlap at the cutoff of 40" src="figures/berg_circularity_light.png">
</picture>

Low-risk participants score 42 to 56 and high-risk participants 20 to 39. A single threshold
reproduces all 48 labels, so the Berg total and its fourteen item scores cannot be used as
inputs. An arm given them scores 95.83%, which measures nothing. `src/clinical.py` verifies this
against the files.

### 2. Recording day predicts the label

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/recording_day_confound_dark.png">
  <img alt="Three of the nine recording days hold only one risk group" src="figures/recording_day_confound_light.png">
</picture>

The 48 recordings span nine days, and three of those days hold one risk group only. Predicting
each day's more common group gets 81.25% of the 48 people right, measured on the data it was
derived from. Anything that varies by session, such as insole fitting, sensor drift or recruitment
source, could therefore stand in for the label. The upstream repository documents no protocol,
so these cannot be checked. Holding out whole days closes the shortcut: accuracy falls from
75.00% to 62.50%. The two arms built from many sensor channels lose 6 and 8 participants; the
gait-timing arm and the stopwatch each lose 2.

### 3. Timed Up and Go outperforms the sensor features

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/feature_sets_dark.png">
  <img alt="Accuracy of each input group under leave one participant out" src="figures/feature_sets_light.png">
</picture>

On identical folds, the single Timed Up and Go time scores **83.33%** (40/48), against 75.00%
for all 115 features from sixteen pressure sensors and 66.67% for the gait-timing group. It also
leads under the harder splits: 79.17% holding out whole days and 72.73% on the 2021 cohort. The
intervals overlap ([69.8, 92.5] against [60.4, 86.4]), so this is a consistent ordering across
three splits, not a proven separation. On these folds the insole features do not reach the
stopwatch's accuracy. Whether they add anything on top of it is untested here: no arm in the
grid fits the two together.

## Conclusions

On 48 participants, plantar pressure during a short walk carries **real but modest** information
about Berg-defined fall-risk group. The primary arm reaches 66.67% (permutation p = 0.022,
interval [51.6, 79.6]) and the 115-feature arm 75.00% under the same folds. One stopwatch
measurement outperforms both on all three participant-level splits.

Two factors bound these results. With 48 participants, intervals are over twenty points wide, so
the dataset cannot rank two feature sets that differ by eight. The single hand-set constant in
the feature pipeline moves the primary arm across 18.75 points, most of that interval,
so preprocessing contributes uncertainty comparable to sample size. Section 5.3 of the report
measures both.

The gap at the top of this page is not in doubt: tested on unseen participants, no sensor arm
approaches the 97.68% that a window-level split produces.

## Limitations

- **Falls are not predicted.** The Berg Balance Scale measures current balance, and the dataset
  holds no follow-up.
- **The published Conv-LSTM result is not assessed.** Its method section was not accessible.
- **Sample size is small.** Leaving aside the circular Berg arm, intervals on the 48-participant arms
  are 22 to 30 points wide and the 22-participant ones 39 to 44. Answering the question properly would need several hundred
  participants.
- **Generalisation to a new cohort is not shown.** Trained on 2020 and tested on 2021, the widest
  sensor arm beats the majority rule by one person out of 22, on an interval that contains it.
- **Sensor placement is unknown.** The channel-to-anatomy mapping is undocumented, so no feature
  depends on it.

## Repository structure

```
src/dataset.py        reads the 48 .xls workbooks, measures the sampling rate, caches to .npz
src/features.py       117 features per participant in 4 groups, 115 modelled
src/clinical.py       the clinical table, the circularity check, the baseline matrices
src/protocol.py       the splits, Clopper-Pearson intervals, the permutation test
src/experiment.py     the grid: 10 feature sets x 3 splits x 2 models, the primary arm, the windows
src/figures.py        every figure, read from results.json so a caption cannot drift
src/calibration.py    the stance-threshold sweep, its sensitivity, the step-detector cross-check
src/check_numbers.py  checks every number in the documentation against the results files
figures/              the four figures, each in a light and a dark version
docs/                 the full technical report and a learner's guide to the concepts behind it
data/                 the converted dataset, the cached feature matrices, the licence notice
results/              results.json, every arm
```

## Reproducing the results

```bash
pip install -r requirements.txt
python src/dataset.py /path/to/PlantPre_dataset   # only if data/plantpre.npz is missing
python src/calibration.py                          # settles the one hand-set constant
python src/experiment.py
python src/figures.py
python src/check_numbers.py                        # every number here, against results.json
```

The cached arrays are committed, so the second line is optional. On the development machine
`src/experiment.py` took 20 minutes 15 seconds, mostly in the random-forest arms, and
`src/calibration.py` took 49 seconds. Every number in the tables and figures comes from
`results/results.json`; the stance-threshold sweep and step-detector cross-check are in
`results/calibration.json`.

To check the central result without re-running the experiment:

```bash
python -c "import json;r=json.load(open('results/results.json'));w=r['window_level_contrast'];\
print('same windows, shuffled     ', round(w['accuracy']*100,2));\
print('same windows, split by person', round(w['grouped_by_participant']['accuracy']*100,2));\
print('per participant, 115 features', round(r['grid']['all_sensor | leave_one_subject_out | logreg']['accuracy']*100,2))"
```

## Data and licence

PlantPre, from [GH-Hu/Wearable-Plantar-Pressure-Dataset-of-the-elderly](https://github.com/GH-Hu/Wearable-Plantar-Pressure-Dataset-of-the-elderly),
MIT licensed: 48 older adults, 24 high risk and 24 low risk, 16 pressure sensors at 20 Hz, two to
five minutes of walking each, 179,818 samples in total. The upstream repository has no README,
protocol, units or sensor layout map; [data/NOTICE.md](data/NOTICE.md) records what was converted
and what remains undocumented.

Code here is MIT. The contents of `data/` are not; see [LICENSE](LICENSE).

## Glossary

**Recording and clinical**

| Term | Meaning in this repository |
|---|---|
| Plantar pressure | Pressure under the sole of the foot, measured here by sixteen sensors in a pair of insoles. |
| Gait | The way a person walks: the timing of their steps and the forces under their feet. |
| Stance and swing | The two phases of each step: time with the foot on the ground, and time with it in the air. |
| Double support | The moments when both feet are on the ground at once. |
| Berg Balance Scale | A fourteen-task balance assessment scored out of 56. Scores under 40 define the high-risk group here. |
| Timed Up and Go | Stand from a chair, walk three metres, turn, return, sit. Scored in seconds. |
| Window | A ten-second slice of a walk, each starting five seconds after the last, so neighbours share half their readings. 1,724 in total, about 36 per person. |
| Feature | One number summarising a window or a whole walk, such as average stride time. 117 are computed from the sensors and 115 used; the two step counts are excluded because they mostly reflect recording length. |

**Modelling**

| Term | Meaning in this repository |
|---|---|
| Classifier | The model that learns the rule separating the two groups. Logistic regression throughout, fitting one weight per feature. |
| Random forest | A more flexible model built from many decision trees, run beside the classifier on every arm for comparison. |
| Training and testing | A model learns from training examples and is scored on test examples it has not seen. Only the test score counts. |
| Split | The rule deciding which recordings train the model and which test it. |
| Fold | One train-and-test round. Leave one participant out means 48 folds, each testing a different person. |
| Leakage | Information about the test examples reaching the model during training. It inflates the score without raising an error. |
| Arm | One complete run: a set of inputs, a split and a model. |
| Primary arm | The arm named before any model was run: the 37 gait-timing features, logistic regression, leave one participant out. |
| Cohort | A group recorded together; here, the 2020 and 2021 recording campaigns. |

**Reading the results**

| Term | Meaning in this repository |
|---|---|
| Floor | The score from always guessing the larger group. 50% when the test set is balanced. |
| Sensitivity and specificity | The share of truly high-risk people the model identifies, and the share of truly low-risk people it correctly clears. |
| AUROC | How well the model ranks people by risk, from 0.5 (chance) to 1.0 (perfect). It judges the ordering, not where the cut is drawn. |
| 95% interval | The range the true accuracy plausibly lies in, given how many cases were scored. Narrow for thousands of cases, wide for 48. |
| Permutation p-value | The share of 20,000 label shuffles that match or beat the real result. p = 0.022 means about 2%. |
| On the data it was derived from | Measured on the same recordings the rule was built from, so an upper bound, not a result. |
| n=48 | Forty-eight participants. Leaving aside the circular Berg arm, every interval on a 48-participant result here is 22 to 30 points wide, and the 22-participant cohort arms are 39 to 44. The window-level intervals are narrow only because they count 1,724 windows from the same 48 people. |
| Conv-LSTM | A type of neural network, considerably larger than the classifier used here, used by the paper that published this dataset. |
