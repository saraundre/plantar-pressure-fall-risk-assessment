# 2. From Pressure to Features

> **In this chapter:** what the raw sensor signal looks like, why the sampling rate has to be measured, how walking is divided into phases, how steps are found in the signal, and how a whole walk is summarised as one row of numbers.

## 2.1 The raw signal

Each sensor produces a **time series**: a list of pressure readings, one every twentieth of a second. Adding up the eight sensors of one foot gives that foot's **total load**. As the person walks, the total load rises when the foot is on the ground and falls when it lifts:

```
 load
   ^     ___         ___         ___         ___
   |    /   \       /   \       /   \       /   \        foot on the ground
   |   /     \     /     \     /     \     /     \
   |__/       \___/       \___/       \___/       \___   foot in the air
   +------------------------------------------------------> time
       one stride  one stride  one stride  one stride
```

Two practical details from the real data shape everything that follows:

- **The load never falls to zero in the air.** The sensors stay pressed against the shoe, so a residual load remains even when the foot is lifted, and its level differs from person to person.
- **Two recordings pause in the middle of the walk.** Both belong to the high-risk group. If a feature were computed across the pause, the join would create an artificial jump in one group only, and a model could learn that artefact as if it were a real difference. The code splits each recording into continuous blocks and never measures across a gap.

## 2.2 Why the sampling rate is measured

The **sampling rate** is how many readings are taken per second. Any feature that involves time, such as stride duration or step frequency, depends on it. The dataset does not state its rate anywhere, so `src/dataset.py` measures it from the timestamps: 20 Hz.

Getting this wrong produces no error message. Assume 50 Hz on 20 Hz data and every frequency comes out 2.5 times too high: a real stride rate of 0.86 Hz, one full cycle of one foot, is reported as 2.15 Hz, a number that still looks entirely reasonable. Measuring the rate removes that silent failure.

## 2.3 The gait cycle

Walking repeats a cycle. For one foot, a **stride** runs from one heel strike to the next heel strike of the same foot, and splits into two phases:

| Phase | What happens | Typical share of the cycle |
|---|---|---|
| **Stance** | The foot is on the ground, carrying weight | About 62% |
| **Swing** | The foot is in the air, moving forward | The rest |

Looking at both feet together adds two more ideas:

| Term | Meaning |
|---|---|
| **Double support** | Both feet on the ground at once, at the hand-over from one foot to the other |
| **Single support** | Only one foot on the ground |
| **Duty factor** | The fraction of the cycle a foot spends in stance |

```
 Left foot   |=== stance ====|-- swing --|=== stance ====|-- swing --|
 Right foot  |-- swing --|=== stance ====|-- swing --|=== stance ====|
                       ^^^             ^^^
                  double support  double support
```

These phases are what the gait features measure. Stride-time variability in particular, how much stride time changes from one step to the next, is among the better established gait markers of fall risk.

## 2.4 Finding the steps

To measure stance and swing, the code has to decide, at every reading, whether each foot is on the ground. It does this with a **threshold**: when the total load is above it, the foot is in stance.

Because the residual load in the air differs from person to person (section 2.1), no single fixed threshold works for everyone. So the threshold is **relative**: a fraction of the way up each person's own range of loads, from their 10th to their 90th percentile.

That fraction is the one hand-set constant in the whole feature pipeline, `STANCE_THRESHOLD_FRAC` in `src/features.py`. How it was chosen is one of the most careful parts of the project:

1. Published gait studies of older adults give reference values: a duty factor of about 0.62 to 0.64 and double support of about 0.24 to 0.28 of the cycle.
2. Eleven candidate fractions were tried, and for each one the resulting duty factor and double support were compared against those reference ranges.
3. **Only one value, 0.10, satisfies both.** That is the value used.

The fall-risk labels play no part in that choice. Choosing the threshold that gave the best accuracy would have quietly fitted the answer through a preprocessing step, and it is a different value: the gait arm ties for its best at 0.10 and 0.15, and the accuracy of the 115-feature set peaks at 0.125, not at 0.10. Section 5.3 of the [report](REPORT.md) prints the full sweep so a reader can check this.

## 2.5 Four groups of features

A **feature** is one number that summarises something about the walk. The project computes 117, in four named groups, and uses 115 of them.

| Group | Count | What it describes |
|---|---|---|
| `gait` | 37 | Stride, stance and swing times with their averages and variability, peak load per step, duty factor, stride rate, left-right symmetry, and the double, single and no-support fractions |
| `pressure` | 64 | For each of the 16 sensors: average, spread, 95th percentile, and how often it is in contact |
| `spectral` | 8 | For each foot: the dominant rhythm of the load, how regular that rhythm is, how much of its energy lies in the walking band, and its total energy |
| `cop` | 6 | How concentrated each foot's load is across its eight sensors |

The **gait group is the primary feature set**, and it was fixed before any model was run. Stride-time variability is among the better established markers of fall risk, so the group was chosen for physiological reasons. Fixing it in advance turns its result into a genuine test: had the best-scoring group been picked afterwards, its score would be the winner of a search, and its p-value would mean little.

Two computed features, the step counts for each foot, are left out of every model. They mostly record how long someone was recorded for, which is a property of the session, not of how the person walks.

## 2.6 One row per person

The project summarises each person's whole walk as a single row of features, so the dataset becomes a table of 48 rows. A model learns from rows and is tested on rows, and because each row is one person, a person can never end up on both sides of a test by accident.

There is a tempting alternative: cut each walk into ten-second **windows**, each starting five seconds after the previous one, and treat every window as a separate example. That gives 1,724 rows instead of 48, which looks like far more data. The next chapter shows what that does to the results.

---

Previous: [1. The question](01-the-question.md) | [Guide contents](GUIDE.md) | Next: [3. Testing a model honestly](03-testing-a-model-honestly.md)
