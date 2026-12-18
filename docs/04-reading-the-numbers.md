# 4. Reading the Numbers

> **In this chapter:** what accuracy does and does not tell you, the measures used alongside it, how uncertainty is calculated for a small sample, how a permutation test works, and what the results of this project add up to.

## 4.1 Accuracy and its floor

**Accuracy** is the share of test cases the model classifies correctly. It is written here beside the count it came from, such as 75.00% (36/48), so the reader always knows how many cases stand behind it.

An accuracy means nothing without a point of comparison. The **floor** is what a model would score by ignoring the data and always guessing whichever group is larger. With 24 high-risk and 24 low-risk people, the floor is 50%. In the 2021 cohort, 13 of 22 are high risk, so always guessing "high risk" already scores 59.1%, and a model has to beat that, not 50%.

## 4.2 Sensitivity and specificity

Accuracy treats both kinds of mistake as equal. For a screening tool they are not.

| Measure | Question it answers |
|---|---|
| **Sensitivity** | Of the people who really are high risk, what share did the model catch? |
| **Specificity** | Of the people who really are low risk, what share did the model correctly clear? |

A screening tool that misses high-risk people, low sensitivity, fails in the direction that matters most, because those are the people who needed help. Section 6.1 of the report gives both measures for the feature sets it lists, and `results/results.json` holds the full grid.

## 4.3 AUROC

Logistic regression produces a risk score, and a cut-off turns that score into "high" or "low". Accuracy depends on where that cut-off sits. The **AUROC** (area under the receiver operating characteristic curve) ignores the cut-off and asks a different question: if you pick one high-risk and one low-risk person at random, how often does the model give the high-risk person the higher score?

| AUROC | Meaning |
|---|---|
| 0.5 | No better than a coin |
| 1.0 | Every high-risk person ranked above every low-risk person |

The two measures can disagree usefully. On the 2021 cohort, the gait model's AUROC is 0.701, close to the 0.707 it reaches leaving one participant out, while its accuracy sits on the floor. That pattern says the model still *ranks* new people reasonably, but its cut-off, learned on 26 people from 2020, sits in the wrong place for the next 22.

## 4.4 Confidence intervals

An accuracy measured on 48 people is an estimate. Test a different 48 people from the same population and it would come out somewhat different. A **95% confidence interval** comes from a procedure that brackets the true accuracy in 95 of every 100 studies run this way. A wide interval means this study could not pin the accuracy down.

Because every accuracy here is a count of correct answers out of a total, the project uses the **Clopper-Pearson** exact binomial interval, which is built directly from that count. It is preferred to the popular bootstrap, which breaks down at the extremes: resample 48 correct out of 48 and every resample is still 48 out of 48, giving an interval of zero width, when a single unobserved failure would have moved the estimate.

The width of an interval depends on how many cases were scored:

| Scored on | Example | 95% interval |
|---|---|---|
| 48 people | 75.00% (36/48) | [60.4, 86.4] |
| 1,724 windows | 63.92% (1102/1724) | [61.6, 66.2] |

The window interval looks far more precise, but those 1,724 windows come from the same 48 people, so they are not 1,724 independent pieces of evidence. The person-level interval is the honest one, and at 48 people it is over twenty points wide. That width is the main limit on what this dataset can show: it can reveal a gap of 33.76 points, but it cannot rank two feature sets that differ by eight.

## 4.5 Permutation tests

A **permutation test** asks: could this accuracy have happened by luck? It answers by destroying the real link between features and labels and seeing how well chance does:

```mermaid
flowchart LR
    A["Shuffle the labels<br/>at random"] --> B["Score the model's<br/>predictions against them"]
    B --> C["Repeat<br/>20,000 times"]
    C --> D["p-value = share of shuffles<br/>that match or beat the real score"]
```

For the primary arm, p = 0.022: about 2% of shuffles did as well as the real result. That makes the signal unlikely to be luck, though not overwhelmingly so.

## 4.6 What the numbers add up to

Put together, the results of this repository say four things clearly.

**1. How a model is tested sets the headline.** The same windows, features and model score 97.68% or 63.92% depending only on whether people are kept apart. That 33.76-point gap is far larger than any uncertainty in the data, so it is the project's firmest finding.

**2. Plantar pressure carries a real but modest signal.** Tested on unseen people, the pre-declared gait arm scores 66.67% (32/48), with p = 0.022 and an interval of [51.6, 79.6]. All 115 sensor features reach 75.00% (36/48).

**3. A stopwatch beats the insoles.** The single Timed Up and Go time scores 83.33% (40/48). That is ahead of every insole feature set when one person is left out, and ahead of all 115 sensor features under all three participant-level tests: 83.33% against 75.00% leaving one person out, 79.17% against 62.50% leaving one day out, and 72.73% against 63.64% on the new cohort. On this dataset, one minute with a stopwatch carries more information about Berg-defined balance than a few minutes of insole data.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/feature_sets_dark.png">
  <img alt="Accuracy of each input group under leave one participant out. The single Timed Up and Go time is highest at 83.33%, all 115 sensor features reach 75.00%, the gait-timing group 66.67%, and the spectral group falls below the 50% floor." src="../figures/feature_sets_light.png">
</picture>

**4. Preprocessing is part of the result.** The one hand-set constant, the stance threshold, moves the primary arm between 47.92% and 66.67% across its sweep. At 48 participants, a preprocessing choice can matter as much as the choice of features.

The natural next step is a larger study: several hundred participants, recorded with a documented protocol, with real fall follow-up as the label, and evaluated with the same participant-level, day-level and cohort-level splits used here.

---

Previous: [3. Testing a model honestly](03-testing-a-model-honestly.md) | [Guide contents](GUIDE.md)
