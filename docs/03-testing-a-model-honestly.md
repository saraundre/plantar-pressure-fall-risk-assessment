# 3. Testing a Model Honestly

> **In this chapter:** how a model is trained and tested, why the test must use unseen people, how information can leak from training into testing, the hidden shortcuts in this dataset, and the controlled comparison at the centre of the repository.

## 3.1 Training and testing

A **model** here is a rule, learned from examples, that takes a row of features and outputs "high risk" or "low risk". It is built in two steps:

1. **Training.** The model is shown examples whose labels are known and adjusts itself to get them right.
2. **Testing.** It is then given examples it has not seen and scored on how many it gets right.

Only the second number matters. A model that has memorised its training examples can score perfectly on them and still fail on anyone new, in the same way someone who has memorised one route through a town can still get lost in the next street. The test exists to measure **generalisation**: how well the model does on the people it will actually meet.

The model used throughout is **logistic regression**, which learns one weight per feature and adds them up to produce a risk score. It is simple, it copes reasonably well when there are many features and few people, and its weights can be read. A **random forest**, a more flexible model built from many decision trees, is run beside it so the results can be compared.

## 3.2 Cross-validation

With only 48 people, setting aside a single test group wastes data and makes the result depend on who happened to be picked. **Cross-validation** solves this by repeating the train-and-test cycle several times, each time holding out a different part of the data, so that everyone is tested exactly once.

The headline protocol here is **leave one participant out**:

```mermaid
flowchart LR
    subgraph R1["Round 1"]
        A1["Train on people 2 to 48"] --> T1["Test on person 1"]
    end
    subgraph R2["Round 2"]
        A2["Train on 1, 3 to 48"] --> T2["Test on person 2"]
    end
    subgraph R48["... Round 48"]
        A3["Train on 1 to 47"] --> T3["Test on person 48"]
    end
```

Each round is called a **fold**. After 48 folds every person has been tested once, by a model that never saw them, and the accuracy is the share of the 48 who were classified correctly.

Leave one participant out was chosen over the more common 5-fold split for a reason specific to small datasets. With 48 people in 5 groups, *which* people land together moves the answer by several points, so a single 5-fold result partly reflects the random seed. Leaving one out has no seed and gives the same answer every time.

One more rule applies inside every fold: anything learned from the data, such as how to fill in a missing value or how to rescale each feature, is learned from the training people only. If the test person's values were used for that, a little information about them would reach the model before it was tested.

## 3.3 Leakage: when the test is not really unseen

**Leakage** is any route by which information about the test examples reaches the model during training. It makes results look better than they are, and it produces no warning. The model trains normally, the accuracy is high, every diagnostic looks healthy.

The most common form with sensor data comes from **windows** (section 2.6 of chapter 2). Cut each walk into ten-second windows and a person yields about 36 of them on average, fewer from a short recording and more from a long one. Neighbouring windows overlap by half and come from one continuous walk, so they look very alike.

Now shuffle all 1,724 windows and split them at random, 80% for training and 20% for testing:

```
 Person 7's walk:  [w1][w2][w3][w4][w5][w6][w7][w8] ...

 Random split:      w1  w2  w3  w4  w5  w6  w7  w8
                    T   T   S   T   T   T   S   T      T = train, S = test

 The test windows w3 and w7 sit between training windows from the same walk.
```

Every person contributes windows to both sides. The model is tested on slices of walks it has mostly already seen, and it can score well simply by recognising the walker. Gait is highly individual, so this is easy, and it says nothing about balance.

## 3.4 The controlled comparison

This repository measures that effect directly. It takes the same 1,724 windows, the same 115 features and the same logistic regression, and changes one thing: whether one person's windows may sit on both sides of the split.

| How the windows are split | Accuracy |
|---|---|
| Shuffled at random, so every person appears in training and testing | **97.68%** (337/345) |
| Each person's windows kept together, tested only on new people | **63.92%** (1102/1724) |

Nothing else differs. The 33.76-point gap is the size of the leak. In the shuffled split, 100% of the test windows come from a participant who is also in the training set.

This is why the project works with one row per person (chapter 2). When the unit of analysis is the person, a person cannot be split across training and testing, and this leak cannot happen.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/protocol_comparison_dark.png">
  <img alt="Accuracy under five splits of the same data. Scored per ten-second window: 97.7% with windows shuffled, 63.9% with each person kept whole. Scored per participant: 75.0% leaving one person out, 62.5% leaving one recording day out, 63.6% training on the 2020 cohort and testing on the 2021 one, against a 59.1% floor there." src="../figures/protocol_comparison_light.png">
</picture>

## 3.5 Hidden shortcuts in this dataset

Keeping people separate closes the biggest leak. Three subtler shortcuts remain, and each one is handled with its own test.

**The label itself.** As chapter 1 explained, the label is the Berg total cut at 40. A model given the Berg scores scores 95.83%, and it measures nothing. The Berg columns are therefore never used as inputs.

**The recording day.** The 48 walks were recorded on 9 days, and 3 of those days hold people from only one risk group. A rule that simply names each day's more common group gets 81.25% right on the data it was built from. Anything that differed between sessions, such as how the insoles were fitted that day, could therefore stand in for the label. The fix is **leave one recording day out**: hold out a whole day at a time, so the model is always tested on a day it has never seen. For the 115 sensor features, accuracy falls from 75.00% to 62.50%.

**The cohort.** The data comes from two campaigns, 2020 and 2021. Training on the 26 people from 2020 and testing on the 22 from 2021 asks whether the model survives a new group recorded months later. The 115-feature model scores 63.64% (14/22), against a floor of 59.1% for always guessing the larger group in that test set.

```mermaid
flowchart TD
    Q["Is the score real?"] --> P{"Same person in<br/>train and test?"}
    P -- yes --> X1["Identity leak:<br/>use one row per person"]
    P -- no --> D{"Same recording day<br/>in train and test?"}
    D -- yes --> X2["Session shortcut:<br/>leave one day out"]
    D -- no --> C{"Same cohort?"}
    C -- yes --> X3["Cohort effects:<br/>train 2020, test 2021"]
    C -- no --> OK["Hardest, most honest test"]
```

## 3.6 Deciding in advance

One more protection is not a split at all. Before any model was run, the project named its **primary arm**: the 37 gait features, logistic regression, leave one participant out. Its result, 66.67% (32/48), is the one the project stands behind as a test.

Every other combination is reported too: ten feature sets, three splits and two models, in `results/results.json`. Reporting the full grid, including the arms that score badly, means no number in the README is the survivor of a search.

---

Previous: [2. From pressure to features](02-from-pressure-to-features.md) | [Guide contents](GUIDE.md) | Next: [4. Reading the numbers](04-reading-the-numbers.md)
