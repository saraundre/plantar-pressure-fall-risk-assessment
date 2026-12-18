# Learner's Guide

This guide teaches the ideas behind this repository from the ground up. It is written for a reader who has not worked with gait data, wearable sensors or machine learning evaluation before, and it explains each idea before showing where the project uses it.

The [README](../README.md) gives the results. The [full report](REPORT.md) gives the method and every number. This guide sits between them: it explains why the method is built the way it is, so that the results make sense.

## Chapters

| # | Chapter | Covers |
|---|---|---|
| 1 | [The question](01-the-question.md) | Falls and balance, how clinics assess risk, wearable insoles, the dataset, what the label really means |
| 2 | [From pressure to features](02-from-pressure-to-features.md) | Sensor signals, sampling rate, the gait cycle, step detection, the four feature groups |
| 3 | [Testing a model honestly](03-testing-a-model-honestly.md) | Training and testing, cross-validation, leakage, hidden shortcuts, the controlled comparison |
| 4 | [Reading the numbers](04-reading-the-numbers.md) | Accuracy and its floor, sensitivity, AUROC, confidence intervals, permutation tests, what the results add up to |

## Full technical report

[REPORT.md](REPORT.md) is the complete write-up: the dataset and what it leaves undocumented, the method and the reasoning behind each choice, every result split by split, and what the project does and does not establish.

Every number quoted in this guide is checked by `src/check_numbers.py` against the result files, the same way as the README and the report. The check confirms that a number exists in the results, not that it is the right number for the sentence it sits in, and it does not read inside fenced diagrams.

## The project in one picture

```mermaid
flowchart LR
    subgraph Clinic
        B["Berg Balance Scale<br/>score out of 56"] --> L["Label<br/>high risk if under 40"]
    end
    subgraph Walk["A few minutes of walking"]
        I["Insoles<br/>8 sensors per foot"] --> S["Pressure signals<br/>20 readings a second"]
    end
    S --> F["Features<br/>stride time, load, symmetry ..."]
    F --> M["Model"]
    L --> M
    M --> E{"How is it tested?"}
    E -->|"windows shuffled"| H["looks excellent"]
    E -->|"new people only"| R["the real answer"]
```

The last step is the subject of the whole repository. The same data, features and model give very different accuracies depending on how the test is set up, and chapter 3 explains why.
