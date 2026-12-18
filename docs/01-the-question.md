# 1. The Question

> **In this chapter:** why fall risk matters, how clinics measure it today, what a pressure-sensing insole records, what is in the dataset, and what its label actually measures.

## 1.1 Falls and balance

Falls are one of the most common causes of injury in older adults, and many of them follow from a gradual loss of balance and walking control. If that loss can be spotted early, exercise programmes, walking aids or changes at home can be put in place before a fall happens.

The difficulty is measurement. Balance changes slowly, and the people who need monitoring most are often the least able to visit a clinic regularly.

## 1.2 How clinics assess fall risk

Two standard clinical tests appear in this dataset.

**The Berg Balance Scale.** A clinician watches the person perform 14 tasks, such as standing up from a chair, standing with eyes closed, turning a full circle and standing on one leg. Each task is scored from 0 to 4, giving a total out of 56. A lower score means poorer balance. The assessment takes a trained clinician 15 to 20 minutes.

**The Timed Up and Go (TUG).** The person stands up from a chair, walks three metres, turns, walks back and sits down, while someone times it with a stopwatch. The result is one number, in seconds. Slower times go with poorer mobility.

| | Berg Balance Scale | Timed Up and Go |
|---|---|---|
| What it measures | Balance across 14 tasks | Mobility in one short task |
| Result | Score out of 56 | Time in seconds |
| Needs | A trained clinician | A chair, a stopwatch, a helper |

Both happen at an appointment. Neither can follow a person through ordinary daily life.

## 1.3 What an insole can record

**Plantar pressure** is the pressure under the sole of the foot. An instrumented insole has small pressure sensors built into it and sits inside the shoe like an ordinary insole. As the person walks, each sensor records how hard that part of the foot presses down, many times a second.

```
 Left insole        Right insole
  .-----.            .-----.
 ( L1 L2 )          ( R1 R2 )
 | L3 L4 |          | R3 R4 |
 | L5 L6 |          | R5 R6 |
  \L7 L8/            \R7 R8/
   '---'              '---'
 8 sensors           8 sensors      (layout shown schematically)
```

The positions in this sketch are illustrative. The dataset names its channels `L1` to `L8` and `R1` to `R8` but does not say where on the foot each one sits, so nothing in this project relies on it.

The appeal is clear: an insole measures passively, while someone simply walks. If an insole recording could tell the same story as a clinical balance test, balance could be watched continuously instead of at occasional appointments.

## 1.4 The dataset

The data is PlantPre, a public dataset published with a 2022 paper on fall-risk assessment from wearable plantar pressure.

| | |
|---|---|
| Participants | 48 older adults, 24 high risk and 24 low risk |
| Sensors | 16, eight under each foot |
| Sampling rate | 20 readings per second (20 Hz) |
| Walking time | 1.8 to 5.0 minutes per person |
| Total readings | 179,818 |
| Recording days | 9, across two campaigns in 2020 and 2021 |
| Clinical table | Age, sex, body size, the Berg items and total, the TUG time, medical history |

Section 3 of the [report](../report/REPORT.md) lists what the upstream dataset does not document, such as the pressure units and the sensor positions, and how this project measured what it needed from the files themselves.

## 1.5 What the label really means

Each participant is labelled high risk or low risk. The label is not a record of who later fell. It comes from the Berg Balance Scale: everyone scoring under 40 is high risk.

```mermaid
flowchart LR
    B["Berg total<br/>(out of 56)"] --> Q{"under 40?"}
    Q -- yes --> H["high risk"]
    Q -- no --> L["low risk"]
```

This has two consequences that run through the whole project:

1. **The real question is narrower than "who will fall".** It is: can a few minutes of insole data tell apart people who score low on a balance test from people who score well?
2. **The Berg score can never be a model input.** It *is* the label. A model given the Berg total would be handed the answer. The README shows this happening, at 95.83%, as a warning rather than a result.

The TUG time is different. It is a separate test, its values for the two groups overlap, and it is a fair comparison point. It turns out to be a demanding one: chapter 4 shows that this single stopwatch number outperforms every set of insole features when one person is left out, and all 115 sensor features together under all three participant-level tests.

---

[Guide contents](README.md) · Next: [2. From pressure to features](02-from-pressure-to-features.md)
