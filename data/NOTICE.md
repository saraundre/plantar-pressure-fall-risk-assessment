# Data provenance and licence

## Source

Everything in this directory is derived from:

**Wearable Plantar Pressure Dataset of the elderly**
https://github.com/GH-Hu/Wearable-Plantar-Pressure-Dataset-of-the-elderly
MIT License, Copyright (c) 2022 GH-Hu

The dataset accompanies:

> Hu et al., "A Dataset for Falling Risk Assessment of the Elderly using Wearable Plantar
> Pressure", IEEE International Conference on Bioinformatics and Biomedicine (BIBM), 2022.
> https://ieeexplore.ieee.org/document/9995052/

The upstream repository carries the MIT licence, which permits redistribution of the data and
of material derived from it, with the copyright notice preserved. It is preserved in
`UPSTREAM_LICENSE.txt`.

## What is here, and how it differs from upstream

| File | What it is |
|---|---|
| `plantpre.npz` | All 48 recordings converted from `.xls` to arrays. Same numbers, 3.7 MB instead of 55 MB. |
| `label_and_healthy_information.csv` | The clinical table, byte-identical to upstream. |
| `subjects.csv` | Derived: participant id, label, recording date, sample count, measured sampling rate. |
| `features_per_subject.csv` | Derived: the 117 features of `src/features.py`, one row per participant. 115 are modelled; two step counts are held out. |
| `features_per_window.csv` | Derived: the same features recomputed on 1,724 ten-second windows, about 36 per participant, with 50% overlap. Cached so the window-level arms in section 7 of the report re-run without recomputing them. |
| `UPSTREAM_LICENSE.txt` | The upstream MIT licence, verbatim. |

The conversion is lossless and reversible in the sense that matters: `plantpre.npz` holds every
pressure reading and every timestamp from every workbook, in file order, with nothing dropped,
averaged or resampled. `src/dataset.py` does the conversion and prints the checks.

The two derived feature files are a cache and nothing more. `python src/experiment.py --rebuild`
recomputes both from `plantpre.npz`, and the committed copies reproduce bit for bit, all 120
columns and all 48 rows, with no tolerance allowed. That check is worth running rather than
assuming: an earlier committed copy of `features_per_subject.csv` disagreed with the code that
was committed beside it on one participant's spectral features, because the cache predated a
change to the minimum block length for the periodogram. Nothing in the pipeline complained,
because a cache that loads is a cache that looks correct.

The original `.xls` files are **not** redistributed here, because they are 55 MB and are one
`gh repo clone` away at the link above.

## What the upstream repository does not provide

Several things in this project had to be measured from the files, because upstream states none
of them:

- No README, no description, no protocol document, no units file, no sensor layout map. The
  repository is data only.
- The sampling rate is not stated anywhere. It is 20 Hz, measured from the timestamps.
- The pressure units are not stated. Values run from 0 to about 31.25.
- The mapping from the channel names `L1` to `L8` and `R1` to `R8` to anatomical positions on
  the foot is not documented. This project therefore computes no feature that depends on
  knowing it. See the caveat in `cop_features`.

## Human participants

The recordings are of 48 older adults. The clinical table holds sex, age, height, weight, BMI,
Berg Balance Scale items, Timed Up and Go time, fall history and a list of comorbidities, keyed
to a participant number from 0 to 47.

There are no names, no dates of birth, no identifiers beyond that participant number, and no
free-text clinical notes. Nothing has been added here that could narrow a participant down, and
nothing in this project links the data to any other source.
