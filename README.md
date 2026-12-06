# PNPM public code

The Paired Narcolepsy PSG–MSLT Dataset (PNPM) pairs overnight polysomnography
(PSG) with daytime Multiple Sleep Latency Test (MSLT) recordings from the same
participants. It includes 103 participants: 52 with narcolepsy and 51 with
non-narcoleptic sleepiness. Sleep-stage annotations accompany both recording
types, allowing sleep to be studied across the overnight recording and daytime
nap opportunities.

This repository provides code for reading the recordings and running two
technical validation experiments: sleep staging from overnight PSG signals and
participant-level narcolepsy classification from MSLT nap signals.

## Scripts

- `read_edf.py`: inspect EDF channels and sampling rates, and read signal windows.
- `validation_psg_staging.py` reads PSG EDF and sleep-stage labels, preprocesses
  signals in memory, and runs participant-level five-fold SVM sleep staging.
- `validation_mslt_detection.py`: extract features from five MSLT naps and perform
  participant-level five-fold narcolepsy classification using logistic regression.

## Installation

Use Python 3.12 and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Data

Extract the PNPM dataset. Files with the same `{ID}` belong to the same
participant.

```text
PNPM/
├── README.md
├── participants.csv
├── PSG/
│   ├── {ID}-P.edf
│   └── {ID}-P-sleep_stages.txt
└── MSLT/
    ├── {ID}-M.edf
    └── {ID}-M-sleep_stages.txt
```

For PSG sleep staging, pass the `PSG/` directory to `--data-root`. The script
reads the EDF recordings and their 30-second sleep-stage labels. For MSLT
classification, pass `MSLT/` to `--edf-dir` and `participants.csv` to
`--participants-csv`. The script uses the nap start times in the CSV.
See the dataset README for field definitions.

## Usage

Run the commands from this repository and replace the example paths with your own.

Inspect an EDF recording:

```bash
python read_edf.py /path/to/recording.edf
```

Run PSG sleep staging using EDF channel names. Selecting both `E1-M2` and
`E2-M2` uses their difference as one input.

```bash
python validation_psg_staging.py --data-root /path/to/PSG --channels C4-M1
python validation_psg_staging.py --data-root /path/to/PSG --channels E1-M2 E2-M2
python validation_psg_staging.py --data-root /path/to/PSG --channels Chin1-Chin2
```

Run MSLT narcolepsy classification using EDF channel names. Selecting both
`E1-M2` and `E2-M2` uses their difference as one input.

```bash
python validation_mslt_detection.py --edf-dir /path/to/MSLT --participants-csv /path/to/participants.csv --channels C4-M1
python validation_mslt_detection.py --edf-dir /path/to/MSLT --participants-csv /path/to/participants.csv --channels E1-M2 E2-M2
python validation_mslt_detection.py --edf-dir /path/to/MSLT --participants-csv /path/to/participants.csv --channels Chin1-Chin2
```

Use `python <script>.py --help` to view additional options.
