# Animal Behavior ML

Machine learning application for classifying cattle behavior from accelerometer recordings, originally developed as an internship pilot project and refactored into a modular Python application.

## Features

- Import semicolon-delimited CSV recordings, including files with metadata before the header.
- Export recordings by class without altering the source files.
- Visualize acceleration, magnitude and derivatives; manually select labeled windows in a PyQt5 desktop interface.
- Extract 49 statistical features from seven signals.
- Train a Keras neural network (170 hidden units, five output classes) or a Random Forest baseline.
- Evaluate held-out data using accuracy, precision, recall, F1-score and confusion matrices.
- Save models, metrics, feature importance plots and TensorBoard logs (Keras).
- Run the same pipeline from the command line; generate synthetic demonstration data.

**Stack:** Python · NumPy · scikit-learn · TensorFlow/Keras · Matplotlib · PyQt5 · pytest

## Run the application (Windows)

Install [Python 3.11](https://www.python.org/downloads/) (64-bit) and Git. In PowerShell:

```powershell
git clone https://github.com/Werzaide/Animal-Behavior-ML.git
cd Animal-Behavior-ML
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[gui]"
.\.venv\Scripts\python.exe -m appwiseware gui
```

You can also download the repository as a ZIP from **Code → Download ZIP**, extract it and open PowerShell in the extracted folder (skip the clone and cd commands). The virtual environment commands do not require activation.

### Try the included sample

1. Click **Abrir CSV…** and select `data/sample_recording.csv`.
2. Leave the window duration at 2 seconds and sample rate at 20 Hz.
3. Select **forest** under Modelo and **chronological** under Divisão.
4. Click **Treinar janelas selecionadas…** and select the `artifacts` folder for results.

The CSV contains 400 samples from one original pilot recording (80 contiguous samples per class). Only acceleration, labels and relative timing are retained; names, metadata and absolute dates are omitted, and separate segments are spaced apart. It is suitable for a smoke test, not a meaningful evaluation of model performance.

### Linux / macOS

```bash
git clone https://github.com/Werzaide/Animal-Behavior-ML.git
cd Animal-Behavior-ML
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[gui]"
python -m appwiseware gui
```

### Command-line quick demo

In the activated virtual environment (on Windows replace `python` with `.\.venv\Scripts\python.exe`):

```bash
python -m appwiseware inspect data/sample_recording.csv
python -m appwiseware train data/sample_recording.csv --backend forest --split chronological
```

Generate three independent synthetic recordings to demonstrate the recording-level split:

```bash
python examples/generate_demo.py
python -m appwiseware train data/demo/demo_1.csv data/demo/demo_2.csv data/demo/demo_3.csv --backend forest
```

For Keras neural-network training, install the optional extra with `python -m pip install -e ".[gui,ml]"`, then select `keras` in the GUI or use `--backend keras` in the CLI. For tests, install `python -m pip install -e ".[dev]"`. TensorFlow availability depends on your platform. Interface labels are currently in Portuguese.

## Data and methodology

CSV input requires `timestamp` (milliseconds), `AccX`, `AccY`, `AccZ`, and a label column (`expected outcome` / `expected` by default, or `class` using `--label-column class`).

| Class | Behavior |
| --- | --- |
| 1 | Eating |
| 2 | Moving |
| 3 | Standing |
| 6 | Ruminating |
| 7 | Laying down |

Classes 0, 4 and 5 are excluded. The default window is 2 seconds at a nominal 20 Hz. Incomplete windows, label changes and time discontinuities are handled before feature extraction.

Seven signals (X, Y, Z, acceleration magnitude, and three derivatives) are summarized using minimum, maximum, mean, RMS, standard deviation, skewness and excess kurtosis. Constant signals are handled explicitly.

By default, complete recordings are separated between training and testing to reduce leakage. Use independent recordings, preferably from different animals; do not combine original recordings with exports derived from them. The chronological split supports a single recording but cannot establish generalization across animals. Neural-network normalization is fitted only on training data. The nominal sampling interval is used rather than resampling irregular signals.

## Outputs

Each training run produces a separate directory under `artifacts/`:

```text
artifacts/<run-id>/
├── model.keras           # or model.joblib
├── metrics.json
├── confusion_matrix.png
├── feature_importance.png
└── logs/                 # Keras only
```

## Repository structure

```text
Animal-Behavior-ML/
├── appwiseware/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── data.py
│   ├── features.py
│   ├── training.py
│   └── gui.py
├── examples/generate_demo.py
├── tests/test_pipeline.py
├── docs/migration.md
├── data/
├── artifacts/
├── .github/workflows/tests.yml
├── .gitignore
├── pyproject.toml
└── README.md
```

The internal package retains its original name for compatibility.

## Tests

```bash
python -m pytest -q
```

Tests cover CSV parsing, label selection, exports, invalid inputs, time discontinuities, feature extraction, recording isolation and Random Forest training. The GUI and TensorFlow are optional and are not covered by this suite. Synthetic-data metrics are demonstrations, not evidence of real-world performance.

## Status and rights

Experimental research prototype; not validated for veterinary or production monitoring. No complete original recordings, historical trained models, logs, internal Git history or credentials are distributed. A limited, de-identified sample derived from a pilot recording is included for demonstration. No distribution license has been assigned; third-party rights must be respected. See [migration notes](docs/migration.md) for details.
