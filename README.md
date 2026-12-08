# Differentially Private Temporal Flow Matching (DP-TFM) for Safer Fraud Detection

> **Current Status:** Stages 1–4 implemented — Sparkov chronological preprocessing, Opacus DP-SGD Latent Flow Matching with CFG, TSTR/MIA/Wasserstein/FDR/unlearning evaluation, and the interactive Streamlit dashboard (`app/streamlit_app.py`) are ready to run locally.

## Research Overview & Objectives

Financial fraud detection systems rely on highly sensitive transaction histories characterized by extreme class imbalance, evolving temporal patterns, and strict data-privacy regulations. Sharing or augmenting raw transaction logs risks exposing personally identifiable or behavioral financial information.

This research investigates **Differentially Private Temporal Flow Matching (DP-TFM)** as a principled generative framework for producing synthetic, privacy-preserving temporal transaction sequences that improve downstream fraud detection without compromising individual user privacy.

### Core Research Objectives

1. **Temporal Generative Modeling via Flow Matching**
   Model continuous-time velocity fields over multivariate financial transaction sequences using Flow Matching, capturing temporal dependencies and rare fraud dynamics without adversarial training instability.
2. **Formal Differential Privacy Guarantees**
   Train the generative model under $(\varepsilon, \delta)$-Differential Privacy using DP-SGD and formal privacy accounting via **Opacus**, ensuring rigorous upper bounds on individual record leakage.
3. **Privacy-Utility Trade-off Evaluation**
   Benchmark synthetic transaction sequences across multiple privacy budgets ($\varepsilon$) using standard **Scikit-learn** fraud classifiers under:
   - *Real-only* (baseline)
   - *Synthetic-only* (Train on Synthetic, Test on Real / TSTR)
   - *Real + Synthetic* (privacy-preserving minority-class augmentation)
4. **Interactive Research Dashboard**
   Provide a local **Streamlit** interface to inspect privacy budgets, temporal distribution fidelity, and downstream fraud-detection metrics (PR-AUC, ROC-AUC, F1, precision-at-recall).

## Tech Stack

- **Language:** Python 3.11
- **Deep Learning & Generative Modeling:** PyTorch
- **Differential Privacy:** Opacus
- **Baseline Fraud Classifiers & Metrics:** Scikit-learn
- **Data Processing:** Pandas, NumPy, SciPy
- **Visualization & Dashboard:** Streamlit, Matplotlib
- **Configuration & Testing:** PyYAML, pytest

All components run **locally** without paid APIs or cloud services.

## Project Structure

```text
DP-TFM-Fraud-Detection/
├── app/                # Future Streamlit research dashboard
├── data/
│   ├── raw/            # Immutable raw transaction datasets (gitignored)
│   └── processed/      # Chronologically split & windowed sequences (gitignored)
├── outputs/            # Checkpoints, synthetic samples, and reports (gitignored)
├── scripts/            # CLI entry points for preprocessing, training, and evaluation
├── src/
│   ├── data/           # Data ingestion, chronological splits, scaling, windowing
│   ├── models/         # Temporal Flow Matching architecture & ODE solvers
│   ├── privacy/        # Opacus PrivacyEngine integration & epsilon/delta accounting
│   ├── training/       # Standard & DP-SGD training loops and sampling pipelines
│   ├── evaluation/     # Scikit-learn baselines, TSTR evaluation, statistical checks
│   └── utils/          # YAML config loading, seeding, logging, device utilities
├── tests/              # Unit & integration tests (leakage, DP compatibility, metrics)
├── .gitignore          # Python & ML artifact exclusions
├── config.yaml         # Centralized model, privacy, training, and evaluation config
├── README.md           # Project documentation
└── requirements.txt    # Initial Python 3.11 dependencies
```

## Dataset (Kaggle Sparkov Fraud Detection)

The pipeline trains on `fraudTrain.csv` and tests on `fraudTest.csv` from
[kartik2112/fraud-detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
(1,296,675 train / 555,719 test transactions, 983 cards). Both files are gitignored, so place them in `data/raw/`:

- `data/raw/fraudTrain.csv` — training source, partitioned chronologically into train/val (70:15 ratio)
- `data/raw/fraudTest.csv` — held-out test source; must start strictly after the validation split or the
  leakage guard in `split_chronologically` aborts the run (the Kaggle split already satisfies this:
train ends 2013-06-21 12:13:37, test starts 2013-06-21 12:14:25)

```powershell
pip install kaggle
kaggle datasets download -d kartik2112/fraud-detection -p data/raw --unzip
```

## Local Setup (Python 3.11)

Create and activate a Python 3.11 virtual environment, then install dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Quick Start & End-to-End Pipeline (Windows PowerShell)

1. **Stage 1 — Preprocess & Window Sparkov Histories (`src/data/`):**
   ```powershell
   # Fast 50-card smoke-test subset:
   .\.venv\Scripts\python.exe scripts/preprocess.py --sample

   # Full dataset (1.29M train + 555K test transactions):
   .\.venv\Scripts\python.exe scripts/preprocess.py
   ```
2. **Stage 2 — Train Latent Autoencoder & DP-SGD Temporal Flow Matching (`src/models/`, `src/privacy/`, `src/training/`):**
   ```powershell
   # Fast 2-epoch smoke test:
   .\.venv\Scripts\python.exe scripts/train_dp_tfm.py --smoke-test

   # Full training run using config.yaml:
   .\.venv\Scripts\python.exe scripts/train_dp_tfm.py
   ```
3. **Stage 3 — Evaluate TSTR Utility, Privacy (RDP/MIA), Fidelity, Fairness & Unlearning (`src/evaluation/`):**
   ```powershell
   .\.venv\Scripts\python.exe scripts/evaluate_dp_tfm.py --smoke-test
   ```
4. **Stage 4 — Launch Interactive Research Dashboard (`app/`):**
   ```powershell
   .\.venv\Scripts\streamlit.exe run app/streamlit_app.py --server.port 8501
   ```
5. **Run All Unit Tests (`tests/`):**
   ```powershell
   .\.venv\Scripts\pytest.exe -v
   ```




**fast run**
cd DP-TFM-Fraud-Detection
 py -3.11 -m venv .venv
 .\.venv\Scripts\Activate.ps1
 python -m pip install --upgrade pip
 .\.venv\Scripts\streamlit.exe run app/streamlit_app.py