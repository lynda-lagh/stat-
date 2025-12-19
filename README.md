# Heart Rate Risk Prediction – ACPR vs B-spline vs Fourier

## 1. Project overview

- **Goal**: Compare three regression methods (ACPR/PCR, B-spline, Fourier) on synthetic heart-rate signals to predict a cardiovascular risk score (0–100) and 3 risk classes (Low / Medium / High).
- **Languages**: Python (main), plus C++ and R for additional comparisons.
- **Main Python scripts**:
  - `python/generate_heart_rate_data.py` – generate synthetic heart-rate dataset into `data_heart_rate/` and a data overview figure.
  - `python/compare_all_methods.py` – main comparison (ACPR vs B-spline vs Fourier) with aligned model complexity (5 dimensions), scatter plots, 3‑class classification, PCA clusters, robustness to different train/test splits, and CSV output.
  - `python/enhanced_metrics.py` – computes additional metrics (MAE, MAPE, max error, explained variance, risk‑category accuracy).
  - `python/acpr_parallel.py` – ACPR parallelization tests on heart‑rate data with different thread counts (1, 2, 4, 8, 12).
  - `python/create_report_visualizations.py` – generates the detailed figures used in the written report.
  - `python/create_parallel_visualizations.py` and `python/create_parallel_viz_heart_rate.py` – visual summaries of parallelization behavior.
- **Main report**: `post_update_results.md` (detailed explanation of results and figures).

Folder layout (simplified):

- `python/` – all Python code.
- `cpp/` – C++ ACPR implementation (see `cpp/README.md`).
- `data_heart_rate/` – heart-rate CSV files (`X_train.csv`, `y_train.csv`, `X_test.csv`, `y_test.csv`).
- `results/` – CSV result files produced by scripts.
- `visualizations/` – all generated figures for the report.
- `post_update_results.md` – detailed methodological and numerical summary.
- `RUN_ALL_HEART_RATE.bat` – Windows batch script that runs the whole pipeline.

---

## 2. Installation

### 2.1. Python environment

1. Install **Python 3.9+**.
2. Open a terminal in the project root folder (where this `README.md` lives).
3. (Recommended) Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   ```

4. Install the Python dependencies:

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### 2.2. R environment (optional but used in the .bat)

To run the R parts (either via the batch file or manually):

- Install **R** (4.x recommended) from CRAN.
- Ensure the `Rscript` command is available in your PATH (so that `Rscript ...` works in a terminal).
- From the project root, the batch file will call:
  - `Rscript R\compare_all_methods.R`
  - `Rscript R\acpr_parallel.R`

If R is not installed, these steps will simply fail with warnings and the rest of the batch script will continue.

### 2.3. C++ environment (optional but used in the .bat)

To run the C++ ACPR implementation and its parallel version:

- Install a **C++11+ compiler**:
  - On Windows: MinGW (g++) or Visual Studio with C++ support.
- Make sure the compiler is available in the PATH (so that `g++` works) or follow the instructions in `cpp/compile.bat` / `cpp/README.md`.
- The batch file will:
  - Enter `cpp/`, compile and run `acpr.exe` (main ACPR).
  - Optionally compile and run `acpr_parallel.exe` (OpenMP parallel version) via `compile_parallel.bat`.

If you do **not** have C++ installed, you can still use all Python scripts; just do not rely on the C++ steps in the batch file.

---

## 3. Generate or refresh the dataset

From the project root:

```bash
python .\python\generate_heart_rate_data.py
```

This script will:

- Create (or overwrite) the CSV files in `data_heart_rate/`.
- Generate a summary figure `visualizations/generated_heart_rate_data.png`.

If `data_heart_rate/` already exists, you can skip this step and reuse the existing data.

---

## 4. Run the main Python experiments

All commands below assume you run them **from the project root**.

### 4.1. Method comparison (ACPR vs B-spline vs Fourier)

```bash
python .\python\compare_all_methods.py
```

What this does:

- Loads heart-rate data from `data_heart_rate/`.
- Standardizes the signals.
- Trains three comparable models (5 effective dimensions each): ACPR/PCR, B-spline, Fourier.
- Prints train/test metrics (R², RMSE, timing).
- Runs robustness tests with several train/test splits (80/20, 70/30, 60/40).
- Performs **post-regression classification** into 3 risk classes (<30, 30–50, ≥50) and prints classification accuracy.
- Saves results to:
  - `results/python_comparison_results.csv`
  - `visualizations/comparison_scatter.png` (true vs predicted risk scores)
  - `visualizations/classification_accuracy.png` (3-class accuracy per method)
  - `visualizations/risk_class_clusters.png` (PCA clusters of risk classes)

### 4.2. Enhanced metrics

```bash
python .\python\enhanced_metrics.py
```

- Re-runs ACPR, B-spline, and Fourier on the heart-rate data.
- Computes extended metrics (MAE, MAPE, max error, explained variance, risk-category accuracy).
- Prints a formatted comparison table and “winners” per metric.

### 4.3. Parallelization tests (Python)

```bash
python .\python\acpr_parallel.py
```

- Runs ACPR (PCA + linear regression) on the heart-rate data.
- Tests different thread counts (1, 2, 4, 8, 12) using Python `multiprocessing`.
- Reports R², RMSE, execution time, speedup, and efficiency.
- Saves results to: `results/python_parallel_heart_rate.csv`.

### 4.4. Additional visualizations for the report

```bash
python .\python\create_report_visualizations.py
python .\python\create_parallel_visualizations.py
```

These scripts generate the set of figures used in the written report (signal decomposition, method comparison, parallelization analysis, performance tables, etc.) and save them in `visualizations/`.

---

## 5. One-click full pipeline (Windows)

On Windows you can run (almost) the whole workflow via the batch script **after** installing the required tools:

**Prerequisites for running `RUN_ALL_HEART_RATE.bat` successfully:**

- Python 3.9+ with all packages from `requirements.txt` installed.
- (Optional, for extra steps) R installed with `Rscript` available.
- (Optional, for C++) a working C++11 compiler (see `cpp/README.md`).

Then, from the project root, run:

```cmd
RUN_ALL_HEART_RATE.bat
```

This script:

1. Runs the **Python method comparison** (`compare_all_methods.py`).
2. Tries to run the **R method comparison** and **R parallelization** (`R/compare_all_methods.R`, `R/acpr_parallel.R`).
3. Builds and runs the **C++ ACPR implementation** (`cpp/acpr.exe`) and, if possible, the C++ parallelization executable (`cpp/acpr_parallel.exe`).
4. Executes **parallelization tests** in all available languages (Python, R, C++).
5. Generates the main **parallelization visualizations**.

At the end it prints a textual summary and opens the `results/` and `visualizations/` folders.

**If you only care about Python:**

- You can **skip R and C++ installation** completely and just run the Python commands from section 4.
- You may still run `RUN_ALL_HEART_RATE.bat`; the R and C++ parts may fail or be skipped depending on your setup, but the Python comparison and Python parallelization will still run as long as Python + packages are installed.

**If you want everything (Python + R + C++ as in the professor comparison):**

- Install Python + `requirements.txt`.
- Install R (with `Rscript`) and a C++ compiler.
- Then run `RUN_ALL_HEART_RATE.bat` once from the project root to produce all CSVs and visualizations.

---

## 6. Quick French cheat sheet (résumé rapide)

- Ouvrir un **terminal** dans le dossier du projet.
- Créer un environnement et installer les dépendances :

  ```bash
  python -m venv .venv
  .venv\Scripts\activate
  pip install -r requirements.txt
  ```

- Générer (ou régénérer) les données de fréquence cardiaque :

  ```bash
  python .\python\generate_heart_rate_data.py
  ```

- Lancer la comparaison principale ACPR / B-spline / Fourier :

  ```bash
  python .\python\compare_all_methods.py
  ```

- (Optionnel) Lancer les métriques avancées et la parallélisation :

  ```bash
  python .\python\enhanced_metrics.py
  python .\python\acpr_parallel.py
  ```

- Lire l’analyse détaillée dans `post_update_results.md` et utiliser les figures dans `visualizations/` pour le rapport ou la présentation.
