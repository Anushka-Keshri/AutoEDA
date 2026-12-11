# AutoEDA

AutoEDA is a course project that provides a dual-mode platform for exploratory
data analysis. Upload a CSV to run a predefined cleaning-and-analysis pipeline
or choose individual operations and their options in Custom mode.

## Features

- **Automatic mode:** runs the complete ordered pipeline with one click.
- **Custom mode:** select cleaning and analysis operations, choose columns for
  analysis, and configure supported options.
- **Cleaning summary:** inspect operation logs, details tables, and before/after
  dataset metrics.
- **Analysis results:** view statistics, missing-value and duplicate reports,
  distributions, flagged outliers, correlations, and skewness.
- **Downloads:** export the cleaned dataset as CSV and the results as a
  standalone HTML report.

Outliers are flagged, not automatically removed. The original uploaded
dataframe is preserved while operations run on copies.

## Requirements

- Python 3.10 or newer
- Dependencies listed in `requirements.txt`

## Setup

Open PowerShell in the project directory and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, either adjust the execution
policy for your user or use the virtual environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the app

From the project directory:

```powershell
streamlit run app.py
```

Streamlit opens the app in your browser. Upload a CSV, select Automatic or
Custom mode, then generate the report.

## Operations

| Operation | Description |
|---|---|
| Standardize column names | Convert column names to unique snake_case names. |
| Normalize fake missing values | Convert common placeholders such as `NA`, `?`, `-`, `null`, and empty strings to missing values. |
| Clean string values | Trim whitespace and optionally lowercase string values. |
| Fix data types | Convert numeric-like and date-like values when parsing is sufficiently reliable. |
| Drop empty rows and columns | Remove rows and columns that contain only missing values. |
| Duplicate report | Count exact duplicate rows and report their percentage. |
| Remove duplicate rows | Keep the first occurrence of each exact row. |
| Missing-value report | Report missing counts and percentages by column before imputation. |
| Handle missing values | Drop high-missing columns and then impute, drop rows, or preserve missing values using the selected strategy. |
| Summary statistics | Summarize numeric and categorical columns. |
| Distributions | Create numeric histograms and categorical frequency charts. |
| Outlier detection | Flag numeric outliers using IQR or Z-score; rows are not removed. |
| Correlation heatmap | Visualize Pearson or Spearman correlations between numeric columns. |
| Skewness report | Calculate and interpret skewness for numeric columns. |

## Run tests

Install the requirements, then run:

```powershell
python -m pytest -q
```

## Project layout

```text
app.py                 Streamlit interface
operations.py          Operation implementations, registry, and shared models
runner.py              Ordered pipeline execution
charts.py              Plotly chart helpers
report.py              Standalone HTML report generation
ui.py                  Streamlit presentation helpers and styles
tests/                 Automated tests and a small CSV fixture
.streamlit/config.toml  Streamlit theme
```

The `.gitignore` excludes local environments, caches, secrets, and uploaded or
generated datasets. The small `tests/sample_messy.csv` fixture is explicitly
kept for the automated tests; do not commit private or sensitive datasets.
