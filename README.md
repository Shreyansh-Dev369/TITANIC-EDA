# Titanic — A Data-Driven Investigation of Passenger Survival

Project 01 for the **InternCircle Data Science & AI Internship**.

An exploratory statistical study of the 891-row `seaborn-data` Titanic passenger extract, paired with a reproducible Python pipeline, an executed Jupyter notebook, automated tests, CI checks, and a static HTML/CSS/JS research publication ready for GitHub Pages.

## Project Overview

This repository examines how recorded passenger attributes—sex, ticket class, age, fare, family size, solo travel status, embarkation port, and missing-data patterns—relate to observed survival outcomes aboard the RMS *Titanic*.

The project is strictly **exploratory**. It does not fit predictive classifiers or claim causal effects from historical observational records. Instead, it emphasizes transparent data-quality auditing, exact denominators, binomial confidence intervals, appropriate non-parametric or contingency-table tests, and honest documentation of confounding and missingness.

## Project Features

- **Immutable raw dataset verification** using SHA-256 checksum validation (`src/data_loader.py`).
- **Data-quality audit** covering missing counts and percentages, exact duplicate profiles created by omitted identifiers, Tukey 1.5 × IQR outlier diagnostics, categorical distributions, and programmatic verification of six redundant columns (`src/data_quality.py`).
- **Leak-free feature engineering** producing `family_size`, `family_group`, `is_alone`, `age_group` (retaining `Missing age` explicitly), `fare_band`, and clean display labels without touching the target variable (`src/feature_engineering.py`).
- **Statistical analysis across ten research questions** with 95% Wilson score confidence intervals, Pearson chi-square tests with Cramér's V (plus Fisher's exact test for 2×2 tables), two-sided Mann-Whitney U tests with rank-biserial correlation, confounding cross-tabulations, and a non-redundant Spearman/Pearson correlation matrix (`src/analysis.py`).
- **Eleven static figures** generated at 200 DPI directly from computed DataFrames using a consistent deep-navy, warm-ivory, and muted-crimson palette (`src/visualization.py`).
- **Single-source static report generator** injecting every figure, metric, test result, and checksum straight from `data/processed/summary.json` into `reports/site/index.html` (`src/build_report.py`).
- **Automated validation** with 31 `pytest` tests (`tests/test_analysis.py`, `tests/test_site.py`), Ruff lint configuration (`pyproject.toml`), and GitHub Actions workflows (`.github/workflows/quality.yml`, `.github/workflows/deploy.yml`).

## Dataset

- **File:** `data/raw/titanic.csv` (immutable input; never modified by scripts)
- **Source:** [`mwaskom/seaborn-data` — `titanic.csv`](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv)
- **Retrieved:** 2026-12-31
- **Dimensions:** 891 rows × 15 columns (57,018 bytes)
- **SHA-256:** `81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2`
- **Column breakdown:** 6 numeric (`survived`, `pclass`, `age`, `sibsp`, `parch`, `fare`), 2 boolean (`adult_male`, `alone`), and 7 categorical/text (`sex`, `embarked`, `class`, `who`, `deck`, `embark_town`, `alive`).
- **Provenance and limitations:** See [`data/raw/SOURCE.md`](data/raw/SOURCE.md). This extract omits `name`, `ticket`, and raw `cabin` codes (keeping only cabin deck letter `deck`), excludes crew and passengers outside the 891-row subset, and contains 107 extra exact-duplicate rows across 53 repeated profiles due to the missing identifiers.

## Research Questions

1. What proportion of passengers survived?
2. Did survival differ by sex?
3. Did passenger class relate to survival?
4. How did age relate to survival?
5. How did fares differ by survival outcome?
6. Did family size relate to survival?
7. Did travelling alone relate to survival?
8. Did embarkation port show differences?
9. How did age and sex patterns interact?
10. What data quality limitations affect interpretation?

## Technology Stack

- **Language:** Python 3.11+ (verified locally on Python 3.14.6; CI targets Python 3.12)
- **Data & Statistics:** NumPy, pandas, SciPy
- **Visualization & Imaging:** Matplotlib, Seaborn, Pillow
- **Notebook Execution:** Jupyter (`ipykernel`, `nbclient`, `nbconvert`, `nbformat`)
- **Quality & Testing:** pytest, Ruff
- **Static Website:** Semantic HTML5, modern CSS, vanilla JavaScript (no frontend framework, backend, or database)
- **Automation:** GitHub Actions (`quality.yml` and `deploy.yml` for GitHub Pages)

## Repository Structure

```text
TITANIC-EDA/
├── .github/
│   └── workflows/
│       ├── deploy.yml                        # Deploy reports/site/ to GitHub Pages
│       └── quality.yml                       # Ruff lint + pytest CI checks
├── data/
│   ├── raw/
│   │   ├── SOURCE.md                         # Provenance, checksum, and schema notes
│   │   └── titanic.csv                       # Immutable raw dataset (891 × 15)
│   └── processed/
│       ├── summary.json                      # Single source of truth for report metrics
│       └── titanic_enriched.csv              # Dataset with engineered features
├── notebooks/
│   └── 01_titanic_exploratory_analysis.ipynb # Executed end-to-end EDA notebook
├── reports/
│   ├── figures/                              # 11 generated analytical PNG charts (200 DPI)
│   └── site/                                 # Self-contained static publication for Pages
│       ├── assets/
│       │   ├── css/styles.css
│       │   ├── images/
│       │   │   ├── figures/                  # Synced copies of reports/figures/*.png
│       │   │   └── rms-titanic-southampton-1912.jpg
│       │   └── js/main.js
│       ├── index.html
│       └── README.md
├── src/
│   ├── __init__.py
│   ├── analysis.py                           # Q1–Q10 summaries, Wilson CIs, hypothesis tests
│   ├── build_report.py                       # Static HTML generator from summary.json
│   ├── config.py                             # Paths, constants, palette, attribution metadata
│   ├── data_loader.py                        # Loader, SHA-256 verification, schema checks
│   ├── data_quality.py                       # Missingness, duplicates, outliers, redundancy
│   ├── feature_engineering.py                # Reproducible leak-free derived columns
│   ├── pipeline.py                           # End-to-end CLI entrypoint
│   └── visualization.py                      # Matplotlib/Seaborn chart generation
├── tests/
│   ├── test_analysis.py                      # Unit, edge-case, stats, and figure tests
│   └── test_site.py                          # HTML, relative path, alt text, and parity tests
├── .gitignore
├── pyproject.toml                            # Ruff and pytest configuration
├── requirements.txt                          # Runtime, notebook, test, and lint dependencies
└── README.md
```

## Installation

Supported Python versions: **Python 3.11–3.14** (tested on Windows with Python 3.14.6; CI runs Python 3.12 on Ubuntu).

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Project

### 1. Execute the complete reproducible pipeline

Validates `data/raw/titanic.csv`, generates `data/processed/titanic_enriched.csv`, writes all 11 charts into `reports/figures/`, copies them into `reports/site/assets/images/figures/`, writes `data/processed/summary.json`, and rebuilds `reports/site/index.html`:

```powershell
python -m src.pipeline
```

### 2. Execute the Jupyter notebook from a clean kernel

```powershell
python -m nbconvert --to notebook --execute --inplace notebooks/01_titanic_exploratory_analysis.ipynb
```

Notebook location: [`notebooks/01_titanic_exploratory_analysis.ipynb`](notebooks/01_titanic_exploratory_analysis.ipynb)

### 3. Preview the static website locally

```powershell
python -m http.server 8000 --directory reports/site
```

Then open `http://127.0.0.1:8000/`.

## Testing and Linting

```powershell
python -m ruff check src tests
python -m pytest -v
```

> Note on Windows restricted temp directories: if `pytest` reports a permission error accessing another account's temp folder, pass `--basetemp=.pytest_tmp` and remove `.pytest_tmp` afterward.

## Key Calculated Findings

All values below are reproduced from `data/processed/summary.json` (generated from `data/raw/titanic.csv`, `n = 891`):

- **Overall survival (Q1):** `342 / 891` passengers survived (`38.38%`, 95% Wilson CI `35.25%–41.62%`); `549` did not survive (`61.62%`).
- **By sex (Q2):** Female `233 / 314` (`74.20%`, CI `69.09%–78.73%`) vs. Male `109 / 577` (`18.89%`, CI `15.91%–22.29%`) — Pearson χ² = `260.72`, df = `1`, p `< 0.0001`, Cramér's V = `0.5409` (Fisher's exact p `< 0.0001`).
- **By passenger class (Q3):** 1st Class `136 / 216` (`62.96%`), 2nd Class `87 / 184` (`47.28%`), 3rd Class `119 / 491` (`24.24%`) — χ² = `102.89`, df = `2`, p `< 0.0001`, Cramér's V = `0.3398`. Cross-tabulated with sex, 1st-class females survived at `96.81%` (`91 / 94`), 3rd-class females at `50.00%` (`72 / 144`), and 3rd-class males at `13.54%` (`47 / 347`).
- **Age (Q4):** Across `714` known-age rows (`177` missing), overall median age is `28.0` years for both survivors (`IQR 19.0–36.0`) and non-survivors (`IQR 21.0–39.0`); Mann-Whitney U = `57,682.0`, p = `0.160`, rank-biserial r = `-0.0618`. Grouping by life stage reveals non-linearity: Child (0–12) `40 / 69` (`57.97%`), Teen (13–17) `21 / 44` (`47.73%`), Young Adult (18–35) `146 / 384` (`38.02%`), Middle Adult (36–59) `76 / 191` (`39.79%`), Older Adult (60+) `7 / 26` (`26.92%`); known-age group χ² = `12.69`, df = `4`, p = `0.013`, V = `0.1333`.
- **Fare (Q5):** Median fare for survivors was `£26.00` (`IQR £44.52`) vs. `£10.50` (`IQR £18.15`) for non-survivors; Mann-Whitney U = `129,951.5`, p `< 0.0001`, rank-biserial r = `+0.3842`. Fifteen rows carry a `£0` fare (`1` survived). Tukey's 1.5 × IQR rule flags `116` high-fare outliers above `£65.63`.
- **Family size (Q6) and travelling alone (Q7):** Small families (`2–4`) survived at `169 / 292` (`57.88%`), solo travellers (`1`) at `163 / 537` (`30.35%`), and large families (`5+`) at `10 / 62` (`16.13%`) — χ² = `74.54`, df = `2`, p `< 0.0001`, V = `0.2892`. Overall, passengers travelling with family survived at `179 / 354` (`50.56%`) vs. `30.35%` alone (χ² = `36.00`, p `< 0.0001`, V = `0.2010`).
- **Embarkation port (Q8):** Cherbourg (C) `93 / 168` (`55.36%`), Queenstown (Q) `30 / 77` (`38.96%`), Southampton (S) `217 / 644` (`33.70%`); known-port χ² = `26.49`, df = `2`, p `< 0.0001`, V = `0.1726`. Strong confounding: `50.6%` of Cherbourg passengers held 1st-class tickets vs. `19.7%` at Southampton and `2.6%` at Queenstown. Two missing-port rows (`2 / 2` survived, both 1st class) are reported separately and excluded from the port bar chart.
- **Age × Sex interaction (Q9):** Boys aged 0–12 survived at `21 / 37` (`56.76%`), more than three times the rate of young adult men aged 18–35 (`44 / 251`, `17.53%`). Girls aged 0–12 survived at `19 / 32` (`59.38%`), while adult women aged 18–35 survived at `102 / 133` (`76.69%`). Small cells (e.g., women aged 60+, `4 / 4`) are flagged with asterisks in Figure 10.
- **Data quality & missingness (Q10):** `deck` is missing in `688 / 891` rows (`77.22%`), `age` in `177 / 891` (`19.87%`), and `embarked`/`embark_town` in `2 / 891` (`0.22%`). Missingness is non-random: rows with recorded `deck` survived at `67.00%` (`136 / 203`) vs. `29.94%` (`206 / 688`) when missing (χ² = `89.43`, p `< 0.0001`, V = `0.3168`); rows with recorded `age` survived at `40.62%` (`290 / 714`) vs. `29.38%` (`52 / 177`) when missing (χ² = `7.11`, p = `0.008`, V = `0.0893`). Exact duplicate matching flags `107` extra rows (`12.01%`), left intact because omitted personal identifiers prevent separating distinct passengers.
- **Non-redundant correlations:** Spearman rank correlations with `survived` across the seven non-duplicate variables are `female` (`+0.543`), `pclass` (`-0.340`), `fare` (`+0.324`), `parch` (`+0.138`), `sibsp` (`+0.089`), and `age` (`-0.053`).

## Visualizations

Selected outputs generated under `reports/figures/`:

![Survival Rate by Recorded Sex](reports/figures/02_survival_by_sex.png)

![Survival Rate by Passenger Ticket Class](reports/figures/03_survival_by_pclass.png)

![Survival Rate by Family Size and Grouped Travelling Party](reports/figures/08_family_size_survival.png)

![Survival Rate by Age Group and Sex](reports/figures/10_age_sex_interaction.png)

![Spearman Correlation Matrix of Non-Redundant Variables](reports/figures/11_correlation_heatmap.png)

All eleven figures (`01_overall_survival.png` through `11_correlation_heatmap.png`) are stored in `reports/figures/` and embedded interactively in `reports/site/index.html`.

## Website

The static editorial website is built into [`reports/site/`](reports/site/index.html) using relative asset paths so it deploys cleanly under a GitHub Pages repository subpath via [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml).

- **GitHub repository:** <https://github.com/Shreyansh-Dev369/TITANIC-EDA>
- **Local preview:** `python -m http.server 8000 --directory reports/site`
- **GitHub Pages deployment:** Configured via [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml). Enable **Settings → Pages → Build and deployment → Source: GitHub Actions** to publish `reports/site/` (expected project URL: `https://shreyansh-dev369.github.io/TITANIC-EDA/` — verify after the workflow completes).
- **Streamlit Community Cloud:** Entrypoint [`streamlit_app.py`](streamlit_app.py) is provided for interactive deployment on `share.streamlit.io`. Set **Branch** to `main` and **Main file path** to `streamlit_app.py`. Run locally with `streamlit run streamlit_app.py`.

## Methodology

1. **Integrity check:** Every pipeline run verifies the raw CSV against its documented SHA-256 hash and enforces schema/range validation (valid `survived` and `pclass` domains, non-negative `age` and `fare`, required columns).
2. **Explicit missingness:** Missing values are never imputed silently. `Missing age` appears as its own category in age-group outputs, and missingness-vs-survival associations are tested directly.
3. **Collinearity control:** Six exact mirror/derived columns (`class`, `alive`, `embark_town`, `who`, `adult_male`, `alone`) are verified programmatically (0 mismatches each) and excluded from the correlation matrix alongside `family_size` (`sibsp + parch + 1`).
4. **Statistical discipline:** Proportions use Wilson score 95% intervals; categorical associations use Pearson chi-square with Cramér's V (plus Fisher's exact test for 2×2 tables); skewed continuous distributions use two-sided Mann-Whitney U tests with rank-biserial correlation.
5. **Reproducible publishing:** All report tables, prose metrics, and test statistics are rendered directly from `data/processed/summary.json`, verified against `reports/site/index.html` by `tests/test_site.py`.

## Limitations

- Historical observational records cannot establish isolated causal relationships.
- This 891-row subset omits crew members and unrecorded passengers.
- Non-random missingness (`deck` `77.22%`, `age` `19.87%`) biases complete-case analyses upward.
- Without `name`, `ticket`, or raw `cabin`, `107` extra exact-duplicate rows cannot be safely deduplicated.
- Group variables co-vary strongly (for example, embarkation port and passenger class); shared group tickets can also distort individual `fare` values.
- Spearman correlation only captures monotonic pairwise association and misses non-linear thresholds such as child survival or the inverted-U family-size curve.

## Licensing Status

No `LICENSE` file has been added yet pending the project author's choice of open-source license for original code and prose. Third-party assets retain their original terms:

- Dataset (`data/raw/titanic.csv`): redistributed via `mwaskom/seaborn-data`; see [`data/raw/SOURCE.md`](data/raw/SOURCE.md).
- Archival photograph (`reports/site/assets/images/rms-titanic-southampton-1912.jpg`): **Public domain** (`PD-old-100-expired`), photographed by Francis Godolphin Osbourne Stuart on 10 April 1912 via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:RMS_Titanic_3.jpg).

## References and Attribution

- Dataset source: [mwaskom/seaborn-data — `titanic.csv`](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv)
- Archival hero photograph: [Wikimedia Commons — `File:RMS Titanic 3.jpg`](https://commons.wikimedia.org/wiki/File:RMS_Titanic_3.jpg) (Francis Godolphin Osbourne Stuart, 10 April 1912, Public domain)
- Technical documentation: [pandas](https://pandas.pydata.org/docs/), [SciPy](https://docs.scipy.org/doc/scipy/), [Seaborn](https://seaborn.pydata.org/), [Matplotlib](https://matplotlib.org/stable/), [Jupyter](https://jupyter.org/documentation), [pytest](https://docs.pytest.org/), [Ruff](https://docs.astral.sh/ruff/)

## Project & Author Information

- **Project:** Titanic — A Data-Driven Investigation of Passenger Survival (`DATA INVESTIGATION / 001`)
- **Program:** InternCircle Data Science & AI Internship — Project 01
- **Git repository config:** Shreyansh Tripathi (`dev.shreyansh369@gmail.com`)
