# LendingClub Risk — Loan-Book Risk Analysis

SQL-first analysis of the LendingClub loan book (2007 – Q4 2018): EDA on 100K+ loans, borrower segmentation into **5 risk profiles** with K-Means, and an explainable **logistic-regression default model** evaluated per segment.

**Author:** Suparna Deshmukh
**Stack:** Python · DuckDB (SQL) · scikit-learn · pandas · matplotlib

**Live:** none — local, script-based analysis pipeline (all outputs committed).

## The question

1. **Where does default risk live in the data?** — ten SQL EDA queries over grade, DTI, income, utilization and more.
2. **Can borrowers be grouped into meaningful risk segments?** — RFM-style features + K-Means (k=5), segments labelled by *actual* default rate.
3. **Can a simple, explainable model predict defaults and rank segments correctly?** — logistic regression in a sklearn pipeline, evaluated overall and per segment.

## System design

```mermaid
flowchart TD
    RAW["accepted_2007_to_2018Q4.csv (~2M loans, ~1.6 GB)<br/>LendingClub datasets portal — NOT committed"]
    LOAD["01_load_data.py — reads in 100K chunks (never fully in memory),<br/>keeps clear-outcome loans, builds is_default label,<br/>reproducible 100,000-row sample (seed 42)"]
    DB[("data/loans_100k.parquet + data/lc.duckdb<br/>(sample loaded for direct SQL)")]
    EDA["02_eda.py — 10 SQL queries on DuckDB:<br/>default rate overall / by grade / home ownership / employment length /<br/>utilization / inquiries / income decile, interest by grade,<br/>DTI defaulters vs non-defaulters, amount by purpose"]
    SEG["03_segmentation.py — R/F/M features via SQL -> standardize -><br/>K-Means k=5 -> segments labelled by realized default rate"]
    MODEL["04_model.py — Pipeline: scaler + one-hot + logistic regression<br/>80/20 split; ROC-AUC, PR-AUC, confusion matrix, curves;<br/>PER-SEGMENT metrics; top-coefficient charts"]
    OUT[("outputs/ — eda/ (10 CSVs + charts), figures/,<br/>segment_profiles.csv, per_segment_metrics.csv")]
    PKL["models/logreg.pkl — saved model"]

    RAW --> LOAD --> DB
    DB --> EDA
    DB --> SEG
    DB --> MODEL
    EDA --> OUT
    SEG --> OUT
    MODEL --> OUT
    MODEL --> PKL
```

**Key decisions**

- **Chunked loading** — the 2M-row CSV never loads fully into memory; a seeded 100K-row sample (Parquet + DuckDB) is committed so scripts 2–4 run without the raw file.
- **Segments labelled by realized default rate**, not arbitrary K-Means indices — the profiles are interpretable by construction.
- **Explainable model on purpose** — one-hot + logistic regression in a pipeline: per-segment evaluation and top coefficients are the point, not black-box accuracy.

## Results (from committed `outputs/`)

- **Five risk profiles** spanning realized default rates of **15.4 % → 26.7 %** (`outputs/segment_profiles.csv`).
- Logistic-regression default model with overall and **per-segment** ROC-AUC / PR-AUC (`outputs/per_segment_metrics.csv`); top-coefficient charts in `outputs/figures/`.
- Ten EDA query results as CSVs + charts in `outputs/eda/`.

## How to run

```bash
pip install pandas duckdb scikit-learn matplotlib seaborn numpy

# Skip 01 — data/lc.duckdb already contains the sample:
python 02_eda.py
python 03_segmentation.py
python 04_model.py
```

To regenerate the sample: download `accepted_2007_to_2018Q4.csv` from the [LendingClub datasets portal](https://www.lendingclub.com/datasets), drop it in `data/`, and update the CONFIGURATION paths at the top of `01_load_data.py`.

> Scripts carry absolute paths in a `CONFIGURATION` block at the top — point them at your copy of the folder first.

## Repository layout

```
01_load_data.py          chunked CSV -> 100K sample -> DuckDB
02_eda.py                10 SQL EDA queries -> CSVs + charts
03_segmentation.py       R/F/M features -> K-Means k=5 -> segment profiles
04_model.py              logistic regression pipeline + per-segment eval
data/                    loans_100k.parquet, lc.duckdb, loans_segmented.parquet
models/logreg.pkl        trained model
outputs/                 eda/, figures/, segment_profiles.csv, per_segment_metrics.csv
report_lendingclub.pdf   full write-up · sql_queries_used.pdf — every SQL query, with intent
```
