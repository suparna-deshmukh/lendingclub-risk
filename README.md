# LendingClub Risk — Loan-Book Risk Analysis

SQL-first analysis of the LendingClub loan book (2007 – Q4 2018): SQL EDA on **100K+ loan records**, engineered borrower features, borrowers segmented into **5 distinct credit-risk profiles** with RFM-style K-Means, and an explainable **logistic-regression default model** with per-segment evaluation.

**Author:** Suparna Deshmukh
**Stack:** Python · DuckDB (SQL) · scikit-learn · pandas · matplotlib

## Headline results

- Five risk profiles spanning realized default rates of **15.4 % → 26.7 %** (`outputs/segment_profiles.csv`).
- Logistic-regression default model: **ROC-AUC 0.729** on the held-out 20 % test set (19,997 loans) — the 0.50 random baseline is the floor, bureau-heavy industry models sit at 0.75–0.85, and this uses application-time features only.
- At its operating threshold (0.64, the precision–recall break-even point where precision ≈ recall ≈ 42 %) the model **identifies ~42 % of actual defaults across the five risk segments** — mean per-segment recall 43.0 %, from 25 % in the safest segment to 57 % in the riskiest — flagging 20 % of the book for review (`outputs/per_segment_metrics.csv`, `outputs/model_summary.json`).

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
    MODEL["04_model.py — feature engineering (affordability ratios, 35-level<br/>sub-grade, bureau history, missingness flags, application context) -> Pipeline: scaler + one-hot +<br/>logistic regression (C chosen by train CV); 80/20 split; ROC-AUC, PR-AUC,<br/>confusion matrix, curves; P-R break-even operating point; PER-SEGMENT AUC + default-identification"]
    OUT[("outputs/ — eda/ (10 CSVs + charts), figures/ (5 eval charts),<br/>segment_profiles.csv, per_segment_metrics.csv, model_summary.json")]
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
- **Application-time features only** — post-origination fields (last FICO pull, total payments, hardship flags) are excluded, so the model reflects information available at approval time. Missingness of bureau fields is kept as an explicit flag, since "no delinquency on record" is itself informative.
- **Explainable model on purpose** — one-hot + logistic regression in a pipeline: per-segment evaluation and top coefficients are the point, not black-box accuracy.
- **Operating point at the precision–recall break-even** — with a 20 % base rate, a fixed 0.5 cutoff is rarely optimal; the threshold is the point where precision and recall are equal (no business-cost assumptions needed). The regularisation strength C is itself chosen by 5-fold CV *inside the training split*, so the test set is never used for tuning.

## How to run

```bash
pip install pandas duckdb scikit-learn matplotlib seaborn numpy

# Skip 01 — data/lc.duckdb already contains the sample:
python 02_eda.py
python 03_segmentation.py
python 04_model.py
```

Paths are resolved relative to the repo, so no configuration edits are needed on any machine.

To regenerate the sample from scratch: download `accepted_2007_to_2018Q4.csv` from the [LendingClub datasets portal](https://www.lendingclub.com/datasets), drop it in `data/`, and run `python 01_load_data.py`.

## Repository layout

```
01_load_data.py          chunked CSV -> 100K sample -> DuckDB
02_eda.py                10 SQL EDA queries -> CSVs + charts
03_segmentation.py       R/F/M features -> K-Means k=5 -> segment profiles
04_model.py              feature engineering + logistic regression + per-segment eval
data/                    loans_100k.parquet, lc.duckdb, loans_segmented.parquet
models/logreg.pkl        trained model
outputs/                 eda/, figures/, segment_profiles.csv, per_segment_metrics.csv, model_summary.json
report_lendingclub.pdf   full write-up · sql_queries_used.pdf — every SQL query, with intent
```
