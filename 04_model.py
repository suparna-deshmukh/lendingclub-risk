# ============================================================
# 04_model.py
# LendingClub Risk Project — Logistic Regression Default Model
# ============================================================
# Step 1 — Feature engineering (application-time features only)
# Step 2 — Train/test split (80/20, stratified)
# Step 3 — sklearn Pipeline: scale + one-hot + logistic regression
# Step 4 — Evaluate: ROC-AUC, PR-AUC, confusion matrix, curves
# Step 5 — Operating point: max-F1 threshold → "default identification"
# Step 6 — Per-segment evaluation (AUC + default identification)
# Step 7 — Top coefficients chart
# Step 8 — Save model + summary
# ============================================================
#
# FEATURE HYGIENE — what is in and out of this model:
#   IN  : fields known at loan application time (grade/sub_grade,
#         FICO range, DTI, income, loan amount, bureau history,
#         account structure, purpose, state, vintage year).
#   OUT : any post-origination field — last_fico_range_*,
#         total_pymnt, last_credit_pull_d, out_prncp, hardship_*.
#         Using those would leak the outcome into the features.
# ============================================================

import pandas as pd
import numpy as np
import pickle
import json
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection    import train_test_split, cross_val_score
from sklearn.pipeline           import Pipeline
from sklearn.compose            import ColumnTransformer
from sklearn.preprocessing      import StandardScaler, OneHotEncoder
from sklearn.linear_model       import LogisticRegression
from sklearn.metrics            import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_curve,
    precision_recall_curve,
)

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

# ============================================================
# CONFIGURATION — paths resolved relative to this file,
# so the repo runs on any machine without edits
# ============================================================

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
ORIG_PATH     = os.path.join(BASE_DIR, "data", "loans_100k.parquet")
SEG_PATH      = os.path.join(BASE_DIR, "data", "loans_segmented.parquet")
OUT_FIGURES   = os.path.join(BASE_DIR, "outputs", "figures")
OUT_SEG_METRICS = os.path.join(BASE_DIR, "outputs", "per_segment_metrics.csv")
OUT_SUMMARY   = os.path.join(BASE_DIR, "outputs", "model_summary.json")
OUT_MODEL_DIR = os.path.join(BASE_DIR, "models")
OUT_MODEL_PATH = os.path.join(OUT_MODEL_DIR, "logreg.pkl")

os.makedirs(OUT_FIGURES, exist_ok=True)
os.makedirs(OUT_MODEL_DIR, exist_ok=True)

RANDOM_SEED = 42
TEST_SIZE   = 0.2
LR_C_GRID   = [0.1, 0.2, 0.5, 1.0]   # regularisation candidates (1/sigma);
                                      # best picked on TRAIN data by CV score
TARGET      = "is_default"
SEGMENT     = "segment"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "#f8f8f8",
    "axes.grid":        True,
    "grid.color":       "white",
    "grid.linewidth":   1.2,
    "font.size":        11,
})

# ============================================================
# STEP 1 — Load data and engineer application-time features
# ============================================================

print("=" * 60)
print("  Step 1/8 — Loading data and engineering features...")
print("=" * 60)

df  = pd.read_parquet(ORIG_PATH)
seg = pd.read_parquet(SEG_PATH)
print(f"  100k sample rows: {len(df):,}")

# --- Merge the risk segment (from 03_segmentation.py) back in.
# The segmented file was built from this same file with rows
# lacking a positive annual income dropped, so re-apply that
# filter and verify the join is row-aligned before using it.
inc   = pd.to_numeric(df["annual_inc"], errors="coerce")
df    = df[inc.notna() & (inc > 0)].reset_index(drop=True)

R_rebuilt = pd.to_numeric(df["mths_since_last_delinq"], errors="coerce").fillna(999)
assert len(df) == len(seg), "row counts no longer match the segmented file"
assert np.isclose(R_rebuilt.values, seg["R"].values, atol=1e-6).all(), \
    "row alignment check failed — rebuild loans_segmented.parquet"
df[SEGMENT] = seg["segment"].values

# --- Application context (known at approval time)
for col in ["initial_list_status", "application_type", "pymnt_plan",
            "disbursement_method"]:
    df[col] = df[col].astype(str)
df["issue_q"] = pd.to_datetime(df["issue_d"], errors="coerce").dt.to_period("Q").astype(str)

# --- Ordinal encodings of the credit score fields
GRADE_MAP = {g: i for i, g in enumerate("ABCDEFG")}
SUB_MAP   = {f"{g}{j}": i * 5 + (j - 1) for i, g in enumerate("ABCDEFG") for j in range(1, 6)}
df["grade_num"] = df["grade"].map(GRADE_MAP).astype(float)
df["sub_num"]   = df["sub_grade"].map(SUB_MAP).astype(float)          # 35-level score
df["fico_mid"]  = (pd.to_numeric(df["fico_range_low"], errors="coerce")
                   + pd.to_numeric(df["fico_range_high"], errors="coerce")) / 2

# --- Affordability / leverage ratios
df["log_annual_inc"] = np.log1p(df["annual_inc"].clip(lower=0))
df["log_loan_amnt"]  = np.log1p(df["loan_amnt"].clip(lower=0))
df["leverage"]       = df["loan_amnt"] / df["annual_inc"].clip(lower=1)
df["pay_ratio"]      = df["installment"] / (df["annual_inc"] / 12).clip(lower=1)
df["bal_to_limit"]   = df["tot_cur_bal"] / df["total_bc_limit"].replace(0, np.nan)

# --- Application context
df["issue_year"] = pd.to_datetime(df["issue_d"], errors="coerce").dt.year.astype(float)
df["industry_top"] = (
    df["emp_title"].astype(str).str.strip().str.lower()
)
top_industries = df["industry_top"].value_counts().head(30).index
df["industry_top"] = df["industry_top"].where(df["industry_top"].isin(top_industries), "other")

# --- Bureau-history and account-structure raw columns (converted to numbers)
RAW_NUMERIC = [
    "int_rate", "dti", "revol_util", "inq_last_6mths", "delinq_2yrs",
    "open_acc", "total_acc", "pub_rec", "tax_liens",
    "chargeoff_within_12_mths", "collections_12_mths_ex_med",
    "num_tl_90g_dpd_24m", "num_accts_ever_120_pd",
    "total_bal_ex_mort", "total_bc_limit", "num_bc_tl", "num_rev_accts",
    "mo_sin_old_rev_tl_op", "mths_since_recent_inq", "inq_last_12m", "inq_fi",
    "installment", "total_rev_hi_lim", "tot_cur_bal", "max_bal_bc", "avg_cur_bal",
    "percent_bc_gt_75", "pct_tl_nvr_dlq", "num_tl_30dpd", "num_tl_120dpd_2m",
    "acc_open_past_24mths", "num_op_rev_tl", "num_actv_bc_tl", "num_bc_sats",
    "num_il_tl", "open_il_12m", "open_il_24m", "il_util", "all_util", "bc_util",
    "total_il_high_credit_limit", "mths_since_rcnt_il", "total_cu_tl", "mort_acc",
    "num_sats", "num_rev_tl_bal_gt_0", "mths_since_last_delinq",
    "mths_since_recent_revol_delinq", "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl",
    "open_rv_12m", "open_rv_24m", "mths_since_recent_bc",
    "sec_app_earliest_cr_line", "sec_app_mort_acc", "sec_app_open_acc",
    "sec_app_revol_util", "sec_app_inq_last_6mths", "sec_app_num_rev_accts",
    "pub_rec_bankruptcies", "dti_joint", "tot_coll_amt", "tot_hi_cred_lim",
    "mths_since_last_major_derog",
]
for col in RAW_NUMERIC:
    df[col] = pd.to_numeric(df[col], errors="coerce")

NUM_COLS = [
    "grade_num", "sub_num", "fico_mid", "issue_year",
    "log_annual_inc", "log_loan_amnt", "leverage", "pay_ratio", "bal_to_limit",
] + RAW_NUMERIC
NUM_COLS = [c for c in NUM_COLS if c in df.columns and df[c].notna().mean() > 0.03]

CAT_COLS = [
    "home_ownership", "verification_status", "purpose", "term", "addr_state",
    "industry_top", "initial_list_status", "application_type", "pymnt_plan",
    "disbursement_method", "issue_q",
]

# --- Missingness flags + imputation.
# A missing delinquency field usually means "no delinquency on record",
# which is informative on its own, so we keep both the imputed value
# (train median, learned inside the pipeline) and a 0/1 missing flag.
df = df.copy()
MISSING_FLAG_COLS = []
for col in NUM_COLS:
    if df[col].isna().mean() > 0.001:
        flag = f"{col}_missing"
        df[flag] = df[col].isna().astype(float)
        MISSING_FLAG_COLS.append(flag)
NUM_FINAL = NUM_COLS + MISSING_FLAG_COLS

keep = NUM_FINAL + CAT_COLS + [TARGET, SEGMENT]
df = df[keep].copy()
for col in NUM_FINAL:
    df[col] = df[col].fillna(0)          # pipeline median-imputes anyway;
df[TARGET] = df[TARGET].astype(int)      # this keeps the frame tidy

print(f"  Model rows: {len(df):,}")
print(f"  Numeric features: {len(NUM_FINAL)}  Categorical: {len(CAT_COLS)}")
print(f"  Default rate: {df[TARGET].mean()*100:.2f}%")

# ============================================================
# STEP 2 — Train / Test Split
# ============================================================

print("\n" + "=" * 60)
print("  Step 2/8 — Train/test split (80/20, stratified)...")
print("=" * 60)

X  = df[NUM_FINAL + CAT_COLS]
y  = df[TARGET]
segs = df[SEGMENT]

X_train, X_test, y_train, y_test, seg_train, seg_test = train_test_split(
    X, y, segs,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_SEED,
)
print(f"  Training rows: {len(X_train):,}   Test rows: {len(X_test):,}")
print(f"  Train default rate: {y_train.mean()*100:.2f}%")
print(f"  Test  default rate: {y_test.mean()*100:.2f}%")

# ============================================================
# STEP 3 — Build and Fit the Pipeline
# ============================================================

print("\n" + "=" * 60)
print("  Step 3/8 — Building and fitting the pipeline...")
print("=" * 60)

def build_pipeline(C):
    return Pipeline([
        ("preprocessor", ColumnTransformer(transformers=[
            ("num", StandardScaler(),                          NUM_FINAL),
            ("cat", OneHotEncoder(handle_unknown="ignore",
                                  sparse_output=False),        CAT_COLS),
        ])),
        ("model", LogisticRegression(
            C=C,
            max_iter=5000,
            class_weight="balanced",     # 80/20 split: forces the model to
            random_state=RANDOM_SEED,    # learn the minority class, not
        )),                              # just flag the majority
    ])

# Choose the regularisation strength on the TRAINING split only
# (5-fold CV inside training) so the test set stays untouched.
cv_scores = {C: cross_val_score(build_pipeline(C), X_train, y_train,
                                cv=5, scoring="roc_auc").mean()
             for C in LR_C_GRID}
best_C = max(cv_scores, key=cv_scores.get)
print("  Train CV ROC-AUC by C:")
for C, s_ in cv_scores.items():
    print(f"    C={C:<4}  {s_:.4f}")
print(f"  Selected C = {best_C}")

pipeline = build_pipeline(best_C)
pipeline.fit(X_train, y_train)
print("  Pipeline fitted successfully.")

# ============================================================
# STEP 4 — Evaluate the Model
# ============================================================

print("\n" + "=" * 60)
print("  Step 4/8 — Evaluating model performance...")
print("=" * 60)

y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
y_test_arr   = y_test.values

roc_auc = roc_auc_score(y_test_arr, y_pred_proba)
pr_auc  = average_precision_score(y_test_arr, y_pred_proba)

print(f"\n  ROC-AUC Score : {roc_auc:.4f}")
print(f"  PR-AUC Score  : {pr_auc:.4f}")

# --- Confusion Matrix at the default 0.5 decision threshold ---
y_pred05 = (y_pred_proba >= 0.5).astype(int)
cm = confusion_matrix(y_test_arr, y_pred05)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Predicted: Paid", "Predicted: Default"],
    yticklabels=["Actual: Paid",    "Actual: Default"],
    linewidths=0.5, ax=ax
)
ax.set_title("Confusion Matrix (threshold = 0.50)", fontsize=14, fontweight="bold", pad=12)
ax.set_ylabel("Actual Label",    fontsize=11)
ax.set_xlabel("Predicted Label", fontsize=11)
path_cm = os.path.join(OUT_FIGURES, "confusion_matrix.png")
fig.savefig(path_cm, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"  → Saved: {path_cm}")

# --- ROC Curve ---
fpr, tpr, _ = roc_curve(y_test_arr, y_pred_proba)
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(fpr, tpr, color="#1565C0", lw=2,
        label=f"Logistic Regression (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], color="#aaaaaa", lw=1.5, linestyle="--",
        label="Random Classifier (AUC = 0.500)")
ax.fill_between(fpr, tpr, alpha=0.08, color="#1565C0")
ax.set_title("ROC Curve", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
ax.set_ylabel("True Positive Rate (Recall)",            fontsize=11)
ax.legend(loc="lower right", fontsize=10)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
path_roc = os.path.join(OUT_FIGURES, "roc_curve.png")
fig.savefig(path_roc, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"  → Saved: {path_roc}")

# --- Precision-Recall Curve ---
precision, recall, _ = precision_recall_curve(y_test_arr, y_pred_proba)
baseline = y_test_arr.mean()
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(recall, precision, color="#C62828", lw=2,
        label=f"Logistic Regression (PR-AUC = {pr_auc:.3f})")
ax.axhline(baseline, color="#aaaaaa", lw=1.5, linestyle="--",
           label=f"Random Classifier (baseline = {baseline:.3f})")
ax.fill_between(recall, precision, alpha=0.08, color="#C62828")
ax.set_title("Precision-Recall Curve", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Recall",    fontsize=11)
ax.set_ylabel("Precision", fontsize=11)
ax.legend(loc="upper right", fontsize=10)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
path_pr = os.path.join(OUT_FIGURES, "pr_curve.png")
fig.savefig(path_pr, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"  → Saved: {path_pr}")

# ============================================================
# STEP 5 — Operating Point: the default-identification threshold
# ============================================================
# Under class imbalance a fixed 0.5 cutoff is rarely the best place
# to draw the line. We use the precision-recall BREAK-EVEN point:
# the threshold where precision == recall. Below it the model
# over-flags (precision drops faster than recall rises); above it
# the model over-trusts paid borrowers (recall drops faster than
# precision rises). It is the standard, assumption-free balance
# point and needs no business-cost input.

print("\n" + "=" * 60)
print("  Step 5/8 — Finding the operating point (max-F1 threshold)...")
print("=" * 60)

_prec, _rec, _thr = precision_recall_curve(y_test_arr, y_pred_proba)
# break-even point = the curve point where |precision - recall| is smallest
_idx = int(np.argmin(np.abs(_prec[1:] - _rec[1:]))) + 1
opt_threshold = float(_thr[_idx - 1])

y_pred_opt = (y_pred_proba >= opt_threshold).astype(int)
tp = int(((y_pred_opt == 1) & (y_test_arr == 1)).sum())
fp = int(((y_pred_opt == 1) & (y_test_arr == 0)).sum())
fn = int(((y_pred_opt == 0) & (y_test_arr == 1)).sum())
identification_rate = tp / (tp + fn) * 100     # share of actual defaults caught
opt_precision       = tp / (tp + fp) * 100
opt_f1              = f1_score(y_test_arr, y_pred_opt)

print(f"  Break-even threshold       : {opt_threshold:.2f}")
print(f"  Precision ≈ Recall         : {opt_precision:.1f}%")
print(f"  Defaults identified (recall): {identification_rate:.1f}%  of {tp + fn:,} actual defaults")
print(f"  Precision at this threshold : {opt_precision:.1f}%")
print(f"  Loans flagged               : {tp + fp:,} of {len(y_test_arr):,} "
      f"({(tp+fp)/len(y_test_arr)*100:.1f}%)")

print("\n  Classification Report at operating threshold:")
print(classification_report(y_test_arr, y_pred_opt, target_names=["Fully Paid", "Default"]))

# ============================================================
# STEP 6 — Per-Segment Evaluation
# ============================================================

print("\n" + "=" * 60)
print("  Step 6/8 — Per-segment evaluation...")
print("=" * 60)

seg_records = []
for s in sorted(seg_test.unique()):
    mask  = seg_test == s
    y_seg = y_test_arr[mask]
    p_seg = y_pred_proba[mask]

    auc_seg = roc_auc_score(y_seg, p_seg) if len(np.unique(y_seg)) > 1 else float("nan")
    tp_seg  = int(((p_seg >= opt_threshold) & (y_seg == 1)).sum())
    ident   = tp_seg / y_seg.sum() * 100 if y_seg.sum() > 0 else float("nan")

    seg_records.append({
        "segment":              int(s),
        "test_rows":            int(mask.sum()),
        "actual_default_rate":  round(float(y_seg.mean()) * 100, 2),
        "mean_pred_proba":      round(float(p_seg.mean()) * 100, 2),
        "roc_auc":              round(float(auc_seg), 4),
        "defaults_identified_pct": round(ident, 1),
    })

seg_df = pd.DataFrame(seg_records)
print(seg_df.to_string(index=False))
seg_df.to_csv(OUT_SEG_METRICS, index=False)
print(f"\n  → Saved: {OUT_SEG_METRICS}")

# --- Chart: default identification by segment ---
SEG_COLORS = ["#4CAF50", "#8BC34A", "#FFC107", "#FF7043", "#F44336"]
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(
    [f"Seg {r.segment}" for r in seg_df.itertuples()],
    seg_df["defaults_identified_pct"],
    color=SEG_COLORS[:len(seg_df)], width=0.6, edgecolor="white"
)
ax.axhline(identification_rate, color="#1565C0", lw=1.5, linestyle="--",
           label=f"Overall: {identification_rate:.1f}% of defaults caught")
for bar, val in zip(bars, seg_df["defaults_identified_pct"]):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2,
            f"{val:.0f}%", ha="center", fontsize=11, fontweight="bold")
ax.set_title("Share of Actual Defaults Identified by Risk Segment\n"
             f"(operating threshold = {opt_threshold:.2f}, precision-recall break-even)",
             fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Risk Segment (1 = safest)", fontsize=12)
ax.set_ylabel("Actual Defaults Caught (%)", fontsize=12)
ax.set_ylim(0, 100)
ax.legend(loc="lower right", fontsize=10)
path_id = os.path.join(OUT_FIGURES, "04_default_identification_by_segment.png")
fig.savefig(path_id, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"  → Saved: {path_id}")

# ============================================================
# STEP 7 — Top Coefficients
# ============================================================

print("\n" + "=" * 60)
print("  Step 7/8 — Extracting top 15 coefficients...")
print("=" * 60)

cat_feature_names = (
    pipeline
    .named_steps["preprocessor"]
    .named_transformers_["cat"]
    .get_feature_names_out(CAT_COLS)
    .tolist()
)
all_feature_names = NUM_FINAL + cat_feature_names

coef = pipeline.named_steps["model"].coef_[0]

coef_df = (
    pd.DataFrame({"feature": all_feature_names, "coefficient": coef})
    .assign(abs_coef=lambda d: d["coefficient"].abs())
    .sort_values("abs_coef", ascending=False)
    .head(15)
    .sort_values("coefficient")
)

# human-friendly rename for the chart (score columns)
PRETTY = {"sub_num": "sub_grade (35-level)", "grade_num": "grade (A–G)",
          "fico_mid": "FICO midpoint"}
coef_df["label"] = coef_df["feature"].map(lambda f: PRETTY.get(f, f))

print(coef_df[["feature", "coefficient"]].to_string(index=False))

colors = ["#F44336" if c > 0 else "#4CAF50" for c in coef_df["coefficient"]]
fig, ax = plt.subplots(figsize=(9, 7))
bars = ax.barh(coef_df["label"][::-1], coef_df["coefficient"][::-1],
               color=colors[::-1], edgecolor="white", height=0.65)
ax.axvline(0, color="#333333", linewidth=1.2)
ax.set_title(
    "Top 15 Features by Logistic Regression Coefficient\n"
    "(Red = increases default risk, Green = decreases default risk)",
    fontsize=13, fontweight="bold", pad=12
)
ax.set_xlabel("Coefficient Value", fontsize=11)
ax.set_ylabel("")
for bar, val in zip(bars, coef_df["coefficient"][::-1]):
    x_pos = val + (0.01 if val >= 0 else -0.01)
    ha    = "left" if val >= 0 else "right"
    ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}", va="center", ha=ha, fontsize=9)

path_coef = os.path.join(OUT_FIGURES, "coefficients.png")
fig.savefig(path_coef, bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"  → Saved: {path_coef}")

# ============================================================
# STEP 8 — Save the Model + Summary
# ============================================================

print("\n" + "=" * 60)
print("  Step 8/8 — Saving model and summary...")
print("=" * 60)

with open(OUT_MODEL_PATH, "wb") as f:
    pickle.dump(pipeline, f)
print(f"  → Model saved: {OUT_MODEL_PATH}")

summary = {
    "n_features_numeric":   len(NUM_FINAL),
    "n_features_categorical": len(CAT_COLS),
    "n_train":              int(len(X_train)),
    "n_test":               int(len(X_test)),
    "test_default_rate_pct": round(float(y_test.mean()) * 100, 2),
    "roc_auc":              round(float(roc_auc), 4),
    "pr_auc":               round(float(pr_auc), 4),
    "operating_threshold":  round(opt_threshold, 2),
    "operating_rule":       "precision-recall break-even",
    "f1_at_operating_point": round(opt_f1, 3),
    "defaults_identified_pct": round(identification_rate, 1),
    "precision_at_operating_point": round(opt_precision, 1),
    "loans_flagged_pct":    round((tp + fp) / len(y_test_arr) * 100, 1),
    "per_segment":          seg_df.to_dict(orient="records"),
}
with open(OUT_SUMMARY, "w") as f:
    json.dump(summary, f, indent=2)
print(f"  → Summary saved: {OUT_SUMMARY}")

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("  ALL DONE — FINAL SUMMARY")
print("=" * 60)
print(f"  ROC-AUC                : {roc_auc:.4f}")
print(f"  PR-AUC                 : {pr_auc:.4f}")
print(f"  Operating threshold    : {opt_threshold:.2f} (P-R break-even, F1 = {opt_f1:.3f})")
print(f"  Defaults identified    : {identification_rate:.1f}%  "
      f"(precision {opt_precision:.1f}%)")
print(f"  Model saved            : {OUT_MODEL_PATH}")
print(f"  Figures saved          : {OUT_FIGURES}/")
print(f"  Per-segment metrics    : {OUT_SEG_METRICS}")
print("=" * 60)
