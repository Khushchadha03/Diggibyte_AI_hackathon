# Databricks notebook source
# MAGIC %md
# MAGIC # 05 - Exploratory Data Analysis (Gold Loan-Month Features)
# MAGIC
# MAGIC Profiles `gold_loan_month_features`: shape, feature types, class balance over time, missing values, correlations, feature-target relationships, a target-leakage screen and a train (Jan-Sep) vs test (Oct-Dec) drift check. Statistics that inform modelling decisions are computed on the **training window only** so the test months stay untouched.

# COMMAND ----------

# DBTITLE 1,Notebook configuration and data load
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

CATALOG, SCHEMA = "khush_chadha", "edu_loan_risk"
FQ = f"{CATALOG}.{SCHEMA}"
TARGET = "default_flag"
NUM_FEATURES = [
    "age", "institution_tier", "household_income", "credit_score", "principal", "interest_rate", "term_months",
    "monthly_payment", "payment_to_income", "months_in_repayment", "num_loans_borrower", "months_of_history",
    "dpd_lag1", "missed_lag1", "payment_ratio_lag1", "autopay_lag1", "missed_cnt_3m", "max_dpd_3m",
    "avg_payment_ratio_3m", "avg_days_late_3m", "logins_lag1", "logins_avg_3m", "login_change", "hardship_inq_3m",
    "contact_calls_lag1", "autopay_cancel_3m", "address_change_3m", "unemployed_lag1", "job_loss_3m",
    "partner_missing_lag1", "credit_score_missing", "income_missing", "has_cosigner", "first_generation_student"]
CAT_FEATURES = ["program_type", "loan_type", "employment_status_lag1", "academic_status_lag1"]

pdf = spark.table(f"{FQ}.gold_loan_month_features").filter("dataset IN ('train', 'test')").toPandas()
pdf[NUM_FEATURES] = pdf[NUM_FEATURES].astype(float)
train, test = pdf[pdf.dataset == "train"], pdf[pdf.dataset == "test"]
print("all labelled rows:", pdf.shape, "| train:", train.shape, "| test:", test.shape)

# COMMAND ----------

# DBTITLE 1,Profile: head, info and describe (training window)
display(train.head(5))
train[NUM_FEATURES + CAT_FEATURES + [TARGET]].info()
display(train[NUM_FEATURES].describe().T.round(3).reset_index())

# COMMAND ----------

# DBTITLE 1,Feature type table
binary = [c for c in NUM_FEATURES if set(train[c].dropna().unique()) <= {0.0, 1.0}]
ordinal = ["institution_tier", "term_months", "months_of_history", "dpd_lag1", "max_dpd_3m"]
rows = []
for c in NUM_FEATURES + CAT_FEATURES:
    if c in CAT_FEATURES: t = "categorical/nominal"
    elif c in binary: t = "binary flag (numeric integer)"
    elif c in ordinal: t = "categorical/ordinal (numeric integer)"
    elif c in ["age", "num_loans_borrower", "months_in_repayment", "missed_cnt_3m", "logins_lag1", "hardship_inq_3m",
               "contact_calls_lag1", "autopay_cancel_3m", "address_change_3m", "job_loss_3m"]: t = "numeric integer (count)"
    else: t = "numeric float"
    rows.append((c, t))
display(pd.DataFrame(rows, columns=["feature", "type"]))

# COMMAND ----------

# DBTITLE 1,Class balance over time
cb = pdf.groupby(["snapshot_month", "dataset"])[TARGET].agg(["count", "sum", "mean"]).reset_index()
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].bar(["non-default (0)", "default (1)"], train[TARGET].value_counts().sort_index().values, color=["#4C72B0", "#C44E52"])
ax[0].set_title(f"Training class frequencies (positive rate {train[TARGET].mean():.2%})")
colors = cb["dataset"].map({"train": "#4C72B0", "test": "#DD8452"})
ax[1].bar(cb["snapshot_month"].astype(str), cb["mean"] * 100, color=colors)
ax[1].set_title("Monthly first-time default rate % (blue=train, orange=test)"); ax[1].tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.show()
display(cb)

# COMMAND ----------

# DBTITLE 1,Missing values
miss = (train[NUM_FEATURES].isna().mean() * 100).sort_values(ascending=False)
miss = miss[miss > 0]
fig, ax = plt.subplots(figsize=(10, 4))
miss.plot.bar(ax=ax, color="#8172B2"); ax.set_ylabel("% missing"); ax.set_title("Missing values in training features")
plt.tight_layout(); plt.show()
print("Categorical 'MISSING' share:", {c: round((train[c] == "MISSING").mean() * 100, 2) for c in CAT_FEATURES})

# COMMAND ----------

# DBTITLE 1,Correlogram of numeric features
corr = train[NUM_FEATURES + [TARGET]].corr()
fig, ax = plt.subplots(figsize=(15, 12))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.7); ax.set_title("Pearson correlation (training window)")
plt.tight_layout(); plt.show()

# COMMAND ----------

# DBTITLE 1,Feature-target relationships
fig, ax = plt.subplots(2, 2, figsize=(14, 8))
for a, col in zip(ax.ravel(), ["dpd_lag1", "employment_status_lag1", "hardship_inq_3m", "autopay_lag1"]):
    s = train.copy()
    if col == "hardship_inq_3m":
        s[col] = s[col].clip(upper=3)
    g = s.groupby(s[col].fillna(-1))[TARGET].agg(["mean", "count"])
    a.bar(g.index.astype(str), g["mean"] * 100, color="#C44E52")
    a.set_title(f"Default rate % by {col} (-1 = missing)"); a.set_ylabel("default rate %")
    for i, (m, n) in enumerate(zip(g["mean"], g["count"])):
        a.text(i, m * 100, f"n={n}", ha="center", va="bottom", fontsize=8)
plt.tight_layout(); plt.show()

top_corr = corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).head(10)
fig, ax = plt.subplots(figsize=(8, 4))
top_corr.sort_values().plot.barh(ax=ax, color="#55A868"); ax.set_title("Top 10 |correlation| with default_flag")
plt.tight_layout(); plt.show()

# COMMAND ----------

# DBTITLE 1,Target leakage screen
y = train[TARGET].values
screen = []
for c in NUM_FEATURES:
    x = train[c].fillna(train[c].median())
    auc = roc_auc_score(y, x) if x.nunique() > 1 else 0.5
    screen.append((c, round(max(auc, 1 - auc), 4), round(abs(train[c].corr(train[TARGET])), 4),
                   round(train.loc[train[c].isna(), TARGET].mean(), 4) if train[c].isna().any() else None))
screen = pd.DataFrame(screen, columns=["feature", "single_feature_auc", "abs_corr", "default_rate_when_missing"]).sort_values("single_feature_auc", ascending=False)
suspects = screen[(screen.single_feature_auc >= 0.95) | (screen.abs_corr >= 0.95)]
display(screen.head(12))
print("Leakage suspects:", suspects["feature"].tolist() if len(suspects) else "none")

# COMMAND ----------

# DBTITLE 1,Population drift: train vs test (PSI)
def psi(expected, actual, bins=10):
    e, a = expected.dropna(), actual.dropna()
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.unique(np.concatenate([[-np.inf], np.unique(e), [np.inf]]))
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    ep = np.histogram(e, edges)[0] / len(e) + 1e-6
    ap = np.histogram(a, edges)[0] / len(a) + 1e-6
    return float(np.sum((ap - ep) * np.log(ap / ep)))

drift = pd.DataFrame([(c, round(train[c].mean(), 4), round(test[c].mean(), 4), round(psi(train[c], test[c]), 4)) for c in NUM_FEATURES],
                     columns=["feature", "train_mean", "test_mean", "psi"]).sort_values("psi", ascending=False)
drift["drift_level"] = pd.cut(drift["psi"], [-1, 0.1, 0.25, 99], labels=["stable", "moderate", "significant"])
display(drift.head(12))
print(f"Default rate train={train[TARGET].mean():.4f} test={test[TARGET].mean():.4f}")