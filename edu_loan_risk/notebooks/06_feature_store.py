# Databricks notebook source
# MAGIC %md
# MAGIC # 06 - Feature Store: Loan-Month Risk Features
# MAGIC
# MAGIC Publishes the model features from `gold_loan_month_features` as a Unity Catalog **feature table** `fs_loan_risk_features` with primary key (`loan_id`, `snapshot_month`) and `snapshot_month` as the **time-series key**, so training sets are built with point-in-time lookups. Labels stay in `gold_loan_default_labels`, outside the feature table, and every feature is computed from months before `snapshot_month`. Region is kept only as context for the BI layer and is not used as a model feature.

# COMMAND ----------

# DBTITLE 1,Install Feature Engineering client
# MAGIC %pip install -q databricks-feature-engineering
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Notebook configuration
from pyspark.sql import functions as F
from databricks.feature_engineering import FeatureEngineeringClient

CATALOG, SCHEMA = "khush_chadha", "edu_loan_risk"
FQ = f"{CATALOG}.{SCHEMA}"
FEATURE_TABLE = f"{FQ}.fs_loan_risk_features"
KEYS = ["loan_id", "snapshot_month"]
NUM_FEATURES = [
    "age", "institution_tier", "household_income", "credit_score", "principal", "interest_rate", "term_months",
    "monthly_payment", "payment_to_income", "months_in_repayment", "num_loans_borrower", "months_of_history",
    "dpd_lag1", "missed_lag1", "payment_ratio_lag1", "autopay_lag1", "missed_cnt_3m", "max_dpd_3m",
    "avg_payment_ratio_3m", "avg_days_late_3m", "logins_lag1", "logins_avg_3m", "login_change", "hardship_inq_3m",
    "contact_calls_lag1", "autopay_cancel_3m", "address_change_3m", "unemployed_lag1", "job_loss_3m",
    "partner_missing_lag1", "credit_score_missing", "income_missing", "has_cosigner", "first_generation_student"]
CAT_FEATURES = ["program_type", "loan_type", "employment_status_lag1", "academic_status_lag1"]
CONTEXT_COLS = ["borrower_id", "region"]   # context only, not model inputs
fe = FeatureEngineeringClient()

# COMMAND ----------

# DBTITLE 1,Create the feature table
features_df = (spark.table(f"{FQ}.gold_loan_month_features")
               .select(*KEYS, *CONTEXT_COLS,
                       *[F.col(c).cast("double").alias(c) for c in NUM_FEATURES], *CAT_FEATURES)
               .filter(F.col("loan_id").isNotNull() & F.col("snapshot_month").isNotNull()))

# Rebuild from scratch so a rerun matches the current gold table
spark.sql(f"DROP TABLE IF EXISTS {FEATURE_TABLE}")
spark.sql(f"""CREATE TABLE {FEATURE_TABLE} (
  loan_id STRING NOT NULL, snapshot_month DATE NOT NULL, borrower_id STRING, region STRING,
  {', '.join(f'{c} DOUBLE' for c in NUM_FEATURES)},
  {', '.join(f'{c} STRING' for c in CAT_FEATURES)},
  CONSTRAINT fs_loan_risk_features_pk PRIMARY KEY (loan_id, snapshot_month TIMESERIES))
COMMENT 'Point-in-time loan risk features (history strictly before snapshot_month). Synthetic data.'""")
fe.write_table(name=FEATURE_TABLE, df=features_df, mode="merge")
print("Feature table written:", FEATURE_TABLE)

# COMMAND ----------

# DBTITLE 1,Validate the feature table
ft = fe.read_table(name=FEATURE_TABLE)
n_ft, n_gold = ft.count(), spark.table(f"{FQ}.gold_loan_month_features").count()
n_keys = ft.select(*KEYS).distinct().count()
meta = fe.get_table(name=FEATURE_TABLE)
print(f"feature rows={n_ft} gold rows={n_gold} unique keys={n_keys}")
print("primary keys:", meta.primary_keys, "| timeseries key:", meta.timestamp_keys)
assert n_ft == n_gold == n_keys
display(ft.groupBy("snapshot_month").count().orderBy("snapshot_month"))