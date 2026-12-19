# Databricks notebook source
# MAGIC %md
# MAGIC # 11 - Export Sample Data and Evidence for the Submission
# MAGIC
# MAGIC Writes small, synthetic CSV extracts so a reviewer can inspect the data and results **without re-running the pipeline**:
# MAGIC
# MAGIC * `sample_data/` - ~200 loans (stratified by risk band, plus edge cases) from the curated tables, predictions, AI summaries, model comparison and band observed rates
# MAGIC * `evidence/demo_cases.csv` - the 4 loans used in `DEMO_WALKTHROUGH.md`
# MAGIC
# MAGIC Run after notebook 10. Then download the folder (Workspace > right-click > Export, or `dbutils.fs.cp` to a Volume) and commit it under `edu_loan_risk/`.
# MAGIC All data is synthetic; no customer, employee or production data is exported.

# COMMAND ----------

# DBTITLE 1,Install libraries (same as notebook 10, needed to load the champion)
# MAGIC %pip install -q "numpy==1.26.4" lightgbm xgboost shap databricks-feature-engineering
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Configuration
import os, pandas as pd
from pyspark.sql import functions as F
CATALOG, SCHEMA = "khush_chadha", "edu_loan_risk"
FQ = f"{CATALOG}.{SCHEMA}"
OUT = f"/Volumes/{CATALOG}/{SCHEMA}/raw_files/export"      # change if your volume differs
for d in ("sample_data", "evidence"): os.makedirs(f"{OUT}/{d}", exist_ok=True)
PRED, AI = f"{FQ}.gold_next_month_predictions", f"{FQ}.gold_case_ai_summaries"
SEED = 42

# COMMAND ----------

# DBTITLE 1,Pick ~200 loans: stratified by band, plus every edge-case type
p = spark.table(PRED)
parts = [p.filter("risk_band = 'HIGH'").orderBy(F.desc("risk_score")).limit(40),
         p.filter("risk_band = 'MEDIUM'").sample(0.05, seed=SEED).limit(60),
         p.filter("risk_band = 'LOW'").sample(0.05, seed=SEED).limit(60),
         p.filter("credit_score_missing = 1").limit(15), p.filter("partner_missing_lag1 = 1").limit(15),
         p.filter("months_of_history < 3").limit(15)]
sample = parts[0]
for x in parts[1:]: sample = sample.unionByName(x)
sample = sample.dropDuplicates(["loan_id"])
ids = sample.select("loan_id")
print("sample loans:", sample.count())

# COMMAND ----------

# DBTITLE 1,Export tables
def save(df, name):
    pdf = df.toPandas()
    for c in pdf.columns:                                   # flatten arrays / structs for CSV
        if pdf[c].map(lambda v: hasattr(v, "__len__") and not isinstance(v, str)).any():
            pdf[c] = pdf[c].map(lambda v: "" if v is None else str([x.asDict() if hasattr(x, "asDict") else x for x in v]))
    pdf.to_csv(f"{OUT}/sample_data/{name}.csv", index=False); print(name, pdf.shape)

save(sample, "sample_next_month_predictions")
for t in ("gold_loan_month_features", "gold_loan_default_labels"):
    save(spark.table(f"{FQ}.{t}").join(ids, "loan_id"), f"sample_{t}")
for t in ("silver_loans", "silver_payments"):
    try: save(spark.table(f"{FQ}.{t}").join(ids, "loan_id"), f"sample_{t}")
    except Exception as e: print("skip", t, "-", str(e)[:80])
save(spark.table(AI).join(ids, "loan_id"), "sample_case_ai_summaries")
for t in ("ml_model_comparison", "ml_band_observed_rates", "gold_portfolio_monthly_kpis", "silver_dq_summary"):
    try: save(spark.table(f"{FQ}.{t}"), t)
    except Exception as e: print("skip", t, "-", str(e)[:80])

# COMMAND ----------

# DBTITLE 1,Demo cases for DEMO_WALKTHROUGH.md
# One loan per story: HIGH with hardship, HIGH without, MEDIUM clean, LOW clean, and a missing-data edge case.
base = spark.table(PRED)
def first(cond, *order): return base.filter(cond).orderBy(*(order or (F.desc("risk_score"),))).limit(1)
demo = (first("risk_band='HIGH' AND low_confidence = false AND (job_loss_3m>0 OR hardship_inq_3m>0)")
        .withColumn("story", F.lit("A. HIGH risk, hardship signals -> hardship options then outreach"))
        .unionByName(first("risk_band='MEDIUM' AND low_confidence = false").withColumn("story", F.lit("B. MEDIUM risk, high confidence -> reminder / autopay (+ hardship options if signals)")))
        .unionByName(first("risk_band='LOW' AND low_confidence = false", F.asc("risk_score")).withColumn("story", F.lit("C. LOW risk -> standard servicing")))
        .unionByName(first("credit_score_missing = 1 OR partner_missing_lag1 = 1 OR months_of_history < 3", F.asc("months_of_history"), F.desc("risk_score")).withColumn("story", F.lit("D. EDGE CASE: missing / thin data -> low confidence -> manual review"))))
demo = demo.join(spark.table(AI).select("loan_id", "ai_summary", "numbers_grounded", "passed_checks"), "loan_id", "left")
display(demo.select("story", "loan_id", "risk_score", "risk_band", "low_confidence", "confidence_reasons", "recommended_action", "top_drivers", "band_observed_rate", "ai_summary"))
save(demo, "demo_cases")
os.replace(f"{OUT}/sample_data/demo_cases.csv", f"{OUT}/evidence/demo_cases.csv")
print("Exported to", OUT, "- download and commit under edu_loan_risk/. Put the loan_ids above into DEMO_WALKTHROUGH.md")

# COMMAND ----------

# DBTITLE 1,Export the current champion model artefact and registry metadata
import json, mlflow, shutil
from mlflow import MlflowClient
mlflow.set_registry_uri("databricks-uc")
UC_MODEL = f"{FQ}.edu_loan_default_risk_model"
c = MlflowClient(); mv = c.get_model_version_by_alias(UC_MODEL, "champion")
dest = f"{OUT}/model/champion_v{mv.version}"
shutil.rmtree(dest, ignore_errors=True); os.makedirs(os.path.dirname(dest), exist_ok=True)
import mlflow.sklearn
champ = mlflow.sklearn.load_model(f"models:/{UC_MODEL}@champion")      # load via the registry, then re-save as a portable MLflow model
cfg = mlflow.artifacts.load_dict(f"runs:/{mv.tags['training_run_id']}/model_config.json")
ex = spark.table(f"{FQ}.gold_loan_month_features").limit(0).toPandas()  # schema only
mlflow.sklearn.save_model(champ, dest, pip_requirements=["mlflow", "scikit-learn", "lightgbm", "xgboost", "pandas", "pyarrow", "cloudpickle"])
json.dump(cfg, open(f"{dest}/model_config.json", "w"), indent=2)
meta = {"model": UC_MODEL, "champion_version": int(mv.version), "tags": dict(mv.tags), "alias": "champion"}
json.dump(meta, open(f"{OUT}/model/registered_model_metadata.json", "w"), indent=2)
print("exported", dest, meta["tags"].get("model_family"))
