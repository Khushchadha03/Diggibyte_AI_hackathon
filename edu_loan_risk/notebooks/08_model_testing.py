# Databricks notebook source
# MAGIC %md
# MAGIC # 08 - Model Testing (Oct-Dec 2026 holdout)
# MAGIC
# MAGIC Scores the untouched **Oct-Dec 2026** months with every model logged in notebook 07 (run ids read from `ml_training_runs`). Features come from the feature table `fs_loan_risk_features` through the same point-in-time `FeatureLookup`, and each model's decision threshold is the one chosen on Aug-Sep validation - nothing is refit or re-tuned on the test months.
# MAGIC
# MAGIC Outputs: `gold_test_predictions` (one row per loan x month x model) and `test_*` metrics logged back to each model's MLflow run.

# COMMAND ----------

# DBTITLE 1,Install libraries
# MAGIC %pip install -q lightgbm xgboost databricks-feature-engineering
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Notebook configuration
import numpy as np, pandas as pd, mlflow
from pyspark.sql import functions as F
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from sklearn.metrics import (average_precision_score, roc_auc_score, log_loss, brier_score_loss,
                             precision_score, recall_score, f1_score)

CATALOG, SCHEMA = "khush_chadha", "edu_loan_risk"
FQ = f"{CATALOG}.{SCHEMA}"
FEATURE_TABLE = f"{FQ}.fs_loan_risk_features"
LABEL_TABLE = f"{FQ}.gold_loan_default_labels"
RUNS_TABLE = f"{FQ}.ml_training_runs"
PRED_TABLE = f"{FQ}.gold_test_predictions"
EXPERIMENT = "/Users/khush.chadha@diggibyte.com/edu_loan_risk/edu_loan_default_experiment"
TARGET = "default_flag"
TEST_START, TEST_END = "2026-10-01", "2026-12-01"
mlflow.set_experiment(EXPERIMENT)
fe = FeatureEngineeringClient()
runs = spark.table(RUNS_TABLE).toPandas()
display(runs[["model_name", "run_id", "decision_threshold", "val_pr_auc"]])

# COMMAND ----------

# DBTITLE 1,Build the Oct-Dec test set from the feature store
# The feature list is read from the logged model config so testing uses exactly the training inputs
cfg = mlflow.artifacts.load_dict(f"runs:/{runs.run_id.iloc[0]}/model_config.json")
FEATURES, NUM_FEATURES = cfg["features"], cfg["num_features"]
labels = (spark.table(LABEL_TABLE)
          .filter((F.col("snapshot_month") >= TEST_START) & (F.col("snapshot_month") <= TEST_END) & F.col(TARGET).isNotNull())
          .select("loan_id", "snapshot_month", F.col(TARGET).cast("int").alias(TARGET)))
test = fe.create_training_set(df=labels, label=TARGET, feature_lookups=[
    FeatureLookup(table_name=FEATURE_TABLE, lookup_key="loan_id", timestamp_lookup_key="snapshot_month", feature_names=FEATURES)]
).load_df().toPandas()
test[NUM_FEATURES] = test[NUM_FEATURES].astype(float)
print(f"test rows={len(test)} positives={test[TARGET].sum()} rate={test[TARGET].mean():.2%} months={sorted(test.snapshot_month.astype(str).unique())}")
assert len(test) == labels.count()

# COMMAND ----------

# DBTITLE 1,Score every model and log test metrics
def evaluate(y, p, thr, prefix="test"):
    y = np.asarray(y); pred = (p >= thr).astype(int)
    k = max(1, int(round(0.10 * len(p)))); capture = y[np.argsort(-p)[:k]].sum() / max(y.sum(), 1)
    return {f"{prefix}_pr_auc": average_precision_score(y, p), f"{prefix}_roc_auc": roc_auc_score(y, p),
            f"{prefix}_log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), f"{prefix}_brier": brier_score_loss(y, p),
            f"{prefix}_precision": precision_score(y, pred, zero_division=0), f"{prefix}_recall": recall_score(y, pred),
            f"{prefix}_f1": f1_score(y, pred), f"{prefix}_recall_top10pct": capture, f"{prefix}_lift_top10pct": capture / 0.10,
            f"{prefix}_flagged_share": pred.mean()}

preds, summary = [], []
for r in runs.itertuples():
    model = mlflow.sklearn.load_model(r.model_uri)
    p = model.predict_proba(test[FEATURES])[:, 1]
    m = evaluate(test[TARGET], p, r.decision_threshold)
    monthly = {f"test_pr_auc_{mo.strftime('%Y_%m')}": average_precision_score(g[TARGET], p[g.index])
               for mo, g in test.groupby(pd.to_datetime(test.snapshot_month))}
    with mlflow.start_run(run_id=r.run_id):
        mlflow.log_metrics({**m, **monthly, "n_test": len(test)})
    preds.append(pd.DataFrame({"loan_id": test.loan_id, "snapshot_month": test.snapshot_month, "model_name": r.model_name,
                               "run_id": r.run_id, "risk_score": p, "decision_threshold": r.decision_threshold,
                               "predicted_flag": (p >= r.decision_threshold).astype(int), TARGET: test[TARGET].values}))
    summary.append({"model": r.model_name, **m, **monthly})

test_summary = pd.DataFrame(summary)
display(test_summary.round(4))

# COMMAND ----------

# DBTITLE 1,Save test predictions
pred_pdf = pd.concat(preds, ignore_index=True)
(spark.createDataFrame(pred_pdf).withColumn("snapshot_month", F.to_date("snapshot_month"))
 .withColumn("scored_at", F.current_timestamp())
 .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(PRED_TABLE))
saved = spark.table(PRED_TABLE)
n_saved, n_expected = saved.count(), len(test) * len(runs)
n_keys = saved.select("loan_id", "snapshot_month", "model_name").distinct().count()
print(f"saved={n_saved} expected={n_expected} unique keys={n_keys}")
assert n_saved == n_expected == n_keys
display(saved.groupBy("model_name", "snapshot_month").agg(F.count("*").alias("rows"), F.sum("predicted_flag").alias("flagged"),
                                                           F.sum(TARGET).alias("actual_defaults")).orderBy("model_name", "snapshot_month"))