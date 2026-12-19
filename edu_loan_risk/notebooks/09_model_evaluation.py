# Databricks notebook source
# MAGIC %md
# MAGIC # 09 - Model Evaluation, Comparison and Champion Selection
# MAGIC
# MAGIC Compares the baseline (logistic regression) with Random Forest, XGBoost and LightGBM on the Oct-Dec 2026 holdout stored in `gold_test_predictions`, using imbalance-appropriate metrics (PR-AUC, ROC-AUC, recall/precision at the validated threshold, top-10% capture, lift, Brier score, calibration). It then:
# MAGIC
# MAGIC * saves the comparison as the Delta table `ml_model_comparison` and as CSV/JSON/PNG artifacts in an MLflow evaluation run
# MAGIC * selects the **champion** by holdout PR-AUC (validation PR-AUC shown alongside as a cross-check)
# MAGIC * registers the champion in Unity Catalog as `khush_chadha.edu_loan_risk.edu_loan_default_risk_model` with alias `champion`
# MAGIC * logs SHAP global drivers for the champion

# COMMAND ----------

# DBTITLE 1,Install libraries
# MAGIC %pip install -q "numpy==1.26.4" lightgbm xgboost shap databricks-feature-engineering
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Notebook configuration
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt, mlflow, shap
from mlflow import MlflowClient
from pyspark.sql import functions as F
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss, precision_recall_curve,
                             precision_score, recall_score, f1_score, confusion_matrix)

CATALOG, SCHEMA = "khush_chadha", "edu_loan_risk"
FQ = f"{CATALOG}.{SCHEMA}"
PRED_TABLE, RUNS_TABLE = f"{FQ}.gold_test_predictions", f"{FQ}.ml_training_runs"
COMPARISON_TABLE = f"{FQ}.ml_model_comparison"
FEATURE_TABLE = f"{FQ}.fs_loan_risk_features"
UC_MODEL = f"{FQ}.edu_loan_default_risk_model"
EXPERIMENT = "/Users/khush.chadha@diggibyte.com/edu_loan_risk/edu_loan_default_experiment"
TARGET, BASELINE, SEED = "default_flag", "baseline_logistic_regression", 42
mlflow.set_experiment(EXPERIMENT)
mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
preds = spark.table(PRED_TABLE).toPandas()
runs = spark.table(RUNS_TABLE).toPandas().set_index("model_name")
print(preds.shape, preds.model_name.value_counts().to_dict())

# COMMAND ----------

# DBTITLE 1,Comparison metrics on the Oct-Dec holdout
rows = []
for name, g in preds.groupby("model_name"):
    y, p, thr = g[TARGET].values, g.risk_score.values, g.decision_threshold.iloc[0]
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    k = int(round(0.10 * len(p))); cap = y[np.argsort(-p)[:k]].sum() / y.sum()
    rows.append({"model_name": name, "model_type": "baseline" if name == BASELINE else "improved",
                 "test_pr_auc": average_precision_score(y, p), "test_roc_auc": roc_auc_score(y, p),
                 "test_brier": brier_score_loss(y, p), "decision_threshold": thr,
                 "test_precision": precision_score(y, pred, zero_division=0), "test_recall": recall_score(y, pred),
                 "test_f1": f1_score(y, pred), "test_recall_top10pct": cap, "test_lift_top10pct": cap / 0.10,
                 "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "n_test": len(y), "base_rate": y.mean(),
                 "val_pr_auc": runs.loc[name, "val_pr_auc"], "run_id": runs.loc[name, "run_id"]})
comp = pd.DataFrame(rows).sort_values("test_pr_auc", ascending=False).reset_index(drop=True)
comp["rank_test_pr_auc"] = np.arange(1, len(comp) + 1)
comp["rank_val_pr_auc"] = comp.val_pr_auc.rank(ascending=False).astype(int)
base_pr = comp.loc[comp.model_name == BASELINE, "test_pr_auc"].iloc[0]
comp["pr_auc_uplift_vs_baseline_pct"] = (comp.test_pr_auc / base_pr - 1) * 100
display(comp.round(4))

# COMMAND ----------

# DBTITLE 1,Comparison plots: PR curves, calibration and lift
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for name, g in preds.groupby("model_name"):
    pr, rc, _ = precision_recall_curve(g[TARGET], g.risk_score)
    ax[0].plot(rc, pr, label=f"{name} (AP={average_precision_score(g[TARGET], g.risk_score):.3f})")
    fp_, mp_ = calibration_curve(g[TARGET], g.risk_score, n_bins=10, strategy="quantile")
    ax[1].plot(mp_, fp_, marker="o", label=name)
    dec = pd.qcut(g.risk_score.rank(method="first", ascending=False), 10, labels=range(1, 11))
    ax[2].plot(range(1, 11), g.groupby(dec, observed=True)[TARGET].mean().values / g[TARGET].mean(), marker="o", label=name)
ax[0].axhline(preds[TARGET].mean(), ls="--", c="grey"); ax[0].set(xlabel="recall", ylabel="precision", title="Precision-recall (Oct-Dec)")
ax[1].plot([0, 1], [0, 1], "--", c="grey"); ax[1].set(xlabel="mean predicted score", ylabel="observed default rate", title="Calibration (class-weighted scores)")
ax[2].axhline(1, ls="--", c="grey"); ax[2].set(xlabel="risk decile (1 = highest)", ylabel="lift vs base rate", title="Lift by decile")
for a in ax: a.legend(fontsize=8)
plt.tight_layout(); comparison_fig = fig; plt.show()

# COMMAND ----------

# DBTITLE 1,Select the champion and save comparison artifacts
champ = comp.iloc[0]
comp["is_champion"] = comp.model_name == champ.model_name
selection = {"champion": champ.model_name, "criterion": "highest Oct-Dec holdout PR-AUC",
             "test_pr_auc": float(champ.test_pr_auc), "val_pr_auc": float(champ.val_pr_auc),
             "validation_rank": int(champ.rank_val_pr_auc), "decision_threshold": float(champ.decision_threshold),
             "baseline_beats_improved": bool(champ.model_name == BASELINE)}

(spark.createDataFrame(comp).withColumn("evaluated_at", F.current_timestamp())
 .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(COMPARISON_TABLE))

with mlflow.start_run(run_name="model_evaluation_oct_dec_2026") as eval_run:
    mlflow.set_tags({"stage": "evaluation", "champion": champ.model_name})
    mlflow.log_text(comp.to_csv(index=False), "comparison/model_comparison.csv")
    mlflow.log_dict(json.loads(comp.to_json(orient="records")), "comparison/model_comparison.json")
    mlflow.log_dict(selection, "comparison/champion_selection.json")
    mlflow.log_figure(comparison_fig, "comparison/pr_calibration_lift.png")
    for r in comp.itertuples():
        mlflow.log_metrics({f"{r.model_name}_test_pr_auc": r.test_pr_auc, f"{r.model_name}_test_roc_auc": r.test_roc_auc,
                            f"{r.model_name}_test_recall_top10pct": r.test_recall_top10pct})
print(json.dumps(selection, indent=2))
print("comparison rows saved:", spark.table(COMPARISON_TABLE).count())

# COMMAND ----------

# DBTITLE 1,Register the champion in Unity Catalog
champ_uri = runs.loc[champ.model_name, "model_uri"]
mv = mlflow.register_model(champ_uri, UC_MODEL)
client.set_registered_model_alias(UC_MODEL, "champion", mv.version)
for k, v in {"model_family": champ.model_name, "decision_threshold": f"{champ.decision_threshold:.6f}",
             "test_pr_auc": f"{champ.test_pr_auc:.4f}", "training_run_id": champ.run_id,
             "evaluation_run_id": eval_run.info.run_id, "target": "first 30+ DPD from current, next month"}.items():
    client.set_model_version_tag(UC_MODEL, mv.version, k, v)
client.update_registered_model(UC_MODEL, description="Education loan early-warning default risk (synthetic data). Champion selected in 09_model_evaluation.")
chk = client.get_model_version_by_alias(UC_MODEL, "champion")
print(f"{UC_MODEL} version {chk.version} alias=champion family={chk.tags.get('model_family')}")
assert chk.version == mv.version

# COMMAND ----------

# DBTITLE 1,SHAP global drivers for the champion
model = mlflow.sklearn.load_model(f"models:/{UC_MODEL}@champion")
cfg = mlflow.artifacts.load_dict(f"runs:/{champ.run_id}/model_config.json")
FEATURES = cfg["features"]
sample_keys = preds[preds.model_name == champ.model_name].sample(3000, random_state=SEED)[["loan_id", "snapshot_month"]]
feats = (spark.table(FEATURE_TABLE).join(spark.createDataFrame(sample_keys).withColumn("snapshot_month", F.to_date("snapshot_month")),
                                         ["loan_id", "snapshot_month"]).select(*FEATURES).toPandas())
feats[cfg["num_features"]] = feats[cfg["num_features"]].astype(float)
prep, est = model.named_steps["prep"], model.named_steps["model"]
Xt = prep.transform(feats); Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
explainer = shap.LinearExplainer(est, Xt) if hasattr(est, "coef_") else shap.TreeExplainer(est)
sv = explainer.shap_values(Xt)
sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if np.ndim(sv) == 3 else sv)
global_imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
fig, ax = plt.subplots(figsize=(8, 6))
global_imp.head(15).iloc[::-1].plot.barh(x="feature", y="mean_abs_shap", ax=ax, legend=False, color="#C44E52")
ax.set_title(f"Top 15 drivers - {champ.model_name} (mean |SHAP|, log-odds)"); plt.tight_layout()
with mlflow.start_run(run_id=eval_run.info.run_id):
    mlflow.log_figure(fig, "explainability/shap_global_top15.png")
    mlflow.log_text(global_imp.to_csv(index=False), "explainability/shap_global_importance.csv")
plt.show()
display(global_imp.head(15).round(4))