# Databricks notebook source
# MAGIC %md
# MAGIC # 07 - Model Training (Jan-Sep 2026)
# MAGIC
# MAGIC Trains a **baseline** (class-weighted logistic regression) and three **improved** models (Random Forest, XGBoost, LightGBM) to predict `default_flag` - a loan that is current last month misses its payment and becomes 30+ DPD this month.
# MAGIC
# MAGIC * **Data:** labels from `gold_loan_default_labels` joined to the feature table `fs_loan_risk_features` with a point-in-time `FeatureLookup` (Feature Engineering in Unity Catalog).
# MAGIC * **Split (time-based, never shuffled):** fit on Jan-Jul, validate on Aug-Sep to pick each model's decision threshold, then **refit on all of Jan-Sep** and log that model. Oct-Dec is never touched here (notebook 08).
# MAGIC * **Class imbalance:** the positive class is ~2.8% of rows, so every model uses class weighting (`class_weight='balanced'` / `scale_pos_weight`). Metrics are PR-AUC, recall/precision at the threshold, top-10% capture and lift - not accuracy.
# MAGIC * **Fairness:** `age` and `region` are excluded from model inputs (protected / proxy attributes); region is kept only for BI reporting.
# MAGIC * **Tracking:** one MLflow parent run with a child run per model (params, metrics, curves, feature importance, logged sklearn Pipeline with signature). Run ids are written to `ml_training_runs` for the downstream notebooks.

# COMMAND ----------

# DBTITLE 1,Install libraries
# MAGIC %pip install -q lightgbm xgboost databricks-feature-engineering
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Notebook configuration
import time, json, numpy as np, pandas as pd, matplotlib.pyplot as plt, mlflow
from mlflow.models import infer_signature
from pyspark.sql import functions as F
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, log_loss, brier_score_loss,
                             precision_recall_curve, roc_curve, precision_score, recall_score, f1_score, confusion_matrix)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

CATALOG, SCHEMA = "khush_chadha", "edu_loan_risk"
FQ = f"{CATALOG}.{SCHEMA}"
FEATURE_TABLE = f"{FQ}.fs_loan_risk_features"
LABEL_TABLE = f"{FQ}.gold_loan_default_labels"
RUNS_TABLE = f"{FQ}.ml_training_runs"
EXPERIMENT = "/Users/khush.chadha@diggibyte.com/edu_loan_risk/edu_loan_default_experiment"
TARGET, SEED = "default_flag", 42
TRAIN_START, TRAIN_END, VALID_START = "2026-01-01", "2026-09-01", "2026-08-01"   # fit Jan-Jul, validate Aug-Sep
# Model inputs (age/region excluded for fairness; dpd_lag1/missed_lag1 are constant 0 in the current-loan population)
NUM_FEATURES = [
    "institution_tier", "household_income", "credit_score", "principal", "interest_rate", "term_months",
    "monthly_payment", "payment_to_income", "months_in_repayment", "num_loans_borrower", "months_of_history",
    "payment_ratio_lag1", "autopay_lag1", "missed_cnt_3m", "max_dpd_3m", "avg_payment_ratio_3m", "avg_days_late_3m",
    "logins_lag1", "logins_avg_3m", "login_change", "hardship_inq_3m", "contact_calls_lag1", "autopay_cancel_3m",
    "address_change_3m", "unemployed_lag1", "job_loss_3m", "partner_missing_lag1", "credit_score_missing",
    "income_missing", "has_cosigner", "first_generation_student"]
CAT_FEATURES = ["program_type", "loan_type", "employment_status_lag1", "academic_status_lag1"]
FEATURES = NUM_FEATURES + CAT_FEATURES
mlflow.set_experiment(EXPERIMENT)
fe = FeatureEngineeringClient()

# COMMAND ----------

# DBTITLE 1,Build the training set from the feature store
labels = (spark.table(LABEL_TABLE)
          .filter((F.col("snapshot_month") >= TRAIN_START) & (F.col("snapshot_month") <= TRAIN_END) & F.col(TARGET).isNotNull())
          .select("loan_id", "snapshot_month", F.col(TARGET).cast("int").alias(TARGET)))
training_set = fe.create_training_set(
    df=labels,
    feature_lookups=[FeatureLookup(table_name=FEATURE_TABLE, lookup_key="loan_id",
                                   timestamp_lookup_key="snapshot_month", feature_names=FEATURES)],
    label=TARGET)
data = training_set.load_df().toPandas()
data[NUM_FEATURES] = data[NUM_FEATURES].astype(float)
data["snapshot_month"] = pd.to_datetime(data["snapshot_month"])

fit_df = data[data.snapshot_month < VALID_START]
val_df = data[data.snapshot_month >= VALID_START]
X_fit, y_fit = fit_df[FEATURES], fit_df[TARGET]
X_val, y_val = val_df[FEATURES], val_df[TARGET]
X_all, y_all = data[FEATURES], data[TARGET]
print(f"labels={labels.count()} training rows={len(data)} | fit Jan-Jul={len(fit_df)} (pos {y_fit.mean():.2%}) | "
      f"valid Aug-Sep={len(val_df)} (pos {y_val.mean():.2%})")
assert len(data) == labels.count() and data[FEATURES].shape[1] == len(FEATURES)
print("Split: time-based - snapshot_month is the real observation month, so holding out later months mirrors predicting future defaults.")

# COMMAND ----------

# DBTITLE 1,Pipelines and evaluation helpers
def preprocessor(scale):
    num = [("impute", SimpleImputer(strategy="mean"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num), NUM_FEATURES),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT_FEATURES)])

def build_models(spw):
    return {
        "baseline_logistic_regression": Pipeline([("prep", preprocessor(True)), ("model", LogisticRegression(
            class_weight="balanced", C=0.5, max_iter=2000, random_state=SEED))]),
        "random_forest": Pipeline([("prep", preprocessor(False)), ("model", RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=20, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED))]),
        "xgboost": Pipeline([("prep", preprocessor(False)), ("model", XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=5, scale_pos_weight=spw, eval_metric="aucpr", n_jobs=-1, random_state=SEED))]),
        "lightgbm": Pipeline([("prep", preprocessor(False)), ("model", LGBMClassifier(
            n_estimators=250, learning_rate=0.03, num_leaves=7, max_depth=4, min_child_samples=100, subsample=0.7,
            subsample_freq=1, colsample_bytree=0.6, reg_lambda=10.0, scale_pos_weight=spw ** 0.5,
            random_state=SEED, verbose=-1))]),   # stronger regularisation, softer class weight: weak-signal data overfits easily
    }

def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[np.nanargmax(f1)])

def evaluate(y, p, thr, prefix):
    y = np.asarray(y); pred = (p >= thr).astype(int)
    k = max(1, int(round(0.10 * len(p)))); top = np.argsort(-p)[:k]
    capture = y[top].sum() / max(y.sum(), 1)
    return {f"{prefix}_pr_auc": average_precision_score(y, p), f"{prefix}_roc_auc": roc_auc_score(y, p),
            f"{prefix}_log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), f"{prefix}_brier": brier_score_loss(y, p),
            f"{prefix}_precision": precision_score(y, pred, zero_division=0), f"{prefix}_recall": recall_score(y, pred),
            f"{prefix}_f1": f1_score(y, pred), f"{prefix}_recall_top10pct": capture, f"{prefix}_lift_top10pct": capture / 0.10,
            f"{prefix}_flagged_share": pred.mean()}

def curves_figure(y, p, name):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    pr, rc, _ = precision_recall_curve(y, p); fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(rc, pr); ax[0].axhline(np.mean(y), ls="--", c="grey"); ax[0].set(xlabel="recall", ylabel="precision", title=f"{name} PR (valid Aug-Sep)")
    ax[1].plot(fpr, tpr); ax[1].plot([0, 1], [0, 1], "--", c="grey"); ax[1].set(xlabel="FPR", ylabel="TPR", title=f"{name} ROC (valid Aug-Sep)")
    plt.tight_layout(); return fig

def feature_importance(pipe):
    names = pipe.named_steps["prep"].get_feature_names_out()
    m = pipe.named_steps["model"]
    imp = np.abs(m.coef_[0]) if hasattr(m, "coef_") else m.feature_importances_
    return pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False)

spw = float((y_fit == 0).sum() / (y_fit == 1).sum())
print(f"Class imbalance: positive class is {y_all.mean():.2%} of training rows; scale_pos_weight={spw:.1f}")

# COMMAND ----------

# DBTITLE 1,Time a small fit before full training
sample = fit_df.sample(frac=0.1, random_state=SEED)
for name, pipe in build_models(spw).items():
    t0 = time.time(); pipe.fit(sample[FEATURES], sample[TARGET])
    print(f"{name}: 10% sample fit {time.time() - t0:.1f}s -> full fit estimate ~{(time.time() - t0) * 10 * 2:.0f}s (fit + refit)")

# COMMAND ----------

# DBTITLE 1,Train, validate, refit and log each model
results, run_rows = [], []
with mlflow.start_run(run_name="training_jan_sep_2026") as parent:
    mlflow.set_tags({"stage": "training", "target": "first 30+ DPD from current", "data": "synthetic"})
    mlflow.log_params({"train_window": f"{TRAIN_START}..{TRAIN_END}", "valid_window": f"{VALID_START}..{TRAIN_END}",
                       "n_features": len(FEATURES), "feature_table": FEATURE_TABLE})
    for name, pipe in build_models(spw).items():
        with mlflow.start_run(run_name=name, nested=True) as run:
            # 1) fit on Jan-Jul, evaluate on Aug-Sep, choose threshold on validation only
            pipe.fit(X_fit, y_fit)
            p_val = pipe.predict_proba(X_val)[:, 1]
            thr = best_f1_threshold(y_val, p_val)
            val_m = evaluate(y_val, p_val, thr, "val")
            fig = curves_figure(y_val, p_val, name); mlflow.log_figure(fig, "plots/val_pr_roc_curves.png"); plt.close(fig)
            # 2) refit the same pipeline on all of Jan-Sep and log it as the final model
            final = build_models(spw)[name].fit(X_all, y_all)
            imp = feature_importance(final)
            mlflow.log_text(imp.to_csv(index=False), "feature_importance.csv")
            mlflow.log_params({**{f"model_{k}": v for k, v in final.named_steps["model"].get_params().items()
                                  if isinstance(v, (int, float, str, bool)) and v is not None},
                               "decision_threshold": round(thr, 6), "model_family": name})
            mlflow.log_metrics({**val_m, "n_train": len(X_fit), "n_valid": len(X_val), "n_final_fit": len(X_all),
                                "decision_threshold": thr})
            mlflow.log_dict({"features": FEATURES, "num_features": NUM_FEATURES, "cat_features": CAT_FEATURES,
                             "decision_threshold": thr}, "model_config.json")
            example = X_all.head(5)
            info = mlflow.sklearn.log_model(final, name="model", input_example=example,
                                            signature=infer_signature(example, final.predict_proba(example)[:, 1]))
            results.append({"model": name, "threshold": thr, **val_m})
            run_rows.append((name, run.info.run_id, info.model_uri, float(thr), float(val_m["val_pr_auc"]), parent.info.run_id))
            print(f"{name}: val PR-AUC={val_m['val_pr_auc']:.4f} ROC-AUC={val_m['val_roc_auc']:.4f} thr={thr:.3f}")

res = pd.DataFrame(results).set_index("model")
display(res.round(4).reset_index())

# COMMAND ----------

# DBTITLE 1,Save run registry for downstream notebooks
runs_df = (spark.createDataFrame(run_rows, "model_name string, run_id string, model_uri string, decision_threshold double, val_pr_auc double, parent_run_id string")
           .withColumn("trained_at", F.current_timestamp())
           .withColumn("experiment_path", F.lit(EXPERIMENT)))
runs_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(RUNS_TABLE)
chk = spark.table(RUNS_TABLE)
print("runs logged:", chk.count()); assert chk.count() == 4
display(chk)