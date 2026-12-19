# Databricks notebook source
# MAGIC %md
# MAGIC # 10 - Next-Month Prediction (January 2027), Explanations and AI Case Summaries
# MAGIC
# MAGIC Scores every loan that is current at the end of December 2026 with the Unity Catalog **champion** model (`edu_loan_default_risk_model@champion`) to estimate the risk of a first missed payment in **January 2027**.
# MAGIC
# MAGIC * **Risk bands (BR-01, adjustable):** the widget `decision_threshold` overrides the validated threshold; HIGH >= threshold, MEDIUM >= 50% of threshold, LOW otherwise.
# MAGIC * **Explainability:** per-loan SHAP top-3 risk drivers from the champion pipeline.
# MAGIC * **Edge case / low confidence (BR-05):** missing credit score, missing partner report last month, < 3 months of history, or score within +/-5% of the threshold (narrow band around the decision boundary) -> manual review before any action.
# MAGIC * **Actions** follow the approved business rules deterministically (BR-02..BR-06); the LLM only *explains* them.
# MAGIC * **LLM grounded summary:** `ai_query` on `system.ai.claude-haiku-5-5` receives only the structured evidence JSON + approved rules, returns JSON, and each summary is checked (rule ids approved, action matches the rule engine, and every number / feature name in the narrative must appear in the evidence JSON or the approved rules).
# MAGIC
# MAGIC Outputs: `gold_next_month_predictions`, `gold_case_ai_summaries`, BI view `vw_loan_risk_bi`.

# COMMAND ----------

# DBTITLE 1,Install libraries
# MAGIC %pip install -q "numpy==1.26.4" lightgbm xgboost shap databricks-feature-engineering
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Notebook configuration
import json, numpy as np, pandas as pd, mlflow, shap
from mlflow import MlflowClient
from pyspark.sql import functions as F, types as T
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup

CATALOG, SCHEMA = "khush_chadha", "edu_loan_risk"
FQ = f"{CATALOG}.{SCHEMA}"
FEATURE_TABLE, GOLD_TABLE = f"{FQ}.fs_loan_risk_features", f"{FQ}.gold_loan_month_features"
UC_MODEL = f"{FQ}.edu_loan_default_risk_model"
PRED_TABLE, AI_TABLE, BI_VIEW = f"{FQ}.gold_next_month_predictions", f"{FQ}.gold_case_ai_summaries", f"{FQ}.vw_loan_risk_bi"
RULES_PATH = "/Volumes/khush_chadha/edu_loan_risk/raw_files/reference/business_rules.json"
LLM_ENDPOINT = "system.ai.claude-haiku-5-5"
SCORE_MONTH, SEED = "2027-01-01", 42
CONF_BAND = 0.05    # BR-05: score within +/-5% of the threshold is low confidence (was 20%, which flagged every HIGH loan)
TEST_PRED_TABLE = f"{FQ}.gold_test_predictions"
BAND_RATE_TABLE = f"{FQ}.ml_band_observed_rates"
MAX_AI_CASES = 40   # cost guard for LLM summaries

mlflow.set_registry_uri("databricks-uc")
client, fe = MlflowClient(), FeatureEngineeringClient()
mv = client.get_model_version_by_alias(UC_MODEL, "champion")
model = mlflow.sklearn.load_model(f"models:/{UC_MODEL}@champion")
cfg = mlflow.artifacts.load_dict(f"runs:/{mv.tags['training_run_id']}/model_config.json")
FEATURES, NUM_FEATURES = cfg["features"], cfg["num_features"]

dbutils.widgets.text("decision_threshold", "", "Decision threshold (blank = validated)")
w = dbutils.widgets.get("decision_threshold").strip()
THRESHOLD = float(w) if w else float(mv.tags["decision_threshold"])
rules = json.loads(dbutils.fs.head(RULES_PATH, 100000))
APPROVED_RULE_IDS = {r["rule_id"] for r in rules}
print(f"champion v{mv.version} ({mv.tags['model_family']}) | threshold={THRESHOLD:.4f} | rules={sorted(APPROVED_RULE_IDS)}")

# COMMAND ----------

# DBTITLE 1,Load January 2027 features from the feature store
keys = (spark.table(GOLD_TABLE).filter(F.col("snapshot_month") == SCORE_MONTH)
        .select("loan_id", "snapshot_month", "borrower_id", "region", "program_type"))
score = fe.create_training_set(df=keys, label=None, exclude_columns=[], feature_lookups=[
    FeatureLookup(table_name=FEATURE_TABLE, lookup_key="loan_id", timestamp_lookup_key="snapshot_month",
                  feature_names=[f for f in FEATURES if f != "program_type"])]).load_df().toPandas()
score[NUM_FEATURES] = score[NUM_FEATURES].astype(float)
print(f"loans to score for {SCORE_MONTH}: {len(score)} (keys={keys.count()})")
assert len(score) == keys.count() and score.loan_id.is_unique

# COMMAND ----------

# DBTITLE 1,Score, band, confidence and rule-based action
score["risk_score"] = model.predict_proba(score[FEATURES])[:, 1]
score["risk_band"] = np.select([score.risk_score >= THRESHOLD, score.risk_score >= 0.5 * THRESHOLD], ["HIGH", "MEDIUM"], "LOW")

def confidence_reasons(r):
    out = []
    if r.credit_score_missing == 1: out.append("missing credit score")
    if r.partner_missing_lag1 == 1: out.append("missing partner report last month")
    if r.months_of_history < 3: out.append("fewer than 3 months of payment history")
    if abs(r.risk_score - THRESHOLD) <= CONF_BAND * THRESHOLD: out.append(f"score within +/-{int(CONF_BAND*100)}% of threshold")
    return out

def action(r):
    if r.low_confidence:
        return "MANUAL_REVIEW", ["BR-05", "BR-07"]
    hardship = (r.hardship_inq_3m or 0) > 0 or (r.job_loss_3m or 0) > 0
    if r.risk_band == "HIGH":
        return ("HARDSHIP_OPTIONS_THEN_COLLECTIONS_OUTREACH", ["BR-06", "BR-02", "BR-07"]) if hardship else ("COLLECTIONS_OUTREACH", ["BR-02", "BR-07"])
    if r.risk_band == "MEDIUM":
        return ("HARDSHIP_OPTIONS_AND_REMINDER", ["BR-06", "BR-03"]) if hardship else ("PAYMENT_REMINDER_AUTOPAY", ["BR-03"])
    return "STANDARD_SERVICING", ["BR-04"]

# Scores are class-weighted rankings, not probabilities. To give reviewers a grounded base rate, report the
# OBSERVED default rate of each band on the Oct-Dec hold-out (same champion model, same threshold).
hold = spark.table(TEST_PRED_TABLE).filter(F.col("model_name") == mv.tags["model_family"]).select("risk_score", "default_flag").toPandas()
hold["risk_band"] = np.select([hold.risk_score >= THRESHOLD, hold.risk_score >= 0.5 * THRESHOLD], ["HIGH", "MEDIUM"], "LOW")
band_rates = hold.groupby("risk_band").agg(holdout_loans=("default_flag", "size"), holdout_defaults=("default_flag", "sum"),
                                           observed_default_rate=("default_flag", "mean")).reset_index()
spark.createDataFrame(band_rates).withColumn("threshold", F.lit(THRESHOLD)).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(BAND_RATE_TABLE)
display(band_rates)
score["band_observed_rate"] = score.risk_band.map(dict(zip(band_rates.risk_band, band_rates.observed_default_rate))).astype(float)

score["confidence_reasons"] = score.apply(confidence_reasons, axis=1)
score["low_confidence"] = score.confidence_reasons.str.len() > 0
score[["recommended_action", "rule_ids"]] = score.apply(lambda r: pd.Series(action(r)), axis=1)
display(score.groupby(["risk_band", "low_confidence"]).agg(loans=("loan_id", "count"), avg_score=("risk_score", "mean")).reset_index())
high_share = score.loc[score.risk_band == "HIGH", "low_confidence"].mean()
print(f"HIGH loans flagged low-confidence: {high_share:.1%} (BR-05 band = +/-{CONF_BAND:.0%}; the previous +/-20% band flagged 100%)")

# COMMAND ----------

# DBTITLE 1,Per-loan SHAP top drivers
prep, est = model.named_steps["prep"], model.named_steps["model"]
to_dense = lambda X: X.toarray() if hasattr(X, "toarray") else np.asarray(X)
Xt = to_dense(prep.transform(score[FEATURES]))
names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
# background = training months (Jan-Sep) so contributions are relative to the training population
bg_keys = spark.table(GOLD_TABLE).filter("dataset = 'train'").select("loan_id", "snapshot_month").sample(0.05, seed=SEED)
bg = spark.table(FEATURE_TABLE).join(bg_keys, ["loan_id", "snapshot_month"]).select(*FEATURES).toPandas()
bg[NUM_FEATURES] = bg[NUM_FEATURES].astype(float)
explainer = shap.LinearExplainer(est, to_dense(prep.transform(bg))) if hasattr(est, "coef_") else shap.TreeExplainer(est)
sv = explainer.shap_values(Xt)
sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if np.ndim(sv) == 3 else sv)

def raw_value(feat, i):
    for c in cfg["cat_features"]:
        if feat.startswith(c + "_"):
            return c, str(score.iloc[i][c])
    v = score.iloc[i][feat]
    return feat, None if pd.isna(v) else str(round(float(v), 4))

drivers = []
for i in range(len(score)):
    top = [j for j in np.argsort(-sv[i]) if sv[i, j] > 0][:3]
    drivers.append([{"feature": raw_value(names[j], i)[0], "value": raw_value(names[j], i)[1],
                     "impact": round(float(sv[i, j]), 4)} for j in top])
score["top_drivers"] = drivers
print("rows with >=1 positive driver:", int((score.top_drivers.str.len() > 0).sum()), "of", len(score))
display(score.sort_values("risk_score", ascending=False)[["loan_id", "risk_score", "risk_band", "top_drivers"]].head(5))

# COMMAND ----------

# DBTITLE 1,Save next-month predictions
driver_t = T.ArrayType(T.StructType([T.StructField("feature", T.StringType()), T.StructField("value", T.StringType()),
                                     T.StructField("impact", T.DoubleType())]))
out_cols = ["loan_id", "borrower_id", "snapshot_month", "region", "program_type", "risk_score", "risk_band", "low_confidence",
            "confidence_reasons", "recommended_action", "rule_ids", "top_drivers", "credit_score_missing", "partner_missing_lag1",
            "months_of_history", "hardship_inq_3m", "job_loss_3m", "autopay_lag1", "logins_lag1", "login_change", "band_observed_rate"]
schema = T.StructType([T.StructField("loan_id", T.StringType()), T.StructField("borrower_id", T.StringType()),
    T.StructField("snapshot_month", T.DateType()), T.StructField("region", T.StringType()), T.StructField("program_type", T.StringType()),
    T.StructField("risk_score", T.DoubleType()), T.StructField("risk_band", T.StringType()), T.StructField("low_confidence", T.BooleanType()),
    T.StructField("confidence_reasons", T.ArrayType(T.StringType())), T.StructField("recommended_action", T.StringType()),
    T.StructField("rule_ids", T.ArrayType(T.StringType())), T.StructField("top_drivers", driver_t)] +
    [T.StructField(c, T.DoubleType()) for c in out_cols[12:]])
recs = score[out_cols].copy()
recs["snapshot_month"] = pd.to_datetime(recs.snapshot_month).dt.date
recs = recs.astype(object).where(pd.notna(recs), None)
pred_sdf = (spark.createDataFrame(recs.to_dict("records"), schema)
            .withColumn("decision_threshold", F.lit(THRESHOLD)).withColumn("model_version", F.lit(int(mv.version)))
            .withColumn("scored_at", F.current_timestamp()))
pred_sdf.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(PRED_TABLE)
saved = spark.table(PRED_TABLE)
print("saved:", saved.count(), "| unique loans:", saved.select("loan_id").distinct().count())
assert saved.count() == len(score) == saved.select("loan_id").distinct().count()
display(saved.groupBy("risk_band", "recommended_action").count().orderBy("risk_band", "recommended_action"))

# COMMAND ----------

# DBTITLE 1,LLM grounded case summaries (ai_query)
# Cases (capped for cost): top HIGH-band loans, top clean MEDIUM loans, lowest-risk clean LOW loans, and missing-data edge cases
# (any band). These cover each story used in DEMO_WALKTHROUGH.md.
high = saved.filter("risk_band = 'HIGH'").orderBy(F.desc("risk_score")).limit(MAX_AI_CASES // 2)
mid = saved.filter("risk_band = 'MEDIUM' AND low_confidence = false").orderBy(F.desc("risk_score")).limit(6)
low = saved.filter("risk_band = 'LOW' AND low_confidence = false").orderBy(F.asc("risk_score")).limit(6)
edge = (saved.filter("credit_score_missing = 1 OR partner_missing_lag1 = 1 OR months_of_history < 3")
        .orderBy(F.asc("months_of_history"), F.desc("risk_score")).limit(MAX_AI_CASES // 2 - 6))
cases = high.unionByName(mid).unionByName(low).unionByName(edge).dropDuplicates(["loan_id"])
evidence = F.to_json(F.struct("loan_id", F.round("risk_score", 4).alias("risk_score"), "decision_threshold", "risk_band",
                              "low_confidence", "confidence_reasons", "recommended_action", "rule_ids", "top_drivers",
                              "hardship_inq_3m", "job_loss_3m", "months_of_history",
                              F.round("band_observed_rate", 4).alias("band_observed_default_rate_oct_dec_holdout")))
instructions = ("You are a loan-servicing assistant. Write a short case summary for a human reviewer using ONLY the EVIDENCE JSON "
    "and the APPROVED RULES. Do not invent facts, do not mention protected characteristics, and do not change the recommended_action. "
    "If low_confidence is true, say clearly that manual review is required and why. Respond with JSON only: "
    '{"summary": string (max 80 words, quote numbers exactly as given in the evidence), "recommended_action": string (copy from evidence), "rule_ids": [string], "key_evidence": [string]}')
prompts = cases.withColumn("evidence_json", evidence).withColumn("prompt", F.concat_ws("\n\n", F.lit(instructions),
    F.concat(F.lit("APPROVED RULES: "), F.lit(json.dumps(rules))), F.concat(F.lit("EVIDENCE: "), F.col("evidence_json"))))
resp_t = "struct<summary:string, recommended_action:string, rule_ids:array<string>, key_evidence:array<string>>"
ai = (prompts.withColumn("resp", F.expr(f"ai_query('{LLM_ENDPOINT}', prompt, failOnError => false)"))
      .withColumn("raw_response", F.col("resp.result")).withColumn("llm_error", F.col("resp.errorMessage"))
      .withColumn("parsed", F.from_json(F.regexp_extract("raw_response", r"(?s)(\{.*\})", 1), resp_t))
      .select("loan_id", "risk_band", "low_confidence", "recommended_action", "rule_ids", "evidence_json", "raw_response", "llm_error",
              F.col("parsed.summary").alias("ai_summary"), F.col("parsed.rule_ids").alias("ai_rule_ids"),
              F.col("parsed.recommended_action").alias("ai_action"), F.col("parsed.key_evidence").alias("ai_key_evidence")))
# Numeric / feature grounding: every number and snake_case feature name in the narrative must come from the evidence JSON or the rules.
import re
_num = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
def _nums(text):
    return {float(x) for x in _num.findall(text or "")}
RULE_NUMS = _nums(json.dumps(rules)) | {30.0}       # rule text values (days, %, DPD)
def _ground(evidence_json, summary, key_evidence):
    ev = json.loads(evidence_json) if evidence_json else {}
    allowed = _nums(evidence_json) | RULE_NUMS
    allowed |= {round(v * 100, 1) for v in list(allowed)} | {round(v, 1) for v in list(allowed)}  # 0.91 may be quoted as 91%
    allowed |= {float(len(ev.get(k) or [])) for k in ("top_drivers", "confidence_reasons", "rule_ids")}
    text = " ".join([summary or ""] + list(key_evidence or []))
    bad = []
    for tok in _num.findall(text):
        v = float(tok)
        if not any(abs(v - a) <= 0.006 + 0.0051 * abs(a) for a in allowed):
            bad.append(tok)
    feats = {d["feature"] for d in (ev.get("top_drivers") or [])}
    for f in set(re.findall(r"\b[a-z]+(?:_[a-z0-9]+)+\b", text)):
        if f not in feats and f not in json.dumps(ev) and f not in json.dumps(rules):
            bad.append(f)
    return {"grounded": len(bad) == 0, "unsupported": sorted(set(bad))}
ground_udf = F.udf(_ground, "struct<grounded:boolean, unsupported:array<string>>")
ai = (ai.withColumn("g", ground_udf("evidence_json", "ai_summary", "ai_key_evidence"))
        .withColumn("numbers_grounded", F.coalesce(F.col("g.grounded"), F.lit(False)))
        .withColumn("unsupported_claims", F.col("g.unsupported")).drop("g"))

approved = F.array(*[F.lit(r) for r in sorted(APPROVED_RULE_IDS)])
ai = (ai.withColumn("rules_grounded", F.size(F.array_except(F.coalesce("ai_rule_ids", F.array()), approved)) == 0)
        .withColumn("action_consistent", F.col("ai_action") == F.col("recommended_action"))
        .withColumn("mentions_manual_review", F.when(F.col("low_confidence"), F.lower("ai_summary").contains("manual review")))
        .withColumn("passed_checks", F.coalesce(F.col("ai_summary").isNotNull() & F.col("rules_grounded") & F.col("action_consistent")
                                                & F.coalesce("mentions_manual_review", F.lit(True)) & F.col("numbers_grounded"), F.lit(False)))
        .withColumn("model_endpoint", F.lit(LLM_ENDPOINT)).withColumn("generated_at", F.current_timestamp()))
ai.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(AI_TABLE)
res = spark.table(AI_TABLE)
display(res.groupBy("low_confidence").agg(F.count("*").alias("cases"), F.sum(F.col("ai_summary").isNotNull().cast("int")).alias("parsed"),
                                          F.sum(F.col("numbers_grounded").cast("int")).alias("numbers_grounded"),
                                          F.sum(F.col("passed_checks").cast("int")).alias("passed_checks"),
                                          F.sum(F.col("llm_error").isNotNull().cast("int")).alias("llm_errors")))
display(res.select("loan_id", "risk_band", "low_confidence", "recommended_action", "ai_summary", "ai_rule_ids", "numbers_grounded", "unsupported_claims", "passed_checks").limit(6))

# COMMAND ----------

# DBTITLE 1,BI view for dashboards
spark.sql(f"""CREATE OR REPLACE VIEW {BI_VIEW}
COMMENT 'Loan-level January 2027 early-warning risk with bands, actions and AI summaries (synthetic data)' AS
SELECT p.loan_id, p.borrower_id, p.snapshot_month AS prediction_month, p.region, p.program_type, p.risk_score, p.risk_band,
       p.decision_threshold, p.low_confidence, array_join(p.confidence_reasons, '; ') AS confidence_reasons,
       p.recommended_action, array_join(p.rule_ids, ', ') AS rule_ids,
       array_join(transform(p.top_drivers, d -> concat(d.feature, '=', coalesce(d.value, 'null'))), '; ') AS top_drivers,
       a.ai_summary, a.passed_checks AS ai_summary_passed_checks, p.model_version, p.scored_at
FROM {PRED_TABLE} p LEFT JOIN {AI_TABLE} a ON p.loan_id = a.loan_id""")
v = spark.table(BI_VIEW)
print("BI view rows:", v.count()); assert v.count() == spark.table(PRED_TABLE).count()
display(v.groupBy("region", "risk_band").count().orderBy("region", "risk_band"))

# COMMAND ----------

# DBTITLE 1,Assumptions and limitations
# MAGIC %md
# MAGIC ## Assumptions and limitations
# MAGIC
# MAGIC * **Synthetic data only.** All loans, borrowers, payments and partner reports are generated in `01_synthetic_data_generation`; results do not describe any real portfolio.
# MAGIC * **Target:** `default_flag = 1` when a loan that was current (0 DPD) at the end of the previous month is 30+ DPD in the snapshot month (an early-warning event, not a charge-off). January 2027 is scored from data up to December 2026.
# MAGIC * **Champion = regularised LightGBM** (selected automatically by hold-out PR-AUC): 0.1124 vs 0.1120 for the baseline logistic regression, which is a statistical tie (the baseline is better on validation, 0.112 vs 0.105). LightGBM's clear advantage is calibration-in-the-large (Brier 0.044 vs 0.187). Ranking is useful (top-10% lift about 3.3) but precision at the threshold is low (about 16%).
# MAGIC * **Scores are not calibrated probabilities.** LightGBM uses a softened class weight, which brings scores closer to true rates, but thresholds and bands are still relative to the validated threshold (0.3872). Observed Oct-Dec hold-out default rates per band are stored in `ml_band_observed_rates` (HIGH 16.1%, MEDIUM 7.3%, LOW 2.2%) and used as the reviewer-facing base rate.
# MAGIC * **BR-05 band:** low confidence = score within +/-5% of the threshold (earlier +/-20% flagged every HIGH loan, making the flag uninformative). Missing credit score, missing partner report and thin history still trigger it. Observed default rate per band on the Oct-Dec hold-out is stored in `ml_band_observed_rates` and shown to reviewers instead of pretending scores are probabilities.
# MAGIC * **Fairness:** `region` and `age` are excluded from the model inputs, and explanations/LLM prompts contain no protected characteristics (BR-08). `region` is kept only in the BI view for portfolio monitoring.
# MAGIC * **LLM summaries** are decision support (BR-07). They receive only structured evidence plus the approved rules, and are validated automatically (rule ids approved, action unchanged, manual review mentioned for low-confidence cases, and every number / feature name must be present in the evidence JSON or rules - `numbers_grounded`, with offenders listed in `unsupported_claims`). Failed checks are kept with `passed_checks = false` for human review.