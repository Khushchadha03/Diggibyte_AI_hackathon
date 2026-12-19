# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Gold: Loan-Month Risk Features, Default Label and Portfolio KPIs
# MAGIC
# MAGIC **Grain:** one row per `loan_id` x `snapshot_month` (Jan-2026 ... Jan-2027). `snapshot_month` is the month being predicted.
# MAGIC
# MAGIC **Target definition (`default_flag`, early-warning default risk):** a loan that is **current (0 DPD) at the end of the previous month misses its payment in `snapshot_month` and becomes 30+ days past due**. Loans already delinquent at the start of the month are excluded from the population (they are handled by collections, not early warning).
# MAGIC
# MAGIC *Why not 60+ DPD?* EDA showed that with a 60+ DPD target, 0 of 48,216 current loans defaulted while 58% of 30-DPD loans rolled to 60 - last month's delinquency almost decided the label, which gives a late warning. The 30+ DPD early-warning target was chosen (confirmed by the user) so the model surfaces behaviour changes **before** the first missed payment. Jan-2027 rows have no label - they are the next-month scoring set.
# MAGIC
# MAGIC **Leakage control:** every behavioural feature is computed from months **strictly before** `snapshot_month` (window frames end at -1 month). The current month's payment, DPD, contact-centre calls and partner report are never used as features. Static CRM/ERP attributes are known at origination.
# MAGIC
# MAGIC Outputs: `gold_loan_month_features`, `gold_loan_default_labels`, `gold_portfolio_monthly_kpis` (BI view).

# COMMAND ----------

# DBTITLE 1,Notebook configuration
from pyspark.sql import functions as F, Window

CATALOG, SCHEMA = "khush_chadha", "edu_loan_risk"
FQ = f"{CATALOG}.{SCHEMA}"
SNAP_START, LAST_DATA_MONTH, SCORE_MONTH = "2026-01-01", "2026-12-01", "2027-01-01"

months = (spark.sql(f"SELECT explode(sequence(DATE'{SNAP_START}', DATE'{SCORE_MONTH}', INTERVAL 1 MONTH)) AS month")
          .withColumn("midx", F.months_between("month", F.lit(SNAP_START)).cast("int")))
loans = spark.table(f"{FQ}.silver_loans")
borrowers = spark.table(f"{FQ}.silver_borrowers")

# COMMAND ----------

# DBTITLE 1,Loan-month behaviour features (prior months only)
pay = spark.table(f"{FQ}.silver_payments")
loan_facts = (pay.groupBy("loan_id", F.col("statement_month").alias("month")).agg(
    F.max("days_past_due").alias("dpd"),
    F.max((F.col("days_past_due") > 0).cast("int")).alias("missed"),
    F.avg("payment_ratio").alias("payment_ratio"),
    F.max((F.col("payment_channel") == "AUTOPAY").cast("int")).alias("autopay"),
    F.avg("days_late").alias("days_late")))

# Grid: every month in which the loan is in repayment
loan_grid = (loans.select("loan_id", "borrower_id", "repayment_start_date").crossJoin(months)
             .filter(F.col("month") >= F.trunc("repayment_start_date", "month"))
             .join(loan_facts, ["loan_id", "month"], "left"))

w = Window.partitionBy("loan_id").orderBy("midx")
lag1, last3 = w.rangeBetween(-1, -1), w.rangeBetween(-3, -1)     # frames end strictly before snapshot month
loan_feat = loan_grid.select(
    "loan_id", "borrower_id", F.col("month").alias("snapshot_month"), "midx", "repayment_start_date",
    F.col("dpd").alias("dpd_current"),                                  # label only - never a feature
    F.max("dpd").over(lag1).alias("dpd_lag1"),
    F.max("missed").over(lag1).alias("missed_lag1"),
    F.max("payment_ratio").over(lag1).alias("payment_ratio_lag1"),
    F.max("autopay").over(lag1).alias("autopay_lag1"),
    F.sum("missed").over(last3).alias("missed_cnt_3m"),
    F.max("dpd").over(last3).alias("max_dpd_3m"),
    F.avg("payment_ratio").over(last3).alias("avg_payment_ratio_3m"),
    F.avg("days_late").over(last3).alias("avg_days_late_3m"),
    F.count("dpd").over(last3).alias("months_of_history"))

# COMMAND ----------

# DBTITLE 1,Borrower-month partner and engagement features
pf = spark.table(f"{FQ}.silver_partner_feed")
wp = Window.partitionBy("borrower_id").orderBy("report_month")
partner_facts = (pf.withColumn("prev_emp", F.lag("employment_status").over(wp))
    .select("borrower_id", F.col("report_month").alias("month"), "employment_status", "academic_status",
            ((F.col("employment_status") == "UNEMPLOYED") & F.col("prev_emp").startswith("EMPLOYED")).cast("int").alias("job_loss")))

ev = spark.table(f"{FQ}.silver_events")
event_types = ["portal_login", "hardship_inquiry", "contact_center_call", "autopay_cancelled", "address_change"]
event_facts = (ev.filter(F.col("event_type").isin(event_types))
               .groupBy("borrower_id", F.col("event_month").alias("month")).pivot("event_type", event_types).count())

b_grid = (borrowers.select("borrower_id").crossJoin(months)
          .join(partner_facts, ["borrower_id", "month"], "left")
          .join(event_facts, ["borrower_id", "month"], "left"))
# No event row in an observed month means zero events (months up to Dec-2026 only)
for c in event_types:
    b_grid = b_grid.withColumn(c, F.when(F.col("month") <= F.lit(LAST_DATA_MONTH), F.coalesce(F.col(c), F.lit(0))))

wb = Window.partitionBy("borrower_id").orderBy("midx")
b1, b3, b32 = wb.rangeBetween(-1, -1), wb.rangeBetween(-3, -1), wb.rangeBetween(-3, -2)
emp_lag1 = F.max("employment_status").over(b1)
borrower_feat = b_grid.select(
    "borrower_id", F.col("month").alias("snapshot_month"),
    F.max("portal_login").over(b1).alias("logins_lag1"),
    F.avg("portal_login").over(b3).alias("logins_avg_3m"),
    (F.max("portal_login").over(b1) - F.avg("portal_login").over(b32)).alias("login_change"),
    F.sum("hardship_inquiry").over(b3).alias("hardship_inq_3m"),
    F.max("contact_center_call").over(b1).alias("contact_calls_lag1"),
    F.sum("autopay_cancelled").over(b3).alias("autopay_cancel_3m"),
    F.sum("address_change").over(b3).alias("address_change_3m"),
    F.coalesce(emp_lag1, F.lit("MISSING")).alias("employment_status_lag1"),
    F.coalesce(F.max("academic_status").over(b1), F.lit("MISSING")).alias("academic_status_lag1"),
    F.when(emp_lag1.isNull() | (emp_lag1 == "UNKNOWN"), None).otherwise((emp_lag1 == "UNEMPLOYED").cast("int")).alias("unemployed_lag1"),
    F.coalesce(F.sum("job_loss").over(b3), F.lit(0)).alias("job_loss_3m"),
    emp_lag1.isNull().cast("int").alias("partner_missing_lag1"))

# COMMAND ----------

# DBTITLE 1,Assemble gold feature table with label
n_loans = loans.groupBy("borrower_id").agg(F.count("*").alias("num_loans_borrower"))
static = (loans.select("loan_id", "principal", "interest_rate", "term_months", "monthly_payment", "loan_type")
          .join(loans.select("loan_id", "borrower_id"), "loan_id")
          .join(borrowers.select("borrower_id", "age", "region", "program_type", "institution_tier", "household_income",
                                 "credit_score", "has_cosigner", "first_generation_student", "credit_score_missing", "income_missing"), "borrower_id")
          .join(n_loans, "borrower_id"))

gold = (loan_feat.join(borrower_feat, ["borrower_id", "snapshot_month"], "left")
        .join(static.drop("borrower_id"), "loan_id")
        .withColumn("payment_to_income", F.round(F.col("monthly_payment") * 12 / F.col("household_income"), 4))
        .withColumn("months_in_repayment", F.months_between("snapshot_month", F.trunc("repayment_start_date", "month")).cast("int"))
        # population: in repayment and current (0 DPD) at the end of the previous month (Jan-2026 / first month: no prior record)
        .filter(F.coalesce(F.col("dpd_lag1"), F.lit(0)) == 0)
        # label: first missed payment -> 30+ DPD in the snapshot month
        .withColumn("default_flag", F.when(F.col("dpd_current").isNull(), None)
                                     .otherwise((F.col("dpd_current") >= 30).cast("int")))
        .withColumn("dataset", F.when(F.col("snapshot_month") <= "2026-09-01", "train")
                               .when(F.col("snapshot_month") <= LAST_DATA_MONTH, "test").otherwise("score"))
        .drop("midx", "dpd_current", "repayment_start_date"))

gold.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.gold_loan_month_features")
(spark.table(f"{FQ}.gold_loan_month_features").filter("default_flag IS NOT NULL")
      .select("loan_id", "snapshot_month", "default_flag", "dataset")
      .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.gold_loan_default_labels"))
display(spark.table(f"{FQ}.gold_loan_month_features").groupBy("snapshot_month", "dataset")
        .agg(F.count("*").alias("loans"), F.sum("default_flag").alias("defaults"),
             F.round(F.avg("default_flag") * 100, 2).alias("default_rate_pct")).orderBy("snapshot_month"))

# COMMAND ----------

# DBTITLE 1,Portfolio KPIs for the BI view
panel = (loan_grid.filter(F.col("month") <= LAST_DATA_MONTH)
         .join(borrowers.select("borrower_id", "program_type", "region"), "borrower_id"))
labels = spark.table(f"{FQ}.gold_loan_default_labels").withColumnRenamed("snapshot_month", "month")
hardship = event_facts.select("borrower_id", "month", F.col("hardship_inquiry"))
kpis = (panel.join(labels.select("loan_id", "month", "default_flag"), ["loan_id", "month"], "left")
        .groupBy("month", "program_type", "region").agg(
            F.count("*").alias("active_loans"),
            F.sum((F.col("dpd") > 0).cast("int")).alias("delinquent_loans"),
            F.sum((F.col("dpd") >= 60).cast("int")).alias("dpd60_plus_loans"),
            F.sum(F.coalesce("default_flag", F.lit(0))).alias("new_defaults"),        # new 30+ DPD from current
            F.sum(F.when(F.col("default_flag").isNotNull(), 1).otherwise(0)).alias("at_risk_population"),
            F.round(F.avg("payment_ratio"), 4).alias("avg_payment_ratio"),
            F.round(F.avg("autopay"), 4).alias("autopay_share")))
kpis = kpis.join(hardship.join(borrowers.select("borrower_id", "program_type", "region"), "borrower_id")
                 .groupBy("month", "program_type", "region").agg(F.sum("hardship_inquiry").alias("hardship_inquiries")),
                 ["month", "program_type", "region"], "left")
kpis.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.gold_portfolio_monthly_kpis")
display(spark.table(f"{FQ}.gold_portfolio_monthly_kpis").groupBy("month")
        .agg(F.sum("active_loans").alias("active_loans"), F.sum("new_defaults").alias("new_defaults"),
             F.round(F.sum("delinquent_loans") / F.sum("active_loans") * 100, 2).alias("delinquency_pct")).orderBy("month"))

# COMMAND ----------

# DBTITLE 1,Gold validation: keys, leakage and label checks
g = spark.table(f"{FQ}.gold_loan_month_features")
n, n_keys = g.count(), g.select("loan_id", "snapshot_month").distinct().count()

# Leakage check: dpd_lag1 must equal the DPD reported in the PREVIOUS statement month
prev = loan_facts.select("loan_id", F.add_months("month", 1).alias("snapshot_month"), F.col("dpd").alias("dpd_prev"))
mismatch = g.join(prev, ["loan_id", "snapshot_month"], "inner").filter("dpd_lag1 <> dpd_prev").count()

# Label check: every positive is current last month and 30+ DPD in the snapshot month
pos_bad = (g.filter("default_flag = 1")
           .join(loan_facts.select("loan_id", F.col("month").alias("snapshot_month"), "dpd"), ["loan_id", "snapshot_month"])
           .filter("dpd < 30 OR coalesce(dpd_lag1, 0) > 0").count())
score_rows = g.filter("dataset = 'score'").count()
print(f"rows={n} unique_keys={n_keys} dpd_lag1_mismatches={mismatch} invalid_positives={pos_bad} score_rows(Jan-2027)={score_rows}")
assert n == n_keys and mismatch == 0 and pos_bad == 0 and score_rows > 0