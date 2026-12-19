# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Silver Curation
# MAGIC
# MAGIC Cleans and conforms bronze data: type casting, deduplication, standardisation of inconsistent values (region casing / whitespace), treatment of invalid values (negative payment reversals set to null and flagged) and explicit missing-value flags. Results are summarised in a data-quality table `silver_dq_summary`.

# COMMAND ----------

# DBTITLE 1,Notebook configuration
CATALOG, SCHEMA = "khush_chadha", "edu_loan_risk"
FQ = f"{CATALOG}.{SCHEMA}"

# COMMAND ----------

# DBTITLE 1,Silver borrowers (CRM)
from pyspark.sql import functions as F, Window

b = spark.table(f"{FQ}.bronze_borrowers")
w = Window.partitionBy("borrower_id").orderBy(F.col("record_updated_at").desc(), F.col("_ingested_at").desc())
silver_borrowers = (b.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1")
    .select(
        "borrower_id",
        F.to_date("crm_created_date").alias("crm_created_date"),
        F.col("age").cast("int").alias("age"),
        F.initcap(F.trim("region")).alias("region"),
        F.trim("program_type").alias("program_type"),
        F.col("institution_tier").cast("int").alias("institution_tier"),
        F.col("household_income").cast("double").alias("household_income"),
        F.col("credit_score").cast("double").alias("credit_score"),
        (F.col("has_cosigner") == "Y").cast("int").alias("has_cosigner"),
        (F.col("first_generation_student") == "Y").cast("int").alias("first_generation_student"),
        F.to_timestamp("record_updated_at").alias("record_updated_at"))
    .withColumn("credit_score_missing", F.col("credit_score").isNull().cast("int"))
    .withColumn("income_missing", F.col("household_income").isNull().cast("int")))
silver_borrowers.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.silver_borrowers")

# COMMAND ----------

# DBTITLE 1,Silver loans (ERP)
l = spark.table(f"{FQ}.bronze_loans")
silver_loans = (l.dropDuplicates(["loan_id"])
    .select(
        "loan_id", "borrower_id",
        F.to_date("origination_date").alias("origination_date"),
        F.to_date("repayment_start_date").alias("repayment_start_date"),
        F.col("principal").cast("double").alias("principal"),
        F.col("interest_rate").cast("double").alias("interest_rate"),
        F.col("term_months").cast("int").alias("term_months"),
        F.col("monthly_payment").cast("double").alias("monthly_payment"),
        "loan_type"))
silver_loans.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.silver_loans")

# COMMAND ----------

# DBTITLE 1,Silver payments (servicing)
p = spark.table(f"{FQ}.bronze_payments")
silver_payments = (p.dropDuplicates(["payment_id"])
    .withColumn("amount_paid_raw", F.col("amount_paid").cast("double"))
    .select(
        "payment_id", "loan_id",
        F.to_date("statement_date").alias("statement_month"),
        F.to_date("due_date").alias("due_date"),
        F.col("amount_due").cast("double").alias("amount_due"),
        F.when(F.col("amount_paid_raw") < 0, None).otherwise(F.col("amount_paid_raw")).alias("amount_paid"),
        (F.col("amount_paid_raw") < 0).cast("int").alias("dq_negative_amount"),
        F.to_date("payment_date").alias("payment_date"),
        "payment_channel",
        F.col("days_past_due").cast("int").alias("days_past_due"))
    .withColumn("days_late", F.datediff("payment_date", "due_date"))
    .withColumn("payment_ratio", F.round(F.col("amount_paid") / F.col("amount_due"), 4)))
silver_payments.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.silver_payments")

# COMMAND ----------

# DBTITLE 1,Silver partner feed and events
pf = spark.table(f"{FQ}.bronze_partner_feed")
silver_partner = (pf.dropDuplicates(["borrower_id", "report_month"])
    .select(
        "borrower_id",
        F.to_date(F.concat("report_month", F.lit("-01"))).alias("report_month"),
        F.upper(F.trim("academic_status")).alias("academic_status"),
        F.upper(F.trim("employment_status")).alias("employment_status"),
        F.col("gpa").cast("double").alias("gpa"),
        F.col("credits_enrolled").cast("double").cast("int").alias("credits_enrolled")))
silver_partner.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.silver_partner_feed")

ev = spark.table(f"{FQ}.bronze_events")
silver_events = (ev.dropDuplicates(["event_id"])
    .select("event_id", "borrower_id",
            F.to_timestamp("event_ts").alias("event_ts"),
            F.lower("event_type").alias("event_type"), "channel")
    .withColumn("event_month", F.trunc("event_ts", "month")))
silver_events.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.silver_events")

# COMMAND ----------

# DBTITLE 1,Data quality summary
import pandas as pd
rows = []
for bronze, silver, keys in [("bronze_borrowers", "silver_borrowers", ["borrower_id"]), ("bronze_loans", "silver_loans", ["loan_id"]),
                             ("bronze_payments", "silver_payments", ["payment_id"]), ("bronze_partner_feed", "silver_partner_feed", ["borrower_id", "report_month"]),
                             ("bronze_events", "silver_events", ["event_id"])]:
    bn = spark.table(f"{FQ}.{bronze}").count()
    s = spark.table(f"{FQ}.{silver}"); sn = s.count()
    rows.append((silver, bn, sn, bn - sn, s.select(*keys).distinct().count() == sn))
dq = pd.DataFrame(rows, columns=["silver_table", "bronze_rows", "silver_rows", "duplicates_removed", "key_unique"])

sb, sp = spark.table(f"{FQ}.silver_borrowers"), spark.table(f"{FQ}.silver_payments")
extra = {
    "pct_credit_score_missing": sb.agg(F.avg("credit_score_missing")).first()[0] * 100,
    "pct_income_missing": sb.agg(F.avg("income_missing")).first()[0] * 100,
    "negative_payments_nulled": sp.agg(F.sum("dq_negative_amount")).first()[0],
    "distinct_regions_after_cleaning": sb.select("region").distinct().count(),
}
print({k: round(v, 2) for k, v in extra.items()})
spark.createDataFrame(dq).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.silver_dq_summary")
display(dq)
assert dq["key_unique"].all() and extra["distinct_regions_after_cleaning"] == 5