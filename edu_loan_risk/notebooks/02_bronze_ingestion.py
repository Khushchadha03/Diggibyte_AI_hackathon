# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Bronze Ingestion (Auto Loader)
# MAGIC
# MAGIC Incrementally ingests the landed source files into bronze Delta tables with Auto Loader (`availableNow` trigger). Bronze keeps every column **as delivered (string)** plus lineage columns `_source_file` and `_ingested_at`; no cleaning happens here.
# MAGIC
# MAGIC Set the `full_refresh` widget to `true` after regenerating data in notebook 01 (same file names are re-delivered, so checkpoints and bronze tables are reset). Use `false` to pick up only new files.

# COMMAND ----------

# DBTITLE 1,Notebook configuration
CATALOG, SCHEMA, VOLUME = "khush_chadha", "edu_loan_risk", "raw_files"
FQ = f"{CATALOG}.{SCHEMA}"
VOL_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
LANDING = f"{VOL_PATH}/landing"          # source files written by notebook 01
CHECKPOINTS = f"{VOL_PATH}/_checkpoints"  # Auto Loader checkpoints / schema locations

# COMMAND ----------

# DBTITLE 1,Ingestion parameters
dbutils.widgets.dropdown("full_refresh", "true", ["true", "false"], "Full refresh")
FULL_REFRESH = dbutils.widgets.get("full_refresh") == "true"

# source folder -> (bronze table, file format)
SOURCES = {
    "crm":      ("bronze_borrowers",    "csv"),
    "erp":      ("bronze_loans",        "csv"),
    "payments": ("bronze_payments",     "csv"),
    "partner":  ("bronze_partner_feed", "csv"),
    "events":   ("bronze_events",       "json"),
}
if FULL_REFRESH:
    for src, (tbl, _) in SOURCES.items():
        spark.sql(f"DROP TABLE IF EXISTS {FQ}.{tbl}")
    dbutils.fs.rm(CHECKPOINTS, True)
print("full_refresh =", FULL_REFRESH)

# COMMAND ----------

# DBTITLE 1,Auto Loader ingestion into bronze tables
from pyspark.sql import functions as F

def ingest(src, tbl, fmt):
    reader = (spark.readStream.format("cloudFiles")
              .option("cloudFiles.format", fmt)
              .option("cloudFiles.inferColumnTypes", "false")       # keep raw values as strings
              .option("cloudFiles.schemaLocation", f"{CHECKPOINTS}/{tbl}/_schema"))
    if fmt == "csv":
        reader = reader.option("header", "true")
    q = (reader.load(f"{LANDING}/{src}")
         .withColumn("_source_file", F.col("_metadata.file_path"))
         .withColumn("_ingested_at", F.current_timestamp())
         .writeStream
         .option("checkpointLocation", f"{CHECKPOINTS}/{tbl}")
         .trigger(availableNow=True)
         .toTable(f"{FQ}.{tbl}"))
    q.awaitTermination()

for src, (tbl, fmt) in SOURCES.items():
    ingest(src, tbl, fmt)
    print(f"Ingested {src} -> {FQ}.{tbl}")

# COMMAND ----------

# DBTITLE 1,Validate bronze row counts against landed files
import pandas as pd
checks = []
for src, (tbl, fmt) in SOURCES.items():
    bronze_n = spark.table(f"{FQ}.{tbl}").count()
    files_n = spark.table(f"{FQ}.{tbl}").select("_source_file").distinct().count()
    raw = spark.read.format(fmt).option("header", "true").load(f"{LANDING}/{src}").count()
    checks.append((tbl, files_n, raw, bronze_n, raw == bronze_n))
chk = pd.DataFrame(checks, columns=["bronze_table", "files", "raw_rows", "bronze_rows", "match"])
display(chk)
assert chk["match"].all(), "Bronze row counts do not match landed files"