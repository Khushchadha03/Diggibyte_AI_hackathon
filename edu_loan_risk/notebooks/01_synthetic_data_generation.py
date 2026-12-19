# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Synthetic Education Loan Source Data (Jan-Dec 2026)
# MAGIC
# MAGIC Generates **fully synthetic** source extracts that mimic the systems in scope and lands them as files in the UC volume (controlled file exchange):
# MAGIC
# MAGIC | Source system | File(s) | Grain |
# MAGIC | --- | --- | --- |
# MAGIC | CRM | `landing/crm/borrowers.csv` | borrower |
# MAGIC | ERP / loan servicing | `landing/erp/loans.csv` | loan |
# MAGIC | Servicing payments | `landing/payments/payments_2026_MM.csv` (12 files) | loan x month |
# MAGIC | Partner feed (academic + employment verification) | `landing/partner/partner_feed_2026_MM.csv` | borrower x month |
# MAGIC | Digital event stream | `landing/events/events_2026_MM.json` (JSON lines) | event |
# MAGIC | Approved business rules (for AI layer) | `reference/business_rules.json` | rule |
# MAGIC
# MAGIC **Simulation assumptions (explicit):** a hidden borrower risk score drives job loss, withdrawal and missed payments; job loss / withdrawal / autopay cancellation raise the chance of a missed payment; two consecutive missed payments = 60 days past due (DPD). A macro shock in Oct-Dec 2026 increases job loss (population drift), and a new 2026 cohort (more Online learners, thinner credit files) enters repayment Apr-Sep. Realistic noise is injected: missing credit scores / incomes, missing partner reports, duplicate rows, negative payment reversals and inconsistent region casing.

# COMMAND ----------

# DBTITLE 1,Notebook configuration
CATALOG, SCHEMA, VOLUME = "khush_chadha", "edu_loan_risk", "raw_files"
FQ = f"{CATALOG}.{SCHEMA}"
VOL_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
LANDING = f"{VOL_PATH}/landing"      # controlled file exchange (source files)
REFERENCE = f"{VOL_PATH}/reference"   # approved business rules for the AI layer
DATA_START, DATA_END = "2026-01-01", "2026-12-01"   # synthetic data covers Jan-Dec 2026
SEED = 42

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {FQ} COMMENT 'Education loan default risk prototype (synthetic data only)'")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {FQ}.{VOLUME} COMMENT 'Landing zone for synthetic source files'")
print("Landing zone:", LANDING)

# COMMAND ----------

# DBTITLE 1,CRM borrowers with hidden risk driver
import numpy as np, pandas as pd, json, os

rng = np.random.default_rng(SEED)
N = 6000                                             # borrowers
months = pd.date_range(DATA_START, DATA_END, freq="MS"); T = len(months)
PROGRAMS = np.array(["Undergraduate", "Graduate", "Vocational", "Online"])
REGIONS = np.array(["North", "South", "East", "West", "Central"])

is_new = rng.random(N) < 0.12                        # 2026 cohort entering repayment Apr-Sep 2026
program = np.where(is_new, rng.choice(PROGRAMS, N, p=[.25, .15, .15, .45]),
                           rng.choice(PROGRAMS, N, p=[.45, .25, .15, .15]))
tier = rng.choice([1, 2, 3], N, p=[.25, .5, .25])
region = rng.choice(REGIONS, N, p=[.22, .24, .18, .21, .15])
age = np.clip(rng.normal(np.where(is_new, 24, 29), 5, N), 18, 60).round().astype(int)
has_cosigner = rng.random(N) < 0.4
first_gen = rng.random(N) < 0.3
credit_true = np.clip(rng.normal(680, 60, N) - 15 * (program == "Online"), 450, 850).round()
income_true = np.exp(rng.normal(np.log(52000) + 0.15 * (tier == 1) - 0.15 * (tier == 3) - 0.2 * is_new, 0.45, N)).round(-2)

# Hidden (never exported) borrower risk driver
prog_eff = pd.Series(program).map({"Undergraduate": 0, "Graduate": -0.3, "Vocational": 0.3, "Online": 0.5}).values
tier_eff = pd.Series(tier).map({1: -0.3, 2: 0.0, 3: 0.3}).values
risk_z = (-0.012 * (credit_true - 680) - 0.5 * np.log(income_true / 52000) - 0.6 * has_cosigner
          + prog_eff + tier_eff + 0.2 * first_gen + rng.normal(0, 0.3, N))

# Dates: old borrowers originated 2018-2025; new cohort repays from Apr-Sep 2026
new_start_idx = rng.integers(3, 9, N)                                   # month index of first repayment
new_orig = months[new_start_idx] - pd.DateOffset(months=1)
old_crm = pd.Timestamp("2018-06-01") + pd.to_timedelta(rng.integers(0, 2000, N), unit="D")
old_orig = np.minimum((old_crm + pd.to_timedelta(rng.integers(0, 600, N), unit="D")).values, np.datetime64("2025-06-30"))
orig_b = pd.DatetimeIndex(np.where(is_new, new_orig, old_orig))
crm_created = pd.DatetimeIndex(np.where(is_new, new_orig - pd.to_timedelta(rng.integers(5, 60, N), unit="D"), old_crm))

# Reported (noisy) CRM fields
credit_rep = np.where(rng.random(N) < np.where(is_new, 0.25, 0.08), np.nan, credit_true)   # thin files
income_rep = np.where(rng.random(N) < 0.10, np.nan, income_true)
region_rep = region.astype(object).copy()
r = rng.random(N); region_rep[r < 0.03] = [x.lower() for x in region_rep[r < 0.03]]
region_rep[(r >= 0.03) & (r < 0.05)] = [x + " " for x in region_rep[(r >= 0.03) & (r < 0.05)]]

borrower_ids = np.array([f"B{i:06d}" for i in range(1, N + 1)])
borrowers = pd.DataFrame({
    "borrower_id": borrower_ids, "crm_created_date": crm_created.strftime("%Y-%m-%d"), "age": age,
    "region": region_rep, "program_type": program, "institution_tier": tier,
    "household_income": income_rep, "credit_score": credit_rep,
    "has_cosigner": np.where(has_cosigner, "Y", "N"), "first_generation_student": np.where(first_gen, "Y", "N"),
    "record_updated_at": "2026-12-31T23:00:00"})
dups = borrowers.sample(frac=0.005, random_state=SEED).assign(record_updated_at="2026-12-31T23:30:00")
borrowers = pd.concat([borrowers, dups]).sample(frac=1, random_state=SEED).reset_index(drop=True)
print(borrowers.shape); display(borrowers.head())

# COMMAND ----------

# DBTITLE 1,Monthly borrower states: employment, academic, autopay
macro = np.array([1.0] * 9 + [1.8] * 3)                 # Q4-2026 macro shock -> changing population
employed = np.zeros((N, T), bool); job_loss = np.zeros((N, T), bool)
autopay = np.zeros((N, T), bool); ap_cancel = np.zeros((N, T), bool); ap_enrol = np.zeros((N, T), bool)
academic = np.empty((N, T), object)
part_time = rng.random(N) < np.where(is_new, 0.5, 0.2)
gpa_base = np.clip(rng.normal(3.0, 0.5, N) - 0.2 * risk_z, 1.5, 4.0)

prev_e = rng.random(N) < np.where(is_new, 0.75, 0.93)
prev_a = rng.random(N) < np.clip(0.55 - 0.1 * risk_z, 0.2, 0.9)
prev_ac = np.where(is_new, "ENROLLED", np.where(rng.random(N) < 0.9, "GRADUATED", "WITHDRAWN")).astype(object)
for t in range(T):
    lose = prev_e & (rng.random(N) < 0.010 * np.exp(0.4 * risk_z) * macro[t])
    regain = (~prev_e) & (rng.random(N) < 0.18)
    e = (prev_e & ~lose) | regain
    canc = prev_a & ((lose & (rng.random(N) < 0.35)) | (rng.random(N) < 0.005))
    enr = (~prev_a) & (rng.random(N) < 0.02)
    a = (prev_a & ~canc) | enr
    wd = (prev_ac == "ENROLLED") & (rng.random(N) < 0.015 * np.exp(0.5 * risk_z))
    ac = np.where(wd, "WITHDRAWN", prev_ac)
    employed[:, t], job_loss[:, t], autopay[:, t], ap_cancel[:, t], ap_enrol[:, t], academic[:, t] = e, lose, a, canc, enr, ac
    prev_e, prev_a, prev_ac = e, a, ac
print("Unemployment rate by month:", np.round(1 - employed.mean(0), 3))

# COMMAND ----------

# DBTITLE 1,ERP loans and monthly payment simulation
n_loans = np.where(rng.random(N) < 0.15, 2, 1)
b = np.repeat(np.arange(N), n_loans); L = len(b)
second = np.concatenate([[False] if k == 1 else [False, True] for k in n_loans])
orig = pd.DatetimeIndex(orig_b[b])
later = pd.to_timedelta(rng.integers(180, 700, L), unit="D")
orig = pd.DatetimeIndex(np.where(second & ~is_new[b], np.minimum((orig + later).values, np.datetime64("2025-06-30")), orig))
start_idx = np.where(is_new[b], new_start_idx[b], -1)          # -1 = already in repayment before Jan-2026
repay_start = pd.DatetimeIndex(np.where(is_new[b], months[np.clip(start_idx, 0, T - 1)], orig + pd.DateOffset(months=6)))

base_amt = pd.Series(program[b]).map({"Undergraduate": 25000, "Graduate": 55000, "Vocational": 12000, "Online": 15000}).values
principal = (base_amt * np.exp(rng.normal(0, 0.35, L))).round(-2)
rate = np.clip(0.045 + 0.0002 * (700 - credit_true[b]) + rng.normal(0, 0.005, L), 0.035, 0.13).round(4)
term = rng.choice([60, 120, 180], L, p=[.3, .5, .2])
mr = rate / 12
monthly_payment = (principal * mr / (1 - (1 + mr) ** (-term))).round(2)
loan_ids = np.array([f"L{i:06d}" for i in range(1, L + 1)])
loans = pd.DataFrame({
    "loan_id": loan_ids, "borrower_id": borrower_ids[b], "origination_date": orig.strftime("%Y-%m-%d"),
    "repayment_start_date": repay_start.strftime("%Y-%m-%d"), "principal": principal, "interest_rate": rate,
    "term_months": term, "monthly_payment": monthly_payment,
    "loan_type": np.where(is_new[b], "In-School", rng.choice(["Standard", "Refinance"], L, p=[.8, .2]))})

# Monthly delinquency simulation: consecutive missed payments x 30 = days past due
c = np.where(start_idx < 0, (rng.random(L) < 0.02).astype(int), 0)    # some loans already 30 DPD at Dec-2025
missed = np.zeros((L, T), bool); dpd = np.full((L, T), -1); c_prev_m = np.zeros((L, T), int)
for t in range(T):
    active = start_idx <= t
    un, ap, wd = ~employed[b, t], autopay[b, t], academic[b, t] == "WITHDRAWN"
    l_first = (-4.6 + 0.9 * risk_z[b] + 1.7 * un + 0.7 * (~ap) + 0.9 * wd + 0.25 * (t >= 9)
               + 0.3 * job_loss[b, t] + rng.normal(0, 0.3, L))
    l_next = -0.4 + 0.5 * risk_z[b] + 0.9 * un + 0.3 * (~ap)
    p = 1 / (1 + np.exp(-np.where(c >= 1, l_next, l_first)))
    m = active & (rng.random(L) < p)
    c_prev_m[:, t] = c
    c = np.where(active, np.where(m, c + 1, 0), c)
    missed[:, t] = m; dpd[:, t] = np.where(active, c * 30, -1)

# Payment records (servicing extract)
rows = []
for t in range(T):
    idx = np.where(start_idx <= t)[0]; n = len(idx)
    due = (monthly_payment[idx] + 25.0 * (c_prev_m[idx, t] > 0)).round(2)
    ms = missed[idx, t]; ap = autopay[b[idx], t]
    partial = ms & (rng.random(n) < 0.3)
    paid = np.where(ms, np.where(partial, due * rng.uniform(0.1, 0.4, n), 0.0),
                    np.where(rng.random(n) < 0.15, due * rng.uniform(1.0, 1.3, n), due)).round(2)
    due_date = months[t] + pd.Timedelta(days=14)
    offs = np.where(ms, rng.integers(5, 20, n), np.where(ap, 0, rng.integers(-10, 11, n)))
    pay_date = pd.Series(due_date + pd.to_timedelta(offs, unit="D")).dt.strftime("%Y-%m-%d").values.astype(object)
    pay_date[paid == 0] = None
    channel = np.where(ap & ~ms, "AUTOPAY", rng.choice(["WEB", "PHONE", "MAIL"], n, p=[.7, .2, .1]))
    rows.append(pd.DataFrame({
        "payment_id": [f"P{t+1:02d}{i:06d}" for i in idx], "loan_id": loan_ids[idx],
        "statement_date": months[t].strftime("%Y-%m-%d"), "due_date": due_date.strftime("%Y-%m-%d"),
        "amount_due": due, "amount_paid": paid, "payment_date": pay_date, "payment_channel": channel,
        "days_past_due": dpd[idx, t]}))
payments = pd.concat(rows, ignore_index=True)
# Noise: 1% duplicate rows, 0.3% negative reversal amounts
payments = pd.concat([payments, payments.sample(frac=0.01, random_state=SEED)], ignore_index=True)
neg = payments.sample(frac=0.003, random_state=SEED + 1).index
payments.loc[neg, "amount_paid"] = -payments.loc[neg, "amount_paid"].abs() - 1

prev_dpd = np.concatenate([np.zeros((L, 1), int), dpd[:, :-1]], 1)
eligible = (dpd >= 0) & (prev_dpd < 60)
first_default = eligible & (dpd >= 60)
print(f"Loans: {L} | payment rows: {len(payments)} | monthly first-time default rate:",
      np.round(first_default.sum(0) / eligible.sum(0), 4))

# COMMAND ----------

# DBTITLE 1,Partner feed and digital event stream
# Borrower-level delinquency signals (any loan) used to drive engagement behaviour
b_missed = np.zeros((N, T), bool); np.logical_or.at(b_missed, b, missed)
b_delinq = np.zeros((N, T), bool); np.logical_or.at(b_delinq, b, dpd > 0)

# Partner feed (academic + employment verification), with missing reports
bb, tt = np.meshgrid(np.arange(N), np.arange(T), indexing="ij"); bb, tt = bb.ravel(), tt.ravel()
emp_status = np.where(employed[bb, tt], np.where(part_time[bb], "EMPLOYED_PT", "EMPLOYED_FT"), "UNEMPLOYED").astype(object)
emp_status[rng.random(len(bb)) < 0.02] = "UNKNOWN"
acad = academic[bb, tt]
enrolled = acad == "ENROLLED"
partner = pd.DataFrame({
    "partner_record_id": [f"R{i:08d}" for i in range(len(bb))], "borrower_id": borrower_ids[bb],
    "report_month": months[tt].strftime("%Y-%m"), "academic_status": acad, "employment_status": emp_status,
    "gpa": np.where(enrolled, np.clip(gpa_base[bb] + rng.normal(0, 0.15, len(bb)), 0, 4).round(2), np.nan),
    "credits_enrolled": np.where(enrolled, rng.integers(6, 16, len(bb)), np.nan)})
never = rng.random(N) < 0.03
keep = (rng.random(len(partner)) > 0.06) & ~never[bb]
partner = partner[keep].reset_index(drop=True)

# Digital / contact-centre events
def expand(counts, etype, channel_choices, p):
    bi, ti = np.nonzero(counts); reps = counts[bi, ti]
    bi, ti = np.repeat(bi, reps), np.repeat(ti, reps)
    secs = rng.integers(0, 27 * 86400, len(bi))
    ts = months[ti] + pd.to_timedelta(secs, unit="s")
    return pd.DataFrame({"borrower_id": borrower_ids[bi], "event_ts": ts.strftime("%Y-%m-%dT%H:%M:%S"),
                         "event_type": etype, "channel": rng.choice(channel_choices, len(bi), p=p)})

lag_delinq = np.concatenate([np.zeros((N, 1), bool), b_delinq[:, :-1]], 1)
logins = rng.poisson(np.where(employed, 2.5, 1.3) * np.where(lag_delinq, 0.6, 1.0))
hardship = rng.poisson(0.03 + 0.7 * job_loss + 0.25 * (~employed) + 0.3 * b_delinq)
calls = rng.poisson(0.1 + 0.9 * b_missed)
addr = (rng.random((N, T)) < 0.008 + 0.04 * job_loss).astype(int)
events = pd.concat([
    expand(logins, "portal_login", ["web", "mobile"], [.4, .6]),
    expand(hardship, "hardship_inquiry", ["web", "phone"], [.5, .5]),
    expand(calls, "contact_center_call", ["phone"], [1.0]),
    expand(ap_cancel.astype(int), "autopay_cancelled", ["web", "mobile"], [.5, .5]),
    expand(ap_enrol.astype(int), "autopay_enrolled", ["web", "mobile"], [.5, .5]),
    expand(addr, "address_change", ["web", "phone"], [.7, .3])], ignore_index=True)
events = events.sort_values("event_ts").reset_index(drop=True)
events.insert(0, "event_id", [f"E{i:09d}" for i in range(len(events))])
events = pd.concat([events, events.sample(frac=0.005, random_state=SEED)], ignore_index=True)   # duplicate deliveries
print("partner rows:", len(partner), "| events:", len(events)); display(events["event_type"].value_counts())

# COMMAND ----------

# DBTITLE 1,Land source files in the UC volume
dbutils.fs.rm(LANDING, True)   # reproducible: regenerate landing zone from scratch
for d in ["crm", "erp", "payments", "partner", "events"]:
    os.makedirs(f"{LANDING}/{d}", exist_ok=True)
os.makedirs(REFERENCE, exist_ok=True)

borrowers.to_csv(f"{LANDING}/crm/borrowers.csv", index=False)
loans.to_csv(f"{LANDING}/erp/loans.csv", index=False)
for t, m in enumerate(months):
    tag = m.strftime("%Y_%m")
    payments[payments["statement_date"] == m.strftime("%Y-%m-%d")].to_csv(f"{LANDING}/payments/payments_{tag}.csv", index=False)
    partner[partner["report_month"] == m.strftime("%Y-%m")].to_csv(f"{LANDING}/partner/partner_feed_{tag}.csv", index=False)
    events[events["event_ts"].str.startswith(m.strftime("%Y-%m"))].to_json(
        f"{LANDING}/events/events_{tag}.json", orient="records", lines=True)
print("Files written to", LANDING)

# COMMAND ----------

# DBTITLE 1,Approved business rules for the decision and AI layer
business_rules = [
    {"rule_id": "BR-01", "rule": "Risk bands: HIGH if predicted default probability >= the decision threshold; MEDIUM if >= 50% of the threshold; LOW otherwise."},
    {"rule_id": "BR-02", "rule": "HIGH band: route to a collections specialist for proactive outreach within 5 business days and offer a payment-plan review."},
    {"rule_id": "BR-03", "rule": "MEDIUM band: send an automated payment reminder and offer autopay re-enrolment."},
    {"rule_id": "BR-04", "rule": "LOW band: standard servicing only, no additional action."},
    {"rule_id": "BR-05", "rule": "Low-confidence predictions (missing credit score, missing partner report last month, fewer than 3 months of payment history, or score within +/-20% of the threshold) must be manually reviewed before any action."},
    {"rule_id": "BR-06", "rule": "If there was a recent hardship inquiry or job loss, offer income-driven repayment or hardship forbearance options before any escalation."},
    {"rule_id": "BR-07", "rule": "Model scores are decision support only. A human reviewer makes the final decision; never take adverse action solely on the model score."},
    {"rule_id": "BR-08", "rule": "Explanations must only use the supplied model evidence and these rules, and must not reference protected characteristics."},
]
with open(f"{REFERENCE}/business_rules.json", "w") as f:
    json.dump(business_rules, f, indent=2)
print(f"{len(business_rules)} rules written to {REFERENCE}/business_rules.json")

# COMMAND ----------

# DBTITLE 1,Validate landed files
summary = []
for d in ["crm", "erp", "payments", "partner", "events"]:
    files = dbutils.fs.ls(f"{LANDING}/{d}")
    summary.append((d, len(files), round(sum(f.size for f in files) / 1e6, 2)))
display(pd.DataFrame(summary, columns=["source", "files", "size_mb"]))
assert payments["statement_date"].min() == "2026-01-01" and payments["statement_date"].max() == "2026-12-01"
print("Missing credit score %:", round(borrowers["credit_score"].isna().mean() * 100, 1),
      "| missing income %:", round(borrowers["household_income"].isna().mean() * 100, 1),
      "| overall first-time default rate %:", round(first_default.sum() / eligible.sum() * 100, 2))