"""EduLoan Early Warning - FastAPI backend serving a React single-page UI.

Reads Unity Catalog tables in khush_chadha.edu_loan_risk through a SQL warehouse
(the `sql-warehouse` app resource) and exposes small JSON endpoints.
"""
import json
import os
import time
from datetime import timedelta
from typing import Optional

import uvicorn
from databricks import sql
from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

FQ = "khush_chadha.edu_loan_risk"
CACHE_TTL = 600
HERE = os.path.dirname(os.path.abspath(__file__))

cfg = Config()
w = WorkspaceClient()
GENIE_SPACE_ID = os.getenv("GENIE_SPACE_ID")
app = FastAPI(title="EduLoan Early Warning")
_cache = {}


class Ask(BaseModel):
    question: str
    conversation_id: Optional[str] = None


def query(statement: str):
    """Run a read-only query and return a list of dicts (cached for CACHE_TTL seconds)."""
    hit = _cache.get(statement)
    if hit and time.time() - hit[0] < CACHE_TTL:
        return hit[1]
    with sql.connect(
        server_hostname=cfg.host.replace("https://", "").rstrip("/"),
        http_path=f"/sql/1.0/warehouses/{os.environ['DATABRICKS_WAREHOUSE_ID']}",
        credentials_provider=lambda: cfg.authenticate,
    ) as conn, conn.cursor() as cur:
        cur.execute(statement)
        df = cur.fetchall_arrow().to_pandas()
    rows = json.loads(df.to_json(orient="records", date_format="iso"))
    _cache[statement] = (time.time(), rows)
    return rows


@app.get("/api/portfolio")
def portfolio():
    return query(f"""
        SELECT date_format(month, 'yyyy-MM') AS month,
               SUM(active_loans) AS active_loans, SUM(delinquent_loans) AS delinquent_loans,
               SUM(new_defaults) AS new_defaults, SUM(at_risk_population) AS at_risk_population,
               SUM(hardship_inquiries) AS hardship_inquiries
        FROM {FQ}.gold_portfolio_monthly_kpis GROUP BY month ORDER BY month""")


@app.get("/api/loans")
def loans():
    return query(f"""
        SELECT p.loan_id, p.region, p.program_type, ROUND(p.risk_score, 4) AS risk_score,
               p.decision_threshold, p.model_version, p.credit_score_missing, p.partner_missing_lag1,
               p.months_of_history, p.hardship_inq_3m, p.job_loss_3m, p.autopay_lag1, p.logins_lag1,
               to_json(p.top_drivers) AS drivers_json, a.ai_summary, a.passed_checks AS ai_passed_checks
        FROM {FQ}.gold_next_month_predictions p
        LEFT JOIN {FQ}.gold_case_ai_summaries a ON p.loan_id = a.loan_id
        ORDER BY p.risk_score DESC""")


@app.get("/api/models")
def models():
    return query(f"""
        SELECT model_name, model_type, test_pr_auc, test_roc_auc, test_recall_top10pct, test_lift_top10pct,
               test_precision, test_recall, test_brier, val_pr_auc, base_rate, is_champion
        FROM {FQ}.ml_model_comparison ORDER BY test_pr_auc DESC""")


@app.get("/api/me")
def me(request: Request):
    """Identity of the signed-in user, forwarded by Databricks Apps SSO."""
    h = request.headers
    return {"email": h.get("x-forwarded-email"),
            "name": h.get("x-forwarded-preferred-username") or h.get("x-forwarded-user")}


@app.post("/api/genie/ask")
def genie_ask(body: Ask):
    """Ask the EduLoan Genie space a question (new or follow-up in an existing conversation)."""
    if not GENIE_SPACE_ID:
        raise HTTPException(status_code=500, detail="GENIE_SPACE_ID is not configured")
    question = body.question.strip()[:1000]
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question")
    wait = timedelta(minutes=3)
    try:
        if body.conversation_id:
            msg = w.genie.create_message_and_wait(GENIE_SPACE_ID, body.conversation_id, question, timeout=wait)
        else:
            msg = w.genie.start_conversation_and_wait(GENIE_SPACE_ID, question, timeout=wait)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Genie error: {str(exc)[:300]}")
    message_id = getattr(msg, "message_id", None) or msg.id
    out = {"conversation_id": msg.conversation_id, "text": [], "sql": None, "description": None,
           "columns": [], "rows": []}
    for att in msg.attachments or []:
        if att.text and att.text.content:
            out["text"].append(att.text.content)
        if att.query and att.query.query and out["sql"] is None:
            out["sql"], out["description"] = att.query.query, att.query.description
            try:
                res = w.genie.get_message_attachment_query_result(
                    GENIE_SPACE_ID, msg.conversation_id, message_id, att.attachment_id).statement_response
                out["columns"] = [c.name for c in res.manifest.schema.columns]
                out["rows"] = (res.result.data_array or [])[:100] if res.result else []
            except Exception as exc:
                out["text"].append(f"(Could not fetch the query result: {str(exc)[:150]})")
    if msg.error:
        out["text"].append(f"Genie could not answer: {getattr(msg.error, 'error', msg.error)}")
    return out


@app.get("/api/health")
def health():
    try:
        query("SELECT 1 AS ok")
        return {"status": "ok"}
    except Exception as exc:  # surface connection problems in the UI
        raise HTTPException(status_code=500, detail=str(exc)[:300])


app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("DATABRICKS_APP_PORT", "8000")))
