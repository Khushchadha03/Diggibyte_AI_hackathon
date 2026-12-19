"""Builds the Lakeview (AI/BI) dashboard definition for the EduLoan early-warning prototype.
Usage: python build_dashboard.py > edu_loan_risk_dashboard.lvdash.json
Then: databricks lakeview create --display-name "EduLoan Early Warning" --warehouse-id <id> --serialized-dashboard "$(cat file)" ...
"""
import json
FQ = "khush_chadha.edu_loan_risk"
datasets = [
 ("kpi", "Portfolio KPIs (Jan 2027)", f"SELECT count(*) AS loans_scored, sum(CASE WHEN risk_band='HIGH' THEN 1 ELSE 0 END) AS high_risk, sum(CASE WHEN recommended_action='MANUAL_REVIEW' THEN 1 ELSE 0 END) AS manual_review, round(100*avg(CASE WHEN low_confidence THEN 1.0 ELSE 0.0 END),1) AS pct_low_confidence FROM {FQ}.vw_loan_risk_bi"),
 ("trend", "Monthly delinquency trend 2026", f"SELECT month, round(100*sum(delinquent_loans)/sum(active_loans),2) AS delinquency_rate_pct, round(100*sum(new_defaults)/sum(at_risk_population),2) AS new_30dpd_rate_pct FROM {FQ}.gold_portfolio_monthly_kpis GROUP BY month ORDER BY month"),
 ("bands", "Risk band x action", f"SELECT risk_band, recommended_action, count(*) AS loans FROM {FQ}.vw_loan_risk_bi GROUP BY 1,2 ORDER BY 1,2"),
 ("region", "HIGH-risk share by region (monitoring only)", f"SELECT region, round(100*avg(CASE WHEN risk_band='HIGH' THEN 1.0 ELSE 0.0 END),2) AS high_risk_pct FROM {FQ}.vw_loan_risk_bi GROUP BY region ORDER BY high_risk_pct DESC"),
 ("top", "Top 20 loans by risk score", f"SELECT loan_id, round(risk_score,3) AS risk_score, risk_band, recommended_action, confidence_reasons, top_drivers, ai_summary FROM {FQ}.vw_loan_risk_bi ORDER BY risk_score DESC LIMIT 20"),
 ("models", "Model comparison (Oct-Dec hold-out)", f"SELECT model_name, round(test_pr_auc,4) AS pr_auc, round(test_roc_auc,4) AS roc_auc, round(test_recall_top10pct,3) AS top10_recall, round(test_lift_top10pct,2) AS top10_lift, round(test_brier,3) AS brier, is_champion FROM {FQ}.ml_model_comparison ORDER BY test_pr_auc DESC"),
 ("rates", "Observed default rate by band (Oct-Dec hold-out)", f"SELECT risk_band, holdout_loans, holdout_defaults, round(100*observed_default_rate,2) AS observed_default_rate_pct FROM {FQ}.ml_band_observed_rates ORDER BY observed_default_rate DESC"),
]
ds = [{"name": n, "displayName": d, "queryLines": [q]} for n, d, q in datasets]
def fld(n): return {"name": n, "expression": f"`{n}`"}
def widget(name, dataset, fields, spec):
    return {"name": name, "queries": [{"name": "main_query", "query": {"datasetName": dataset, "fields": [fld(f) for f in fields], "disaggregated": True}}], "spec": spec}
def frame(t, d=None):
    f = {"showTitle": True, "title": t}
    if d: f.update({"showDescription": True, "description": d})
    return f
def counter(name, ds_, field, title): return widget(name, ds_, [field], {"version": 2, "widgetType": "counter", "encodings": {"value": {"fieldName": field, "displayName": title}}, "frame": frame(title)})
def table(name, ds_, cols, title, d=None): return widget(name, ds_, cols, {"version": 2, "widgetType": "table", "encodings": {"columns": [{"fieldName": c, "displayName": c} for c in cols]}, "frame": frame(title, d)})
def bar(name, ds_, x, y, title, color=None, d=None):
    enc = {"x": {"fieldName": x, "scale": {"type": "categorical"}, "displayName": x}, "y": {"fieldName": y, "scale": {"type": "quantitative"}, "displayName": y}}
    fields = [x, y]
    if color: enc["color"] = {"fieldName": color, "scale": {"type": "categorical"}, "displayName": color}; fields.append(color)
    return widget(name, ds_, fields, {"version": 3, "widgetType": "bar", "encodings": enc, "frame": frame(title, d)})
def line(name, ds_, x, ys, title, d=None):
    fields = [x] + ys
    enc = {"x": {"fieldName": x, "scale": {"type": "temporal"}, "displayName": "month"},
           "y": {"scale": {"type": "quantitative"}, "fields": [{"fieldName": y, "displayName": y} for y in ys]}}
    return widget(name, ds_, fields, {"version": 3, "widgetType": "line", "encodings": enc, "frame": frame(title, d)})
def text(name, lines): return {"name": name, "multilineTextboxSpec": {"lines": lines}}
def pos(x, y, w, h): return {"x": x, "y": y, "width": w, "height": h}
layout = [
 {"widget": text("title", ["# EduLoan Early Warning: education-loan default risk", "Synthetic data only. Scores are class-weighted *ranking* scores, not probabilities; a human makes every decision (BR-07)."]), "position": pos(0, 0, 6, 2)},
 {"widget": counter("k1", "kpi", "loans_scored", "Loans scored (Jan 2027)"), "position": pos(0, 2, 1, 3)},
 {"widget": counter("k2", "kpi", "high_risk", "HIGH-risk loans"), "position": pos(1, 2, 2, 3)},
 {"widget": counter("k3", "kpi", "manual_review", "Manual-review cases (BR-05)"), "position": pos(3, 2, 2, 3)},
 {"widget": counter("k4", "kpi", "pct_low_confidence", "% low confidence"), "position": pos(5, 2, 1, 3)},
 {"widget": line("trend", "trend", "month", ["delinquency_rate_pct", "new_30dpd_rate_pct"], "Delinquency and new 30+ DPD rate, 2026", "Oct-Dec shows the simulated macro shock (population drift)."), "position": pos(0, 5, 3, 6)},
 {"widget": bar("bands", "bands", "risk_band", "loans", "Loans by risk band and recommended action", color="recommended_action"), "position": pos(3, 5, 3, 6)},
 {"widget": bar("rates", "rates", "risk_band", "observed_default_rate_pct", "Observed default rate by band (Oct-Dec hold-out)", d="What really happened to loans in each band; not a calibrated probability."), "position": pos(0, 11, 2, 6)},
 {"widget": bar("region", "region", "region", "high_risk_pct", "HIGH-risk share by region", d="Portfolio monitoring only. Region is not a model input."), "position": pos(2, 11, 2, 6)},
 {"widget": table("models", "models", ["model_name", "pr_auc", "roc_auc", "top10_recall", "top10_lift", "brier", "is_champion"], "Model comparison (hold-out Oct-Dec 2026)"), "position": pos(4, 11, 2, 6)},
 {"widget": table("top", "top", ["loan_id", "risk_score", "risk_band", "recommended_action", "confidence_reasons", "top_drivers", "ai_summary"], "Top 20 loans: drivers, confidence and AI summary"), "position": pos(0, 17, 6, 8)},
]
print(json.dumps({"datasets": ds, "pages": [{"name": "overview", "displayName": "Portfolio overview", "pageType": "PAGE_TYPE_CANVAS", "layout": layout}]}, indent=1))
