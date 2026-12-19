import React, { useEffect, useMemo, useState } from "https://esm.sh/react@18.3.1";
import { createRoot } from "https://esm.sh/react-dom@18.3.1/client";
import htm from "https://esm.sh/htm@3.1.1";
import {
  ResponsiveContainer, AreaChart, Area, BarChart, Bar, PieChart, Pie, Cell, XAxis, YAxis,
  Tooltip, CartesianGrid, Legend,
} from "https://esm.sh/recharts@2.12.7?deps=react@18.3.1,react-dom@18.3.1";

const html = htm.bind(React.createElement);
const COLORS = { HIGH: "#E5484D", MEDIUM: "#F5B700", LOW: "#10B981" };
const BANDS = ["HIGH", "MEDIUM", "LOW"];
const LOGO = "https://diggibyte.com/wp-content/uploads/2025/01/diggibyte-logo.svg";
const SAMPLES = [
  "How many loans are in each risk band for January 2027?",
  "Which region has the highest share of HIGH risk loans?",
  "Show the monthly delinquency rate trend for 2026",
  "Which model is the champion and what is its test PR-AUC?",
  "List the top 10 riskiest loans with their recommended action",
];
const RULES = {
  "BR-02": "Collections specialist outreach within 5 business days + payment-plan review",
  "BR-03": "Automated payment reminder + autopay re-enrolment offer",
  "BR-04": "Standard servicing, no additional action",
  "BR-05": "Low-confidence prediction: manual review before any action",
  "BR-06": "Recent hardship or job loss: offer income-driven repayment / forbearance first",
  "BR-07": "Decision support only: a human makes the final decision",
};
const LABELS = {
  credit_score: "Credit score", logins_lag1: "Portal logins last month", autopay_lag1: "Autopay enrolled",
  has_cosigner: "Has co-signer", login_change: "Change in logins", academic_status_lag1: "Academic status",
  program_type: "Program type", logins_avg_3m: "Avg logins (3m)", institution_tier: "Institution tier",
  monthly_payment: "Monthly payment", interest_rate: "Interest rate", first_generation_student: "First-generation student",
  payment_to_income: "Payment-to-income", unemployed_lag1: "Unemployed last month", hardship_inq_3m: "Hardship inquiries (3m)",
  missed_cnt_3m: "Missed payments (3m)", employment_status_lag1: "Employment status", job_loss_3m: "Job loss (3m)",
  household_income: "Household income", loan_type: "Loan type", max_dpd_3m: "Max days past due (3m)",
  avg_days_late_3m: "Avg days late (3m)", autopay_cancel_3m: "Autopay cancellations (3m)", contact_calls_lag1: "Contact calls last month",
  address_change_3m: "Address changes (3m)", credit_score_missing: "Credit score missing", partner_missing_lag1: "Partner report missing",
  months_of_history: "Months of history", principal: "Principal", term_months: "Term (months)", income_missing: "Income missing",
  payment_ratio_lag1: "Payment ratio last month", avg_payment_ratio_3m: "Avg payment ratio (3m)", num_loans_borrower: "Loans per borrower",
  months_in_repayment: "Months in repayment",
};
const label = (f) => LABELS[f] || f;
const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;
const fmt = (n) => Number(n).toLocaleString();

// Business rules BR-01..BR-06 applied live for any threshold
function applyRules(loans, t) {
  return loans.map((l) => {
    const band = l.risk_score >= t ? "HIGH" : l.risk_score >= 0.5 * t ? "MEDIUM" : "LOW";
    const reasons = [];
    if (l.credit_score_missing === 1) reasons.push("Missing credit score");
    if (l.partner_missing_lag1 === 1) reasons.push("Missing partner report last month");
    if (l.months_of_history != null && l.months_of_history < 3) reasons.push("Fewer than 3 months of history");
    if (Math.abs(l.risk_score - t) <= 0.05 * t) reasons.push("Score within ±5% of threshold");
    const low = reasons.length > 0;
    const hardship = (l.hardship_inq_3m || 0) > 0 || (l.job_loss_3m || 0) > 0;
    let action, rules;
    if (low) [action, rules] = ["Manual review", ["BR-05", "BR-07"]];
    else if (band === "HIGH") [action, rules] = hardship ? ["Hardship options, then outreach", ["BR-06", "BR-02", "BR-07"]] : ["Collections outreach", ["BR-02", "BR-07"]];
    else if (band === "MEDIUM") [action, rules] = hardship ? ["Hardship options + reminder", ["BR-06", "BR-03"]] : ["Payment reminder / autopay", ["BR-03"]];
    else [action, rules] = ["Standard servicing", ["BR-04"]];
    return { ...l, band, reasons, low, action, rules };
  });
}

function useApi(path) {
  const [state, setState] = useState({ data: null, error: null });
  useEffect(() => {
    fetch(path).then(async (r) => (r.ok ? r.json() : Promise.reject(await r.text())))
      .then((data) => setState({ data, error: null }))
      .catch((error) => setState({ data: null, error: String(error).slice(0, 300) }));
  }, [path]);
  return state;
}

const Kpi = ({ l, v, s, c }) => html`<div className="card kpi" style=${{ borderTop: `4px solid ${c}` }}>
  <div className="l">${l}</div><div className="v">${v}</div><div className="s">${s}</div></div>`;

const Pill = ({ band }) => html`<span className="pill" style=${{ background: COLORS[band] }}>${band}</span>`;

function Gauge({ value, t }) {
  const W = 260, R = 100, cx = 130, cy = 120;
  const pt = (v, r = R) => { const a = Math.PI * (1 - v); return [cx + r * Math.cos(a), cy - r * Math.sin(a)]; };
  const arc = (a, b, color) => { const [x1, y1] = pt(a), [x2, y2] = pt(b);
    return html`<path d=${`M ${x1} ${y1} A ${R} ${R} 0 0 1 ${x2} ${y2}`} stroke=${color} strokeWidth="18" fill="none" strokeLinecap="butt" />`; };
  const [nx, ny] = pt(value, R - 26);
  return html`<svg viewBox=${`0 0 ${W} 150`} width="100%" style=${{ maxWidth: 320 }}>
    ${arc(0, 0.5 * t, COLORS.LOW)}${arc(0.5 * t, t, COLORS.MEDIUM)}${arc(t, 1, COLORS.HIGH)}
    <line x1=${cx} y1=${cy} x2=${nx} y2=${ny} stroke="#0F172A" strokeWidth="4" strokeLinecap="round" />
    <circle cx=${cx} cy=${cy} r="8" fill="#0F172A" />
    <text x=${cx} y="146" textAnchor="middle" fontSize="22" fontWeight="800" fill="#0F172A">${value.toFixed(3)}</text>
  </svg>`;
}

function Controls({ t, setT, base, region, setRegion, program, setProgram, regions, programs }) {
  return html`<div className="card controls">
    <div><label>Decision threshold: <b style=${{ color: "#FF8A00" }}>${t.toFixed(3)}</b> (validated ${base.toFixed(3)})</label>
      <input type="range" min="0.10" max="0.95" step="any" value=${t} onInput=${(e) => setT(+e.target.value)} /></div>
    <div><label>Region</label><select value=${region} onChange=${(e) => setRegion(e.target.value)}>
      <option value="All">All regions</option>${regions.map((r) => html`<option key=${r}>${r}</option>`)}</select></div>
    <div><label>Program</label><select value=${program} onChange=${(e) => setProgram(e.target.value)}>
      <option value="All">All programs</option>${programs.map((p) => html`<option key=${p}>${p}</option>`)}</select></div>
    <button className="tab" onClick=${() => setT(base)}>Reset threshold</button>
    <span className="muted">Bands and actions update live using approved rules BR-01 to BR-06.</span>
  </div>`;
}

function Overview({ scored, portfolio }) {
  const n = scored.length, c = (b) => scored.filter((l) => l.band === b).length, review = scored.filter((l) => l.low).length;
  const trend = (portfolio || []).map((m) => ({ month: m.month, "Delinquency rate": +(100 * m.delinquent_loans / m.active_loans).toFixed(2),
    "New 30+ DPD rate": +(100 * m.new_defaults / Math.max(m.at_risk_population, 1)).toFixed(2) }));
  const byRegion = Object.values(scored.reduce((acc, l) => { const r = acc[l.region] ||= { region: l.region, HIGH: 0, MEDIUM: 0, LOW: 0 }; r[l.band]++; return acc; }, {}))
    .sort((a, b) => a.region.localeCompare(b.region));
  return html`<div className="grid" style=${{ gap: 16 }}>
    <div className="grid g4">
      <${Kpi} l="Loans scored" v=${fmt(n)} s="Current at Dec-2026, forecast Jan-2027" c="#FF8A00" />
      <${Kpi} l="High risk" v=${fmt(c("HIGH"))} s=${pct(c("HIGH") / Math.max(n, 1)) + " of portfolio"} c=${COLORS.HIGH} />
      <${Kpi} l="Medium risk" v=${fmt(c("MEDIUM"))} s=${pct(c("MEDIUM") / Math.max(n, 1)) + " of portfolio"} c=${COLORS.MEDIUM} />
      <${Kpi} l="Manual review" v=${fmt(review)} s="Low-confidence cases (BR-05)" c="#0A378E" />
    </div>
    <div className="grid g2">
      <div className="card"><h3>Portfolio trend 2026 (%)</h3>
        <${ResponsiveContainer} width="100%" height=${280}><${AreaChart} data=${trend}>
          <defs><linearGradient id="g1" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#FF8A00" stopOpacity="0.35"/><stop offset="100%" stopColor="#FF8A00" stopOpacity="0"/></linearGradient>
            <linearGradient id="g2" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#E5484D" stopOpacity="0.3"/><stop offset="100%" stopColor="#E5484D" stopOpacity="0"/></linearGradient></defs>
          <${CartesianGrid} strokeDasharray="3 3" stroke="#EEF2F7" /><${XAxis} dataKey="month" fontSize=${11} /><${YAxis} fontSize=${11} unit="%" />
          <${Tooltip} /><${Legend} />
          <${Area} type="monotone" dataKey="Delinquency rate" stroke="#FF8A00" strokeWidth=${2.5} fill="url(#g1)" />
          <${Area} type="monotone" dataKey="New 30+ DPD rate" stroke="#E5484D" strokeWidth=${2.5} fill="url(#g2)" />
        </${AreaChart}></${ResponsiveContainer}></div>
      <div className="card"><h3>January 2027 risk bands by region</h3>
        <${ResponsiveContainer} width="100%" height=${280}><${BarChart} data=${byRegion}>
          <${CartesianGrid} strokeDasharray="3 3" stroke="#EEF2F7" /><${XAxis} dataKey="region" fontSize=${11} /><${YAxis} fontSize=${11} />
          <${Tooltip} /><${Legend} />
          ${["LOW", "MEDIUM", "HIGH"].map((b) => html`<${Bar} key=${b} dataKey=${b} stackId="a" fill=${COLORS[b]} radius=${b === "HIGH" ? [6, 6, 0, 0] : 0} />`)}
        </${BarChart}></${ResponsiveContainer}></div>
    </div></div>`;
}

function Explorer({ scored, onOpen }) {
  const [q, setQ] = useState("");
  const donut = BANDS.map((b) => ({ name: b, value: scored.filter((l) => l.band === b).length }));
  const bins = Array.from({ length: 20 }, (_, i) => ({ bin: (i * 0.05).toFixed(2), lo: i * 0.05, count: 0, band: "LOW" }));
  scored.forEach((l) => { const i = Math.min(19, Math.floor(l.risk_score / 0.05)); bins[i].count++; if (l.band === "HIGH") bins[i].band = "HIGH"; else if (l.band === "MEDIUM" && bins[i].band !== "HIGH") bins[i].band = "MEDIUM"; });
  const actions = Object.entries(scored.reduce((a, l) => ((a[l.action] = (a[l.action] || 0) + 1), a), {})).sort((a, b) => b[1] - a[1]);
  const rows = scored.filter((l) => l.loan_id.toLowerCase().includes(q.toLowerCase())).slice(0, 25);
  return html`<div className="grid" style=${{ gap: 16 }}>
    <div className="grid g3">
      <div className="card"><h3>Score distribution (coloured by band)</h3>
        <${ResponsiveContainer} width="100%" height=${240}><${BarChart} data=${bins}>
          <${XAxis} dataKey="bin" fontSize=${10} /><${YAxis} fontSize=${10} /><${Tooltip} />
          <${Bar} dataKey="count" radius=${[4, 4, 0, 0]}>${bins.map((b, i) => html`<${Cell} key=${i} fill=${COLORS[b.band]} />`)}</${Bar}>
        </${BarChart}></${ResponsiveContainer}></div>
      <div className="card"><h3>Risk band mix</h3>
        <${ResponsiveContainer} width="100%" height=${240}><${PieChart}>
          <${Pie} data=${donut} dataKey="value" nameKey="name" innerRadius=${60} outerRadius=${95} paddingAngle=${3}>
            ${donut.map((d) => html`<${Cell} key=${d.name} fill=${COLORS[d.name]} />`)}</${Pie}><${Tooltip} /><${Legend} />
        </${PieChart}></${ResponsiveContainer}></div>
      <div className="card"><h3>Recommended actions</h3>
        ${actions.map(([a, n]) => html`<div key=${a} style=${{ margin: "10px 0" }}>
          <div style=${{ display: "flex", justifyContent: "space-between", fontSize: 13 }}><span>${a}</span><b>${fmt(n)}</b></div>
          <div className="bar" style=${{ width: "100%" }}><div style=${{ width: pct(n / Math.max(scored.length, 1)), background: "linear-gradient(90deg,#FF8A00,#0A378E)" }}></div></div></div>`)}
      </div>
    </div>
    <div className="card"><div style=${{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <h3>Highest-risk loans (click a row for the deep-dive)</h3>
        <input type="text" placeholder="Search loan id..." value=${q} onInput=${(e) => setQ(e.target.value)} /></div>
      <table><thead><tr><th>Loan</th><th>Region</th><th>Program</th><th>Risk score</th><th>Band</th><th>Action</th><th>Confidence</th><th>AI summary</th></tr></thead>
        <tbody>${rows.map((l) => html`<tr key=${l.loan_id} className="row" onClick=${() => onOpen(l.loan_id)}>
          <td><b>${l.loan_id}</b></td><td>${l.region}</td><td>${l.program_type}</td>
          <td><div style=${{ display: "flex", alignItems: "center", gap: 8 }}><div className="bar"><div style=${{ width: pct(l.risk_score), background: COLORS[l.band] }}></div></div>${l.risk_score.toFixed(3)}</div></td>
          <td><${Pill} band=${l.band} /></td><td>${l.action}</td><td>${l.low ? "Low" : "OK"}</td><td>${l.ai_summary ? "Available" : "-"}</td></tr>`)}</tbody></table>
    </div></div>`;
}

function DeepDive({ scored, loanId, setLoanId, t }) {
  const loan = scored.find((l) => l.loan_id === loanId) || scored[0];
  if (!loan) return html`<div className="card">No loans match the current filters.</div>`;
  const options = scored.slice(0, 300);
  const drivers = JSON.parse(loan.drivers_json || "[]").map((d) => ({ name: label(d.feature) + (d.value != null ? ` = ${d.value}` : ""), impact: d.impact }));
  return html`<div className="grid" style=${{ gap: 16 }}>
    <div className="card controls"><div><label>Loan (top 300 by risk in current filter)</label>
      <select value=${loan.loan_id} onChange=${(e) => setLoanId(e.target.value)}>
        ${(options.some((o) => o.loan_id === loan.loan_id) ? options : [loan, ...options]).map((o) => html`<option key=${o.loan_id} value=${o.loan_id}>${o.loan_id} · ${o.band} · ${o.risk_score.toFixed(3)}</option>`)}
      </select></div><span className="muted">${loan.region} · ${loan.program_type} · ${loan.months_of_history} months of history</span></div>
    <div className="grid g3">
      <div className="card" style=${{ textAlign: "center" }}><h3>Risk score vs threshold ${t.toFixed(3)}</h3>
        <${Gauge} value=${loan.risk_score} t=${t} /><div style=${{ marginTop: 6 }}><${Pill} band=${loan.band} /></div>
        <div className="note">Class-weighted ranking score, not a calibrated probability.</div></div>
      <div className="card"><h3>Top risk drivers (SHAP)</h3>
        ${drivers.length ? html`<${ResponsiveContainer} width="100%" height=${220}><${BarChart} data=${drivers} layout="vertical" margin=${{ left: 10 }}>
          <${XAxis} type="number" fontSize=${10} /><${YAxis} type="category" dataKey="name" width=${170} fontSize=${11} /><${Tooltip} />
          <${Bar} dataKey="impact" fill="#0A378E" radius=${[0, 6, 6, 0]} /></${BarChart}></${ResponsiveContainer}>` : html`<div className="muted">No positive drivers.</div>`}
        <div className="note">Contribution to log-odds vs. the training population.</div></div>
      <div className="card"><h3>Recommended action</h3>
        <div style=${{ fontSize: 20, fontWeight: 800, margin: "4px 0 10px" }}>${loan.action}</div>
        ${loan.rules.map((r) => html`<div key=${r} style=${{ fontSize: 13, margin: "6px 0" }}><span className="soft">${r}</span>${RULES[r]}</div>`)}
        ${loan.low && html`<div style=${{ marginTop: 10 }}><div className="muted" style=${{ fontWeight: 600 }}>Why low confidence</div>
          ${loan.reasons.map((r) => html`<span key=${r} className="soft" style=${{ background: "#FEF3C7", color: "#92400E" }}>${r}</span>`)}</div>`}
      </div>
    </div>
    <div className="card"><h3>AI case summary (grounded on evidence + approved rules)</h3>
      ${loan.ai_summary ? html`<div className="ai">${loan.ai_summary}</div>
        <div className="note">Generated with ai_query (system.ai.claude-haiku-5-5) at the validated threshold · grounding checks: ${loan.ai_passed_checks ? "passed" : "failed"}.</div>`
        : html`<div className="muted">Summaries were generated for the 40 priority cases (top HIGH-risk loans and missing-data edge cases). Pick a loan marked "Available" in the Risk explorer.</div>`}
    </div></div>`;
}

function ModelLab({ models }) {
  if (!models) return html`<div className="loading"><div className="spinner"></div>Loading models...</div>`;
  const nice = (m) => m.replace("baseline_logistic_regression", "Logistic regression (baseline)").replace("random_forest", "Random forest").replace("xgboost", "XGBoost").replace("lightgbm", "LightGBM");
  const data = models.map((m) => ({ model: nice(m.model_name), "Validation PR-AUC": +m.val_pr_auc.toFixed(4), "Test PR-AUC": +m.test_pr_auc.toFixed(4) }));
  const base = models[0]?.base_rate || 0;
  const champ = models.find((m) => m.is_champion) || models[0];
  const baseline = models.find((m) => m.model_name === "baseline_logistic_regression" && !m.is_champion);
  return html`<div className="grid" style=${{ gap: 16 }}>
    <div className="grid g2">
      <div className="card"><h3>PR-AUC: validation (Aug-Sep) vs holdout (Oct-Dec)</h3>
        <${ResponsiveContainer} width="100%" height=${280}><${BarChart} data=${data}>
          <${CartesianGrid} strokeDasharray="3 3" stroke="#EEF2F7" /><${XAxis} dataKey="model" fontSize=${11} /><${YAxis} fontSize=${11} /><${Tooltip} /><${Legend} />
          <${Bar} dataKey="Validation PR-AUC" fill="#9DB4E8" radius=${[6, 6, 0, 0]} /><${Bar} dataKey="Test PR-AUC" fill="#FF8A00" radius=${[6, 6, 0, 0]} />
        </${BarChart}></${ResponsiveContainer}>
        <div className="note">Random-guess PR-AUC equals the base rate (${pct(base, 2)}).</div></div>
      <div className="card"><h3>Why ${nice(champ.model_name)} is champion</h3>
        <p className="muted" style=${{ lineHeight: 1.6 }}>${nice(champ.model_name)} has the highest holdout PR-AUC (${champ.test_pr_auc.toFixed(4)})${baseline ? html`, but that is essentially a tie with the logistic-regression baseline (${baseline.test_pr_auc.toFixed(4)}; validation ${champ.val_pr_auc.toFixed(3)} vs ${baseline.val_pr_auc.toFixed(3)}). Its clear advantage is a much lower Brier score (${champ.test_brier.toFixed(3)} vs ${baseline.test_brier.toFixed(3)}), i.e. scores closer to observed rates` : ""}.
        The extra model complexity adds little ranking signal on this synthetic data. The top 10% of scores captures about ${pct(champ.test_recall_top10pct, 0)} of first misses
        (${champ.test_lift_top10pct.toFixed(1)}x lift), but precision at the threshold is low (${pct(champ.test_precision, 0)}), which is why scores are decision support only (BR-07).</p></div>
    </div>
    <div className="card"><h3>Holdout metrics (Oct-Dec 2026)</h3>
      <table><thead><tr><th>Model</th><th>PR-AUC</th><th>ROC-AUC</th><th>Top-10% capture</th><th>Lift</th><th>Precision</th><th>Recall</th><th>Brier</th></tr></thead>
        <tbody>${models.map((m) => html`<tr key=${m.model_name} style=${m.is_champion ? { background: "#FFF4E6" } : {}}>
          <td><b>${nice(m.model_name)}</b> ${m.is_champion && html`<span className="pill" style=${{ background: "#FF8A00", marginLeft: 6 }}>Champion</span>`}</td>
          <td>${m.test_pr_auc.toFixed(3)}</td><td>${m.test_roc_auc.toFixed(3)}</td><td>${pct(m.test_recall_top10pct)}</td><td>${m.test_lift_top10pct.toFixed(2)}x</td>
          <td>${pct(m.test_precision)}</td><td>${pct(m.test_recall)}</td><td>${m.test_brier.toFixed(3)}</td></tr>`)}</tbody></table></div></div>`;
}

// Minimal, safe markdown: **bold** only (no innerHTML)
const Md = ({ text }) => html`<span>${String(text).split("**").map((p, i) => (i % 2 ? html`<b key=${i}>${p}</b>` : p))}</span>`;

function Login({ user, onEnter }) {
  return html`<div className="login">
    <div className="login-main"><div className="login-card">
      <img src=${LOGO} alt="Diggibyte" style=${{ height: 42 }} />
      <h2>EduLoan Early Warning</h2>
      <div className="muted">AI-powered early warning for education-loan delinquency</div>
      <div className="who"><div className="avatar">${(user?.email || "D")[0].toUpperCase()}</div>
        <div><div style=${{ fontWeight: 700 }}>${user?.name || user?.email || "Databricks user"}</div>
          <div className="muted">${user?.email ? "Signed in with Databricks SSO" : "Checking your Databricks identity..."}</div></div></div>
      <button className="btn big" onClick=${onEnter}>Continue to dashboard</button>
      <div className="note">Access is protected by your Databricks workspace sign-in. Demo built on synthetic data.</div>
    </div></div>
    <div className="login-side">
      <h1>Predict. Explain. <span>Act.</span></h1>
      <p>Next-month risk scores, explainable drivers, rule-based actions and grounded AI summaries for every education loan, in one place.</p>
      <div className="feat"><i>1</i>Champion model selected from four candidates</div>
      <div className="feat"><i>2</i>Adjustable risk threshold with approved business rules</div>
      <div className="feat"><i>3</i>Ask Genie questions in plain English</div>
    </div></div>`;
}

function GenieChat({ chat, setChat, conv, setConv }) {
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const ask = async (question) => {
    if (!question.trim() || busy) return;
    setChat((c) => [...c, { role: "user", text: question }]); setQ(""); setBusy(true);
    try {
      const r = await fetch("/api/genie/ask", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, conversation_id: conv }) });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || "Genie request failed");
      setConv(d.conversation_id); setChat((c) => [...c, { role: "genie", ...d }]);
    } catch (e) { setChat((c) => [...c, { role: "genie", text: [String(e.message || e)], error: true }]); }
    setBusy(false);
  };
  return html`<div className="grid" style=${{ gap: 16 }}>
    <div className="card"><div style=${{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div><h3 style=${{ margin: 0 }}>Ask Genie</h3><div className="muted">Natural-language questions over predictions, portfolio KPIs, model results and AI summaries.</div></div>
        <button className="tab" onClick=${() => { setChat([]); setConv(null); }}>New conversation</button></div>
      <div className="chips">${SAMPLES.map((s) => html`<button key=${s} className="chip" onClick=${() => ask(s)}>${s}</button>`)}</div></div>
    <div className="card chat">
      ${chat.length === 0 && html`<div className="muted" style=${{ margin: "auto", textAlign: "center" }}>Pick a suggestion above or type your own question below.</div>`}
      ${chat.map((m, i) => m.role === "user" ? html`<div key=${i} className="msg user">${m.text}</div>`
        : html`<div key=${i} className=${"msg genie" + (m.error ? " err" : "")}>
          ${(m.text || []).map((t, j) => html`<p key=${j}><${Md} text=${t} /></p>`)}
          ${!(m.text || []).length && m.description && html`<p>${m.description}</p>`}
          ${(m.columns || []).length > 0 && html`<div className="tablewrap"><table><thead><tr>${m.columns.map((c) => html`<th key=${c}>${c}</th>`)}</tr></thead>
            <tbody>${m.rows.slice(0, 50).map((r, k) => html`<tr key=${k}>${r.map((v, x) => html`<td key=${x}>${v}</td>`)}</tr>`)}</tbody></table></div>`}
          ${m.sql && html`<details><summary>Show generated SQL</summary><pre>${m.sql}</pre></details>`}
        </div>`)}
      ${busy && html`<div className="msg genie"><span className="typing"><i></i><i></i><i></i></span> Genie is thinking...</div>`}
    </div>
    <div className="card askbar">
      <input type="text" placeholder="Ask a question about the loan portfolio..." value=${q}
        onInput=${(e) => setQ(e.target.value)} onKeyDown=${(e) => e.key === "Enter" && ask(q)} />
      <button className="btn" disabled=${busy} onClick=${() => ask(q)}>${busy ? "Asking..." : "Ask"}</button></div>
  </div>`;
}

function App() {
  const me = useApi("/api/me");
  const [entered, setEntered] = useState(sessionStorage.getItem("dgb_entered") === "1");
  const [chat, setChat] = useState([]);
  const [conv, setConv] = useState(null);
  const loansApi = useApi("/api/loans"), portfolioApi = useApi("/api/portfolio"), modelsApi = useApi("/api/models");
  const [tab, setTab] = useState("Overview");
  const [t, setT] = useState(null);
  const [region, setRegion] = useState("All"), [program, setProgram] = useState("All");
  const [loanId, setLoanId] = useState(null);
  const loans = loansApi.data || [];
  const base = loans[0]?.decision_threshold || 0.82;
  useEffect(() => { if (loans.length && t === null) setT(base); }, [loans.length]);
  const thr = t ?? base;
  const regions = useMemo(() => [...new Set(loans.map((l) => l.region))].sort(), [loans]);
  const programs = useMemo(() => [...new Set(loans.map((l) => l.program_type))].sort(), [loans]);
  const scored = useMemo(() => applyRules(loans.filter((l) => (region === "All" || l.region === region) && (program === "All" || l.program_type === program)), thr), [loans, thr, region, program]);
  const error = loansApi.error || portfolioApi.error || modelsApi.error;
  const open = (id) => { setLoanId(id); setTab("Loan deep-dive"); };
  if (!entered) return html`<${Login} user=${me.data} onEnter=${() => { sessionStorage.setItem("dgb_entered", "1"); setEntered(true); }} />`;
  return html`<div className="wrap">
    <div className="hero"><div className="brandrow"><div className="logochip"><img src=${LOGO} alt="Diggibyte" /></div>
      <div><h1>EduLoan Early Warning</h1>
      <p>Which current education loans are likely to miss their first payment (30+ DPD) in January 2027 - and what to do about it.</p></div></div>
      <div style=${{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap", justifyContent: "flex-end" }}>
        <span className="badge">Champion model v${loans[0]?.model_version ?? "-"} · synthetic data</span>
        <span className="badge">${me.data?.email || "Signed in"}</span>
        <button className="logout" onClick=${() => { sessionStorage.removeItem("dgb_entered"); setEntered(false); }}>Log out</button></div></div>
    <div className="tabs">${["Overview", "Risk explorer", "Loan deep-dive", "Model lab", "Ask Genie"].map((n) => html`<button key=${n} className=${"tab" + (tab === n ? " on" : "")} onClick=${() => setTab(n)}>${n}</button>`)}</div>
    ${error ? html`<div className="card" style=${{ borderColor: "#FCA5A5" }}><h3>Could not load data</h3><div className="muted">${error}</div></div>`
      : !loansApi.data ? html`<div className="loading"><div className="spinner"></div>Loading predictions from Unity Catalog...</div>`
      : html`<div className="grid" style=${{ gap: 16 }}>
          ${!["Model lab", "Ask Genie"].includes(tab) && html`<${Controls} t=${thr} setT=${setT} base=${base} region=${region} setRegion=${setRegion} program=${program} setProgram=${setProgram} regions=${regions} programs=${programs} />`}
          ${tab === "Overview" && html`<${Overview} scored=${scored} portfolio=${portfolioApi.data} />`}
          ${tab === "Risk explorer" && html`<${Explorer} scored=${scored} onOpen=${open} />`}
          ${tab === "Loan deep-dive" && html`<${DeepDive} scored=${scored} loanId=${loanId} setLoanId=${setLoanId} t=${thr} />`}
          ${tab === "Model lab" && html`<${ModelLab} models=${modelsApi.data} />`}
          ${tab === "Ask Genie" && html`<${GenieChat} chat=${chat} setChat=${setChat} conv=${conv} setConv=${setConv} />`}
        </div>`}
    <div className="note" style=${{ textAlign: "center", marginTop: 24 }}>Data: khush_chadha.edu_loan_risk · Scores are decision support only; a human reviewer makes the final decision.</div>
  </div>`;
}

createRoot(document.getElementById("root")).render(html`<${App} />`);
