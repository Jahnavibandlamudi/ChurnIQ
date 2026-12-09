from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DB_PATH = DATA_DIR / "churniq.sqlite3"
MODEL_PATH = MODEL_DIR / "churn_pipeline.joblib"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL = ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling", "Dependents", "TechSupport", "OnlineSecurity"]
FEATURES = NUMERIC + CATEGORICAL
REQUIRED = FEATURES
CATEGORY_OPTIONS = {
    "Contract": ["Month-to-month", "One year", "Two year"],
    "InternetService": ["Fiber optic", "DSL", "No"],
    "PaymentMethod": ["Electronic check", "Credit card", "Bank transfer", "Mailed check"],
    "PaperlessBilling": ["Yes", "No"], "Dependents": ["Yes", "No"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
}
PALETTE = {"Low": "#4b9b83", "Medium": "#e7a94b", "High": "#df6c63"}


def connect():
    DATA_DIR.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS runs (
        id TEXT PRIMARY KEY, created_at TEXT NOT NULL, source TEXT NOT NULL,
        row_count INTEGER NOT NULL, high_risk INTEGER NOT NULL, avg_probability REAL NOT NULL,
        model_version TEXT NOT NULL, metrics_json TEXT NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
        customer_id TEXT, probability REAL NOT NULL, risk TEXT NOT NULL,
        input_json TEXT NOT NULL, shap_json TEXT NOT NULL,
        FOREIGN KEY(run_id) REFERENCES runs(id))""")
    conn.commit()
    return conn


def synthetic_customers(n=1800, seed=42):
    """Transparent, reproducible demo fixture; never represented as real customer data."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 73, n)
    monthly = np.clip(rng.normal(72, 27, n), 18, 125).round(2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.56, .24, .20])
    internet = rng.choice(["Fiber optic", "DSL", "No"], n, p=[.48, .38, .14])
    payment = rng.choice(["Electronic check", "Credit card", "Bank transfer", "Mailed check"], n, p=[.36, .24, .22, .18])
    paperless = rng.choice(["Yes", "No"], n, p=[.62, .38])
    dependents = rng.choice(["Yes", "No"], n, p=[.3, .7])
    support = rng.choice(["Yes", "No", "No internet service"], n, p=[.3, .56, .14])
    security = rng.choice(["Yes", "No", "No internet service"], n, p=[.28, .58, .14])
    senior = rng.binomial(1, .16, n)
    total = (tenure * monthly * rng.uniform(.92, 1.08, n)).round(2)
    logit = (-1.45 + 1.05 * (contract == "Month-to-month") - .55 * (contract == "Two year")
             + .72 * (payment == "Electronic check") + .62 * (internet == "Fiber optic")
             - .035 * tenure + .38 * (support == "No") + .33 * (security == "No")
             + .28 * senior + .2 * (paperless == "Yes") - .24 * (dependents == "Yes")
             + rng.normal(0, .48, n))
    churn = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return pd.DataFrame({"tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": total,
        "SeniorCitizen": senior, "Contract": contract, "InternetService": internet,
        "PaymentMethod": payment, "PaperlessBilling": paperless, "Dependents": dependents,
        "TechSupport": support, "OnlineSecurity": security, "Churn": churn})


def build_pipeline():
    prep = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("preprocessor", prep), ("classifier", LogisticRegression(max_iter=1200, class_weight="balanced", random_state=42))])


def fit_and_save(frame, source):
    missing = [c for c in FEATURES + ["Churn"] if c not in frame.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    clean = frame[FEATURES + ["Churn"]].dropna().copy()
    if len(clean) < 30 or clean["Churn"].nunique() != 2:
        raise ValueError("Training needs at least 30 complete rows and both Churn labels (0 and 1).")
    for col, choices in CATEGORY_OPTIONS.items():
        if not clean[col].isin(choices).all():
            raise ValueError(f"{col} contains unsupported values. Use: {', '.join(choices)}.")
    clean["SeniorCitizen"] = pd.to_numeric(clean["SeniorCitizen"], errors="coerce")
    if not clean["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError("SeniorCitizen must contain only 0 or 1.")
    clean["Churn"] = clean["Churn"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(clean[FEATURES], clean["Churn"], test_size=.2, random_state=42, stratify=clean["Churn"])
    pipeline = build_pipeline().fit(x_train, y_train)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    metrics = {"roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "accuracy": round(float(accuracy_score(y_test, probabilities >= .5)), 4),
        "precision": round(float(precision_score(y_test, probabilities >= .5, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, probabilities >= .5, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, probabilities >= .5, zero_division=0)), 4),
        "validation_rows": int(len(y_test)), "training_rows": int(len(y_train)), "source": source,
        "trained_at": datetime.now(timezone.utc).isoformat()}
    version = uuid.uuid4().hex[:10]
    MODEL_DIR.mkdir(exist_ok=True)
    training_matrix = pipeline.named_steps["preprocessor"].transform(x_train)
    background_mean = np.asarray(training_matrix.mean(axis=0)).ravel()
    joblib.dump({"pipeline": pipeline, "metrics": metrics, "version": version,
                 "source": source, "background_mean": background_mean}, MODEL_PATH)
    return metrics


def ensure_model():
    if not MODEL_PATH.exists():
        fit_and_save(synthetic_customers(), "Synthetic demo data (generated locally)")


def load_model():
    ensure_model()
    return joblib.load(MODEL_PATH)


def validate_scoring_frame(frame):
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        return "Missing required columns: " + ", ".join(missing)
    if frame.empty:
        return "This CSV contains no customer rows."
    if len(frame) > 50000:
        return "Batch limit is 50,000 rows. Split the CSV into smaller files."
    if frame[FEATURES].isna().any().any():
        return "Fix missing feature values before scoring. No rows were scored or saved."
    numeric = frame[NUMERIC].apply(lambda col: pd.to_numeric(col, errors="coerce"))
    invalid_numeric = numeric.isna().any(axis=1)
    if invalid_numeric.any():
        return f"Numeric fields contain invalid values in {int(invalid_numeric.sum())} rows. No rows were scored or saved."
    if not numeric["SeniorCitizen"].isin([0, 1]).all():
        return "SeniorCitizen must contain only 0 or 1. No rows were scored or saved."
    unknown = {col: sorted(frame.loc[~frame[col].isin(choices), col].astype(str).unique().tolist())
               for col, choices in CATEGORY_OPTIONS.items() if (~frame[col].isin(choices)).any()}
    if unknown:
        details = "; ".join(f"{col}: {', '.join(values)}" for col, values in unknown.items())
        return f"Unknown categorical values: {details}. Match the template choices; no rows were scored or saved."
    return None


def explain_rows(frame, bundle):
    """Exact linear-model attributions under independent transformed features.

    For logistic regression, coefficient * (transformed x - transformed background mean)
    is the independent-feature linear SHAP value in log-odds space.
    """
    pipeline = bundle["pipeline"]
    prep, clf = pipeline.named_steps["preprocessor"], pipeline.named_steps["classifier"]
    transformed = prep.transform(frame[FEATURES])
    bg_mean = bundle["background_mean"]
    values = np.asarray(transformed.toarray() if hasattr(transformed, "toarray") else transformed)
    coef = clf.coef_[0]
    names = prep.get_feature_names_out()
    raw = (values - bg_mean) * coef
    out = []
    for row in raw:
        grouped = {f: 0.0 for f in FEATURES}
        for name, value in zip(names, row):
            feature = name.split("__", 1)[-1]
            base = next((f for f in CATEGORICAL if feature.startswith(f + "_")), None)
            if base is None:
                base = next((f for f in NUMERIC if feature == f), None)
            if base:
                grouped[base] += float(value)
        out.append(grouped)
    return out


def risk_label(p):
    return "High" if p >= .65 else "Medium" if p >= .35 else "Low"


def persist(frame, probabilities, explanations, source, bundle, metrics=None):
    run_id = uuid.uuid4().hex[:12]
    risks = [risk_label(float(p)) for p in probabilities]
    ids = frame["customerID"].astype(str).tolist() if "customerID" in frame else [f"row-{i+1}" for i in range(len(frame))]
    conn = connect()
    conn.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
        run_id, datetime.now(timezone.utc).isoformat(), source, len(frame),
        sum(r == "High" for r in risks), float(np.mean(probabilities)), bundle["version"],
        json.dumps(metrics or bundle["metrics"])))
    conn.executemany("INSERT INTO predictions (run_id, customer_id, probability, risk, input_json, shap_json) VALUES (?, ?, ?, ?, ?, ?)", [
        (run_id, ids[i], float(probabilities[i]), risks[i],
         json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}), json.dumps(explanations[i]))
        for i, (_, row) in enumerate(frame.iterrows())])
    conn.commit(); conn.close()
    return run_id, risks, ids


def main():
    st.set_page_config(page_title="ChurnIQ", page_icon="◉", layout="wide", initial_sidebar_state="expanded")
    try:
        demo_setting = st.secrets.get("CHURNIQ_PUBLIC_DEMO")
    except StreamlitSecretNotFoundError:
        demo_setting = None
    if demo_setting is None:
        demo_setting = os.getenv("CHURNIQ_PUBLIC_DEMO", "false")
    public_demo = str(demo_setting).strip().lower() in {"1", "true", "yes", "on"}
    st.markdown("""<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root{--ink:#172b39;--muted:#71818b;--teal:#178c79;--line:#e7eceb;--canvas:#f6f8f7}
    html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink)}
    .stApp{background:var(--canvas)} h1,h2,h3{font-family:'Manrope',sans-serif;letter-spacing:-.035em}
    .block-container{padding-top:2rem;padding-bottom:3rem;max-width:1440px}
    section[data-testid="stSidebar"]{background:#f0f4f2;border-right:1px solid #e2e9e6}
    section[data-testid="stSidebar"] .block-container{padding-top:1.6rem}
    .brand{font:800 1.45rem Manrope,sans-serif;letter-spacing:-.06em;color:#173a3a;padding:.4rem 0 1.6rem}
    .eyebrow{font-size:.72rem;letter-spacing:.13em;text-transform:uppercase;font-weight:700;color:#71818b;margin-bottom:.45rem}
    .hero{padding:1rem 0 1.25rem}.hero h1{font-size:2.35rem;margin:.1rem 0}.hero p{color:#71818b;font-size:1rem;margin:.25rem 0}
    .metric{background:white;border:1px solid var(--line);border-radius:14px;padding:1.05rem 1.2rem;min-height:114px}
    .metric-label{font-size:.78rem;color:#71818b;font-weight:600}.metric-value{font:700 1.8rem Manrope,sans-serif;color:#17313a;margin:.35rem 0}.metric-note{font-size:.74rem;color:#829098}
    .panel{background:white;border:1px solid var(--line);border-radius:14px;padding:1.2rem 1.3rem;margin-bottom:1rem}
    div[data-testid="stForm"]{background:white;border:1px solid var(--line);border-radius:14px;padding:1rem 1.2rem}
    .stButton button,.stFormSubmitButton button{border-radius:9px;font-weight:600;transition:all .18s ease}
    .stButton button:hover,.stFormSubmitButton button:hover{transform:translateY(-1px);box-shadow:0 5px 14px #173a3a18}
    [data-testid="stDataFrame"]{border-radius:12px;overflow:hidden}
    @media(max-width:720px){.block-container{padding:.9rem .8rem 2rem}.hero h1{font-size:1.8rem}}
    </style>""", unsafe_allow_html=True)

    with st.sidebar:
        st.markdown('<div class="brand">◉ churniq</div>', unsafe_allow_html=True)
        page = st.radio("WORKSPACE", ["Overview", "Customers", "Batch scoring", "Model & data", "History"], label_visibility="visible")
        st.divider()
        st.caption("Churn predictions · public demo" if public_demo else "Churn predictions · local workspace")
        if public_demo:
            st.info("Public demo: use synthetic/example profiles only. Inputs are not saved; batch uploads and model training are disabled.")
        bundle = load_model()
        is_demo = str(bundle.get("source", "")).startswith("Synthetic")
        st.caption(f"Model {bundle['version']} · {'Synthetic demo' if is_demo else 'Custom trained'}")

    def hero(kicker, title, subtitle):
        st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

    def metric(label, value, note):
        st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

    def latest_predictions():
        conn = connect()
        df = pd.read_sql_query("SELECT p.*, r.created_at, r.source FROM predictions p JOIN runs r ON p.run_id=r.id ORDER BY r.created_at DESC, p.id DESC", conn)
        conn.close()
        if not df.empty:
            inputs = pd.json_normalize(df.input_json.map(json.loads))
            df = pd.concat([df.drop(columns=["input_json", "shap_json"]), inputs], axis=1)
            df["probability_pct"] = (df.probability * 100).round(1)
        return df

    if page == "Overview":
        hero("CUSTOMER RETENTION INTELLIGENCE", "Know who needs attention.", "Score churn risk, understand the drivers, and keep every scoring run traceable.")
        if is_demo:
            st.info("Demo model: trained and validated on locally generated synthetic data. Its scores are illustrative and are not suitable for customer decisions. Train on your labeled data in **Model & data**.")
        allp = latest_predictions()
        conn=connect(); runs = pd.read_sql_query("SELECT * FROM runs ORDER BY created_at DESC", conn); conn.close()
        c1,c2,c3,c4 = st.columns(4)
        c1.markdown(f'<div class="metric"><div class="metric-label">SCORED CUSTOMERS</div><div class="metric-value">{len(allp):,}</div><div class="metric-note">Persisted across scoring runs</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric"><div class="metric-label">HIGH RISK</div><div class="metric-value">{int((allp.risk=="High").sum()):,}</div><div class="metric-note">At or above 65% estimated risk</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric"><div class="metric-label">SCORING RUNS</div><div class="metric-value">{len(runs):,}</div><div class="metric-note">Saved to local SQLite database</div></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="metric"><div class="metric-label">MODEL ROC AUC</div><div class="metric-value">{bundle["metrics"]["roc_auc"]:.3f}</div><div class="metric-note">Held-out validation · {bundle["metrics"]["validation_rows"]} rows</div></div>', unsafe_allow_html=True)
        st.write("")
        left,right=st.columns([1.25, .75])
        with left:
            st.subheader("Risk distribution")
            if len(allp):
                counts=allp.risk.value_counts().reindex(["High","Medium","Low"],fill_value=0).rename_axis("Risk").reset_index(name="Customers")
                fig=px.bar(counts,x="Risk",y="Customers",color="Risk",color_discrete_map=PALETTE,category_orders={"Risk":["High","Medium","Low"]})
                fig.update_layout(height=300,margin=dict(l=10,r=10,t=15,b=10),paper_bgcolor="white",plot_bgcolor="white",showlegend=False,xaxis_title=None,yaxis_title=None)
                st.plotly_chart(fig,use_container_width=True)
            else: st.markdown('<div class="panel">No customer scores yet. Score an individual customer or upload a CSV to begin.</div>',unsafe_allow_html=True)
        with right:
            st.subheader("Model snapshot")
            st.markdown(f'<div class="panel"><div class="eyebrow">VALIDATION · HOLDOUT</div><b>ROC AUC</b>　{bundle["metrics"]["roc_auc"]:.3f}<br><br><b>Precision</b>　{bundle["metrics"]["precision"]:.3f}<br><br><b>Recall</b>　{bundle["metrics"]["recall"]:.3f}<br><br><b>F1 score</b>　{bundle["metrics"]["f1"]:.3f}<br><br><span style="color:#71818b;font-size:.8rem">{bundle["metrics"]["source"]}</span></div>',unsafe_allow_html=True)
        st.subheader("Recent high-risk customers")
        if len(allp):
            view=allp[allp.risk=="High"].head(8)
            st.dataframe(view[["customer_id","probability_pct","risk","Contract","tenure","MonthlyCharges"]].rename(columns={"customer_id":"Customer","probability_pct":"Churn risk %","risk":"Band","Contract":"Contract","tenure":"Tenure (mo)","MonthlyCharges":"Monthly charge"}),hide_index=True,use_container_width=True)
        else: st.caption("No predictions saved yet.")

    elif page == "Customers":
        hero("INDIVIDUAL SCORING", "Customer assessment", "Enter a customer profile to estimate churn risk and inspect the model attribution.")
        if is_demo: st.warning("This model uses synthetic training data. Do not use demo scores to make real customer decisions.")
        with st.form("customer_form"):
            st.subheader("Customer profile")
            a,b,c=st.columns(3)
            customer_id=a.text_input("Customer ID", placeholder="Optional reference")
            tenure=b.number_input("Tenure (months)",0,120,12)
            senior=c.selectbox("Senior citizen",["No","Yes"])
            a,b,c=st.columns(3)
            monthly=a.number_input("Monthly charges",0.0,1000.0,75.0,step=1.0)
            total=b.number_input("Total charges",0.0,100000.0,900.0,step=10.0)
            contract=c.selectbox("Contract",["Month-to-month","One year","Two year"])
            a,b,c=st.columns(3)
            internet=a.selectbox("Internet service",["Fiber optic","DSL","No"])
            payment=b.selectbox("Payment method",["Electronic check","Credit card","Bank transfer","Mailed check"])
            paperless=c.selectbox("Paperless billing",["Yes","No"])
            a,b,c=st.columns(3)
            dependents=a.selectbox("Has dependents",["No","Yes"])
            support=b.selectbox("Tech support",["No","Yes","No internet service"])
            security=c.selectbox("Online security",["No","Yes","No internet service"])
            submitted=st.form_submit_button("Calculate churn risk",type="primary",use_container_width=True)
        if submitted:
            row=pd.DataFrame([{"tenure":tenure,"MonthlyCharges":monthly,"TotalCharges":total,"SeniorCitizen":int(senior=="Yes"),"Contract":contract,"InternetService":internet,"PaymentMethod":payment,"PaperlessBilling":paperless,"Dependents":dependents,"TechSupport":support,"OnlineSecurity":security}])
            p=bundle["pipeline"].predict_proba(row[FEATURES])[:,1]
            exp=explain_rows(row,bundle)
            to_save=row.copy();to_save["customerID"]=customer_id or "single-customer"
            if public_demo:
                run_id="Session only"
                risks=[risk_label(float(p[0]))]
            else:
                run_id,risks,ids=persist(to_save,p,exp,"Individual assessment",bundle)
            st.session_state["last_customer"]={"p":float(p[0]),"risk":risks[0],"exp":exp[0],"run":run_id,"row":row.iloc[0].to_dict()}
        if "last_customer" in st.session_state:
            result=st.session_state["last_customer"]
            if is_demo: st.info("Synthetic-model result. Refit using representative labeled data before interpreting as a business estimate.")
            k1,k2,k3=st.columns(3)
            k1.metric("Estimated churn probability",f"{result['p']:.1%}")
            k2.metric("Risk band",result["risk"])
            k3.metric("Saved run",result["run"])
            st.subheader("Why this score?")
            st.caption("Linear SHAP values in log-odds space, aggregated by input field; independent transformed-feature assumption. Positive values raise the score relative to the training background.")
            ex=pd.DataFrame([{"Feature":k,"SHAP value (log-odds)":v} for k,v in result["exp"].items()]).sort_values("SHAP value (log-odds)")
            ex=ex[ex["SHAP value (log-odds)"].abs()>.005]
            if len(ex):
                fig=px.bar(ex,x="SHAP value (log-odds)",y="Feature",orientation="h",color="SHAP value (log-odds)",color_continuous_scale=["#4b9b83","#dce5e2","#df6c63"])
                fig.update_layout(height=360,margin=dict(l=8,r=8,t=12,b=8),paper_bgcolor="white",plot_bgcolor="white",coloraxis_showscale=False)
                st.plotly_chart(fig,use_container_width=True)

    elif page == "Batch scoring":
        hero("CSV WORKFLOW", "Batch scoring", "Upload a customer CSV, validate its schema, score the entire batch, and save results locally.")
        if public_demo:
            st.warning("Batch uploads are disabled in the public demo to prevent visitor data from being shared.")
            st.stop()
        if is_demo: st.warning("The current model is synthetic demo-only. Refit on labeled data before using scores operationally.")
        st.markdown("Required columns: `"+"`, `".join(FEATURES)+"`. Optional: `customerID`. Categorical values must match the listed choices; unknown values are rejected.")
        with st.expander("Download a CSV template"):
            sample=pd.DataFrame(columns=["customerID"]+FEATURES)
            st.download_button("Download template",sample.to_csv(index=False).encode(),"churniq_template.csv","text/csv")
        upload=st.file_uploader("Choose customer CSV",type=["csv"])
        if upload:
            try:
                frame=pd.read_csv(upload)
                error=validate_scoring_frame(frame)
                if error:
                    st.error(error)
                else:
                    st.caption(f"{len(frame):,} rows · {len(frame.columns)} columns · all required values valid")
                    preview=frame.head(5).copy()
                    st.dataframe(preview,use_container_width=True,hide_index=True)
                    if st.button("Score and save batch",type="primary"):
                        x=frame[FEATURES].copy()
                        for col in NUMERIC:
                            x[col]=pd.to_numeric(x[col],errors="coerce")
                        probs=bundle["pipeline"].predict_proba(x)[:,1]
                        exps=explain_rows(x,bundle)
                        run,risks,ids=persist(frame,probs,exps,"CSV upload",bundle)
                        out=frame.copy();out["churn_probability"]=np.round(probs,4);out["risk_band"]=risks;out["run_id"]=run
                        st.session_state["last_batch"]={"run":run,"frame":out}
                        st.success(f"Scored and saved {len(frame):,} customers · Run {run}")
                if "last_batch" in st.session_state:
                    result=st.session_state["last_batch"]
                    st.dataframe(result["frame"].head(50),use_container_width=True,hide_index=True)
                    st.download_button("Download scored results",result["frame"].to_csv(index=False).encode(),f"churniq_{result['run']}.csv","text/csv")
            except Exception as exc: st.error(f"Could not read CSV: {exc}")
        else: st.caption("Your uploaded file is processed in this app session and prediction records are saved in the local database.")

    elif page == "Model & data":
        hero("MODEL MANAGEMENT", "Model & data", "Review validation performance, train on labeled customer history, and inspect local data storage.")
        if public_demo:
            st.warning("Model uploads and training are disabled in the public demo.")
            st.stop()
        if is_demo: st.warning("Current model source: synthetic demo data. Scores are illustrative only.")
        m=bundle["metrics"]
        cols=st.columns(5)
        for col,label,key in zip(cols,["ROC AUC","Accuracy","Precision","Recall","F1"],["roc_auc","accuracy","precision","recall","f1"]): col.metric(label,f"{m[key]:.3f}")
        st.caption(f"Holdout: {m['validation_rows']} rows · Training: {m['training_rows']} rows · Trained: {m['trained_at']} · Source: {m['source']}")
        st.subheader("Train a model on labeled history")
        st.write("Upload a CSV with the required customer fields plus `Churn` (0/1 or No/Yes). An 80/20 stratified holdout is used for validation. The saved pipeline replaces the current model after successful training.")
        trainfile=st.file_uploader("Labeled training CSV",type=["csv"],key="trainfile")
        if trainfile:
            try:
                labeled=pd.read_csv(trainfile)
                if "Churn" in labeled:
                    labels=labeled["Churn"].astype(str).str.strip().str.lower().map({"1":1,"yes":1,"true":1,"0":0,"no":0,"false":0})
                    labeled["Churn"]=labels
                missing=[c for c in FEATURES+["Churn"] if c not in labeled]
                if missing: st.error("Missing columns: "+", ".join(missing))
                elif labeled[FEATURES+["Churn"]].isna().any().any(): st.error("Training data has missing or unsupported values. Clean it and upload again.")
                else:
                    st.caption(f"{len(labeled):,} labeled records · churn prevalence {labeled.Churn.astype(float).mean():.1%}")
                    if st.button("Train and save model",type="primary"):
                        try:
                            newmetrics=fit_and_save(labeled,"Uploaded labeled CSV")
                            st.success("Training complete. The saved pipeline is now active.")
                            st.json(newmetrics)
                            st.rerun()
                        except Exception as exc: st.error(f"Training failed: {exc}")
            except Exception as exc: st.error(f"Could not read training CSV: {exc}")
        st.subheader("Local persistence")
        conn=connect();run_count=conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0];row_count=conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0];conn.close()
        d1,d2=st.columns(2);d1.metric("Saved scoring runs",run_count);d2.metric("Persisted predictions",row_count)
        st.caption(f"SQLite: `{DB_PATH}` · Pipeline: `{MODEL_PATH}`")

    elif page == "History":
        hero("AUDIT TRAIL", "Scoring history", "Every completed prediction run is stored in the local SQLite database with the model version used.")
        if public_demo:
            st.info("History is disabled in public demo mode. Individual scores are kept only in the current browser session.")
            st.stop()
        conn=connect();runs=pd.read_sql_query("SELECT * FROM runs ORDER BY created_at DESC",conn);conn.close()
        if runs.empty: st.info("No scoring runs have been saved yet.")
        else:
            runs["created_at"]=pd.to_datetime(runs.created_at,utc=True).dt.strftime("%Y-%m-%d %H:%M UTC")
            st.dataframe(runs.rename(columns={"id":"Run","created_at":"Created","source":"Source","row_count":"Customers","high_risk":"High risk","avg_probability":"Mean risk","model_version":"Model"})[["Run","Created","Source","Customers","High risk","Mean risk","Model"]],hide_index=True,use_container_width=True)
            run_id=st.selectbox("Inspect run",runs.id.tolist(),format_func=lambda rid:f"{rid} · {runs.loc[runs.id==rid,'source'].iloc[0]} · {runs.loc[runs.id==rid,'row_count'].iloc[0]} customers")
            conn=connect();rows=pd.read_sql_query("SELECT customer_id,probability,risk,input_json,shap_json FROM predictions WHERE run_id=? ORDER BY probability DESC",conn,params=(run_id,));conn.close()
            if len(rows):
                rows["probability"]=(rows.probability*100).round(1)
                rows["inputs"]=rows.input_json.map(json.loads)
                rows["attributions"]=rows.shap_json.map(json.loads)
                rows["top_driver"]=rows.attributions.map(lambda d:max(d,key=lambda k:abs(float(d[k]))) if d else "—")
                rows["driver_value"]=rows.apply(lambda r:f"{r.top_driver} ({r.attributions[r.top_driver]:+.2f})" if r.top_driver!="—" else "—",axis=1)
                st.dataframe(rows[["customer_id","probability","risk","top_driver","driver_value"]].rename(columns={"customer_id":"Customer","probability":"Churn risk %","risk":"Band","top_driver":"Top feature","driver_value":"Contribution (log-odds)"}),hide_index=True,use_container_width=True)
                selected=st.selectbox("Inspect customer",range(len(rows)),format_func=lambda i:f"{rows.iloc[i].customer_id} · {rows.iloc[i].probability:.1f}% · {rows.iloc[i].risk}")
                record=rows.iloc[selected]
                left,right=st.columns([.8,1.2])
                with left:
                    st.markdown("**Input profile**")
                    st.json(record.inputs,expanded=False)
                with right:
                    st.markdown("**Feature contributions**")
                    st.caption("Linear SHAP values in log-odds space, grouped by input field.")
                    explanation=pd.DataFrame([{"Feature":k,"SHAP value (log-odds)":float(v)} for k,v in record.attributions.items()]).sort_values("SHAP value (log-odds)")
                    fig=px.bar(explanation,x="SHAP value (log-odds)",y="Feature",orientation="h",color="SHAP value (log-odds)",color_continuous_scale=["#4b9b83","#dce5e2","#df6c63"])
                    fig.update_layout(height=340,margin=dict(l=8,r=8,t=12,b=8),paper_bgcolor="white",plot_bgcolor="white",coloraxis_showscale=False)
                    st.plotly_chart(fig,use_container_width=True)


if __name__ == "__main__":
    main()
