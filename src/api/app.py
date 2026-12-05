import tempfile

import gradio as gr
import pandas as pd

import src.utils.config as config
from src.api.predict import load_artifact, predict, risk_band, risk_level
from src.data.clean import clean_features
from src.models.explain import explain_customer

_cache: dict = {}

RAW_COLS = config.RAW_FEATURE_COLS


# ----------------------------- helpers -----------------------------
def get_artifact():
    if "art" not in _cache:
        try:
            _cache["art"] = load_artifact()
        except FileNotFoundError:
            _cache["art"] = None
    return _cache["art"]


def need_model():
    art = get_artifact()
    if art is None:
        raise gr.Error("No trained model found. Train a model first (the pipeline lives in main.py), "
                       "then restart the app.")
    return art


def risk_of(p: float):
    level = risk_level(p)
    return {"high": ("High risk", "#ef4444"),
            "medium": ("Medium risk", "#f59e0b"),
            "low": ("Low risk", "#22c55e")}[level]


def explain(df: pd.DataFrame, art, top: int = 6):
    """How much each feature moves this customer's score vs. typical customers."""
    return explain_customer(art["pipeline"], clean_features(df), art["background"], top)


def result_card(p: float, thr: float, drivers, band=None) -> str:
    label, color = risk_of(p)
    flagged = "Likely to churn" if p >= thr else "Likely to stay"
    mx = max(abs(v) for _, v in drivers) or 1
    rows = ""
    for n, v in drivers:
        w = int(100 * abs(v) / mx)
        c = "#ef4444" if v > 0 else "#22c55e"
        arrow = "↑ raises risk" if v > 0 else "↓ lowers risk"
        rows += (f'<div class="drv"><span class="dn">{n}</span>'
                 f'<div class="bar"><div style="width:{w}%;background:{c}"></div></div>'
                 f'<span class="da" style="color:{c}">{arrow}</span></div>')
    band_txt = ""
    if band and band.get("actual_churn_rate") is not None:
        band_txt = (f'<div class="sub small">In the test set, {band["actual_churn_rate"]:.0%} of customers '
                    f'scoring {band["lower"]:.1f}–{band["upper"]:.1f} actually churned.</div>')
    return f"""
    <div class="card">
      <div class="top">
        <div class="ring" style="--p:{p*100:.1f};--c:{color}"><span>{p*100:.0f}%</span></div>
        <div>
          <div class="verdict" style="color:{color}">{label}</div>
          <div class="sub">{flagged}</div>
          <div class="sub small">Risk score {p:.0%} · flag threshold {thr:.2f}</div>
          {band_txt}
        </div>
      </div>
      <div class="why">Top factors for this customer <span class="sub small">(compared with typical customers)</span></div>
      {rows}
    </div>"""


# ----------------------------- Predict tab -----------------------------
def predict_single(gender, senior, partner, dependents, tenure, phone, lines, internet, sec, backup,
                   protect, tech, tv, movies, contract, paperless, payment, monthly, total):
    art = need_model()
    df = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": int(senior == "Yes"), "Partner": partner, "Dependents": dependents,
        "tenure": int(tenure), "PhoneService": phone, "MultipleLines": lines, "InternetService": internet,
        "OnlineSecurity": sec, "OnlineBackup": backup, "DeviceProtection": protect, "TechSupport": tech,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": float(monthly),
        "TotalCharges": float(total) if total not in (None, "") else None,
    }])
    p = float(predict(df, art)["churn_probability"].iloc[0])
    band = risk_band(p, art.get("risk_bands", []))
    return result_card(p, art["threshold"], explain(df, art), band)


def auto_total(tenure, monthly):
    return round((tenure or 0) * (monthly or 0), 2)


# ----------------------------- Batch tab -----------------------------
def predict_batch(path):
    art = need_model()
    if not path:
        raise gr.Error("Upload a CSV file first.")
    df = pd.read_csv(path)
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise gr.Error(f"CSV is missing columns: {missing}")
    thr = art["threshold"]
    res = predict(df.drop(columns=[config.TARGET], errors="ignore"), art)
    out = pd.DataFrame({
        "customerID": df[config.ID_COL] if config.ID_COL in df else range(len(df)),
        "risk_score": res["churn_probability"],
        "prediction": res["churn_prediction"].map({1: "Churn", 0: "Stay"}),
        "risk": res["churn_probability"].map(lambda p: risk_of(p)[0]),
    }).sort_values("risk_score", ascending=False).reset_index(drop=True)

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", prefix="churn_predictions_")
    out.to_csv(tmp.name, index=False)
    n, k = len(out), int((out["prediction"] == "Churn").sum())
    summary = (f"**{n:,}** customers scored · **{k:,}** flagged as likely churners "
               f"(**{k/n:.1%}**) · flag threshold **{thr:.2f}**")
    return summary, out.head(500), tmp.name



# ----------------------------- UI -----------------------------
CSS = """
.gradio-container {max-width: 1100px !important; margin: auto;}
.hero h1 {font-size: 2rem; margin-bottom: .2rem;}
.hero p {opacity: .75; margin-top: 0;}
.card {border: 1px solid var(--border-color-primary); border-radius: 18px; padding: 22px;
       background: var(--background-fill-secondary);}
.top {display:flex; gap:22px; align-items:center; margin-bottom:18px;}
.ring {width:120px; height:120px; border-radius:50%; display:grid; place-items:center; flex:none;
       background: conic-gradient(var(--c) calc(var(--p)*1%), rgba(128,128,128,.2) 0);}
.ring span {width:92px; height:92px; border-radius:50%; display:grid; place-items:center;
            background: var(--background-fill-secondary); font-size:1.7rem; font-weight:700;}
.verdict {font-size:1.6rem; font-weight:700;}
.sub {opacity:.8;} .small {font-size:.85rem; opacity:.6; margin-top:4px;}
.why {font-weight:600; margin: 6px 0 10px;}
.drv {display:grid; grid-template-columns: 1.4fr 1.6fr 1fr; gap:10px; align-items:center; margin:7px 0; font-size:.92rem;}
.bar {height:9px; background: rgba(128,128,128,.18); border-radius:6px; overflow:hidden;}
.bar div {height:100%; border-radius:6px;}
.da {font-size:.8rem; text-align:right;}
"""
THEME = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])

YN = ["Yes", "No"]
YN_NI = ["Yes", "No", "No internet service"]

with gr.Blocks(title="Churn Predictor") as demo:
    gr.HTML('<div class="hero"><h1>Customer Churn Predictor</h1>')

    with gr.Tabs():
        # ---- Predict
        with gr.Tab("Predict"):
            with gr.Row():
                with gr.Column(scale=5):
                    with gr.Accordion("Customer profile", open=True):
                        with gr.Row():
                            gender = gr.Dropdown(["Female", "Male"], value="Female", label="Gender")
                            senior = gr.Radio(["No", "Yes"], value="No", label="Senior citizen")
                            partner = gr.Radio(YN, value="Yes", label="Partner")
                            dependents = gr.Radio(YN, value="No", label="Dependents")
                    with gr.Accordion("Account", open=True):
                        with gr.Row():
                            contract = gr.Dropdown(["Month-to-month", "One year", "Two year"], value="Month-to-month", label="Contract")
                            payment = gr.Dropdown(["Electronic check", "Mailed check", "Bank transfer (automatic)",
                                                   "Credit card (automatic)"], value="Electronic check", label="Payment method")
                            paperless = gr.Radio(YN, value="Yes", label="Paperless billing")
                        tenure = gr.Slider(0, 72, value=3, step=1, label="Tenure (months)")
                        with gr.Row():
                            monthly = gr.Number(value=79.9, label="Monthly charges", minimum=0)
                            total = gr.Number(value=239.7, label="Total charges", minimum=0)
                    with gr.Accordion("Services", open=False):
                        with gr.Row():
                            phone = gr.Radio(YN, value="Yes", label="Phone service")
                            lines = gr.Dropdown(["Yes", "No", "No phone service"], value="No", label="Multiple lines")
                            internet = gr.Dropdown(["DSL", "Fiber optic", "No"], value="Fiber optic", label="Internet")
                        with gr.Row():
                            sec = gr.Dropdown(YN_NI, value="No", label="Online security")
                            backup = gr.Dropdown(YN_NI, value="No", label="Online backup")
                            protect = gr.Dropdown(YN_NI, value="No", label="Device protection")
                        with gr.Row():
                            tech = gr.Dropdown(YN_NI, value="No", label="Tech support")
                            tv = gr.Dropdown(YN_NI, value="No", label="Streaming TV")
                            movies = gr.Dropdown(YN_NI, value="No", label="Streaming movies")
                    go = gr.Button("Predict churn risk", variant="primary", size="lg")
                with gr.Column(scale=4):
                    out_card = gr.HTML('<div class="card"><div class="sub">Fill in the profile and press '
                                       '<b>Predict</b> to see the risk score and the main drivers.</div></div>')

            inputs = [gender, senior, partner, dependents, tenure, phone, lines, internet, sec, backup,
                      protect, tech, tv, movies, contract, paperless, payment, monthly, total]
            go.click(predict_single, inputs, out_card)
            tenure.release(auto_total, [tenure, monthly], total)
            monthly.blur(auto_total, [tenure, monthly], total)

        # ---- Batch
        with gr.Tab("Batch scoring"):
            gr.Markdown("Upload a CSV with the same columns as the Telco dataset (the `Churn` column is optional and ignored).")
            up = gr.File(label="Customers CSV", file_types=[".csv"], type="filepath")
            run_b = gr.Button("Score file", variant="primary")
            summ = gr.Markdown()
            table = gr.Dataframe(label="Top 500 by risk score", interactive=False, wrap=True)
            dl = gr.File(label="Download full predictions", interactive=False)
            run_b.click(predict_batch, up, [summ, table, dl])

    # ---- Footer
    gr.Markdown(
            """
            <div style="text-align: center; margin-top: 30px;
                        padding: 15px; opacity: 0.7; font-size: 13px;">
                Built by
                <a href="https://github.com/ducloser90"
                   target="_blank"
                   style="text-decoration: none; font-weight: 600;">
                    Dergaoui Ayoub
                </a>
                · Customer Churn Predictor
            </div>
            """
    )    


if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860, theme=THEME, css=CSS)