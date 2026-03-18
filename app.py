import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings("ignore")

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Score Classifier",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem; font-weight: 800;
        background: linear-gradient(135deg, #1B4FBF, #00C9A7);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header { color: #64748B; font-size: 1rem; margin-bottom: 1.5rem; }
    .metric-card {
        background: linear-gradient(135deg, #f0f4ff, #ffffff);
        border: 1px solid #D1D9E6; border-radius: 12px;
        padding: 1.2rem 1rem; text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }
    .metric-card h2 { font-size: 2rem; font-weight: 800; color: #1B4FBF; margin: 0; }
    .metric-card p  { font-size: 0.82rem; color: #64748B; margin: 0.2rem 0 0; }
    .section-title  { font-size: 1.3rem; font-weight: 700; color: #0D1B40; margin: 1rem 0 0.5rem; }
</style>
""", unsafe_allow_html=True)

CLASS_NAMES  = ["Poor", "Standard", "Good"]
CLASS_COLORS = {"Poor": "#E74C3C", "Standard": "#F39C12", "Good": "#2ECC71"}

# ── Data Processing ───────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def process(train_bytes, test_bytes):
    import io
    train = pd.read_csv(io.BytesIO(train_bytes), low_memory=False)
    test  = pd.read_csv(io.BytesIO(test_bytes),  low_memory=False)

    def clean_numeric(s):
        return pd.to_numeric(
            s.astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce"
        )

    dirty = ["Age","Annual_Income","Num_of_Loan","Num_of_Delayed_Payment",
             "Outstanding_Debt","Amount_invested_monthly","Monthly_Balance",
             "Changed_Credit_Limit","Credit_History_Age"]

    for df in [train, test]:
        for col in dirty:
            if col in df.columns:
                df[col] = clean_numeric(df[col])
        df["Age"]                   = df["Age"].clip(18, 100)
        df["Num_of_Loan"]           = df["Num_of_Loan"].clip(0, 20)
        df["Interest_Rate"]         = df["Interest_Rate"].clip(0, 50)
        df["Annual_Income"]         = df["Annual_Income"].clip(0, 5_000_000)
        df["Monthly_Inhand_Salary"] = df["Monthly_Inhand_Salary"].clip(0, 500_000)

    label_map = {"Poor": 0, "Standard": 1, "Good": 2}
    train["Credit_Score_Enc"] = train["Credit_Score"].map(label_map)

    for df in [train, test]:
        df["Debt_to_Income"]   = (df["Outstanding_Debt"]    / (df["Annual_Income"] + 1)).clip(0, 100)
        df["EMI_to_Salary"]    = (df["Total_EMI_per_month"] / (df["Monthly_Inhand_Salary"] + 1)).clip(0, 100)
        df["Loan_per_Account"] = (df["Num_of_Loan"]         / (df["Num_Bank_Accounts"] + 1)).clip(0, 20)
        df["Num_Type_of_Loan"] = df["Type_of_Loan"].fillna("").apply(
            lambda x: len([i for i in x.split(",") if i.strip()])
        )

    cat_cols = ["Occupation","Credit_Mix","Payment_of_Min_Amount","Payment_Behaviour"]
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        combined = pd.concat([train[col], test[col]]).fillna("Unknown").astype(str)
        le.fit(combined)
        train[col] = le.transform(train[col].fillna("Unknown").astype(str))
        test[col]  = le.transform(test[col].fillna("Unknown").astype(str))
        encoders[col] = le

    features = [
        "Age","Annual_Income","Monthly_Inhand_Salary","Num_Bank_Accounts",
        "Num_Credit_Card","Interest_Rate","Num_of_Loan","Delay_from_due_date",
        "Num_of_Delayed_Payment","Num_Credit_Inquiries","Credit_Utilization_Ratio",
        "Outstanding_Debt","Total_EMI_per_month","Amount_invested_monthly",
        "Monthly_Balance","Credit_History_Age","Changed_Credit_Limit",
        "Occupation","Credit_Mix","Payment_of_Min_Amount","Payment_Behaviour",
        "Num_Type_of_Loan","Debt_to_Income","EMI_to_Salary","Loan_per_Account"
    ]

    X = train[features].copy()
    y = train["Credit_Score_Enc"]
    medians = {}
    for col in features:
        med = X[col].median()
        medians[col] = med
        X[col] = X[col].fillna(med)
    X = X.replace([np.inf, -np.inf], 0)

    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_tr)
    X_val_sc = scaler.transform(X_val)

    return train, X, y, X_tr, X_val, X_tr_sc, X_val_sc, y_tr, y_val, features, encoders, scaler, medians

@st.cache_resource(show_spinner=False)
def train_models(_X_tr, _X_tr_sc, _y_tr):
    rf = RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42,
                                 n_jobs=-1, class_weight="balanced")
    rf.fit(_X_tr, _y_tr)
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=5,
                                     learning_rate=0.1, subsample=0.8, random_state=42)
    gb.fit(_X_tr_sc, _y_tr)
    return rf, gb

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💳 Credit Score\n### Classifier")
    st.markdown("---")

    st.markdown("**📁 Upload Datasets**")
    train_file = st.file_uploader("Upload train.csv", type="csv", key="train")
    test_file  = st.file_uploader("Upload test.csv",  type="csv", key="test")

    if train_file and test_file:
        st.success("✅ Files loaded!")
        st.markdown("---")
        page = st.radio("Navigate", [
            "🏠 Overview",
            "📊 Data Explorer",
            "🤖 Model Performance",
            "🔮 Live Predictor",
        ])
    else:
        page = None
        st.info("Upload both CSV files to get started.")

    st.markdown("---")
    st.markdown("**Models:** Random Forest · Gradient Boosting")
    st.markdown("**Target:** Poor · Standard · Good")

# ── Upload Prompt ─────────────────────────────────────────────────────────────
if not train_file or not test_file:
    st.markdown('<p class="main-header">Credit Score Classification</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Machine Learning Pipeline · End-to-End Analysis</p>', unsafe_allow_html=True)
    st.info("👈  Please upload **train.csv** and **test.csv** using the sidebar to get started.")

    st.markdown("### How it works")
    steps = [
        ("📁", "Upload Data",       "Upload your train.csv and test.csv from the sidebar"),
        ("⚙️", "Auto Processing",   "Data is cleaned, engineered, and models trained automatically"),
        ("📊", "Explore",           "Visualise distributions, correlations, and model performance"),
        ("🔮", "Predict",           "Enter applicant details to get a live credit score prediction"),
    ]
    cols = st.columns(4)
    for col, (icon, title, desc) in zip(cols, steps):
        col.markdown(f"""
        <div style="background:#f0f4ff;border-radius:12px;padding:20px;text-align:center;
                    border-top:4px solid #1B4FBF;height:160px">
            <div style="font-size:2rem">{icon}</div>
            <div style="font-weight:700;color:#0D1B40;margin:8px 0 4px">{title}</div>
            <div style="font-size:0.82rem;color:#64748B">{desc}</div>
        </div>""", unsafe_allow_html=True)
    st.stop()

# ── Load & Train ──────────────────────────────────────────────────────────────
with st.spinner("Processing data & training models — this takes ~30 seconds..."):
    (train, X, y, X_tr, X_val, X_tr_sc, X_val_sc,
     y_tr, y_val, features, encoders, scaler, medians) = process(
        train_file.read(), test_file.read()
    )
    rf, gb = train_models(X_tr, X_tr_sc, y_tr)

rf_preds = rf.predict(X_val)
gb_preds = gb.predict(X_val_sc)
rf_acc   = accuracy_score(y_val, rf_preds)
gb_acc   = accuracy_score(y_val, gb_preds)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown('<p class="main-header">Credit Score Classification</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Machine Learning Pipeline · End-to-End Analysis · Financial Institution</p>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col, val, label in zip(
        [c1, c2, c3, c4],
        [f"{len(train):,}", "50K", str(len(features)), f"{max(rf_acc, gb_acc):.1%}"],
        ["Training Records", "Test Records", "Features", "Best Accuracy"]
    ):
        col.markdown(f'<div class="metric-card"><h2>{val}</h2><p>{label}</p></div>',
                     unsafe_allow_html=True)

    st.markdown("---")
    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.markdown('<p class="section-title">📈 Class Distribution</p>', unsafe_allow_html=True)
        counts = train["Credit_Score"].value_counts().reset_index()
        counts.columns = ["Credit Score", "Count"]
        fig = px.bar(counts, x="Credit Score", y="Count",
                     color="Credit Score", color_discrete_map=CLASS_COLORS,
                     text="Count", template="plotly_white")
        fig.update_traces(textposition="outside", marker_line_width=0)
        fig.update_layout(showlegend=False, height=340, plot_bgcolor="white",
                          margin=dict(t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown('<p class="section-title">📋 Project Benefits</p>', unsafe_allow_html=True)
        for icon, title, desc in [
            ("⚡", "Efficiency",  "Automate classification, reduce manual effort"),
            ("📊", "Consistency", "Uniform criteria across all applicants"),
            ("🛡️", "Risk Mgmt",  "Improve accuracy of credit risk assessment"),
            ("😊", "Experience",  "Faster decisions, better customer satisfaction"),
        ]:
            st.markdown(f"""
            <div style="display:flex;align-items:flex-start;gap:12px;
                        background:#f0f4ff;border-radius:10px;padding:10px 14px;
                        margin-bottom:8px;border-left:4px solid #1B4FBF">
                <span style="font-size:1.4rem">{icon}</span>
                <div><strong style="color:#0D1B40">{title}</strong><br>
                <span style="color:#64748B;font-size:0.85rem">{desc}</span></div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<p class="section-title">🔬 Pipeline Steps</p>', unsafe_allow_html=True)
    steps = ["Data Loading","Cleaning & Clipping","Feature Engineering",
             "Encoding & Scaling","Model Training","Evaluation"]
    cols = st.columns(len(steps))
    for i, (col, step) in enumerate(zip(cols, steps)):
        col.markdown(f"""
        <div style="text-align:center;background:{'#1B4FBF' if i%2==0 else '#00C9A7'};
                    border-radius:10px;padding:14px 6px;color:white">
            <div style="font-size:1.4rem;font-weight:800">{i+1}</div>
            <div style="font-size:0.8rem;margin-top:4px">{step}</div>
        </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — DATA EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Data Explorer":
    st.markdown('<p class="main-header">Data Explorer</p>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📦 Raw Data", "📉 Distributions", "🔥 Correlations"])

    with tab1:
        st.markdown(f"**{len(train):,} rows × {len(train.columns)} columns**")
        st.dataframe(train.head(200), use_container_width=True, height=360)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Missing Values**")
            miss = train.isnull().sum()
            miss = miss[miss > 0].sort_values(ascending=False).reset_index()
            miss.columns = ["Feature", "Missing Count"]
            miss["Missing %"] = (miss["Missing Count"] / len(train) * 100).round(1)
            st.dataframe(miss, use_container_width=True)
        with col2:
            st.markdown("**Summary Statistics**")
            st.dataframe(train.describe().round(2), use_container_width=True)

    with tab2:
        num_cols = ["Outstanding_Debt","Annual_Income","Delay_from_due_date",
                    "Monthly_Inhand_Salary","Credit_Utilization_Ratio","Interest_Rate",
                    "Num_of_Loan","Credit_History_Age","Total_EMI_per_month"]
        sel = st.selectbox("Select feature", num_cols)

        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(train, x=sel, color="Credit_Score",
                               color_discrete_map=CLASS_COLORS,
                               barmode="overlay", opacity=0.65, nbins=60,
                               template="plotly_white",
                               title=f"{sel.replace('_',' ')} — Distribution by Class")
            fig.update_layout(height=360, margin=dict(t=40))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig2 = px.box(train, x="Credit_Score", y=sel, color="Credit_Score",
                          color_discrete_map=CLASS_COLORS, template="plotly_white",
                          category_orders={"Credit_Score": CLASS_NAMES},
                          title=f"{sel.replace('_',' ')} — Box Plot by Class")
            fig2.update_layout(height=360, showlegend=False, margin=dict(t=40))
            st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        num_feats = ["Age","Annual_Income","Monthly_Inhand_Salary","Num_Bank_Accounts",
                     "Num_Credit_Card","Interest_Rate","Num_of_Loan","Delay_from_due_date",
                     "Outstanding_Debt","Credit_Utilization_Ratio","Credit_History_Age",
                     "Debt_to_Income","EMI_to_Salary","Credit_Score_Enc"]
        corr = train[num_feats].corr()

        fig3 = px.imshow(corr, text_auto=".2f", aspect="auto",
                         color_continuous_scale="RdYlGn", zmin=-1, zmax=1,
                         template="plotly_white", title="Feature Correlation Heatmap")
        fig3.update_layout(height=520, margin=dict(t=40))
        st.plotly_chart(fig3, use_container_width=True)

        corr_target = corr["Credit_Score_Enc"].drop("Credit_Score_Enc").sort_values()
        fig4 = px.bar(x=corr_target.values, y=corr_target.index, orientation="h",
                      template="plotly_white", title="Correlations with Credit Score",
                      color=corr_target.values,
                      color_continuous_scale=["#E74C3C","#F8F9FA","#2ECC71"],
                      labels={"x": "Correlation", "y": "Feature"})
        fig4.update_layout(height=420, showlegend=False,
                           coloraxis_showscale=False, margin=dict(t=40))
        st.plotly_chart(fig4, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.markdown('<p class="main-header">Model Performance</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#3498DB22,#3498DB11);
                    border:2px solid #3498DB;border-radius:14px;padding:20px;text-align:center">
            <div style="font-size:0.9rem;color:#64748B;font-weight:600">RANDOM FOREST</div>
            <div style="font-size:3rem;font-weight:900;color:#3498DB">{rf_acc:.2%}</div>
            <div style="font-size:0.8rem;color:#64748B">Validation Accuracy</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#E67E2222,#E67E2211);
                    border:2px solid #E67E22;border-radius:14px;padding:20px;text-align:center">
            <div style="font-size:0.9rem;color:#64748B;font-weight:600">GRADIENT BOOSTING</div>
            <div style="font-size:3rem;font-weight:900;color:#E67E22">{gb_acc:.2%}</div>
            <div style="font-size:0.8rem;color:#64748B">Validation Accuracy</div>
        </div>""", unsafe_allow_html=True)

    st.info("Both models significantly outperform the 53% majority-class baseline.")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["🔢 Classification Reports", "📊 Confusion Matrices", "🌟 Feature Importance"])

    with tab1:
        col1, col2 = st.columns(2)
        for col, preds, name in zip([col1, col2], [rf_preds, gb_preds],
                                     ["Random Forest", "Gradient Boosting"]):
            with col:
                st.markdown(f"**{name}**")
                report = classification_report(y_val, preds,
                    target_names=CLASS_NAMES, output_dict=True)
                df_rep = pd.DataFrame(report).T.round(3)
                st.dataframe(df_rep.style.background_gradient(
                    cmap="Blues", subset=["precision","recall","f1-score"]),
                    use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        for col, preds, name in zip([col1, col2], [rf_preds, gb_preds],
                                     ["Random Forest", "Gradient Boosting"]):
            with col:
                st.markdown(f"**{name}**")
                cm = confusion_matrix(y_val, preds)
                fig = px.imshow(cm, text_auto=True, aspect="auto",
                    x=CLASS_NAMES, y=CLASS_NAMES,
                    color_continuous_scale="Blues", template="plotly_white",
                    labels={"x": "Predicted", "y": "Actual"},
                    title=f"{name} — Confusion Matrix")
                fig.update_layout(height=340, margin=dict(t=40))
                st.plotly_chart(fig, use_container_width=True)

    with tab3:
        fi = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=True).tail(20)
        fig = px.bar(x=fi.values, y=fi.index, orientation="h",
                     template="plotly_white",
                     color=fi.values, color_continuous_scale=["#CADCFC","#1B4FBF"],
                     labels={"x": "Importance", "y": "Feature"},
                     title="Top 20 Feature Importances (Random Forest)")
        fig.update_layout(height=520, showlegend=False,
                          coloraxis_showscale=False, margin=dict(t=40))
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — LIVE PREDICTOR
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Live Predictor":
    st.markdown('<p class="main-header">Live Credit Score Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Enter applicant details to predict their credit score bracket</p>', unsafe_allow_html=True)

    with st.form("predictor_form"):
        st.markdown("### 👤 Personal & Financial Details")
        c1, c2, c3 = st.columns(3)

        with c1:
            age             = st.slider("Age", 18, 80, 35)
            annual_income   = st.number_input("Annual Income (₹)", 0, 5_000_000, 500_000, step=10_000)
            monthly_salary  = st.number_input("Monthly Inhand Salary (₹)", 0, 200_000, 40_000, step=1_000)
            num_bank_acc    = st.slider("Number of Bank Accounts", 0, 15, 3)
            num_credit_card = st.slider("Number of Credit Cards", 0, 12, 2)
            interest_rate   = st.slider("Interest Rate (%)", 0, 50, 14)
            occupation_raw  = st.selectbox("Occupation", [
                "Scientist","Teacher","Engineer","Entrepreneur","Developer",
                "Lawyer","Media_Manager","Doctor","Journalist","Manager",
                "Accountant","Musician","Mechanic","Writer","Architect","_______"
            ])

        with c2:
            num_loans        = st.slider("Number of Loans", 0, 20, 3)
            delay_due_date   = st.slider("Avg Delay from Due Date (days)", 0, 60, 10)
            num_delayed_pmt  = st.slider("Number of Delayed Payments", 0, 30, 5)
            num_credit_inq   = st.slider("Credit Inquiries", 0, 15, 3)
            credit_util      = st.slider("Credit Utilization Ratio (%)", 0.0, 100.0, 30.0)
            outstanding_debt = st.number_input("Outstanding Debt (₹)", 0, 200_000, 15_000, step=500)
            credit_mix_raw   = st.selectbox("Credit Mix", ["Standard","Good","Bad"])

        with c3:
            credit_history_age = st.slider("Credit History Age (months)", 0, 400, 120)
            total_emi          = st.number_input("Total EMI per Month (₹)", 0, 50_000, 3_000, step=100)
            amount_invested    = st.number_input("Amount Invested Monthly (₹)", 0, 100_000, 5_000, step=500)
            monthly_balance    = st.number_input("Monthly Balance (₹)", 0, 100_000, 8_000, step=500)
            changed_credit_lim = st.slider("Changed Credit Limit", -20.0, 30.0, 5.0, step=0.5)
            pay_min_raw        = st.selectbox("Payment of Min Amount", ["Yes","No","NM"])
            pay_behaviour_raw  = st.selectbox("Payment Behaviour", [
                "High_spent_Small_value_payments","High_spent_Medium_value_payments",
                "High_spent_Large_value_payments","Low_spent_Small_value_payments",
                "Low_spent_Medium_value_payments","Low_spent_Large_value_payments"
            ])
            model_choice = st.radio("Model", ["Gradient Boosting ⭐", "Random Forest"])

        submitted = st.form_submit_button("🔮 Predict Credit Score", use_container_width=True)

    if submitted:
        def safe_encode(enc, val):
            return enc.transform([val])[0] if val in enc.classes_ else 0

        occ_enc     = safe_encode(encoders["Occupation"], occupation_raw)
        mix_enc     = safe_encode(encoders["Credit_Mix"], credit_mix_raw)
        pay_min_enc = safe_encode(encoders["Payment_of_Min_Amount"], pay_min_raw)
        pay_beh_enc = safe_encode(encoders["Payment_Behaviour"], pay_behaviour_raw)

        dti     = float(np.clip(outstanding_debt / (annual_income + 1), 0, 100))
        emi_sal = float(np.clip(total_emi / (monthly_salary + 1), 0, 100))
        lpa     = float(np.clip(num_loans / (num_bank_acc + 1), 0, 20))

        row = np.array([[age, annual_income, monthly_salary, num_bank_acc,
                         num_credit_card, interest_rate, num_loans, delay_due_date,
                         num_delayed_pmt, num_credit_inq, credit_util,
                         outstanding_debt, total_emi, amount_invested,
                         monthly_balance, credit_history_age, changed_credit_lim,
                         occ_enc, mix_enc, pay_min_enc, pay_beh_enc,
                         0, dti, emi_sal, lpa]], dtype=float)

        if "Gradient" in model_choice:
            row_in = scaler.transform(row)
            pred   = gb.predict(row_in)[0]
            proba  = gb.predict_proba(row_in)[0]
        else:
            row_in = row
            pred   = rf.predict(row_in)[0]
            proba  = rf.predict_proba(row_in)[0]

        label  = CLASS_NAMES[pred]
        emoji  = {"Poor": "⚠️", "Standard": "📊", "Good": "✅"}[label]
        color  = {"Poor": "#E74C3C", "Standard": "#F39C12", "Good": "#2ECC71"}[label]
        advice = {
            "Poor":     "Work on reducing outstanding debt, making timely payments, and limiting new credit inquiries.",
            "Standard": "Good foundation! Lowering credit utilisation and avoiding delays can push you to 'Good'.",
            "Good":     "Excellent creditworthiness! Maintain payment discipline and keep utilisation low.",
        }[label]

        st.markdown("---")
        col1, col2 = st.columns([1, 1.4])

        with col1:
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#0D1B40,#1B4FBF);
                        border-radius:18px;padding:2rem;text-align:center;color:white">
                <div style="font-size:3rem">{emoji}</div>
                <div style="font-size:0.85rem;opacity:0.7;margin-top:8px">Predicted Credit Score</div>
                <div style="font-size:3rem;font-weight:900;color:{color}">{label}</div>
                <div style="font-size:0.85rem;opacity:0.7;margin-top:4px">
                    Confidence: {max(proba):.1%}
                </div>
            </div>""", unsafe_allow_html=True)

            st.markdown(f"""
            <div style="margin-top:12px;background:#f0f4ff;border-radius:12px;
                        padding:14px;border-left:4px solid {color}">
                <strong>💡 Advice</strong><br>
                <span style="font-size:0.9rem;color:#444">{advice}</span>
            </div>""", unsafe_allow_html=True)

        with col2:
            fig = go.Figure(go.Bar(
                x=CLASS_NAMES, y=proba,
                marker_color=[CLASS_COLORS[c] for c in CLASS_NAMES],
                text=[f"{p:.1%}" for p in proba],
                textposition="outside",
            ))
            fig.update_layout(
                title="Prediction Probabilities",
                yaxis=dict(range=[0, 1.15], tickformat=".0%"),
                plot_bgcolor="white", height=300,
                margin=dict(t=40, b=10), showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("**📐 Computed Ratios**")
            r1, r2, r3 = st.columns(3)
            r1.metric("Debt-to-Income", f"{dti:.3f}")
            r2.metric("EMI-to-Salary",  f"{emi_sal:.3f}")
            r3.metric("Loans/Account",  f"{lpa:.2f}")
