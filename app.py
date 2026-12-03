import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ATM Anomaly Detection", page_icon="🏧")

# ---------- Load saved files ----------
@st.cache_resource
def load_files():
    model = joblib.load("iso_model.pkl")
    scaler = joblib.load("scaler.pkl")
    columns = joblib.load("columns.pkl")
    return model, scaler, columns

model, scaler, columns = load_files()

# ---------- UI ----------
st.title("🏧 ATM Transaction Anomaly Detection")
st.caption(
    "Isolation Forest (unsupervised). Result 'Suspicious' ka matlab hai ke "
    "transaction review ke liye flag hui, confirmed fraud nahi."
)

col1, col2 = st.columns(2)
with col1:
    amount = st.number_input("Amount (PKR)", min_value=0, max_value=100000, value=2500, step=100)
    hour = st.slider("Hour of day (0-23)", 0, 23, 14)
    card = st.selectbox("Card type", ["Credit", "Debit", "Prepaid"])
with col2:
    txn = st.selectbox("Transaction type", ["Withdrawal", "Deposit", "Balance Inquiry"])
    city = st.selectbox("City", ["Islamabad", "Karachi", "Lahore", "Peshawar"])

# ---------- Build the same features as training ----------
def build_row():
    row = {c: 0 for c in columns}
    row["Amount"] = amount
    row["Hour"] = hour
    row["Night"] = int(0 <= hour <= 5)
    for key in (f"Card_Type_{card}", f"Transaction_Type_{txn}", f"City_{city}"):
        if key in row:  # first category was dropped (drop_first=True), so it stays all zeros
            row[key] = 1
    return pd.DataFrame([row], columns=columns).astype(float)

if st.button("Check transaction", type="primary"):
    X_row = build_row()
    X_scaled = scaler.transform(X_row)
    pred = model.predict(X_scaled)[0]          # -1 = anomaly, 1 = normal
    score = model.decision_function(X_scaled)[0]

    if pred == -1:
        st.error("⚠️ SUSPICIOUS: flagged for review")
    else:
        st.success("✅ NORMAL transaction")

    st.metric("Anomaly score", f"{score:.4f}", help="Jitna kam (negative), utna zyada anomalous")
    st.progress(float(min(max((score + 0.05) / 0.25, 0.0), 1.0)))
    st.caption("Bar jitni bhari ho, transaction utni normal hai.")

with st.expander("About this project"):
    st.write(
        "- Dataset: synthetic ATM transactions (1000 rows, 100 ATMs, 4 cities)\n"
        "- Model: Isolation Forest, contamination = 2% (assumption)\n"
        "- Features: Amount, Hour, Night flag, Card type, Transaction type, City\n"
        "- Limitation: fraud labels nahi hain, is liye accuracy measure nahi ho sakti"
    )
