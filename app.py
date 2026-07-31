import streamlit as st
import pandas as pd
import joblib

# ---- PAGE CONFIG ----
st.set_page_config(page_title="Fraud Detector", page_icon="💳", layout="centered")

# ---- LOAD MODEL & SCALER ----
model = joblib.load("notebook/fraud_model.pkl")
scaler = joblib.load("notebook/scaler.pkl")

# ---- LOAD DATASET (for random sample feature) ----
try:
    dataset = pd.read_csv("notebook/creditcard.csv")
    dataset_loaded = True
except FileNotFoundError:
    dataset_loaded = False

# ---- CUSTOM CSS ----
st.markdown("""
    <style>
    .title-text {
        font-size: 38px;
        font-weight: 800;
        color: #00cc99;
        text-align: center;
        margin-bottom: 0px;
    }
    .subtitle-text {
        font-size: 16px;
        color: #aaaaaa;
        text-align: center;
        margin-bottom: 25px;
        max-width: 600px;
        margin-left: auto;
        margin-right: auto;
    }
    div.stButton > button {
        background-color: #00cc99;
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 10px 24px;
        border: none;
        width: 100%;
    }
    div.stButton > button:hover {
        background-color: #00b386;
        color: white;
    }
    .result-box-legit {
        background-color: #1e3d2f;
        padding: 20px;
        border-radius: 10px;
        border-left: 6px solid #00cc99;
        font-size: 20px;
        color: #00ff99;
        margin-top: 15px;
    }
    .result-box-fraud {
        background-color: #3d1e1e;
        padding: 20px;
        border-radius: 10px;
        border-left: 6px solid #ff4b4b;
        font-size: 20px;
        color: #ff4b4b;
        margin-top: 15px;
    }
    </style>
""", unsafe_allow_html=True)

# ---- HEADER ----
st.markdown('<p class="title-text">💳 Credit Card Fraud Detector</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle-text">This tool predicts whether a transaction looks '
    '<b>normal</b> or <b>fraudulent</b>, based on patterns learned from thousands of '
    'past transactions using Machine Learning.</p>',
    unsafe_allow_html=True
)

with st.expander("ℹ️ How does this work? (click to read)"):
    st.write(
        "This model was trained on thousands of real past transactions — some genuine, "
        "some fraudulent. It learned the hidden differences between how a normal transaction "
        "looks versus a fraudulent one (things like unusual amount, unusual time, unusual pattern). "
        "\n\nGive it a new transaction's details below, and it will predict how likely it is to be fraud.\n\n"
        "**Note:** This is a demo/learning project. It does not connect to any real bank account "
        "and cannot check your actual card's transactions."
    )

st.divider()

# ---- SESSION STATE ----
if "hour_val" not in st.session_state:
    st.session_state.hour_val = 12
if "amount_val" not in st.session_state:
    st.session_state.amount_val = 500.0
for i in range(1, 29):
    if f"v{i}" not in st.session_state:
        st.session_state[f"v{i}"] = 0.0

# ---- RANDOM SAMPLE BUTTONS ----
st.subheader("Step 1: Load a Sample Transaction")
st.caption("Skip manual entry — load a real transaction example from the dataset.")

col_a, col_b = st.columns(2)

if dataset_loaded:
    with col_a:
        if st.button("🎲 Load Random Genuine Transaction"):
            sample = dataset[dataset["Class"] == 0].sample(1).iloc[0]
            st.session_state.hour_val = int((float(sample["Time"]) % 86400) // 3600)
            st.session_state.amount_val = float(sample["Amount"])
            for i in range(1, 29):
                st.session_state[f"v{i}"] = float(sample[f"V{i}"])
            st.session_state["_raw_time"] = float(sample["Time"])
            st.rerun()

    with col_b:
        if st.button("🎲 Load Random Fraud Transaction"):
            sample = dataset[dataset["Class"] == 1].sample(1).iloc[0]
            st.session_state.hour_val = int((float(sample["Time"]) % 86400) // 3600)
            st.session_state.amount_val = float(sample["Amount"])
            for i in range(1, 29):
                st.session_state[f"v{i}"] = float(sample[f"V{i}"])
            st.session_state["_raw_time"] = float(sample["Time"])
            st.rerun()

st.divider()

# ---- VISIBLE INPUTS ----
st.subheader("Step 2: Transaction Details")

hour = st.slider(
    "🕐 Time of transaction (hour of day)",
    min_value=0, max_value=23,
    value=st.session_state.hour_val,
    help="0 = Midnight, 12 = Noon, 23 = 11 PM"
)

amount = st.number_input(
    "💰 Amount (₹)",
    min_value=0.0,
    value=st.session_state.amount_val,
    step=100.0,
    format="%.2f"
)

# Convert hour back to "seconds" for the model (approx, using raw time if loaded from sample)
if "_raw_time" in st.session_state and st.session_state.hour_val == hour:
    time_seconds = st.session_state["_raw_time"]
else:
    time_seconds = hour * 3600.0

# ---- ADVANCED FEATURES ----
with st.expander("🔧 Advanced: Technical Features (V1–V28)"):
    st.caption(
        "These are anonymized/encoded values derived from real transaction data (encoded to "
        "protect customer privacy). You normally won't need to touch these manually — "
        "use the sample buttons above instead."
    )
    v_features = []
    cols = st.columns(4)
    for i in range(1, 29):
        with cols[i % 4]:
            val = st.number_input(f"V{i}", value=st.session_state[f"v{i}"], key=f"v{i}_input")
            v_features.append(val)

st.divider()

# ---- PREDICT ----
st.subheader("Step 3: Predict")
if st.button("🔍 Check This Transaction"):
    input_data = pd.DataFrame(
        [[time_seconds] + v_features + [amount]],
        columns=['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    )

    input_data[['Amount', 'Time']] = scaler.transform(input_data[['Amount', 'Time']])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.markdown(
            f'<div class="result-box-fraud">⚠️ <b>This transaction looks Fraudulent</b><br>'
            f'Fraud Probability: {probability:.2%}</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="result-box-legit">✅ <b>This transaction looks Genuine</b><br>'
            f'Fraud Probability: {probability:.2%}</div>',
            unsafe_allow_html=True
        )