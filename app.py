"""Run with: python -m streamlit run app.py."""
import pandas as pd
import streamlit as st
from loan_model import FEATURES, train_and_evaluate

st.set_page_config(page_title="Loan Status Classification Demo", page_icon="📊")
st.title("Loan Status Classification Demo")
st.info(
    "Educational portfolio demo. Use fictional values only. "
    "This model predicts dataset codes, not real loan eligibility or approval."
)


@st.cache_resource
def load_demo():
    return train_and_evaluate()


try:
    model, report = load_demo()
except (OSError, ValueError) as exc:
    st.error(f"Could not load the demo dataset: {exc}")
    st.stop()

with st.form("demo"):
    income = st.number_input("Annual income (dataset units)", min_value=8000,
                            max_value=7200766, value=50000, step=1000)
    amount = st.number_input("Loan amount (dataset units)", min_value=500,
                            max_value=35000, value=10000, step=500)
    history = st.slider("Credit history (years)", 2, 30, 5)
    score = st.slider("Credit score", 390, 850, 640)
    intent = st.selectbox("Loan intent", [
        "PERSONAL", "DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "VENTURE"
    ])
    prior = st.selectbox("Previous default on file", ["No", "Yes"])
    submit = st.form_submit_button("Predict dataset label")

if submit:
    example = pd.DataFrame([dict(zip(FEATURES, [income, amount, history, score, intent, prior]))])
    prediction = int(model.predict(example)[0])
    st.success(f"Predicted dataset label: {prediction}")

with st.expander("See held-out evaluation"):
    st.caption(
        f"{report['train_rows']:,} training rows and {report['test_rows']:,} held-out rows "
        "after input/label deduplication. Identical model input profiles stay in the same split."
    )
    table = pd.DataFrame(report["metrics"]).T.drop(columns="confusion_matrix").astype(float)
    table.index = ["Majority baseline", "Logistic regression"]
    st.dataframe(table.round(3))
    st.caption("See the README for metric definitions and limitations.")
