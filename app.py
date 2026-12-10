"""Streamlit dashboard for loan approval prediction."""
import plotly.express as px
import streamlit as st

from src.data_loader import load_data
from src.model import predict_application, train_and_evaluate

st.set_page_config(page_title="Loan Approval Prediction", page_icon="🏦", layout="wide")
st.title("🏦 Loan Approval Prediction")

try:
    df = load_data()
except FileNotFoundError:
    st.error("Run `python src/generate_data.py` first.")
    st.stop()

board, best_name, best, results = st.cache_resource(train_and_evaluate)(df)

k = st.columns(4)
k[0].metric("Applications", f"{len(df):,}")
k[1].metric("Approval Rate", f"{df['approved'].mean()*100:.1f}%")
k[2].metric("Best Model", best_name)
k[3].metric("ROC-AUC", f"{board.loc[0, 'roc_auc']:.3f}")

score, analytics, bench, queue = st.tabs(["Eligibility Scorer", "Analytics", "Model Benchmark", "Review Queue"])

with score:
    a, b = st.columns(2)
    sample = {
        "employment_type": a.selectbox("Employment Type", sorted(df["employment_type"].unique())),
        "loan_purpose": a.selectbox("Loan Purpose", sorted(df["loan_purpose"].unique())),
        "annual_income": a.number_input("Annual Income (₹)", 50000, 10000000, 600000),
        "loan_amount": a.number_input("Loan Amount (₹)", 10000, 20000000, 500000),
        "term_months": b.selectbox("Term (Months)", [12, 36, 60, 120, 240], index=2),
        "credit_score": b.slider("Credit Score", 300, 900, 700),
        "existing_emi": b.number_input("Existing Monthly EMI (₹)", 0, 500000, 5000),
        "years_employed": b.slider("Years Employed", 0, 40, 4),
    }
    prob, result = predict_application(best, sample)
    st.metric("Approval Probability", f"{prob}%", result, delta_color="off")

with analytics:
    for col in ["employment_type", "loan_purpose"]:
        g = df.groupby(col, as_index=False)["approved"].mean()
        st.plotly_chart(px.bar(g, x=col, y="approved", title=f"Approval Rate by {col}"))
    st.plotly_chart(px.box(df, x="approved", y="credit_score", title="Credit Score by Outcome"))

with bench:
    st.dataframe(board)

with queue:
    flagged = results[results["decision"] == "Manual Review"]
    st.write(f"**{len(flagged)}** applications need manual review")
    st.dataframe(flagged)
    st.download_button("Download CSV", flagged.to_csv(index=False), "review_queue.csv", "text/csv")
