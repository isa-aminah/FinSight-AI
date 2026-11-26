
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from modules.ai_assistant import answer_question


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="FinSight AI | Financial Intelligence",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #080F1C;
    color: #E8F1FC;
}

[data-testid="stSidebar"] {
    background-color: #101B2D;
}

[data-testid="stMetric"] {
    background-color: #13243A;
    border: 1px solid #223B55;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #A9BED4;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF;
}

h1, h2, h3 {
    color: #EAF5FF !important;
}

p, label {
    color: #C5D5E6;
}

div.stButton > button {
    background-color: #087E91;
    color: white;
    border-radius: 8px;
    border: none;
}

div.stButton > button:hover {
    background-color: #0A9DB0;
    color: white;
}

[data-testid="stDataFrame"] {
    border: 1px solid #223B55;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. FILE PATHS
# ==================================================

DATA_PATH = Path("data/transactions.csv")
PROCESSED_PATH = Path("data/processed_transactions.csv")
RESULT_PATH = Path("data/anomaly_results.csv")


# ==================================================
# 4. LOAD DATA
# ==================================================

@st.cache_data
def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "transactions.csv is missing."
        )

    if not PROCESSED_PATH.exists():
        raise FileNotFoundError(
            "processed_transactions.csv is missing."
        )

    if not RESULT_PATH.exists():
        raise FileNotFoundError(
            "anomaly_results.csv is missing."
        )

    transactions = pd.read_csv(DATA_PATH)

    processed = pd.read_csv(PROCESSED_PATH)

    results = pd.read_csv(RESULT_PATH)

    return transactions, processed, results


try:
    transactions, processed, results = load_data()

except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# ==================================================
# 5. PREPARE DATA
# ==================================================

transactions["transaction_date"] = pd.to_datetime(
    transactions["transaction_date"],
    errors="coerce"
)

results["transaction_date"] = pd.to_datetime(
    results["transaction_date"],
    errors="coerce"
)

results["risk_score"] = pd.to_numeric(
    results["risk_score"],
    errors="coerce"
)

results["amount"] = pd.to_numeric(
    results["amount"],
    errors="coerce"
)

results["predicted_label"] = pd.to_numeric(
    results["predicted_label"],
    errors="coerce"
).fillna(0).astype(int)

transactions["amount"] = pd.to_numeric(
    transactions["amount"],
    errors="coerce"
)

transactions["true_label"] = pd.to_numeric(
    transactions["true_label"],
    errors="coerce"
).fillna(0).astype(int)


# ==================================================
# 6. SIDEBAR
# ==================================================

st.sidebar.markdown("# 💠 FinSight AI")

st.sidebar.caption(
    "Intelligent Financial Transaction Analysis"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Fraud Monitoring",
        "Financial Analytics",
        "AI Insights Assistant",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### System Information")

st.sidebar.success("Dataset loaded")

st.sidebar.info("Isolation Forest results available")

st.sidebar.caption(
    f"Total dataset records: {len(transactions):,}"
)

st.sidebar.caption(
    f"Model-tested records: {len(results):,}"
)

st.sidebar.caption(
    "FinSight AI | Prototype v1.0"
)


# ==================================================
# 7. COMMON METRICS
# ==================================================

total_transactions = len(transactions)

total_amount = transactions["amount"].sum()

average_amount = transactions["amount"].mean()

suspicious_count = (
    results["predicted_label"] == 1
).sum()

normal_count = (
    results["predicted_label"] == 0
).sum()

suspicious_percentage = (
    suspicious_count / len(results) * 100
    if len(results) else 0
)


def format_inr(value):

    return f"₹{value:,.2f}"


# ==================================================
# 8. PAGE: OVERVIEW
# ==================================================

if page == "Overview":

    st.title("Financial Intelligence Overview")

    st.caption(
        "Real-time-style financial monitoring "
        "using the generated transaction dataset."
    )

    st.divider()

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        f"{total_transactions:,}"
    )

    col2.metric(
        "Total Transaction Value",
        format_inr(total_amount)
    )

    col3.metric(
        "Suspicious Predictions",
        f"{suspicious_count:,}"
    )

    col4.metric(
        "Average Transaction",
        format_inr(average_amount)
    )

    st.divider()

    # TRANSACTION DISTRIBUTION

    left, right = st.columns(2)

    with left:

        st.subheader("Transaction Categories")

        category_data = (
            transactions.groupby("merchant_category")
            ["amount"]
            .sum()
            .reset_index()
            .sort_values("amount", ascending=False)
        )

        fig = px.pie(
            category_data,
            names="merchant_category",
            values="amount",
            hole=0.55,
            title="Transaction Value by Category"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Normal vs Suspicious")

        status_data = pd.DataFrame({
            "Status": ["Normal", "Suspicious"],
            "Count": [normal_count, suspicious_count]
        })

        fig = px.bar(
            status_data,
            x="Status",
            y="Count",
            color="Status",
            color_discrete_map={
                "Normal": "#16B58A",
                "Suspicious": "#EF596F"
            },
            title="Model-Tested Transactions"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

    # TRANSACTION TREND

    st.subheader("Transaction Activity Over Time")

    daily = (
        transactions.dropna(subset=["transaction_date"])
        .assign(
            date=lambda x: x["transaction_date"].dt.date
        )
        .groupby("date")
        .agg(
            transaction_count=("transaction_id", "count"),
            total_amount=("amount", "sum")
        )
        .reset_index()
    )

    fig = px.line(
        daily,
        x="date",
        y="transaction_count",
        title="Daily Transaction Volume",
        markers=True
    )

    fig.update_traces(
        line=dict(color="#18B9D1", width=3)
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Note: Suspicious transaction counts represent "
        "Isolation Forest predictions on the 20% test set, "
        "not confirmed fraud."
    )


# ==================================================
# 9. PAGE: FRAUD MONITORING
# ==================================================

elif page == "Fraud Monitoring":

    st.title("Suspicious Transaction Monitoring")

    st.caption(
        "Investigate transactions flagged by the "
        "Isolation Forest anomaly detection model."
    )

    suspicious = results[
        results["predicted_label"] == 1
    ].copy()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Suspicious Transactions",
        len(suspicious)
    )

    c2.metric(
        "Model-Tested Transactions",
        len(results)
    )

    c3.metric(
        "Suspicious Rate",
        f"{suspicious_percentage:.2f}%"
    )

    st.divider()

    # FILTERS

    st.subheader("Transaction Filters")

    f1, f2, f3 = st.columns(3)

    with f1:
        selected_location = st.selectbox(
            "Location",
            ["All"] + sorted(
                suspicious["location"].dropna().unique().tolist()
            )
        )

    with f2:
        selected_category = st.selectbox(
            "Merchant Category",
            ["All"] + sorted(
                suspicious["merchant_category"].dropna().unique().tolist()
            )
        )

    with f3:
        min_risk = st.slider(
            "Minimum Risk Score",
            min_value=0,
            max_value=100,
            value=0
        )

    filtered = suspicious.copy()

    if selected_location != "All":
        filtered = filtered[
            filtered["location"] == selected_location
        ]

    if selected_category != "All":
        filtered = filtered[
            filtered["merchant_category"] == selected_category
        ]

    filtered = filtered[
        filtered["risk_score"] >= min_risk
    ]

    st.subheader("Flagged Transactions")

    display_columns = [
        "transaction_id",
        "amount",
        "merchant_category",
        "location",
        "payment_method",
        "risk_score",
        "risk_category",
        "prediction_status"
    ]

    st.dataframe(
        filtered[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Suspicious Transactions CSV",
        data=filtered.to_csv(index=False),
        file_name="suspicious_transactions.csv",
        mime="text/csv"
    )

    st.divider()

    st.subheader("Transaction Investigation")

    if not suspicious.empty:

        selected_id = st.selectbox(
            "Select a suspicious transaction",
            suspicious["transaction_id"].tolist()
        )

        selected = suspicious[
            suspicious["transaction_id"] == selected_id
        ].iloc[0]

        a, b, c = st.columns(3)

        a.metric(
            "Transaction Amount",
            format_inr(selected["amount"])
        )

        b.metric(
            "Relative Risk Score",
            f"{selected['risk_score']:.2f}/100"
        )

        c.metric(
            "Risk Category",
            str(selected["risk_category"])
        )

        st.write(
            f"**Location:** {selected['location']}"
        )

        st.write(
            f"**Payment method:** {selected['payment_method']}"
        )

        st.write(
            f"**Transaction type:** {selected['transaction_type']}"
        )

        st.write(
            f"**International:** "
            f"{'Yes' if selected['is_international'] else 'No'}"
        )

        st.warning(
            "This transaction was flagged as anomalous "
            "by the model. Further investigation is required "
            "before determining whether fraud occurred."
        )

    else:

        st.info("No suspicious transactions match these filters.")


# ==================================================
# 10. PAGE: FINANCIAL ANALYTICS
# ==================================================

elif page == "Financial Analytics":

    st.title("Financial Analytics")

    st.caption(
        "Explore transaction patterns and financial activity."
    )

    # CATEGORY ANALYSIS

    category = (
        transactions.groupby("merchant_category")
        .agg(
            total_amount=("amount", "sum"),
            transaction_count=("amount", "count"),
            average_amount=("amount", "mean")
        )
        .reset_index()
        .sort_values("total_amount", ascending=False)
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Spending by Category")

        fig = px.bar(
            category,
            x="merchant_category",
            y="total_amount",
            title="Total Value by Category",
            color="total_amount"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Category",
            yaxis_title="Transaction Value (INR)"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Payment Method Distribution")

        payment = (
            transactions["payment_method"]
            .value_counts()
            .reset_index()
        )

        payment.columns = ["payment_method", "count"]

        fig = px.pie(
            payment,
            names="payment_method",
            values="count",
            hole=0.5
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # LOCATION ANALYSIS

    st.subheader("Transaction Activity by Location")

    location_data = (
        transactions.groupby("location")
        .agg(
            transaction_count=("transaction_id", "count"),
            total_amount=("amount", "sum")
        )
        .reset_index()
        .sort_values("total_amount", ascending=False)
    )

    fig = px.bar(
        location_data,
        x="location",
        y="total_amount",
        color="transaction_count",
        title="Location-wise Financial Activity"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Category Statistics")

    st.dataframe(
        category.style.format({
            "total_amount": "₹{:,.2f}",
            "average_amount": "₹{:,.2f}"
        }),
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# 11. PAGE: AI INSIGHTS ASSISTANT
# ==================================================

elif page == "AI Insights Assistant":

    st.title("FinSight AI Assistant")

    st.caption(
        "Ask questions about your financial transaction data."
    )

    st.info(
        "This prototype uses a rule-based analytical assistant. "
        "Its responses are calculated from your dataset."
    )

    # CHAT HISTORY

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # DISPLAY OLD MESSAGES

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # QUESTION INPUT

    question = st.chat_input(
        "Ask about transactions, risk, spending or fraud..."
    )

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                response = answer_question(
                    question,
                    transactions,
                    results
                )

            except Exception as error:

                response = (
                    f"Unable to process the question: {error}"
                )

            st.markdown(response)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response
        })

    if st.button("Clear Chat History"):

        st.session_state.chat_history = []

        st.rerun()

    st.divider()

    st.subheader("Suggested Questions")

    suggestions = [
        "Give me a financial summary",
        "How many suspicious transactions were detected?",
        "Which category has the highest spending?",
        "Show me the top suspicious transactions",
        "What is the highest transaction?"
    ]

    for suggestion in suggestions:

        st.markdown(f"- {suggestion}")


# ==================================================
# 12. PAGE: MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.title("Machine Learning Model Performance")

    st.caption(
        "Isolation Forest evaluation against synthetic "
        "ground-truth labels."
    )

    y_true = results["true_label"].astype(int)

    y_pred = results["predicted_label"].astype(int)

    scores = results["anomaly_score"]

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    auc = roc_auc_score(
        y_true,
        scores
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Precision", f"{precision:.3f}")

    c2.metric("Recall", f"{recall:.3f}")

    c3.metric("F1 Score", f"{f1:.3f}")

    c4.metric("ROC-AUC", f"{auc:.3f}")

    st.divider()

    # CONFUSION MATRIX

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Predicted Normal", "Predicted Anomaly"],
        y=["Actual Normal", "Actual Anomaly"],
        color_continuous_scale="Blues",
        title="Isolation Forest Classification Results"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # METRIC EXPLANATIONS

    st.subheader("Metric Interpretation")

    st.write(
        f"**Precision:** {precision:.3f} – "
        "Proportion of flagged transactions that "
        "were actually labelled unusual."
    )

    st.write(
        f"**Recall:** {recall:.3f} – "
        "Proportion of unusual transactions "
        "identified by the model."
    )

    st.write(
        f"**F1 Score:** {f1:.3f} – "
        "Harmonic mean of precision and recall."
    )

    st.write(
        f"**ROC-AUC:** {auc:.3f} – "
        "Ability of anomaly scores to rank unusual "
        "transactions above normal transactions."
    )

    st.info(
        "These evaluation metrics use synthetic labels. "
        "They demonstrate controlled prototype testing "
        "and should not be interpreted as real-world "
        "banking fraud detection performance."
    )


# ==================================================
# 13. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#7F9BB5;">
        <p>FinSight AI | Intelligent Financial Transaction Analysis</p>
        <p>Python · Streamlit · Pandas · Scikit-learn · Plotly</p>
        <p>Academic Prototype | Version 1.0</p>
    </div>
    """,
    unsafe_allow_html=True
)
