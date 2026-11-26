
import pandas as pd
import re


# --------------------------------------------------
# 1. LOAD FINANCIAL DATA
# --------------------------------------------------

def load_financial_data():

    transactions = pd.read_csv(
        "data/transactions.csv"
    )

    results = pd.read_csv(
        "data/anomaly_results.csv"
    )

    return transactions, results


# --------------------------------------------------
# 2. FINANCIAL SUMMARY
# --------------------------------------------------

def get_financial_summary(transactions, results):

    total_transactions = len(transactions)

    total_amount = transactions["amount"].sum()

    average_amount = transactions["amount"].mean()

    suspicious_count = (
        results["predicted_label"] == 1
    ).sum()

    normal_count = (
        results["predicted_label"] == 0
    ).sum()

    international_count = (
        transactions["is_international"] == 1
    ).sum()

    summary = {
        "total_transactions": total_transactions,
        "total_amount": total_amount,
        "average_amount": average_amount,
        "suspicious_transactions": suspicious_count,
        "normal_test_transactions": normal_count,
        "international_transactions": international_count
    }

    return summary


# --------------------------------------------------
# 3. FORMAT CURRENCY
# --------------------------------------------------

def format_currency(amount):

    return f"₹{amount:,.2f}"


# --------------------------------------------------
# 4. TRANSACTION LOOKUP
# --------------------------------------------------

def lookup_transaction(question, transactions, results):

    match = re.search(
        r"TXN\d+",
        question.upper()
    )

    if not match:
        return None

    transaction_id = match.group()

    transaction = transactions[
        transactions["transaction_id"] == transaction_id
    ]

    if transaction.empty:
        return (
            f"Transaction {transaction_id} "
            "was not found in the dataset."
        )

    row = transaction.iloc[0]

    detected = results[
        results["transaction_id"] == transaction_id
    ]

    answer = (
        f"### Transaction: {transaction_id}\n\n"
        f"- Amount: {format_currency(row['amount'])}\n"
        f"- Category: {row['merchant_category']}\n"
        f"- Location: {row['location']}\n"
        f"- Payment method: {row['payment_method']}\n"
        f"- International: {'Yes' if row['is_international'] else 'No'}\n"
    )

    if detected.empty:
        answer += (
            "\n**Model status:** This transaction was "
            "not part of the model's test set, so no "
            "prediction is available."
        )
    else:
        prediction = detected.iloc[0]

        answer += (
            f"\n- Model status: **{prediction['prediction_status']}**\n"
            f"- Relative risk score: **{prediction['risk_score']:.2f}/100**\n"
            f"- Risk category: **{prediction['risk_category']}**\n"
        )

    return answer


# --------------------------------------------------
# 5. TOP SUSPICIOUS TRANSACTIONS
# --------------------------------------------------

def get_top_suspicious(results, limit=5):

    suspicious = results[
        results["predicted_label"] == 1
    ].sort_values(
        "risk_score",
        ascending=False
    ).head(limit)

    if suspicious.empty:
        return "No suspicious transactions were detected."

    display_columns = [
        "transaction_id",
        "amount",
        "location",
        "risk_score",
        "prediction_status"
    ]

    return suspicious[display_columns].to_markdown(
        index=False,
        floatfmt=".2f"
    )


# --------------------------------------------------
# 6. CATEGORY ANALYSIS
# --------------------------------------------------

def get_category_analysis(transactions):

    category_data = (
        transactions.groupby("merchant_category")["amount"]
        .agg(["sum", "count", "mean"])
        .sort_values("sum", ascending=False)
    )

    return category_data


# --------------------------------------------------
# 7. QUESTION ANSWERING ENGINE
# --------------------------------------------------

def answer_question(question, transactions, results):

    question = question.lower().strip()

    if not question:
        return "Please enter a question."

    # Transaction ID lookup
    transaction_answer = lookup_transaction(
        question,
        transactions,
        results
    )

    if transaction_answer is not None:
        return transaction_answer

    summary = get_financial_summary(
        transactions,
        results
    )

    # Total transactions
    if "how many" in question and "transaction" in question:

        return (
            f"Your dataset contains "
            f"**{summary['total_transactions']} transactions**."
        )

    # Suspicious transactions
    if any(word in question for word in [
        "suspicious", "anomal", "flagged", "fraud"
    ]):

        count = summary["suspicious_transactions"]

        if any(word in question for word in [
            "top", "show", "list", "highest"
        ]):
            return (
                f"## Top suspicious transactions\n\n"
                f"{get_top_suspicious(results, 5)}"
            )

        return (
            f"The model identified **{count} suspicious "
            f"transactions** in its test set of "
            f"{len(results)} transactions.\n\n"
            "These are anomaly detections, not confirmed fraud cases."
        )

    # Total amount
    if any(word in question for word in [
        "total amount", "total value", "transaction value",
        "total volume"
    ]):

        return (
            f"The total transaction value is "
            f"**{format_currency(summary['total_amount'])}**."
        )

    # Average transaction
    if any(word in question for word in [
        "average", "mean"
    ]) and "transaction" in question:

        return (
            f"The average transaction amount is "
            f"**{format_currency(summary['average_amount'])}**."
        )

    # Highest transaction
    if any(word in question for word in [
        "highest", "largest", "maximum", "biggest"
    ]) and "transaction" in question:

        row = transactions.loc[
            transactions["amount"].idxmax()
        ]

        return (
            f"The highest transaction is "
            f"**{row['transaction_id']}**, with an amount of "
            f"**{format_currency(row['amount'])}** "
            f"in the {row['merchant_category']} category."
        )

    # Lowest transaction
    if any(word in question for word in [
        "lowest", "smallest", "minimum"
    ]) and "transaction" in question:

        row = transactions.loc[
            transactions["amount"].idxmin()
        ]

        return (
            f"The lowest transaction is "
            f"**{row['transaction_id']}**, with an amount of "
            f"**{format_currency(row['amount'])}**."
        )

    # International transactions
    if "international" in question:

        return (
            f"There are **{summary['international_transactions']} "
            "international transactions** in the dataset."
        )

    # Category analysis
    if any(word in question for word in [
        "category", "merchant", "spending"
    ]):

        categories = get_category_analysis(
            transactions
        )

        category = categories.index[0]

        return (
            f"The category with the highest total transaction "
            f"value is **{category}**, with "
            f"**{format_currency(categories.iloc[0]['sum'])}**."
        )

    # Payment method analysis
    if any(word in question for word in [
        "payment method", "payment type"
    ]):

        payment_counts = (
            transactions["payment_method"]
            .value_counts()
        )

        method = payment_counts.index[0]

        return (
            f"The most frequently used payment method is "
            f"**{method}**, with "
            f"**{payment_counts.iloc[0]} transactions**."
        )

    # General summary
    if any(word in question for word in [
        "summary", "overview", "report"
    ]):

        return (
            "## Financial Overview\n\n"
            f"- Total transactions: {summary['total_transactions']}\n"
            f"- Total transaction value: "
            f"{format_currency(summary['total_amount'])}\n"
            f"- Average transaction: "
            f"{format_currency(summary['average_amount'])}\n"
            f"- Suspicious model predictions: "
            f"{summary['suspicious_transactions']}\n"
            f"- International transactions: "
            f"{summary['international_transactions']}\n\n"
            "Note: Suspicious transactions are model "
            "predictions, not confirmed fraud."
        )

    return (
        "I'm unable to answer that question yet. "
        "Try asking about transaction totals, suspicious "
        "transactions, payment methods, categories, "
        "international transactions or a transaction ID "
        "such as TXN00001."
    )


# --------------------------------------------------
# 8. COMMAND-LINE TESTING
# --------------------------------------------------

def main():

    transactions, results = load_financial_data()

    print("\n================================")
    print("       FINSIGHT AI ASSISTANT")
    print("================================")

    print("\nAsk me about your financial transactions.")
    print("Type 'exit' to close the assistant.")

    while True:

        question = input("\nYou: ")

        if question.lower().strip() in [
            "exit", "quit", "stop"
        ]:
            print("\nAssistant: Goodbye!")
            break

        response = answer_question(
            question,
            transactions,
            results
        )

        print("\nAssistant:", response)


if __name__ == "__main__":
    main()
