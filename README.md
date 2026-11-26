# FinSight AI
### Intelligent Financial Transaction Analysis & Anomaly Detection System

FinSight AI is a Python-based financial analytics application that uses Machine Learning to identify unusual financial transactions, analyse spending patterns and provide interactive financial insights.

## Project Overview

Financial institutions process large volumes of transactions every day. Identifying unusual transaction patterns manually can be challenging.

FinSight AI addresses this problem using an anomaly detection approach based on the Isolation Forest algorithm.

## Key Features

- Financial transaction analytics dashboard
- Automated anomaly detection using Isolation Forest
- Transaction risk scoring
- Suspicious transaction monitoring
- Category-wise spending analysis
- Payment method and location analysis
- Interactive financial charts
- Rule-based AI insights assistant
- Machine learning model evaluation

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Streamlit | Web application |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Isolation Forest | Anomaly detection |
| Plotly | Interactive visualisations |

## System Architecture

1. Synthetic transaction data generation
2. Data cleaning and preprocessing
3. Exploratory Data Analysis
4. Feature engineering
5. Isolation Forest model training
6. Anomaly detection and risk scoring
7. Financial analytics and insights
8. Streamlit dashboard visualisation

## Project Structure

```text
FinSight_AI/
├── app.py
├── generate_data.py
├── requirements.txt
├── README.md
├── data/
├── models/
├── modules/
│   ├── data_processor.py
│   ├── fraud_detector.py
│   └── ai_assistant.py
└── screenshots/
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd FinSight_AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate the transaction dataset

```bash
python generate_data.py
```

### 5. Process the dataset

```bash
python -m modules.data_processor
```

### 6. Train the anomaly detection model

```bash
python -m modules.fraud_detector
```

### 7. Launch the dashboard

```bash
streamlit run app.py
```

## Machine Learning Approach

FinSight AI uses the Isolation Forest algorithm to identify anomalous transactions.

The model analyses transaction characteristics such as:

- Transaction amount
- Account age
- Transaction timing
- International transaction indicators
- Merchant category
- Payment method
- Transaction location

The model generates anomaly predictions and relative risk scores.

## Model Evaluation

The model is evaluated using:

- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

## Dataset Information

The project uses artificially generated financial transaction data for demonstration and experimentation.

The initial dataset contains 1,000 transactions, including 950 normal and 50 deliberately unusual examples.

## Limitations

- Synthetic data is used instead of real banking data.
- Anomaly detection does not establish whether a transaction is fraudulent.
- Risk scores are relative anomaly indicators, not calibrated fraud probabilities.
- The analytical assistant uses rule-based question interpretation rather than a large language model.
- The prototype does not connect to live banking systems.

## Future Enhancements

- Integration with Generative AI
- Agentic AI workflows for financial investigation
- Real-time transaction monitoring
- Advanced fraud detection models
- Explainable AI integration
- Cloud deployment
- Integration with financial data APIs

## Disclaimer

FinSight AI is an academic prototype developed for educational and demonstration purposes. It is not intended for actual financial fraud prevention or banking decisions.

---

**Project:** FinSight AI  
**Domain:** Artificial Intelligence, Machine Learning and FinTech  
**Application:** Financial Transaction Analysis and Anomaly Detection


## Application Screenshots

### 1. Financial Intelligence Overview

The main dashboard displays transaction statistics, financial summaries, suspicious transaction counts and transaction activity trends.

![FinSight AI Overview](screenshots/overview.png)

### 2. Fraud Monitoring

Monitor suspicious transactions identified by the Isolation Forest anomaly detection model. Filter transactions and inspect their relative risk scores.

![Fraud Monitoring](screenshots/fraud_monitoring.png)

### 3. Financial Analytics

Explore transaction patterns through category-wise spending, payment method distribution and location-based financial analysis.

![Financial Analytics](screenshots/financial_analytics.png)

### 4. AI Insights Assistant

Interact with the financial analytical assistant to retrieve transaction summaries, spending insights and suspicious transaction information.

![AI Insights Assistant](screenshots/ai_assistant.png)

### 5. Machine Learning Model Performance

Evaluate the Isolation Forest model using Precision, Recall, F1-score, ROC-AUC and a Confusion Matrix.

![Model Performance](screenshots/model_performance.png)
