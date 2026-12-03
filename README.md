# ATM Transactions Dataset# 🏧 ATM Transaction Anomaly Detection

An end-to-end machine learning project that flags unusual ATM transactions using **Isolation Forest** (unsupervised), with a live **Streamlit** demo.

> **Important:** The dataset has no fraud labels. The model flags transactions that are *unusual* and worth reviewing. It does **not** confirm fraud, and no fraud-detection accuracy is claimed.

## Demo

Enter amount, hour, card type, transaction type and city. The app returns **Normal** or **Suspicious (flagged for review)** with an anomaly score (negative = more anomalous).

```bash
python -m streamlit run app.py
```

## Dataset

- Synthetic ATM transactions: **1,000 rows, 100 ATMs, 4 cities** (Karachi, Lahore, Islamabad, Peshawar)
- Columns: `Transaction_ID, Date, ATM_ID, Card_Type, Transaction_Type, Amount, Status, City`
- No duplicate transaction IDs; amounts roughly uniform between 0 and 5,000
- Source: *add the dataset link and credit here*

## Project workflow

1. **EDA**: data quality, amount distribution, status and failure-rate analysis, time patterns, ATM-level statistics
2. **Feature engineering**: `Hour`, `Night` flag (00:00 to 05:59), one-hot encoded card type, transaction type and city
3. **Modeling**: Isolation Forest (200 trees, contamination = 2%, an assumed value)
   - **v1**: includes the `Failed` flag and ATM-level stats. It mostly flagged failed transactions.
   - **v2**: excludes `Failed`. It flagged high-amount, night-time transactions. Used in the app.
4. **Evaluation**: sanity test with injected synthetic anomalies
5. **Deployment**: Streamlit app with saved model, scaler and column list

## Key findings

- Failure rate depends on the **combination** of city and transaction type, e.g. Peshawar + Withdrawal (8.6%) and Islamabad + Deposit (8.2%) were the highest.
- v1 and v2 flagged almost completely different transactions (overlap of 1 out of 39), showing that **what counts as "anomalous" depends on the chosen features**.
- v2 mainly flagged **large amounts at night (around 00:00 to 03:00)**.

## Sanity test (injected anomalies)

25 synthetic anomalies were added to the 1,000 normal transactions.

| Test | Caught | Recall | Precision | F1 |
|---|---|---|---|---|
| Out-of-range amounts (8,000 to 20,000, night) | 14 / 25 | 0.56 | 0.41 | 0.48 |
| In-range amounts (4,500 to 5,000, night) | 11 / 25 | 0.44 | 0.36 | 0.39 |

False alarms on normal data: 20 of 1,000. A random flagger at the same rate would give roughly 2% recall and precision.
Out-of-range amounts were caught less often because Isolation Forest does not extrapolate beyond the training range.

These numbers measure detection of **injected** anomalies only. They are **not** real-world fraud accuracy.

## Limitations

- No fraud labels, so true accuracy, precision and recall for fraud cannot be measured
- Small, synthetic dataset (about 10 transactions per ATM), so ATM-level statistics are noisy
- Contamination (2%) is an assumption, not a measured value
- Isolation Forest cannot flag values outside the training range
- A flag means "unusual", not "fraudulent"

## Future work

- Train a supervised model (e.g. XGBoost) on a labeled dataset such as the Kaggle Credit Card Fraud data and report precision, recall and PR-AUC
- Hybrid approach: model plus business rules (e.g. amount above historical maximum)
- Per-card and per-customer behaviour features (frequency, new location)
- Real-time scoring API

## Repository structure

```
├── ATM_Transactions_Notebook.ipynb   # EDA + modeling
├── app.py                            # Streamlit demo
├── iso_model.pkl                     # trained Isolation Forest (v2)
├── scaler.pkl                        # fitted StandardScaler
├── columns.pkl                       # feature column order
├── flagged_transactions.csv          # transactions flagged by v1 / v2
└── README.md
```

## Setup

```bash
pip install pandas numpy scikit-learn joblib streamlit matplotlib seaborn
python -m streamlit run app.py
```

Use the same scikit-learn version that was used for training, otherwise loading the `.pkl` files may warn or fail.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit, joblib