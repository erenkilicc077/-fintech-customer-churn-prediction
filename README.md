# FinTech Customer Churn Prediction – Machine Learning

> **Disclaimer:** This project uses a **synthetic dataset** generated with NumPy and Pandas.
> It does **not** contain real customer, financial or transaction data, and it does not
> represent any real company or person. It is an educational project prepared for the
> Türkiye Artificial Intelligence Academy machine learning program.

![Model comparison](outputs/model_comparison.png)

## Project Overview

This project builds a binary classification system that predicts whether a customer of a
digital payment / e-wallet platform will **churn** (stop using the service).

| Label | Meaning |
|-------|---------|
| `churn = 0` | The customer keeps using the service |
| `churn = 1` | The customer leaves the service |

The whole workflow (data generation, EDA, feature engineering, preprocessing, model
training, model selection, evaluation and visualization) lives in a single, reproducible
script: [`main.py`](main.py).

## Business Problem

For a FinTech company, acquiring a new customer is far more expensive than keeping an
existing one. Churned customers take their payment volume and wallet balance with them.
A churn model lets the retention team:

- detect at-risk customers **before** they leave,
- prioritise retention actions (cashback, support follow-up, fee waivers),
- understand which product problems (failed payments, poor support experience) drive churn.

Because missing a churner is usually more costly than contacting a loyal customer, the
**F1-score of the churn class** (balance of precision and recall) is used for model selection
instead of accuracy.

## Dataset Description

`data/fintech_customers.csv` – 5,000 synthetic customers, created automatically by
`main.py` (random seed `42`) if the file does not exist.

| Column | Type | Description |
|--------|------|-------------|
| `customer_id` | ID | Unique identifier – **excluded from training** |
| `age` | int | Customer age (18–75) |
| `monthly_income` | float | Monthly income (TRY), right-skewed |
| `city` | category | Istanbul, Ankara, Izmir, Bursa, Antalya, Adana, Other |
| `subscription_months` | int | Months since sign-up (1–120) |
| `membership_type` | category | Basic, Silver, Gold, Premium (correlated with income) |
| `monthly_transaction_count` | int | Transactions per month |
| `average_transaction_amount` | float | Average amount per transaction (TRY) |
| `monthly_transaction_volume` | float | Count × average amount |
| `failed_transaction_count` | int | Failed transactions per month |
| `support_ticket_count` | int | Support tickets (increases with failed transactions) |
| `days_since_last_transaction` | int | Recency of the last transaction |
| `digital_wallet_balance` | float | Current wallet balance (TRY) |
| `churn` | 0/1 | Target variable |

**How the target was generated.** A hidden logistic risk score increases with the failed
transaction ratio, support tickets and inactivity, and decreases with tenure, membership
level, activity and wallet balance. Gaussian noise representing unobserved factors is added
and `churn` is then **sampled from a Bernoulli distribution**, so the target is not a
deterministic function of the features. No column is derived from the target.

To simulate real-world data quality issues, 2–5% missing values were injected into
`monthly_income`, `city`, `average_transaction_amount`, `days_since_last_transaction` and
`digital_wallet_balance`.

## Exploratory Data Analysis

| Check | Result |
|-------|--------|
| Shape | 5,000 rows × 14 columns |
| Churn rate | 1,052 churned (21.0%) vs. 3,948 retained (79.0%) – imbalanced |
| Missing values | `digital_wallet_balance` 5.10%, `monthly_income` 4.06%, `average_transaction_amount` 3.32%, `days_since_last_transaction` 2.90%, `city` 1.96% |

| Churn distribution | Correlation matrix |
|---|---|
| ![Churn distribution](outputs/churn_distribution.png) | ![Correlation matrix](outputs/correlation_matrix.png) |

Strongest linear relationships with churn (Pearson r): `days_since_last_transaction`
(+0.34), `failed_transaction_ratio` (+0.29), `failed_transaction_count` (+0.20),
`support_ticket_count` (+0.17), `subscription_months` (−0.15) and
`monthly_transaction_count` (−0.14).

## Feature Engineering

All engineered features are **row-wise** and use **fixed thresholds**, so they learn nothing
from the data distribution and cannot leak information across the train/validation/test split.

| Feature | Definition | Why it matters in FinTech |
|---------|-----------|---------------------------|
| `failed_transaction_ratio` | failed / total transactions (0 when total is 0) | Measures payment experience quality independently of activity level; a raw count is naturally higher for heavy users |
| `support_ticket_exists` | 1 if the customer opened at least one ticket | Contacting support is a strong signal that the customer has a problem |
| `customer_tenure_years` | `subscription_months / 12` | Interpretable loyalty measure; replaces `subscription_months` in the model to avoid perfect collinearity |
| `income_group` | Low (<25k), Middle (25–50k), Upper-Middle (50–100k), High (≥100k) | Customer segmentation for pricing and product strategy |
| `customer_inactivity_flag` | 1 if no transaction for more than 30 days | A common early-warning rule for dormant wallets |

Edge cases handled: division by zero, missing inputs (propagated as `NaN` and imputed inside
the pipeline), negative amounts/counts and impossible values (e.g. failed > total
transactions, age outside 18–100) are converted to `NaN`, duplicate `customer_id`s are dropped.

## Machine Learning Pipeline

```
CSV / synthetic generator
        │
        ▼
Validation & cleaning ──► Feature engineering (row-wise)
        │
        ▼
Stratified split: 70% train │ 15% validation │ 15% test
        │
        ▼
Pipeline( ColumnTransformer ──► Model )
  ├─ continuous : SimpleImputer(median)        → StandardScaler
  ├─ binary     : SimpleImputer(most_frequent)
  └─ categorical: SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown="ignore")
```

- `Pipeline.fit()` is called **only on the training set**; validation and test data are
  only transformed. This was verified: the imputer medians and scaler means equal the
  training-set statistics, and the three splits share no rows.
- `customer_id` is never used as a feature.
- `random_state = 42` everywhere; repeated runs produce identical results.

## Models and Evaluation

| Model | Why it was used |
|-------|-----------------|
| **Logistic Regression** | Fast, interpretable linear baseline; coefficients explain risk drivers, which matters in regulated finance. `class_weight="balanced"` |
| **K-Nearest Neighbors** (k = 15) | Non-parametric; predicts from similar customers and can capture local, non-linear patterns. Needs scaled features |
| **Decision Tree** (bonus, depth 5) | Produces human-readable rules ("inactive > 30 days and has a ticket"). `class_weight="balanced"`, `min_samples_leaf=30` to limit overfitting |

Model selection: the model with the highest **validation F1-score** is chosen. Only the
selected model is evaluated on the test set, exactly once.

## Results

All numbers below are produced by running `python main.py`.

**Validation set (750 customers)**

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|---------:|----------:|-------:|---------:|--------:|
| **Logistic Regression** | 0.745 | 0.433 | 0.671 | **0.526** | 0.796 |
| Decision Tree | 0.705 | 0.384 | 0.658 | 0.485 | 0.736 |
| K-Nearest Neighbors | 0.817 | 0.698 | 0.234 | 0.351 | 0.731 |

**Test set – Logistic Regression (750 customers)**

| Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---------:|----------:|-------:|---------:|--------:|
| 0.761 | 0.451 | 0.614 | 0.520 | 0.782 |

| Confusion matrix | ROC curve |
|---|---|
| ![Confusion matrix](outputs/confusion_matrix.png) | ![ROC curve](outputs/roc_curve.png) |

**Interpretation**

- Logistic Regression has the best validation F1 (0.526) and ROC-AUC (0.796). The churn
  risk in this data changes monotonically with the behavioural features, which a linear
  decision boundary captures with low variance. Train vs. validation F1 differ by only
  0.012, and validation vs. test F1 by 0.006, so the model generalises consistently.
- KNN has the **highest accuracy (0.817) but the lowest F1**: it leans on the majority
  class and finds only 23% of churners. This is a textbook example of why accuracy is
  misleading on imbalanced data.
- The Decision Tree reaches similar recall to Logistic Regression but with lower precision,
  i.e. more false alarms.
- On the test set the model catches **97 of 158 churners** while flagging 118 loyal
  customers. For a retention campaign, a low-cost action (e.g. a push notification) can
  tolerate these false positives.
- Largest standardized coefficients: `days_since_last_transaction` (+),
  `failed_transaction_ratio` (+), `customer_tenure_years` (−) – consistent with the
  intended business logic.

## Installation and Usage

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/fintech-customer-churn-prediction.git
cd fintech-customer-churn-prediction

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the full pipeline
python main.py
```

Running `main.py` creates `data/fintech_customers.csv` (if missing) and the five figures
in `outputs/`, and prints the EDA, model comparison, test results and the conclusion to
the console. Delete the CSV to regenerate the dataset.

```
fintech-customer-churn-prediction/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── fintech_customers.csv
└── outputs/
    ├── churn_distribution.png
    ├── correlation_matrix.png
    ├── model_comparison.png
    ├── confusion_matrix.png
    └── roc_curve.png
```

## Limitations

- **Synthetic data:** relationships were designed by hand, so the model partly rediscovers
  the generating rules. Results do not transfer to a real platform.
- **Snapshot features:** a single monthly snapshot; real churn depends on trends
  (e.g. declining activity over several months).
- **Label definition:** churn is treated as a future event observed after the feature
  snapshot. In a real system, if churn were defined as "no transaction for N days",
  `days_since_last_transaction` would have to be computed strictly before the label
  window to avoid target leakage.
- **Default threshold (0.5) and fixed hyperparameters:** no threshold optimisation or
  cross-validated tuning was performed, to keep the assignment scope focused.
- **Correlated one-hot features:** `income_group` overlaps with `monthly_income` and
  `membership_type`, so individual category coefficients should not be over-interpreted.

## Future Improvements

This project is the first module of a planned **FinTech Intelligence Platform**. The next
steps, intentionally kept out of this assignment, are:

| Technology | How it would be integrated |
|------------|----------------------------|
| **XGBoost & LightGBM** | Gradient-boosted trees as stronger tabular baselines; tuned with cross-validation (e.g. Optuna) and `scale_pos_weight` for class imbalance |
| **Artificial Neural Networks** | An MLP (PyTorch / Keras) with embeddings for categorical features, compared against boosting on the same pipeline |
| **Autoencoder-based anomaly detection** | Train an autoencoder on normal behaviour; high reconstruction error flags unusual accounts or sudden behaviour changes, used as an extra churn/fraud signal |
| **LSTM / Transformer models** | Model the raw transaction sequence per customer (amount, merchant, time gaps) instead of monthly aggregates to capture behavioural trends |
| **Fraud Detection** | A second model on the same data platform for transaction-level fraud, sharing the feature store and monitoring stack |
| **SHAP (Explainable AI)** | Per-customer explanations ("why is this customer high risk?") for retention teams and regulatory transparency |
| **FastAPI** | REST endpoint (`/predict`) that loads the trained pipeline with `joblib` and returns churn probability and explanations |
| **PostgreSQL** | Store customers, transactions, features and prediction logs instead of CSV files |
| **MLflow** | Experiment tracking (parameters, metrics, plots) and a model registry for versioned deployment |
| **Docker** | Containerise the API, database and MLflow with `docker-compose` for reproducible deployment |
| **Model Monitoring** | Track data drift (PSI, KS test), prediction distribution and delayed-label performance; trigger retraining when drift exceeds thresholds |

## Technologies Used

- Python 3.10+
- NumPy, Pandas
- scikit-learn (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`,
  `StandardScaler`, `train_test_split`, `LogisticRegression`, `KNeighborsClassifier`,
  `DecisionTreeClassifier`)
- Matplotlib, Seaborn
