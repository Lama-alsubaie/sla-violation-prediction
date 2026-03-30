# SLA Violation Prediction System


🌐 **Live Demo:**  
https://sla-violation-predictor--abdullahc7.replit.app/

A machine learning system that predicts whether an IT support ticket will violate its Service Level Agreement (SLA) before the deadline is missed — enabling support teams to intervene early and prioritize high-risk tickets.

A machine learning system that predicts whether an IT support ticket will violate its Service Level Agreement (SLA) before the deadline is missed — enabling support teams to intervene early and prioritize high-risk tickets.

---

## Why Machine Learning?

Rule-based systems can check a single condition like priority level, but they cannot capture the complex interactions between multiple factors that together determine whether a ticket will be delayed. Machine learning learns these patterns automatically from historical data, handles class imbalance, processes text signals from ticket messages, and outputs a probability score rather than a binary guess — making it far more suitable for this problem than hard-coded rules.

---

## Project Structure

```
ml-project-super-awesome-team/
│
├── Data/
│   ├── raw/                        # Original dataset
│   └── processed/                  # Cleaned dataset
│
├── notebooks/
│   └── EDA.ipynb                   # Exploratory data analysis
│
├── src/
│   ├── 01_data_cleaning.ipynb      # Cleaning pipeline
│   ├── 02_feature_engineering.ipynb # Feature extraction
│   └── 03_modeling.ipynb           # Training, tuning, evaluation
│
├── reports/
│   └── figures/                    # Generated plots
│
├── requirements.txt
└── README.md
```

---

## How to Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Run in order**
```
src/01_data_cleaning.ipynb
src/02_feature_engineering.ipynb
src/03_modeling.ipynb
```

---

## Dataset

Synthetic IT support ticket dataset — 100,000 tickets, 20 columns. Since no SLA violation label existed, we constructed the target variable based on plan thresholds:

| SLA Plan | Limit |
|---|---|
| Platinum | 24 hours |
| Gold | 48 hours |
| Standard | 72 hours |

22% class 1 and the 78% class 0
after balancing we got 35-65 and we did some balancing in the model while we train


---

## Features Used

| Category | Features |
|---|---|
| Ticket info | priority, issue_type, product_area, sla_plan, channel |
| Customer | customer_segment, customer_sentiment, reopened |
| Time | hour_of_day, day_of_week, month |
| Text | message_length, word_count, has_error_word, has_urgent_word |
| Other | platform, region, has_attachment |

---

## Results

We trained three classifiers using manual Grid Search across multiple hyperparameter combinations. All models used class weighting to handle the 22\78 imbalance.

### Logistic Regression
Best hyperparameters after grid search:
```python
LogisticRegression(
    C=0.01,
    class_weight="balanced",
    penalty="l2",
    solver="lbfgs",
    max_iter=3000,
    n_jobs=-1
)
```
| Threshold | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| 0.487 | 0.540856 | 0.590120 | 0.564415 | 0.681210 |

---

### XGBoost
Best hyperparameters after grid search:
```python
XGBClassifier(
    colsample_bytree=0.8,
    gamma=0,
    learning_rate=0.1,
    max_depth=6,
    min_child_weight=5,
    n_estimators=600,
    reg_lambda=5,
    scale_pos_weight=1.857,
    subsample=0.8
)
```
| Threshold | Precision (0) | Recall (0) | F1 (0) | Precision (1) | Recall (1) | F1 (1) | Accuracy |
|---|---|---|---|---|---|---|---|
| 0.487 | 0.7610 | 0.7502 | 0.7555 | 0.5480 | 0.5623 | 0.5550 | 0.6845 |

---

### Random Forest — Best Overall
Best hyperparameters after grid search:
```python
RandomForestClassifier(
    class_weight="balanced",
    max_depth=10,
    max_features="log2",
    min_samples_leaf=10,
    min_samples_split=2,
    n_estimators=200
)
```
| Precision (0) | Recall (0) | F1 (0) | Precision (1) | Recall (1) | F1 (1) | Accuracy |
|---|---|---|---|---|---|---|
| 0.7674 | 0.7637 | 0.7655 | 0.5650 | 0.5701 | 0.5675 | 0.6959 |

**Selected model: Random Forest** — most stable and highest overall performance across all metrics.

### ROC-AUC

Random Forest achieved **AUC = 0.70**, indicating meaningful discriminative ability above random chance.

---

## Key Findings

The dataset being synthetic limited model performance — all SLA plans had nearly identical average resolution times (~44-45 hours), meaning the features lacked strong real-world patterns. Despite this, the models learned enough signal to outperform random classification. On real IT support data with genuine operational patterns, performance is expected to improve significantly.

---

## Team

| Member | Role |
|---|---|
| Rahaf | EDA & Feature Optimization |
| Lama | Feature Engineering & Modeling |
| Abdullah | Evaluation & Dashboard |

---

## Requirements

```
pandas
numpy
scikit-learn
xgboost
matplotlib
seaborn
shap
streamlit
jupyter
```
