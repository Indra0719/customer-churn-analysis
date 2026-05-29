# Customer Churn Analysis

## Executive Summary
This project analyzes 1,000 customer records to identify churn patterns
and trains a Random Forest machine learning model to predict which customers
are likely to leave, achieving 70.5% accuracy.

## Project Goal
- Identify key factors that drive customer churn
- Compare churn rates across contract types
- Train an ML model to predict churn
- Rank features by importance

## Tools Used
| Tool | Purpose |
|------|---------|
| Python | Analysis and modeling |
| pandas | Data manipulation |
| scikit-learn | Machine learning |
| matplotlib | Visualizations |
| Git & GitHub | Version control |

## Dataset Overview
| Field | Description |
|-------|-------------|
| customer_id | Unique identifier |
| age | Customer age |
| tenure_months | Months as customer |
| monthly_charges | Monthly bill amount |
| num_products | Products subscribed |
| has_support | Support plan (0/1) |
| contract_type | Month-to-Month, One Year, Two Year |
| churn | Target variable (1=churned) |

## Key Results
| Metric | Value |
|--------|-------|
| Overall Churn Rate | 26.4% |
| Model Accuracy | 70.5% |
| Month-to-Month Churn | 37.2% |
| Two Year Churn | 6.4% |
| Avg Charges (Churned) | $75.62 |
| Avg Charges (Retained) | $67.95 |
| Avg Tenure (Churned) | 28.5 months |
| Avg Tenure (Retained) | 38.0 months |

## Project Structure
customer-churn-analysis/
├── data/
│   ├── generate_data.py
│   └── customer_data.csv
├── notebooks/
│   └── churn_analysis.py
├── outputs/
│   ├── churn_by_contract.png
│   ├── charges_distribution.png
│   ├── feature_importance.png
│   └── confusion_matrix.png
└── README.md

## Business Insights
- Month-to-Month customers churn 6x more than Two Year customers
- Churned customers pay higher monthly charges on average
- Shorter tenure strongly correlates with higher churn risk
- Tenure and monthly charges are the most important ML features

## Recommendations
- Offer discounts to convert Month-to-Month customers to annual plans
- Flag customers with tenure under 12 months for retention outreach
- Review pricing for high-charge customers showing early churn signals
- Prioritize support plan enrollment for new customers

## How to Run
git clone https://github.com/Indra0719/customer-churn-analysis.git
cd customer-churn-analysis
pip install pandas matplotlib scikit-learn
python3 data/generate_data.py
python3 notebooks/churn_analysis.py

## Skills Demonstrated
- Exploratory data analysis
- Feature engineering with LabelEncoder
- Train/test split and model evaluation
- Random Forest classification
- Confusion matrix and classification report interpretation
- Business insight generation from ML results
