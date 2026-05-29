import pandas as pd
import numpy as np

np.random.seed(42)
n = 1000

age = np.random.randint(18, 70, n)
tenure = np.random.randint(1, 72, n)
monthly_charges = np.random.uniform(20, 120, n).round(2)
num_products = np.random.randint(1, 5, n)
has_support = np.random.choice([0, 1], n)
contract_type = np.random.choice(['Month-to-Month', 'One Year', 'Two Year'], n,
                                   p=[0.5, 0.3, 0.2])

# Churn logic — shorter tenure, higher charges, month-to-month = more likely to churn
churn_prob = (
    0.3
    - (tenure / 72) * 0.3
    + (monthly_charges / 120) * 0.2
    - (num_products / 4) * 0.1
    - has_support * 0.1
    + (contract_type == 'Month-to-Month') * 0.2
    - (contract_type == 'Two Year') * 0.15
)
churn_prob = np.clip(churn_prob, 0.05, 0.95)
churn = np.random.binomial(1, churn_prob, n)

df = pd.DataFrame({
    'customer_id': [f'CUST-{i:04d}' for i in range(1, n+1)],
    'age': age,
    'tenure_months': tenure,
    'monthly_charges': monthly_charges,
    'num_products': num_products,
    'has_support': has_support,
    'contract_type': contract_type,
    'churn': churn
})

df.to_csv('data/customer_data.csv', index=False)
print(f'Dataset created: {len(df)} rows')
print(f'Churn rate: {df["churn"].mean():.1%}')
print(df.head())
