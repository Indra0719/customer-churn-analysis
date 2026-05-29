import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_csv('data/customer_data.csv')
print(f"Dataset: {len(df)} rows")
print(f"Churn rate: {df['churn'].mean():.1%}\n")

# --- EDA ---
print("Churn by Contract Type:")
print(df.groupby('contract_type')['churn'].mean().round(3))
print()
print("Avg Monthly Charges — Churned vs Retained:")
print(df.groupby('churn')['monthly_charges'].mean().round(2))
print()
print("Avg Tenure — Churned vs Retained:")
print(df.groupby('churn')['tenure_months'].mean().round(2))

# --- Chart 1: Churn by Contract Type ---
churn_contract = df.groupby('contract_type')['churn'].mean() * 100

fig, ax = plt.subplots(figsize=(8, 5))
colors = ['#e74c3c' if x > 30 else '#3498db' for x in churn_contract.values]
ax.bar(churn_contract.index, churn_contract.values, color=colors)
ax.set_title('Churn Rate by Contract Type', fontsize=14, fontweight='bold')
ax.set_ylabel('Churn Rate (%)')
for i, v in enumerate(churn_contract.values):
    ax.text(i, v + 0.5, f'{v:.1f}%', ha='center', fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('outputs/churn_by_contract.png', dpi=150, bbox_inches='tight')
print('\nSaved: churn_by_contract.png')

# --- Chart 2: Monthly Charges Distribution ---
fig, ax = plt.subplots(figsize=(10, 5))
churned = df[df['churn'] == 1]['monthly_charges']
retained = df[df['churn'] == 0]['monthly_charges']
ax.hist(retained, bins=30, alpha=0.6, color='#3498db', label='Retained')
ax.hist(churned, bins=30, alpha=0.6, color='#e74c3c', label='Churned')
ax.set_title('Monthly Charges: Churned vs Retained', fontsize=14, fontweight='bold')
ax.set_xlabel('Monthly Charges ($)')
ax.set_ylabel('Count')
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('outputs/charges_distribution.png', dpi=150, bbox_inches='tight')
print('Saved: charges_distribution.png')

# --- Machine Learning ---
print('\nTraining Random Forest model...')

# Feature engineering
le = LabelEncoder()
df['contract_encoded'] = le.fit_transform(df['contract_type'])

features = ['age', 'tenure_months', 'monthly_charges',
            'num_products', 'has_support', 'contract_encoded']
X = df[features]
y = df['churn']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f'Model Accuracy: {acc:.1%}')
print('\nClassification Report:')
print(classification_report(y_test, y_pred))

# --- Chart 3: Feature Importance ---
importance = pd.Series(model.feature_importances_, index=features).sort_values()

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(importance.index, importance.values, color='#2ecc71')
ax.set_title('Feature Importance — Random Forest', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance Score')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('outputs/feature_importance.png', dpi=150, bbox_inches='tight')
print('Saved: feature_importance.png')

# --- Chart 4: Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap='Blues')
ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['Not Churned', 'Churned'])
ax.set_yticklabels(['Not Churned', 'Churned'])
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                fontsize=16, fontweight='bold',
                color='white' if cm[i, j] > cm.max()/2 else 'black')
plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png', dpi=150, bbox_inches='tight')
print('Saved: confusion_matrix.png')

print('\nAll done!')
