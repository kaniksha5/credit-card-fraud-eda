import numpy as np
import pandas as pd

np.random.seed(42)
n = 10000
n_fraud = 300

# Legitimate transactions
legit = pd.DataFrame({
    'Time': np.random.uniform(0, 172800, n),
    'Amount': np.abs(np.random.lognormal(mean=3.5, sigma=1.5, size=n)),
    'V1': np.random.normal(-0.5, 1.5, n),
    'V2': np.random.normal(0.2, 1.2, n),
    'V3': np.random.normal(-0.1, 1.3, n),
    'V4': np.random.normal(0.3, 1.1, n),
    'V5': np.random.normal(-0.2, 1.0, n),
    'V6': np.random.normal(0.1, 0.9, n),
    'V7': np.random.normal(-0.1, 1.2, n),
    'V8': np.random.normal(0.05, 0.8, n),
    'V9': np.random.normal(-0.3, 1.1, n),
    'V10': np.random.normal(0.2, 1.0, n),
    'Class': 0
})

# Fraudulent transactions (distinct patterns)
fraud = pd.DataFrame({
    'Time': np.random.uniform(0, 172800, n_fraud),
    'Amount': np.abs(np.random.lognormal(mean=2.0, sigma=2.0, size=n_fraud)),
    'V1': np.random.normal(-3.2, 2.0, n_fraud),
    'V2': np.random.normal(2.8, 1.8, n_fraud),
    'V3': np.random.normal(-3.5, 2.5, n_fraud),
    'V4': np.random.normal(2.5, 1.6, n_fraud),
    'V5': np.random.normal(-1.8, 2.0, n_fraud),
    'V6': np.random.normal(-1.5, 1.5, n_fraud),
    'V7': np.random.normal(-2.8, 2.2, n_fraud),
    'V8': np.random.normal(0.8, 1.8, n_fraud),
    'V9': np.random.normal(-1.2, 1.4, n_fraud),
    'V10': np.random.normal(-2.5, 2.0, n_fraud),
    'Class': 1
})

df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
df['Hour'] = (df['Time'] / 3600).astype(int) % 24
df.to_csv('/home/claude/credit_fraud_eda/data/creditcard.csv', index=False)
print(f"Dataset: {df.shape}, Fraud rate: {df['Class'].mean():.2%}")
