from pathlib import Path
import pandas as pd
from scipy import stats
import numpy as np


DATA_DIR = Path("/Users/m1/Documents/Projects/churn/data")  
RAW_DATA_DIR = DATA_DIR / "raw_data"
RAW_DATA_PATH = RAW_DATA_DIR / "telco_churn.csv"

RANDOM_STATE = 42
CLEAN_DATA_DIR = DATA_DIR / "cleaned_data" 
CLEAN_DATA_PATH = CLEAN_DATA_DIR / "data_cleaned.csv"

num_cols = ["tenure", "monthly_charges", "total_charges"]
cat_cols = ['gender',
    'senior_citizen',
    'partner',
    'dependents',
    'phone_service',
    'multiple_lines',
    'internet_service',
    'online_security',
    'online_backup',
    'device_protection',
    'tech_support',
    'streaming_tv',
    'streaming_movies',
    'contract',
    'paperless_billing',
    'payment_method']

PALETTE = ["#4C72B0", "#DD5A5A"]          # 0 = stayed (blue), 1 = churned (red)

def load_splits():
    """Return train_df, val_df, test_df exactly as saved by notebook 02."""
    train_df = pd.read_csv(CLEAN_DATA_DIR / "train.csv")
    val_df = pd.read_csv(CLEAN_DATA_DIR / "validation.csv")
    test_df = pd.read_csv(CLEAN_DATA_DIR / "test.csv")
    return train_df, val_df, test_df

def cramers_v(x, y):
    ct = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum(); r, k = ct.shape
    phi2 = chi2 / n
    phi2c = max(0, phi2 - (k-1)*(r-1)/(n-1))                      # bias correction
    rc, kc = r - (r-1)**2/(n-1), k - (k-1)**2/(n-1)
    return np.sqrt(phi2c / max(1e-12, min(kc-1, rc-1)))