from pathlib import Path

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