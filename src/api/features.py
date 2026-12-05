import pandas as pd

SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["n_services"] = sum((df[c] == "Yes").astype(int) for c in SERVICE_COLS) \
        + (df["InternetService"] != "No").astype(int)
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    df["charge_ratio"] = df["MonthlyCharges"] / (df["avg_monthly_spend"] + 1)
    df["tenure_group"] = pd.cut(df["tenure"], [-1, 6, 12, 24, 48, 1000],
                                labels=["0-6", "7-12", "13-24", "25-48", "49+"]).astype(str)
    df["risky_combo"] = ((df["Contract"] == "Month-to-month")
                         & (df["PaymentMethod"] == "Electronic check")
                         & (df["InternetService"] == "Fiber optic")).astype(int)
    df["no_protection"] = ((df["InternetService"] != "No")
                           & (df["OnlineSecurity"] != "Yes")
                           & (df["TechSupport"] != "Yes")).astype(int)
    return df
