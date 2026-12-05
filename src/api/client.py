
import requests


API_URL = "http://127.0.0.1:8000/predict"


def main() -> None:
    """Send a test customer to the churn prediction API and display the result."""
    customer = {
        "customerID": "TEST-001",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 50.0,
        "TotalCharges": 600.0,
    }

    try:
        response = requests.post(
            API_URL,
            json=customer,
            timeout=30,
        )
        response.raise_for_status()

        result = response.json()

        print("\n--- Customer Churn Prediction ---")
        print("Customer ID:", result["customer_id"])
        print(f"Churn probability: {result['churn_probability']:.2%}")
        print("Predicted to churn:", result["churn_prediction"])
        print("Risk level:", result["risk_level"])
        print("Decision threshold:", result["threshold"])

    except requests.exceptions.ConnectionError:
        print("Error: Cannot connect to the API.")
        print("Make sure FastAPI is running on port 8000.")

    except requests.exceptions.HTTPError as error:
        print("API returned an error:", error)
        print("Response:", response.text)

    except requests.exceptions.RequestException as error:
        print("Request failed:", error)


if __name__ == "__main__":
    main()
