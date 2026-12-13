
import os
import gradio as gr
import joblib
import pandas as pd

# Load trained Random Forest model
model = joblib.load("credit_risk_model.pkl")

# Expected model features
FEATURES = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
]

# Generate credit risk prediction
def predict_default(*values):
    data = pd.DataFrame([values], columns=FEATURES)

    prediction = model.predict(data)[0]

    classes = list(model.classes_)
    default_probability = model.predict_proba(data)[0][classes.index(1)]

    if prediction == 1:
        result = "High Risk of Default"
    else:
        result = "Low Risk of Default"

    return (
        f"Prediction: {result}\n"
        f"Probability of Default: {default_probability:.2%}"
    )


app = gr.Interface(
    fn=predict_default,
    inputs=[gr.Number(label=col) for col in FEATURES],
    outputs=gr.Textbox(label="Credit Risk Prediction"),
    title="Credit Risk Prediction System",
    description=(
        "A Random Forest machine learning model "
        "for predicting credit default risk."
    )
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.launch(server_name="0.0.0.0", server_port=port)
