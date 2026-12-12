import gradio as gr
import joblib
import pandas as pd

# Load trained model
model = joblib.load("credit_risk_model.pkl")

# Make prediction
def predict_default(
    LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE,
    PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
    BILL_AMT1, BILL_AMT2, BILL_AMT3,
    BILL_AMT4, BILL_AMT5, BILL_AMT6,
    PAY_AMT1, PAY_AMT2, PAY_AMT3,
    PAY_AMT4, PAY_AMT5, PAY_AMT6
):

    data = pd.DataFrame([[
        LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE,
        PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
        BILL_AMT1, BILL_AMT2, BILL_AMT3,
        BILL_AMT4, BILL_AMT5, BILL_AMT6,
        PAY_AMT1, PAY_AMT2, PAY_AMT3,
        PAY_AMT4, PAY_AMT5, PAY_AMT6
    ]])

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    if prediction == 1:
        result = "High Risk of Default"
    else:
        result = "Low Risk of Default"

    return f"{result}\nProbability of Default: {probability:.2%}"


app = gr.Interface(
    fn=predict_default,
    inputs=[gr.Number(label=col) for col in [
        "LIMIT_BAL","SEX","EDUCATION","MARRIAGE","AGE",
        "PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6",
        "BILL_AMT1","BILL_AMT2","BILL_AMT3",
        "BILL_AMT4","BILL_AMT5","BILL_AMT6",
        "PAY_AMT1","PAY_AMT2","PAY_AMT3",
        "PAY_AMT4","PAY_AMT5","PAY_AMT6"
    ]],
    outputs="text",
    title="Credit Risk Prediction System",
    description="Random Forest model for predicting credit default risk."
)

app.launch()