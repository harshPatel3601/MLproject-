from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import os

app = FastAPI(title="Heart Guard ML API", version="1.0")

# Load models from parent directory (or an S3 bucket in true prod)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    columns = joblib.load(os.path.join(BASE_DIR, 'columns.pkl'))
    scaler = joblib.load(os.path.join(BASE_DIR, 'scaler.pkl'))
    knn = joblib.load(os.path.join(BASE_DIR, 'KNN_heart.pkl'))
except Exception as e:
    print(f"Error loading models: {e}")
    columns, scaler, knn = None, None, None

class PatientData(BaseModel):
    age: int
    sex: str
    resting_bp: int
    cholesterol: int
    fasting_bs: str
    max_hr: int
    oldpeak: float
    chest_pain: str
    resting_ecg: str
    exercise_angina: str
    st_slope: str

@app.post("/predict")
def predict_risk(data: PatientData):
    if knn is None:
        raise HTTPException(status_code=500, detail="ML Model not loaded.")
        
    try:
        input_data = pd.DataFrame(0.0, index=[0], columns=columns)
        input_data.loc[0, 'Age'] = data.age
        input_data.loc[0, 'RestingBP'] = data.resting_bp
        input_data.loc[0, 'Cholesterol'] = data.cholesterol
        input_data.loc[0, 'FastingBS'] = 1 if "Yes" in data.fasting_bs else 0
        input_data.loc[0, 'MaxHR'] = data.max_hr
        input_data.loc[0, 'Oldpeak'] = data.oldpeak
        input_data.loc[0, 'Sex_M'] = 1 if data.sex == "Male" else 0

        if "ATA" in data.chest_pain: input_data.loc[0, 'ChestPainType_ATA'] = 1
        elif "NAP" in data.chest_pain: input_data.loc[0, 'ChestPainType_NAP'] = 1
        elif "TA" in data.chest_pain: input_data.loc[0, 'ChestPainType_TA'] = 1

        if "Normal" in data.resting_ecg: input_data.loc[0, 'RestingECG_Normal'] = 1
        elif "(ST)" in data.resting_ecg: input_data.loc[0, 'RestingECG_ST'] = 1

        input_data.loc[0, 'ExerciseAngina_Y'] = 1 if data.exercise_angina == "Yes" else 0

        if "Flat" in data.st_slope: input_data.loc[0, 'ST_Slope_Flat'] = 1
        elif "Up" in data.st_slope: input_data.loc[0, 'ST_Slope_Up'] = 1

        scaled_features = scaler.transform(input_data)
        prediction = int(knn.predict(scaled_features)[0])
        probabilities = knn.predict_proba(scaled_features)[0]

        return {
            "prediction": prediction,
            "prob_disease": float(probabilities[1] * 100),
            "prob_normal": float(probabilities[0] * 100)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
