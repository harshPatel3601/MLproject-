from django.shortcuts import render, redirect
from django.http import JsonResponse, HttpResponse
from django.contrib.auth import login, authenticate, logout
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from django.contrib.auth.decorators import login_required
import pandas as pd
import numpy as np
import joblib
import os
import json
from django.conf import settings
from .models import PredictionHistory
from .utils import generate_pdf, get_actionable_feedback

# Load model artifacts.
BASE_DIR = settings.BASE_DIR
try:
    columns = joblib.load(os.path.join(BASE_DIR, 'columns.pkl'))
    scaler = joblib.load(os.path.join(BASE_DIR, 'scaler.pkl'))
    knn = joblib.load(os.path.join(BASE_DIR, 'KNN_heart.pkl'))
except Exception as e:
    columns, scaler, knn = None, None, None
    print(f"Error loading model files: {e}")

def index(request):
    return render(request, 'predictor/index.html')

def register_view(request):
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect('index')
    else:
        form = UserCreationForm()
    return render(request, 'predictor/auth.html', {'form': form, 'title': 'Register'})

def login_view(request):
    if request.method == 'POST':
        form = AuthenticationForm(data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            return redirect('index')
    else:
        form = AuthenticationForm()
    return render(request, 'predictor/auth.html', {'form': form, 'title': 'Login'})

def logout_view(request):
    logout(request)
    return redirect('index')

@login_required
def dashboard(request):
    history = PredictionHistory.objects.filter(user=request.user).order_by('-created_at')
    return render(request, 'predictor/dashboard.html', {'history': history})

def predict(request):
    if request.method == 'POST':
        try:
            # Extract form data
            age = int(request.POST.get('age', 54))
            sex = request.POST.get('sex', 'Male')
            fasting_bs = request.POST.get('fasting_bs', 'No')
            resting_bp = int(request.POST.get('resting_bp', 130))
            cholesterol = int(request.POST.get('cholesterol', 240))
            chest_pain = request.POST.get('chest_pain', 'ASY')
            max_hr = int(request.POST.get('max_hr', 140))
            exercise_angina = request.POST.get('exercise_angina', 'No')
            resting_ecg = request.POST.get('resting_ecg', 'Normal')
            oldpeak = float(request.POST.get('oldpeak', 1.0))
            st_slope = request.POST.get('st_slope', 'Flat')

            # Check if ML Service API is available
            ml_api_url = os.environ.get('ML_API_URL')
            
            if ml_api_url:
                import requests
                # Hit the FastAPI Microservice
                api_data = {
                    "age": age, "sex": sex, "resting_bp": resting_bp, "cholesterol": cholesterol,
                    "fasting_bs": fasting_bs, "max_hr": max_hr, "oldpeak": oldpeak,
                    "chest_pain": chest_pain, "resting_ecg": resting_ecg,
                    "exercise_angina": exercise_angina, "st_slope": st_slope
                }
                response = requests.post(ml_api_url, json=api_data)
                if response.status_code == 200:
                    api_result = response.json()
                    prediction = api_result['prediction']
                    prob_disease = api_result['prob_disease']
                    prob_normal = api_result['prob_normal']
                else:
                    raise Exception(f"ML API Error: {response.text}")
            else:
                # Feature Vector Construction (Local Fallback)
                input_data = pd.DataFrame(0.0, index=[0], columns=columns)
                input_data.loc[0, 'Age'] = age
                input_data.loc[0, 'RestingBP'] = resting_bp
                input_data.loc[0, 'Cholesterol'] = cholesterol
                input_data.loc[0, 'FastingBS'] = 1 if "Yes" in fasting_bs else 0
                input_data.loc[0, 'MaxHR'] = max_hr
                input_data.loc[0, 'Oldpeak'] = oldpeak
                input_data.loc[0, 'Sex_M'] = 1 if sex == "Male" else 0

                if "ATA" in chest_pain: input_data.loc[0, 'ChestPainType_ATA'] = 1
                elif "NAP" in chest_pain: input_data.loc[0, 'ChestPainType_NAP'] = 1
                elif "TA" in chest_pain: input_data.loc[0, 'ChestPainType_TA'] = 1

                if "Normal" in resting_ecg: input_data.loc[0, 'RestingECG_Normal'] = 1
                elif "(ST)" in resting_ecg: input_data.loc[0, 'RestingECG_ST'] = 1

                input_data.loc[0, 'ExerciseAngina_Y'] = 1 if exercise_angina == "Yes" else 0

                if "Flat" in st_slope: input_data.loc[0, 'ST_Slope_Flat'] = 1
                elif "Up" in st_slope: input_data.loc[0, 'ST_Slope_Up'] = 1

                # Scaling & Model Inference
                scaled_features = scaler.transform(input_data)
                prediction = int(knn.predict(scaled_features)[0])
                probabilities = knn.predict_proba(scaled_features)[0]

                prob_disease = probabilities[1] * 100
                prob_normal = probabilities[0] * 100
            
            data_dict = {
                'age': age, 'sex': sex, 'fasting_bs': fasting_bs, 'resting_bp': resting_bp,
                'cholesterol': cholesterol, 'chest_pain': chest_pain, 'max_hr': max_hr,
                'exercise_angina': exercise_angina, 'resting_ecg': resting_ecg,
                'oldpeak': oldpeak, 'st_slope': st_slope, 'prediction': prediction,
                'prob_disease': prob_disease, 'prob_normal': prob_normal
            }
            
            feedback = get_actionable_feedback(data_dict)

            # Save to history if logged in
            history_id = None
            if request.user.is_authenticated:
                hist = PredictionHistory.objects.create(
                    user=request.user,
                    age=age, sex=sex, resting_bp=resting_bp, cholesterol=cholesterol,
                    fasting_bs=fasting_bs, chest_pain=chest_pain, max_hr=max_hr,
                    exercise_angina=exercise_angina, resting_ecg=resting_ecg,
                    oldpeak=oldpeak, st_slope=st_slope, prediction=prediction,
                    prob_disease=prob_disease, prob_normal=prob_normal
                )
                history_id = hist.id

            return JsonResponse({
                'success': True,
                'prediction': prediction,
                'prob_disease': prob_disease,
                'prob_normal': prob_normal,
                'feedback': feedback,
                'history_id': history_id
            })
        except Exception as e:
            return JsonResponse({'success': False, 'error': str(e)})

    return JsonResponse({'success': False, 'error': 'Invalid request method'})

def download_report(request, history_id):
    try:
        hist = PredictionHistory.objects.get(id=history_id)
        # Verify ownership or make it public if you want, let's keep it simple
        data_dict = {
            'age': hist.age, 'sex': hist.sex, 'fasting_bs': hist.fasting_bs, 'resting_bp': hist.resting_bp,
            'cholesterol': hist.cholesterol, 'chest_pain': hist.chest_pain, 'max_hr': hist.max_hr,
            'exercise_angina': hist.exercise_angina, 'resting_ecg': hist.resting_ecg,
            'oldpeak': hist.oldpeak, 'st_slope': hist.st_slope, 'prediction': hist.prediction,
            'prob_disease': hist.prob_disease, 'prob_normal': hist.prob_normal
        }
        data_dict['feedback'] = get_actionable_feedback(data_dict)
        
        pdf_buffer = generate_pdf(data_dict)
        response = HttpResponse(pdf_buffer, content_type='application/pdf')
        response['Content-Disposition'] = f'attachment; filename="Heart_Guard_Report_{hist.id}.pdf"'
        return response
    except Exception as e:
        return HttpResponse(f"Error generating report: {e}")
