# 🫀 Heart Guard AI - Clinical Decision Support System

[![Live Demo](https://img.shields.io/badge/Live_Demo-heart--guard--ai-brightgreen?style=for-the-badge&logo=render)](https://heart-guard-ai-yk63.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Django](https://img.shields.io/badge/Django-5.2+-092E20?style=for-the-badge&logo=django&logoColor=white)](https://djangoproject.com)
[![Render](https://img.shields.io/badge/Deployed%20on-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://render.com)

**Heart Guard AI** is an end-to-end Machine Learning web application designed to assess cardiac disease risk based on clinical parameters and patient vitals. It integrates an in-process KNN classification model, actionable AI recommendations powered by Google Gemini, automated PDF clinical reports, and persistent history tracking with user authentication.

---

## 🌐 Live Application
* **Production URL:** [https://heart-guard-ai-yk63.onrender.com](https://heart-guard-ai-yk63.onrender.com)

---

## 🚀 Key Features

* **Instant Risk Probability:** Real-time ML inference estimating cardiac disease risk percentage vs. normal profile.
* **AI Actionable Advice:** Generates personalized medical guidance using the Google Gemini API (with deterministic fallback).
* **PDF Report Generation:** One-click downloadable clinical reports formatted with patient vitals and findings.
* **User Accounts & Dashboard:** Secure user registration, login, and longitudinal risk history trend charts.
* **Modern UI:** Responsive, dark-mode glassmorphic interface with animated vitals indicators.
* **Production-Ready Architecture:** Configured with WhiteNoise for static assets, PostgreSQL on Render, and Gunicorn WSGI.

---

## 🛠️ Tech Stack

* **Backend & Web:** Django 5.2, Gunicorn, WhiteNoise
* **Machine Learning:** Scikit-Learn (K-Nearest Neighbors), Pandas, NumPy, Joblib
* **Generative AI:** Google Gemini API (`gemini-1.5-flash`)
* **Database:** PostgreSQL (Production) / SQLite (Local Dev)
* **Reporting:** ReportLab (PDF Generation)
* **Deployment:** Render (Web Service + Managed PostgreSQL)

---

## 📦 Project Structure

```text
├── heart_project/         # Django project configuration & settings
├── predictor/             # Core application (views, models, templates, utils)
│   ├── templates/         # Glassmorphic UI templates (index, dashboard, auth)
│   ├── models.py          # PredictionHistory schema
│   ├── utils.py           # ReportLab PDF generator & Gemini AI integration
│   └── views.py           # ML inference handler & authentication
├── ml_service/            # Optional standalone FastAPI microservice
├── KNN_heart.pkl          # Trained K-Nearest Neighbors model
├── scaler.pkl             # Feature StandardScaler
├── columns.pkl            # Expected feature column layout
├── build.sh               # Render build automation script
├── render.yaml            # Render infrastructure-as-code blueprint
├── requirements.txt       # Project Python dependencies
└── manage.py              # Django management script
```

---

## 💻 Local Setup & Development

1. **Clone the repository:**
   ```bash
   git clone https://github.com/harshPatel3601/MLproject-.git
   cd MLproject-
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Create a `.env` file in the root directory:
   ```env
   SECRET_KEY=your-secret-key
   DEBUG=True
   GEMINI_API_KEY=your-gemini-api-key
   ```

5. **Run migrations & start server:**
   ```bash
   python manage.py migrate
   python manage.py runserver
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.
