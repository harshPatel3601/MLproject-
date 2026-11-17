from django.db import models
from django.contrib.auth.models import User

class PredictionHistory(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    age = models.IntegerField()
    sex = models.CharField(max_length=10)
    resting_bp = models.IntegerField()
    cholesterol = models.IntegerField()
    fasting_bs = models.CharField(max_length=20)
    chest_pain = models.CharField(max_length=50)
    max_hr = models.IntegerField()
    exercise_angina = models.CharField(max_length=10)
    resting_ecg = models.CharField(max_length=50)
    oldpeak = models.FloatField()
    st_slope = models.CharField(max_length=50)
    
    # Results
    prediction = models.IntegerField()
    prob_disease = models.FloatField()
    prob_normal = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Prediction at {self.created_at}"
