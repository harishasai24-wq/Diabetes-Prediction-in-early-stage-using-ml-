import pandas as pd
import joblib
from PIL import Image

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from data.config import thresholds

# -----------------------------
# Load Data
# -----------------------------
data = pd.read_csv("datasets/diabetes.csv")

X = data[['Pregnancies', 'Glucose', 'Insulin', 'BMI', 'Age']]
y = data['Outcome']

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("model.pkl")

# -----------------------------
# Predictions
# -----------------------------
y_score = model.predict_proba(X)[:, 1]
y_pred = (y_score >= thresholds).astype(int)

# -----------------------------
# Performance Metrics
# -----------------------------
accuracy_result = round(accuracy_score(y, y_pred) * 100, 2)

precision_result = round(
    precision_score(y, y_pred, average="weighted") * 100, 2
)

recall_result = round(
    recall_score(y, y_pred, average="weighted") * 100, 2
)

f1_result = round(
    f1_score(y, y_pred, average="weighted") * 100, 2
)

roc_auc = round(
    roc_auc_score(y, y_score) * 100, 2
)

# -----------------------------
# Page Icon
# -----------------------------
page_icon = Image.open("image/page_icon.jpeg")
