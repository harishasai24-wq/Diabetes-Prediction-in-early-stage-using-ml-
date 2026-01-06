import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.metrics import roc_auc_score
from function.model import Model

# Load data
data = pd.read_csv('datasets/diabetes.csv')

X = data[['Pregnancies', 'Glucose', 'Insulin', 'BMI', 'Age']]
y = data['Outcome']

# Start MLflow experiment
mlflow.set_experiment("Diabetes_Prediction")
mlflow.start_run()

# Train model
Model.fit(X, y)

# Predictions
y_pred = Model.predict_proba(X)[:, 1]
roc_auc = roc_auc_score(y, y_pred)

# Logs
mlflow.log_metric("roc_auc", roc_auc)
mlflow.log_param("features", "Pregnancies, Glucose, Insulin, BMI, Age")
mlflow.log_param("model_type", Model.__class__.__name__)

# Save model
joblib.dump(Model, "model.pkl")

# Log model to MLflow
mlflow.sklearn.log_model(Model, "diabetes_model")

mlflow.end_run()

print("ROC_AUC Score:", round(roc_auc * 100, 2))
