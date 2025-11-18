import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE


df = pd.read_csv("indian_liver_patient.csv")
df.rename(columns={'Dataset': 'Liver_Disease'}, inplace=True)


df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

df['Albumin_and_Globulin_Ratio'] = df['Albumin_and_Globulin_Ratio'].fillna(
    df['Albumin_and_Globulin_Ratio'].mean())

df['Liver_Disease'] = df['Liver_Disease'].map({1: 1, 2: 0})

X = df.drop('Liver_Disease', axis=1)
y = df['Liver_Disease']


smote = SMOTE()
X_res, y_res = smote.fit_resample(X, y)


X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# --------------------------------
# Prediction & Evaluation
# --------------------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "model/liver_model.pkl")
print("Model saved to model/liver_model.pkl")
