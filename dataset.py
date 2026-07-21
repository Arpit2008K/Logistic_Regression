import streamlit as st
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

df=pd.read_csv('heart.csv')
X=df.drop('HeartDisease',axis=1)
Y=df['HeartDisease']
X=pd.get_dummies(X)

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.20,random_state=42)
print("X_train shape:",X_train.shape)
print("X_test shape:",X_test.shape)
print("Y_train shape:",Y_train.shape)
print("Y_train shape:",Y_test.shape)

model=LogisticRegression(max_iter=100000)
model.fit(X_train,Y_train)

Y_pred=model.predict(X_test)
print("Actual Values:")
print(Y_test.head(10))
print("Predicted Values:")
print(Y_pred[:10])

cm=confusion_matrix(Y_test,Y_pred)
print("Confusion Matrix:")
print(cm)
TN, FP, FN, TP = cm.ravel()
print("True Negative (TN):", TN)
print("False Positive (FP):", FP)
print("False Negative (FN):", FN)
print("True Positive (TP):", TP)

print("Accuracy:",accuracy_score(Y_test,Y_pred))
print("Precision:",precision_score(Y_test,Y_pred))
print("Recall:",recall_score(Y_test,Y_pred))
print("F1_Score:",f1_score(Y_test,Y_pred))
print("Classification report:")
print(classification_report(Y_test,Y_pred))


joblib.dump(model, "heart_model.pkl")
joblib.dump(X.columns.to_list(), "columns.pkl")

models=joblib.load("heart_model.pkl")
columns=joblib.load("columns.pkl")
sample = {
    "Age": 40,
    "Sex": "M",
    "ChestPainType": "ATA",
    "RestingBP": 120,
    "Cholesterol": 200,
    "FastingBS": 0,
    "RestingECG": "Normal",
    "MaxHR": 170,
    "ExerciseAngina": "N",
    "Oldpeak": 0.0,
    "ST_Slope": "Up"
}
sample_df=pd.DataFrame([sample])
sample_df=pd.get_dummies(sample_df)
sample_df = sample_df.reindex(columns=columns, fill_value=0)
pred=model.predict(sample_df)
if pred[0] == 1:
    print("Prediction: Heart Disease Detected")
else:
    print("Prediction: No Heart Disease")