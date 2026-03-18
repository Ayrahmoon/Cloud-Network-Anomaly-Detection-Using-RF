import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import  classification_report, confusion_matrix
import joblib

#-----------------------
# Load Preprocessed Data
#-----------------------
X_train = pd.read_csv("../data/processed/X_train.csv")
X_test = pd.read_csv("../data/processed/X_test.csv")
y_train = pd.read_csv("../data/processed/y_train.csv").values.ravel()
y_test = pd.read_csv("../data/processed/y_test.csv").values.ravel()

#-----------------------
# Initialize Model
#-----------------------
rf_model = RandomForestClassifier(
  n_estimators=100,
  random_state=42,
  class_weight="balanced",
)

#-----------------------
# Train Model
#-----------------------
rf_model.fit(X_train, y_train)

#-----------------------
# Predictions
#-----------------------
y_pred = rf_model.predict(X_test)

#-----------------------
# Evaluation
#-----------------------
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

#-----------------------
# Save Model
#-----------------------
joblib.dump(rf_model, "../data/processed/random_forest_model.pkl")

0
import matplotlib.pyplot as plt

importances = rf_model.feature_importances_
feature_names = X_train.columns

plt.barh(feature_names, importances)
plt.xlabel("Feature Importance")
plt.ylabel("Random Forest Feature importance")
plt.show()