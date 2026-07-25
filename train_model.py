# file: train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Load the dataset
data = pd.read_csv('sign_data.csv')

# Split features and labels
X = data.iloc[:, :-1]  # landmark features
y = data.iloc[:, -1]   # labels (A-Z)

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# Evaluate accuracy
acc = model.score(X_test, y_test)
print(f"Model trained with accuracy: {acc:.2f}")

# Save model
joblib.dump(model, "sign_model_knn.pkl")
