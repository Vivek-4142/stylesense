# train_model.py
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib

# Paths
DATA_PATH = "data/outfit_dataset.csv"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "outfit_model.joblib")
ENCODERS_PATH = os.path.join(MODEL_DIR, "encoders.joblib")

os.makedirs(MODEL_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)
print(f"Loaded dataset with shape: {df.shape}")

# Features and target
FEATURES = ['color_preference', 'style_preference', 'occasion', 'mood']
TARGET = 'outfit_category'

# Fit LabelEncoders for each categorical column (features + target)
encoders = {}
for col in FEATURES + [TARGET]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le
    print(f"Fitted encoder for '{col}': {list(le.classes_)}")

# Split
X = df[FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

# Train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=encoders[TARGET].classes_))

# Save model and encoders
joblib.dump(model, MODEL_PATH)
joblib.dump(encoders, ENCODERS_PATH)
print(f"Saved model to: {MODEL_PATH}")
print(f"Saved encoders to: {ENCODERS_PATH}")
