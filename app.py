# app.py
import os
import random
from flask import Flask, render_template, request, url_for
import joblib
import numpy as np

# Paths
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "outfit_model.joblib")
ENCODERS_PATH = os.path.join(MODEL_DIR, "encoders.joblib")
IMAGE_ROOT = "static/images"

app = Flask(__name__)

# Load model and encoders
try:
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    print("✅ Model and encoders loaded successfully.")
except Exception as e:
    print("⚠️ Error loading model or encoders:", e)
    model = None
    encoders = None

FEATURES = ['color_preference', 'style_preference', 'occasion', 'mood']
TARGET = 'outfit_category'

# 🧩 Utility: Pick random image by category + gender
def pick_random_image_for_category(category_name, gender="Unisex"):
    """Return relative static path to a random image for predicted category filtered by gender."""
    gender_folder = gender.lower()
    category_folder = category_name.lower()

    # Try gender-specific folder first
    folder = os.path.join(IMAGE_ROOT, gender_folder, category_folder)

    # Fallback: use category-only folder if gender folder not found
    if not os.path.isdir(folder):
        folder = os.path.join(IMAGE_ROOT, category_folder)

    if not os.path.isdir(folder):
        print(f"⚠️ Folder not found: {folder}")
        return None

    images = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
    if not images:
        print(f"⚠️ No images found in: {folder}")
        return None

    chosen = random.choice(images)
    rel_path = f"images/{gender_folder}/{category_folder}/{chosen}" if os.path.isdir(os.path.join(IMAGE_ROOT, gender_folder)) else f"images/{category_folder}/{chosen}"
    return url_for('static', filename=rel_path)

# 🏠 Home Page — Quiz
@app.route("/")
def home():
    try:
        color_choices = list(encoders['color_preference'].classes_)
        style_choices = list(encoders['style_preference'].classes_)
        occasion_choices = list(encoders['occasion'].classes_)
        mood_choices = list(encoders['mood'].classes_)
    except Exception:
        # fallback default values
        color_choices = ["Bright", "Neutral", "Dark"]
        style_choices = ["Casual", "Sporty", "Trendy", "Classic", "Minimal"]
        occasion_choices = ["Office", "Party", "Outing", "Gym", "Date", "Meeting", "Brunch", "Concert", "Dinner", "Picnic"]
        mood_choices = ["Happy", "Calm", "Active", "Excited", "Relaxed", "Focused", "Energetic", "Adventurous", "Romantic"]

    return render_template("index.html",
                           color_choices=color_choices,
                           style_choices=style_choices,
                           occasion_choices=occasion_choices,
                           mood_choices=mood_choices)

# 🔮 Prediction Route
@app.route("/predict", methods=["POST"])
def predict():
    if model is None or encoders is None:
        return "⚠️ Model not loaded. Please train using train_model.py first."

    form = request.form
    gender = form.get("gender", "Unisex")
    user_vals = [form.get(f) for f in FEATURES]

    try:
        # Encode form inputs
        encoded = []
        for i, feat in enumerate(FEATURES):
            le = encoders[feat]
            val = user_vals[i]
            if val not in list(le.classes_):
                encoded.append(0)  # fallback if unseen
            else:
                encoded.append(int(le.transform([val])[0]))

        X = np.array(encoded).reshape(1, -1)
        pred_code = model.predict(X)[0]
        outfit_label = encoders[TARGET].inverse_transform([pred_code])[0]
        print(f"🧠 Predicted Outfit: {outfit_label} for gender: {gender}")

    except Exception as e:
        print("⚠️ Prediction error:", e)
        outfit_label = "Casual"

    # pick random image based on gender
    image_url = pick_random_image_for_category(outfit_label, gender)
    if image_url is None:
        image_url = url_for('static', filename='images/placeholder.jpg')

    return render_template("result.html",
                           outfit_label=outfit_label,
                           image_url=image_url,
                           gender=gender)

if __name__ == "__main__":
    app.run(debug=True)
