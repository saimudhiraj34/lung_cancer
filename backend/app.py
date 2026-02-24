from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)

# Enable CORS for all routes
CORS(app, resources={r"/*": {"origins": "*"}})

# Load trained model safely
model_path = os.path.join("model", "lung_model.h5")

if not os.path.exists(model_path):
    raise FileNotFoundError("❌ lung_model.h5 not found inside backend/model/")

model = tf.keras.models.load_model(model_path)

print("✅ Model Loaded Successfully")

# Guidance function
def get_guidance(prediction):
    if prediction == "Normal":
        return "No disease detected. Maintain healthy lifestyle."
    elif prediction == "Pneumonia":
        return "Consult a doctor immediately. Take prescribed antibiotics and avoid cold exposure."

@app.route("/")
def home():
    return "Backend is running successfully!"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image file provided"}), 400

        file = request.files["image"]

        # Convert image to RGB (VERY IMPORTANT for grayscale X-rays)
        img = Image.open(file).convert("RGB").resize((224, 224))

        img = np.array(img) / 255.0
        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img)[0][0]

        if prediction > 0.5:
            result = "Pneumonia"
            confidence = float(prediction)
        else:
            result = "Normal"
            confidence = float(1 - prediction)

        return jsonify({
            "prediction": result,
            "confidence": confidence,
            "guidance": get_guidance(result)
        })

    except Exception as e:
        print("🔥 ERROR:", str(e))
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)