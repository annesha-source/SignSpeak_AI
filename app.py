from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import traceback
import os

from model import predict
from hand_detector import detect_hand, crop_hand

app = Flask(__name__)

# ==========================
# Home
# ==========================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/workflow")
def workflow():
    return render_template("workflow.html")


@app.route("/performance")
def performance():
    return render_template("performance.html")


@app.route("/results")
def results():
    return render_template("results.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")


@app.route("/demo")
def demo():
    return render_template("demo.html")


# ==========================
# AI Prediction API
# ==========================

@app.route("/predict", methods=["POST"])
def predict_api():
    print("========== PREDICT REQUEST ==========")
    try:

        if "frame" not in request.files:
            return jsonify({
                "word": "No Frame",
                "confidence": 0
            })

        file = request.files["frame"]

        img = np.frombuffer(
            file.read(),
            np.uint8
        )

        frame = cv2.imdecode(
            img,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            return jsonify({
                "word": "Invalid Frame",
                "confidence": 0
            })

        # -----------------------------
        # Hand Detection
        # -----------------------------

        results = detect_hand(frame)

        hand = crop_hand(frame, results)

        if hand is None:

            return jsonify({
                "word": "No Hand",
                "confidence": 0
            })

        # -----------------------------
        # Prediction
        # -----------------------------

        rgb = cv2.cvtColor(
            hand,
            cv2.COLOR_BGR2RGB
        )

        word, confidence = predict(rgb)

        return jsonify({

            "word": word,

            "confidence": confidence

        })

    except Exception:

        traceback.print_exc()

        return jsonify({

            "word": "Error",

            "confidence": 0

        })


# ==========================
# 404
# ==========================

@app.errorhandler(404)
def page_not_found(e):
    return render_template("404.html"), 404


# ==========================
# Main
# ==========================

if __name__ == "__main__":

    print("================================")
    print("SignSpeak AI Started")
    print("================================")

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=True
    )