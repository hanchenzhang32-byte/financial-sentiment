"""Flask API.  POST /predict  {"sentence": "..."}  ->  {"label": ..., "probabilities": {...}}"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask, jsonify, request

from src.predict import SentimentPredictor


def create_app(predictor=None):
    app = Flask(__name__)
    app.predictor = predictor or SentimentPredictor()

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.post("/predict")
    def predict():
        data = request.get_json(silent=True) or {}
        sentence = data.get("sentence")
        if not isinstance(sentence, str) or not sentence.strip():
            return jsonify({"error": "send JSON like {\"sentence\": \"Profit rose 10%.\"}"}), 400
        if len(sentence) > 2000:
            return jsonify({"error": "sentence is too long (max 2000 characters)"}), 400
        return jsonify(app.predictor.predict(sentence))

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=8000)
