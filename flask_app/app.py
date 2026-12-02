"""Flask API for bank loan propensity scoring."""

from __future__ import annotations

import sys
from pathlib import Path

from flask import Flask, jsonify, request

# Allow `python flask_app/app.py` as well as `python -m flask_app.app` from the repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict_customer  # noqa: E402

app = Flask(__name__)


@app.get("/")
def home():
    """Health endpoint."""
    return jsonify(
        {
            "service": "Bank Loan Propensity Prediction API",
            "status": "running",
            "version": "2.0.0",
        }
    )


@app.post("/predict")
def predict():
    """Return a customer-level loan propensity score."""
    customer_data = request.get_json(silent=True)

    if not customer_data:
        return jsonify({"success": False, "error": "Request body must be valid JSON."}), 400

    try:
        result = predict_customer(customer_data)
        return jsonify({"success": True, "result": result})
    except Exception as exc:  # Flask returns the validation message to API users.
        return jsonify({"success": False, "error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
