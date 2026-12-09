import json
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

import database
from rules import check_rules
from text_utils import clean_text

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.pkl"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

# How the final risk score is built
ML_WEIGHT = 0.6
RULE_WEIGHT = 0.4
HIGH_RISK_FLOOR = 70      # a fee or personal-data request forces at least this
GENUINE_BELOW = 35
FRAUDULENT_FROM = 65

MIN_TEXT_LENGTH = 40
MAX_TEXT_LENGTH = 20000

app = Flask(__name__)


def load_model():
    if not MODEL_PATH.exists():
        print("WARNING: model/model.pkl not found. Run 'python train_model.py' first.")
        print("The app will use the rule-based checks only until then.")
        return None
    return joblib.load(MODEL_PATH)


model = load_model()
database.init_db()


def get_influential_words(cleaned_text, count=5):
    """Words in this posting that pushed the model towards 'fraudulent'."""
    tfidf = model.named_steps["tfidf"]
    weights = model.named_steps["classifier"].coef_[0]
    feature_names = tfidf.get_feature_names_out()
    vector = tfidf.transform([cleaned_text])

    contributions = []
    for index in vector.nonzero()[1]:
        contributions.append((feature_names[index], vector[0, index] * weights[index]))
    contributions.sort(key=lambda pair: pair[1], reverse=True)
    return [word for word, value in contributions[:count] if value > 0]


def get_ml_result(text):
    """Returns (fraud probability in percent, influential words)."""
    if model is None:
        return None, []
    cleaned = clean_text(text)
    probability = model.predict_proba([cleaned])[0][1]
    return round(probability * 100, 1), get_influential_words(cleaned)


def combine_scores(ml_score, rule_score, findings):
    if ml_score is None:
        risk = rule_score
    else:
        risk = ML_WEIGHT * ml_score + RULE_WEIGHT * rule_score

    if any(finding["severity"] == "high" for finding in findings):
        risk = max(risk, HIGH_RISK_FLOOR)
    return round(min(risk, 100), 1)


def get_label(risk_score):
    if risk_score < GENUINE_BELOW:
        return "Likely Genuine"
    if risk_score < FRAUDULENT_FROM:
        return "Suspicious"
    return "Potentially Fraudulent"


def analyse_posting(text):
    rule_score, findings = check_rules(text)
    ml_score, influential_words = get_ml_result(text)

    reasons = list(findings)
    if ml_score is not None and ml_score >= 50:
        reasons.append({
            "category": "Language pattern",
            "message": f"The wording is similar to fake postings the model learned from "
                       f"(model score {ml_score}%).",
            "weight": 0,
            "severity": "medium",
        })

    risk_score = combine_scores(ml_score, rule_score, findings)
    return {
        "label": get_label(risk_score),
        "risk_score": risk_score,
        "ml_score": ml_score,
        "rule_score": rule_score,
        "reasons": reasons,
        "influential_words": influential_words if ml_score and ml_score >= 40 else [],
        "ml_available": model is not None,
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyse", methods=["POST"])
def analyse():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if len(text) < MIN_TEXT_LENGTH:
        return jsonify(error="Please paste a longer job description (at least a few lines)."), 400
    if len(text) > MAX_TEXT_LENGTH:
        return jsonify(error=f"The text is too long. Please keep it under {MAX_TEXT_LENGTH} characters."), 400

    result = analyse_posting(text)
    result["id"] = database.save_scan(text, result)
    return jsonify(result)


@app.route("/history")
def history():
    return jsonify(database.get_history())


@app.route("/history/<int:scan_id>")
def history_item(scan_id):
    scan = database.get_scan(scan_id)
    if scan is None:
        return jsonify(error="Scan not found."), 404
    return jsonify(scan)


@app.route("/history/<int:scan_id>", methods=["DELETE"])
def delete_history_item(scan_id):
    if not database.delete_scan(scan_id):
        return jsonify(error="Scan not found."), 404
    return jsonify(deleted=True)


@app.route("/history", methods=["DELETE"])
def clear_history():
    database.clear_history()
    return jsonify(cleared=True)


@app.route("/model-info")
def model_info():
    if not METRICS_PATH.exists():
        return jsonify({})
    return jsonify(json.loads(METRICS_PATH.read_text(encoding="utf-8")))


if __name__ == "__main__":
    # Port 5001 because macOS uses 5000 for AirPlay
    app.run(debug=True, port=5001)
