import pickle
from flask import Flask, render_template, request, jsonify
import numpy as np
from typing import Dict, List, Tuple, Optional

app = Flask(__name__)

# Load trained model components
try:
    model = pickle.load(open("trained_model.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))
    le = pickle.load(open("le.pkl", "rb"))
except FileNotFoundError as e:
    raise Exception(f"Model files not found: {e}. Please ensure trained_model.pkl, scaler.pkl, and le.pkl exist.")

# Features used in the model (Transit Only)
FEATURES = ["koi_period", "koi_duration", "koi_depth", "koi_model_snr"]
VISUALIZATION_FEATURES = ["koi_prad", "koi_teq", "koi_insol"]

# Feature display names for better UX
FEATURE_LABELS = {
    "koi_period": "Orbital Period (days)",
    "koi_duration": "Transit Duration (hours)",
    "koi_depth": "Transit Depth (ppm)",
    "koi_model_snr": "Signal-to-Noise Ratio",
    "koi_prad": "Planet Radius (Earth radii)",
    "koi_teq": "Equilibrium Temperature (K)",
    "koi_insol": "Insolation Flux (Earth = 1)"
}


def validate_input(form_data: Dict) -> Tuple[bool, Optional[str]]:
    """Validate form input data."""
    required_fields = FEATURES + VISUALIZATION_FEATURES
    
    for field in required_fields:
        if field not in form_data or not form_data[field]:
            return False, f"Missing required field: {field}"
        
        try:
            value = float(form_data[field])
            # Basic range validation
            if value < 0 and field != "koi_depth":
                return False, f"{field} must be non-negative"
        except ValueError:
            return False, f"Invalid numeric value for {field}"
    
    return True, None


def get_prediction(input_values: List[float]) -> Tuple[str, Dict[str, float]]:
    """Generate prediction and probabilities from input features."""
    # Scale the input (only the model features, not visualization features)
    X = scaler.transform([input_values[:len(FEATURES)]])
    
    # Predict class
    pred_class_encoded = model.predict(X)[0]
    pred_class = le.inverse_transform([pred_class_encoded])[0]
    
    # Get probabilities
    pred_proba = model.predict_proba(X)[0]
    prob_dict = dict(zip(
        le.inverse_transform(range(len(pred_proba))),
        [round(p * 100, 1) for p in pred_proba]  # Convert to percentage
    ))
    
    return pred_class, prob_dict


def prepare_planet_data(form_data: Dict) -> Dict[str, float]:
    """Prepare planet visualization data with normalized values."""
    radius = float(form_data.get("koi_prad", 1.0))
    temp = float(form_data.get("koi_teq", 288))
    insol = float(form_data.get("koi_insol", 1.0))
    
    return {
        "radius": min(max(radius, 0.1), 20),  # Clamp radius for visualization
        "temp": temp,
        "insol": insol,
        "displayRadius": radius,
        "displayTemp": temp,
        "displayInsol": insol
    }


@app.route("/", methods=["GET", "POST"])
def index():
    """Main route for the exoplanet prediction interface."""
    context = {
        "FEATURES": FEATURES,
        "FEATURE_LABELS": FEATURE_LABELS,
        "prediction": None,
        "probabilities": None,
        "planet_data": None,
        "error": None
    }

    if request.method == "POST":
        # Validate input
        is_valid, error_msg = validate_input(request.form)
        
        if not is_valid:
            context["error"] = error_msg
            return render_template("index.html", **context)
        
        try:
            # Get input values
            input_values = [float(request.form[feature]) for feature in FEATURES]
            
            # Get prediction
            pred_class, prob_dict = get_prediction(input_values)
            
            # Prepare visualization data
            planet_data = prepare_planet_data(request.form)
            
            context.update({
                "prediction": pred_class,
                "probabilities": prob_dict,
                "planet_data": planet_data
            })
            
        except Exception as e:
            context["error"] = f"Prediction error: {str(e)}"
            app.logger.error(f"Prediction error: {e}")

    return render_template("index.html", **context)


@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors."""
    return render_template("index.html", error="Page not found"), 404


@app.errorhandler(500)
def server_error(e):
    """Handle 500 errors."""
    app.logger.error(f"Server error: {e}")
    return render_template("index.html", error="Internal server error"), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)