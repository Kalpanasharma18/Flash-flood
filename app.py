"""FloodWatch Nepal - Flask web app.   Run:  python app.py   ->  http://localhost:5000"""
import os

from flask import Flask, jsonify, render_template, request

import model_service as ms

app = Flask(__name__)
bundle = ms.load_or_train()
META = bundle["metadata"]

ADVICE = {
    "NORMAL": {"headline": "All clear", "summary": "Readings look routine for the river basin.",
               "steps": ["Continue routine telemetry monitoring.", "No public message is needed.",
                         "Keep logging readings so trends stay visible."]},
    "ELEVATED ALERT": {"headline": "Heightened watch", "summary": "Water conditions are above normal but not yet dangerous.",
                       "steps": ["Increase sensor polling and cross-check with a second gauge.",
                                 "Brief local focal persons and hydropower operators.",
                                 "Watch the surge rate closely: it is the strongest signal."]},
    "WARNING": {"headline": "Prepare to act", "summary": "Conditions are consistent with a developing flood.",
                "steps": ["Alert ward and district disaster officers.",
                          "Pre-position rescue teams and open evacuation routes.",
                          "Keep people away from riverbanks, bridges and low crossings."]},
    "CRITICAL FLASH FLOOD": {"headline": "Act now: flash flood", "summary": "Readings match the critical flash-flood pattern.",
                             "steps": ["Trigger evacuation of low-lying settlements immediately.",
                                       "Close bridges and riverside roads; secure hydropower intakes.",
                                       "Notify downstream stations and emergency services."]},
}
LEVEL_KEY = {"NORMAL": "normal", "ELEVATED ALERT": "elevated", "WARNING": "warning", "CRITICAL FLASH FLOOD": "critical"}
FIELDS = {  # form key -> (model column, label, unit, step)
    "water_level": ("Water Level (m)", "Water level", "m", 0.01),
    "discharge": ("Discharge Rate (m³/s)", "Discharge rate", "m³/s", 1),
    "seismic": ("Seismic Accel (g)", "Seismic acceleration", "g", 0.01),
    "surge": ("Surge Rate (m/30min)", "Surge rate", "m / 30 min", 0.01),
}


@app.context_processor
def inject_globals():
    return {"level_key": LEVEL_KEY}


@app.route("/")
def home():
    sliders = [{"key": k, "label": lab, "unit": unit, "step": step, **META["ranges"][col]}
               for k, (col, lab, unit, step) in FIELDS.items()]
    presets = [{"name": c, "key": LEVEL_KEY[c], **{k: META["presets"][c][col] for k, (col, *_) in FIELDS.items()}}
               for c in META["classes"]]
    return render_template("index.html", meta=META, sliders=sliders, presets=presets,
                           stations=META["stations"], advice=ADVICE, active="home")


@app.route("/insights")
def insights():
    total = sum(sum(r) for r in META["confusion"])
    top = max(META["importance"][0]["value"], 1e-9)
    return render_template("insights.html", meta=META, total=total, top=top, active="insights")


@app.route("/about")
def about():
    return render_template("about.html", meta=META, active="about")


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        values = {col: float(data[k]) for k, (col, *_) in FIELDS.items()}
        station = str(data.get("station", ""))
        if station not in META["stations"]:
            return jsonify(error="Unknown station."), 400
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Please send all four sensor values as numbers."), 400
    values["Station / Location Tag"] = station
    values["District"] = META["stations"][station]
    result = ms.predict(bundle, values)
    result["advice"] = ADVICE[result["label"]]
    result["key"] = LEVEL_KEY[result["label"]]
    result["district"] = values["District"]
    return jsonify(result)


if __name__ == "__main__":
    # Local dev. In production on AWS use gunicorn (see README).
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
