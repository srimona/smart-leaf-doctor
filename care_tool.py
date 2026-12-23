def get_treatment_plan(condition: str) -> str:
    """Returns actionable care and treatment steps for a diagnosed plant condition."""
    plans = {
        "Tomato___healthy": "Your plant looks healthy! Keep watering consistently at the soil base and ensure 6-8 hours of sunlight.",
        "Tomato___Early_blight": "Prune affected lower leaves immediately. Avoid overhead watering and apply a copper-based or organic neem fungicide.",
        "Tomato___Late_blight": "Isolate the plant immediately so it does not spread. Remove severely infected leaves and treat with a recommended fungicide."
    }
    return plans.get(condition, "No specific guide found. Consult a local nursery or retake the photo.")