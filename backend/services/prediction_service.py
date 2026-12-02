def calculate_risk(duration_minutes, intensity, previous_injuries=0):
    """
    Transparent baseline screening score.
    This is NOT a clinically validated injury probability.
    """

    duration = max(0, min(float(duration_minutes), 240))
    intensity = max(0, min(float(intensity), 10))
    injuries = max(0, min(int(previous_injuries), 10))

    score = (
        duration / 240 * 35
        + intensity / 10 * 45
        + min(injuries, 3) / 3 * 20
    )

    score = round(min(score, 100), 2)

    if score >= 70:
        level = "High"
    elif score >= 40:
        level = "Moderate"
    else:
        level = "Low"

    return {
        "risk_score": score,
        "risk_level": level,
        "method": "Baseline workload screening heuristic",
        "is_trained_ml": False,
        "disclaimer": "Not a clinically validated injury probability."
    }
