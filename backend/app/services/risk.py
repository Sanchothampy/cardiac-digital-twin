"""CHA2DS2-VASc stroke-risk score from EHR data."""

# Adjusted annual stroke risk (%) without anticoagulation, by score (Friberg et al., 2012)
ANNUAL_STROKE_RISK = [0.2, 0.6, 2.2, 3.2, 4.8, 7.2, 9.7, 11.2, 10.8, 12.2]
EHR_POINTS = {"chf": 1, "htn": 1, "dm": 1, "stroke": 2, "vasc": 1}


def cha2ds2_vasc(age: int, sex: str, ehr: dict) -> dict:
    score = sum(p for k, p in EHR_POINTS.items() if ehr.get(k))
    score += 2 if age >= 75 else 1 if age >= 65 else 0
    female = sex.upper() == "F"
    score += 1 if female else 0
    threshold = 3 if female else 2  # ESC 2020: OAC recommended at >=2 (men) / >=3 (women)
    return {
        "score": score,
        "annual_stroke_risk_pct": ANNUAL_STROKE_RISK[min(score, 9)],
        "anticoagulation_threshold_met": score >= threshold,
    }
