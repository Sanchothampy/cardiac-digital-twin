from fastapi.testclient import TestClient

from app.services.risk import cha2ds2_vasc


def test_cha2ds2_vasc():
    # 78-year-old man with hypertension, diabetes, prior stroke: 1 + 1 + 2 + 2 = 6
    r = cha2ds2_vasc(78, "M", {"htn": 1, "dm": 1, "stroke": 1})
    assert r["score"] == 6 and r["annual_stroke_risk_pct"] == 9.7 and r["anticoagulation_threshold_met"]
    # 66-year-old woman with diabetes: 1 + 1 + 1 = 3 -> threshold for women is 3
    assert cha2ds2_vasc(66, "F", {"dm": 1})["score"] == 3
    assert cha2ds2_vasc(40, "M", {})["score"] == 0


def test_ingest_and_dashboard_view():
    from app.database import Base, SessionLocal, engine
    from app.main import app
    from app.models import Patient
    from app.synthetic import EcgGenerator

    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        db.add(Patient(id="t1", name="Test Patient", age=70, sex="F", device_key="k1",
                       ehr={"htn": 1}, baseline={"hr": 70, "hrv": 30, "spo2": 97, "qtc": 430, "n": 50}))
        db.commit()

    with TestClient(app) as c:
        assert c.post("/api/ingest", json={"patient_id": "t1", "ecg": [0.0]}, headers={"X-Device-Key": "bad"}).status_code == 401
        g = EcgGenerator("af", 120, seed=3)
        analysed = False
        for _ in range(11):
            r = c.post("/api/ingest", json={"patient_id": "t1", "fs": 250, "ecg": g.chunk(1.0).tolist(), "spo2": 95},
                       headers={"X-Device-Key": "k1"})
            assert r.status_code == 200
            analysed |= r.json()["analysed"]
        assert analysed
        v = c.get("/api/patients/t1").json()
        assert v["rhythm"] == "af" and v["status"] == "crit" and v["alerts"]
        alert_id = v["alerts"][0]["id"]
        assert c.post(f"/api/alerts/{alert_id}/ack").json()["acked"] is True
        assert len(c.get("/api/patients/t1/trend").json()) == 145
        assert c.patch("/api/patients/t1/ehr", json={"dm": 1}).json()["dm"] == 1
        assert c.get("/api/patients/t1/risk").json()["score"] == 4  # htn + dm + age 65-74 + female
