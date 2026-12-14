import numpy as np
import pytest

from app.services import signal as sig
from app.services.inference import Analyzer
from app.services.twin import assess, update_baseline
from app.synthetic import EcgGenerator

FS = 250


def ecg(rhythm, hr, seconds=10, seed=1):
    g = EcgGenerator(rhythm, hr, fs=FS, seed=seed)
    g.chunk(2.0)  # skip start-up
    return g.chunk(seconds)


@pytest.mark.parametrize("hr", [50, 72, 110])
def test_heart_rate(hr):
    f = sig.features(ecg("normal", hr), FS)
    assert f["hr"] == pytest.approx(hr, rel=0.08)


def test_af_is_irregular_and_normal_is_regular():
    assert sig.features(ecg("af", 110), FS)["rr_cv"] > 0.12
    assert sig.features(ecg("normal", 72), FS)["rr_cv"] < 0.06


def test_signal_quality_flat_line():
    assert sig.quality(np.zeros(FS * 10), FS) == "None"


@pytest.mark.parametrize("rhythm,hr,expected", [("normal", 72, "normal"), ("af", 118, "af"), ("brady", 44, "brady"), ("pvc", 84, "pvc"), ("lqt", 74, "lqt")])
def test_rule_classifier(rhythm, hr, expected):
    a = Analyzer(model_path=None)
    out = a.analyse(ecg(rhythm, hr), FS)
    assert out["top"] == expected
    assert len(out["cam"]) == FS * 10


def test_baseline_learns_and_af_alerts():
    b = {}
    for _ in range(20):
        b = update_baseline(b, {"hr": 70, "hrv": 30, "spo2": 97, "qtc": 430})
    assert b["hr"] == pytest.approx(70)
    status, findings = assess({"hr": 120, "spo2": 96, "qtc": 440}, {"af": 0.9}, b)
    assert status == "crit"
    assert {c for c, _, _ in findings} >= {"af", "tachy"}


def test_p_wave_consistency_separates_af_from_sinus_and_pvc():
    sinus = sig.features(ecg("normal", 72), FS)["p_ratio"]
    pvc = sig.features(ecg("pvc", 84), FS)["p_ratio"]
    af = sig.features(ecg("af", 118), FS)["p_ratio"]
    assert sinus > 0.8 and pvc > 0.8 and af < 0.5


def test_qtc_normal_vs_long():
    assert 380 < sig.features(ecg("normal", 72), FS)["qtc"] < 450
    assert sig.features(ecg("lqt", 74), FS)["qtc"] > 470
