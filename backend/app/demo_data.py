"""Sample patients used by scripts/seed.py and scripts/simulate_devices.py.

All names and records are fictional.
"""

PATIENTS = [
    dict(id="rm", name="Rajan Menon", age=78, sex="M", condition="Post-stroke, bedridden", location="Home, Kochi",
         device_label="Chest patch ECG", bp="142/88", ehr=dict(chf=0, htn=1, dm=1, stroke=1, vasc=0),
         baseline=dict(hr=72, hrv=34, spo2=96, qtc=440, n=200),
         sim=dict(rhythm="normal", hr=72, spo2=96, switch_after=90, switch_to=("af", 118, 93))),
    dict(id="li", name="Lakshmi Iyer", age=71, sex="F", condition="Heart failure (HFmrEF), limited mobility",
         location="Home, Chennai", device_label="Wrist ECG band", bp="128/76",
         ehr=dict(chf=1, htn=1, dm=0, stroke=0, vasc=1), baseline=dict(hr=76, hrv=29, spo2=96, qtc=446, n=200),
         sim=dict(rhythm="pvc", hr=84, spo2=95)),
    dict(id="jv", name="Joseph Varghese", age=83, sex="M", condition="Hypertension, on bisoprolol",
         location="Care home, Thrissur", device_label="Chest patch ECG", bp="118/70",
         ehr=dict(chf=0, htn=1, dm=0, stroke=0, vasc=0), baseline=dict(hr=58, hrv=25, spo2=96, qtc=428, n=200),
         sim=dict(rhythm="brady", hr=46, spo2=96)),
    dict(id="fs", name="Fatima Sheikh", age=66, sex="F", condition="On azithromycin for pneumonia",
         location="Home, Hyderabad", device_label="Chest patch ECG", bp="124/80",
         ehr=dict(chf=0, htn=0, dm=1, stroke=0, vasc=0), baseline=dict(hr=70, hrv=33, spo2=97, qtc=438, n=200),
         sim=dict(rhythm="lqt", hr=74, spo2=95)),
    dict(id="ak", name="Anil Kumar", age=74, sex="M", condition="Post-MI, 8 months", location="Home, Bengaluru",
         device_label="Chest patch ECG", bp="122/78", ehr=dict(chf=0, htn=1, dm=0, stroke=0, vasc=1),
         baseline=dict(hr=66, hrv=35, spo2=97, qtc=424, n=200), sim=dict(rhythm="normal", hr=68, spo2=97)),
    dict(id="mt", name="Mary Thomas", age=80, sex="F", condition="Paroxysmal AF history, on apixaban",
         location="Home, Kottayam", device_label="Wrist ECG band", bp="130/82",
         ehr=dict(chf=0, htn=1, dm=0, stroke=0, vasc=0), baseline=dict(hr=70, hrv=32, spo2=96, qtc=430, n=200),
         sim=None),  # not streamed: shows how an offline device looks
]


def demo_key(pid: str) -> str:
    """Demo-only device keys. Real devices get random keys from seed.py --random-keys."""
    return f"demo-key-{pid}"
