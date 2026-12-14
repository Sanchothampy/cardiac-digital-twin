# Team plan (4 members, 16 weeks)

| Member | Owns | Files |
|---|---|---|
| A: Hardware and IoT | circuit, firmware, signal quality, HTTPS | `firmware/` |
| B: AI/ML | PTB-XL preparation, training, evaluation, ablations | `ml/src/` |
| C: Explainability and federated learning | Grad-CAM validation, FedAvg vs centralised, non-IID, DP | `ml/src/xai.py`, `ml/federated/` |
| D: Backend and dashboard | API, twin logic, alerts, security, UI | `backend/`, `dashboard/` |

## Weeks
- 1-3: literature review, fix scope, order parts, download PTB-XL, run the demo from the README.
- 4-7: train the first model (`src.train`), hardware streams to the backend, replace rules with the model.
- 8-10: Grad-CAM figures, federated experiments, twin baseline tuning, alert thresholds with a clinician if you can.
- 11-13: integration, record team members (with consent), measure end-to-end latency and false alarm rate on real signals.
- 14-16: results tables, report, paper draft, demo video.

## Experiments that fill the results chapter
1. Centralised ResNet1D vs rule-based baseline: per-class AUROC, AUPRC, F1 on the PTB-XL test fold.
2. FedAvg, 4 hospitals, IID vs Dirichlet alpha 0.3 vs alpha 0.1; add FedProx (`--prox-mu 0.01`).
3. Privacy cost: DP-style clip and noise at several levels (`--dp-clip 1 --dp-noise 0.1/0.5/1.0`), plotted against test AUROC.
4. Explainability: Grad-CAM figures per class; a sanity check that attribution falls on the P-wave region for AF and on the premature QRS for PVC; compare with the deletion test (mask the top-attributed 10% of the signal and measure the probability drop).
5. Twin: replay a long synthetic or recorded record, compare the personal baseline alert rate with fixed population thresholds (false alerts per day).
6. Hardware: your AD8232 recordings vs a reference (a phone or watch ECG) for heart rate error; note the domain gap to PTB-XL.

## Honest limits to state in the report
- PTB-XL is resting hospital 12-lead data; dry-electrode wearable ECG is noisier. Report performance on both.
- Few PVC / long-QT / bradycardia examples in PTB-XL; report per-class numbers and confidence intervals.
- The FL results come from simulated hospitals on one machine; DP numbers here are not a formal privacy guarantee.
- Not a medical device; no clinical validation.
