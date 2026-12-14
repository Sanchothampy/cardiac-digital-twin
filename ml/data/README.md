# Datasets

## PTB-XL (main dataset)

21,799 clinical 12-lead ECGs from 18,869 patients, 10 s each, with diagnostic labels.
Free, CC BY 4.0: https://physionet.org/content/ptb-xl/1.0.3/

```bash
cd ml/data
wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/      # ~3 GB at 500 Hz; the 100 Hz copy is enough to start
mv physionet.org/files/ptb-xl/1.0.3 ptb-xl-1.0.3
```

Then from `ml/`:

```bash
python -m src.prepare_ptbxl --ptbxl data/ptb-xl-1.0.3 --out data/processed
```

This extracts **lead II** only (the single lead your AD8232 records), resamples to 250 Hz, and maps the SCP codes to the five classes the backend uses:

| Class | PTB-XL SCP codes |
|---|---|
| normal | NORM |
| af | AFIB, AFLT |
| pvc | PVC |
| brady | SBRAD |
| lqt | LNGQT |
| (not used) | all other records are dropped unless they are NORM |

Splits follow the official `strat_fold`: folds 1-8 train, 9 validation, 10 test. Records of the same patient stay in one split.

Limits worth stating in your report: PTB-XL has few PVC, long-QT and bradycardia examples (hundreds, not thousands), so use per-class AUROC and F1, not accuracy; and it is resting hospital ECG, so performance on a dry-electrode AD8232 will be lower. Add the PhysioNet/CinC 2017 single-lead AF challenge set if you want data closer to your hardware.

## Other useful sets
- MIT-BIH Arrhythmia: https://physionet.org/content/mitdb/1.0.0/ (beat-level, 48 recordings)
- PhysioNet/CinC 2017 AF challenge: https://physionet.org/content/challenge-2017/1.0.0/ (8,528 single-lead recordings)
