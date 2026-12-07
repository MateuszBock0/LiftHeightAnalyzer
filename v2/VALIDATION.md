# Validation
RC4 numerical baseline retained. RC5 requires fresh Windows runtime, visual output and historical regression acceptance. Independent scientific validation pending. Initial wetting and frozen geometry limitations remain.


## RC5.1
Launch `python LiftHeightAnalyzer_RC5_1.py`. Live progress and logs are added via a scoped engine logging adapter and rendering callbacks. Frozen measurement source is unchanged. Measurement progress is reported at existing 300-frame checkpoints; rendering at 100-frame checkpoints and snapshot writes. Progress is phase-weighted, not an ETA. Windows GUI and fresh numerical regression remain pending.
