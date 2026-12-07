# LiftHeightAnalyzer v2.0 RC5
Run `python verify_release.py`, then `python LiftHeightAnalyzer_RC5.py` (GUI). Select the parent containing experiment folders. Each successful recording automatically exports a minimal marked video, full diagnostic video, and ten annotated PNG snapshots in its own folder. No output selection required. CLI: `python LiftHeightAnalyzer_RC5.py ROOT`. Regression-only CLI: `python LiftHeightAnalyzer_RC5.py ROOT --no-video` skips all three visual outputs. Install missing dependencies with `python -m pip install -r requirements.txt`.

Measurement engine and calibration source remain frozen. No interpolation; unresolved frames show no front. Snapshots enlarge half-resolution diagnostic imagery, not native optical resolution. Short recordings under ten frames repeat sampled frames. Visual export errors are logged separately from measurement status. Independent scientific validation pending. Windows and historical RC5 acceptance pending. Verify archives with `python verify_release.py ARCHIVE`.


## RC5.1
Launch `python LiftHeightAnalyzer_RC5_1.py`. Live progress and logs are added via a scoped engine logging adapter and rendering callbacks. Frozen measurement source is unchanged. Measurement progress is reported at existing 300-frame checkpoints; rendering at 100-frame checkpoints and snapshot writes. Progress is phase-weighted, not an ETA. Windows GUI and fresh numerical regression remain pending.
