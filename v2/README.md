# LiftHeightAnalyzer v2.0 RC5.1 — Windows Portable

## Download and run (Windows)

Download the portable ZIP from [Releases](https://github.com/MateuszBock0/LiftHeightAnalyzer/releases). If the release asset is not yet published, the tested build is available under [Actions artifacts](https://github.com/MateuszBock0/LiftHeightAnalyzer/actions/runs/47945804754).

1. If downloading from Actions, extract the outer artifact ZIP first.
2. Right-click LiftHeightAnalyzer_v2.0_RC5.1_Windows.zip and select Extract All.
3. Open the extracted LiftHeightAnalyzer directory. Keep the EXE and _internal together.
4. Create an Experiments directory if absent, with one subfolder per experimental configuration containing MP4 recordings.
5. Double-click LiftHeightAnalyzer.exe, select the parent directory and click Start analysis.

No Python installation is needed for the portable build. Analysis runs offline. Each successful recording exports CSV, plots, two videos and ten snapshots; compatible runs are aggregated and results archived automatically. Inspect measurement and visual export status separately.

The Windows build and basic launch check passed; full portable numerical regression and independent scientific validation remain pending.

## Developer usage

Run `python verify_release.py`, then `python LiftHeightAnalyzer_RC5.py` (GUI). Select the parent containing experiment folders. Each successful recording automatically exports a minimal marked video, full diagnostic video, and ten annotated PNG snapshots in its own folder. No output selection required. CLI: `python LiftHeightAnalyzer_RC5.py ROOT`. Regression-only CLI: `python LiftHeightAnalyzer_RC5.py ROOT --no-video` skips all three visual outputs. Install missing dependencies with `python -m pip install -r requirements.txt`.

Measurement engine and calibration source remain frozen. No interpolation; unresolved frames show no front. Snapshots enlarge half-resolution diagnostic imagery, not native optical resolution. Short recordings under ten frames repeat sampled frames. Visual export errors are logged separately from measurement status. Independent scientific validation pending. Windows and historical RC5 acceptance pending. Verify archives with `python verify_release.py ARCHIVE`.


## RC5.1
Launch `python LiftHeightAnalyzer_RC5_1.py`. Live progress and logs are added via a scoped engine logging adapter and rendering callbacks. Frozen measurement source is unchanged. Measurement progress is reported at existing 300-frame checkpoints; rendering at 100-frame checkpoints and snapshot writes. Progress is phase-weighted, not an ETA. Windows source-mode GUI and five historical CSV regression checks passed; portable end-to-end testing remains pending.
