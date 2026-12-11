Run from this directory: python app.py

Workflow:
1. Select an MP4/AVI/MOV/MKV recording.
2. The application identifies one of the three supported development geometries from the first frame. This is a provisional image-signature match, not a universal geometry classifier.
3. The common relative-front detector processes the video and retains image-derived candidate positions.
4. A visual-review window opens for HOLD frames and temporal jump flags. Inspect the original frame and orange candidate lines. Select a candidate only when it visibly corresponds to the liquid front; otherwise choose Keep HOLD. Frame 0 cannot be assigned a physical zero.
5. The application exports results beside the source video into a timestamped *_RC53_* directory.

Exports:
- results.csv: frame-level original and reviewed values, status, candidate list, and relative pixel displacement.
- annotated.mp4 and simple.mp4: segmented diagnostic videos.
- trajectory.png: relative displacement in pixels; gaps are retained for HOLD.
- qa_report.json: source SHA-256, provisional profile, frame/status counts, reference availability, and limitations.

Measurement constraints:
- Frame 60 is the relative reference when it has a valid reviewed candidate. If not, relative displacement is unavailable rather than inferred.
- No physical zero, millimetre scale, or monotonicity is imposed.
- Candidate acceptance is a visual review decision, not independent scientific validation.
- A low HOLD rate is not evidence of measurement accuracy.
- Supported geometry signatures are currently limited to Top1mI, Top20sII and Vert1mIV.

Windows portable build:
The CI workflow installs Windows x64 FFmpeg/FFprobe, builds the PyInstaller directory and runs a packaged --self-test. Distribute the complete dist/LiftHeightAnalyzer_RC53 directory, not the EXE alone. The smoke test checks imports, calibration primitives and Tk initialisation; it does not replace a full GUI run with the three experimental recordings.
