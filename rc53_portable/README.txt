Run: python app.py
Development GUI; select matching geometry profile. Relative pixels only; frame 60 reference, no physical zero. Windows GUI not tested. CSV must correspond to selected video.

Windows portable build: place Windows x64 FFmpeg and FFprobe in tools/ (see tools/README.txt), then run build_windows.bat on Windows with Python installed. Distribute the entire dist/LiftHeightAnalyzer_RC53 directory, not just the EXE. The end user should not need Python or FFmpeg on PATH. Windows build and runtime have not yet been verified.

CI includes a packaged Windows --self-test: imports, calibration interpolation bounds, and Tk initialisation. It does not replace end-to-end testing on experimental videos.
