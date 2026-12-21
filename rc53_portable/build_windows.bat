@echo off
setlocal
cd /d "%~dp0"
if not exist tools\ffmpeg.exe (echo Missing tools\ffmpeg.exe & exit /b 1)
if not exist tools\ffprobe.exe (echo Missing tools\ffprobe.exe & exit /b 1)
python -m pip install -r requirements.txt pyinstaller || exit /b 1
python -m PyInstaller --clean --noconfirm RC53.spec || exit /b 1
echo Build: dist\LiftHeightAnalyzer_RC53
