@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
  echo Drag an ORIGINAL MP4 onto this batch file, or pass its path.
  pause
  exit /b 2
)
if not exist "%~1" (
  echo Input file not found.
  pause
  exit /b 2
)
set "OUT=%~dp1%~n1_RC52_review_%RANDOM%_%RANDOM%"
python Retrospective_RC5_2.py "%~1" "%OUT%" --tolerance-mm 0.10
if errorlevel 1 (
  echo Validation execution failed. Review the error above.
  pause
  exit /b 1
)
echo Experimental review saved to "%OUT%"
echo Proposed corrections are NOT validated measurements.
pause
