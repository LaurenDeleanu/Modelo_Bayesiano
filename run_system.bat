@echo off
cd /d "%~dp0"
echo Starting Bayesian Stock Predictor System (Desktop Mode)...


set "VENV_PATH=..\venv\Scripts\activate.bat"

if exist "%VENV_PATH%" (
    echo Activating Virtual Environment...
    call "%VENV_PATH%"
) else (
    echo Warning: Virtual Environment not found. Using global python.
)

echo Launching Desktop Application...
python desktop_app.py

if %errorlevel% neq 0 (
    echo Error launching application.
    pause
)

