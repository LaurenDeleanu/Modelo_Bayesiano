@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Preparando el entorno por primera vez...
    python -m venv .venv || goto :error
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :error
)

echo Abre http://localhost:8000 en el navegador. Ctrl+C para detener.
".venv\Scripts\python.exe" -m uvicorn api:app --port 8000 || goto :error
exit /b 0

:error
echo No se pudo iniciar la aplicacion.
pause
