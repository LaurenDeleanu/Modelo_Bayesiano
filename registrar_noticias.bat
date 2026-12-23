@echo off
rem Una pasada del registro diario, sin abrir la web. Pensado para el Programador de tareas.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo %date% %time% >> data\registro.log
".venv\Scripts\python.exe" -m src.journal >> data\registro.log 2>&1
