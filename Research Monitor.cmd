@echo off
setlocal
set "RUNNER=%~dp0research-project\research\execution\runtime\local-rtx2060"
set "PYTHON=%RUNNER%\cpu-venv\Scripts\pythonw.exe"
if not exist "%PYTHON%" (
    echo The local research Python environment could not be found.
    echo Open this CMD from the Research folder on the research PC.
    pause
    exit /b 1
)
start "Research Monitor" "%PYTHON%" "%~dp0research-project\runner\windows\monitor_local.py"
