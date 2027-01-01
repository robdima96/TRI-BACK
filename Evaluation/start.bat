@echo off
setlocal
title TRI-BACK Session Lab
cd /d "%~dp0"

set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul && set "PY=py -3"
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo.
    echo Python 3.11 or newer was not found.
    echo Install it from https://www.python.org/downloads/ and tick
    echo "Add python.exe to PATH" on the first screen. Then run this file again.
    echo.
    pause
    exit /b 1
)

if not exist ".env" (
    copy /y ".env.example" ".env" >nul
    echo.
    echo A settings file was created: .env
    echo Fill it in with the values you were given, save it, then run this file again.
    echo.
    start "" notepad ".env"
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Setting up for the first time. This takes a few minutes...
    %PY% -m venv .venv || goto failed
)

fc /b "requirements.txt" ".venv\installed_requirements.txt" >nul 2>nul
if errorlevel 1 (
    echo Installing packages...
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements.txt || goto failed
    copy /y "requirements.txt" ".venv\installed_requirements.txt" >nul
)

echo.
echo TRI-BACK Session Lab is starting at http://127.0.0.1:8765
echo Keep this window open while you work. Close it to stop the app.
echo.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 4; Start-Process 'http://127.0.0.1:8765/runs'"
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8765
echo.
echo The app stopped.
pause
exit /b 0

:failed
echo.
echo Setup failed. Take a screenshot of this window and send it to the project maintainer.
pause
exit /b 1
