@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating local Python environment...
    py -3 -m venv .venv
    if errorlevel 1 (
        echo Could not create the virtual environment. Install Python 3.10+ and try again.
        pause
        exit /b 1
    )
)

echo Installing/updating the NISP workbench and local assistant dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements_nisp.txt -r requirements_assistant.txt
if errorlevel 1 (
    echo Installation failed. See the messages above.
    pause
    exit /b 1
)

echo.
echo Installation complete. Double-click run_nisp_assistant.bat to start the app.
pause
