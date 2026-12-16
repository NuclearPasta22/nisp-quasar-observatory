@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The assistant environment is missing. Run install_nisp_assistant.bat first.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m streamlit run nisp_local_assistant.py
