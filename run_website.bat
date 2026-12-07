@echo off
title Water Quality Prediction and Analysis Server
cd /d "%~dp0"

set "PYTHON_EXE=C:\Users\sai\AppData\Local\Python\pythoncore-3.14-64\python.exe"
if not exist "%PYTHON_EXE%" (
    set "PYTHON_EXE=python"
)

echo Starting Water Quality Prediction & Analysis server...
echo Open http://127.0.0.1:5000 in your browser.
start "" http://127.0.0.1:5000
"%PYTHON_EXE%" backend\app.py
pause
