@echo off
setlocal enabledelayedexpansion
rem Berjalan dari direktori tempat file ini berada (portabel di komputer lain)
cd /d "%~dp0"

rem Deteksi virtual environment (.venv atau venv) secara otomatis
set "VENV_PY="
if exist ".venv\Scripts\python.exe" set "VENV_PY=.venv\Scripts\python.exe"
if exist "venv\Scripts\python.exe" set "VENV_PY=venv\Scripts\python.exe"

if not defined VENV_PY (
    echo [PERINGATAN] Tidak ditemukan .venv atau venv.
    echo Pastikan dependency sudah diinstall: pip install -r requirements.txt
    python server.py
) else (
    echo [INFO] Menggunakan virtual environment: %VENV_PY%
    "%VENV_PY%" server.py
)