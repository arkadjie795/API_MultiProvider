@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

rem Deteksi virtual environment secara otomatis (lokal maupun folder ..\API\.venv)
set "VENV_PY="
if exist ".venv\Scripts\python.exe" set "VENV_PY=.venv\Scripts\python.exe"
if not defined VENV_PY if exist "venv\Scripts\python.exe" set "VENV_PY=venv\Scripts\python.exe"
if not defined VENV_PY if exist "..\API\.venv\Scripts\python.exe" set "VENV_PY=..\API\.venv\Scripts\python.exe"

:loop
echo [%date% %time%] Menjalankan server.py...
if not defined VENV_PY (
    echo [PERINGATAN] Tidak ditemukan .venv atau venv. Memakai Python global...
    python server.py
) else (
    echo [INFO] Menggunakan virtual environment: %VENV_PY%
    "%VENV_PY%" server.py
)

echo [%date% %time%] Server berhenti (exit code: %errorlevel%). Restart otomatis dalam 2 detik...
timeout /t 2 /nobreak >nul
goto loop