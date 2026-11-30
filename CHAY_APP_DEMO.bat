@echo off
chcp 65001 >nul
title DUCKCARE AI - DEMO MON XU LY ANH VA THI GIAC MAY TINH
echo =========================================================================
echo    KHOI DONG UNG DUNG DEMO MON XU LY ANH VA THI GIAC MAY TINH
echo    De tai: Phat hien benh lat ngua o vit bang YOLOv8n + BoT-SORT
echo =========================================================================
echo.

cd /d "%~dp0"

set "PY=python"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
echo [*] Dang khoi chay bang: %PY%
"%PY%" app.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [!] Co loi xay ra khi chay ung dung. Vui long kiem tra lai thu vien!
    pause
)
