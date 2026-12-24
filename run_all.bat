@echo off
rem Installs packages, runs all tests and all calculations
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
if not exist .venv\Scripts\python.exe (
    echo Installing packages, please wait...
    %PY% -m venv .venv
    .venv\Scripts\python -m pip install -q -r requirements.txt
)
for %%m in (pytest lab2.lab_store_sim lab2.experiments lab3.verification lab3.validation lab3.mutations lab4.experiments) do (
    echo.
    echo === %%m
    .venv\Scripts\python -m %%m || goto end
)
:end
pause
