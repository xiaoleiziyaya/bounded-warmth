@echo off
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
if not exist "outputs\tiefix" mkdir "outputs\tiefix"
set PY=
py -3 --version >nul 2>nul && set PY=py -3
if "%PY%"=="" python --version >nul 2>nul && set PY=python
if "%PY%"=="" (echo Python was not found. & pause & exit /b 1)
echo Using: %PY%
%PY% run_tiefix.py %*
echo.
echo Finished. The log is in outputs\tiefix\tiefix_log.txt
pause
