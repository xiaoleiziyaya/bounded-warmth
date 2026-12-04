@echo off
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
if not exist "outputs\final_run" mkdir "outputs\final_run"
set LOGDIR=outputs\final_run
set PY=
py -3 --version >nul 2>nul && set PY=py -3
if "%PY%"=="" python --version >nul 2>nul && set PY=python
if "%PY%"=="" (echo Python was not found. Please install Python 3.10+ from python.org, tick "Add python.exe to PATH". & pause & exit /b 1)
echo Using: %PY%
echo Installing/upgrading openai and pydantic (log: %LOGDIR%\pip_log.txt) ...
%PY% -m pip install --upgrade --disable-pip-version-check "openai>=1.0" "pydantic>=2.0" > "%LOGDIR%\pip_log.txt" 2>&1
if errorlevel 1 (
  echo First attempt failed, retrying with the Tsinghua mirror ...
  %PY% -m pip install --upgrade --disable-pip-version-check -i https://pypi.tuna.tsinghua.edu.cn/simple "openai>=1.0" "pydantic>=2.0" >> "%LOGDIR%\pip_log.txt" 2>&1
)
%PY% run_final_experiment.py %*
echo.
echo Finished. The log is in outputs\final_run\run_log.txt
pause
