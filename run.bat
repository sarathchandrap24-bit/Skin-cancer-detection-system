@echo off
REM ======================================================================
REM  HAM10000-EfficientNetB0-7Class : one command to run the project
REM
REM    run.bat                       train + test the model (about 1 hour on CPU)
REM                                  old models/ and results/ are backed up first
REM    run.bat predict IMAGE.jpg     predict one image
REM    run.bat test                  print test accuracy of the saved model (1-2 min)
REM    run.bat report                generalization + statistics + performance (3-5 min)
REM    run.bat check                 check Python / TensorFlow / GPU
REM
REM  From PowerShell type  .\run.bat  instead of  run.bat
REM ======================================================================

cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo ERROR: .venv not found. Create it first:
    echo   python -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r definitions\requirements.txt
    exit /b 1
)

if /i "%~1"=="predict" goto predict
if /i "%~1"=="check" goto check
if /i "%~1"=="test" goto test
if /i "%~1"=="report" goto report
goto train


:predict
if "%~2"=="" (
    echo Usage: run.bat predict path\to\image.jpg
    exit /b 1
)
"%PY%" src\predict.py %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%


:test
"%PY%" src\evaluate.py
exit /b %errorlevel%


:report
"%PY%" src\analysis.py
exit /b %errorlevel%


:check
"%PY%" scripts\check_gpu.py
exit /b %errorlevel%


:train
REM Keep the previous run safe before train.py overwrites models/ and results/
if not exist models\best_ham10000_efficientnetb0.keras goto run_training
for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%t"
echo Backing up previous models\ and results\ to backups\run_%STAMP%\ ...
xcopy /e /i /q models "backups\run_%STAMP%\models" >nul
xcopy /e /i /q results "backups\run_%STAMP%\results" >nul
if errorlevel 1 (
    echo ERROR: backup failed - training not started.
    exit /b 1
)

:run_training
echo Starting training + testing. Press Ctrl+C to stop.
"%PY%" src\train.py
exit /b %errorlevel%
