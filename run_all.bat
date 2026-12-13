@echo off
REM ============================================================================
REM  Runs the whole experiment, one model after the other (about 3.3 hours on
REM  the RX 9060 XT): train BERT -> test BERT -> train FNet -> test FNet
REM  -> comparison -> predictions on the unseen emails.
REM  Stops at the first error. Start/finish times of each step: results\run_log.txt
REM  Double-click it, or run it from a terminal:   run_all.bat
REM ============================================================================
setlocal
cd /d "%~dp0"
set PY=.venv-gpu\Scripts\python.exe
set PYTHONIOENCODING=utf-8
if not exist "%PY%" (
    echo [ERROR] %PY% not found. See README.md "How to run".
    exit /b 1
)
if not exist results mkdir results
set LOG=results\run_log.txt
echo Run started %date% %time% > "%LOG%"

"%PY%" -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE - running on CPU!')"

if not exist data\processed\train.csv (
    call :step "Preparing dataset"            src\data_prep.py                || exit /b 1
)
call :step "1/6 Training BERT"            src\train.py --model bert       || exit /b 1
call :step "2/6 Testing BERT"             src\evaluate.py --model bert    || exit /b 1
call :step "3/6 Training FNet"            src\train.py --model fnet       || exit /b 1
call :step "4/6 Testing FNet"             src\evaluate.py --model fnet    || exit /b 1
call :step "5/6 Comparing BERT vs FNet"   src\compare.py                  || exit /b 1
call :step "6/6 Predicting unseen emails" src\predict_unseen.py           || exit /b 1

echo.
echo ===== ALL DONE %date% %time% =====
echo Results: results\comparison\comparison.md   Web app: streamlit run app\app.py
echo ALL DONE %date% %time% >> "%LOG%"
exit /b 0

:step
echo.
echo ===== %~1  (%time%) =====
echo ===== %~1  (%date% %time%) >> "%LOG%"
"%PY%" %2 %3 %4
if errorlevel 1 (
    echo [FAILED] %~1 - see the messages above.
    echo FAILED: %~1 >> "%LOG%"
    exit /b 1
)
echo finished %~1 at %time% >> "%LOG%"
exit /b 0
