@echo off
REM ============================================================================
REM  Runs notebooks 01-08 in order and saves their outputs INTO the notebooks
REM  (about 3.5 hours on the RX 9060 XT). Stops at the first notebook that fails.
REM  Progress: results\notebook_run_log.txt
REM ============================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set PY=.venv-gpu\Scripts\python.exe
set PYTHONIOENCODING=utf-8
if not exist results mkdir results
set LOG=results\notebook_run_log.txt
echo Run started !date! !time! > "%LOG%"

for %%N in (01_data_preparation 02_model_components 03_train_bert 04_train_fnet 05_evaluation_and_comparison 06_unseen_emails_demo 07_paper_dataset_test 08_more_models) do (
    echo START %%N  !date! !time! >> "%LOG%"
    echo ===== %%N  started !time!
    "%PY%" -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "notebooks\%%N.ipynb" >> "%LOG%" 2>&1
    if errorlevel 1 (
        echo FAILED %%N  !date! !time! >> "%LOG%"
        echo [FAILED] %%N - see %LOG%
        exit /b 1
    )
    echo DONE %%N  !date! !time! >> "%LOG%"
)
echo ALL DONE !date! !time! >> "%LOG%"
echo ===== ALL DONE %time%
exit /b 0
