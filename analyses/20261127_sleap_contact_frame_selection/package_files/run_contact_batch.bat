@echo off
REM ===================================================================
REM  Contact-scene labelling.   Usage:  run_contact_batch.bat 1
REM                                     run_contact_batch.bat 1 check
REM
REM  Takes a batch number (see final\). "check" prints the paths and stops.
REM  Batch set: __SET__
REM  Run it from the folder that holds final\ (the share or a local copy).
REM
REM  Edits are written to your LOCAL disk, not the share. Send back the
REM  _full file when the batch is done.
REM ===================================================================

setlocal
set "HERE=%~dp0"
set "VIRTUAL_ENV="
set "BATCH=%~1"
set "MODE=%~2"

if "%BATCH%"=="" goto :usage

set "ANNOTATOR=%USERPROFILE%\medaka_annotator_3node"
if not "%MEDAKA_ANNOTATOR%"=="" set "ANNOTATOR=%MEDAKA_ANNOTATOR%"

set "SEED="
for %%F in ("%HERE%final\__SET___batch0%BATCH%_n*.pkg.slp") do set "SEED=%%~fF"
set "OUTDIR=%USERPROFILE%\medaka___SET___edits"
set "OUT=%OUTDIR%\__SET___batch0%BATCH%_edits.pkg.slp"

echo.
echo Contact-scene labelling, batch %BATCH%
echo   annotator: %ANNOTATOR%
echo   seed     : %SEED%
echo   edits    : %OUT%
echo.

if "%SEED%"=="" goto :noseed
if not exist "%ANNOTATOR%\pyqt_multiview_annotator.py" goto :noannotator
if not exist "%ANNOTATOR%\.venv\Scripts\python.exe" goto :novenv

if /i "%MODE%"=="check" goto :checked

if not exist "%OUTDIR%" mkdir "%OUTDIR%"

echo Ctrl+S       quick save  (resumed automatically next time)
echo Ctrl+Shift+S full save   __SET___batch0%BATCH%_edits_full.pkg.slp  -- send this back
echo.

cd /d "%ANNOTATOR%"
uv run python pyqt_multiview_annotator.py --in "%SEED%" --out "%OUT%" --paths-config paths.local.toml --calibration-backend auto --min-views 1
if errorlevel 1 goto :failed
endlocal
exit /b 0

:checked
echo Paths are fine. Run again without "check" to start.
endlocal
exit /b 0

:usage
echo.
echo Which batch? Pass its number:
echo     run_contact_batch.bat 1
echo.
pause
endlocal
exit /b 1

:noseed
echo ERROR: no package for batch %BATCH% under %HERE%final
echo The batches are the files final\__SET___batch0N_n*.pkg.slp
pause
endlocal
exit /b 1

:noannotator
echo ERROR: the annotator is not at %ANNOTATOR%
echo Set it up first (see annotations\multiview_annotator_3node\README.md),
echo or set MEDAKA_ANNOTATOR to the folder that holds pyqt_multiview_annotator.py.
pause
endlocal
exit /b 1

:novenv
echo ERROR: the annotator's dependencies are not installed yet.
echo Open a prompt in %ANNOTATOR% and run:   uv sync
pause
endlocal
exit /b 1

:failed
echo.
echo The annotator exited with an error. Send the traceback above back.
echo.
pause
endlocal
exit /b 1
