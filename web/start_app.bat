@echo off
rem Oral Insight - starts the server and opens the page in the browser.
rem It uses the first Python environment found in the list below. If there is none it creates one in the folder .venv of the app
rem (needs Python 3.12 or newer and the internet, once). Missing packages are installed the same way.
setlocal
cd /d "%~dp0"

set "PY=..\.venv\Scripts\python.exe"
if exist "%PY%" goto packages
set "PY=..\..\.venv\Scripts\python.exe"
if exist "%PY%" goto packages

echo Creating the Python environment ...
set "BASE=py -3"
where py >nul 2>nul
if errorlevel 1 set "BASE=python"
%BASE% -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>nul
if errorlevel 1 goto nopython
%BASE% -m venv ..\.venv
if errorlevel 1 goto novenv
set "PY=..\.venv\Scripts\python.exe"

:packages
"%PY%" check_dependencies.py --check >nul 2>nul
if not errorlevel 1 goto start
echo Installing the missing packages. This is needed only once and can take several minutes ...
"%PY%" check_dependencies.py
if errorlevel 1 goto nopackages

:start
echo Starting Oral Insight. Your browser opens at http://localhost:8000 when the models are loaded.
echo Close this window to stop the app.
"%PY%" server.py --open
pause
exit /b 0

:nopython
echo Python 3.12 or newer was not found.
echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH" in the installer.
echo Then run this file again.
pause
exit /b 1

:novenv
echo Could not create the Python environment.
pause
exit /b 1

:nopackages
echo Some packages could not be installed. Check the internet connection, then run this file again.
pause
exit /b 1
