@echo off
cd /d "%~dp0"
echo Creating virtual environment...
py -3 -m venv .venv 2>nul
if errorlevel 1 python -m venv .venv
if errorlevel 1 (
  echo.
  echo Python was not found. Install Python 3.10+ from python.org and
  echo tick "Add Python to PATH", then run setup.bat again.
  pause
  exit /b 1
)
echo Upgrading pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip
echo Installing dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Dependency installation failed. Check the error above.
  pause
  exit /b 1
)
echo.
echo Setup complete. Double-click run.bat to start the application.
pause
