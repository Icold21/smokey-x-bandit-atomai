@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Fruit Lens is not installed yet. Running the local setup...
    echo This creates .venv and installs PyTorch, PyQt and the app requirements.
    powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\install_windows.ps1" -NoShortcut
    if errorlevel 1 (
        echo.
        echo Setup failed. Check the messages above and Python 3.11 installation.
        pause
        exit /b 1
    )
)

if not defined FRUIT_MODEL if exist "runs\rfdetr\fruit-rfdetr-m-v2\checkpoint_best_total.pth" set "FRUIT_MODEL=rfdetr-m-ft"

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m app
    exit /b 0
)

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m app
    exit /b %errorlevel%
)

echo Fruit Lens is not installed. Run scripts\install_windows.ps1 first.
pause
exit /b 1
