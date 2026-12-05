@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m app
    exit /b %errorlevel%
)

echo Fruit Lens is not installed yet.
echo Run this once:
echo   powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
pause
exit /b 1
