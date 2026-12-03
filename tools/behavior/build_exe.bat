@echo off
rem Build RADAR_Setup.exe from radar_install_assist.pyw (optional - the .pyw runs without this).
rem Output: tools\behavior\dist\RADAR_Setup.exe
chcp 65001 >nul
cd /d "%~dp0"
python -m pip install --upgrade pyinstaller numpy scipy scikit-learn zstandard
if errorlevel 1 goto :fail
python -m PyInstaller radar_install_assist.spec --noconfirm --workpath "%TEMP%\radar_setup_build"
if errorlevel 1 goto :fail
echo.
echo Done: %~dp0dist\RADAR_Setup.exe
pause
exit /b 0
:fail
echo.
echo Build failed. Check the messages above.
pause
exit /b 1
