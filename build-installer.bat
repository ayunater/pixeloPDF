@echo off
REM Builds the desktop app with PyInstaller, then the Windows installer with Inno Setup 6.
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=py")
if defined PIXELOPDF_BUILD_PY set "PY=%PIXELOPDF_BUILD_PY%"

call npm --version >nul 2>nul
if errorlevel 1 (
  echo npm was not found. Install Node.js, then run: cd web ^&^& npm install ^&^& npm run build
  goto :err
)
pushd web
if not exist node_modules (
  call npm install
  if errorlevel 1 (popd & goto :err)
)
call npm run build
if errorlevel 1 (popd & goto :err)
popd

"%PY%" -m pip install -r requirements.txt pyinstaller
if errorlevel 1 goto :err
"%PY%" -m src.packaging --check
if errorlevel 1 goto :err
"%PY%" -m PyInstaller --noconfirm pixelopdf.spec
if errorlevel 1 goto :err

set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" (
  echo Inno Setup 6 was not found. Install it from https://jrsoftware.org/isdl.php
  goto :err
)

"%ISCC%" installer.iss
if errorlevel 1 goto :err

echo.
echo Done.
echo   App folder: dist\pixeloPDF\pixeloPDF.exe
echo   Installer:  dist\pixeloPDF-Setup.exe
pause
exit /b 0
:err
echo Build failed - see the messages above.
pause
exit /b 1
