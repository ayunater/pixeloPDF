@echo off
REM Works from any directory, both in the installed app and a source checkout.
setlocal
if exist "%~dp0pixeloPDF-cli.exe" (
  "%~dp0pixeloPDF-cli.exe" %*
  exit /b %errorlevel%
)
if exist "%~dp0..\pixeloPDF-cli.exe" (
  "%~dp0..\pixeloPDF-cli.exe" %*
  exit /b %errorlevel%
)
if exist "%~dp0.venv\Scripts\python.exe" (
  "%~dp0.venv\Scripts\python.exe" "%~dp0scripts\cli.py" %*
  exit /b %errorlevel%
)
py -3 "%~dp0scripts\cli.py" %*
