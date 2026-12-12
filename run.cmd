@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto venv

where python >nul 2>nul
if not errorlevel 1 goto python

where py >nul 2>nul
if not errorlevel 1 goto py

echo Ember requires Python 3.11 or newer.
echo Install it from https://www.python.org/downloads/ and reopen this terminal.
exit /b 1

:venv
".venv\Scripts\python.exe" -m my_agent.main %*
exit /b %ERRORLEVEL%
:python
python -m my_agent.main %*
exit /b %ERRORLEVEL%
:py
py -3 -m my_agent.main %*
exit /b %ERRORLEVEL%
