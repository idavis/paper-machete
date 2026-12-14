@echo off
rem Forward all arguments to build.py using the project virtualenv when present.
setlocal

set ROOT=%~dp0
set PY=%ROOT%.venv\Scripts\python.exe

if not exist "%PY%" (
  where python >nul 2>nul
  if errorlevel 1 (
    echo build.bat: no python found on PATH 1>&2
    exit /b 1
  )
  set PY=python
)

"%PY%" "%ROOT%build.py" %*
endlocal