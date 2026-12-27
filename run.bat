@echo off
rem Starts NavAgent. The first run creates a private Python environment in .venv and installs what the app needs.
rem Anything after the script name is passed on, for example: run.bat --port 9000
setlocal
set "ROOT=%~dp0"
set "VENV=%ROOT%.venv"
set "ENV_PY=%VENV%\Scripts\python.exe"

"%ENV_PY%" -c "" >nul 2>&1
if not errorlevel 1 goto install

set "BASE="
for %%P in ("py -3" "python" "python3") do if not defined BASE (
  %%~P -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1 && set "BASE=%%~P"
)
if not defined BASE (
  echo NavAgent needs Python 3.10 or newer: https://www.python.org/downloads/
  goto failed
)
echo Setting up NavAgent. This happens only once.
%BASE% -m venv "%VENV%"
if errorlevel 1 (
  echo Could not create "%VENV%".
  goto failed
)

:install
rem install again only when the list of dependencies changed
"%SystemRoot%\System32\fc.exe" /b "%ROOT%pyproject.toml" "%VENV%\installed-2.toml" >nul 2>&1
if not errorlevel 1 goto start
echo Installing what NavAgent needs.
"%ENV_PY%" -m pip install --quiet --disable-pip-version-check -e "%ROOT%.[openai]"
if errorlevel 1 (
  echo The installation failed. Check your internet connection and try again.
  goto failed
)
copy /y "%ROOT%pyproject.toml" "%VENV%\installed-2.toml" >nul

:start
"%ENV_PY%" -m navagent %*
if errorlevel 1 goto failed
exit /b 0

:failed
rem keep the window open after a double-click, so that the message can be read
set "LINE=%cmdcmdline:"=%"
if not "%LINE:/c=%"=="%LINE%" if not defined NAVAGENT_NO_PAUSE pause
exit /b 1
