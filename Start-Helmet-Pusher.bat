@echo off
rem ============================================================================
rem  Helmet Electrode Pusher - launcher for Windows.  Double-click this file.
rem
rem    Start-Helmet-Pusher.bat [--port 8765] [--no-browser]
rem    Start-Helmet-Pusher.bat --check     set everything up, do not start the app
rem
rem  What it does:
rem    1. finds a Python that the CAD library (cadquery) has ready-made wheels for,
rem    2. creates a private environment in .venv next to this file (first run only),
rem    3. runs "pip install -r requirements.txt" - only on the first run or after
rem       requirements.txt changed,
rem    4. starts the app:  python -m pusher.server   (opens your browser).
rem
rem  Python versions (checked on PyPI, December 2026): cadquery 2.8 needs
rem  Python 3.11 or newer and cadquery-ocp 7.9.3.1.1 has Windows wheels for 64-bit
rem  (x64) CPython 3.10 - 3.14 only: nothing for 32-bit or ARM64 Python.
rem  So 64-bit 3.11 - 3.14 work; 3.13 is the version the app was tested with and
rem  is tried first, 3.14 last.
rem
rem  Written to survive spaces, ampersands and brackets in the folder name:
rem  no delayed expansion, every path quoted, no paths inside ( ) blocks.
rem ============================================================================
setlocal EnableExtensions DisableDelayedExpansion
title Helmet Pusher

rem --- 0. work in the folder this file is in ------------------------------------
pushd "%~dp0" 2>nul
if errorlevel 1 goto :err_folder
if not exist "requirements.txt" goto :err_layout
if not exist "pusher\server.py" goto :err_layout

rem A stray PYTHONHOME / PYTHONPATH would leak another installation into ours.
set "PYTHONHOME="
set "PYTHONPATH="

set "VENV_PY=.venv\Scripts\python.exe"
set "STAMP=.venv\requirements.installed.txt"
rem Exit code 0 = an x64 (win-amd64) build of CPython 3.11 - 3.14.  (No double quotes inside.)
set "PYCHECK=import sys,sysconfig;v=sys.version_info[:2];sys.exit(0 if (3,11)<=v<=(3,14) and sysconfig.get_platform()=='win-amd64' else 1)"
set "PYSHOW=import sys;print('Using Python '+sys.version.split()[0]+'  ('+sys.executable+')')"

set "CHECK_ONLY=0"
if /i "%~1"=="--check" set "CHECK_ONLY=1"

rem --- 1. reuse the private environment if it still works -----------------------
if not exist "%VENV_PY%" goto :find_python
"%VENV_PY%" -c "%PYCHECK%" >nul 2>&1
if errorlevel 1 goto :venv_broken
"%VENV_PY%" -c "%PYSHOW%"
goto :install

:venv_broken
echo The existing .venv no longer works (Python removed or updated?). Rebuilding it.

rem --- 2. find a suitable Python: py launcher first, then PATH, then the usual folders
:find_python
set "PYCMD="
call :try py -3.13
call :try py -3.12
call :try py -3.11
call :try py -3.14
call :try python
call :try python3
call :try "%LocalAppData%\Programs\Python\Python313\python.exe"
call :try "%LocalAppData%\Programs\Python\Python312\python.exe"
call :try "%LocalAppData%\Programs\Python\Python311\python.exe"
call :try "%LocalAppData%\Programs\Python\Python314\python.exe"
call :try "%ProgramFiles%\Python313\python.exe"
call :try "%ProgramFiles%\Python312\python.exe"
call :try "%ProgramFiles%\Python311\python.exe"
call :try "%ProgramFiles%\Python314\python.exe"
if not defined PYCMD goto :err_nopython

%PYCMD% -c "%PYSHOW%"
echo Creating the private environment in .venv (first run only) ...
%PYCMD% -m venv --clear ".venv"
if errorlevel 1 goto :err_venv
if not exist "%VENV_PY%" goto :err_venv
if exist "%STAMP%" del "%STAMP%" >nul 2>&1

rem --- 3. install the libraries when requirements.txt changed -------------------
:install
if not exist "%STAMP%" goto :do_install
fc /b "requirements.txt" "%STAMP%" >nul 2>&1
if not errorlevel 1 goto :libs_ok

:do_install
echo Installing the libraries (numpy, scipy, shapely, cadquery).
echo This downloads about 1 GB the first time and can take several minutes ...
"%VENV_PY%" -m pip install --disable-pip-version-check --upgrade pip >nul 2>&1
"%VENV_PY%" -m pip install --disable-pip-version-check -r "requirements.txt"
if errorlevel 1 goto :err_pip
copy /y "requirements.txt" "%STAMP%" >nul
echo Libraries installed.
goto :run

:libs_ok
echo Libraries are up to date.

rem --- 4. start the app ---------------------------------------------------------
:run
if "%CHECK_ONLY%"=="1" goto :check_done
echo.
echo Starting Helmet Pusher. Leave this window open while you use the app;
echo close the window (or press Ctrl+C here) to stop it.
echo.
"%VENV_PY%" -m pusher.server %*
if errorlevel 1 goto :err_run
goto :finish

:check_done
echo Check finished: everything is set up. Start without --check to run the app.
goto :finish

rem ============================================================================
rem  subroutine: call :try <command...>   keeps the first Python that passes
rem ============================================================================
:try
if defined PYCMD exit /b 0
%* -c "%PYCHECK%" >nul 2>&1
if errorlevel 1 exit /b 0
set "PYCMD=%*"
exit /b 0

rem ============================================================================
rem  error messages (the window stays open until a key is pressed)
rem ============================================================================
:err_folder
echo.
echo Could not open the folder this launcher is in.
echo If it sits inside a .zip file, extract the whole folder first.
goto :fail_nopopd

:err_layout
echo.
echo This launcher must stay in the Helmet Pusher folder, next to
echo requirements.txt and the "pusher" folder.
echo If you started it from inside a .zip file, extract the whole folder first.
goto :fail

:err_nopython
echo.
echo ----------------------------------------------------------------------
echo  Helmet Pusher needs 64-bit Python 3.11, 3.12, 3.13 or 3.14.
echo  (Those are the versions the CAD library "cadquery" provides ready-made
echo   Windows packages for; 3.13 is recommended. 32-bit and ARM64 Python
echo   do not work.)
echo.
echo  1. Open  https://www.python.org/downloads/windows/
echo  2. Download Python 3.13, "Windows installer (64-bit)", and run it.
echo     Tick "Add python.exe to PATH" on the first page.
echo  3. Double-click Start-Helmet-Pusher.bat again.
echo ----------------------------------------------------------------------
echo.
echo Python found on this computer (none of them is usable):
py -0p 2>nul
where python 2>nul
python --version 2>nul
echo   (end of list)
goto :fail

:err_venv
echo.
echo Could not create the Python environment in the .venv folder.
echo Check that you may write to this folder, and that it is not inside a
echo .zip file or a read-only location. Deleting the .venv folder and starting
echo again also helps after a Python update.
goto :fail

:err_pip
echo.
echo ----------------------------------------------------------------------
echo  Installing the libraries failed (see the messages above).
echo  Usual causes:
echo    - no internet connection, or a proxy / firewall blocking pypi.org
echo    - the disk is full
echo    - "path too long": move this folder to a short path such as
echo      C:\HelmetPusher and start it from there
echo  Fix that and double-click this file again; it continues where it stopped.
echo ----------------------------------------------------------------------
goto :fail

:err_run
echo.
echo Helmet Pusher stopped with an error. The messages above say why.
echo If it says the port is in use, the app may already be running in
echo another window.
goto :fail

:fail
popd
:fail_nopopd
echo.
pause
endlocal
exit /b 1

:finish
popd
endlocal
exit /b 0
