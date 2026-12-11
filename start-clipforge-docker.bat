@echo off
setlocal EnableExtensions
title ClipForge Docker Launcher
pushd "%~dp0" || exit /b 1

if not exist "backend\.env" (
    echo Create backend\.env from backend\.env.example and enter your Gemini API key.
    goto failed
)

docker info >nul 2>&1
if errorlevel 1 (
    echo Open Docker Desktop and wait for its engine to start, then run this launcher again.
    goto failed
)

echo Starting ClipForge in Docker...
docker compose up -d
if errorlevel 1 goto failed

set "CLIPFORGE_LAUNCH_PORT="
for /f "tokens=2 delims=:" %%P in ('docker compose port frontend 3000') do set "CLIPFORGE_LAUNCH_PORT=%%P"
if not defined CLIPFORGE_LAUNCH_PORT goto failed

echo Waiting for the ClipForge website...
set /a CLIPFORGE_CHECKS=0
:check_ready
curl.exe --noproxy "*" --fail --silent --max-time 3 --output NUL "http://127.0.0.1:%CLIPFORGE_LAUNCH_PORT%/"
if not errorlevel 1 goto open_site
set /a CLIPFORGE_CHECKS+=1
if %CLIPFORGE_CHECKS% GEQ 30 (
    echo ClipForge did not respond at http://localhost:%CLIPFORGE_LAUNCH_PORT%.
    goto failed
)
ping.exe -n 2 127.0.0.1 >nul
goto check_ready

:open_site
start "" "http://localhost:%CLIPFORGE_LAUNCH_PORT%/"
if errorlevel 1 goto failed
echo Opened http://localhost:%CLIPFORGE_LAUNCH_PORT%/

popd
exit /b 0

:failed
echo ClipForge could not open. See the message above.
popd
pause
exit /b 1
