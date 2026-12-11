@echo off
cd /d "%~dp0"
echo Starting VoiceFixer API server on http://127.0.0.1:8123/
start "VoiceFixer API" cmd /c "python server\py\server.py 8123"
timeout /t 3 >nul
start "" "http://127.0.0.1:8123/"
echo.
echo Open these pages:
echo   Main app   http://127.0.0.1:8123/
echo   A/B listen http://127.0.0.1:8123/client/compare.html
echo Close the "VoiceFixer API" window to stop the server.
