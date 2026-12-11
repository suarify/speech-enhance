@echo off
cd /d "%~dp0"
echo Starting VoiceFixer on http://127.0.0.1:8123/
start "VoiceFixer" cmd /c "python server\py\server.py 8123"
timeout /t 3 >nul
start "" "http://127.0.0.1:8123/"
echo.
echo Open: http://127.0.0.1:8123/
echo   File tab      - choose a WAV or load the Sean sample
echo   Live audio    - microphone in, restored voice out (headphones)
echo Close the "VoiceFixer" window to stop the server.
